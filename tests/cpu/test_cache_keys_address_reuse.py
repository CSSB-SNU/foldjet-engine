"""Caches keyed on tensors do not serve a later tensor that took a freed one's address (``_capture.tensor_id``).

A ``(data_ptr, _version)`` key is the same for a freed model's parameter and for the next model's parameter at that address, so a cache
whose entry does not hold or check the tensors returned the first model's weights -- silently, when the shapes agree. Here the reuse is made
deterministic: both tensors are views of the same buffer. Every case runs the cache of one call site on the first tensor, frees it, and
checks the output for a second tensor of the same shape at the same address and version. CPU only.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine.kernels import _capture, _tf32, shared_forms
from foldjet_engine.kernels.integrations import augattn_sm80, local_dit, local_dit_b200, opm_sm100, pwa_sm100
from foldjet_engine.kernels.rfd4_token.cuda import ops as rfd4
from foldjet_engine.modules import attention, dit_variant_cuda, token_dit

N = 16


def _over(buf: bytearray, seed: int) -> torch.Tensor:
    t = torch.frombuffer(buf, dtype=torch.float32).view(N, N)
    t.numpy()[...] = torch.randn(N, N, generator=torch.Generator().manual_seed(seed)).numpy()  # the version stays 0, as a fresh parameter's
    return t


@pytest.fixture(autouse=True)
def _clean():
    _capture.clear_weight_caches()
    with torch.no_grad():
        yield
    _capture.clear_weight_caches()


def _two_models(run, check) -> None:
    buf = bytearray(4 * N * N)
    w = _over(buf, 0)
    where = (w.data_ptr(), w._version)
    check(run(w), w)
    del w
    gc.collect()
    w = _over(buf, 1)
    assert (w.data_ptr(), w._version) == where  # the premise: same address, same version
    check(run(w), w)


def _same(out: torch.Tensor, w: torch.Tensor) -> None:
    torch.testing.assert_close(out.float(), w.float(), rtol=0, atol=0)


def test_tensor_id() -> None:
    buf = bytearray(4 * N * N)
    w = _over(buf, 0)
    first = _capture.tensor_id(w)
    assert _capture.tensor_id(w) == first
    assert _capture.tensor_id(w.detach()) == first  # an alias, as an opaque op is handed
    assert _capture.tensor_id(w.view(-1))[0] == first[0]  # a view: the same storage
    w.add_(1)
    assert _capture.tensor_id(w) != first
    del w
    gc.collect()
    w = _over(buf, 1)
    later = _capture.tensor_id(w)
    assert later[1:] == first[1:]
    assert later[0] != first[0]
    assert _capture.tensor_id(torch.empty(0)) == _capture.tensor_id(torch.empty(0))


def test_hoisted_table_weight_key() -> None:
    cond = torch.randn(N, N)  # the per-item input stays alive and unchanged: only the weight is another model's
    store: dict = {}
    _two_models(
        lambda w: shared_forms.hoisted(cond, ("t", shared_forms.wkey(w)), lambda: cond @ w, store=store),
        lambda out, w: torch.testing.assert_close(out, cond @ w, rtol=0, atol=0),
    )


@pytest.mark.parametrize("tkey", [shared_forms.tkey, local_dit._tkey, local_dit_b200._tkey], ids=["shared", "local_dit", "local_dit_b200"])
def test_hoisted_table_mask_key(tkey) -> None:
    cond = torch.randn(N, N)
    store: dict = {}
    _two_models(
        lambda m: shared_forms.hoisted(cond, ("t", tkey(m)), lambda: cond + m, also=(m,), store=store),
        lambda out, m: torch.testing.assert_close(out, cond + m, rtol=0, atol=0),
    )


def test_augattn_token_bias_key() -> None:
    pair = torch.randn(N, N)
    _two_models(
        lambda w: _capture.hoisted_table(augattn_sm80._TOKEN_BIAS, pair, (augattn_sm80._wkey(w),), lambda: pair @ w),
        lambda out, w: torch.testing.assert_close(out, pair @ w, rtol=0, atol=0),
    )


def test_augattn_cached_pair_bias_key() -> None:
    pair = torch.randn(N, N)
    keys = []

    def run(w):
        keys.append(augattn_sm80._cache_key(SimpleNamespace(ln_pair=SimpleNamespace(weight=w), to_bias=SimpleNamespace(weight=pair)), pair, None))
        return w

    _two_models(run, _same)
    assert keys[0] != keys[1]


def test_tf32_cached_by_address(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _two_models(lambda w: _tf32._cached_by_address((w,), lambda: w.clone()), _same)


def test_rfd4_bf16_weights(monkeypatch) -> None:
    def cast_seg(src, numel, flat):
        flat.copy_(torch.cat([s.reshape(-1) for s in src]))

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(rfd4, "ext", lambda: SimpleNamespace(cast_seg=cast_seg))
    monkeypatch.setattr(rfd4, "id", lambda t: 1, raising=False)  # CPython may give the next tensor object the freed one's id as well
    t: list = []

    def run(w):
        t.append(rfd4.bf16_flat([w]))
        return t[-1].view(N, N)

    _two_models(run, lambda out, w: _same(out, w.bfloat16()))


def test_pwa_sm100_module_casts(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(pwa_sm100, "_bf16_params", lambda ps: ([p.bfloat16() for p in ps],))
    module = SimpleNamespace()
    other = torch.randn(N, N)

    def run(w):  # the same module with a new parameter swapped in
        module.to_value = SimpleNamespace(weight=w)
        module.to_gate = module.to_out = SimpleNamespace(weight=other)
        return pwa_sm100._infer_weights(module)[0]

    _two_models(run, lambda out, w: _same(out, w.bfloat16()))


def test_opm_sm100_module_casts(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(opm_sm100, "_ext", lambda: SimpleNamespace(opm_cast_bf16=lambda ps, mode: ps[0].bfloat16()))
    module = SimpleNamespace()
    _two_models(lambda w: opm_sm100._infer_flat(module, [w], 0), lambda out, w: _same(out, w.bfloat16()))


def test_variant_expand_weight() -> None:
    other = torch.randn(N, N)
    tr = SimpleNamespace(expand_b=SimpleNamespace(weight=other))
    expand = dit_variant_cuda._Expand(tr)

    def run(w):
        tr.expand_a = SimpleNamespace(weight=w)
        return expand.weight[:N]

    _two_models(run, _same)


def test_token_dit_packed_linear() -> None:
    att = nn.Module()
    x = torch.randn(3, N)

    def run(w):
        att.__dict__["to_q"] = SimpleNamespace(weight=w, bias=None)
        return token_dit._packed_linear(att, ("to_q",), x)

    _two_models(run, lambda out, w: torch.testing.assert_close(out, F.linear(x, w)))


def test_attention_producer_params(monkeypatch) -> None:
    monkeypatch.setattr(attention, "id", lambda t: 1, raising=False)  # CPython may give the next parameter object the freed one's id as well
    other = torch.randn(N)
    att = SimpleNamespace(ln_pair=SimpleNamespace(weight=other))

    buf = bytearray(2 * N * N)
    where = []
    for seed in (0, 1):  # bf16 parameters: the cached fp32 copies do not keep the parameter's storage alive
        w = torch.frombuffer(buf, dtype=torch.bfloat16).view(N, N)
        w.view(torch.int16).numpy()[...] = torch.randn(N, N, generator=torch.Generator().manual_seed(seed)).bfloat16().view(torch.int16).numpy()
        where.append(w.data_ptr())
        att.to_bias = SimpleNamespace(weight=w)
        _same(attention.AttentionPairBias._anthropic_producer_params(att)[0][2], w)
        del w, att.to_bias
        gc.collect()
    assert where[0] == where[1]  # the premise: same address
