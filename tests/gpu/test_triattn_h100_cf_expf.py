"""H100 TriangleAttention cf cores (``core_short`` / ``core_stream``) with colabfold-cuda's approximate exponentials, opt-in (``FJE_TRIATTN_CF_EXPF``, build define
CF_EXPF, ``triattn_cf_expf.cuh``): off by default; each form's error against an fp64 reference within the bound measured for it (report e1); no non-finite
output with masked rows, wide logits, logits past the fold's integer range and V near the fp16 limit; the gated (width-generic) form; the switch reaches the
dispatch."""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
SC = 32**-0.5
# rms error against fp64 at most this many times the exact core's (measured maxima over L 64 - 1024, 8 input families, 3 seeds: 1.19 / 1.11 / 1.08 / 1.15 /
# 1.02 / 1.02 / 9.6 / 3.1 / 29); the bound leaves 25 % room
RMS_RATIO = {1: 1.3, 2: 1.5, 3: 1.45, 6: 1.3, 14: 1.4, 16: 1.4, 24: 12.0, 25: 4.0, 28: 36.0}


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(B, L, kind, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    sq, sb = {"rand": (1.0, 1.0), "wide": (2.83, 8.0), "huge": (1.0, 1000.0)}.get(kind, (1.0, 1.0))
    q, k, v = (torch.randn(B, L, L, 4, 32, device="cuda", generator=g) * s for s in (sq, sq, 1.0))
    if kind == "vbig":
        v[..., 2, 5] = v[..., 2, 5].clamp(-4, 4) * 15000.0
        v[..., 0, 3] = v[..., 0, 3] * 3000.0 + 500.0
    bias = (torch.randn(B, 4, L, L, device="cuda", generator=g) * sb / SC).half()
    mask = None
    if kind == "mask":
        mask = torch.rand(B, L, device="cuda", generator=g) > 0.2
        mask[:, 0] = True
        mask[0, max(L // 2 - 5, 1) :] = False
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
    return q.half(), k.half(), v.half(), bias.contiguous(), mask


def _err(out, q, k, v, bias, rows):
    num = den = 0.0
    for b in range(q.shape[0]):
        for r in rows:
            s = (torch.einsum("qhd,khd->hqk", q[b, r].double(), k[b, r].double()) + bias[b].double()) * SC
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v[b, r].double())
            d = out[b, r].double() - ref
            num, den = num + d.pow(2).sum().item(), den + ref.pow(2).sum().item()
    return (num / den) ** 0.5


def _core(L, B, expf):
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    if t64.cf_route(L, B, 4) == "short":
        return t64.core_short(expf).triattn_short
    return t64.core_stream(expf).triattn_stream


@pytest.mark.parametrize("expf", [2, 14, 24, 25])
@pytest.mark.parametrize("L,B", [(128, 1), (256, 2), (384, 1)])
@pytest.mark.parametrize("kind", ["rand", "mask", "wide", "vbig", "huge"])
def test_error_within_measured_bound(expf: int, L: int, B: int, kind: str) -> None:
    _needs_h100()
    q, k, v, bias, mask = _inputs(B, L, kind)
    new = _core(L, B, expf)(q, k, v, bias, SC, mask)
    ref = _core(L, B, 0)(q, k, v, bias, SC, mask)
    assert torch.isfinite(new).all()
    rows = (0, 1, L // 2 + 1, L - 1)
    rn, ro = _err(new, q, k, v, bias, rows), _err(ref, q, k, v, bias, rows)
    assert rn <= RMS_RATIO[expf] * ro, (rn, ro)


@pytest.mark.parametrize("expf", [24, 25])
def test_gated_wide_form(expf: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    L = 320
    q, k, v, bias, mask = _inputs(1, L, "rand", seed=3)
    gate = torch.randn_like(q)
    new = t64.core_stream(expf).triattn_stream(q, k, v, bias, SC, mask, False, gate=gate)
    ref = t64.core_stream(0).triattn_stream(q, k, v, bias, SC, mask, False, gate=gate)
    assert torch.isfinite(new).all()
    d = (new.float() - ref.float()).norm() / ref.float().norm()
    assert d < 0.05, float(d)


def test_switch_default_off_and_dispatch(monkeypatch) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    monkeypatch.delenv("FJE_TRIATTN_CF_EXPF", raising=False)
    assert t64.cf_expf() == 0
    q, k, v, bias, _ = _inputs(1, 384, "rand", seed=5)
    off = t64._stream(q, k, v, bias, SC, False, None, True, {})[0]
    assert torch.equal(off, t64.core_stream(0).triattn_stream(q, k, v, bias, SC, None, False))
    monkeypatch.setenv("FJE_TRIATTN_CF_EXPF", "24")
    on = t64._stream(q, k, v, bias, SC, False, None, True, {})[0]
    assert torch.equal(on, t64.core_stream(24).triattn_stream(q, k, v, bias, SC, None, False))
    assert not torch.equal(on, off)
    monkeypatch.setenv("FJE_TRIATTN_CF_EXPF", "7")
    with pytest.raises(ValueError):
        t64.cf_expf()


def test_length_gate(monkeypatch) -> None:
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    monkeypatch.setenv("FJE_TRIATTN_CF_EXPF", "25")
    assert t64.cf_expf_for(320, 1, 8, True) == 0  # gated, core_stream, measured slower
    assert t64.cf_expf_for(128, 1, 8, True) == 0
    assert t64.cf_expf_for(256, 1, 8, True) == 25  # gated, core_short
    assert t64.cf_expf_for(384, 1, 8, True) == 25
    assert t64.cf_expf_for(320, 1, 4, False) == 25  # the d_pair-128 path
    monkeypatch.setenv("FJE_TRIATTN_CF_EXPF", "0")
    assert t64.cf_expf_for(384, 1, 8, True) == 0
