"""The DRAM-traffic changes of the H100 token DiT training backward (``integrations/token_dit_train.py``):

* ``_PART_RPB``: 4 / 8 / 16 activation rows per partial column-sum row instead of 2 (the summation order of the bias / QK-norm gradients);
* ``_QKB90``: the QK-norm backward in the attention cores' epilogue (``attn_qkb.cuh``) instead of a row kernel over fp32 dQ / dK / dV;
* ``_DIRECT90``: the dxt / dxa GEMMs write into dG themselves; ``rx1b`` (and nox / hsave for every option set): bit-identical.

Against fp64: no gradient is worse than on the old route."""

from __future__ import annotations

import contextlib
import copy
import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules import token_dit as TD

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)):
    pytest.skip("H100 (sm_90) token DiT training", allow_module_level=True)

MODELS = {
    "miniworld": (TD.TokenDiTMiniWorld, {}),
    "protenix": (TD.TokenDiTProtenix, {}),
    "boltz2": (TD.TokenDiTBoltz2, {"d_cond": 768}),
    "rf3": (TD.TokenDiTRoseTTAFold3, {}),
    "chai1": (TD.TokenDiTChai1, {"d_pair": 256}),
}
#: the gradients that are sums over the partial rows (another summation order)
SUMS = ("to_scale.bias", "to_query.bias", "norm_query", "norm_key")


@contextlib.contextmanager
def _route(rpb="", qkb=True, direct=True, new_bytes=True):
    from foldjet_engine.kernels.conditioned_transition.cuda import token_dit_fp8_train as F
    from foldjet_engine.kernels.integrations import token_dit_train as T

    old = T._PART_RPB, T._QKB90, T._DIRECT90, F.DEFAULT_BYTES
    T._PART_RPB, T._QKB90, T._DIRECT90 = rpb, qkb, direct
    F.DEFAULT_BYTES = old[3] if new_bytes else frozenset()
    try:
        yield
    finally:
        T._PART_RPB, T._QKB90, T._DIRECT90, F.DEFAULT_BYTES = old


OLD = {"rpb": "0", "qkb": False, "direct": False, "new_bytes": False}


def _case(name: str, A: int, L: int):
    cls, kw = MODELS[name]
    m = cls(**{"d_single": 768, "d_cond": 384, "d_pair": 128, "n_head": 16, "n": 2, **kw}).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = m.make_inputs(length=L, samples=A, depth=None, dtype=torch.bfloat16, device="cuda", generator=g, stream="token_single")
    dout = torch.randn(inp["single"].shape, device="cuda", generator=g).bfloat16()
    return m, inp, dout


def _step(m, inp, dout, dtype=torch.bfloat16):
    leaf = {k: v.detach().to(dtype).clone().requires_grad_(True) for k, v in inp.items() if k in ("single", "cond", "pair")}
    m.zero_grad(set_to_none=True)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dtype is torch.bfloat16 else contextlib.nullcontext()
    with ctx:
        y = m(leaf["single"], leaf["cond"], leaf["pair"], inp["mask"])
    y.backward(dout.to(y.dtype))
    out = {"out": y.detach(), **{"d" + k: typing.cast(torch.Tensor, v.grad) for k, v in leaf.items()}}
    out.update({n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None})
    return out


def _rel(a, ref):
    return float((a.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-300))


@pytest.mark.parametrize(
    "name,A,L,rpb", [("miniworld", 3, 128, ""), ("miniworld", 4, 256, ""), ("miniworld", 48, 128, "16"), ("protenix", 1, 128, "")]
)
def test_gradients_against_fp64(name, A, L, rpb) -> None:
    m, inp, dout = _case(name, A, L)
    gold = _step(copy.deepcopy(m).double().set_backend("pytorch").train(), inp, dout, torch.float64)
    cu = typing.cast(typing.Any, C.cast(m, "master")).train().set_backend("cuda")
    with _route(**OLD):
        old = _step(cu, inp, dout)
    with _route(rpb=rpb):
        new = _step(cu, inp, dout)
    assert set(old) == set(new)
    for k in old:
        eo, en = _rel(old[k], gold[k]), _rel(new[k], gold[k])
        print(f"{name} A{A} L{L} {k}: fp64 rel. error old {eo:.4e} new {en:.4e}; new vs old {_rel(new[k], old[k]):.1e}")
        assert en <= 1.02 * eo + 1e-6, k


@pytest.mark.parametrize("name,A,L", [("miniworld", 6, 128), ("protenix", 3, 128), ("boltz2", 2, 128), ("rf3", 2, 128), ("chai1", 2, 128)])
def test_byte_reductions_and_direct_gemms_are_bit_identical(name, A, L) -> None:
    m, inp, dout = _case(name, A, L)
    cu = typing.cast(typing.Any, C.cast(m, "master")).train().set_backend("cuda")
    with _route(**OLD):
        old = _step(cu, inp, dout)
    # a model with options sums the cond LayerNorm's weight gradient with atomics (unfold_lnw_k): not repeatable on the old route either
    loose = () if name in ("miniworld", "protenix") else tuple(k for k in old if k.endswith("ln_cond.weight"))
    for kw in ({"direct": False, "new_bytes": True}, {"direct": True, "new_bytes": False}):
        with _route(rpb="0", qkb=False, **kw):
            new = _step(cu, inp, dout)
        bad = [k for k in old if not torch.equal(old[k], new[k])]
        assert [k for k in bad if k not in loose] == [], kw
        assert all(_rel(new[k], old[k]) < 1e-6 for k in bad), kw
    # the default route: without a QK-norm only the summation order of the column sums differs
    with _route():
        new = _step(cu, inp, dout)
    if name != "miniworld":
        bad = [k for k in old if not torch.equal(old[k], new[k])]
        assert all(k in loose or any(s in k for s in SUMS) for k in bad), bad
        assert all(_rel(new[k], old[k]) < 2e-6 for k in bad)


@pytest.mark.parametrize("A", [3, 4])
def test_graph_replay_is_eager(A) -> None:
    m, inp, dout = _case("miniworld", A, 128)
    cu = typing.cast(typing.Any, C.cast(m, "master")).train().set_backend("cuda")
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(3):
            eager = {k: v.clone() for k, v in _step(cu, inp, dout).items()}
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        got = _step(cu, inp, dout)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert [k for k in eager if not torch.equal(eager[k], got[k])] == []


def test_direct_gemms_through_the_algorithm_selector() -> None:
    """From ``lt_nomemset.FAST_ROWS`` rows on the dxt / dxa products may run another cuBLASLt algorithm: it writes into dG too, same bits."""
    m, inp, dout = _case("miniworld", 48, 128)
    cu = typing.cast(typing.Any, C.cast(m, "master")).train().set_backend("cuda")
    with _route(direct=False):
        old = _step(cu, inp, dout)
    with _route():
        new = _step(cu, inp, dout)
    assert [k for k in old if not torch.equal(old[k], new[k])] == []


@pytest.mark.parametrize("K,N", [(1536, 768), (3072, 768)])
def test_selected_algorithm_writes_a_strided_output(K, N) -> None:
    from foldjet_engine.kernels.conditioned_transition.cuda import lt_nomemset as LT

    g = torch.Generator("cuda").manual_seed(K)
    a, w = (torch.randn(*s, device="cuda", dtype=torch.bfloat16, generator=g) for s in ((24576, K), (K, N)))
    ref, e = torch.mm(a, w), LT.ext()
    big = torch.full((24576, 4 * N), 7.0, device="cuda", dtype=torch.bfloat16)
    out, same = big[:, N : 2 * N], 0
    for i in range(e.lt_count(a, w, a, False, False, LT.N_REQ, out)):
        got = e.lt_mm(a, w, a, False, False, i, LT.N_REQ, out)
        assert got.data_ptr() == out.data_ptr()
        assert _rel(got, ref) < 3e-3
        same += torch.equal(got, ref)
        assert bool((big[:, :N] == 7).all() and (big[:, 2 * N :] == 7).all())  # the neighbouring columns stay
    s = LT.Selector(torch.device("cuda", 0))
    got = s.mm(a, w, None, lambda: torch.mm(a, w, out=out), out=out)
    assert same and torch.equal(got, ref) and got.data_ptr() == out.data_ptr() and not [x for x in s.errors if "probe:" in x]
