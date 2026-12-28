"""OuterProductMean inference, d_msa 64 / d_pair 128, on the H100: colabfold-cuda's fused kernel (route 5, csrc/opm_fused_cf.cuh) and the MSA depth padded to a
multiple of 128 instead of 256.

Claims tested: (1) the routing table; (2) route 5 is as close to the fp64 reference as the kernel it replaces, in both normalisation orders, with a masked
residue, a masked depth tail and a pair residual, at lengths and depths that are padded; (3) the shorter depth padding changes no bit; (4) graph replay is
the eager result, also after the inputs changed in place."""

import copy

import pytest
import torch

from foldjet_engine.kernels.integrations import opm_train as T
from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed
from foldjet_engine.modules import OuterProductMean

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _case(before: bool, length: int, depth: int, residual: bool):
    g = torch.Generator(device="cuda").manual_seed(length + depth)
    m = OuterProductMean(64, 128, 32, normalize_before_proj=before).cuda()
    C.randomize(m, g)
    inp = m.make_inputs(length=length, samples=1, depth=depth, dtype=torch.bfloat16, device="cuda", generator=g)
    msa, mask = inp["msa"], inp["mask"].clone()
    mask[:, depth // 3 : depth // 3 + 9] = False
    mask[:, :, length // 2] = False  # a residue no row covers: the divisor's floor
    res = torch.randn(1, length, length, 128, device="cuda", generator=g).bfloat16() if residual else None
    return m, msa, mask, res


def _call(m, msa, mask, res, route=-1):
    old, T.FUSED_ROUTE = T.FUSED_ROUTE, route
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=msa.dtype != torch.float64):
            return m(msa, mask, residual=res)
    finally:
        T.FUSED_ROUTE = old


def test_routing_table() -> None:
    def route(n, s):
        return T._fused_route(torch.empty(n * 32, s, device="meta"))

    assert [route(n, 128) for n in (64, 128, 192, 256, 512, 1024, 1408)] == [3, 5, 5, 5, 5, 5, 5]
    assert [route(n, 512) for n in (64, 128, 192, 256, 512, 1024)] == [3, 5, 3, 5, 5, 5]
    assert [route(n, 768) for n in (256, 384, 512, 640, 1024)] == [0, 3, 3, 3, 0]
    assert [route(n, 640) for n in (256, 384, 512, 640, 1024)] == [0, 5, 5, 5, 0]
    assert [route(n, 1024) for n in (256, 384, 512, 1024)] == [0, 3, 3, 0]


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize(
    "length,depth,residual", [(128, 128, False), (200, 100, True), (256, 384, True), (448, 300, False), (512, 768, True), (640, 256, False)]
)
def test_accuracy(before, length, depth, residual) -> None:
    m, msa, mask, res = _case(before, length, depth, residual)
    gold = _call(copy.deepcopy(m).double(), msa.double(), mask, None if res is None else res.double())
    m.set_backend("cuda")
    old, new = (_call(m, msa, mask, res, r).double() for r in (0, 5))
    assert torch.isfinite(new).all()
    e_old, e_new = (old - gold).abs(), (new - gold).abs()
    print(
        f"L{length} S{depth}: rms {e_old.pow(2).mean().sqrt():.4e} -> {e_new.pow(2).mean().sqrt():.4e}, max {e_old.max():.4e} -> {e_new.max():.4e}"
    )
    assert float(e_new.pow(2).mean()) <= 1.01 * float(e_old.pow(2).mean())
    assert float(e_new.max()) <= 1.05 * float(e_old.max())


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("length,depth", [(256, 100), (320, 384), (512, 600), (384, 1100)])
@pytest.mark.parametrize("route", [-1, 0])
def test_depth_padding_is_bit_identical(before, length, depth, route, monkeypatch) -> None:
    m, msa, mask, res = _case(before, length, depth, True)
    m.set_backend("cuda")
    new = _call(m, msa, mask, res, route)
    monkeypatch.setattr(T, "DEPTH128_INFER", False)
    old = _call(m, msa, mask, res, route)
    if route == 0 or T._fused_route(torch.empty(length * 32, -(-depth // 128) * 128, device="meta")) == T._fused_route(
        torch.empty(length * 32, -(-depth // 256) * 256, device="meta")
    ):
        assert torch.equal(new, old)


@pytest.mark.parametrize("length,depth", [(256, 384), (512, 512)])
def test_graph_replay(length, depth) -> None:
    m, msa, mask, res = _case(True, length, depth, True)
    m.set_backend("cuda")
    other = _case(True, length, depth, True)[1].flip(1) * 0.5
    eager, eager2 = _call(m, msa, mask, res).clone(), _call(m, other, mask, res).clone()
    out: dict = {}

    def step():
        out["z"] = _call(m, msa, mask, res)

    step()
    graph = speed._capture(step, torch.cuda.Stream())
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out["z"], eager)
    msa.copy_(other)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out["z"], eager2)
