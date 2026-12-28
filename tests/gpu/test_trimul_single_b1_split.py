"""H100 TriMul single-direction D128 training: the warp-specialised B1 kernel (``single_b1_split``: two GEMM and two LayerNorm warpgroups, two
tiles in flight) keeps the serial kernel's per-element arithmetic and accumulation orders, so dGate, dTri and every parameter gradient are
BIT-IDENTICAL to ``single_b1``'s; the module's gradients are as close to the float64 gold, and a captured graph replays the eager result."""

import copy

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_single_output as SO
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


@pytest.fixture(autouse=True)
def _h100():
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _module(outgoing, master, length, batch, p_drop):
    torch.manual_seed(0)
    m = TriangleMultiplication(128, outgoing=outgoing, p_drop=p_drop, master_weights=master, backend="cuda").cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 128**-0.5) if p.dim() > 1 else p.normal_(1.0, 0.1)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(batch, length, length, 128, device="cuda", generator=g).bfloat16().requires_grad_()
    mask = torch.rand(batch, length, device="cuda", generator=g) > 0.08
    dy = torch.randn(batch, length, length, 128, device="cuda", generator=g).bfloat16()
    return m, x, mask, dy


def _run(m, x, mask, dy, forward=None):
    y = m(x, mask) if forward is None else forward(m, x, mask)
    return [y.detach(), *torch.autograd.grad(y, [x, *m.parameters()], dy)]


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize(("length", "batch"), [(128, 1), (256, 1), (256, 2), (384, 1), (512, 1), (768, 1)])
@pytest.mark.parametrize("outgoing", [True, False])
def test_split_b1_is_bit_identical_to_the_serial_kernel(outgoing, length, batch, master, monkeypatch) -> None:
    m, x, mask, dy = _module(outgoing, master, length, batch, 0.25)
    runs = []
    for split in (True, False):
        monkeypatch.setattr(SO, "ROLE_SPLIT", split)
        torch.manual_seed(3)  # the same dropout rows
        runs.append(_run(m, x, mask, dy))
    for i, (a, b) in enumerate(zip(*runs, strict=True)):
        assert torch.isfinite(a).all(), i
        assert torch.equal(a, b), i


@pytest.mark.parametrize("outgoing", [True, False])
def test_split_b1_matches_the_float64_gold(outgoing, monkeypatch) -> None:
    m, x, mask, dy = _module(outgoing, True, 256, 1, 0.0)
    gold_m = copy.deepcopy(m).double()
    gx = x.detach().double().requires_grad_()
    gold = _run(gold_m, gx, mask, dy.double(), lambda mod, xx, mk: mod._forward_pytorch(xx, mk))
    errs = []
    for split in (True, False):
        monkeypatch.setattr(SO, "ROLE_SPLIT", split)
        errs.append([((a.double() - g).abs().max() / g.abs().max()).item() for a, g in zip(_run(m, x, mask, dy), gold, strict=True)])
    print("ACC split / serial max|e|/max|gold|", " ".join(f"{a:.2e}/{b:.2e}" for a, b in zip(*errs, strict=True)))
    for new, old in zip(*errs, strict=True):
        assert new <= 1.25 * old + 1e-5


@pytest.mark.parametrize("outgoing", [True, False])
def test_split_b1_graph_replay_equals_eager(outgoing) -> None:
    m, x, mask, dy = _module(outgoing, True, 256, 1, 0.0)
    for _ in range(2):
        eager = [t.clone() for t in _run(m, x, mask, dy)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(m, x, mask, dy)
    for _ in range(2):
        for t in out:
            t.zero_()
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(out, eager, strict=True):
            assert torch.equal(a, b)
