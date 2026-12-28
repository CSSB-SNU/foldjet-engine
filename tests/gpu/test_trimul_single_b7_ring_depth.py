"""H100 TriMul single-direction D128 training: the depth of the source -> consumer plane ring of ``single_b7/joint.cu`` (``rings`` of
``single_output/selection.json``) only changes when a plane is published, never what is computed: the packaged depth gives the output, input
gradient and every parameter gradient of depth 8 bit for bit, with the same float64 error, and a graph replay equals the eager step."""

import copy

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_single
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _module(outgoing, master):
    torch.manual_seed(0)
    m = TriangleMultiplication(128, outgoing=outgoing, p_drop=0.0, master_weights=master, backend="cuda").cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 128**-0.5) if p.dim() > 1 else p.normal_(1.0, 0.1)
    return m


def _inputs(batch, length):
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(batch, length, length, 128, device="cuda", generator=g).bfloat16().requires_grad_()
    mask = torch.rand(batch, length, device="cuda", generator=g) > 0.08
    return x, mask, torch.randn(batch, length, length, 128, device="cuda", generator=g).bfloat16()


def _step(m, x, mask, dy, forward=None):
    y = m(x, mask) if forward is None else forward(x, mask)
    return [y, *torch.autograd.grad(y, [x, *m.parameters()], dy)]


def _depth(monkeypatch, rings):
    packaged = h100_single.selection
    monkeypatch.setattr(h100_single, "selection", lambda n: {**packaged(n), "b7": {**packaged(n)["b7"], "rings": rings}})


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize("batch,length", [(1, 256), (2, 256), (1, 384), (1, 512)])
@pytest.mark.parametrize("outgoing", [True, False])
def test_ring_depth_is_bit_identical(outgoing, batch, length, master, monkeypatch) -> None:
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    m = _module(outgoing, master)
    x, mask, dy = _inputs(batch, length)
    served = [t.detach().clone() for t in _step(m, x, mask, dy)]
    if length == 256:
        gold_m = copy.deepcopy(m).double()
        gold = _step(gold_m, x.detach().double().requires_grad_(), mask, dy.double(), gold_m._forward_pytorch)
        for a, b in zip(served, gold, strict=True):
            assert ((a.double() - b).norm() / b.norm()).item() < 2e-2
    with monkeypatch.context() as mp:
        _depth(mp, 8)
        shallow = _step(m, x, mask, dy)
    for a, b in zip(served, shallow, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("outgoing", [True, False])
def test_graph_replay_equals_eager(outgoing) -> None:
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    m = _module(outgoing, True)
    x, mask, dy = _inputs(1, 384)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(2):
            eager = [t.detach().clone() for t in _step(m, x, mask, dy)]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = _step(m, x, mask, dy)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(out, eager, strict=True):
            assert torch.equal(a, b)
