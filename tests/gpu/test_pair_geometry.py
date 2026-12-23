"""PairGeometry: Genie 3's frames, quaternions and distance bins of the noisy trace in two kernels (modules/pair_geometry.py, kernels/pair_geometry)."""

import pytest
import torch

from foldjet_engine.modules.pair_geometry import PairGeometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

SHAPES = [(1, 8, 0), (2, 33, 5), (16, 102, 2), (3, 256, 40)]  # (B, N, masked tail)


def _inputs(b, n, tail, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    xl = torch.cumsum(torch.randn(b, n, 3, device="cuda", generator=g), dim=1) * 1.5
    i = torch.arange(n, device="cuda")
    left, right = (i - 1).clamp(min=0), (i + 1).clamp(max=n - 1)
    idx = lambda t: t[None].expand(b, -1).contiguous()  # noqa: E731
    mask = torch.ones(b, n, device="cuda")
    if tail:
        mask[:, n - tail :] = 0
    return xl, idx(i), idx(left), idx(right), mask


@pytest.mark.parametrize(("b", "n", "tail"), SHAPES)
def test_matches_the_reference_statements(b, n, tail):
    args = _inputs(b, n, tail)
    got = PairGeometry(backend="cuda")(*args)
    ref = PairGeometry()(*args)
    for name, g_, r_ in zip(("rots", "trans", "bins", "quat"), got, ref, strict=True):
        if name == "bins":
            assert torch.equal(g_, r_)
        else:
            assert (g_ - r_).abs().max() < 2e-5 * max(1.0, r_.abs().max().item()), name
    assert got[2].dtype == torch.int64 and got[3].shape == (b, n, n, 4)


def test_cuda_graph_capture_replays_the_eager_result():
    args = _inputs(2, 40, 3, seed=3)
    module = PairGeometry(backend="cuda")
    module(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module(*args)
    args[0].copy_(torch.cumsum(torch.randn_like(args[0]), 1) * 1.5)
    graph.replay()
    assert all(torch.equal(a, b) for a, b in zip(out, module(*args), strict=True))
