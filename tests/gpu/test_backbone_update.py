"""BackboneFrameUpdate: a structure layer's frame update in one kernel (modules/backbone_update.py, kernels/backbone_update)."""

import pytest
import torch

from foldjet_engine.modules.backbone_update import BackboneFrameUpdate

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

SHAPES = [(1, 4, 384), (2, 17, 384), (16, 102, 384), (3, 48, 128), (2, 515, 512)]  # (B, N, Cs)


def _inputs(b, n, c, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda *s, sc=1.0: torch.randn(*s, device="cuda", generator=g) * sc  # noqa: E731
    rots, _ = torch.linalg.qr(mk(b, n, 3, 3))
    return mk(b, n, c), mk(6, c, sc=c**-0.5), mk(6, sc=0.1), rots.contiguous(), mk(b, n, 3, sc=10.0)


def _fp64(s, w, bias, rots, trans):
    s, w, bias, rots, trans = (t.double() for t in (s, w, bias, rots, trans))
    out = BackboneFrameUpdate(backend="pytorch")(s, w, bias, rots, trans)
    return out


@pytest.mark.parametrize(("b", "n", "c"), SHAPES)
def test_accuracy_against_float64_and_the_reference(b, n, c):
    args = _inputs(b, n, c)
    got = BackboneFrameUpdate(c, backend="cuda")(*args)
    ref = BackboneFrameUpdate(c)(*args)
    want = _fp64(*args)
    for g_, r_, w_ in zip(got, ref, want, strict=True):
        err_cuda = (g_.double() - w_).abs()
        err_ref = (r_.double() - w_).abs()
        assert err_cuda.max() < 1e-5 * w_.abs().max() + 1e-6
        assert err_cuda.square().mean().sqrt() <= 2 * err_ref.square().mean().sqrt() + 1e-7


def test_cuda_graph_capture_replays_the_eager_result():
    args = _inputs(2, 48, 384, seed=3)
    module = BackboneFrameUpdate(384, backend="cuda")
    module(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module(*args)
    args[0].copy_(torch.randn_like(args[0]))
    graph.replay()
    want = module(*args)
    assert all(torch.equal(a, b) for a, b in zip(out, want, strict=True))


def test_refuses_what_it_does_not_cover():
    s, w, bias, rots, trans = _inputs(1, 8, 384)
    with pytest.raises(Exception, match="fp32|inference"):
        BackboneFrameUpdate(backend="cuda")(s.double(), w, bias, rots, trans)
