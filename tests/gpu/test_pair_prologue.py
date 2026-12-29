"""PairPrologueCast: the fused ``chain + (left_i + right_j)`` and its bf16 cast (modules/pair_prologue.py, kernels/pair_prologue)."""

import pytest
import torch

from foldjet_engine.modules.pair_prologue import PairPrologueCast

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

SHAPES = [(1, 16, 128), (2, 80, 128), (16, 144, 128), (3, 48, 64), (4, 33, 8)]


def _inputs(b, n, c, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda *s: torch.randn(*s, device="cuda", generator=g)
    return mk(b, n, n, c), mk(b, n, c), mk(b, n, c)


@pytest.mark.parametrize(("b", "n", "c"), SHAPES)
def test_bit_identical_to_unfused(b, n, c):
    chain, left, right = _inputs(b, n, c)
    new, cast = PairPrologueCast(c, backend="cuda")(chain, left, right)
    want = chain + (left[:, :, None, :] + right[:, None, :, :])
    assert torch.equal(new, want)
    assert cast.dtype == torch.bfloat16
    assert torch.equal(cast, want.to(torch.bfloat16))


def test_accuracy_against_float64():
    chain, left, right = _inputs(4, 64, 128, seed=1)
    new, cast = PairPrologueCast(128, backend="cuda")(chain, left, right)
    ref = chain.double() + (left.double()[:, :, None, :] + right.double()[:, None, :, :])
    err = (new.double() - ref).abs()
    scale = ref.abs().max()  # measured 7.2e-7 max on values up to ~5: 1-2 fp32 ulp of the sum; the bound is 2^-22 of the largest value
    assert err.max() < 2**-22 * scale and err.square().mean().sqrt() < 2**-25 * scale
    assert (cast.double() - ref).abs().max() < 2 ** -7 * ref.abs().max()  # one bf16 rounding


def test_no_cast_and_backward():
    chain, left, right = (t.requires_grad_() for t in _inputs(2, 32, 128, seed=2))
    new, cast = PairPrologueCast(128, backend="cuda")(chain, left, right, False)
    assert cast is None
    weight = torch.randn_like(new)
    (new * weight).sum().backward()
    assert torch.equal(chain.grad, weight)
    assert torch.allclose(left.grad, weight.sum(2), atol=1e-4)
    assert torch.allclose(right.grad, weight.sum(1), atol=1e-4)


def test_cuda_graph_capture_replays_the_eager_result():
    chain, left, right = _inputs(2, 48, 128, seed=3)
    module = PairPrologueCast(128, backend="cuda")
    module(chain, left, right)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        new, cast = module(chain, left, right)
    chain.copy_(torch.randn_like(chain))
    graph.replay()
    want = chain + (left[:, :, None, :] + right[:, None, :, :])
    assert torch.equal(new, want) and torch.equal(cast, want.to(torch.bfloat16))
