"""ReducedPairAttention: the reduced IPA's pair-bias attention and pair read-out in one pass (modules/reduced_pair_attention.py, kernels/reduced_pair_attention)."""

import pytest
import torch

from foldjet_engine.modules.reduced_pair_attention import INF, ReducedPairAttention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

SHAPES = [(1, 16, 0), (2, 30, 3), (1, 7, 0), (2, 80, 10), (16, 144, 30), (3, 48, 0), (2, 528, 200), (1, 400, 40), (4, 288, 0), (2, 384, 50)]  # (B, N, masked tail)


def _inputs(b, n, tail, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda *s, sc=1.0: torch.randn(*s, device="cuda", generator=g) * sc  # noqa: E731
    mask = torch.ones(b, n, device="cuda")
    if tail:
        mask[:, n - tail :] = 0
    return mk(b, n, 12, 16), mk(b, n, 384), mk(b, n, n, 128), mk(12, 128, sc=128**-0.5), mk(12, sc=0.1), mask


def _fp64(q, kv, z, w, bias, mask):
    q, kv, z, w, bias, mask = (t.double() for t in (q, kv, z, w, bias, mask))
    k, v = kv[..., :192].reshape(*kv.shape[:2], 12, 16), kv[..., 192:].reshape(*kv.shape[:2], 12, 16)
    a = torch.einsum("bihc,bjhc->bhij", q, k) * (1 / 32) ** 0.5 + 0.5**0.5 * (z @ w.T + bias).permute(0, 3, 1, 2)
    a = torch.softmax(a + INF * (mask[:, None, :, None] * mask[:, None, None, :] - 1), dim=-1)
    o = torch.einsum("bhij,bjhc->bihc", a, v).reshape(*q.shape[:2], -1)
    return torch.cat([o, torch.matmul(a.permute(0, 2, 1, 3), z).reshape(*q.shape[:2], -1)], -1)


@pytest.mark.parametrize(("b", "n", "tail"), SHAPES)
def test_accuracy_against_float64_and_the_reference(b, n, tail):
    args = _inputs(b, n, tail)
    got = ReducedPairAttention(backend="cuda")(*args)
    ref = ReducedPairAttention()(*args)
    want = _fp64(*args)
    valid = args[5].bool()
    keep = valid[:, :, None].expand_as(got)  # rows of masked queries are read by nothing
    scale = want[keep].abs().max()
    err_cuda = (got.double() - want)[keep]
    err_ref = (ref.double() - want)[keep]
    assert err_cuda.abs().max() < 1e-5 * scale + 1e-6
    assert err_cuda.square().mean().sqrt() <= 2 * err_ref.square().mean().sqrt() + 1e-7


def test_cuda_graph_capture_replays_the_eager_result():
    args = _inputs(2, 48, 5, seed=3)
    module = ReducedPairAttention(backend="cuda")
    module(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module(*args)
    args[2].copy_(torch.randn_like(args[2]))
    graph.replay()
    assert torch.equal(out, module(*args))


def test_refuses_what_it_does_not_cover():
    q, kv, z, w, bias, mask = _inputs(1, 16, 0)
    with pytest.raises(Exception, match="fp32|inference"):
        ReducedPairAttention(backend="cuda")(q.double(), kv, z, w, bias, mask)


def test_q_and_kv_as_slices_of_one_projection():
    b, n = 2, 40
    q, kv, z, w, bias, mask = _inputs(b, n, 4, seed=7)
    qkv = torch.cat([q.reshape(b, n, 192), kv], -1)  # [B, N, 576]: the token's q then k then v
    sliced = ReducedPairAttention(backend="cuda")(qkv[..., :192].view(b, n, 12, 16), qkv[..., 192:], z, w, bias, mask)
    packed = ReducedPairAttention(backend="cuda")(q, kv, z, w, bias, mask)
    assert torch.equal(sliced, packed)


@pytest.mark.parametrize(("b", "n"), [(1, 17), (2, 80), (4, 288), (1, 528), (2, 384)])
def test_cta_row_counts_are_bit_identical(b, n):
    """1, 2 and 4 query rows a CTA (and the automatic choice) compute every row with the same arithmetic."""
    import math

    from foldjet_engine.kernels.reduced_pair_attention import cuda as K

    q, kv, z, w, bias, mask = _inputs(b, n, n // 8)
    ext = K._device_ext(z.device)  # noqa: SLF001
    outs = {r: ext.forward(q, kv, z, w, bias, mask, math.sqrt(1 / 32), math.sqrt(0.5), INF, 0, r) for r in (0, 1, 2, 4)}
    for r in (1, 2, 4):
        assert torch.equal(outs[r], outs[0]), r
