"""H100 TriangleAttention, 32-channel heads: the training forward core (``triattn_sm90.cu``).  From 512 tokens on its softmax offset is
speculative (the maximum of the row's first finite key tile), and a task whose row sums leave the range is recomputed with the exact
offset by the CTA that ran it.  Checked: output and log-sum-exp against fp64, bit-equality with the exact form where both use the same
offset, the recomputed tasks, masked key tiles, an odd number of pair rows, the gate, and a graph replay against the eager call."""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

H, D = 4, 32
SCALE = D**-0.5
KINDS = ["plain", "wide", "spike", "first_tile_masked", "all_masked"]


def _core(defs: tuple[str, ...] = ()):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90

    return h100_sm90._core(2, defs)


def _inputs(L: int, N: int, B: int, kind: str):
    g = torch.Generator(device="cuda").manual_seed(L + N)
    q, k, v, gate = (torch.randn(B, N, L, H, D, device="cuda", generator=g).bfloat16() for _ in range(4))
    bias = torch.randn(B, H, L, L, device="cuda", generator=g)
    if kind == "wide":
        bias *= 30
    elif kind == "spike":  # a logit no first-tile offset can absorb, in the last tile
        bias[:, :, ::7, L - 40] += 400
    elif kind == "first_tile_masked":
        bias[..., :128] = float("-inf")
    elif kind == "all_masked":
        bias[:] = float("-inf")
    return q, k, v, (bias / SCALE).bfloat16(), gate


def _gold(q, k, v, sbias):
    s = (torch.einsum("bnshd,bnthd->bnhst", q.double(), k.double()) + sbias.double()[:, None]) * SCALE
    lse = torch.logsumexp(s, -1) / torch.log(torch.tensor(2.0, dtype=torch.float64))
    return torch.einsum("bnhst,bnthd->bnshd", torch.softmax(s, -1).nan_to_num(0.0), v.double()), lse


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("L,N,B", [(256, 5, 2), (384, 4, 1), (512, 5, 2), (768, 4, 1)])
def test_core_against_fp64(L: int, N: int, B: int, kind: str) -> None:
    core = _core()
    q, k, v, sbias, gate = _inputs(L, N, B, kind)
    redone = core.triattn_fwd(q, k, v, sbias, SCALE, True)[2].clone()
    out, lse, flags, _ = core.triattn_fwd(q, k, v, sbias, SCALE, True)
    redone = int(flags[1] - redone[1])
    g_out, g_lse = _gold(q, k, v, sbias)
    assert torch.isfinite(out).all()
    if kind == "all_masked":
        assert not out.any()
    else:
        assert torch.isfinite(lse).all()
        # no worse than the form with the maximum of every tile (whose error is the bf16 rounding of the operands and of p)
        exact = _core(("TA_SPEC=0",)).triattn_fwd(q, k, v, sbias, SCALE, True)
        err, ref_err = (out.double() - g_out).abs(), (exact[0].double() - g_out).abs()
        assert err.pow(2).mean().sqrt() <= 1.01 * ref_err.pow(2).mean().sqrt()
        assert err.max() <= 1.1 * ref_err.max()
        assert err.pow(2).mean().sqrt() < (1.4e-3 if kind == "wide" else 4.5e-4)
        assert (lse.double() - g_lse).abs().max() < 7e-3
    if kind == "spike" and L >= 512:
        assert redone == B * H * ((N + 1) // 2) * (L // 128), "every task holds a spiked query"
    elif L < 512 or kind != "wide":
        assert redone == 0
    # with the gate: the same output, and u = sigmoid(gate) o out rounded once from the bf16 output
    o2, _, _, u = core.triattn_fwd(q, k, v, sbias, SCALE, True, gate, True)
    assert torch.equal(o2, out)
    ref = torch.sigmoid(gate.double()) * out.double()
    assert ((u.double() - ref).abs() <= ref.abs() * 2.0**-8 + 1e-30).all()


@pytest.mark.parametrize("kind", ["plain", "spike", "first_tile_masked"])
def test_speculative_offset_keeps_the_bits(kind: str) -> None:
    q, k, v, sbias, _ = _inputs(512, 6, 1, kind)
    a = _core().triattn_fwd(q, k, v, sbias, SCALE, True)
    b = _core(("TA_SPEC=0",)).triattn_fwd(q, k, v, sbias, SCALE, True)
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])


@pytest.mark.parametrize("L", [256, 512])
@pytest.mark.parametrize("kind", ["plain", "wide", "spike"])
def test_graph_replay_equals_eager(L: int, kind: str) -> None:
    core = _core()
    q, k, v, sbias, _ = _inputs(L, 64, 1, kind)  # enough tasks for the dynamic schedule
    q0 = torch.zeros_like(q)
    eager = [t.clone() for t in core.triattn_fwd(q, k, v, sbias, SCALE, True)[:2]]
    core.triattn_fwd(q0, k, v, sbias, SCALE, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = core.triattn_fwd(q0, k, v, sbias, SCALE, True)[:2]
    q0.copy_(q)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out[0], eager[0])
        assert torch.equal(out[1], eager[1])
