"""``attn_dqb`` (H100 token DiT attention backward, dQ + dbias): exactness of the shared-memory dbias chain and its load / add / store.

Against fp64 on the very operands the kernel reads (bf16 q, k, v, dO, bias; fp32 LSE, D): dbias, an fp32 sum of fp32 terms, is good to about
1e-6; dQ carries the bf16 rounding of dS (the tensor core's operand). The partial dbias buffers are handed over full of NaN: the kernel
writes every element. Lengths include one and two key blocks (fewer than the dbias ring's three tiles) and an odd multiple of 64.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

LOG2E = 1.4426950408889634


def _case(H: int, D: int, A: int, L: int, masked: bool):
    g = torch.Generator(device="cuda").manual_seed(11)

    def r(*s, sc=1.0):
        return (torch.randn(*s, device="cuda", generator=g) * sc).to(torch.bfloat16)

    q, k, v, dob = r(A * L, H * D, sc=LOG2E / D**0.5), r(A * L, H * D), r(A * L, H * D), r(A * L, H * D, sc=0.1)
    bias = r(H, L, L, sc=0.5)
    km = None
    if masked:
        km = torch.zeros(A, L, device="cuda")
        km[:, L - L // 4 :] = -1e30

    def heads(t):
        return t.double().view(A, L, H, D).transpose(1, 2)

    s = heads(q) @ heads(k).transpose(2, 3) + bias.double()
    if km is not None:
        s = s + km.double()[:, None, None]
    lse = (torch.logsumexp(s / LOG2E, -1) * LOG2E).float()
    p = torch.exp2(s - lse.double()[..., None])
    dp = heads(dob) @ heads(v).transpose(2, 3)
    dd = (p * dp).sum(-1).float()
    ds = p * (dp - dd.double()[..., None])
    dq = ((ds @ heads(k)) / D**0.5).transpose(1, 2).reshape(A * L, H * D)
    return (q, k, v, dob, bias, km, lse, dd), dq, ds.sum(0)


def _rel(a, b):
    return float((a.double() - b).norm() / b.norm())


@pytest.mark.parametrize("H,D", [(16, 48), (24, 32), (12, 64)])
@pytest.mark.parametrize("L,A", [(64, 6), (128, 12), (192, 6), (384, 6)])
@pytest.mark.parametrize("masked", [False, True])
def test_dqb_against_fp64(H: int, D: int, L: int, A: int, masked: bool):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 (sm_90a) only")
    from foldjet_engine.kernels.augmented_attention.cuda import _ext, dqb_chunks, dqb_sum, fwd_defs

    ops, dq_ref, db_ref = _case(H, D, A, L, masked)
    ext = _ext("attn_dqb", fwd_defs(H, D))
    dqs = []
    for c in sorted({1, 2, dqb_chunks(A, H, L)}):
        dq = torch.full((A * L, H * D), float("nan"), device="cuda")
        dbc = torch.full((c, H, L, L), float("nan"), device="cuda")
        ext.attn_dqb(*ops, dq, dbc)
        assert _rel(dqb_sum(dbc), db_ref) < 2e-6
        assert _rel(dq, dq_ref) < 3e-3
        dqs.append(dq)
    assert all(torch.equal(dqs[0], x) for x in dqs[1:])


def test_graph_replay_and_repeat_are_bit_identical():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 (sm_90a) only")
    from foldjet_engine.kernels.augmented_attention.cuda import _ext, dqb_chunks

    A, L = 48, 256
    ops, _, _ = _case(16, 48, A, L, True)
    ext = _ext("attn_dqb", ())
    dq = torch.empty(A * L, 768, device="cuda")
    dbc = torch.empty(dqb_chunks(A, 16, L), 16, L, L, device="cuda")
    ext.attn_dqb(*ops, dq, dbc)
    eager = dq.clone(), dbc.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ext.attn_dqb(*ops, dq, dbc)
    for _ in range(10):
        dq.fill_(float("nan"))
        dbc.fill_(float("nan"))
        graph.replay()
        assert torch.equal(dq, eager[0])
        assert torch.equal(dbc, eager[1])


def test_chunks_are_the_fewest_waves():
    from foldjet_engine.kernels.augmented_attention.cuda import dqb_chunks

    assert [dqb_chunks(48, 16, L) for L in (256, 384, 512, 768)] == [2, 4, 1, 4]
    assert dqb_chunks(3, 16, 384) == 1
