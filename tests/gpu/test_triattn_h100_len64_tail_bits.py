"""H100 TriangleAttention training cores at odd 64-multiples.  Forward: the tail tiles run in full (T64_SKIPK=0, T64_SKIPQ=0: the default); the dead keys / queries
of a half-empty tail tile carry bias -inf (p = 0) or are never stored, so the default must equal the skipping builds (T64_SKIPK=1, T64_SKIPQ=1) bit for bit (out / lse / gate-u).
Backward: the 64-key tail runs as 4-row tail tasks; dk / dv / dq / dbias against an fp64 reference, over odd lengths and pair-row counts that are not multiples of the row blocks."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

H, D = 4, 32


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(S: int, N: int):
    g = torch.Generator(device="cuda").manual_seed(S + N)
    mk = lambda: torch.randn(1, N, S, H, D, device="cuda", generator=g).bfloat16()
    q, k, v, do, gate = mk(), mk(), mk(), mk(), mk()
    bias = torch.randn(1, H, S, S, device="cuda", generator=g).bfloat16() * 3
    bias[..., S - 5 :] = float("-inf")  # masked keys
    return q, k, v, do, gate, t64.pad_bias(bias)


@pytest.mark.parametrize("S", [64, 192, 320, 448])
@pytest.mark.parametrize("N", [None, -3, 5])
def test_forward_tail_in_full_equals_skipping(S: int, N: int | None) -> None:
    _needs_h100()
    n = S if N is None else S + N if N < 0 else N
    q, k, v, _, gate, sb = _inputs(S, n)
    full = t64._core_bf16(("T64_SKIPK=0", "T64_SKIPQ=0"))
    skip = t64._core_bf16(("T64_SKIPK=1", "T64_SKIPQ=1"))
    a = full.triattn_fwd(q, k, v, sb, D**-0.5, True, gate, True)
    b = skip.triattn_fwd(q, k, v, sb, D**-0.5, True, gate, True)
    for i in (0, 1, 3):  # out, lse, u
        assert torch.equal(a[i], b[i])
    assert a[2].tolist() == b[2].tolist()  # the telemetry flags


@pytest.mark.parametrize("S", [64, 192, 320, 448])
@pytest.mark.parametrize("N", [None, -3, 5])
def test_backward_tail_tasks_match_fp64(S: int, N: int | None) -> None:
    """dK / dV / dQ / dbias at S % 128 == 64: the last 64 keys run as 4-row tail tasks (any N, including N % 4 != 0) next to the full key tiles."""
    _needs_h100()
    n = S if N is None else S + N if N < 0 else N
    q, k, v, do, _, sb = _inputs(S, n)
    o, lse, _, _ = t64._core_bf16().triattn_fwd(q, k, v, sb, D**-0.5, True)
    delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    e = t64._bwd()
    dk, dv = e.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D**-0.5)
    db = torch.zeros(1, H, S, S, device="cuda")
    dq = e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D**-0.5, db, None)
    # fp64 reference: logits = scale (q . k + sbias), rows (n, h) attend over the S keys
    qd, kd, vd, dod = (t.double().requires_grad_() for t in (q, k, v, do))
    bias = sb[..., :S].double().requires_grad_()  # [1, H, S, S]
    s = torch.einsum("bnqhd,bnkhd->bnhqk", qd, kd) * D**-0.5 + bias[:, None] * D**-0.5
    od = torch.einsum("bnhqk,bnkhd->bnqhd", torch.softmax(s, -1), vd)
    od.backward(dod)
    for name, got, ref in (("dk", dk, kd.grad), ("dv", dv, vd.grad), ("dq", dq, qd.grad), ("dbias", db, bias.grad / D**-0.5)):
        err = ((got.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert err < 3e-2, (name, err)
