"""The token DiT attention kernels' producer / consumer register split (``RSPLIT=1``, the default) changes nothing but registers.

``attn_fwd`` / ``attn_dqb`` / ``attn_dkv`` / ``attn_dq`` hand the TMA producer a whole warpgroup that gives its registers back
(``setmaxnreg``), so the consumers no longer spill and ptxas no longer serialises their wgmma (C7512). The math, the order of every
accumulation and the precision are the same: every output of the default build is bit-identical to the ``RSPLIT=0`` build (one producer
warp, the launch allocation for every thread), here for the training forward (og + LSE), the backward (dQ + dbias, dK / dV) and the
single-sample dQ, with and without the key mask, at L 128 and 384 (a multiple of 64 and of 192) and 6 samples (two dbias groups).
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

H, D = 16, 48
DM = H * D


def _inputs(A: int, L: int, masked: bool):
    g = torch.Generator(device="cuda").manual_seed(7)

    def r(*s, sc=1.0):
        return (torch.randn(*s, device="cuda", generator=g) * sc).to(torch.bfloat16)

    q, k, v, dob = r(A * L, DM), r(A * L, DM), r(A * L, DM), r(A * L, DM, sc=0.1)
    qs = (q.float() * (1.4426950408889634 / 48**0.5)).to(torch.bfloat16).contiguous()
    bias = r(H, L, L, sc=0.5)
    km = None
    if masked:
        km = torch.zeros(A, L, device="cuda")
        km[:, -L // 4 :] = -1e30
    qkvg = r(A * L, 4 * DM)
    return qs, k, v, dob, bias, km, qkvg


def _run(kind: str, defs: tuple[str, ...], A: int, L: int, masked: bool):
    from foldjet_engine.kernels.augmented_attention.cuda import _ext, dqb_chunks

    qs, k, v, dob, bias, km, qkvg = _inputs(A, L, masked)
    lse = torch.empty(A, H, L, device="cuda")
    og = torch.empty(A * L, DM, dtype=torch.bfloat16, device="cuda")
    _ext("attn_fwd", defs).attn_fwd_og(qs, k, v, bias, km, qkvg, og, lse)
    if kind == "fwd":
        return og, lse
    dd = (dob.float().view(A, L, H, D) * og.float().view(A, L, H, D)).sum(-1).permute(0, 2, 1).contiguous()
    if kind == "dqb":
        dq = torch.empty(A * L, DM, device="cuda")
        dbc = torch.empty(dqb_chunks(A, H, L), H, L, L, device="cuda")
        _ext("attn_dqb", defs).attn_dqb(qs, k, v, dob, bias, km, lse, dd, dq, dbc)
        return dq, dbc.sum(0)
    if kind == "dkv":
        dk, dv, db = torch.empty(A * L, DM, device="cuda"), torch.empty(A * L, DM, device="cuda"), torch.zeros(H, L, L, device="cuda")
        _ext("attn_dkv", ("DBIAS=0", *defs)).attn_dkv(qs, k, v, dob, bias, km, lse, dd, dk, dv, db)
        return dk, dv
    dq = torch.empty(A * L, DM, device="cuda")
    nwg = () if L % 192 == 0 else ("NWG=2",)
    _ext("attn_dq", (*nwg, *defs)).attn_dq(qs, k, v, dob, bias, km, lse, dd, dq)
    return (dq,)


@pytest.mark.parametrize("kind", ["fwd", "dqb", "dkv", "dq"])
@pytest.mark.parametrize("L,A", [(128, 6), (384, 6)])
@pytest.mark.parametrize("masked", [False, True])
def test_rsplit_is_bit_identical(kind: str, L: int, A: int, masked: bool):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 (sm_90a) only")
    new = _run(kind, (), A, L, masked)
    old = _run(kind, ("RSPLIT=0",), A, L, masked)
    for a, b in zip(new, old, strict=True):
        assert torch.isfinite(a).all()
        assert torch.equal(a, b)
