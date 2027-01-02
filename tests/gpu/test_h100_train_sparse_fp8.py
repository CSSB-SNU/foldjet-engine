"""H100 (sm_90a) GPU tests for training backward optimizations:
- Key-owned windowed single-pass TriAttn backward (triattn_bwd_qkv_win_sm90)
- Bias-guided block-sparse single-pass TriAttn training forward & backward (FJE_TRIATTN_SPARSE_TOPK)
- Delayed-scaled FP8 (e4m3) TriMul contraction forward & backward (FJE_TRIMUL_FP8)
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as tm_s
from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig
from foldjet_engine.modules.triangle import TriangleMultiplication


def _is_h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


pytestmark = pytest.mark.skipif(not _is_h100(), reason="Requires H100 (sm_90)")


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).norm() / (b.detach().double().norm() + 1e-12))


@pytest.mark.parametrize("L,K", [(256, 2), (256, 4), (512, 2)])
@pytest.mark.parametrize("seed", [0, 7])
def test_triattn_sparse_fwd_bwd_fp64_oracle(L: int, K: int, seed: int):
    torch.manual_seed(seed)
    sp = hs._bwd_qkv_sparse()
    q = torch.randn(1, L, L, 4, 32, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    do = torch.randn_like(q)
    sbias = torch.randn(1, 4, L, L, device="cuda", dtype=torch.bfloat16)

    ak, nak, aq, naq = sp.select_sparse_tiles(sbias, K)
    o_sp, lse_sp = sp.triattn_fwd_sparse(q, k, v, sbias, 32**-0.5, ak, nak)
    delta_sp = (o_sp.float() * do.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    db_sp = torch.empty(1, 4, L, L, device="cuda", dtype=torch.float32)
    dq_sp, dk_sp, dv_sp = sp.triattn_bwd_qkv_sparse(q, k, v, sbias, do, lse_sp, delta_sp, 32**-0.5, aq, naq, db_sp, True)

    assert o_sp.isfinite().all() and lse_sp.isfinite().all()
    assert dq_sp.isfinite().all() and dk_sp.isfinite().all() and dv_sp.isfinite().all() and db_sp.isfinite().all()

    T = L // 64
    mask_t = torch.zeros(1, 4, T, T, device="cuda", dtype=torch.bool)
    for h in range(4):
        for qt in range(T):
            for j in range(int(nak[0, h, qt].item())):
                mask_t[0, h, qt, int(ak[0, h, qt, j].item())] = True
    mask_full = mask_t.repeat_interleave(64, dim=2).repeat_interleave(64, dim=3)
    sbias_m = torch.where(mask_full, sbias.double(), torch.full((1, 4, L, L), -1e9, device="cuda", dtype=torch.float64))

    rows = [0, L - 1]  # Verify both first row and tail row (N % 3 != 0)
    q64 = q[0, rows].double().transpose(1, 2).requires_grad_(True)
    k64 = k[0, rows].double().transpose(1, 2).requires_grad_(True)
    v64 = v[0, rows].double().transpose(1, 2).requires_grad_(True)
    b64 = sbias_m[0].unsqueeze(0).expand(len(rows), -1, -1, -1)
    att = torch.softmax((q64 @ k64.transpose(-1, -2) + b64) * (32**-0.5), dim=-1)
    o64 = (att @ v64).transpose(1, 2)
    o64.backward(do[0, rows].double())

    assert _rel_err(o_sp[0, rows], o64) < 5e-3
    assert _rel_err(dq_sp[0, rows], q64.grad.transpose(1, 2)) < 1e-2
    assert _rel_err(dk_sp[0, rows], k64.grad.transpose(1, 2)) < 1e-2
    assert _rel_err(dv_sp[0, rows], v64.grad.transpose(1, 2)) < 1e-2


@pytest.mark.parametrize("outgoing", [True, False])
def test_trimul_fp8_delayed_fwd_bwd(outgoing: bool):
    torch.manual_seed(123 + int(outgoing))
    L = 512
    mod = TriangleMultiplication(d_pair=128, d_hidden=128, outgoing=outgoing, p_drop=0.0, backend="cuda").to(
        "cuda", torch.bfloat16
    )
    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)

    z0 = torch.randn(1, L, L, 128, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, L, device="cuda", dtype=torch.bool)
    dz = torch.randn_like(z0)

    old_fp8 = tm_s.TRIMUL_FP8
    try:
        tm_s.TRIMUL_FP8 = False
        z_ref = z0.clone().requires_grad_(True)
        for p in mod.parameters():
            p.grad = None
        out_ref = mod(z_ref, mask)
        out_ref.backward(dz)
        dz_ref = z_ref.grad.clone()

        tm_s.TRIMUL_FP8 = True
        for _ in range(3):  # step 0 calibrates, steps 1-2 test delayed scale update
            z_fp8 = z0.clone().requires_grad_(True)
            for p in mod.parameters():
                p.grad = None
            out_fp8 = mod(z_fp8, mask)
            out_fp8.backward(dz)

        assert out_fp8.isfinite().all() and z_fp8.grad.isfinite().all()
        assert _rel_err(out_fp8, out_ref) < 3e-2
        assert _rel_err(z_fp8.grad, dz_ref) < 3e-2
    finally:
        tm_s.TRIMUL_FP8 = old_fp8


def test_pairformer_block_sparse_fp8_training_step():
    torch.manual_seed(0)
    L = 512
    old_sp, old_fp8 = hs.SPARSE_TOPK, tm_s.TRIMUL_FP8
    try:
        hs.SPARSE_TOPK = 2
        tm_s.TRIMUL_FP8 = True
        cfg = PairformerConfig(d_pair=128, p_drop=0.0)
        block = PairformerBlock(cfg, backend="cuda").to("cuda", torch.bfloat16)
        z = torch.randn(1, L, L, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        mask = torch.ones(1, L, device="cuda", dtype=torch.bool)
        dz = torch.randn_like(z)

        for _ in range(2):
            z.grad = None
            for p in block.parameters():
                p.grad = None
            out = block(z, mask)
            out.backward(dz)
            assert out.isfinite().all()
            assert z.grad is not None and z.grad.isfinite().all()
            for p in block.parameters():
                if p.requires_grad:
                    assert p.grad is not None and p.grad.isfinite().all()
    finally:
        hs.SPARSE_TOPK = old_sp
        tm_s.TRIMUL_FP8 = old_fp8


def test_pairformer_boundary_c_train_fusion_bit_exact():
    from foldjet_engine.kernels.integrations import pair_block_h100_sm90 as pb

    torch.manual_seed(17)
    L = 256
    cfg = PairformerConfig(d_pair=128, p_drop=0.0)
    blk = PairformerBlock(cfg, backend="cuda").to("cuda", torch.bfloat16)
    with torch.no_grad():
        for p in blk.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)
    z0 = torch.randn(1, L, L, 128, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, L, device="cuda", dtype=torch.bool)
    dz = torch.randn_like(z0)

    old_tf, old_sp, old_fp8 = pb.TRAIN_FUSE, hs.SPARSE_TOPK, tm_s.TRIMUL_FP8
    try:
        hs.SPARSE_TOPK = 0
        tm_s.TRIMUL_FP8 = False

        pb.TRAIN_FUSE = False
        z_ref = z0.clone().requires_grad_(True)
        blk.zero_grad()
        out_ref = blk(z_ref, mask)
        out_ref.backward(dz)
        dz_ref = z_ref.grad.clone()

        pb.TRAIN_FUSE = True
        z_f = z0.clone().requires_grad_(True)
        blk.zero_grad()
        out_f = blk(z_f, mask)
        out_f.backward(dz)

        assert torch.equal(out_f, out_ref), "Boundary C training fusion forward must be bit-exact"
        assert _rel_err(z_f.grad, dz_ref) < 1e-2
    finally:
        pb.TRAIN_FUSE = old_tf
        hs.SPARSE_TOPK = old_sp
        tm_s.TRIMUL_FP8 = old_fp8


def test_miniworld_bidir_trimul_lt_and_fp8_training():
    from foldjet_engine.modules.triangle import BidirectionalTriangleMultiplication

    torch.manual_seed(23)
    L = 512
    cfg = PairformerConfig(d_pair=128, p_drop=0.0, bidirectional_trimul=True, use_triangle_attention=False)
    blk = PairformerBlock(cfg, backend="cuda").to("cuda", torch.bfloat16)
    z0 = torch.randn(1, L, L, 128, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, L, device="cuda", dtype=torch.bool)
    dz = torch.randn_like(z0)

    old_fp8 = tm_s.TRIMUL_FP8
    try:
        tm_s.TRIMUL_FP8 = False
        z = z0.clone().requires_grad_(True)
        blk.zero_grad()
        out = blk(z, mask)
        out.backward(dz)
        assert out.isfinite().all() and z.grad.isfinite().all()
        for p in blk.parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all()

        # Verify bidir FP8 path directly at L=1280 (above gate)
        L_fp8 = 1280
        mod = BidirectionalTriangleMultiplication(d_pair=128, d_hidden=128, p_drop=0.0, backend="cuda").to(
            "cuda", torch.bfloat16
        )
        with torch.no_grad():
            for p in mod.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.05)
        z_big = torch.randn(1, L_fp8, L_fp8, 128, device="cuda", dtype=torch.bfloat16)
        m_big = torch.ones(1, L_fp8, device="cuda", dtype=torch.bool)
        dz_big = torch.randn_like(z_big)

        tm_s.TRIMUL_FP8 = False
        zr = z_big.clone().requires_grad_(True)
        mod.zero_grad()
        or_ = mod(zr, m_big)
        or_.backward(dz_big)
        dzr = zr.grad.clone()

        tm_s.TRIMUL_FP8 = True
        for _ in range(2):
            zf = z_big.clone().requires_grad_(True)
            mod.zero_grad()
            of = mod(zf, m_big)
            of.backward(dz_big)
        assert of.isfinite().all() and zf.grad.isfinite().all()
        assert _rel_err(of, or_) < 4e-2
        assert _rel_err(zf.grad, dzr) < 4e-2
    finally:
        tm_s.TRIMUL_FP8 = old_fp8
