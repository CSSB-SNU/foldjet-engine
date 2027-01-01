"""Fused Triton kernels for ``TokenDistanceEncoder`` (fp32 inference).

Eliminates intermediate ``[B, 4, N, N, 2H]`` and ``[B, 4, N, N, K]`` memory round-trips:
1. ``rpe_stats_triton``: single-pass ``sum(rpe)`` and ``sum(rpe^2)`` over ``[B*N*N, R]``.
2. ``dist_gauss_stats_triton``: fused ``coords -> d -> [gauss(d), d]`` + row ``(mu, rstd)`` in registers.
3. ``affine_swiglu_triton``: fused ``(a_g + a_r - mu * col) * rstd + const -> silu(a) * b``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rpe_stats_kernel(
    RPE,
    S1,
    S2,
    M,
    R,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = rm < M
    s1 = tl.zeros([BLOCK_M], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_M], dtype=tl.float32)
    for r0 in range(0, R, BLOCK_R):
        rr = r0 + tl.arange(0, BLOCK_R)
        mr = rr < R
        v = tl.load(RPE + rm[:, None] * R + rr[None, :], mask=mm[:, None] & mr[None, :], other=0.0).to(tl.float32)
        s1 += tl.sum(v, axis=1)
        s2 += tl.sum(v * v, axis=1)
    tl.store(S1 + rm, s1, mask=mm)
    tl.store(S2 + rm, s2, mask=mm)


@triton.jit
def _dist_gauss_stats_kernel(
    COORDS,
    OFFSET,
    RPE_S1,
    RPE_S2,
    G_OUT,
    MU_OUT,
    RSTD_OUT,
    N,
    N_GAUSS: tl.constexpr,
    K_PAD: tl.constexpr,
    D_IN: tl.constexpr,
    COEFF,
    EPS,
    BLOCK_J: tl.constexpr,
):
    # grid: (B * 4 * N, cdiv(N, BLOCK_J))
    row_ba_i = tl.program_id(0)
    jb = tl.program_id(1)
    i = row_ba_i % N
    ba = row_ba_i // N
    b = ba // 4

    # Load atom i coordinates (3 scalars)
    ci_ptr = COORDS + (ba * N + i) * 3
    xi = tl.load(ci_ptr + 0).to(tl.float32)
    yi = tl.load(ci_ptr + 1).to(tl.float32)
    zi = tl.load(ci_ptr + 2).to(tl.float32)

    rj = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    mj = rj < N
    cj_base = COORDS + (ba * N + rj) * 3
    xj = tl.load(cj_base + 0, mask=mj, other=0.0).to(tl.float32)
    yj = tl.load(cj_base + 1, mask=mj, other=0.0).to(tl.float32)
    zj = tl.load(cj_base + 2, mask=mj, other=0.0).to(tl.float32)

    dx = xi - xj
    dy = yi - yj
    dz = zi - zj
    d = tl.sqrt(dx * dx + dy * dy + dz * dz)

    rk = tl.arange(0, K_PAD)
    mk = rk < N_GAUSS
    off = tl.load(OFFSET + rk, mask=mk, other=0.0).to(tl.float32)
    diff = d[:, None] - off[None, :]
    g = tl.where(mk[None, :], tl.exp(COEFF * diff * diff), 0.0)

    K = N_GAUSS + 1
    out_base = G_OUT + (row_ba_i * N + rj) * K
    tl.store(out_base[:, None] + rk[None, :], g, mask=mj[:, None] & mk[None, :])
    tl.store(out_base + N_GAUSS, d, mask=mj)

    gs1 = tl.sum(g, axis=1) + d
    gs2 = tl.sum(g * g, axis=1) + d * d

    p_idx = (b * N + i) * N + rj
    rs1 = tl.load(RPE_S1 + p_idx, mask=mj, other=0.0)
    rs2 = tl.load(RPE_S2 + p_idx, mask=mj, other=0.0)

    inv_d = 1.0 / D_IN
    mu = (gs1 + rs1) * inv_d
    var = tl.maximum((gs2 + rs2) * inv_d - mu * mu, 0.0)
    rstd = tl.rsqrt(var + EPS)

    stat_idx = row_ba_i * N + rj
    tl.store(MU_OUT + stat_idx, mu, mask=mj)
    tl.store(RSTD_OUT + stat_idx, rstd, mask=mj)


@triton.jit
def _affine_swiglu_kernel(
    A_G,
    A_R,
    MU,
    RSTD,
    COL,
    CONST,
    H_OUT,
    NN,
    TOTAL_ROWS,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mm = rm < TOTAL_ROWS

    # Map row in [B, 4, N*N] -> pair index in [B, N*N]
    p_in_ba = rm % NN
    ba = rm // NN
    b = ba // 4
    r_idx = b * NN + p_in_ba

    mu = tl.load(MU + rm, mask=mm, other=0.0)
    rstd = tl.load(RSTD + rm, mask=mm, other=0.0)

    rh = tl.arange(0, H_PAD)
    mh = rh < H
    mask2d = mm[:, None] & mh[None, :]
    stride2h = 2 * H

    ag_base = A_G + rm[:, None] * stride2h
    ar_base = A_R + r_idx[:, None] * stride2h

    ag_a = tl.load(ag_base + rh[None, :], mask=mask2d, other=0.0)
    ag_b = tl.load(ag_base + H + rh[None, :], mask=mask2d, other=0.0)
    ar_a = tl.load(ar_base + rh[None, :], mask=mask2d, other=0.0)
    ar_b = tl.load(ar_base + H + rh[None, :], mask=mask2d, other=0.0)

    col_a = tl.load(COL + rh, mask=mh, other=0.0)
    col_b = tl.load(COL + H + rh, mask=mh, other=0.0)
    cst_a = tl.load(CONST + rh, mask=mh, other=0.0)
    cst_b = tl.load(CONST + H + rh, mask=mh, other=0.0)

    pa = (ag_a + ar_a - mu[:, None] * col_a[None, :]) * rstd[:, None] + cst_a[None, :]
    pb = (ag_b + ar_b - mu[:, None] * col_b[None, :]) * rstd[:, None] + cst_b[None, :]
    h = (pa * tl.sigmoid(pa)) * pb

    tl.store(H_OUT + rm[:, None] * H + rh[None, :], h, mask=mask2d)


def rpe_stats_triton(rpe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``sum`` and ``sum of squares`` over the last axis of ``rpe [B, N, N, R]``."""
    rpe_c = rpe.contiguous()
    B, N, _, R = rpe_c.shape
    M = B * N * N
    s1 = torch.empty((B, N, N), dtype=torch.float32, device=rpe.device)
    s2 = torch.empty((B, N, N), dtype=torch.float32, device=rpe.device)
    BLOCK_M = 32
    BLOCK_R = min(triton.next_power_of_2(R), 128)
    _rpe_stats_kernel[(triton.cdiv(M, BLOCK_M),)](
        rpe_c, s1, s2, M, R, BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R, num_warps=4, num_stages=2
    )
    return s1, s2


def dist_gauss_stats_triton(
    coords: torch.Tensor,
    offset: torch.Tensor,
    rpe_s1: torch.Tensor,
    rpe_s2: torch.Tensor,
    coeff: float,
    d_in: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused distance + Gaussian smearing + LayerNorm row statistics ``(mu, rstd)``."""
    coords_c = coords.contiguous()
    offset_c = offset.contiguous()
    B, _, N, _ = coords_c.shape
    n_gauss = offset_c.numel()
    K = n_gauss + 1
    K_PAD = triton.next_power_of_2(n_gauss)
    g_out = torch.empty((B, 4, N, N, K), dtype=torch.float32, device=coords.device)
    mu_out = torch.empty((B, 4, N, N), dtype=torch.float32, device=coords.device)
    rstd_out = torch.empty((B, 4, N, N), dtype=torch.float32, device=coords.device)
    BLOCK_J = 64
    _dist_gauss_stats_kernel[(B * 4 * N, triton.cdiv(N, BLOCK_J))](
        coords_c,
        offset_c,
        rpe_s1.contiguous(),
        rpe_s2.contiguous(),
        g_out,
        mu_out,
        rstd_out,
        N,
        N_GAUSS=n_gauss,
        K_PAD=K_PAD,
        D_IN=d_in,
        COEFF=float(coeff),
        EPS=float(eps),
        BLOCK_J=BLOCK_J,
        num_warps=4,
        num_stages=2,
    )
    return g_out, mu_out, rstd_out


def affine_swiglu_triton(
    a_g: torch.Tensor,
    a_r: torch.Tensor,
    mu: torch.Tensor,
    rstd: torch.Tensor,
    col: torch.Tensor,
    const: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(a_g + a_r.unsqueeze(1) - mu * col) * rstd + const`` + ``silu(a) * b``."""
    B, _, N, _, two_h = a_g.shape
    H = two_h // 2
    H_PAD = triton.next_power_of_2(H)
    NN = N * N
    total_rows = B * 4 * NN
    h_out = torch.empty((B, 4, N, N, H), dtype=torch.float32, device=a_g.device)
    BLOCK_M = 16 if H_PAD >= 128 else 32
    _affine_swiglu_kernel[(triton.cdiv(total_rows, BLOCK_M),)](
        a_g.contiguous(),
        a_r.contiguous(),
        mu.contiguous(),
        rstd.contiguous(),
        col.contiguous(),
        const.contiguous(),
        h_out,
        NN,
        total_rows,
        H=H,
        H_PAD=H_PAD,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=2,
    )
    return h_out
