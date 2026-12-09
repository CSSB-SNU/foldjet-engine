"""RFD4-Proteina's PairTransition in portable Triton (no TMA), forward and backward::

    xn  = LN(z)                              (gamma, beta, eps 1e-5)
    r   = m * relu(xn W1^T + b1)             W1 [HID, D]; r is stored 0 on masked rows (the backward relies on it)
    out = m * (z + r W2^T + b2)              W2 [D, HID], m the pair mask (0 / 1) of the row

(upstream ``PairReprUpdate``: ``z = mask(z + PairTransition(z, mask))``; the same value for a 0 / 1 mask.)

    no grad     row statistics -> expand with the LayerNorm folded into its GEMM (LN(z) W1^T + b1 = rstd (z W'^T - mean sum_k W')
                + W1 beta + b1 with W' = bf16(W1 gamma)) -> squeeze (bias, residual, mask in its epilogue)
    grad        LN (saves xn, rstd, c1) -> expand -> squeeze
    backward    drelu: dpre = (dy W2) (r > 0), db1 = its column sums;  dW2 = dy^T r and dW1 = dpre^T xn (cuBLAS, fp32 out);
                lnbwd: dxn = dpre W1 with the LayerNorm backward and the residual m dy in its epilogue, dgamma / dbeta / db2

bf16 activations; the parameters may be fp32 masters (the GEMMs take bf16 copies, the gradients come back in the parameter dtype).
D = a power of two, or the sum of two (384 = 256 + 128), HID a multiple of 128.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key
from foldjet_engine.kernels._tiles import tile_grid, tile_order

_DEFAULT = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, GROUP_M=4, num_warps=4, num_stages=3)
#: rows per program of the two backward kernels that emit one column-sum partial per row tile (fixed: it sizes the partial buffers)
DRELU_ROWS = 64
LNBWD_ROWS = 32


def _split(d: int) -> tuple[int, int]:
    """d = a + b with a the largest power of two <= d and b a power of two or 0."""
    a = 1 << (d.bit_length() - 1)
    b = d - a
    if b & (b - 1):
        raise ValueError(f"width {d} is not a power of two or the sum of two")
    return a, b


def supported(z: torch.Tensor, w1: torch.Tensor) -> str | None:
    """None when the kernels take this call, else why not."""
    if not z.is_cuda:
        return "CUDA only"
    if z.dtype != torch.bfloat16:
        return f"activation dtype {z.dtype} (bf16 only)"
    d, hid = z.shape[-1], w1.shape[0]
    if d % 128 or hid % 128 or d > 768 or bin(d).count("1") > 2:
        return f"D {d} / HID {hid}"
    return None


# ----------------------------------------------------------------------------------------------------------------------------- forward
@configured("rfd4_pt_stats_triton", key=["shape_key"], default=dict(BLOCK_M=16, num_warps=4, num_stages=1))
@triton.jit
def _stats_kernel(
    x_ptr, stats_ptr,
    M, D: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr, shape_key, eps, BLOCK_M: tl.constexpr,
):  # fmt: skip
    """stats [M, 2] f32 = (mean, rstd) of every row, once per call (not once per column tile of the GEMM, and no reductions inside its
    pipelined loop: Triton 3.7.1 on sm90 returned wrong, run-to-run varying rows there)."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rm = rows < M
    row_off = rows.to(tl.int64)
    ja = tl.arange(0, DA)
    xa = tl.load(x_ptr + row_off[:, None] * D + ja[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    total = tl.sum(xa, axis=1)
    if DB:
        jb = DA + tl.arange(0, DB)
        xb = tl.load(x_ptr + row_off[:, None] * D + jb[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        total += tl.sum(xb, axis=1)
    mean = total / D
    ca = xa - mean[:, None]
    ss = tl.sum(ca * ca, axis=1)
    if DB:
        cb = xb - mean[:, None]
        ss += tl.sum(cb * cb, axis=1)
    tl.store(stats_ptr + 2 * rows, mean, mask=rm)
    tl.store(stats_ptr + 2 * rows + 1, tl.math.rsqrt(ss / D + eps), mask=rm)


@configured("rfd4_pt_expand_triton", key=["shape_key", "FOLD"], default=_DEFAULT)
@triton.jit
def _expand_kernel(
    x_ptr, w_ptr, b_ptr, cs_ptr, stats_ptr, m_ptr, out_ptr,
    M, D: tl.constexpr, H: tl.constexpr, shape_key,
    FOLD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):  # fmt: skip
    pid_m, pid_n = tile_order(tl.program_id(0), tl.cdiv(M, BLOCK_M), H // BLOCK_N, GROUP_M)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rows < M
    row_off = rows.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, D, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + row_off[:, None] * D + ks[None, :], mask=rm[:, None], other=0.0)
        w = tl.load(w_ptr + cols[None, :] * D + ks[:, None])
        acc = tl.dot(x, w, acc)
    if FOLD:
        mean = tl.load(stats_ptr + 2 * rows, mask=rm, other=0.0)
        rstd = tl.load(stats_ptr + 2 * rows + 1, mask=rm, other=0.0)
        cs = tl.load(cs_ptr + cols)
        acc = rstd[:, None] * (acc - mean[:, None] * cs[None, :])
    h = acc + tl.load(b_ptr + cols)[None, :]
    mv = tl.load(m_ptr + rows, mask=rm, other=0.0)
    h = tl.maximum(h, 0.0) * mv[:, None]
    tl.store(out_ptr + row_off[:, None] * H + cols[None, :], h.to(out_ptr.dtype.element_ty), mask=rm[:, None])


@configured("rfd4_pt_squeeze_triton", key=["shape_key"], default=_DEFAULT)
@triton.jit
def _squeeze_kernel(
    r_ptr, w_ptr, b_ptr, z_ptr, m_ptr, out_ptr,
    M, D: tl.constexpr, H: tl.constexpr, shape_key,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):  # fmt: skip
    pid_m, pid_n = tile_order(tl.program_id(0), tl.cdiv(M, BLOCK_M), D // BLOCK_N, GROUP_M)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rows < M
    row_off = rows.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        r = tl.load(r_ptr + row_off[:, None] * H + ks[None, :], mask=rm[:, None], other=0.0)
        w = tl.load(w_ptr + cols[None, :] * H + ks[:, None])
        acc = tl.dot(r, w, acc)
    z = tl.load(z_ptr + row_off[:, None] * D + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + rows, mask=rm, other=0.0)
    y = (z + acc + tl.load(b_ptr + cols)[None, :]) * mv[:, None]
    tl.store(out_ptr + row_off[:, None] * D + cols[None, :], y.to(out_ptr.dtype.element_ty), mask=rm[:, None])


@configured("rfd4_pt_ln_triton", key=["shape_key"], default=dict(BLOCK_M=16, num_warps=4, num_stages=1))
@triton.jit
def _ln_kernel(
    x_ptr, g_ptr, b_ptr, xn_ptr, rstd_ptr, c1_ptr,
    M, D: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr, shape_key, eps, BLOCK_M: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rm = rows < M
    row_off = rows.to(tl.int64)
    ja = tl.arange(0, DA)
    xa = tl.load(x_ptr + row_off[:, None] * D + ja[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    total = tl.sum(xa, axis=1)
    if DB:
        jb = DA + tl.arange(0, DB)
        xb = tl.load(x_ptr + row_off[:, None] * D + jb[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        total += tl.sum(xb, axis=1)
    mean = total / D
    ca = xa - mean[:, None]
    ss = tl.sum(ca * ca, axis=1)
    if DB:
        cb = xb - mean[:, None]
        ss += tl.sum(cb * cb, axis=1)
    rstd = tl.math.rsqrt(ss / D + eps)
    ya = ca * rstd[:, None] * tl.load(g_ptr + ja)[None, :] + tl.load(b_ptr + ja)[None, :]
    tl.store(xn_ptr + row_off[:, None] * D + ja[None, :], ya.to(xn_ptr.dtype.element_ty), mask=rm[:, None])
    if DB:
        yb = cb * rstd[:, None] * tl.load(g_ptr + jb)[None, :] + tl.load(b_ptr + jb)[None, :]
        tl.store(xn_ptr + row_off[:, None] * D + jb[None, :], yb.to(xn_ptr.dtype.element_ty), mask=rm[:, None])
    tl.store(rstd_ptr + rows, rstd, mask=rm)
    tl.store(c1_ptr + rows, mean * rstd, mask=rm)


# ---------------------------------------------------------------------------------------------------------------------------- backward
@configured("rfd4_pt_drelu_triton", key=["shape_key"], default=dict(BLOCK_N=128, BLOCK_K=64, GROUP_M=4, num_warps=4, num_stages=3),
            scratch=("part_ptr",))
@triton.jit
def _drelu_kernel(
    dy_ptr, w_ptr, r_ptr, out_ptr, part_ptr,
    M, D: tl.constexpr, H: tl.constexpr, shape_key, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):  # fmt: skip
    pid_m, pid_n = tile_order(tl.program_id(0), tl.cdiv(M, BLOCK_M), H // BLOCK_N, GROUP_M)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rows < M
    row_off = rows.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, D, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        dy = tl.load(dy_ptr + row_off[:, None] * D + ks[None, :], mask=rm[:, None], other=0.0)
        w = tl.load(w_ptr + ks[:, None] * H + cols[None, :])  # W2 [D, H]
        acc = tl.dot(dy, w, acc)
    r = tl.load(r_ptr + row_off[:, None] * H + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    acc = tl.where(r > 0, acc, 0.0)
    tl.store(out_ptr + row_off[:, None] * H + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=rm[:, None])
    # one partial per row tile: a fixed set of addends, summed afterwards in a fixed order (bitwise repeatable)
    tl.store(part_ptr + pid_m * H + cols, tl.sum(acc, axis=0))


@configured("rfd4_pt_lnbwd_triton", key=["shape_key"], default=dict(BLOCK_K=32, num_warps=8, num_stages=2),
            scratch=("part_ptr",))  # fmt: skip
@triton.jit
def _lnbwd_kernel(
    dp_ptr, w_ptr, x_ptr, dy_ptr, m_ptr, rstd_ptr, c1_ptr, g_ptr, dx_ptr, part_ptr,
    M, D: tl.constexpr, H: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr, shape_key,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rm = rows < M
    row_off = rows.to(tl.int64)
    ja = tl.arange(0, DA)
    qa = tl.zeros((BLOCK_M, DA), tl.float32)
    if DB:
        jb = DA + tl.arange(0, DB)
        qb = tl.zeros((BLOCK_M, DB), tl.float32)
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        dp = tl.load(dp_ptr + row_off[:, None] * H + ks[None, :], mask=rm[:, None], other=0.0)
        wa = tl.load(w_ptr + ks[:, None] * D + ja[None, :])  # W1 [H, D]
        qa = tl.dot(dp, wa, qa)
        if DB:
            wb = tl.load(w_ptr + ks[:, None] * D + jb[None, :])
            qb = tl.dot(dp, wb, qb)
    rstd = tl.load(rstd_ptr + rows, mask=rm, other=0.0)
    c1 = tl.load(c1_ptr + rows, mask=rm, other=0.0)
    mv = tl.load(m_ptr + rows, mask=rm, other=0.0)

    xa = tl.load(x_ptr + row_off[:, None] * D + ja[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    ha = tl.where(rm[:, None], xa * rstd[:, None] - c1[:, None], 0.0)
    ua = qa * tl.load(g_ptr + ja)[None, :]
    su = tl.sum(ua, axis=1)
    sh = tl.sum(ua * ha, axis=1)
    if DB:
        xb = tl.load(x_ptr + row_off[:, None] * D + jb[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        hb = tl.where(rm[:, None], xb * rstd[:, None] - c1[:, None], 0.0)
        ub = qb * tl.load(g_ptr + jb)[None, :]
        su += tl.sum(ub, axis=1)
        sh += tl.sum(ub * hb, axis=1)
    mu = su / D
    mh = sh / D

    ta = tl.load(dy_ptr + row_off[:, None] * D + ja[None, :], mask=rm[:, None], other=0.0).to(tl.float32) * mv[:, None]
    da = rstd[:, None] * (ua - mu[:, None] - ha * mh[:, None]) + ta
    tl.store(dx_ptr + row_off[:, None] * D + ja[None, :], da.to(dx_ptr.dtype.element_ty), mask=rm[:, None])
    base = part_ptr + pid * 3 * D
    tl.store(base + ja, tl.sum(qa * ha, axis=0))
    tl.store(base + D + ja, tl.sum(qa, axis=0))
    tl.store(base + 2 * D + ja, tl.sum(ta, axis=0))
    if DB:
        tb = tl.load(dy_ptr + row_off[:, None] * D + jb[None, :], mask=rm[:, None], other=0.0).to(tl.float32) * mv[:, None]
        db = rstd[:, None] * (ub - mu[:, None] - hb * mh[:, None]) + tb
        tl.store(dx_ptr + row_off[:, None] * D + jb[None, :], db.to(dx_ptr.dtype.element_ty), mask=rm[:, None])
        tl.store(base + jb, tl.sum(qb * hb, axis=0))
        tl.store(base + D + jb, tl.sum(qb, axis=0))
        tl.store(base + 2 * D + jb, tl.sum(tb, axis=0))


# ------------------------------------------------------------------------------------------------------------------- launches (opaque)
def _key(z2: torch.Tensor, hid: int) -> int:
    return both_key(z2.shape[0], K=z2.shape[1], N=hid)


def _grid(m: int, n: int):
    return lambda meta: tile_grid(m, n, meta["BLOCK_M"], meta["BLOCK_N"])


def _expand(x2, w, b, cs, m, eps, fold):
    M, D = x2.shape
    H = w.shape[0]
    r = x2.new_empty((M, H))
    stats = cs  # unused without FOLD
    if fold:
        DA, DB = _split(D)
        stats = x2.new_empty((M, 2), dtype=torch.float32)
        _stats_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)](x2, stats, M, D, DA, DB, both_key(M, K=D), eps)
    _expand_kernel[_grid(M, H)](x2, w, b, cs, stats, m, r, M, D, H, _key(x2, H), FOLD=fold)
    return r


def _squeeze(r, w2, b2, z2, m):
    M, D = z2.shape
    H = r.shape[1]
    out = torch.empty_like(z2)
    _squeeze_kernel[_grid(M, D)](r, w2, b2, z2, m, out, M, D, H, _key(z2, H))
    return out


def _fwd_eval_fake(z2, w1f, v, cs, w2, b2, m, eps):
    return torch.empty_like(z2)


@opaque(fake=_fwd_eval_fake, name="rfd4_pt_triton_fwd_eval")
def _fwd_eval(z2: torch.Tensor, w1f: torch.Tensor, v: torch.Tensor, cs: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
              m: torch.Tensor, eps: float) -> torch.Tensor:  # fmt: skip
    return _squeeze(_expand(z2, w1f, v, cs, m, eps, True), w2, b2, z2, m)


def _fwd_fake(z2, gamma, beta, w1, b1, w2, b2, m, eps):
    M = z2.shape[0]
    return (torch.empty_like(z2), torch.empty_like(z2), z2.new_empty((M, w1.shape[0])), z2.new_empty((M,), dtype=torch.float32),
            z2.new_empty((M,), dtype=torch.float32))  # fmt: skip


@opaque(fake=_fwd_fake, name="rfd4_pt_triton_fwd")
def _fwd(z2: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
         b2: torch.Tensor, m: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """(out, xn, r, rstd, c1)."""
    M, D = z2.shape
    DA, DB = _split(D)
    xn = torch.empty_like(z2)
    rstd, c1 = z2.new_empty((M,), dtype=torch.float32), z2.new_empty((M,), dtype=torch.float32)
    _ln_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)](z2, gamma, beta, xn, rstd, c1, M, D, DA, DB, both_key(M, K=D), eps)
    r = _expand(xn, w1, b1, b1, m, eps, False)
    return _squeeze(r, w2, b2, z2, m), xn, r, rstd, c1


def _bwd_fake(dy, xn, r, rstd, c1, z2, m, gamma, w1, w2):
    D, H = z2.shape[1], r.shape[1]
    f32 = torch.float32
    return (torch.empty_like(z2), z2.new_empty((D, H), dtype=f32), z2.new_empty((H, D), dtype=f32), z2.new_empty((H,), dtype=f32),
            z2.new_empty((3, D), dtype=f32))  # fmt: skip


@opaque(fake=_bwd_fake, name="rfd4_pt_triton_bwd")
def _bwd(dy: torch.Tensor, xn: torch.Tensor, r: torch.Tensor, rstd: torch.Tensor, c1: torch.Tensor, z2: torch.Tensor, m: torch.Tensor,
         gamma: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """(dz, dW2, dW1, db1, [dgamma; dbeta; db2]); w1 [HID, D], w2 [D, HID] bf16."""
    M, D = z2.shape
    H = r.shape[1]
    DA, DB = _split(D)
    key = _key(z2, H)
    dpre = torch.empty_like(r)
    p1 = z2.new_empty((triton.cdiv(M, DRELU_ROWS), H), dtype=torch.float32)
    _drelu_kernel[lambda meta: tile_grid(M, H, DRELU_ROWS, meta["BLOCK_N"])](dy, w2, r, dpre, p1, M, D, H, key, BLOCK_M=DRELU_ROWS)
    dw2 = torch.mm(dy.t(), r, out_dtype=torch.float32)
    dw1 = torch.mm(dpre.t(), xn, out_dtype=torch.float32)
    dz = torch.empty_like(z2)
    p2 = z2.new_empty((triton.cdiv(M, LNBWD_ROWS), 3, D), dtype=torch.float32)
    _lnbwd_kernel[(p2.shape[0],)](dpre, w1, z2, dy, m, rstd, c1, gamma, dz, p2, M, D, H, DA, DB, key, BLOCK_M=LNBWD_ROWS)
    return dz, dw2, dw1, p1.sum(0), p2.sum(0)


class _PairTransition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, m, gamma, beta, w1, b1, w2, b2, eps):
        shape = z.shape
        z2 = z.reshape(-1, shape[-1])
        m1 = m.reshape(-1).to(torch.float32).contiguous()
        w1b, w2b = w1.to(torch.bfloat16).contiguous(), w2.to(torch.bfloat16).contiguous()
        gf = gamma.float().contiguous()
        out, xn, r, rstd, c1 = _fwd(z2, gf, beta.float().contiguous(), w1b, b1.float().contiguous(), w2b, b2.float().contiguous(), m1, eps)
        ctx.save_for_backward(z2, m1, xn, r, rstd, c1, gf, w1b, w2b)
        ctx.shape, ctx.dtypes = shape, (gamma.dtype, beta.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype)
        return out.view(shape)

    @staticmethod
    def backward(ctx, dy):
        z2, m1, xn, r, rstd, c1, gf, w1b, w2b = ctx.saved_tensors
        dy2 = dy.reshape(-1, z2.shape[1]).to(torch.bfloat16).contiguous()
        dz, dw2, dw1, db1, cols = _bwd(dy2, xn, r, rstd, c1, z2, m1, gf, w1b, w2b)
        tg, tb, t1, tb1, t2, tb2 = ctx.dtypes
        return (dz.view(ctx.shape), None, cols[0].to(tg), cols[1].to(tb), dw1.to(t1), db1.to(tb1), dw2.to(t2), cols[2].to(tb2), None)


def pair_transition(z, m, gamma, beta, w1, b1, w2, b2, eps=1e-5):
    """``m * (z + linear_2(relu(linear_1(LN z))))``; z [..., D] bf16, m [...] (0 / 1, z's leading shape)."""
    if torch.is_grad_enabled():
        return _PairTransition.apply(z.contiguous(), m, gamma, beta, w1, b1, w2, b2, eps)
    shape = z.shape
    z2 = z.reshape(-1, shape[-1]).contiguous()
    m1 = m.reshape(-1).to(torch.float32).contiguous()
    # the folded weights, rebuilt from the parameters at every call (small; a captured graph follows the weights)
    w1f = (w1.float() * gamma.float()).to(torch.bfloat16).contiguous()
    cs = w1f.float().sum(1)
    v = (b1.float() + torch.mv(w1.float(), beta.float())).contiguous()
    return _fwd_eval(z2, w1f, v, cs, w2.to(torch.bfloat16).contiguous(), b2.float().contiguous(), m1, eps).view(shape)
