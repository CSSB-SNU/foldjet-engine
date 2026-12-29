"""Portable Triton AlphaFold 2 pair transition (``modules.TransitionAF2``, ``Transition(model="af2")``):

    y = x + (relu(LN(x) W1^T + b1) W2^T + b2)

Five launches forward and backward, every one of them a Triton kernel of this file except the two weight-gradient products, which are
cuBLAS (``torch.mm``) as the Triton ``Transition``'s are:

    forward    ``_ln_fwd_kernel``   x -> xn, mean, rstd (row per program)
               ``_af2_gemm`` MODE_RELU   h = relu(xn W1^T + b1)
               ``_af2_gemm`` MODE_RES    y = h W2^T + b2 + x
    backward   ``_af2_gemm`` MODE_GATE   dpre = (dy W2) * (h > 0)      W2 read as stored
               ``_af2_gemm`` MODE_PLAIN  dxn = dpre W1                 W1 read as stored
               ``_ln_bwd_kernel``   dxn, x, stats -> dx (+ the dy residual), per-program dgamma / dbeta partials
               (dW1 = dpre^T xn, dW2 = dy^T h by cuBLAS; db1 / db2 the fp32 column sums of dpre / dy)

Any width and any row count, bfloat16 / float16 / float32 activations (fp32 dots IEEE unless torch allows TF32); the parameters are
cast to the activation dtype, the LayerNorm affine and the biases read in fp32.  Fixed tile shapes: this is the portable fallback, not
a tuned H100 path -- on an H100 the ``cuda`` backend serves.
"""

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._dot_precision import dot_precision

#: ``_af2_gemm``'s ``MODE``: bias + ReLU, bias + residual, the ReLU mask off the saved h, nothing.  The kernel compares ``MODE``
#: against the literals (a Triton kernel may read a global only as a ``tl.constexpr`` object, which a launcher cannot pass on).
MODE_RELU, MODE_RES, MODE_GATE, MODE_PLAIN, MODE_BIAS = 0, 1, 2, 3, 4


@triton.jit
def _ln_fwd_kernel(X, XN, G, B, MEAN, RSTD, M, N: tl.constexpr, eps, BLOCK_N: tl.constexpr, SAVE: tl.constexpr):
    row = tl.program_id(0)
    if row < M:
        c = tl.arange(0, BLOCK_N)
        m = c < N
        x = tl.load(X + row.to(tl.int64) * N + c, mask=m, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        d = tl.where(m, x - mean, 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(d * d, axis=0) / N + eps)
        g = tl.load(G + c, mask=m, other=0.0).to(tl.float32)
        b = tl.load(B + c, mask=m, other=0.0).to(tl.float32)
        tl.store(XN + row.to(tl.int64) * N + c, (d * rstd * g + b).to(XN.dtype.element_ty), mask=m)
        if SAVE:
            tl.store(MEAN + row, mean)
            tl.store(RSTD + row, rstd)


@triton.jit
def _af2_gemm(
    A,
    B,
    O,
    BIAS,
    X,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MODE: tl.constexpr,
    BT: tl.constexpr,
    PREC: tl.constexpr,
):
    """``O = A B^T`` with an AlphaFold 2 epilogue.  ``A`` [M, K]; ``B`` [N, K] (an nn.Linear weight) or, with ``BT``, [K, N] (the weight
    read as stored).  ``X`` is the residual (MODE_RES) or the saved h whose sign is the ReLU mask (MODE_GATE)."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
        km = kk < K
        a = tl.load(A + m[:, None].to(tl.int64) * K + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
        if BT:
            b = tl.load(B + kk[:, None] * N + n[None, :], mask=km[:, None] & (n[None, :] < N), other=0.0)
        else:
            b = tl.load(B + n[None, :] * K + kk[:, None], mask=(n[None, :] < N) & km[:, None], other=0.0)
        acc = tl.dot(a, b, acc, input_precision=PREC)
    om = rm[:, None] & (n[None, :] < N)
    if MODE == 0:  # MODE_RELU
        bias = tl.load(BIAS + n, mask=n < N, other=0.0).to(tl.float32)
        acc = tl.maximum(acc + bias[None, :], 0.0)
    elif MODE == 1:  # MODE_RES
        bias = tl.load(BIAS + n, mask=n < N, other=0.0).to(tl.float32)
        res = tl.load(X + m[:, None].to(tl.int64) * N + n[None, :], mask=om, other=0.0).to(tl.float32)
        acc = acc + bias[None, :] + res
    elif MODE == 2:  # MODE_GATE
        h = tl.load(X + m[:, None].to(tl.int64) * N + n[None, :], mask=om, other=0.0).to(tl.float32)
        acc = tl.where(h > 0.0, acc, 0.0)
    elif MODE == 4:  # MODE_BIAS: MODE_RES without the residual -- the update alone, rounded once
        bias = tl.load(BIAS + n, mask=n < N, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    tl.store(O + m[:, None].to(tl.int64) * N + n[None, :], acc.to(O.dtype.element_ty), mask=om)


@triton.jit
def _ln_bwd_kernel(
    DXN, X, DY, MEAN, RSTD, G, DX, PDG, PDB, M, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    RESIDUAL: tl.constexpr = True,
):
    """``xhat = (x - mean) rstd``; ``dx = rstd (wdy - mean(wdy) - xhat mean(wdy xhat)) + dy``; per-program dgamma / dbeta partials.
    Without ``RESIDUAL`` (a forward that returned the update alone) the ``+ dy`` term and its load are gone; the constexpr folds, so
    the residual form compiles to what it compiled to before."""
    pid = tl.program_id(0)
    c = tl.arange(0, BLOCK_N)
    cm = c < N
    g = tl.load(G + c, mask=cm, other=0.0).to(tl.float32)
    dg = tl.zeros((BLOCK_N,), tl.float32)
    db = tl.zeros((BLOCK_N,), tl.float32)
    for i in range(0, BLOCK_M):
        row = pid * BLOCK_M + i
        live = row < M
        rr = tl.minimum(row, M - 1)  # a dead row of the last block reads row M - 1 and is masked out of every result
        off = rr.to(tl.int64) * N + c
        msk = cm & live
        dn = tl.load(DXN + off, mask=msk, other=0.0).to(tl.float32)
        x = tl.load(X + off, mask=msk, other=0.0).to(tl.float32)
        mean = tl.load(MEAN + rr)
        rstd = tl.load(RSTD + rr)
        xh = tl.where(msk, (x - mean) * rstd, 0.0)
        wd = tl.where(msk, g * dn, 0.0)
        sa = tl.sum(wd * xh, axis=0) / N
        sb = tl.sum(wd, axis=0) / N
        if RESIDUAL:
            dy = tl.load(DY + off, mask=msk, other=0.0).to(tl.float32)
            tl.store(DX + off, ((wd - xh * sa - sb) * rstd + dy).to(DX.dtype.element_ty), mask=msk)
        else:
            tl.store(DX + off, ((wd - xh * sa - sb) * rstd).to(DX.dtype.element_ty), mask=msk)
        dg += dn * xh
        db += dn
    tl.store(PDG + pid * N + c, dg, mask=cm)
    tl.store(PDB + pid * N + c, db, mask=cm)


_BLOCK_M, _BLOCK_N, _BLOCK_K, _LN_ROWS = 64, 64, 64, 32


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1)).bit_length()


def _gemm(a, b, out, bias, xtra, m, n, k, mode, bt, prec):
    grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(n, _BLOCK_N))
    _af2_gemm[grid](
        a, b, out, bias if bias is not None else out, xtra if xtra is not None else out, m, n, k,
        BLOCK_M=_BLOCK_M, BLOCK_N=_BLOCK_N, BLOCK_K=_BLOCK_K, MODE=mode, BT=bt, PREC=prec, num_warps=4, num_stages=3,
    )


def _fwd_fake(x, gamma, beta, w1, b1, w2, b2, eps, save, residual=True):
    rows = x.shape[0] if save else 1
    f32 = dict(dtype=torch.float32, device=x.device)
    return (
        torch.empty_like(x),
        torch.empty_like(x),
        torch.empty((rows,), **f32),
        torch.empty((rows,), **f32),
        torch.empty((x.shape[0], w1.shape[0]), dtype=x.dtype, device=x.device),
    )


@opaque(fake=_fwd_fake, name="transition_af2_triton_fwd")
def _fwd(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float,
    save: bool,
    residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [M, D] -> (y, xn, mean, rstd, h); y = x + transition(x), or the update alone without ``residual``."""
    from torch._subclasses.fake_tensor import FakeTensor

    if isinstance(x, FakeTensor):
        return _fwd_fake(x, gamma, beta, w1, b1, w2, b2, eps, save, residual)
    m, d = x.shape
    hid = w1.shape[0]
    prec = dot_precision(x.dtype)
    xn = torch.empty_like(x)
    f32 = dict(dtype=torch.float32, device=x.device)
    mean = torch.empty((m if save else 1,), **f32)  # a 1-element placeholder, not (0,): the kernel still takes the pointer
    rstd = torch.empty((m if save else 1,), **f32)
    _ln_fwd_kernel[(m,)](x, xn, gamma, beta, mean, rstd, m, d, eps, BLOCK_N=_next_pow2(d), SAVE=save, num_warps=4)
    h = torch.empty((m, hid), dtype=x.dtype, device=x.device)
    _gemm(xn, w1, h, b1, None, m, hid, d, MODE_RELU, False, prec)
    y = torch.empty_like(x)
    if residual:
        _gemm(h, w2, y, b2, x, m, d, hid, MODE_RES, False, prec)
    else:
        _gemm(h, w2, y, b2, None, m, d, hid, MODE_BIAS, False, prec)
    return y, xn, mean, rstd, h


def _bwd_fake(dy, x, xn, mean, rstd, h, gamma, w1, w2, dw_fp32=False, residual=True):
    wdt = torch.float32 if dw_fp32 else w1.dtype
    f32 = dict(dtype=torch.float32, device=x.device)
    return (
        torch.empty_like(x),
        torch.empty_like(gamma),
        torch.empty_like(gamma),
        torch.empty(w1.shape, dtype=wdt, device=w1.device),
        torch.empty((w1.shape[0],), **f32),
        torch.empty(w2.shape, dtype=wdt, device=w2.device),
        torch.empty((w2.shape[0],), **f32),
    )


@opaque(fake=_bwd_fake, name="transition_af2_triton_bwd")
def _bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    xn: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    h: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    dw_fp32: bool = False,
    residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (dx, dgamma, dbeta, dW1, db1, dW2, db2); dx carries the residual branch only when ``residual``."""
    from torch._subclasses.fake_tensor import FakeTensor

    if isinstance(dy, FakeTensor):
        return _bwd_fake(dy, x, xn, mean, rstd, h, gamma, w1, w2, dw_fp32, residual)
    m, d = x.shape
    hid = w1.shape[0]
    prec = dot_precision(x.dtype)
    dpre = torch.empty((m, hid), dtype=x.dtype, device=x.device)
    _gemm(dy, w2, dpre, None, h, m, hid, d, MODE_GATE, True, prec)
    dw2 = torch.mm(dy.t(), h, out_dtype=torch.float32) if dw_fp32 else torch.mm(dy.t(), h)
    db2 = dy.sum(0, dtype=torch.float32)
    dw1 = torch.mm(dpre.t(), xn, out_dtype=torch.float32) if dw_fp32 else torch.mm(dpre.t(), xn)
    db1 = dpre.sum(0, dtype=torch.float32)
    dxn = torch.empty_like(x)
    _gemm(dpre, w1, dxn, None, None, m, d, hid, MODE_PLAIN, True, prec)
    del dpre
    dx = torch.empty_like(x)
    blocks = triton.cdiv(m, _LN_ROWS)
    f32 = dict(dtype=torch.float32, device=x.device)
    pdg = torch.empty((blocks, d), **f32)
    pdb = torch.empty((blocks, d), **f32)
    _ln_bwd_kernel[(blocks,)](
        dxn, x, dy, mean, rstd, gamma, dx, pdg, pdb, m, d, BLOCK_M=_LN_ROWS, BLOCK_N=_next_pow2(d), RESIDUAL=residual, num_warps=4
    )
    return dx, pdg.sum(0), pdb.sum(0), dw1, db1, dw2, db2


class _AF2TransitionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, w1, b1, w2, b2, eps, residual=True):
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        gf, bf = gamma.float().contiguous(), beta.float().contiguous()
        ctx.param_dtypes = (gamma.dtype, beta.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype)
        kw1 = w1.to(flat.dtype).contiguous()
        kw2 = w2.to(flat.dtype).contiguous()
        y, xn, mean, rstd, h = _fwd(
            flat, gf, bf, kw1, b1.float().contiguous(), kw2, b2.float().contiguous(), float(eps), True, bool(residual)
        )
        ctx.save_for_backward(flat, xn, mean, rstd, h, gf, kw1, kw2, w1, b1, w2, b2)
        ctx.shape = shape
        ctx.residual = bool(residual)
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, dy):
        flat, xn, mean, rstd, h, gf, kw1, kw2, *_masters = ctx.saved_tensors
        gdt, bdt, w1dt, b1dt, w2dt, b2dt = ctx.param_dtypes
        dx, dgam, dbeta, dw1, db1, dw2, db2 = _bwd(
            dy.reshape(-1, dy.shape[-1]).contiguous(),
            flat,
            xn,
            mean,
            rstd,
            h,
            gf,
            kw1,
            kw2,
            w1dt is torch.float32 and flat.dtype is not torch.float32,
            ctx.residual,
        )
        return (
            dx.reshape(ctx.shape),
            dgam.to(gdt),
            dbeta.to(bdt),
            dw1.to(w1dt),
            db1.to(b1dt),
            dw2.to(w2dt),
            db2.to(b2dt),
            None,
            None,
        )


def transition_af2_triton(x, gamma, beta, w1, b1, w2, b2, eps, residual=True):
    """Module-facing entry: ``x + af2_transition(x)``, or the update alone with ``residual=False``.  Inference (grad off, or nothing
    requiring grad) runs the forward only."""
    params = (gamma, beta, w1, b1, w2, b2)
    if not (torch.is_grad_enabled() and any(t.requires_grad for t in (x, *params))):
        shape = x.shape
        y, *_ = _fwd(
            x.reshape(-1, shape[-1]).contiguous(),
            gamma.float().contiguous(),
            beta.float().contiguous(),
            w1.to(x.dtype).contiguous(),
            b1.float().contiguous(),
            w2.to(x.dtype).contiguous(),
            b2.float().contiguous(),
            float(eps),
            False,
            bool(residual),
        )
        return y.reshape(shape)
    return _AF2TransitionTriton.apply(x, gamma, beta, w1, b1, w2, b2, eps, bool(residual))
