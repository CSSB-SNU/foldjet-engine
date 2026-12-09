"""RFD4-Proteina's attention pair bias, ``to_bias(pair_norm(z))``, in ONE pass over the pair, portable Triton (no TMA), forward and
backward::

    logits[b, h, i, j] = sum_c W'[h, c] z[b, i, j, c] rstd[b, i, j]        rstd = (mean_c z^2 + eps)^-1/2,   W' = W diag(w)

(``pair_norm`` is an RMSNorm with weight ``w``, ``to_bias`` is bias-free). Forward: tensor cores with fp32 accumulation on the raw z (bf16:
exact) and the folded weights split in two bf16 words, W' = hi + lo (two GEMMs, ~16 bits of W'), then ``rstd`` in fp32;
``fp32=True`` stores the logits unrounded (every training pass), ``False`` rounds them to bf16 as upstream's inference does. No mask is
applied: the attention core the logits go to (``kernels/augmented_attention/triton``) masks the keys itself.

Backward: ``dzh = dlogits^T W'``, ``dz = rstd (dzh - zh mean(dzh zh))``, ``dW' = dlogits zh^T``; one partial ``dW'`` per persistent
program, summed in a fixed order (bitwise repeatable). ``dw = sum_h dW' W``, ``dW = dW' w``.

Output layout ``[B, H, N, N]``; at most 32 heads; ``C`` a power of two or the sum of two (384 = 256 + 128).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._device import num_sms
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key
from foldjet_engine.kernels._tf32 import tf32_dot


def supported(z: torch.Tensor, heads: int) -> bool:
    if not (z.is_cuda and z.dtype == torch.bfloat16 and z.dim() == 4 and 1 <= heads <= 32):
        return False
    c = z.shape[-1]
    return c in (128, 192, 256, 384, 512)


def _split(c: int) -> tuple[int, int]:
    a = 1 << (c.bit_length() - 1)
    return a, c - a


@configured("rfd4_pair_bias_fwd_triton", key=["shape_key"], default=dict(BR=32, num_warps=4, num_stages=2))
@triton.jit
def _fwd_kernel(
    X, WHI, WLO, OUT, RSTD,
    R, NN, H, eps, shape_key,
    C: tl.constexpr, CA: tl.constexpr, CB: tl.constexpr, NP: tl.constexpr, BR: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < R
    row_off = rows.to(tl.int64)
    hh = tl.arange(0, NP)
    hm = hh < H
    ja = tl.arange(0, CA)
    xa = tl.load(X + row_off[:, None] * C + ja[None, :], mask=rm[:, None], other=0.0)
    fa = xa.to(tl.float32)
    ss = tl.sum(fa * fa, axis=1)
    ka = ja[:, None] + hh[None, :] * C
    acc = tl.dot(xa, tl.load(WHI + ka, mask=hm[None, :], other=0.0))  # [BR, NP]
    acc = tl.dot(xa, tl.load(WLO + ka, mask=hm[None, :], other=0.0), acc)
    if CB:
        jb = CA + tl.arange(0, CB)
        xb = tl.load(X + row_off[:, None] * C + jb[None, :], mask=rm[:, None], other=0.0)
        fb = xb.to(tl.float32)
        ss += tl.sum(fb * fb, axis=1)
        kb = jb[:, None] + hh[None, :] * C
        acc = tl.dot(xb, tl.load(WHI + kb, mask=hm[None, :], other=0.0), acc)
        acc = tl.dot(xb, tl.load(WLO + kb, mask=hm[None, :], other=0.0), acc)
    rstd = tl.math.rsqrt(ss / C + eps)
    acc = acc * rstd[:, None]
    # row r = (b, i, j) -> OUT[b, h, i, j]
    batch = rows // NN
    off = (batch * H * NN + rows % NN).to(tl.int64)
    tl.store(OUT + off[:, None] + hh[None, :] * NN, acc.to(OUT.dtype.element_ty), mask=rm[:, None] & hm[None, :])
    tl.store(RSTD + rows, rstd, mask=rm)


@configured("rfd4_pair_bias_bwd_triton", key=["shape_key"], default=dict(BR=32, num_warps=8, num_stages=2), scratch=("PART",))
@triton.jit
def _bwd_kernel(
    X, W, DL, RSTD, DX, PART,
    R, NN, H, shape_key,
    C: tl.constexpr, CA: tl.constexpr, CB: tl.constexpr, NP: tl.constexpr, BR: tl.constexpr, NPROG: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    hh = tl.arange(0, NP)
    hm = hh < H
    ja = tl.arange(0, CA)
    wa = tl.load(W + hh[:, None] * C + ja[None, :], mask=hm[:, None], other=0.0)
    ga = tl.zeros((NP, CA), tl.float32)
    if CB:
        jb = CA + tl.arange(0, CB)
        wb = tl.load(W + hh[:, None] * C + jb[None, :], mask=hm[:, None], other=0.0)
        gb = tl.zeros((NP, CB), tl.float32)
    for block in range(pid, tl.cdiv(R, BR), NPROG):
        rows = block * BR + tl.arange(0, BR)
        rm = rows < R
        row_off = rows.to(tl.int64)
        rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
        batch = rows // NN
        off = (batch * H * NN + rows % NN).to(tl.int64)
        dl = tl.load(DL + hh[:, None] * NN + off[None, :], mask=hm[:, None] & rm[None, :], other=0.0).to(tl.float32)  # [NP, BR]
        dlt = tl.trans(dl)
        xa = tl.load(X + row_off[:, None] * C + ja[None, :], mask=rm[:, None], other=0.0).to(tl.float32) * rstd[:, None]
        da = tf32_dot(dlt, wa)  # [BR, CA]
        ga = tf32_dot(dl, xa, ga)
        mu = tl.sum(da * xa, axis=1)
        if CB:
            xb = tl.load(X + row_off[:, None] * C + jb[None, :], mask=rm[:, None], other=0.0).to(tl.float32) * rstd[:, None]
            db = tf32_dot(dlt, wb)
            gb = tf32_dot(dl, xb, gb)
            mu += tl.sum(db * xb, axis=1)
        mu = mu / C
        dxa = rstd[:, None] * (da - xa * mu[:, None])
        tl.store(DX + row_off[:, None] * C + ja[None, :], dxa.to(DX.dtype.element_ty), mask=rm[:, None])
        if CB:
            dxb = rstd[:, None] * (db - xb * mu[:, None])
            tl.store(DX + row_off[:, None] * C + jb[None, :], dxb.to(DX.dtype.element_ty), mask=rm[:, None])
    base = PART + pid * NP * C
    tl.store(base + hh[:, None] * C + ja[None, :], ga)
    if CB:
        tl.store(base + hh[:, None] * C + jb[None, :], gb)


def _np(h: int) -> int:
    return 16 if h <= 16 else 32


def _fwd_fake(x, w, n, eps, fp32):
    r = x.shape[0]
    return (x.new_empty((r // (n * n), w.shape[0], n, n), dtype=torch.float32 if fp32 else x.dtype),
            x.new_empty((r,), dtype=torch.float32))  # fmt: skip


@opaque(fake=_fwd_fake, name="rfd4_pair_bias_triton_fwd")
def _fwd(x: torch.Tensor, w: torch.Tensor, n: int, eps: float, fp32: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """x [B N N, C] bf16, w [H, C] fp32 (folded) -> (logits [B, H, N, N], rstd [B N N])."""
    r, c = x.shape
    h = w.shape[0]
    ca, cb = _split(c)
    out = x.new_empty((r // (n * n), h, n, n), dtype=torch.float32 if fp32 else x.dtype)
    rstd = x.new_empty((r,), dtype=torch.float32)
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    _fwd_kernel[lambda meta: (triton.cdiv(r, meta["BR"]),)](
        x, hi, lo, out, rstd, r, n * n, h, eps, shape_key=both_key(r, C=c, N=h), C=c, CA=ca, CB=cb, NP=_np(h))
    return out, rstd


def _bwd_fake(x, w, dl, rstd, n):
    return torch.empty_like(x), x.new_empty(w.shape, dtype=torch.float32)


@opaque(fake=_bwd_fake, name="rfd4_pair_bias_triton_bwd")
def _bwd(x: torch.Tensor, w: torch.Tensor, dl: torch.Tensor, rstd: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """dl [B, H, N, N] -> (dx [B N N, C] in x's dtype, dW' [H, C] fp32)."""
    r, c = x.shape
    h = w.shape[0]
    ca, cb = _split(c)
    np_ = _np(h)
    dx = torch.empty_like(x)
    # persistent, two programs per SM (at most one per 16-row block): each owns one dW' partial
    nprog = max(1, min(2 * num_sms(x.device.index or 0), r // 128))
    part = x.new_empty((nprog, np_, c), dtype=torch.float32)
    _bwd_kernel[(nprog,)](x, w, dl, rstd, dx, part, r, n * n, h, shape_key=both_key(r, C=c, N=h), C=c, CA=ca, CB=cb, NP=np_,
                          NPROG=nprog)  # fmt: skip
    return dx, part.sum(0)[:h]


class _PairBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, w, W, eps, fp32):
        b, n, _, c = z.shape
        x = z.contiguous().view(b * n * n, c)
        wf = (W.float() * w.float()[None, :]).contiguous()
        out, rstd = _fwd(x, wf, n, eps, fp32)
        ctx.save_for_backward(x, wf, rstd, w, W)
        ctx.shape = z.shape
        return out

    @staticmethod
    def backward(ctx, dl):
        x, wf, rstd, w, W = ctx.saved_tensors
        dx, dwf = _bwd(x, wf, dl.contiguous(), rstd, ctx.shape[1])
        dw = (dwf * W.float()).sum(0).to(w.dtype)
        dW = (dwf * w.float()[None, :]).to(W.dtype)
        return dx.view(ctx.shape), dw, dW, None, None


def pair_bias(z: torch.Tensor, w: torch.Tensor, W: torch.Tensor, eps: float, fp32: bool) -> torch.Tensor:
    """``to_bias(pair_norm(z))`` as ``[B, H, N, N]`` logits; z [B, N, N, C] bf16, w [C] the RMSNorm weight, W [H, C]."""
    return _PairBias.apply(z, w, W, float(eps), bool(fp32))
