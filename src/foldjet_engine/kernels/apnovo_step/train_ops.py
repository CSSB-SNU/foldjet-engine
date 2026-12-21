"""Training ops of the AlphaProtein-Novo denoiser (``train.cu``, extension ``apnovo_train_v1``): fused forward + backward ``torch.autograd.Function`` s
for the adaptive LayerNorm (with the residual add before it), the gated head merge of the attention, SwiGLU, and a Dense layer whose bias gradient
is a deterministic column-sum kernel. fp32 CUDA tensors only (the callers check :func:`usable`); the GEMMs stay cuBLAS calls (the same ones as
``F.linear`` and its autograd), so only the elementwise / reduction kernels around them change.

Multi-arch SASS (sm80 / sm90 / sm100, no PTX), built by ``kernels/_prebuild`` (family ``apnovo_train``). One stream per process uses the column-sum
counters (training is one stream)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch
from torch import Tensor


@functools.lru_cache(maxsize=1)
def _ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="apnovo_train_v1",
        sources=[str(Path(__file__).with_name("train.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def usable(*tensors: Tensor) -> bool:
    """Whether the fused ops serve these tensors: fp32 CUDA on a card the multi-arch build covers (and not under ``torch.compile`` tracing)."""
    from foldjet_engine.kernels._device import card_supported

    if torch.compiler.is_compiling():
        return False
    t = tensors[0]
    return t.is_cuda and all(x.dtype == torch.float32 and x.is_cuda for x in tensors) and card_supported(t.device)


class _AdaMod(torch.autograd.Function):
    """``y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]`` of ``x [R, C]``, ``sb [R, 2C]``; with ``delta``: ``x = a + delta`` first, returned too (the residual stream)."""

    @staticmethod
    def forward(ctx, a: Tensor, delta: Tensor | None, sb: Tensor):
        y, st, x = _ext().ada_fwd(a, a.new_empty(0) if delta is None else delta, sb)
        ctx.save_for_backward(x, sb, st)
        ctx.res = delta is not None
        return (x, y) if ctx.res else y

    @staticmethod
    def backward(ctx, *grads):
        x, sb, st = ctx.saved_tensors
        dres = grads[0] if ctx.res else None
        dy = (grads[1] if ctx.res else grads[0]).contiguous()
        dx, dsb = _ext().ada_bwd(x, sb, st, dy, x.new_empty(0) if dres is None else dres.contiguous())
        return dx, (dx if ctx.res else None), dsb


def ada_mod(x: Tensor, sb: Tensor) -> Tensor:
    """``sigmoid(sb[..., :C]) * LN(x) + sb[..., C:]`` (LayerNorm without affine, eps 1e-5, two-pass variance)."""
    c = x.shape[-1]
    return _AdaMod.apply(x.reshape(-1, c), None, sb.reshape(-1, 2 * c)).view(x.shape)


def res_ada_mod(a: Tensor, delta: Tensor, sb: Tensor) -> tuple[Tensor, Tensor]:
    """``x = a + delta`` and ``sigmoid(sb[..., :C]) * LN(x) + sb[..., C:]``: ``(x, y)`` (one kernel; the backward adds the residual gradient inside)."""
    c = a.shape[-1]
    x, y = _AdaMod.apply(a.reshape(-1, c), delta.reshape(-1, c), sb.reshape(-1, 2 * c))
    return x.view(a.shape), y.view(a.shape)


class _Fold(torch.autograd.Function):
    """The weights of ``LN(c) @ Weff + beff == (LN(c) * g + lb) @ [ws | wb] + [bs | 0]`` (the conditioning LayerNorm's affine folded into the scale and
    bias projections of an adaptive LayerNorm): ``Weff [K, 2C]``, ``beff [2C]``."""

    @staticmethod
    def forward(ctx, g: Tensor, lb: Tensor, ws: Tensor, wb: Tensor, bs: Tensor):
        ctx.save_for_backward(g, lb, ws, wb)
        return tuple(_ext().fold_fwd(g, lb, ws, wb, bs))

    @staticmethod
    def backward(ctx, dweff, dbeff):
        g, lb, ws, wb = ctx.saved_tensors
        return tuple(_ext().fold_bwd(g, lb, ws, wb, dweff.contiguous(), dbeff.contiguous()))


def fold_conditioning(g: Tensor, lb: Tensor, ws: Tensor, wb: Tensor, bs: Tensor) -> tuple[Tensor, Tensor]:
    return _Fold.apply(g, lb, ws, wb, bs)


def folded(c: int, k: int) -> bool:
    """Whether the folded modulation serves a conditioning width ``k`` and a channel ``c`` (the kernels' tiling: ``2c`` a multiple of 128)."""
    return c % 64 == 0 and k % 4 == 0 and c <= 1024


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o: Tensor, g: Tensor):
        ctx.save_for_backward(o, g)
        return _ext().gate_fwd(o, g)

    @staticmethod
    def backward(ctx, dy):
        o, g = ctx.saved_tensors
        return tuple(_ext().gate_bwd(o, g, dy.contiguous()))


def gate_merge(o: Tensor, g: Tensor) -> Tensor:
    """``o [B, H, L, 32] * sigmoid(g [B, L, H * 32])`` with the heads merged: ``[B, L, H * 32]``."""
    return _Gate.apply(o.contiguous(), g.contiguous())


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: Tensor):
        ctx.save_for_backward(t)
        return _ext().swiglu_fwd(t)

    @staticmethod
    def backward(ctx, dy):
        (t,) = ctx.saved_tensors
        return _ext().swiglu_bwd(t, dy.contiguous())


def swiglu(t: Tensor) -> Tensor:
    """``silu(t[..., :n]) * t[..., n:]``."""
    n2 = t.shape[-1]
    return _SwiGLU.apply(t.reshape(-1, n2).contiguous()).view(*t.shape[:-1], n2 // 2)


class _Dense(torch.autograd.Function):
    """``x @ w + bias`` with ``w [in, out]``: the cuBLAS calls of ``F.linear(x, w.t(), bias)`` and its backward, a contiguous weight gradient (autograd's
    transposed view is copied into ``.grad``) and the bias gradient by the column-sum kernel."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, bias: Tensor | None):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        return torch.nn.functional.linear(x, w.t(), bias)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        n = dy.shape[-1]
        dy2 = dy.reshape(-1, n)
        if not dy2.is_contiguous():
            dy2 = dy2.contiguous()
        dx = dy2.mm(w.t()).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = x.reshape(-1, x.shape[-1]).t().mm(dy2) if ctx.needs_input_grad[1] else None
        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = _ext().colsum(dy2) if n % 4 == 0 else dy2.sum(0)
        return dx, dw, db


def dense(x: Tensor, w: Tensor, bias: Tensor | None) -> Tensor:
    return _Dense.apply(x, w, bias)


def prebuild(target):
    """The build of the training kernels (kernels/_prebuild.py, family ``apnovo_train``): one multi-arch extension; fixed list (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm90", "sm100"):
        yield _ext
