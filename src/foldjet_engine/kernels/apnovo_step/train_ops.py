"""Training ops of the AlphaProtein-Novo denoiser (``train.cu``, extension ``apnovo_train_v1``): fused forward + backward ``torch.autograd.Function`` s
for the adaptive LayerNorm modulation (``sigmoid(s) * LN(x) + b``; the conditioning LayerNorm affine folded into the two projections), and a Dense layer whose bias gradient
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
    """``y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]`` of ``x [R, C]``, ``sb [R, 2C]`` (LayerNorm without affine, eps 1e-5, two-pass variance)."""

    @staticmethod
    def forward(ctx, x: Tensor, sb: Tensor):
        y, st = _ext().ada_fwd(x, sb)
        ctx.save_for_backward(x, sb, st)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, sb, st = ctx.saved_tensors
        return tuple(_ext().ada_bwd(x, sb, st, dy.contiguous()))


def ada_mod(x: Tensor, sb: Tensor) -> Tensor:
    """``sigmoid(sb[..., :C]) * LN(x) + sb[..., C:]``."""
    c = x.shape[-1]
    return _AdaMod.apply(x.reshape(-1, c), sb.reshape(-1, 2 * c)).view(x.shape)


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


class _Attention(torch.autograd.Function):
    """Training attention (``attn_fwd`` / ``attn_bwd`` of ``train.cu``): ``softmax(scale * q.k + bias, keys masked) @ v`` in fp32 on the CUDA cores, the
    probabilities recomputed in the backward (only the row log-sum-exp is saved)."""

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None, mask: Tensor, scale: float):
        o, lse = _ext().attn_fwd(q, k, v, bias, mask, scale)
        ctx.save_for_backward(q, k, v, bias, mask, o, lse)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, dout):
        q, k, v, bias, mask, o, lse = ctx.saved_tensors
        dq, dk, dv, db = _ext().attn_bwd(q, k, v, bias, mask, o, lse, dout.contiguous(), ctx.scale)
        return dq, dk, dv, (db if bias is not None and ctx.needs_input_grad[3] else None), None, None


def _dense(x: Tensor) -> bool:
    """Whether ``x`` covers its storage exactly once (any permutation of the dimensions)."""
    expected = 1
    for size, stride in sorted(zip(x.shape, x.stride(), strict=True), key=lambda p: p[1]):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


def attention_supported(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None) -> bool:
    """Whether the training attention kernel serves these operands: fp32 ``[B, T, H, 32]`` with (Lq, Lk) = (128, 128) and a bias, (32, 32) and a bias, or
    (128, 32) without."""
    if q.shape[-1] != 32 or (bias is not None) != (q.shape[1] == k.shape[1]) or (q.shape[1], k.shape[1]) not in ((128, 128), (32, 32), (128, 32)):
        return False
    for x in (q, k, v):
        if x.stride(-1) != 1 or x.stride(0) % 4 or x.stride(1) % 4 or x.stride(2) % 4 or x.data_ptr() % 16:
            return False
    return bias is None or _dense(bias)


def attention(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None, mask: Tensor, scale: float) -> Tensor:
    """``[B, Lq, H, 32]`` attention output (see :func:`attention_supported`); ``mask [B, Lk]`` (valid where > 0)."""
    return _Attention.apply(q, k, v, bias, mask.to(torch.float32).contiguous(), scale)


def prebuild(target):
    """The build of the training kernels (kernels/_prebuild.py, family ``apnovo_train``): one multi-arch extension; fixed list (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm90", "sm100"):
        yield _ext


def optimizer_tail(
    params: list[Tensor], grads: list[Tensor], exp_avg: list[Tensor], exp_avg_sq: list[Tensor], ema: list[Tensor],
    step: Tensor, lr: Tensor, ema_w: Tensor, *, clip: float, betas: tuple[float, float], eps: float, weight_decay: float,
) -> Tensor:
    """Global gradient norm, clipping, the AdamW update and the EMA update (``ema += ema_w * (param - ema)``) in one pass over the parameters; the
    gradients are clipped in registers, not rewritten. ``step`` is the step counter, already incremented, of a representative parameter. Returns the
    norm (0-d). fp32 contiguous CUDA tensors, the bias-corrected AdamW of ``torch.optim.AdamW`` (decoupled decay, no amsgrad)."""
    out = _ext().opt_tail(params, grads, exp_avg, exp_avg_sq, ema, step, lr, ema_w, clip, betas[0], betas[1], eps, weight_decay)
    return out[0]
