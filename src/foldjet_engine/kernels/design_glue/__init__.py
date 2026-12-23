"""CUDA kernels of the design models' elementwise glue (``design_glue.cu``), each with the backward its path needs.

One multi-arch extension (``design_glue_v1``: sm80 / sm90 / sm100 SASS, no PTX; an sm120 card takes the torch statements, ``_device.card_supported``), built by
``kernels/_prebuild`` (family ``design_glue``, a fixed list: the ops are autograd Functions of design connectors, not judged modules).

* :func:`esmc_rope`: ESM-C's rotary embedding of query and key, forward and backward, bit-equal to the bf16 torch statements it replaces.
"""

from __future__ import annotations
from foldjet_engine import _switches as _sw

import functools
from pathlib import Path

import torch


@functools.lru_cache(maxsize=1)
def _ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="design_glue_v1",
        sources=[str(Path(__file__).with_name("design_glue.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def supported(x: torch.Tensor) -> bool:
    """Whether the launch serves ``x`` (a CUDA bf16 tensor on a card the multi-arch build carries)."""
    from foldjet_engine.kernels._device import card_supported

    return x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 4 and x.stride(-1) == 1 and card_supported(x.device)


class _EsmcRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        qo, ko = _ext().esmc_rope(q, k, cos, sin, False)
        return qo, ko

    @staticmethod
    def backward(ctx, gq, gk):
        cos, sin = ctx.saved_tensors
        dq, dk = _ext().esmc_rope(gq, gk, cos, sin, True)
        return dq, dk, None, None


def esmc_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, k)`` ``[B, L, H, D]`` bf16 rotated by the tables ``cos, sin`` ``[L, D/2]`` bf16 (half-split layout): one launch, differentiable."""
    cos, sin = cos.contiguous(), sin.contiguous()
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _EsmcRope.apply(q, k, cos, sin)
    out = _ext().esmc_rope(q, k, cos, sin, False)
    return out[0], out[1]


def prebuild(target):
    """The build of the design glue (kernels/_prebuild.py, family ``design_glue``): one multi-arch extension; fixed list (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm90", "sm100"):
        yield _ext
        yield _esmc_ext


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Mini triangular update (BoltzGen's Miniformer pair block): the gates and layout changes around its two batched matmuls, with their backwards.
# ---------------------------------------------------------------------------------------------------------------------------------------------
import os


def off(name: str) -> bool:
    """``FOLDJET_DESIGN_GLUE_OFF`` (comma separated) names the launches that take their torch statements instead (a same-process A/B switch)."""
    return name in _sw.ENV.get("FOLDJET_DESIGN_GLUE_OFF", "").split(",")


class _MtuIn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, mask):
        ctx.save_for_backward(y)
        ctx.mask = mask
        return _ext().mtu_in(y, mask)

    @staticmethod
    def backward(ctx, dp):
        (y,) = ctx.saved_tensors
        return _ext().mtu_in_bwd(dp.contiguous(), y, ctx.mask), None


class _MtuCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o1, o2, batch, fp32):
        ctx.q = o1.shape[0] // batch
        return _ext().mtu_cat(o1.contiguous(), o2.contiguous(), batch, fp32)

    @staticmethod
    def backward(ctx, do):
        d1, d2 = _ext().mtu_cat_bwd(do.contiguous(), ctx.q)
        return d1, d2, None, None


class _GateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, fp32):
        ctx.save_for_backward(z)
        return _ext().gate_mul(z, fp32)

    @staticmethod
    def backward(ctx, g):
        (z,) = ctx.saved_tensors
        return _ext().gate_mul_bwd(g.contiguous(), z), None


def mtu_in(y: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``y [B, N, N, 2D]`` bf16 (projection and gate) -> ``[4, B * D/4, N, N]`` bf16 plane-major matrices ``(a1, b1, a2, b2)``: ``y1 * sigmoid(y2)``
    masked by ``mask [B, N]`` bool (rows and columns), one rounding. Differentiable."""
    return _MtuIn.apply(y.contiguous(), None if mask is None else mask.contiguous())


def mtu_cat(o1: torch.Tensor, o2: torch.Tensor, batch: int, *, fp32: bool) -> torch.Tensor:
    """The two contractions ``[B * q, N, N]`` bf16 -> the channel-last pair ``[B, N, N, 2q]`` (fp32 or bf16). Differentiable."""
    return _MtuCat.apply(o1, o2, batch, fp32)


def gate_mul(z: torch.Tensor, *, fp32: bool) -> torch.Tensor:
    """``z [..., 2D]`` bf16 -> ``z[..., :D] * sigmoid(z[..., D:])`` (fp32 or bf16). Differentiable."""
    return _GateMul.apply(z.contiguous(), fp32)


class _Swiglu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h):
        ctx.save_for_backward(h)
        return _ext().swiglu(h)

    @staticmethod
    def backward(ctx, g):
        (h,) = ctx.saved_tensors
        return _ext().swiglu_bwd(g.contiguous(), h)


def swiglu(h: torch.Tensor) -> torch.Tensor:
    """``h [..., 2F]`` bf16 (the fused up projection) -> ``silu(h[..., :F]) * h[..., F:]``, rounded as the bf16 torch ops are; differentiable."""
    return _Swiglu.apply(h.contiguous())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# ESM-C block glue of the masked-LM gradient (``esmc_block.cu``, extension ``design_glue_esmc_v1``): residual add + LayerNorm, QK norm + rotary,
# each one launch, forward and input-gradient backward (the language model's weights are frozen: no parameter gradient exists).
# ---------------------------------------------------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _esmc_ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="design_glue_esmc_v1",
        sources=[str(Path(__file__).with_name("esmc_block.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _rows(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


class _AddLn(torch.autograd.Function):
    """``x2 = bf(x + bf(a / scale))``, ``xn = LayerNorm(x2)`` (bf16 out, fp32 statistics): ``(x2, xn)``."""

    @staticmethod
    def forward(ctx, x, a, weight, bias, scale, eps):
        xo, xn, mean, rstd = _esmc_ext().add_ln_fwd(x, a, weight, bias, scale, eps)
        ctx.save_for_backward(xo, mean, rstd, weight)
        ctx.scale = scale
        return xo, xn

    @staticmethod
    def backward(ctx, dxo, dxn):
        xo, mean, rstd, weight = ctx.saved_tensors
        if dxn is None:
            dxn = torch.zeros_like(xo)
        dx, da = _esmc_ext().ln_bwd(_rows(dxn), xo, mean, rstd, weight, None if dxo is None else _rows(dxo), ctx.scale, True)
        return dx, da, None, None, None, None


class _Ln(torch.autograd.Function):
    """``xn = LayerNorm(x)`` (bf16 out, fp32 statistics)."""

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        _, xn, mean, rstd = _esmc_ext().add_ln_fwd(x, None, weight, bias, 1.0, eps)
        ctx.save_for_backward(x, mean, rstd, weight)
        return xn

    @staticmethod
    def backward(ctx, dxn):
        x, mean, rstd, weight = ctx.saved_tensors
        dx, _ = _esmc_ext().ln_bwd(_rows(dxn), x, mean, rstd, weight, None, 1.0, False)
        return dx, None, None, None


def esmc_add_ln(
    x: torch.Tensor, a: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, scale: float, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual add ``x + a / scale`` (bf16 stream) and the LayerNorm of the sum in one launch: ``(x + a / scale, LayerNorm(x + a / scale))``."""
    return _AddLn.apply(_rows(x), _rows(a), weight, bias, float(scale), float(eps))


def esmc_ln(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    """``LayerNorm(x)`` as bf16 (fp32 statistics), differentiable in ``x``."""
    return _Ln.apply(_rows(x), weight, bias, float(eps))


class _QkRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, wq, wk, cos, sin, batch, length, head_dim, eps):
        q, k, v, stats = _esmc_ext().qkr_fwd(qkv, wq, wk, cos, sin, length, head_dim, eps)
        ctx.save_for_backward(qkv, stats, wq, wk, cos, sin)
        ctx.dims = (length, head_dim)
        d = q.shape[-1]
        return q.view(batch, length, d), k.view(batch, length, d), v.view(batch, length, d)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, stats, wq, wk, cos, sin = ctx.saved_tensors
        length, head_dim = ctx.dims
        shape = (qkv.shape[0] // length, length, qkv.shape[-1] // 3)

        def prep(g):
            if g is None:
                return qkv.new_zeros(shape)
            if g.stride(-1) != 1 or g.stride(0) % 8 or g.stride(1) % 8 or g.data_ptr() % 16:
                return g.contiguous()
            return g

        dqkv = _esmc_ext().qkr_bwd(prep(dq), prep(dk), prep(dv), qkv, stats, wq, wk, cos, sin, length, head_dim)
        return dqkv, None, None, None, None, None, None, None, None


def esmc_qk_rope(
    qkv: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, batch: int, length: int, head_dim: int, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``qkv [B * L, 3D]`` bf16 (the fused projection) -> ``q, k, v`` ``[B, L, D]``: QK LayerNorm (weights ``wq`` / ``wk``, no bias) and the half-split rotary
    of q and k (tables ``cos`` / ``sin`` ``[>= L, head_dim / 2]`` bf16), v copied. One launch; differentiable in ``qkv``."""
    return _QkRope.apply(_rows(qkv), wq, wk, cos.contiguous(), sin.contiguous(), batch, length, head_dim, float(eps))


def esmc_block_supported(x: torch.Tensor, width: int) -> bool:
    """Whether the block glue serves a stream ``x`` of this width: a CUDA bf16 tensor on a card the multi-arch build carries, width a multiple of 256."""
    from foldjet_engine.kernels._device import card_supported

    return x.is_cuda and x.dtype == torch.bfloat16 and width % 256 == 0 and width <= 4096 and card_supported(x.device)


class _SwigluV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h):
        ctx.save_for_backward(h)
        return _esmc_ext().swiglu_v(h)

    @staticmethod
    def backward(ctx, g):
        (h,) = ctx.saved_tensors
        return _esmc_ext().swiglu_v_bwd(g.contiguous(), h)


def esmc_swiglu(h: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu` (same arithmetic, bit-equal) with eight columns per thread, for the block glue's extension. ``h [..., 2F]`` bf16, ``F % 8 == 0``."""
    return _SwigluV.apply(h.contiguous())
