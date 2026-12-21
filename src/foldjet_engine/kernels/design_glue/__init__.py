"""CUDA kernels of the design models' elementwise glue (``design_glue.cu``), each with the backward its path needs.

One multi-arch extension (``design_glue_v1``: sm80 / sm90 / sm100 SASS, no PTX; an sm120 card takes the torch statements, ``_device.card_supported``), built by
``kernels/_prebuild`` (family ``design_glue``, a fixed list: the ops are autograd Functions of design connectors, not judged modules).

* :func:`esmc_rope`: ESM-C's rotary embedding of query and key, forward and backward, bit-equal to the bf16 torch statements it replaces.
"""

from __future__ import annotations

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
    def forward(ctx, q, k, cos, sin):  # noqa: ANN001
        ctx.save_for_backward(cos, sin)
        qo, ko = _ext().esmc_rope(q, k, cos, sin, False)
        return qo, ko

    @staticmethod
    def backward(ctx, gq, gk):  # noqa: ANN001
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


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Mini triangular update (BoltzGen's Miniformer pair block): the gates and layout changes around its two batched matmuls, with their backwards.
# ---------------------------------------------------------------------------------------------------------------------------------------------
import os  # noqa: E402


def off(name: str) -> bool:
    """``FOLDJET_DESIGN_GLUE_OFF`` (comma separated) names the launches that take their torch statements instead (a same-process A/B switch)."""
    return name in os.environ.get("FOLDJET_DESIGN_GLUE_OFF", "").split(",")


class _MtuIn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, mask):  # noqa: ANN001
        ctx.save_for_backward(y)
        ctx.mask = mask
        return _ext().mtu_in(y, mask)

    @staticmethod
    def backward(ctx, dp):  # noqa: ANN001
        (y,) = ctx.saved_tensors
        return _ext().mtu_in_bwd(dp.contiguous(), y, ctx.mask), None


class _MtuCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o1, o2, batch, fp32):  # noqa: ANN001
        ctx.q = o1.shape[0] // batch
        return _ext().mtu_cat(o1.contiguous(), o2.contiguous(), batch, fp32)

    @staticmethod
    def backward(ctx, do):  # noqa: ANN001
        d1, d2 = _ext().mtu_cat_bwd(do.contiguous(), ctx.q)
        return d1, d2, None, None


class _GateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, fp32):  # noqa: ANN001
        ctx.save_for_backward(z)
        return _ext().gate_mul(z, fp32)

    @staticmethod
    def backward(ctx, g):  # noqa: ANN001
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
    def forward(ctx, h):  # noqa: ANN001
        ctx.save_for_backward(h)
        return _ext().swiglu(h)

    @staticmethod
    def backward(ctx, g):  # noqa: ANN001
        (h,) = ctx.saved_tensors
        return _ext().swiglu_bwd(g.contiguous(), h)


def swiglu(h: torch.Tensor) -> torch.Tensor:
    """``h [..., 2F]`` bf16 (the fused up projection) -> ``silu(h[..., :F]) * h[..., F:]``, rounded as the bf16 torch ops are; differentiable."""
    return _Swiglu.apply(h.contiguous())
