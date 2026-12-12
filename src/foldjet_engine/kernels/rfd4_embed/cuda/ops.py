"""RFD4-Proteina initial pair representation on H100 (``embed.cu``): see the file header for the arithmetic."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import torch

from foldjet_engine.kernels._grad_into import accumulate

_dir = Path(__file__).parent

#: feature kinds of ``embed.cu``
DIST, ONEHOT, VALUE, EQUAL = 0, 1, 2, 3


class PairFeatures(NamedTuple):
    """The pair features of one batch: per feature its source tensor, kind, first column and width; the distance bin limits."""

    sources: list[torch.Tensor]
    kinds: list[int]
    columns: list[int]
    widths: list[int]
    limits: list[float]


@functools.lru_cache(maxsize=None)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name="rfd4_embed_sm90", sources=[str(_dir / "embed.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes("90a"), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_HALF_OPERATORS__",
                                                          "-U__CUDA_NO_HALF_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def supported(weight: torch.Tensor, mask: torch.Tensor) -> str | None:
    """None when :func:`pair_embed` serves this Linear weight [H, K] and mask [B, N], else the reason."""
    if not (weight.is_cuda and torch.cuda.get_device_capability(weight.device) == (9, 0)):
        return "H100 (sm_90) only"
    h, k = weight.shape
    if h not in (128, 256, 384):
        return f"pair width {h}: 128, 256 or 384"
    # the kernels keep the [K, H] bf16 weight in shared memory (the backward also an [8, H] fp32 reduce tile)
    if k > 128 or k * h * 2 + 8 * h * 4 + 16 > 227 * 1024:
        return f"{k} feature channels at width {h}"
    if weight.dtype != torch.float32 or mask.dtype != torch.bool:
        return "fp32 weight, bool mask"
    return None


class _PairEmbed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ln_weight, gamma, beta, mask, features: PairFeatures, eps1: float, eps2: float):  # noqa: ANN001, ANN205
        f = features
        mask = mask.contiguous()
        out, wt = ext().pair_fwd(f.sources, f.kinds, f.columns, f.widths, f.limits, weight.contiguous(), ln_weight.contiguous(),
                                 gamma.contiguous(), beta.contiguous(), mask, eps1, eps2)
        ctx.save_for_backward(wt, ln_weight, gamma, mask, *f.sources)
        ctx.meta = (f.kinds, f.columns, f.widths, f.limits, eps1, eps2, gamma.dtype, beta.dtype)
        ctx.params = (weight, ln_weight)
        return out

    @staticmethod
    def backward(ctx, dz):  # noqa: ANN001, ANN205
        wt, ln_weight, gamma, mask, *sources = ctx.saved_tensors
        kinds, columns, widths, limits, eps1, eps2, gdt, bdt = ctx.meta
        dy, x, dln, dg, db = ext().pair_bwd(sources, kinds, columns, widths, limits, wt, ln_weight.contiguous(), gamma.contiguous(), mask,
                                            dz.to(torch.bfloat16).contiguous(), eps1, eps2)
        k = wt.shape[0]
        dw = torch.mm(dy.view(-1, dy.shape[-1]).t(), x, out_dtype=torch.float32)   # [H, Kp]: the Linear's weight gradient, fp32 sums
        dw = dw[:, :k]  # a view: added into .grad as it is, made contiguous only when returned
        dw, dln = accumulate(ctx.params, [dw, dln])  # into .grad where it takes them (_grad_into)
        dw = dw.contiguous() if dw is not None else None
        ctx.params = None
        return dw, dln, dg.to(gdt), db.to(bdt), None, None, None, None


def pair_embed(weight: torch.Tensor, ln_weight: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, mask: torch.Tensor,
               features: PairFeatures, eps1: float, eps2: float) -> torch.Tensor:
    """``z`` [B, N, N, H] bf16: the projected, RMSNormed (``ln_weight``), AdaLN-modulated (``gamma``, ``beta`` [B, H]) pair features."""
    return _PairEmbed.apply(weight, ln_weight, gamma, beta, mask, features, eps1, eps2)
