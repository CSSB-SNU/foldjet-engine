"""RFD4-Proteina initial pair representation on H100 (``embed.cu``): see the file header for the arithmetic."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import torch

from foldjet_engine.kernels._grad_into import accumulate, fresh, target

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


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name=f"rfd4_embed_{arch}", sources=[str(_dir / "embed.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_HALF_OPERATORS__",
                                                          "-U__CUDA_NO_HALF_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def supported(weight: torch.Tensor, mask: torch.Tensor) -> str | None:
    """None when :func:`pair_embed` serves this Linear weight [H, K] and mask [B, N], else the reason."""
    if not (weight.is_cuda and torch.cuda.get_device_capability(weight.device) in ((9, 0), (8, 6))):
        return "H100 (sm_90) or Ampere (sm_86) only"
    h, k = weight.shape
    if h not in (128, 256, 384):
        return f"pair width {h}: 128, 256 or 384"
    # the kernels keep the [K, H] bf16 weight in shared memory (the backward also an [8, H] fp32 reduce tile)
    max_smem = getattr(torch.cuda.get_device_properties(weight.device), "shared_memory_per_block_optin", 0)
    if not max_smem:
        max_smem = 99 * 1024 if torch.cuda.get_device_capability(weight.device) == (8, 6) else 227 * 1024
    if k > 128 or k * h * 2 + 8 * h * 4 + 16 > max_smem:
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


class CondTimes(NamedTuple):
    """The per-example conditioning features (time embeddings only): per feature its t [B] fp32, first column and width; the
    exponent factor -log(max_positions) / (half - 1) per feature; max_positions; the feature count F; the four RMSNorm eps
    (cond ln_out, norm_cond)."""

    ts: list[torch.Tensor]
    columns: list[int]
    widths: list[int]
    gs: list[float]
    max_positions: float
    width: int
    eps: tuple[float, float]


def _slot(param: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    """Where a gradient of ``param`` goes: (tensor, add?, returned?)."""
    g = fresh(param)
    if g is not None:
        return g, 0, False
    g = target(param)
    if g is not None:
        return g, 1, False
    return torch.empty_like(param, dtype=torch.float32), 0, True


class _PairEmbedCond(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mask, features: PairFeatures, cond: CondTimes, eps1: float, eps2: float, weight, ln_weight, w_lin, w_ln, w_nc, wg, bg,
                wb):  # noqa: ANN001, ANN205
        e = ext()
        mask = mask.contiguous()
        cps = [p.contiguous() for p in (w_lin, w_ln, w_nc, wg, bg, wb)]
        gamma, beta, save, rs = e.cond_fwd(cond.ts, cond.columns, cond.widths, cond.gs, cond.max_positions, cond.width, mask, *cps,
                                           cond.eps[0], cond.eps[1])
        f = features
        out, wt = e.pair_fwd(f.sources, f.kinds, f.columns, f.widths, f.limits, weight.contiguous(), ln_weight.contiguous(), gamma, beta,
                             mask, eps1, eps2)
        ctx.save_for_backward(wt, ln_weight, gamma, mask, save, rs, *cps, *f.sources)
        ctx.meta = (f.kinds, f.columns, f.widths, f.limits, eps1, eps2)
        ctx.params = (weight, ln_weight, w_lin, w_ln, w_nc, wg, bg, wb)
        return out

    @staticmethod
    def backward(ctx, dz):  # noqa: ANN001, ANN205
        wt, ln_weight, gamma, mask, save, rs, w_lin, w_ln, w_nc, wg, bg, wb, *sources = ctx.saved_tensors
        kinds, columns, widths, limits, eps1, eps2 = ctx.meta
        weight, ln_param, *cparams = ctx.params
        ctx.params = None
        e = ext()
        dy, x, dln, dg, db = e.pair_bwd(sources, kinds, columns, widths, limits, wt, ln_weight.contiguous(), gamma, mask,
                                        dz.to(torch.bfloat16).contiguous(), eps1, eps2)
        k = wt.shape[0]
        dw = torch.mm(dy.view(-1, dy.shape[-1]).t(), x, out_dtype=torch.float32)[:, :k]
        dw, dln = accumulate([weight, ln_param], [dw, dln])
        dw = dw.contiguous() if dw is not None else None
        outs, add, ret = [], 0, []
        for i, p in enumerate(cparams):
            g, a, returned = _slot(p)
            outs.append(g)
            add |= a << i
            ret.append(g if returned else None)
        e.cond_bwd(dg, db, gamma, save, rs, w_ln, w_nc, wg, wb, outs, add)
        return (None, None, None, None, None, dw, dln, *ret)


def pair_embed_cond(mask: torch.Tensor, features: PairFeatures, cond: CondTimes, eps1: float, eps2: float, weight: torch.Tensor,
                    ln_weight: torch.Tensor, cond_params: list[torch.Tensor]) -> torch.Tensor:
    """:func:`pair_embed` with the AdaLN's gamma, beta made from the time embeddings ``cond`` by the cond factory's Linear and ln_out
    weight, ``norm_cond``'s weight, ``to_gamma``'s weight and bias and ``to_beta``'s weight (``cond_params``, in that order)."""
    return _PairEmbedCond.apply(mask, features, cond, eps1, eps2, weight, ln_weight, *cond_params)
