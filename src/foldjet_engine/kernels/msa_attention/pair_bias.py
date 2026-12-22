"""The pair bias of AlphaFold 2's MSA row attention in one pass over the pair tensor (``cuda/pair_bias.cu``), forward and backward.

``bias[h, i, j] = sum_c LN(z[i, j, :])[c] W[h, c]`` (8 heads, 128 channels). The reference statement is a LayerNorm (read + write of the whole
``[L, L, 128]`` pair), the head projection (a skinny GEMM that reads it again) and a permute; this reads the pair once and writes ``[8, L, L]``.
The backward reads the pair and the bias gradient once and writes the pair gradient (the LayerNorm backward, the projection's data gradient).
The LayerNorm offset is not read: it adds one constant per head to every key of a query row, which the softmax over the keys cancels exactly
(its gradient is zero, and so it is returned). The weight gradients (the LayerNorm scale, the projection) are served by a torch composition
when they are asked for (``needs_input_grad``); a design run, which descends only the sequence, never asks.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

N_HEAD, D_PAIR = 8, 128


@functools.cache
def ext():
    """The extension (built on first use)."""
    ensure_cuda_home()
    return load_extension(
        name="msa_pair_bias",
        sources=[str(Path(__file__).parent / "cuda" / "pair_bias.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def refusal(pair: torch.Tensor, n_head: int) -> str | None:
    """None if this path serves the call, else why it does not."""
    if pair.dim() != 4 or pair.shape[0] != 1 or pair.shape[1] != pair.shape[2] or pair.shape[3] != D_PAIR:
        return f"pair must be [1, L, L, {D_PAIR}], got {tuple(pair.shape)}"
    if n_head != N_HEAD:
        return f"{n_head} heads: the kernels take {N_HEAD}"
    if not pair.is_cuda or pair.dtype not in (torch.float32, torch.bfloat16):
        return f"fp32 / bf16 CUDA pair, got {pair.dtype} on {pair.device}"
    return None


class _PairBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, gamma, w, beta, eps):
        ctx.save_for_backward(z, gamma, w, beta)  # beta: only its shape and dtype are used (the zero gradient, below)
        ctx.eps = eps
        return ext().pair_bias_fwd(z, gamma, w, eps)

    @staticmethod
    def backward(ctx, dbias):
        z, gamma, w, beta = ctx.saved_tensors
        dbias = dbias.contiguous()
        dz = ext().pair_bias_bwd(z, dbias, gamma, w, ctx.eps) if ctx.needs_input_grad[0] else None
        dgamma = dw = None
        # the offset: one constant per head on every key of a query row, which the softmax cancels, so its gradient is exactly zero
        # (returned, not None: the parameter has a gradient like the reference route gives it)
        dbeta = torch.zeros_like(beta) if ctx.needs_input_grad[3] else None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:  # the weights: the composition (not a design run's path)
            zf = z.float()
            mean = zf.mean(-1, keepdim=True)
            xhat = (zf - mean) * torch.rsqrt(zf.var(-1, unbiased=False, keepdim=True) + ctx.eps)
            if ctx.needs_input_grad[2]:
                dw = torch.einsum("hij,ijc->hc", dbias, xhat * gamma)
            if ctx.needs_input_grad[1]:
                dgamma = (torch.einsum("hij,hc->ijc", dbias, w) * xhat).sum((0, 1))
        return dz, dgamma, dw, dbeta, None


def pair_bias(pair: torch.Tensor, gamma: torch.Tensor, w: torch.Tensor, eps: float = 1e-5, beta: torch.Tensor | None = None) -> torch.Tensor:
    """``pair`` ``[1, L, L, 128]``, ``gamma`` ``[128]`` (LayerNorm scale), ``w`` ``[8, 128]`` -> ``[1, 8, L, L]`` fp32.

    ``beta`` ``[128]`` (the LayerNorm offset), when the module has one: it does not enter the bias (see the module docstring), its gradient is zero."""
    b = None if beta is None else beta.float().contiguous()
    return _PairBias.apply(pair[0].contiguous(), gamma.float().contiguous(), w.float().contiguous(), b, float(eps))[None]
