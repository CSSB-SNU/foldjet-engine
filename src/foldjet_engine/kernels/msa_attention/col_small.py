"""The attention core of AlphaFold 2's MSA column attention over a SHALLOW MSA (1-4 rows; a design run has 2), forward and backward
(``cuda/col_small.cu``, any CUDA card with bf16: one warp per (column, head), the channel is the lane).

``o[n, s, h] = sum_t softmax_t(q[n, s, h] . k[n, t, h] + kb[n, t]) v[n, t, h]`` with fp32 statistics. ``q`` is already scaled by
``1/sqrt(32)`` (and rounded to bf16 as the module's own statement does), ``kb`` is the additive key bias ``1e9 (mask - 1)`` or ``None``.
The module's statements for this core (scale, logits einsum, mask add, softmax, value einsum, the casts around them and every
gradient of those) are two dozen tiny launches each way: here it is one each, and the backward recomputes the probabilities
(``S * S`` values a warp) so nothing is saved.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

N_HEAD, D_HEAD, MAX_ROWS = 8, 32, 4


@functools.lru_cache(maxsize=None)
def ext():
    """The extension (built on first use)."""
    ensure_cuda_home()
    return load_extension(
        name="msa_col_small",
        sources=[str(Path(__file__).parent / "cuda" / "col_small.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def refusal(query: torch.Tensor, n_head: int, d_head: int) -> str | None:
    """None if this path serves a ``[B, R, K, H, D]`` call (``K`` rows attend within each of the ``B R`` columns), else why not."""
    if query.dim() != 5 or not 1 <= query.shape[2] <= MAX_ROWS:
        return f"1..{MAX_ROWS} MSA rows, got {tuple(query.shape)}"
    if (n_head, d_head) != (N_HEAD, D_HEAD):
        return f"{n_head} heads of {d_head}: the kernels take {N_HEAD} of {D_HEAD}"
    if not query.is_cuda or query.dtype != torch.bfloat16:
        return f"bf16 CUDA activations, got {query.dtype} on {query.device}"
    return None


class _Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kb):
        ctx.save_for_backward(q, k, v, kb)
        return ext().col_small_fwd(q, k, v, kb)

    @staticmethod
    def backward(ctx, go):
        q, k, v, kb = ctx.saved_tensors
        dq, dk, dv = ext().col_small_bwd(q, k, v, kb, go.contiguous())
        return dq, dk, dv, None


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_bias: torch.Tensor | None = None) -> torch.Tensor:
    """``q``, ``k``, ``v`` ``[B, R, K, 8, 32]`` bf16 (``q`` scaled), ``key_bias`` ``[B, R, K]`` fp32 or ``None`` -> ``[B, R, K, 8, 32]`` bf16."""
    shape = q.shape
    n, s = shape[0] * shape[1], shape[2]
    flat = (t.reshape(n, s, N_HEAD, D_HEAD).contiguous() for t in (q, k, v))
    kb = q.new_empty(0, dtype=torch.float32) if key_bias is None else key_bias.reshape(n, s).float().contiguous()
    return _Core.apply(*flat, kb).reshape(shape)
