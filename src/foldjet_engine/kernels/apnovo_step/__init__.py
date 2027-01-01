"""CUDA kernels of the AlphaProtein-Novo denoiser block (``step.cu``): modulation (add + LayerNorm + sigmoid gate), SwiGLU, and the gated bf16
self- / cross-attention with a pair-logit bias. They replace what Inductor generated for the block (and cuDNN's SDPA plus its head-major copies);
the GEMMs stay cuBLAS / cuBLASLt calls of the module.

One extension (``apnovo_step_v1``), multi-arch SASS (sm80 / sm90 / sm100; no PTX: nothing JIT-compiles at first call, and an sm120 card takes the
reference path, ``_device.card_supported``), built by ``kernels/_prebuild`` (family ``apnovo_step``)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

#: warps (rows) per block of the modulation launch
WARPS = 1
HEAD_DIM = 32


@functools.lru_cache(maxsize=1)
def _ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="apnovo_step_v1",
        sources=[str(Path(__file__).with_name("step.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def _mq_ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="apnovo_mq_v1",
        sources=[str(Path(__file__).with_name("mq.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def mod_ln_bias(act: torch.Tensor, delta: torch.Tensor | None, m: torch.Tensor, bias: torch.Tensor, off: int) -> torch.Tensor:
    """:func:`mod_ln` on ``m + bias`` (``m`` the bias-free modulation product, ``bias`` the fp32 ``[3072]`` row of the block): the same fp32 sums as a product
    that had the bias as its GEMM epilogue, without the broadcast copy of the bias into the GEMM's output."""
    return _mq_ext().mod_ln_bias(act, act.new_empty(0) if delta is None else delta, m, bias, off, WARPS)


def mod_ln(act: torch.Tensor, delta: torch.Tensor | None, m: torch.Tensor, off: int) -> torch.Tensor:
    """``act += delta`` in place (fp32 ``[R, C]``; skipped for ``None``), then ``sigmoid(m[:, off:off+C]) * LN(act) + m[:, off+C:off+2C]``."""
    return _ext().mod_ln(act, act.new_empty(0) if delta is None else delta, m, off, WARPS)


def ln_rows(x: torch.Tensor, scale: torch.Tensor | None, bias: torch.Tensor | None) -> torch.Tensor:
    """Row LayerNorm of a contiguous fp32 tensor with upstream's fast variance (``E[x^2] - E[x]^2``), optional affine."""
    empty = x.new_empty(0)
    return _ext().ln_rows(x, empty if scale is None else scale, empty if bias is None else bias)


def swiglu(t: torch.Tensor) -> torch.Tensor:
    """``silu(t[:, :n]) * t[:, n:]`` of a contiguous fp32 gate | up projection ``[R, 2n]``."""
    return _ext().swiglu(t)


def attn_self(p: torch.Tensor, bias: torch.Tensor, scale: float, tc: int = 1) -> torch.Tensor:
    """Gated bf16 self-attention: ``p [B, L, 4, H, 32]`` fp32 (q, k, v, gate of one GEMM), ``bias [B, H, L, L]`` bf16; returns ``[B, L, H * 32]`` fp32.

    ``tc``: 0 the CUDA-core kernel; 1 the tensor-core kernel (``attn_tc_k``, the default; ``L`` a multiple of 32 from 128 to 512, keys split over warps), which
    falls back to the CUDA-core one for other shapes; 2 / 3 / 4 its alternative launch shapes (4 warps, two row tiles per warp, 16 warps; the tuning)."""
    return _ext().attn_self(p, bias, scale, tc)


def attn_cross(p: torch.Tensor, kv: torch.Tensor, bias: torch.Tensor, scale: float) -> torch.Tensor:
    """Gated bf16 cross-attention of the queries ``p`` over the motif rows ``kv``, with the pair-logit ``bias``."""
    return _ext().attn_cross(p, kv, bias, scale)


def pair_logits(mode: int, res, chain, c1, c2, pm, km, params, sc, bi, max_rel: int) -> torch.Tensor:
    """The conditioning pair stream of one design batch and its per-head attention logits (bf16 ``[B, 8, L, L]``, keys with ``km <= 0`` at the lowest
    bf16): ``mode`` 0 the token pair (``params`` = :func:`pack_pair` of the pair stream), 1 the unindexed motif rows' pair."""
    return _ext().pair_logits(mode, res, chain, c1, c2, pm, km, params, sc, bi, max_rel)


def split_heads(p: torch.Tensor, n_out: int) -> torch.Tensor:
    """``[n_out, B, H, L, 32]`` bf16 from the projections ``p [B, L, N, H, 32]`` (the SDPA route of many rows)."""
    return _ext().split_heads(p, n_out)


def gate_merge(o: torch.Tensor, p: torch.Tensor, gate: int) -> torch.Tensor:
    """``o [B, H, L, 32]`` times ``sigmoid(p[:, :, gate])``, as ``[B, L, H * 32]`` fp32."""
    return _ext().gate_merge(o, p, gate)


def prebuild(target):
    """The build of the denoiser step kernels (kernels/_prebuild.py, family ``apnovo_step``): one multi-arch extension (sm80 / sm90 / sm100); the model
    has no requirements row (``APNovoDenoiser`` takes a ``DenoiserInput``, not a tensor kwargs dict), so the list is fixed (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm86", "sm90", "sm100"):
        yield _ext
        yield _mq_ext
