"""CUDA kernels of the ESM-IF1 decoder step: the residual add + LayerNorm + cast of every norm (``add_layernorm.cu``) and the key / value cache
write + one-query self-attention of a layer (``decode_attention.cu``), one launch each.

Two extensions (``esm_if1_add_layernorm_v1``, ``esm_if1_decode_attention_v2``), multi-arch SASS (sm80 / sm90 / sm100; no PTX: nothing JIT-compiles at
first call, and an sm120 card takes the reference path, ``_device.card_supported``), built by ``kernels/_prebuild`` (family ``esm_if1_step``).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch
import torch.nn.functional as F

from foldjet_engine.kernels._device import card_supported

#: warps of a block of the add + LayerNorm launch (one row per warp)
WARPS = 1


@functools.lru_cache(maxsize=1)
def _ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="esm_if1_add_layernorm_v1",
        sources=[str(Path(__file__).with_name("add_layernorm.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def _attn_ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="esm_if1_decode_attention_v2",
        sources=[str(Path(__file__).with_name("decode_attention.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def usable(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and card_supported(x.device)
        and x.dtype == torch.float32
        and x.is_contiguous()
        and x.shape[-1] % 4 == 0
        and x.shape[-1] <= 1024
    )


def add_layernorm(x: torch.Tensor, delta: torch.Tensor | None, norm: torch.nn.LayerNorm, *, out_bf16: bool) -> torch.Tensor:
    """``x += delta`` in place (fp32 stream, ``[..., D]``), then ``LayerNorm(x)`` in fp32 rounded to bf16 when ``out_bf16``. ``delta=None``: only the norm."""
    shape = x.shape
    if not usable(x) or norm.weight.dtype != torch.float32:
        if delta is not None:
            x.add_(delta)
        y = F.layer_norm(x.float(), (shape[-1],), norm.weight, norm.bias, norm.eps)
        return y.to(torch.bfloat16) if out_bf16 else y
    empty = x.new_empty(0) if delta is None else delta.contiguous().view(-1, shape[-1])
    return _ext().add_layernorm(x.view(-1, shape[-1]), empty, norm.weight, norm.bias, norm.eps, out_bf16, WARPS).view(shape)


def attention_usable(qkv: torch.Tensor, cache: torch.Tensor, limit: int) -> bool:
    return (
        qkv.is_cuda
        and card_supported(qkv.device)
        and qkv.dtype == cache.dtype
        and qkv.dtype in (torch.float32, torch.bfloat16)
        and qkv.is_contiguous()
        and cache.is_contiguous()
        and cache.shape[-1] == 64
        and (limit + 64 + 512 + 8) * 4 <= 48 * 1024
    )


def decode_attention(qkv: torch.Tensor, self_k: torch.Tensor, self_v: torch.Tensor, position: torch.Tensor, limit: int) -> torch.Tensor:
    """Write this position's key / value (``qkv [N, 3 * H * 64]``: q pre-scaled | k | v) into the cache layer ``self_k / self_v [N, H, L, 64]`` and
    return the attention of the query over the slots ``0 .. position`` as ``[N, H * 64]``."""
    return _attn_ext().decode_attention(qkv, self_k, self_v, position.view(1), limit)


def prebuild(target):
    """The builds of the ESM-IF1 decoder step (kernels/_prebuild.py, family ``esm_if1_step``): the add + LayerNorm and the cache-write + attention
    extensions, each one multi-arch (sm80 / sm90 / sm100). The decoder step has no requirements row (it is a backend of ``ESMIF1DecoderStep``, which
    is not a judged module), so the list is fixed (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm90", "sm100"):
        yield _ext
        yield _attn_ext
