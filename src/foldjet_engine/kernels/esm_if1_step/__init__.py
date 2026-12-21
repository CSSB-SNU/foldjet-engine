"""Residual add + LayerNorm + cast of the ESM-IF1 decoder step in one CUDA launch (``add_layernorm.cu``)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch
import torch.nn.functional as F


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


def card_supported(device: torch.device | int | str | None = None) -> bool:
    """Whether the extensions carry a kernel image for ``device``: SASS for sm80 (any 8.x), sm90 and sm100, no PTX (a first-call JIT is not shipped),
    so an sm120 card (RTX 5090) is refused and its callers take the reference path."""
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 8 or (major, minor) in ((9, 0), (10, 0))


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


#: warps of a block of the add + LayerNorm launch (one row per warp)
WARPS = 1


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
    extensions, each one multi-arch (sm80 / sm90 / sm100). The model has no requirements row (its only backend is pytorch), so the list is
    fixed, as for the families whose build does not depend on a shape."""
    if target.arch in ("sm80", "sm90", "sm100"):
        yield _ext
        yield _attn_ext
