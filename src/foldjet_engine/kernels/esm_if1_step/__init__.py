"""CUDA kernels of the ESM-IF1 decoder step: the residual add + LayerNorm + cast of every norm (``add_layernorm.cu``) and the key / value cache
write + one-query self-attention of a layer (``decode_attention.cu``), the cross-attention of the sample rows over the encoder keys (``cross_attention.cu``), one launch each, and the segmented mean of the GVP messages at their destination node (``segment_mean.cu``, the encoder).

Four extensions (``esm_if1_add_layernorm_v1``, ``esm_if1_decode_attention_v2``, ``esm_if1_cross_attention_v1``, ``esm_if1_segment_mean_v1``), multi-arch SASS (sm80 / sm90 / sm100; no PTX: nothing JIT-compiles at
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
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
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
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def _cross_ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="esm_if1_cross_attention_v1",
        sources=[str(Path(__file__).with_name("cross_attention.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def _segment_ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="esm_if1_segment_mean_v1",
        sources=[str(Path(__file__).with_name("segment_mean.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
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


#: queries per block of the cross-attention launch, and the static shared-memory budget of its scores
_CROSS_QUERIES = 8


def cross_attention_usable(q: torch.Tensor, k: torch.Tensor) -> bool:
    """``q [B * R, H * 64]``, ``k [B, H, T, 64]``: bf16 or fp32 (one dtype), contiguous, scores of 8 queries x T keys within 48 KiB of shared memory."""
    return (
        q.is_cuda
        and card_supported(q.device)
        and q.dtype == k.dtype
        and q.dtype in (torch.float32, torch.bfloat16)
        and q.is_contiguous()
        and k.is_contiguous()
        and k.dim() == 4
        and k.shape[-1] == 64
        and (_CROSS_QUERIES * 64 + _CROSS_QUERIES * k.shape[2] + 8 * _CROSS_QUERIES * 64 + _CROSS_QUERIES) * 4 <= 48 * 1024
    )


def cross_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_mask: torch.Tensor, rows: int) -> torch.Tensor:
    """Attention of every query row over the encoder keys of its backbone: ``q [B * R, H * 64]`` (the rows of backbone ``b`` together), ``k, v [B, H, T, 64]``,
    ``key_mask [B, T]`` bool (True = a real key). Scale ``64 ** -0.5`` inside; fp32 scores and softmax; returns ``[B * R, H * 64]`` in ``q``'s dtype."""
    return _cross_ext().cross_attention(q, k, v, key_mask, rows)


def segment_mean_usable(merged: torch.Tensor) -> bool:
    return merged.is_cuda and card_supported(merged.device) and merged.dtype == torch.float32 and merged.is_contiguous() and merged.shape[-1] % 4 == 0


def segment_mean(merged: torch.Tensor, destination: torch.Tensor, weight: torch.Tensor, nodes: int) -> torch.Tensor:
    """``merged [B, E, F]`` fp32 messages, ``destination [B, E]`` the node each belongs to, ``weight [B, E]``: the sum per node in the order of the edges
    (a stable sort by destination, so bitwise reproducible) divided by ``max(sum of weight, 1)``: ``[B, nodes, F]``."""
    order = destination.argsort(dim=1, stable=True)
    nodes_range = torch.arange(nodes + 1, device=destination.device).expand(destination.shape[0], -1).contiguous()
    starts = torch.searchsorted(destination.gather(1, order).contiguous(), nodes_range)
    return _segment_ext().segment_mean(merged, order.contiguous(), starts.contiguous(), weight.to(torch.float32).contiguous(), nodes)


def prebuild(target):
    """The builds of the ESM-IF1 decoder step (kernels/_prebuild.py, family ``esm_if1_step``): the add + LayerNorm and the cache-write + attention
    extensions, each one multi-arch (sm80 / sm90 / sm100). The decoder step has no requirements row (it is a backend of ``ESMIF1DecoderStep``, which
    is not a judged module), so the list is fixed (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm86", "sm90", "sm100"):
        yield _ext
        yield _attn_ext
        yield _cross_ext
        yield _segment_ext
