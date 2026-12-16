"""The fp32 residual stream's add in ONE pass (``modules/stream.py``), portable Triton: ``new = chain + keep * update`` (fp32) and
``cast = bf16(new)``; backward ``G = g_new + g_cast`` and ``g_update = bf16(keep * G)``. Flat elementwise over ``[rows, C]``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 2048


@triton.jit
def _fwd(CHAIN, UPD, KEEP, OUT, CAST, numel, C, HAS_KEEP: tl.constexpr, WANT_CAST: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    c = tl.load(CHAIN + offs, mask=m, other=0.0)
    u = tl.load(UPD + offs, mask=m, other=0.0).to(tl.float32)
    if HAS_KEEP:
        k = tl.load(KEEP + offs // C, mask=m, other=0) != 0
        c = tl.where(k, c + u, c)
    else:
        c = c + u
    tl.store(OUT + offs, c, mask=m)
    if WANT_CAST:
        tl.store(CAST + offs, c.to(tl.bfloat16), mask=m)


@triton.jit
def _bwd(GNEW, GCAST, KEEP, GCHAIN, GUPD, numel, C, HAS_KEEP: tl.constexpr, HAS_CAST: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    g = tl.load(GNEW + offs, mask=m, other=0.0)
    if HAS_CAST:
        g = g + tl.load(GCAST + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(GCHAIN + offs, g, mask=m)
    if HAS_KEEP:
        k = tl.load(KEEP + offs // C, mask=m, other=0) != 0
        g = tl.where(k, g, 0.0)
    tl.store(GUPD + offs, g.to(tl.bfloat16), mask=m)


def forward(chain, update, keep, want_cast):
    out = torch.empty_like(chain)
    cast = torch.empty_like(update) if want_cast else update.new_empty(0)
    n = chain.numel()
    _fwd[(triton.cdiv(n, _BLOCK),)](chain, update, keep, out, cast, n, chain.shape[-1], HAS_KEEP=keep.numel() > 0, WANT_CAST=want_cast, BLOCK=_BLOCK, num_warps=8)
    return [out, cast]


def backward(g_new, g_cast, keep):
    gc = torch.empty_like(g_new)
    gu = g_new.new_empty(g_new.shape, dtype=torch.bfloat16)
    n = g_new.numel()
    _bwd[(triton.cdiv(n, _BLOCK),)](g_new, g_cast, keep, gc, gu, n, g_new.shape[-1], HAS_KEEP=keep.numel() > 0, HAS_CAST=g_cast.numel() > 0, BLOCK=_BLOCK, num_warps=8)
    return [gc, gu]
