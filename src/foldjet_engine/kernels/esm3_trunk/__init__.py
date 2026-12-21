"""CUDA kernels of the ESM3 trunk block (``esm3_trunk.cu``): the rotary embedding of query and key, the SwiGLU gate and the geometric-attention core.

One extension (``esm3_trunk_v1``), multi-arch SASS (sm80 / sm90 / sm100; no PTX: nothing JIT-compiles at first call, and an sm120 card takes the
reference path, ``_device.card_supported``), built by ``kernels/_prebuild`` (family ``esm3_trunk``). The rotary and SwiGLU launches reproduce the torch
statements they replace bit for bit; the geometric-attention core (online softmax) agrees to fp32 rounding.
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
        name="esm3_trunk_v1",
        sources=[str(Path(__file__).with_name("esm3_trunk.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def rotary_qk(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``q, k [B, L, H * D]`` bf16, ``cos, sin [L, D]`` fp32 -> both rotated, ``[B, L, H, D]``."""
    out = _ext().rotary_qk(q, k, cos, sin, heads)
    return out[0], out[1]


def swiglu(x: torch.Tensor) -> torch.Tensor:
    """``x [..., 2 * H]`` bf16 (gate | up) -> ``silu(gate) * up`` ``[..., H]``."""
    return _ext().swiglu(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], x.shape[-1] // 2)


def geometric_attention(
    qd: torch.Tensor,
    kd: torch.Tensor,
    qr: torch.Tensor,
    kr: torch.Tensor,
    val: torch.Tensor,
    rot_w: torch.Tensor,
    dist_w: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """The attention core of ESM3's geometric attention, ``[B, L, V, 3]`` fp32 in and out (see ``modules/esm3.GeometricAttentionCore``)."""
    return _ext().geometric_attention(qd, kd, qr, kr, val, rot_w, dist_w, valid)


def prebuild(target, rows):
    """The build of the ESM3 trunk family (kernels/_prebuild.py): one shape-independent multi-arch extension, built when some row of
    ``RotaryQK`` / ``SwiGLUGate`` / ``GeometricAttentionCore`` (the modules that launch it) needs the family."""
    if rows and target.arch in ("sm80", "sm90", "sm100"):
        yield _ext
