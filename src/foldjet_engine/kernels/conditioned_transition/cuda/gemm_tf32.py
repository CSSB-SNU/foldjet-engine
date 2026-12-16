"""``gemm_tf32_m64_sm90.cu``: fp32 C = A B^T on the TF32 tensor cores, native 64-row tiles, for the token DiT's fp32 transition squeeze. The operands are read as they are by TMA
(truncated to TF32): the caller passes A rounded to TF32 (its producer rounds) and B a TF32-rounded weight copy (``round_tf32``)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels import _capture

_dir = Path(__file__).parent
_ROUNDED: dict = _capture.weight_cache("conditioned_transition.tf32_rounded_weights")  # a weight's TF32 (to nearest) copy, per version


def round_tf32(w: torch.Tensor) -> torch.Tensor:
    """``w`` rounded to TF32 (to nearest, ties away: cuBLAS's rounding), once per weight version (a capture outside `static_weights()`
    makes its own copy, so a replay reads the weights as they are then)."""
    from ..._tf32 import tf32_grid

    return _capture.lookup(
        _ROUNDED,
        (w.data_ptr(), w._version, tuple(w.shape)),
        lambda: (tf32_grid(w.contiguous()), w),  # the entry holds ``w``: a freed weight's address cannot alias another while it lives
        limit=_capture.BLOCK_CACHE_LIMIT,
    )[0]


@functools.lru_cache(maxsize=4)
def ext64(device_index=None):
    """``gemm_tf32_m64_sm90.cu``: the native 64-row tile build (64 x NT tiles, NT 128 / 192 / 256; the two consumer warpgroups split the columns)."""
    from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    k = _dir.parent.parent
    return load_extension(
        name="gemm_tf32_m64_sm90",
        sources=[str(_dir / "gemm_tf32_m64_sm90.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-O3",
            "-std=c++17",
            *gencodes("90a"),
            "--expt-relaxed-constexpr",
            f"-I{k / 'transition' / 'cuda' / 'anthropic_v5'}",
            f"-I{k / 'transition' / 'cuda' / 'wide' / 'kernels'}",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def mm64(a: torch.Tensor, w: torch.Tensor, nsm: int, nt: int, bias: torch.Tensor | None = None, pdl: bool = False) -> torch.Tensor:
    """``mm`` on the native 64-row tiles: a [M, K] (TF32-rounded) @ w^T, w [N, K] TF32-rounded -> fp32 [M, N]; nt = the tile's columns (128 / 192 / 256)."""
    out = torch.empty((a.shape[0], w.shape[0]), device=a.device, dtype=torch.float32)
    ext64().gemm_tf32_m64(a, w, out, nsm, nt, bias, pdl)
    return out
