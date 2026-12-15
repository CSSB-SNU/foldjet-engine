"""``gemm_tf32_sk_sm90.cu``: fp32 C = A B^T on the TF32 tensor cores, 128-row x 192-column tiles, for the token DiT's fp32 transition squeeze where its tile count fills the waves
cuBLAS leaves part empty. The operands are read as they are: A is TF32-rounded by the SwiGLU epilogue that wrote it, B is a TF32-rounded weight copy (``round_tf32``)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels import _capture

_dir = Path(__file__).parent
_ROUNDED: dict = _capture.weight_cache("conditioned_transition.tf32_sk_rounded_weights")  # a weight's TF32 (to nearest) copy, per version


def round_tf32(w: torch.Tensor) -> torch.Tensor:
    """``w`` rounded to TF32 (to nearest, ties away: cuBLAS's rounding), once per weight version (inference only: a capture reads the eager warm-up's copy)."""
    from ..._tf32 import tf32_grid

    return _capture.lookup(
        _ROUNDED,
        (w.data_ptr(), w._version, tuple(w.shape)),
        lambda: (tf32_grid(w.contiguous()), w),  # the entry holds ``w``: a freed weight's address cannot alias another while it lives
        limit=_capture.BLOCK_CACHE_LIMIT,
        capture_reads_eager=True,
    )[0]


@functools.lru_cache(maxsize=4)
def ext(device_index=None):
    """``gemm_tf32_sk_sm90.cu`` as a torch extension (sm_90a)."""
    from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    k = _dir.parent.parent
    return load_extension(
        name="gemm_tf32_sk_sm90",
        sources=[str(_dir / "gemm_tf32_sk_sm90.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-O3",
            "-std=c++17",
            *gencodes("90a"),
            "--expt-relaxed-constexpr",
            f"-I{k / 'transition' / 'cuda' / 'anthropic_v5'}",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def mm(a: torch.Tensor, w: torch.Tensor, nsm: int) -> torch.Tensor:
    """``a @ w.t()``: a [M, K] fp32 TF32-rounded (M % 64 == 0, K % 32 == 0), w [N, K] TF32-rounded (``round_tf32``, N % 192 == 0) -> fp32 [M, N]."""
    out = torch.empty((a.shape[0], w.shape[0]), device=a.device, dtype=torch.float32)
    ext().gemm_tf32_sk(a, w, out, nsm)
    return out
