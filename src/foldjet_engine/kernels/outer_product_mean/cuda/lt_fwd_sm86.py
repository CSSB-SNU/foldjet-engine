"""RTX A5000 / A6000 (sm_86): the OuterProductMean forward product O = A^T B on a cuBLASLt algorithm picked by a scan of the algorithm space
(``sm80/lt_fwd_sm86.cu``; at::mm for any shape the configuration does not accept). Used by ``integrations/opm_sm80`` on the sm_86 cards only."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_dir = Path(__file__).parent / "sm80"


@functools.lru_cache(maxsize=1)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="opm_lt_fwd_sm86",
        sources=[str(_dir / "lt_fwd_sm86.cu")],
        extra_include_paths=[str(_dir)],
        extra_cuda_cflags=[
            *host_flags(),
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_86,code=sm_86",
            "-DMWE_SM120=1",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        ],
        extra_cflags=["-std=c++17", "-O3"],
        extra_ldflags=["-lcublasLt"],
        verbose=False,
    )


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a^T b for bf16 [K, M], [K, N] -> [M, N] bf16 (fp32 accumulation)."""
    return ext().mm_fwd(a, b)


def fused_fwd(
    a: torch.Tensor,
    b: torch.Tensor,
    norm: torch.Tensor | None,
    norm_const: float,
    wo: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None,
    norm_first: bool,
    dmin: float = 1.0,
    doff: float = 0.0,
) -> torch.Tensor:
    """Fused sm_86 OPM forward (S <= 64): computes O = A^T B and (O / n) @ Wo^T + bias + residual on-chip without materializing O."""
    empty_f32 = a.new_empty((0,), dtype=torch.float32)
    empty_bf16 = a.new_empty((0,), dtype=torch.bfloat16)
    return ext().fused_fwd(
        a,
        b,
        empty_f32 if norm is None else norm,
        float(norm_const),
        wo,
        bias,
        empty_bf16 if residual is None else residual,
        int(norm_first),
        float(dmin),
        float(doff),
    )
