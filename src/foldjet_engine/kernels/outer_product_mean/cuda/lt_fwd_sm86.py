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
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86"],
        extra_cflags=["-std=c++17", "-O3"],
        extra_ldflags=["-lcublasLt"],
        verbose=False,
    )


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a^T b for bf16 [K, M], [K, N] -> [M, N] bf16 (fp32 accumulation)."""
    return ext().mm_fwd(a, b)
