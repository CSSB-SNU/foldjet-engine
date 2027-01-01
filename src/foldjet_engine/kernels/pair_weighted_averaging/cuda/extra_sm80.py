"""A100 (sm_80) build of the 8 x 8 MSA pair-weighted averaging widths outside ``sm80``'s own (OpenDDE-v2 128 / 512, Mol-1 192 / 448;
``integrations/pwa_extra_sm80.py``): ``x8`` (ops.cu's fused kernels at d_pair 448 / 512 and d_msa 192, ``sm80/x8_ops.cu``). Built on first
use (``load_extension``), never at import; the A100 only."""

from __future__ import annotations

import functools
from pathlib import Path

from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension
from foldjet_engine.kernels import _msa_card as _card

_dir = Path(__file__).parent / "sm80"


@functools.lru_cache(maxsize=1)
def x8():
    """``sm80/x8_ops.cu``: ops.cu's fused kernels at the 8 x 8 widths it does not build: pair_fwd / pair_bwd at d_pair 448 / 512, ln_v,
    gate_out, glue, dgv_bwd at d_msa 192."""
    ensure_cuda_home()
    return load_extension(
        name=_card.name("pwa_x8_sm80"),
        sources=[str(_dir / "x8_ops.cu")],
        extra_include_paths=[str(_dir)],
        extra_cuda_cflags=_card.cflags([
            *host_flags(),
            "-O3",
            "-std=c++17",
            "-lineinfo",
            *gencodes("80"),
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        ]),
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )
