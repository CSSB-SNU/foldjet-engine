"""CUDA row kernels of a Boltz-2 / BoltzGen denoiser step's atom <-> token glue (``rows.cu``), sm_90a. Built on first use (``load_extension``),
never at import; one shape-independent extension (every size is a launch parameter)."""

from __future__ import annotations

import functools
from pathlib import Path

_dir = Path(__file__).parent


@functools.lru_cache(maxsize=None)
def ext():
    from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="boltz_step_rows_sm90a",
        sources=[str(_dir / "rows.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", *gencodes("90a")],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def prebuild(target, rows):
    """The build of this family (kernels/_prebuild.py): the H100 extension, built once when some requirements row of the four step-row
    modules needs the family."""
    if rows and target.arch == "sm90":
        yield ext
