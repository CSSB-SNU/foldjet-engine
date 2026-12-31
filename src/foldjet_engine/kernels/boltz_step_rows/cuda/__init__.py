"""CUDA row kernels of a Boltz-2 / BoltzGen denoiser step's atom <-> token glue (``rows.cu``), sm_90a. Built on first use (``load_extension``),
never at import; one shape-independent extension (every size is a launch parameter)."""

from __future__ import annotations

import functools
from pathlib import Path

_dir = Path(__file__).parent
_ARCH = {"sm90": ("sm90a", "90a"), "sm86": ("sm86", "86")}


def _default_arch() -> str:
    from ..._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    suffix, code = _ARCH[arch]
    return load_extension(
        name=f"boltz_step_rows_{suffix}",
        sources=[str(_dir / "rows.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", *gencodes(code)],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def prebuild(target):
    """The build of this family (kernels/_prebuild.py): H100 (sm90) and RTX A5000 / A6000 (sm86)."""
    if target.arch in _ARCH:
        yield functools.partial(_ext_for, target.arch)
