"""A100 (sm_80) layout / gate / pair-logit kernels of the 8 x 8 MSA pair-weighted averaging outside ``sm80``'s fused builds (OpenDDE-v2
128 / 512, Mol-1 192 / 448; ``integrations/pwa_extra_sm80.py``): ``sm80/extra_ops.cu`` (see its header). One shape-independent extension
(d_pair 448 and 512 instantiated), built on first use (``load_extension``), never at import. The A100 only (no sm_120a build)."""

from __future__ import annotations

import functools
from pathlib import Path

from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

_dir = Path(__file__).parent / "sm80"


@functools.lru_cache(maxsize=1)
def ext():
    ensure_cuda_home()
    return load_extension(
        name="pwa_extra_sm80",
        sources=[str(_dir / "extra_ops.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80")],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )
