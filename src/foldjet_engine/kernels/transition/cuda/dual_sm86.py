"""RTX A5000 / A6000 (sm_86): the dual GEMM + SwiGLU with the LayerNorm folded into the epilogue, terms loaded after the mainloop.

``transition_dual_sm86.cu`` (new extension, sm_86 only: no other card's build contains it): ``dual_swiglu_ln_late`` is the wide extension's ``dual_swiglu_ln``
(same arguments, same output bits) with the epilogue's per-row / per-column terms kept out of the mainloop's registers.  Used by
``fused_wide_sm80._dual_ln`` on sm_86 cards.
"""

import functools
from pathlib import Path

from ..._nvcc import ensure_cuda_home, host_flags, load_extension
from ..._sm120_builds import SM86

_dir = Path(__file__).parent / "sm80"


@functools.lru_cache(maxsize=1)
def _ext():
    ensure_cuda_home()
    return load_extension(
        name="transition_dual_sm86",
        sources=[str(_dir / "transition_dual_sm86.cu")],
        extra_cuda_cflags=[*host_flags(), "-std=c++17", "-O3", SM86, f"-I{_dir}"],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )
