"""RTX A5000 / A6000 (sm_86) fp32 Transition training: the weight forms in one pass, the weight gradients scaled in their GEMM epilogue.

``transition_f32_sm86.cu`` (new extension, sm_86 only: no other card's build contains it): ``f32_forms_fast`` returns the outputs of the wide extension's
``f32_forms`` bit for bit (one pass over the fp32 weights instead of a statistics pass and a cast pass; the cast is redone only when a scale is not 1) and
``wgrad_scaled`` is a weight-gradient GEMM (fp16 operands, fp32 accumulation) whose epilogue applies the device scale: no pass over the gradient to scale it.
Used by ``fused_wide_sm80._f32_forms`` and ``_f32_bwd`` on sm_86 cards.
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
        name="transition_f32_sm86",
        sources=[str(_dir / "transition_f32_sm86.cu")],
        extra_cuda_cflags=[*host_flags(), "-std=c++17", "-O3", SM86, f"-I{_dir}"],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )
