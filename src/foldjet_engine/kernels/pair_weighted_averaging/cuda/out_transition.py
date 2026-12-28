"""The MSA pair-weighted averaging's gated output projection and the MSA transition behind it as ONE kernel (``out_transition_sm90.cu``: H100, sm_90a,
bf16, d_msa 64, 8 heads x 8, transition n 4): the msa between the two updates never leaves shared memory.

Launched on torch's current stream (CUDA-graph capturable); built ahead of time by ``kernels/integrations:prebuild``. The routing is
``kernels/integrations/msa_attention_transition_h100.py``."""

from __future__ import annotations

import functools
from pathlib import Path

_dir = Path(__file__).parent
_TR = Path(__file__).resolve().parents[2] / "transition" / "cuda"


@functools.lru_cache(maxsize=None)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="pwa_out_transition_sm90_v1",
        sources=[str(_dir / "out_transition_sm90.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            f"-I{_TR / 'anthropic_v5'}",
            f"-I{_TR / 'wide' / 'kernels'}",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )
