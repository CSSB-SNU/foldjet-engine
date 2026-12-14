"""A100 (sm_80) builds of the 8 x 8 MSA pair-weighted averaging outside ``sm80``'s own (OpenDDE-v2 128 / 512, Mol-1 192 / 448;
``integrations/pwa_extra_sm80.py``): ``x192`` (ops.cu's fused MSA-side kernels at d_msa 192, ``sm80/x192_ops.cu``) and ``pair`` (the pair-side
kernels of ``integrations/csrc/pair_wide.cu`` compiled for sm_80). Built on first use (``load_extension``), never at import; the A100 only."""

from __future__ import annotations

import functools
from pathlib import Path

from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

_dir = Path(__file__).parent / "sm80"

@functools.lru_cache(maxsize=1)
def x192():
    """``sm80/x192_ops.cu``: ops.cu's fused MSA-side kernels (ln_v, gate_out, glue, dgv_bwd) launched at d_msa 192, 8 x 8 (Mol-1)."""
    ensure_cuda_home()
    return load_extension(
        name="pwa_x192_sm80",
        sources=[str(_dir / "x192_ops.cu")],
        extra_include_paths=[str(_dir)],
        extra_cuda_cflags=[
            *host_flags(),
            "-O3",
            "-std=c++17",
            "-lineinfo",
            *gencodes("80"),
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        ],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )

#: d_pair -> (warps, CTAs per SM) of the sm_80 builds of integrations/csrc/pair_wide.cu: the forward (its bf16 row of 2048 logits next to
#: the tile ring within the A100's 163 KiB) and the backward (the fp32 w / dw staging rows of N <= 1024); A100 sweep
PAIR_FWD_448, PAIR_FWD_512 = (4, 1), (3, 1)
PAIR_BWD_448, PAIR_BWD_512 = (3, 1), (3, 1)

def pair_cfg(d_pair: int, backward: bool) -> tuple[int, int]:
    if backward:
        return PAIR_BWD_448 if d_pair == 448 else PAIR_BWD_512
    return PAIR_FWD_448 if d_pair == 448 else PAIR_FWD_512

@functools.lru_cache(maxsize=None)
def pair(d_pair: int, nwarp: int, minb: int):
    """``integrations/csrc/pair_wide.cu`` (LayerNorm(d_pair) -> proj_z -> key mask -> softmax over the keys, and its backward; mma.sync and
    cp.async only) compiled for sm_80 at one d_pair / warp count."""
    ensure_cuda_home()
    csrc = Path(__file__).resolve().parents[2] / "integrations" / "csrc"
    return load_extension(
        name=f"pwa_pair_wide_sm80_{d_pair}_{nwarp}_{minb}",
        sources=[str(csrc / "pair_wide.cu")],
        extra_include_paths=[str(csrc)],
        extra_cuda_cflags=[*host_flags(), "-O3", *gencodes("80"), "--use_fast_math", f"-DPW_DZ={d_pair}", f"-DPW_NWARP={nwarp}", f"-DPW_MINB={minb}"],
        extra_cflags=["-O3"],
        verbose=False,
    )
