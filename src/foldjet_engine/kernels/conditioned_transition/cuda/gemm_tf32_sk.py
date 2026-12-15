"""``gemm_tf32_sk_sm90.cu``: fp32 C = A B^T (+ bias) on the TF32 tensor cores, native 64-row tiles of 64 x NT columns (NT 64 / 96 / 128 / 192 / 256) with the tile width chosen per (M, N)
so the tile count leaves the smallest wave remainder on the SM count. B is a TF32-rounded weight copy (``round_tf32``); A is rounded to TF32 (to nearest) in shared memory by the kernel
(``round_a``) unless its producer has rounded it already."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels import _capture

_dir = Path(__file__).parent
_ROUNDED: dict = _capture.weight_cache("conditioned_transition.tf32_sk_rounded_weights")  # a weight's TF32 (to nearest) copy, per version
NTS = (64, 96, 128, 192, 256)
#: fixed per-tile-round cost in columns of tile width (the pipeline fill and the epilogue of a round)
FIXED = 24


def round_tf32(w: torch.Tensor) -> torch.Tensor:
    """``w`` rounded to TF32 (to nearest, ties away: cuBLAS's rounding), once per weight version (inference only: a capture reads the eager warm-up's copy)."""
    from ..._tf32 import tf32_grid

    return _capture.lookup(
        _ROUNDED,
        (w.data_ptr(), w._version, tuple(w.shape)),
        lambda: (tf32_grid(w.contiguous()), w),  # the entry holds ``w``: a freed weight's address cannot alias another while it lives
        limit=_capture.BLOCK_CACHE_LIMIT,
        capture_reads_eager=True,
    )[0]


def pick_nt(m: int, n: int, nsm: int) -> int:
    """The tile width minimising rounds x (width + FIXED) over the widths that divide N (0 when M is not a multiple of 64 or no width divides N)."""
    if m % 64:
        return 0
    best, cost = 0, None
    for nt in NTS:
        if n % nt:
            continue
        tiles = -(-m // 128) * (n // nt)
        c = -(-tiles // nsm) * (nt + FIXED)
        if cost is None or c < cost:
            best, cost = nt, c
    return best


@functools.lru_cache(maxsize=4)
def ext(device_index=None):
    """``gemm_tf32_sk_sm90.cu`` as a torch extension (sm_90a)."""
    from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    k = _dir.parent.parent
    return load_extension(
        name="gemm_tf32_sk_sm90",
        sources=[str(_dir / "gemm_tf32_sk_sm90.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-O3",
            "-std=c++17",
            *gencodes("90a"),
            "--expt-relaxed-constexpr",
            f"-I{k / 'transition' / 'cuda' / 'anthropic_v5'}",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def mm(
    a: torch.Tensor,
    w: torch.Tensor,
    nsm: int,
    nt: int | None = None,
    bias: torch.Tensor | None = None,
    round_a: bool = True,
    pdl: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``a @ w.t() (+ bias)``: a [M, K] fp32 (unit column stride), w [N, K] TF32-rounded (``round_tf32``) -> fp32 [M, N]; ``nt`` None = ``pick_nt``."""
    nt = nt or pick_nt(a.shape[0], w.shape[0], nsm)
    if out is None:
        out = torch.empty((a.shape[0], w.shape[0]), device=a.device, dtype=torch.float32)
    ext().gemm_tf32_sk(a, w, out, nsm, nt, round_a, bias, pdl)
    return out
