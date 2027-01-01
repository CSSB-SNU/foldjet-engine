"""Which card the MSA families' sm_80 sources (OuterProductMean, MSAPairWeightedAveraging) are compiled for.

The A100 (sm_80) builds are unchanged: the same extension names and flags. On a GeForce RTX 5090 (capability 12.0) the same sources are compiled
for ``sm_120a`` into separate extensions (names suffixed ``_sm120``) with ``-DMWE_SM120=1``, which the shared sources use behind compile-time
guards for what differs on that card (99 KB of dynamic shared memory per block instead of 163 KB, no A100-searched cuBLASLt algorithms).

The card is the current CUDA device's, or the one ``planning_for`` names while the prebuild plans a target (no device there)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch

from foldjet_engine.kernels._device import capability as _devcap

_SM80_LITERAL = "-gencode=arch=compute_80,code=sm_80"
_SM120_LITERAL = "-gencode=arch=compute_120a,code=sm_120a"
_SM86_LITERAL = "-gencode=arch=compute_86,code=sm_86"
DEFINE = "-DMWE_SM120=1"  # the 99 KB shared-memory guards of the sources (the RTX 5090 AND the sm_86 cards: RTX A5000 / A6000)
DEFINE_SM86 = "-DMWE_SM86=1"

_FORCED: list[str] = []


@contextlib.contextmanager
def planning_for(arch: str) -> Iterator[None]:
    """``arch`` ("sm80" / "sm120") is the card the loaders called inside build for."""
    _FORCED.append(arch)
    try:
        yield
    finally:
        _FORCED.pop()


def sm120() -> bool:
    """The builds are the RTX 5090's (sm_120a)."""
    if _FORCED:
        return _FORCED[-1] == "sm120"
    return torch.cuda.is_available() and _devcap() == (12, 0)


def sm86() -> bool:
    """The builds are the sm_86 cards' (RTX A5000 / A6000: 99 KB of shared memory a block like the RTX 5090, the A100's mma.sync kernels)."""
    if _FORCED:
        return _FORCED[-1] == "sm86"
    return torch.cuda.is_available() and _devcap() == (8, 6)


def small_smem() -> bool:
    """The card has 99 KB of dynamic shared memory a block (the RTX 5090, the sm_86 cards), not the A100's 163 KB."""
    return sm120() or sm86()


def name(base: str) -> str:
    """The extension name: ``base`` on the A100, ``base + "_sm120"`` on the RTX 5090, ``base + "_sm86"`` on an sm_86 card."""
    return base + "_sm120" if sm120() else base + "_sm86" if sm86() else base


def cflags(flags: list[str]) -> list[str]:
    """``flags`` unchanged on the A100; on the RTX 5090 the sm_80 gencode (literal or ``_nvcc.gencodes("80")``) becomes sm_120a, plus ``DEFINE``;
    on an sm_86 card it becomes sm_86, plus ``DEFINE`` (the 99 KB guards) and ``DEFINE_SM86``."""
    if not small_smem():
        return list(flags)
    from foldjet_engine.kernels._codegraph import GENCODE_MARKER

    lit, mark, extra = (
        (_SM120_LITERAL, "120a", [DEFINE]) if sm120() else (_SM86_LITERAL, "86", [DEFINE, DEFINE_SM86])
    )
    out = []
    for f in flags:
        if f == _SM80_LITERAL:
            out.append(lit)
        elif f == f"{GENCODE_MARKER}80":
            out.append(f"{GENCODE_MARKER}{mark}")
        else:
            out.append(f)
    if out == list(flags):
        raise ValueError(f"no sm_80 gencode in the flags to retarget for {'sm_120a' if sm120() else 'sm_86'}")
    return [*out, *extra]


def device_ok(t: torch.Tensor) -> bool:
    """A CUDA tensor on an A100 (8.0), an RTX A5000 / A6000 (8.6) or an RTX 5090 (12.0): the cards these builds serve."""
    return t.is_cuda and _devcap(t.device) in ((8, 0), (8, 6), (12, 0))


def prebuild_sm120(rows_opm: bool = True, rows_pwa: bool = True, rows_chai: bool = True, rows_wide: bool = True, arch: str = "sm120"):
    """The RTX 5090 (``arch="sm120"``) or RTX A5000 / A6000 (``arch="sm86"``) builds the OuterProductMean / MSAPairWeightedAveraging ``cuda`` paths reach
    (for ``kernels/_prebuild.py``'s sm120 / sm86 target; ``kernels/integrations.prebuild`` yields these): each loader called under ``planning_for(arch)``
    (the opt-in e4m3 routes are sm_120a only)."""
    import functools

    def under(fn):
        def call():
            with planning_for(arch):
                return fn()

        functools.update_wrapper(call, fn)
        return call

    from foldjet_engine.kernels.outer_product_mean.cuda import chai_sm80, mask_count_ballot_sm80, mask_epilogue_sm80, ogemm_sm80
    from foldjet_engine.kernels.outer_product_mean.cuda import sm80 as opm
    from foldjet_engine.kernels.pair_weighted_averaging.cuda import gemm_sm120, wide_sm80
    from foldjet_engine.kernels.pair_weighted_averaging.cuda import sm80 as pwa

    loaders = []
    if rows_opm:
        loaders += [opm.ext, ogemm_sm80.ext, mask_count_ballot_sm80._ext, mask_epilogue_sm80._ext, gemm_sm120.ext]
        if arch == "sm86":  # the forward product on a scanned cuBLASLt algorithm + extra widths (d_msa 192 / d_pair 448)
            from foldjet_engine.kernels.outer_product_mean.cuda import lt_fwd_sm86

            loaders += [lt_fwd_sm86.ext, opm.ext_x]
    if rows_chai:
        loaders += [chai_sm80.ext, ogemm_sm80.ext, gemm_sm120.ext]
    if rows_pwa:
        loaders += [pwa.ext, gemm_sm120.ext]  # (the cuBLAS broadcast_bmm is not reached on the 5090: gemm_sm120 serves the contraction)
        if arch == "sm86":  # 8 x 8 extra widths (128 / 512, 192 / 448)
            from foldjet_engine.kernels.pair_weighted_averaging.cuda import extra_sm80

            loaders.append(extra_sm80.x8)
    if rows_wide:
        from foldjet_engine.kernels.integrations import pwa_wide_sm80
        from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90_generic import _lt

        loaders += [wide_sm80.ext, pwa_wide_sm80._glue_sm120, _lt, gemm_sm120.ext]
        if arch == "sm86":  # the fused inference contraction + gate of the BIG width (sm_86 cards only)
            from foldjet_engine.kernels.pair_weighted_averaging.cuda import wide_gate_sm86

            loaders.append(wide_gate_sm86.ext)
    # the opt-in e4m3 routes (docs/fp8.md "RTX 5090": opm_fp8_sm120 / pwa_fp8_sm120): the sm_120a cast / ln_vt8 extension
    if arch == "sm120" and (rows_opm or rows_pwa or rows_wide):
        from foldjet_engine.kernels.integrations import msa_f8_sm120

        loaders.append(msa_f8_sm120.ext)
    if rows_opm and arch == "sm120":  # and the cuBLASLt e4m3 product of the OPM route (opm_fp8.product: host code only)
        from foldjet_engine.kernels.integrations import opm_fp8

        loaders.append(opm_fp8._lt_ext)
    seen = set()
    for fn in loaders:
        if fn not in seen:
            seen.add(fn)
            yield under(fn)
