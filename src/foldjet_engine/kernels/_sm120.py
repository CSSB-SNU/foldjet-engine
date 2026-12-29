"""GeForce RTX 5090 (sm_120a, card ``5090_sm120``) builds of the engine's sm_80 sources: one implementation per op.

The A100 kernels (``mma.sync`` / ``ldmatrix`` / ``cp.async``) run unchanged on sm_120a, which has the same warp-level tensor-core
instructions (it has no ``wgmma`` / ``tcgen05``). A builder of an sm_80 extension imports :func:`sm80_load_extension` as its
``load_extension``: on an sm_120 device (or with ``FOLDJET_ENGINE_BUILD_ARCH=sm120``, for a GPU-less prebuild) it compiles the
same sources for ``sm_120a`` under the extension name ``<name>_sm120`` (``-DMWE_SM120`` defined, for the few size guards the 99 KB
shared-memory limit of the card needs); everywhere else it is ``_nvcc.load_extension`` itself, so the sm_80 build and its key are
unchanged.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch

import foldjet_engine._envcompat  # noqa: F401  (old MINIWORLD_* environment names)
from foldjet_engine.kernels import _nvcc
from foldjet_engine.kernels._compile import device_constant

ENV = "FOLDJET_ENGINE_BUILD_ARCH"
#: RTX 5090: the opt-in dynamic shared memory per block (101376 B = 99 KB) and the SM count
SMEM_MAX = 101376
SMS = 170
_SM80 = "-gencode=arch=compute_80,code=sm_80"
_SM120 = "-gencode=arch=compute_120a,code=sm_120a"


@functools.cache
def _capability(index: int) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(index)
    return major, minor


@device_constant
def is_sm120_index(index: int) -> bool:
    """Compute capability 12.0 (a per-device constant: cached, and a constant to ``torch.compile``)."""
    return _capability(index) == (12, 0)


def is_sm120(device: torch.device | None = None) -> bool:
    """A CUDA device of capability 12.0 (``None``: the current device)."""
    if device is not None and device.type != "cuda":
        return False
    index = None if device is None else device.index
    return is_sm120_index(torch.cuda.current_device() if index is None else index)


@device_constant
def is_small_smem_index(index: int) -> bool:
    """Compute capability 12.0 (RTX 5090) or 8.6 (RTX A5000 / A6000): 99 KB of shared memory a block, the sources' ``MWE_SM120`` budget (a per-device constant)."""
    return _capability(index) in ((12, 0), (8, 6))


def is_small_smem(device: torch.device | None = None) -> bool:
    """A CUDA device with 99 KB of shared memory a block (``None``: the current device): the RTX 5090 or an sm_86 card."""
    if device is not None and device.type != "cuda":
        return False
    index = None if device is None else device.index
    return is_small_smem_index(torch.cuda.current_device() if index is None else index)


def building_sm120() -> bool:
    """Whether sm_80 builders compile for sm_120a now: ``FOLDJET_ENGINE_BUILD_ARCH`` (``sm120`` / ``sm80``) if set, else the current device."""
    forced = os.environ.get(ENV, "").lower().removeprefix("sm").removeprefix("_").rstrip("a")
    if forced:
        return forced == "120"
    return torch.cuda.is_available() and is_sm120()


def building_small_smem() -> bool:
    """Whether sm_80 builders compile for a card with 99 KB of shared memory a block now: the RTX 5090 or an sm_86 card (RTX A5000 / A6000)."""
    return building_sm120() or building_sm86()


def building_sm100() -> bool:
    """Whether sm_80 builders compile for sm_100a now (the B200, card ``b200_sm100``): ``FOLDJET_ENGINE_BUILD_ARCH=sm100`` if set, else
    the current device is capability 10.0. The A100 sources run unchanged on sm_100a (``mma.sync`` / ``ldmatrix`` / ``cp.async`` and
    the 227 KB shared memory of the H100); the extension name gets ``_sm100`` and ``-DMWE_SM100`` is defined. Nothing else changes."""
    forced = os.environ.get(ENV, "").lower().removeprefix("sm").removeprefix("_").rstrip("a")
    if forced:
        return forced == "100"
    return torch.cuda.is_available() and _capability(torch.cuda.current_device()) == (10, 0)


def building_sm86() -> bool:
    """Whether sm_80 builders compile for sm_86 now (RTX A5000 / A6000: the A100 mma.sync kernels, 99 KB of shared memory a block like the RTX 5090):
    ``FOLDJET_ENGINE_BUILD_ARCH=sm86`` if set, else the current device is capability 8.6. The extension name gets ``_sm86``; ``-DMWE_SM86`` and
    the 99 KB guards of the sources (``-DMWE_SM120``) are defined."""
    forced = os.environ.get(ENV, "").lower().removeprefix("sm").removeprefix("_").rstrip("a")
    if forced:
        return forced == "86"
    return torch.cuda.is_available() and _capability(torch.cuda.current_device()) == (8, 6)


def _target() -> str | None:
    """The arch an sm_80 builder retargets to now: "120a" (RTX 5090), "100a" (B200), "86" (RTX A5000 / A6000) or None (the sm_80 build itself)."""
    if building_sm120():
        return "120a"
    if building_sm100():
        return "100a"
    if building_sm86():
        return "86"
    return None


def _retarget(flags: list[Any], arch: str = "120a", smem99: bool = True) -> list[Any]:
    from foldjet_engine.kernels._codegraph import GENCODE_MARKER, PTX_MARKER

    out: list[Any] = []
    for f in flags:
        s = str(f)
        if s == _SM80:
            out.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
        elif s == "-arch=sm_80":
            out.append(f"-arch=sm_{arch}")
        elif s == f"{GENCODE_MARKER}80":
            out.append(f"{GENCODE_MARKER}{arch}")
        elif s.startswith(PTX_MARKER):
            continue
        else:
            out.append(f)
    defs = [f"-DMWE_SM{arch.rstrip('a')}"]
    if arch == "86" and smem99:  # the sources' 99 KB shared-memory guards are the RTX 5090's (MWE_SM120): the same limit
        defs.append("-DMWE_SM120")
    return [*out, *defs]


def sm80_load_extension(name: str, sources: list[str], smem99: bool = True, **kwargs: Any) -> Any:
    """``_nvcc.load_extension`` of an sm_80 extension, built for sm_120a as ``<name>_sm120`` when :func:`building_sm120` (for sm_100a as
    ``<name>_sm100`` when :func:`building_sm100`). ``smem99=False``: an sm_86 build without the 5090's ``-DMWE_SM120`` guards (a source whose text must stay
    byte-identical for the A100 / RTX 5090 keys and has no 99 KB switch of its own)."""
    arch = _target()
    if arch is not None:
        kwargs = dict(kwargs)
        kwargs["extra_cuda_cflags"] = _retarget(list(kwargs.get("extra_cuda_cflags") or []), arch, smem99)
        name = f"{name}_sm{arch.rstrip('a')}"
    return _nvcc.load_extension(name, sources, **kwargs)


def sm80_cubin_flags(flags: list[str]) -> tuple[str, list[str]]:
    """(stem suffix, flags) of an sm_80 ``_nvcc.cubin`` build, retargeted like :func:`sm80_load_extension`."""
    arch = _target()
    if arch is not None:
        return f"_sm{arch.rstrip('a')}", [str(f) for f in _retarget(flags, arch)]
    return "", flags
