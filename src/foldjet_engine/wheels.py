"""Public API for inspecting and managing prebuilt CUDA kernel wheels.

Downstream packages (such as FoldJet) and user scripts should import from
``foldjet_engine.wheels`` rather than the private ``foldjet_engine.kernels._kernel_wheels``
module. Importing this module performs no network I/O and makes no CUDA calls.
"""

from __future__ import annotations

import platform
import sys
from typing import Any

from foldjet_engine.kernels import _kernel_wheels as _kw
from foldjet_engine.kernels._kernel_wheels import (
    BUNDLES,
    CACHE_ENV,
    NO_DOWNLOAD_ENVS,
    VERSION,
    Bundle,
    FetchError,
    PrebuiltKernelsUnavailable,
    Wheel,
    bundle_dir,
    cache_root,
    fetch,
)

__all__ = [
    "BUNDLES",
    "CACHE_ENV",
    "NO_DOWNLOAD_ENVS",
    "VERSION",
    "Bundle",
    "FetchError",
    "PrebuiltKernelsUnavailable",
    "Wheel",
    "bundle_dir",
    "bundle_for_arch",
    "bundle_for_capability",
    "cache_root",
    "fetch",
    "is_cached",
    "is_installed",
    "platform_matches_prebuilt",
    "status",
]


def bundle_for_arch(arch: str) -> Bundle | None:
    """Return the prebuilt :class:`Bundle` for a normalized SM arch string (e.g. ``'sm90'`` or ``'sm90a'``)."""
    key = arch.lower().rstrip("a")
    return BUNDLES.get(key)


def bundle_for_capability(major: int, minor: int) -> Bundle | None:
    """Return the prebuilt :class:`Bundle` for a CUDA compute capability ``(major, minor)``."""
    arch = _kw._ARCH_OF.get((int(major), int(minor)))
    return BUNDLES.get(arch) if arch is not None else None


def is_installed(arch_or_bundle: str | Bundle) -> bool:
    """Whether every wheel in ``arch_or_bundle`` is installed at the pinned :data:`VERSION`."""
    bundle = arch_or_bundle if isinstance(arch_or_bundle, Bundle) else bundle_for_arch(arch_or_bundle)
    if bundle is None:
        return False
    return _kw._installed(bundle)


def is_cached(arch_or_bundle: str | Bundle) -> bool:
    """Whether ``arch_or_bundle`` has been downloaded and unpacked into :func:`cache_root`."""
    bundle = arch_or_bundle if isinstance(arch_or_bundle, Bundle) else bundle_for_arch(arch_or_bundle)
    if bundle is None:
        return False
    return (bundle_dir(bundle) / _kw._COMPLETE).is_file()


def platform_matches_prebuilt() -> bool:
    """Whether the current OS / Python / PyTorch / CUDA matches the published prebuilt wheels."""
    return _kw._platform_matches()


def status() -> dict[str, Any]:
    """Return a structured summary of prebuilt wheel availability on this machine."""
    import torch

    bundles_info: dict[str, dict[str, Any]] = {}
    for arch, bundle in BUNDLES.items():
        bundles_info[arch] = {
            "extra": bundle.extra,
            "size_mb": bundle.size_mb,
            "installed": is_installed(bundle),
            "cached": is_cached(bundle),
            "cache_dir": str(bundle_dir(bundle)),
            "wheels": [w.dist for w in bundle.wheels],
        }
    return {
        "version": VERSION,
        "platform": f"{sys.platform}/{platform.machine()}",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "platform_matches_prebuilt": platform_matches_prebuilt(),
        "cache_root": str(cache_root()),
        "bundles": bundles_info,
    }
