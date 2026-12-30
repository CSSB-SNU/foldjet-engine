"""Public exception types for ``foldjet-engine``."""

from __future__ import annotations

from foldjet_engine.kernels._kernel_wheels import FetchError, PrebuiltKernelsUnavailable
from foldjet_engine.kernels._nvcc import KernelBuildError
from foldjet_engine.modules.primitives import BackendUnsupported

__all__ = [
    "BackendUnsupported",
    "FetchError",
    "KernelBuildError",
    "PrebuiltKernelsUnavailable",
]
