"""Public exception types for ``foldjet-engine``.

Importing this module stays lightweight and does not import ``torch``.
"""

from __future__ import annotations

from foldjet_engine.kernels._kernel_wheels import FetchError, PrebuiltKernelsUnavailable
from foldjet_engine.kernels._nvcc import KernelBuildError


class BackendUnsupported(RuntimeError):
    """A backend was asked for a call outside its stated range.

    Raised instead of silently falling back to another backend.
    """


__all__ = [
    "BackendUnsupported",
    "FetchError",
    "KernelBuildError",
    "PrebuiltKernelsUnavailable",
]
