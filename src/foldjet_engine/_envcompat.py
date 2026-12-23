"""Environment-variable names: ``FOLDJET_ENGINE_*`` since 1.0.0; the old ``MINIWORLD_*`` / ``MINIWORLD_ENGINE_*`` spellings still work for the names that are still environment variables (build paths, FP8 / logit policies, kernel getenv); the development switches are not environment variables any more (``foldjet_engine._switches``).

Every engine module that reads the environment imports this module first. On the first import it copies each old name to its
new name when the new one is unset (one ``FutureWarning`` names them), and copies the new name back to the old one for the
switches the compiled kernels read themselves (``getenv`` in the CUDA sources keeps the old spelling: those sources are part of
the prebuilt kernel keys, so they are not edited). ``sync()`` can be called again after the environment changes.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import MutableMapping

OLD, NEW = "MINIWORLD_", "FOLDJET_ENGINE_"

#: Read by ``getenv`` inside CUDA sources under the old name (token_dit_pack.cu, the B200 TriAttn sources).
KERNEL_GETENV = ("A100_CLEANUP", "TRIATTN_B200_PDL", "TRIATTN_B200_L128_GB")


#: Environment names that are still read (build / toolchain / cache paths of the prebuilder and the headers); the development switches have no environment spelling any more (``_switches``).
_BUILD_ENV = frozenset(
    {
        "FOLDJET_ENGINE_BUILD_ARCH",
        "FOLDJET_ENGINE_HOST_CXX",
        "FOLDJET_ENGINE_NO_DOWNLOAD",
        "FOLDJET_ENGINE_HEADER_CACHE",
        "FOLDJET_ENGINE_MATHDX_HOME",
        "FOLDJET_ENGINE_ANTHROPIC_ROOT",
        "FOLDJET_ENGINE_PREBUILD_MAX_JOBS",
    }
)


def still_read(new: str) -> bool:
    """Whether the new-spelling name ``new`` is still an environment variable (user interface, build / cache path, or read by a kernel source)."""
    from foldjet_engine import _switches

    return new in _switches.USER_ENV or new in _BUILD_ENV or new[len(NEW) :] in KERNEL_GETENV


def new_name(old: str) -> str:
    """``MINIWORLD_X`` / ``MINIWORLD_ENGINE_X`` -> ``FOLDJET_ENGINE_X``."""
    rest = old[len(OLD) :]
    return NEW + (rest.removeprefix("ENGINE_"))


def sync(environ: MutableMapping[str, str] = os.environ) -> list[str]:
    """Copy old names to unset new names and the kernel-read new names back; return the old names that were copied."""
    copied = []
    for key in list(environ):
        if key.startswith(OLD) and still_read(new_name(key)):
            new = new_name(key)
            if new not in environ:
                environ[new] = environ[key]
                copied.append(key)
    for rest in KERNEL_GETENV:
        if NEW + rest in environ and OLD + rest not in environ:
            environ[OLD + rest] = environ[NEW + rest]
    return copied


_copied = sync()
if _copied:
    warnings.warn(
        "foldjet-engine 1.0.0 renamed its environment variables MINIWORLD_* -> FOLDJET_ENGINE_*; read as the new names: "
        + ", ".join(sorted(_copied)),
        FutureWarning,
        stacklevel=2,
    )
