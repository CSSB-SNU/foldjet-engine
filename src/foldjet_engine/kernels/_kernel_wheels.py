"""The prebuilt kernels of this machine's GPU, fetched on first use when their wheel is not installed.

The kernels wheels are extras (``pip install "foldjet-engine[h100]"`` / ``[a100]`` / ``[rtx5090]`` / ``[b200]`` / ``[all]``), so a
plain install carries none. ``_nvcc._find`` asks here when an artifact is in no root: if the wheel(s) for the current GPU are
neither installed nor fetched, and this is the platform they are built for (Linux x86_64, CPython 3.12, torch 2.13 cu129), the
pinned wheel(s) are downloaded from PyPI, checked against the SHA-256 pinned below and their ``foldjet_engine/_prebuilt/`` tree is
unpacked into ``<cache>/<version>/<arch>/``, which then is an artifact root like the packaged one (same layout). One process
fetches (a flock), into a private directory renamed into place when complete.

``<cache>`` is ``$FOLDJET_ENGINE_KERNEL_CACHE``, else ``$XDG_CACHE_HOME`` or ``~/.cache``, ``/foldjet_engine_kernels``.
``FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD=1`` (or ``FOLDJET_ENGINE_NO_DOWNLOAD=1``, which covers the headers too) forbids the download.
A fetch that is forbidden or fails is tried once per process and never retried: it prints the pip extra to install, kernels then
compile on this machine where a CUDA toolkit is present, and raise :class:`PrebuiltKernelsUnavailable` where none is.

Importing this module (or the package) does nothing: no network, no CUDA call. The GPU is asked for only at an artifact miss.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import os
import platform
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import foldjet_engine._envcompat  # noqa: F401  (old MINIWORLD_* environment names)

#: Version of the kernels wheels this engine is served by (the pin of the extras in pyproject.toml; a test keeps them equal).
VERSION = "1.0.5"


@dataclasses.dataclass(frozen=True)
class Wheel:
    dist: str  # PyPI distribution
    url: str
    sha256: str


@dataclasses.dataclass(frozen=True)
class Bundle:
    """The kernels of one GPU architecture: one wheel, or two (H100 and B200: PyPI's 100 MiB per-file limit)."""

    arch: str
    extra: str  # the extra of foldjet-engine that installs it
    size_mb: int  # download size, for the message
    wheels: tuple[Wheel, ...]


_FILES = "https://files.pythonhosted.org/packages"
_TAG = "cp312-cp312-manylinux_2_28_x86_64.whl"


def _wheel(name: str, path: str, sha256: str) -> Wheel:
    return Wheel(f"foldjet-engine-kernels-{name}", f"{_FILES}/{path}/foldjet_engine_kernels_{name.replace('-', '_')}-{VERSION}-{_TAG}", sha256)


BUNDLES: dict[str, Bundle] = {
    b.arch: b
    for b in (
        Bundle(
            "sm90",
            "h100",
            109,
            (
                _wheel(
                    "sm90-cu129",
                    "0b/33/a2fdc9cdfb13f6dfb800dd733c0a86837bcf58bbbef81e6aabbfeac6c914",
                    "a9012712bce29e71ce3c2c07c5307dd7549968e6b3d27d7f155c398c24b5f83d",
                ),
                _wheel(
                    "sm90-cu129-part2",
                    "11/77/2ed9d60945500036f59160cebb7075a0f51d1b4229443abbe422c996a21e",
                    "bcbb4bc05e74d4a0f9335631d6708ce744b68abc6b7016cfe5e0facd1bb16b24",
                ),
            ),
        ),
        Bundle(
            "sm80",
            "a100",
            39,
            (
                _wheel(
                    "sm80-cu129",
                    "df/dd/38795c11798ec4119c3bb2d3baf6d276dab95dbc70f5e18ff7483ee275b7",
                    "1a4162bc3ba44d53bf562daa1b58fb0187e21edd18b024ee1b2367e88cbe8d84",
                ),
            ),
        ),
        Bundle(
            "sm120",
            "rtx5090",
            36,
            (
                _wheel(
                    "sm120-cu129",
                    "a3/a9/a42ce02fc06ff2b04de407ee0e9d94cc63fe4df57d2043a40b501feb1014",
                    "60e736eb7b43f084d57f1b51a29f4f6d52ebafdc6563ed3a5bd1694e3587b9b2",
                ),
            ),
        ),
        Bundle(
            "sm100",
            "b200",
            106,
            (
                _wheel(
                    "sm100-cu129",
                    "1d/5a/abfd08282fda85300e02eeaecfe70452db78f05082b62c66dc9c6089db0e",
                    "d976be918198ebcbde93857d92d6ec07b2167fdd3e331c2f67c2a20427d68a94",
                ),
                _wheel(
                    "sm100-cu129-part2",
                    "f3/02/cacb9cfd30815052a6b06035dc1d939ca4e6002da6ff5313e1d947801d5a",
                    "32a6dfe8acbef861ac408fb7e7b96f0cd6211463b8768374b41a9170ca652e1a",
                ),
            ),
        ),
    )
}

#: The cards with kernels of their own. Any other CUDA GPU that asks for an artifact can only want one of the few
#: architecture-independent ones (multi-arch fatbins, host-only glue), which every bundle carries: it takes the smallest.
_ARCH_OF = {(8, 0): "sm80", (9, 0): "sm90", (10, 0): "sm100", (12, 0): "sm120"}
_OTHER_ARCH = "sm80"

CACHE_ENV = "FOLDJET_ENGINE_KERNEL_CACHE"
NO_DOWNLOAD_ENVS = ("FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD", "FOLDJET_ENGINE_NO_DOWNLOAD")
_COMPLETE = ".complete"
_MEMBER = "foldjet_engine/_prebuilt/"
_TIMEOUT = 60.0
_WAIT_LOG_SECONDS = 30.0


class FetchError(RuntimeError):
    """The pinned kernels wheel could not be had here."""


class PrebuiltKernelsUnavailable(RuntimeError):
    """A CUDA kernel is needed, its prebuilt wheel is absent and could not be fetched, and no nvcc is here to compile it."""


_lock = threading.Lock()
_attempted: set[str] = set()  # architectures this process has settled (installed, fetched or failed)
_problem: str | None = None  # why the fetch did not happen, naming the pip extra


def cache_root() -> Path:
    forced = os.environ.get(CACHE_ENV)
    if forced:
        return Path(forced).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "foldjet_engine_kernels"


def bundle_dir(bundle: Bundle) -> Path:
    return cache_root() / VERSION / bundle.arch


def roots() -> list[Path]:
    """The fetched bundles of the pinned version, as artifact roots (a directory look-up: no network, no CUDA call)."""
    if os.environ.get("FOLDJET_ENGINE_BUILD_ARCH"):  # a prebuild: what is present must be in its own cache, to be bundled
        return []
    out = []
    for bundle in BUNDLES.values():
        d = bundle_dir(bundle)
        if (d / _COMPLETE).is_file():
            out.append(d)
    return out


def problem() -> str | None:
    """Why the prebuilt kernels this process asked for were not fetched (with the pip extra that installs them), or None."""
    return _problem


def _installed(bundle: Bundle) -> bool:
    for w in bundle.wheels:
        try:
            if importlib.metadata.version(w.dist) != VERSION:
                return False
        except importlib.metadata.PackageNotFoundError:  # noqa: PERF203 -- at most two wheels, once per process
            return False
    return True


def _platform_matches() -> bool:
    if not (sys.platform.startswith("linux") and platform.machine() == "x86_64"):
        return False
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        return False
    import torch

    return torch.__version__.split(".")[:2] == ["2", "13"] and (torch.version.cuda or "").startswith("12.9")


def _current_bundle() -> Bundle | None:
    import torch

    if torch.version.hip or not torch.cuda.is_available():
        return None
    return BUNDLES[_ARCH_OF.get(tuple(torch.cuda.get_device_capability()), _OTHER_ARCH)]


def _log(message: str) -> None:
    print(f"[foldjet-engine] {message}", file=sys.stderr, flush=True)


def _download(wheel: Wheel, dest: Path) -> None:
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(wheel.url, timeout=_TIMEOUT) as r, dest.open("wb") as f:
            while chunk := r.read(1 << 20):
                digest.update(chunk)
                f.write(chunk)
    except Exception as e:  # URLError, HTTPError (429 too), timeouts, IncompleteRead, a full disk: one attempt
        raise FetchError(f"download of {wheel.url} failed: {type(e).__name__}: {e}") from e
    if digest.hexdigest() != wheel.sha256:
        raise FetchError(f"{wheel.url} has sha256 {digest.hexdigest()}, expected {wheel.sha256}")


def _unpack(wheel: Path, out: Path) -> None:
    found = 0
    try:
        with zipfile.ZipFile(wheel) as z:
            for info in z.infolist():
                name = info.filename
                if info.is_dir() or not name.startswith(_MEMBER):
                    continue
                rel = PurePosixPath(name[len(_MEMBER) :])
                if rel.is_absolute() or ".." in rel.parts:
                    raise FetchError(f"unsafe path in {wheel.name}: {name}")
                target = out.joinpath(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                found += 1
    except (zipfile.BadZipFile, OSError) as e:
        raise FetchError(f"cannot unpack {wheel.name}: {type(e).__name__}: {e}") from e
    if not found:
        raise FetchError(f"{wheel.name} holds no {_MEMBER}")


def _flock(handle, bundle: Bundle) -> None:
    import fcntl

    started = time.monotonic()
    next_report = started + 5.0
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
        now = time.monotonic()
        if now >= next_report:
            _log(f"waiting for another process to fetch the prebuilt {bundle.arch} kernels ({now - started:.0f} s)")
            next_report = now + _WAIT_LOG_SECONDS
        time.sleep(0.2)


def fetch(bundle: Bundle) -> Path:
    """The unpacked kernels of ``bundle``, downloaded if they are not in the cache. Raises :class:`FetchError`."""
    final = bundle_dir(bundle)
    if (final / _COMPLETE).is_file():
        return final
    for env in NO_DOWNLOAD_ENVS:
        if os.environ.get(env, "") not in ("", "0"):
            raise FetchError(f"{env} is set")
    try:
        final.parent.mkdir(parents=True, exist_ok=True)
        lock = final.with_name(f".{bundle.arch}.lock").open("w")
    except OSError as e:
        raise FetchError(f"cannot write the kernel cache {final.parent} ({e}); {CACHE_ENV} moves it") from e
    with lock:
        _flock(lock, bundle)
        if (final / _COMPLETE).is_file():
            return final  # another process fetched it while this one waited
        tmp = final.with_name(f".{bundle.arch}.tmp")  # one name: only the lock's holder writes it, a killed one's is cleared
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            (tmp / "tree").mkdir(parents=True)
            _log(f"downloading the prebuilt {bundle.arch} kernels {VERSION} ({bundle.size_mb} MB, once) into {final}")
            for i, wheel in enumerate(bundle.wheels):
                path = tmp / f"{i}.whl"
                _download(wheel, path)
                _unpack(path, tmp / "tree")
                path.unlink()
            (tmp / "tree" / _COMPLETE).write_text("".join(f"{w.dist}=={VERSION} sha256:{w.sha256}\n" for w in bundle.wheels))
            shutil.rmtree(final, ignore_errors=True)
            os.replace(tmp / "tree", final)
        except OSError as e:
            raise FetchError(f"cannot write the kernel cache {final} ({e}); {CACHE_ENV} moves it") from e
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return final


def ensure() -> bool:
    """Called on an artifact miss. True when this call made new artifact roots available (the caller looks again).

    Settled once per process and architecture: installed wheels, a fetched bundle or a failed attempt are not looked at again."""
    global _problem
    if os.environ.get("FOLDJET_ENGINE_BUILD_ARCH") or not _platform_matches():
        return False
    bundle = _current_bundle()
    if bundle is None:
        return False
    with _lock:
        if bundle.arch in _attempted:
            return False
        if _installed(bundle):
            _attempted.add(bundle.arch)
            return False
        try:
            fetch(bundle)
        except FetchError as e:
            _problem = (
                f'the prebuilt {bundle.arch} kernels are not installed and were not fetched ({e}); install them with: '
                f'pip install "foldjet-engine[{bundle.extra}]"'
            )
            _log(_problem)
            _attempted.add(bundle.arch)
            return False
        _attempted.add(bundle.arch)
        return True
