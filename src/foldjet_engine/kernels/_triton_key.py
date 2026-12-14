"""Triton's hash of its own installation, kept between processes.

``triton.runtime.cache.triton_key()`` is the first half of every compilation cache key:
the SHA-256 of ``triton/runtime/cache.py``, of every module under ``triton/compiler``,
``triton/backends`` and ``triton/language``, and of ``_C/libtriton.so`` read whole. Triton
``lru_cache``s it, so one process derives it once -- but EVERY process derives it, and
``libtriton.so`` is big enough that "once" is **185 ms** on the RTX 5090 box. That is two
thirds of what the first Triton launch of a process costs (284 ms in a FoldJet MPNN
encoder pass, 3 ms on the second call) and a fourteenth of a whole short
``foldjet design sample``. Nothing is compiled there -- the cache is warm; it is the key
that addresses it being re-derived.

The value cannot change unless the installation does, so it is kept in the Triton cache
directory under a fingerprint of the trees it hashes: every file's path, size and
modification time, which is a few hundred ``stat`` calls instead of a few hundred
megabytes of SHA-256. A file changed, added or removed changes the fingerprint and the
key is derived again; the memo lives beside the cubins its key addresses, so a cache
directory and its key travel together, and a second Triton installation fingerprints
differently because its paths differ.

What this does NOT change is the key itself: the value handed back is the one
``triton_key()`` returns, and it is verified against it the first time each fingerprint
is written. ``FOLDJET_TRITON_KEY_CACHE=0`` turns the memo off and leaves Triton's own
path alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import sysconfig
from pathlib import Path

#: Set once ``install`` has run, so importing several kernel families costs one attempt.
_DONE = [False]

#: The subtrees ``triton_key`` walks, relative to the Triton package.
_TREES = ("compiler", "backends", "language")


def _triton_root() -> Path:
    import triton.runtime.cache as cache  # noqa: PLC0415 - triton is the thing measured

    return Path(cache.__file__).resolve().parent.parent


def fingerprint(root: Path) -> str:
    """Identity of the files ``triton_key`` hashes.

    The Python sources are hashed by CONTENT and everything else by path, size and
    modification time. Size and mtime alone are not enough for a source file: a
    filesystem whose mtime granularity is a second (an NFS home, for one) gives a
    same-size rewrite the same stat, and the memo would then keep a key that no longer
    describes the installation. The sources are the files anyone edits in place and they
    are a couple of megabytes; ``libtriton`` and the shipped binaries (``ptxas``,
    ``libdevice``) are hundreds, are replaced by an installer rather than edited, and are
    the cost this exists to avoid -- so those keep the stat.

    ``triton_key`` itself hashes the modules ``pkgutil`` finds, which is the same set of
    sources; the walk here is plain ``os.walk``, so nothing is imported to enumerate it.
    """
    digest = hashlib.sha256()
    extension = (sysconfig.get_config_var("EXT_SUFFIX") or ".so").split(".")[-1]

    def by_stat(path: Path) -> None:
        try:
            stat = path.stat()
        except OSError:
            digest.update(f"{path}|missing".encode())
        else:
            digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())

    def by_content(path: Path) -> None:
        digest.update(f"{path}|".encode())
        try:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            digest.update(b"missing")

    by_stat(root / "_C" / f"libtriton.{extension}")
    by_content(root / "runtime" / "cache.py")
    for tree in _TREES:
        for folder, _, names in sorted(os.walk(root / tree)):
            for name in sorted(names):
                path = Path(folder) / name
                (by_content if name.endswith(".py") else by_stat)(path)
    return digest.hexdigest()


def cache_dir() -> str:
    """Triton's own cache directory, however this Triton names it.

    ``TRITON_CACHE_DIR`` first, as Triton reads it; then ``triton.knobs.cache.dir``
    (3.3+), then ``runtime.cache.default_cache_dir`` (older), then Triton's own default.
    A wrong answer here would only put the memo somewhere it is never read again, but it
    would also make it look as though the memo were working, so it is covered by a test.
    """
    from_env = os.environ.get("TRITON_CACHE_DIR")
    if from_env:
        return from_env
    try:
        from triton import knobs  # noqa: PLC0415

        if knobs.cache.dir:
            return str(knobs.cache.dir)
    except (ImportError, AttributeError):
        pass
    try:
        from triton.runtime.cache import default_cache_dir  # noqa: PLC0415

        return str(default_cache_dir())
    except (ImportError, AttributeError):
        return os.path.join(os.path.expanduser("~"), ".triton", "cache")


def _memo_path() -> Path:
    """Where the memo lives: beside the cubins the key it holds addresses."""
    return Path(cache_dir()) / "foldjet_triton_key.json"


def install() -> str | None:
    """Make ``triton.runtime.cache.triton_key`` read the memo; return the key, or None.

    Returns None when the memo is off, when Triton is not importable, or when anything
    about the memo file is unusable -- in every one of those cases Triton's own
    ``triton_key`` is left in place, so the worst outcome is the 185 ms.
    """
    if _DONE[0]:
        return None
    _DONE[0] = True
    if os.environ.get("FOLDJET_TRITON_KEY_CACHE", "1") == "0":
        return None
    try:
        import triton.runtime.cache as cache  # noqa: PLC0415

        root = _triton_root()
        mark = fingerprint(root)
        path = _memo_path()
        stored = None
        try:
            held = json.loads(path.read_text())
            if held.get("fingerprint") == mark and isinstance(held.get("key"), str):
                stored = held["key"]
        except (OSError, ValueError):
            stored = None
        if stored is None:
            stored = cache.triton_key()  # the real one, this once
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"fingerprint": mark, "key": stored}))
            temporary.replace(path)  # atomic: a half-written memo is never read
        cache.triton_key = lambda: stored
    except Exception:  # noqa: BLE001 - a memo must never be the reason a launch fails
        return None
    return stored
