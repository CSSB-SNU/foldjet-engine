"""``kernels/_triton_key``: the memo hands back Triton's own key, or nothing at all.

The key addresses every compiled kernel in the cache, so the only acceptable memo is one
that returns exactly what ``triton.runtime.cache.triton_key()`` returns for the
installation in front of it, and that falls back to Triton's own derivation for anything
it cannot vouch for. Both halves are checked here, plus that the fingerprint it vouches
with actually moves when a watched file does.
"""

from __future__ import annotations

import json

import pytest

triton = pytest.importorskip("triton")

from foldjet_engine.kernels import _triton_key  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    """``install`` runs once a process; every test here wants its own run."""
    _triton_key._DONE[0] = False
    yield
    _triton_key._DONE[0] = False


def test_the_memo_is_tritons_own_key(tmp_path, monkeypatch):
    import triton.runtime.cache as cache

    original = cache.triton_key
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    try:
        cold = _triton_key.install()  # derives it and writes the memo
        assert cold == original()
        assert cache.triton_key() == original()
        # a second process reads the memo rather than deriving it
        _triton_key._DONE[0] = False
        warm = _triton_key.install()
        assert warm == cold
    finally:
        cache.triton_key = original
    held = json.loads((tmp_path / "foldjet_triton_key.json").read_text())
    assert held["key"] == cold
    assert held["fingerprint"] == _triton_key.fingerprint(_triton_key._triton_root())


def test_the_cache_directory_is_found_without_the_environment(monkeypatch):
    """Where the memo goes when ``TRITON_CACHE_DIR`` is unset.

    This Triton resolves its cache through ``knobs``, not the ``default_cache_dir`` of
    older ones; getting it wrong would put the memo where nothing reads it and still
    look as though it worked, so the answer has to be a real directory under which
    Triton itself writes.
    """
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    found = _triton_key.cache_dir()
    assert found
    from triton import knobs

    assert str(knobs.cache.dir) == found


def test_a_touched_file_changes_the_fingerprint(tmp_path):
    """The whole safety argument: a changed file must not keep a stored key alive.

    The rewrite here is the same length as what it replaces and lands in the same
    modification-time tick, which is what a one-second mtime granularity gives a source
    edited in place -- it is why the sources are hashed by content and not by stat.
    """
    for tree in _triton_key._TREES:
        (tmp_path / tree).mkdir()
        (tmp_path / tree / "mod.py").write_text("x = 1\n")
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "cache.py").write_text("y = 2\n")
    (tmp_path / "_C").mkdir()
    before = _triton_key.fingerprint(tmp_path)

    target = tmp_path / _triton_key._TREES[0] / "mod.py"
    target.write_text("x = 2\n")
    assert _triton_key.fingerprint(tmp_path) != before

    added = tmp_path / _triton_key._TREES[1] / "extra.py"
    middle = _triton_key.fingerprint(tmp_path)
    added.write_text("z = 3\n")
    assert _triton_key.fingerprint(tmp_path) != middle
    added.unlink()
    assert _triton_key.fingerprint(tmp_path) == middle


@pytest.mark.parametrize(
    "contents", ["{not json", json.dumps({"fingerprint": "stale", "key": "nonsense"})]
)
def test_an_unusable_memo_is_ignored(tmp_path, monkeypatch, contents):
    import triton.runtime.cache as cache

    original = cache.triton_key
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    (tmp_path / "foldjet_triton_key.json").write_text(contents)
    try:
        assert _triton_key.install() == original()
    finally:
        cache.triton_key = original


def test_the_memo_can_be_turned_off(tmp_path, monkeypatch):
    import triton.runtime.cache as cache

    original = cache.triton_key
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FOLDJET_TRITON_KEY_CACHE", "0")
    assert _triton_key.install() is None
    assert cache.triton_key is original
    assert not (tmp_path / "foldjet_triton_key.json").exists()
