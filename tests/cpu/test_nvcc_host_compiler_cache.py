"""The host compiler :func:`host_compiler` found is remembered on disk, so a process that expands its nvcc flags at import does not
compile the probe again; a changed nvcc, candidate list or compiler file invalidates the record."""

from foldjet_engine.kernels import _nvcc


def test_record_is_read_back_and_invalidated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("x")
    cc = tmp_path / "g++"
    cc.write_text("y")
    default = tmp_path / "default-g++"
    default.write_text("z")
    cands = [str(default), str(cc)]
    assert _nvcc._host_compiler_cached(str(nvcc), cands, str(default), "") is None
    _nvcc._host_compiler_remember(str(nvcc), cands, str(default), "", str(cc))
    assert _nvcc._host_compiler_cached(str(nvcc), cands, str(default), "") == (str(cc), True)
    _nvcc._host_compiler_remember(str(nvcc), cands, str(default), "", str(default))
    assert _nvcc._host_compiler_cached(str(nvcc), cands, str(default), "") == (None, True)
    assert _nvcc._host_compiler_cached(str(nvcc), cands[::-1], str(default), "") is None
    assert _nvcc._host_compiler_cached(str(nvcc), cands, str(default), str(cc)) is None
    default.write_text("changed compiler")
    assert _nvcc._host_compiler_cached(str(nvcc), cands, str(default), "") is None


def test_two_environments_do_not_evict_each_other(tmp_path, monkeypatch):
    """Environments with another candidate list (``{prefix}/bin/g++``) alternate on one machine: both records stay."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("x")
    cc_a, cc_b = tmp_path / "a-g++", tmp_path / "b-g++"
    cc_a.write_text("a")
    cc_b.write_text("b")
    default_a, default_b = tmp_path / "da", tmp_path / "db"
    default_a.write_text("da")
    default_b.write_text("db")
    for default, cc in ((default_a, cc_a), (default_b, cc_b)):
        _nvcc._host_compiler_remember(str(nvcc), [str(default), str(cc)], str(default), "", str(cc))
    assert _nvcc._host_compiler_cached(str(nvcc), [str(default_a), str(cc_a)], str(default_a), "") == (str(cc_a), True)
    assert _nvcc._host_compiler_cached(str(nvcc), [str(default_b), str(cc_b)], str(default_b), "") == (str(cc_b), True)
    _nvcc._host_compiler_remember(str(nvcc), [str(default_a), str(cc_a)], str(default_a), "", str(cc_a))
    assert len(_nvcc._host_compiler_records()) == 2
