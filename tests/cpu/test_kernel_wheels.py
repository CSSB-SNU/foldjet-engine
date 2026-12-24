"""The prebuilt kernels fetched on first use (``kernels/_kernel_wheels.py``). No network and no GPU: the download is an in-memory wheel."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from foldjet_engine.kernels import _kernel_wheels as kw
from foldjet_engine.kernels import _nvcc


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


class Index:
    """Stands in for PyPI: url -> wheel bytes, and the urls that were asked for."""

    def __init__(self, monkeypatch):
        self.files: dict[str, bytes] = {}
        self.asked: list[str] = []
        self.error: Exception | None = None
        monkeypatch.setattr(urllib.request, "urlopen", self.urlopen)

    def urlopen(self, url, timeout=None):
        self.asked.append(url)
        if self.error is not None:
            raise self.error
        return io.BytesIO(self.files[url])

    def wheel(self, name: str, files: dict[str, bytes]) -> kw.Wheel:
        data = _zip(files)
        url = f"https://example.invalid/{name}.whl"
        self.files[url] = data
        return kw.Wheel(name, url, hashlib.sha256(data).hexdigest())


@pytest.fixture
def index(monkeypatch, tmp_path):
    """A fresh process state: empty caches, a matching platform, an RTX 5090, no kernels wheel installed."""
    for env in (kw.CACHE_ENV, "FOLDJET_ENGINE_BUILD_ARCH", *kw.NO_DOWNLOAD_ENVS):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv(kw.CACHE_ENV, str(tmp_path / "kernels"))
    monkeypatch.setattr(kw, "_attempted", set())
    monkeypatch.setattr(kw, "_problem", None)
    monkeypatch.setattr(kw, "_platform_matches", lambda: True)
    monkeypatch.setattr(kw, "_installed", lambda bundle: False)
    monkeypatch.setattr(kw, "_current_bundle", lambda: kw.BUNDLES["sm120"])
    monkeypatch.setattr(_nvcc, "PACKAGED_ROOT", tmp_path / "packaged")
    monkeypatch.setattr(_nvcc, "engine_jit_root", lambda: tmp_path / "jit")
    monkeypatch.setattr(_nvcc, "_BUILD_ONLY", False)
    idx = Index(monkeypatch)
    w = idx.wheel(
        "foldjet-engine-kernels-sm120-cu129",
        {
            "foldjet_engine/_prebuilt/fam/k-0123.cubin": b"cubin",
            "foldjet_engine/_prebuilt/torch_extensions/e-0123/artifact.json": b"{}",
            "foldjet_engine_kernels-1.0.dist-info/METADATA": b"not unpacked",
        },
    )
    monkeypatch.setitem(kw.BUNDLES, "sm120", kw.Bundle("sm120", "rtx5090", 36, (w,)))
    return idx


def test_pins_equal_the_extras_of_pyproject():
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    assert not [d for d in project["dependencies"] if "kernels" in d]
    for b in kw.BUNDLES.values():
        assert [d.split(";")[0] for d in extras[b.extra]] == [f"{w.dist}=={kw.VERSION}" for w in b.wheels]
        for w in b.wheels:
            assert f"-{kw.VERSION}-" in w.url and w.dist.replace("-", "_") in w.url and len(w.sha256) == 64
    assert extras["all"] == ["foldjet-engine[" + ",".join(b.extra for b in kw.BUNDLES.values()) + "]"]


def test_a_miss_fetches_once_and_is_served_from_the_cache(index, tmp_path):
    hit = _nvcc._find(Path("fam/k-0123.cubin"))
    root = tmp_path / "kernels" / kw.VERSION / "sm120"
    assert hit == root / "fam" / "k-0123.cubin" and hit.read_bytes() == b"cubin"
    assert _nvcc._find(Path("torch_extensions/e-0123"), "artifact.json") == root / "torch_extensions" / "e-0123"
    assert _nvcc._find(Path("fam/not-shipped.cubin")) is None
    assert len(index.asked) == 1
    assert sorted(p.name for p in root.iterdir()) == [".complete", "fam", "torch_extensions"]
    assert not list(root.parent.glob(".*.tmp"))
    assert kw.problem() is None


def test_a_later_process_uses_the_cache_without_asking(index, monkeypatch):
    assert kw.ensure()
    monkeypatch.setattr(kw, "_attempted", set())
    monkeypatch.setattr(kw, "ensure", lambda: pytest.fail("a cached artifact is found before anything is asked"))
    assert _nvcc._find(Path("fam/k-0123.cubin")) is not None
    assert len(index.asked) == 1


def test_an_artifact_that_is_present_asks_nothing(index, tmp_path):
    (tmp_path / "jit" / "fam").mkdir(parents=True)
    (tmp_path / "jit" / "fam" / "local.cubin").write_bytes(b"x")
    assert _nvcc._find(Path("fam/local.cubin")) is not None
    assert index.asked == []


def test_installed_wheels_are_left_alone(index, monkeypatch):
    monkeypatch.setattr(kw, "_installed", lambda bundle: True)
    assert _nvcc._find(Path("fam/k-0123.cubin")) is None
    assert index.asked == []


@pytest.mark.parametrize("what", ["platform", "no gpu", "prebuild worker", "prebuild"])
def test_no_fetch(index, monkeypatch, what):
    if what == "platform":
        monkeypatch.setattr(kw, "_platform_matches", lambda: False)
    elif what == "no gpu":
        monkeypatch.setattr(kw, "_current_bundle", lambda: None)
    elif what == "prebuild worker":
        monkeypatch.setattr(_nvcc, "_BUILD_ONLY", True)
    else:
        monkeypatch.setenv("FOLDJET_ENGINE_BUILD_ARCH", "sm120")
    assert _nvcc._find(Path("fam/k-0123.cubin")) is None
    assert index.asked == [] and kw.problem() is None


def test_fetched_kernels_are_not_present_for_a_prebuild(index, monkeypatch):
    assert kw.ensure() and kw.roots()
    monkeypatch.setenv("FOLDJET_ENGINE_BUILD_ARCH", "sm120")
    assert kw.roots() == []


@pytest.mark.parametrize("env", kw.NO_DOWNLOAD_ENVS)
def test_disabled(index, monkeypatch, capsys, env):
    monkeypatch.setenv(env, "1")
    assert _nvcc._find(Path("fam/k-0123.cubin")) is None
    assert index.asked == []
    problem = kw.problem()
    assert problem is not None and f"{env} is set" in problem and 'pip install "foldjet-engine[rtx5090]"' in problem
    assert capsys.readouterr().err.count("\n") == 1


@pytest.mark.parametrize(
    "error", [urllib.error.URLError("offline"), urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None), TimeoutError()]
)
def test_a_failed_download_is_tried_once(index, error):
    index.error = error
    for _ in range(3):
        assert _nvcc._find(Path("fam/k-0123.cubin")) is None
    assert len(index.asked) == 1
    assert 'pip install "foldjet-engine[rtx5090]"' in (kw.problem() or "")


def test_a_wrong_hash_is_not_unpacked(index, tmp_path):
    url = kw.BUNDLES["sm120"].wheels[0].url
    index.files[url] = _zip({"foldjet_engine/_prebuilt/fam/k-0123.cubin": b"something else"})
    assert _nvcc._find(Path("fam/k-0123.cubin")) is None
    assert "sha256" in (kw.problem() or "")
    assert kw.roots() == [] and not list((tmp_path / "kernels").rglob("*.cubin"))


def test_a_path_outside_the_tree_is_refused(index, monkeypatch, tmp_path):
    w = index.wheel("evil", {"foldjet_engine/_prebuilt/../../../escaped": b"x"})
    with pytest.raises(kw.FetchError, match="unsafe path"):
        kw.fetch(kw.Bundle("sm120", "rtx5090", 1, (w,)))
    assert not list(tmp_path.rglob("escaped"))


def test_two_wheels_make_one_root(index):
    a = index.wheel("part1", {"foldjet_engine/_prebuilt/fam/a.cubin": b"a"})
    b = index.wheel("part2", {"foldjet_engine/_prebuilt/fam/b.cubin": b"b"})
    root = kw.fetch(kw.Bundle("sm100", "b200", 2, (a, b)))
    assert sorted(p.name for p in (root / "fam").iterdir()) == ["a.cubin", "b.cubin"]


def test_a_failing_second_wheel_leaves_nothing(index):
    a = index.wheel("part1", {"foldjet_engine/_prebuilt/fam/a.cubin": b"a"})
    b = kw.Wheel("part2", index.wheel("part2", {"foldjet_engine/_prebuilt/fam/b.cubin": b"b"}).url, "0" * 64)
    with pytest.raises(kw.FetchError):
        kw.fetch(kw.Bundle("sm100", "b200", 2, (a, b)))
    assert kw.roots() == []


def test_a_killed_fetch_is_cleared_by_the_next(index, tmp_path):
    stale = tmp_path / "kernels" / kw.VERSION / ".sm120.tmp" / "tree" / "fam"
    stale.mkdir(parents=True)
    (stale / "partial.cubin").write_bytes(b"")
    assert kw.ensure()
    assert not list((tmp_path / "kernels").rglob("partial.cubin"))


@pytest.mark.parametrize(
    ("capability", "arch"), [((8, 0), "sm80"), ((9, 0), "sm90"), ((10, 0), "sm100"), ((12, 0), "sm120"), ((8, 6), "sm80"), ((8, 9), "sm80")]
)
def test_bundle_of_a_card(monkeypatch, capability, arch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.version, "hip", None)
    bundle = kw._current_bundle()
    assert bundle is not None and bundle.arch == arch


def test_no_nvcc_and_no_kernels_names_the_extra(index, monkeypatch, tmp_path):
    index.error = urllib.error.URLError("offline")
    monkeypatch.setattr(_nvcc, "nvcc_path", lambda: None)
    src = tmp_path / "k.cu"
    src.write_text('extern "C" __global__ void k() {}\n')
    with pytest.raises(kw.PrebuiltKernelsUnavailable, match=r'pip install "foldjet-engine\[rtx5090\]"'):
        _nvcc.cubin("fam/k", ["--cubin"], source=src)


def test_with_nvcc_the_build_goes_on(index, monkeypatch):
    index.error = urllib.error.URLError("offline")
    kw.ensure()
    monkeypatch.setattr(_nvcc, "nvcc_path", lambda: "/usr/bin/nvcc")
    _nvcc._require_toolchain("fam/k")


def test_import_touches_neither_the_network_nor_cuda():
    code = (
        "import socket, urllib.request\n"
        "def no(*a, **k): raise AssertionError('network at import')\n"
        "socket.socket.connect = no; socket.getaddrinfo = no; urllib.request.urlopen = no\n"
        "import foldjet_engine.modules, foldjet_engine.kernels._nvcc, foldjet_engine.kernels._kernel_wheels as kw\n"
        "import torch\n"
        "assert not torch.cuda.is_initialized() and not kw._attempted and kw.problem() is None\n"
    )
    src = str(Path(__file__).resolve().parents[2] / "src")
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {src!r})\n{code}"], capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr
