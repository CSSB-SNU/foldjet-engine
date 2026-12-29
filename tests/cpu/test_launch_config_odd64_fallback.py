"""A launch-config miss at the bucket of an odd multiple of 64 tokens takes the config of the 128-token-ladder bucket.

When the odd rungs entered ``_shape_key.TOKEN_SHAPES``, tables tuned on the 128-token ladder stopped serving L 192 .. 704: the launches fell
to the kernels' default configs, some of which do not fit the RTX 5090's shared memory (``OutOfResources``).
"""

from types import SimpleNamespace

import pytest
import torch

from foldjet_engine.kernels import _launch_config as lc
from foldjet_engine.kernels._shape_key import both_key, token_key

GPU, DEFAULT = "fake_sm0", 999


def _entry(block):
    return [{"kwargs": {"BLOCK": block}, "num_warps": 4, "num_stages": 2}]


def _kernel(monkeypatch, entries):
    launched = []
    fn = SimpleNamespace(
        arg_names=["X", "N", "shape_key"],
        module="foldjet_engine.kernels.fake.triton",
        run=lambda *a, **kw: launched.append(kw["BLOCK"]),
    )
    monkeypatch.setattr(lc, "table", lambda family, gpu: {"op": entries})
    monkeypatch.setattr(lc, "gpu_key", lambda device=None: GPU)
    k = lc.Configured(fn, "op", ["shape_key"], {"BLOCK": DEFAULT, "num_warps": 4, "num_stages": 2})

    def block(rows, key):
        k[(1,)](torch.empty(0), rows, key)
        return launched[-1]

    return block


@pytest.mark.parametrize(("length", "legacy"), [(64, 128), (192, 128), (320, 256), (448, 384), (576, 512), (704, 640)])
def test_length_bucket_miss_takes_the_128_ladder_bucket(monkeypatch, length, legacy):
    block = _kernel(monkeypatch, {f"float32|L={n},D=128": _entry(n) for n in (128, 256, 384, 512, 640, 768)})
    assert block(length, token_key(length, D=128)) == legacy


@pytest.mark.parametrize("length", [192, 320, 448, 576, 704])
def test_pair_row_bucket_miss_takes_the_128_ladder_bucket(monkeypatch, length):
    block = _kernel(monkeypatch, {f"float32|M={n * n}": _entry(n) for n in (128, 256, 384, 512, 640, 768)})
    assert block(length * length, both_key(length * length)) == length - 64


def test_an_exact_odd_entry_wins(monkeypatch):
    block = _kernel(monkeypatch, {"float32|L=128,D=128": _entry(128), "float32|L=192,D=128": _entry(192)})
    assert block(192, token_key(192, D=128)) == 192


@pytest.mark.parametrize("length", [128, 256, 384, 512, 640, 768])
def test_a_128_multiple_miss_stays_a_miss(monkeypatch, length):
    block = _kernel(monkeypatch, {f"float32|L={n},D=128": _entry(n) for n in (128, 256, 384, 512, 640, 768) if n != length})
    assert block(length, token_key(length, D=128)) == DEFAULT


@pytest.mark.parametrize("rows", [128 * 1024, 384 * 1024, 512 * 1024, 3 * 128 * 128])
def test_rows_of_128_multiples_that_floor_to_an_odd_rung_stay_a_miss(monkeypatch, rows):
    block = _kernel(monkeypatch, {f"float32|M={n * n}": _entry(n) for n in (128, 256, 384, 512, 640, 768)})
    assert block(rows, both_key(rows)) == DEFAULT


def test_other_widths_dtypes_and_the_atom_rung_get_nothing(monkeypatch):
    block = _kernel(monkeypatch, {"float32|L=128,D=256": _entry(1), "bfloat16|L=128,D=128": _entry(2), "float32|M=16384": _entry(3)})
    assert block(192, token_key(192, D=128)) == DEFAULT
    assert block(64 * 64, both_key(64 * 64)) == DEFAULT
