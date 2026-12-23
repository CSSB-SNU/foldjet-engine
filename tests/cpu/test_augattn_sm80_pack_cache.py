"""``augattn_sm80._pack`` serves a weight pack only to the parameter tensors it was made from.

The pack was keyed on the parameters' addresses and versions alone, without holding or checking the tensors: in a process that runs several
configs, the next module's parameters can take a freed module's addresses (same version) and were served its pack -- ``pair_bias_gen: z [NZ,
NZ, C] ... wcm fp32 [C, H]`` when the pair widths differ, silently the old weights when the shapes are the same. Here the reuse is made
deterministic: both sets of parameters are views of the same buffers. CPU only (the pack is torch ops).
"""

from __future__ import annotations

import gc
import math

import pytest
import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels.integrations import augattn_sm80 as A

D, H = 64, 4
_SLOTS = 10
_USED = (0, 1, 2, 3, 4, 8, 9)  # wq, bq, wk, wv, wg, ln_pair.weight, to_bias.weight


def _params(buffers: list[bytearray], dp: int, seed: int) -> list[torch.Tensor]:
    shapes = [(D, D), (D,), (D, D), (D, D), (D, D), (D, D), (D, D), (D,), (dp,), (H, dp)]
    gen = torch.Generator().manual_seed(seed)
    out = []
    for buf, shape in zip(buffers, shapes, strict=True):
        t = torch.frombuffer(buf, dtype=torch.float32, count=math.prod(shape)).view(shape)
        t.numpy()[...] = torch.randn(shape, generator=gen).numpy()  # the version stays 0, as a freshly built module's
        out.append(t)
    return out


def _check(pack, p: list[torch.Tensor], dt: torch.dtype) -> None:
    w32 = p[9].float() * p[8].float()[None]
    torch.testing.assert_close(pack[0], torch.cat([p[i].to(dt) for i in (0, 2, 3, 4)]), rtol=0, atol=0)
    torch.testing.assert_close(pack[1][:D], p[1].to(dt), rtol=0, atol=0)
    torch.testing.assert_close(pack[4], w32, rtol=0, atol=0)
    torch.testing.assert_close(pack[5], w32.t(), rtol=0, atol=0)


@pytest.fixture(autouse=True)
def _clean():
    _capture.clear_weight_caches()
    yield
    _capture.clear_weight_caches()


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("widths", [(256, 448), (512, 128), (128, 128)], ids=lambda w: f"{w[0]}then{w[1]}")
def test_reused_addresses_get_their_own_pack(widths: tuple[int, int], dt: torch.dtype) -> None:
    buffers = [bytearray(4 * D * 512) for _ in range(_SLOTS)]
    first = _params(buffers, widths[0], seed=0)
    _check(A._pack(first, H, dt), first, dt)
    where = [(first[i].data_ptr(), first[i]._version) for i in _USED]
    del first
    gc.collect()
    second = _params(buffers, widths[1], seed=1)
    assert [(second[i].data_ptr(), second[i]._version) for i in _USED] == where  # the premise: same addresses, same versions
    _check(A._pack(second, H, dt), second, dt)


def test_same_parameters_reuse_the_pack_until_they_change() -> None:
    p = _params([bytearray(4 * D * 512) for _ in range(_SLOTS)], 128, seed=0)
    pack = A._pack(p, H, torch.float32)
    assert A._pack(p, H, torch.float32) is pack
    with torch.no_grad():
        p[9].mul_(2.0)
    new = A._pack(p, H, torch.float32)
    assert new is not pack
    _check(new, p, torch.float32)
