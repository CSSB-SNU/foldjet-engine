"""The wave-balanced TriMul K1 / K3 schedule (``h100_b200style_balance``): whole waves of tiles, then the tail tiles cut into runs of
weight blocks (K1) / column blocks (K3). The outputs are bit-identical to the plain tile loop's at every length, and the plan is off
(the plain kernels run) where the last wave is nearly full."""

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style, h100_b200style_direct, h100_b200style_ss_regtune
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_balance as B
from foldjet_engine.modules import BidirectionalTriangleMultiplication, TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul paths")


def test_plan_arithmetic():
    # 128-multiples of the buckets: nearly whole waves -> the plain schedule
    assert B.plan(128, 132, 12) == (0, 0)  # L128: one wave of 128 of 132 tiles
    assert B.plan(512, 132, 12) == (0, 0)  # L256: 3 waves + 116 tiles
    assert B.plan(1152, 132, 12) == (0, 0)  # L384
    # L192 (288 tiles): two whole waves, the 24 tail tiles cut in floor(132 / 24) = 5
    assert B.plan(288, 132, 12) == (5, 2)
    assert B.plan(288, 132, 2) == (2, 2)  # a K3 with two column blocks: halves
    # L64 (32 tiles of 128 tokens): no whole wave, every tile cut in 4
    assert B.plan(32, 132, 12) == (4, 0)
    # the tail units always fit the grid
    for tiles in range(1, 3000):
        s, full = B.plan(tiles, 132, 12)
        if s:
            assert 2 <= s <= 12 and full == tiles // 132 and (tiles - full * 132) * s <= 132


def _module(d, bidirectional, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    from foldjet_engine.measure import config as C

    ref = (BidirectionalTriangleMultiplication(d, p_drop=0.0) if bidirectional else TriangleMultiplication(d, outgoing=False, p_drop=0.0)).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    return ref, g


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448, 576])
@pytest.mark.parametrize("d,bidirectional", [(320, False), (384, False), (384, True), (448, False), (512, False)])
def test_balanced_inference_is_bit_identical_to_the_plain_schedule(d, bidirectional, length, monkeypatch):
    ref, g = _module(d, bidirectional)
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 7 :] = False
    out = {}
    for tag, on in (("plain", False), ("balanced", True)):
        monkeypatch.setattr(h100_b200style_direct, "BALANCE", on)
        monkeypatch.setattr(h100_b200style, "BALANCE_K3", on)
        monkeypatch.setattr(h100_b200style_ss_regtune, "BALANCE", on)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert kern.unsupported(pair, mask) is None
            out[tag] = kern(pair, mask).clone()
    assert torch.equal(out["plain"], out["balanced"])
