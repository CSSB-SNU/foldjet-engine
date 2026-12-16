"""The wave-balanced TriMul K1 / K3 schedule (``h100_b200style_balance``): whole waves of tiles, then the tail tiles cut into runs of
weight blocks (K1) / column blocks (K3). The outputs are bit-identical to the plain tile loop's at every length, and the plan is off
(the plain kernels run) where the last wave is nearly full."""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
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


def _train_step(kern, pair, mask, dy):
    pair = pair.clone().requires_grad_(True)
    for p in kern.parameters():
        p.grad = None
    torch.manual_seed(11)   # the row dropout's draw
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert kern.unsupported(pair, mask) is None
        y = kern(pair, mask)
    y.backward(dy)
    return [y.detach(), pair.grad, *(p.grad for p in kern.parameters() if p.grad is not None)]


@needs_h100
@pytest.mark.parametrize("length", [192, 320, 448])
@pytest.mark.parametrize("d,bidirectional", [(256, True), (320, False), (384, False), (384, True), (448, False), (512, False), (512, True)])
def test_balanced_training_matches_the_plain_schedule(d, bidirectional, length, monkeypatch):
    """The wave-balanced training kernels (TMA-saving K3, backward K1 of D320 / D448, the D512 fronts) and the odd-length cuBLASLt GEMM
    selections (two rounds, and the plane contraction's cuBLASLt index): y and the input gradient are bit-identical to the plain schedule's, every parameter gradient equal up to the fp32
    summation order of the atomic column sums (D448's aux unit is run-to-run nondeterministic already: the two runs of the plain
    schedule differ by the same few bf16 ulps)."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_gemm, h100_b200style_ss_saved

    monkeypatch.setattr(trimul_h100, "LEGACY_ODD64_TRAINING", {})  # the port's kernels (some of these cells train on the preserved plan)
    ref, g = _module(d, bidirectional)
    kern = ref.set_backend("cuda").train()
    pair = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 7 :] = False
    out = {}
    for tag, on in (("plain", False), ("balanced", True)):
        monkeypatch.setattr(h100_b200style, "BALANCE_K3_SAVE", on)
        monkeypatch.setattr(h100_b200style, "BALANCE_BWD", on)
        monkeypatch.setattr(h100_b200style_ss_saved, "BALANCE", on)
        monkeypatch.setattr(h100_b200style_gemm, "ODD_SELECTION", on)
        monkeypatch.setattr(h100_b200style_gemm, "ODD2_SELECTION", on)   # the second GEMM round and the contraction selection
        monkeypatch.setattr(h100_b200style_gemm, "BMM_SELECTION", on)
        out[tag] = [t.clone() for t in _train_step(kern, pair, mask, dy)]
    assert torch.equal(out["plain"][0], out["balanced"][0])
    exact = 1 if d == 448 else 2  # D448: the input gradient takes the aux unit's atomic sums too
    for a, b in zip(out["plain"][1:exact], out["balanced"][1:exact], strict=True):
        assert torch.equal(a, b)
    for a, b in zip(out["plain"][exact:], out["balanced"][exact:], strict=True):
        assert (a.float() - b.float()).abs().max() <= 2**-7 * a.float().abs().max()


@needs_h100
@pytest.mark.parametrize("length", [192, 320, 448])
@pytest.mark.parametrize("kind", ["incoming", "outgoing", "bidirectional"])
def test_dynamic_ring_k1_is_bit_identical_to_the_static_schedule(kind, length, monkeypatch):
    """D256 ring K1 whose tiles are claimed from a per-launch counter (``h100_b200style_balance.patch_ring_dyn``): the planes are the same MMAs on
    the same operands, so the module output equals the static tile loop's bit for bit (one and two directions, masked rows)."""
    g = torch.Generator(device="cuda").manual_seed(3)
    from foldjet_engine.measure import config as C

    ref = (
        BidirectionalTriangleMultiplication(256, p_drop=0.0)
        if kind == "bidirectional"
        else TriangleMultiplication(256, outgoing=kind == "outgoing", p_drop=0.0)
    ).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, 256, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 9 :] = False
    out = {}
    for tag, on in (("static", False), ("dynamic", True)):
        monkeypatch.setattr(h100_b200style, "DYN_K1", on)
        monkeypatch.setattr(h100_b200style, "DYN_K1_N", {256: (length,)})
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert kern.unsupported(pair, mask) is None
            out[tag] = kern(pair, mask).clone()
    assert torch.equal(out["static"], out["dynamic"])


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320])
@pytest.mark.parametrize("kind", ["incoming", "outgoing"])
def test_native64_k1_tile_matches_the_ring_route(kind, length, monkeypatch):
    """The selectable 64-token K1 tile (``h100_b200style.NATIVE64``: one consumer warpgroup per CTA, two CTAs per SM, n64 blocks) against
    the 128-token ring K1: same operands, planes within a bf16 ulp (the n128 blocks fold the 0.5 into the weights), masked rows included."""
    g = torch.Generator(device="cuda").manual_seed(5)
    from foldjet_engine.measure import config as C

    ref = TriangleMultiplication(256, outgoing=kind == "outgoing", p_drop=0.0).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, 256, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 9 :] = False
    out = {}
    for tag, on in (("ring", False), ("native64", True)):
        monkeypatch.setattr(h100_b200style, "NATIVE64", on)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out[tag] = kern(pair, mask).clone()
    a, b = out["ring"].float(), out["native64"].float()
    assert (a - b).abs().max() <= 2**-6 * a.abs().max()

@pytest.mark.parametrize("length", [64, 192, 320, 448, 576])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_native_64_token_fronts_match_the_128_token_fronts(bidirectional, length, monkeypatch):
    """The D512 training fronts with a 64-token tile (``k1sssave_t64.cu``: backward only, the default, and both directions) give y, the input
    gradient and every parameter gradient bit-identical to the 128-token fronts' (the same MMAs in the same order per output element)."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_ss_saved

    monkeypatch.setattr(trimul_h100, "LEGACY_ODD64_TRAINING", {})  # the port's fronts (D512 B = 1 trains on the preserved plan here)
    ref, g = _module(512, bidirectional)
    kern = ref.set_backend("cuda").train()
    pair = torch.randn(1, length, length, 512, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, length, length, 512, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 7 :] = False
    out = {}
    for route in ("0", "bwd", "1"):
        monkeypatch.setattr(h100_b200style_ss_saved, "NATIVE64", route)
        out[route] = [t.clone() for t in _train_step(kern, pair, mask, dy)]
    for route in ("bwd", "1"):
        for a, b in zip(out["0"], out[route], strict=True):
            assert torch.equal(a, b), route
