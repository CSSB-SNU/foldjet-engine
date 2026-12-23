"""TriMul at pair = hidden 512 (OpenDDE-v2) on H100, inference: the generic K1 runs in two halves of the hidden channels once its planes
exceed ``SPLIT_PLANES_BYTES`` (30 GiB of planes at L3968, the structural-token refiner of FoldJet 5I28 OpenDDE-v2 n = 16, become two
15 GiB halves). Every channel's planes and contraction are independent of the others', so the split route must give the one-call
route's bits; forced here at a small L by lowering the threshold."""

import copy

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as BS
from foldjet_engine.measure import config as C
from foldjet_engine.modules import TriangleMultiplication

pytestmark = pytest.mark.gpu

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _run(outgoing, length, masked, split, monkeypatch, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ref = TriangleMultiplication(512, outgoing=outgoing, p_drop=0.25).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    pair = torch.randn(1, length, length, 512, device="cuda", generator=g).bfloat16()
    mask = None
    if masked:
        mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
        mask[:, length - 11 :] = False
        mask[:, 3] = False
    kern = copy.deepcopy(ref).eval().set_backend("cuda")
    monkeypatch.setattr(BS, "SPLIT_PLANES_BYTES", 1 if split else 1 << 62)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert kern.unsupported(pair, mask) is None
        out = kern(pair, mask)
    return out, pair, mask, ref


@pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul port")
@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("length", [256, 384], ids=["L256", "L384"])
def test_halves_equal_one_call(outgoing, masked, length, monkeypatch):
    whole, *_ = _run(outgoing, length, masked, False, monkeypatch)
    halves, *_ = _run(outgoing, length, masked, True, monkeypatch)
    assert torch.isfinite(halves).all()
    assert torch.equal(whole, halves)


@pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul port")
@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_halves_against_fp64(outgoing, monkeypatch):
    got, pair, mask, ref = _run(outgoing, 256, True, True, monkeypatch)
    gold_module = copy.deepcopy(ref).eval()
    gold_module.set_master_weights(False)
    with torch.no_grad():
        gold = gold_module.double()(pair.double(), mask) - pair.double()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = ref.eval()(pair, mask)

    def err(x):
        return ((x.double() - pair.double() - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt()).item()

    assert err(got) <= 1.05 * err(base), (err(got), err(base))
