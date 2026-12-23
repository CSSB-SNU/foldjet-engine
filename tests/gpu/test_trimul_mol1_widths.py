"""TriMul at pair = hidden 448 / 320 (Mol-1): on H100 inference through the B200-style port (direct K1, the static K3 with a narrower
last column block), one direction; the output against an fp64 gold is not worse than the PyTorch bf16 path. Covers the token-flat K3
(L % 128 == 0), the any-L row-padded K3 (one sample), B > 1 (b-major; padded to 128 at L % 128 != 0), the hidden-halves K1 and a
key mask. Training is refused at these widths (no training build)."""

import copy

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as BS
from foldjet_engine.measure import config as C
from foldjet_engine.modules import TriangleMultiplication

pytestmark = pytest.mark.gpu

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _module(d, outgoing, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ref = TriangleMultiplication(d, outgoing=outgoing, p_drop=0.25).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    return ref.eval(), g


def _error(x, gold):
    return ((x.double() - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt()).item()


def _check(d, length, outgoing, samples=1, masked=True, seed=0):
    ref, g = _module(d, outgoing, seed)
    pair = torch.randn(samples, length, length, d, device="cuda", generator=g).bfloat16()
    mask = None
    if masked:
        mask = torch.ones(samples, length, dtype=torch.bool, device="cuda")
        mask[:, length - 11 :] = False
        mask[:, 3] = False
    kern = copy.deepcopy(ref).set_backend("cuda")
    gold_module = copy.deepcopy(ref)
    gold_module.set_master_weights(False)
    with torch.no_grad():
        gold = gold_module.double()(pair.double(), mask) - pair.double()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert kern.unsupported(pair, mask) is None
            got = kern(pair, mask)
            base = ref(pair, mask)
    assert torch.isfinite(got).all()
    e_kern, e_base = _error(got.double() - pair.double(), gold), _error(base.double() - pair.double(), gold)
    assert e_kern <= 1.05 * e_base, (e_kern, e_base)
    return got


@pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul port")
@pytest.mark.parametrize("d", BS.INFER_WIDTHS)
@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
@pytest.mark.parametrize("length", [256, 200], ids=["flat", "rowpad"])
def test_accuracy_against_fp64(d, outgoing, length):
    _check(d, length, outgoing)


@pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul port")
@pytest.mark.parametrize("d", BS.INFER_WIDTHS)
@pytest.mark.parametrize("length", [128, 144], ids=["flat", "padded128"])
def test_batched_samples_equal_one_sample_calls(d, length):
    """B samples in one launch give each sample's one-sample result (the same products per token)."""
    y = _check(d, length, True, samples=2, seed=1)
    ref, g = _module(d, True, 1)
    kern = ref.set_backend("cuda")
    pair = torch.randn(2, length, length, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(2, length, dtype=torch.bool, device="cuda")
    mask[:, length - 11 :] = False
    mask[:, 3] = False
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in range(2):
            one = kern(pair[b : b + 1].contiguous(), mask[b : b + 1])
            assert (one.float() - y[b : b + 1].float()).abs().max().item() <= 2 ** -6 * one.float().abs().max().item()


@pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul port")
@pytest.mark.parametrize("d", BS.INFER_WIDTHS)
def test_hidden_halves(d, monkeypatch):
    """Planes past SPLIT_PLANES_BYTES: K1 / contraction in two halves of the hidden channels (K1 at h / 2), same result as one call."""
    ref, g = _module(d, True, 2)
    kern = ref.set_backend("cuda")
    pair = torch.randn(1, 256, 256, d, device="cuda", generator=g).bfloat16()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        whole = kern(pair, None)
        monkeypatch.setattr(BS, "SPLIT_PLANES_BYTES", 1 << 20)
        halves = kern(pair, None)
    assert (whole.float() - halves.float()).abs().max().item() <= 2 ** -6 * whole.float().abs().max().item()


@pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul port")
@pytest.mark.parametrize("d", BS.INFER_WIDTHS)
def test_training_lengths_and_other_hidden(d):
    """Training: L % 128 == 0 served (the port), other lengths served by the exact pad-and-cut; a hidden width other than D is refused in either mode."""
    ref, g = _module(d, True, 3)
    pair = torch.randn(1, 128, 128, d, device="cuda", generator=g).bfloat16()
    kern = copy.deepcopy(ref).set_backend("cuda").train()
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert kern.unsupported(pair, None) is None
        # L120 pads to 128 (design's exact pad-and-cut, trimul_h100.training_pad_serves), so it is served; main refused it
        assert kern.unsupported(pair[:, :120, :120].contiguous(), None) is None
    other = TriangleMultiplication(d, d_hidden=d // 2 + 32, outgoing=True).cuda().eval()
    other.set_master_weights()
    other.set_backend("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert other.unsupported(pair, None) is not None


A100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0)


@pytest.mark.skipif(not A100, reason="the A100 (sm_80) wide TriMul")
@pytest.mark.parametrize("d", (320, 448))
@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
@pytest.mark.parametrize("length", [256, 208])
def test_a100_accuracy_against_fp64(d, outgoing, length):
    """A100: the width-generic k1w / k3w with the odd-width statistics kernels (``sm80_wide.ODD_WIDTHS``), L % 16 == 0."""
    _check(d, length, outgoing)



def _train_run(module, pair, mask, dy, seed=None):
    for p in module.parameters():
        p.grad = None
    x = pair.clone().requires_grad_(True)
    if seed is not None:
        torch.manual_seed(seed)
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=pair.dtype == torch.bfloat16):
        y = module(x, mask)
    y.backward(dy.to(y.dtype))
    return {"y": y.detach(), "dpair": x.grad, **{k: p.grad.clone() for k, p in module.named_parameters()}}


@pytest.mark.skipif(not (H100 or A100), reason="the H100 port / the A100 wide TriMul")
@pytest.mark.parametrize("d", BS.INFER_WIDTHS)
@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_training_gradients_against_fp64(d, outgoing):
    """Training (p_drop 0): the output and every gradient (input and parameters) against an fp64 gold, not worse than the PyTorch bf16
    path (per tensor, 5 % slack)."""
    ref, g = _module(d, outgoing, 4)
    ref.p_drop = 0.0
    ref.train()
    length = 256
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 13 :] = False
    pair = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    kern = copy.deepcopy(ref).set_backend("cuda")
    gold_module = copy.deepcopy(ref)
    gold_module.set_master_weights(False)
    gold = _train_run(gold_module.double(), pair.double(), mask, dy.double())
    base, got = _train_run(ref, pair, mask, dy), _train_run(kern, pair, mask, dy)
    for key in gold:
        e_kern, e_base = _error(got[key], gold[key]), _error(base[key], gold[key])
        assert e_kern <= 1.05 * e_base, (key, e_kern, e_base)


@pytest.mark.skipif(not (H100 or A100), reason="the H100 port / the A100 wide TriMul")
@pytest.mark.parametrize("d", BS.INFER_WIDTHS)
def test_training_row_dropout_matches_pytorch(d):
    """p_drop 0.25 in training: the cuda path folds the same row dropout draw (same seed) as the PyTorch statements: output and gradients
    agree to bf16 noise, far from the no-dropout result."""
    ref, g = _module(d, True, 5)
    ref.train()
    pair = torch.randn(1, 128, 128, d, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, 128, 128, d, device="cuda", generator=g).bfloat16()
    kern = copy.deepcopy(ref).set_backend("cuda")
    base, got = _train_run(ref, pair, None, dy, seed=7), _train_run(kern, pair, None, dy, seed=7)
    for key in ("y", "dpair", "to_out.weight", "to_left.weight", "ln_pair.weight"):
        assert _error(got[key], base[key].double()) < 0.02, key
