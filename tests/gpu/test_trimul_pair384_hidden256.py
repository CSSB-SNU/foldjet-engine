"""TriMul at pair 384 / hidden 256 (RFD4-Proteina): served by the portable Triton path and, on an RTX 5090, by the wide CUDA kernels; the
output and every gradient against an fp64 gold are not worse than the PyTorch bf16 path (median over seeds, per tensor). The gates admit
exactly this shape: its neighbours keep their previous answer."""

import copy
import statistics

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import sm80_wide
from foldjet_engine.kernels.trimul_inproj.triton.contract import hidden_refusal
from foldjet_engine.measure import config as C
from foldjet_engine.modules import TriangleMultiplication

pytestmark = pytest.mark.gpu

CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else None


def test_triton_gate_admits_only_the_one_shape_outside_the_box() -> None:
    assert hidden_refusal(384, 256) is None
    for d_pair, d_hidden in ((384, 128), (384, 512), (512, 256), (320, 256), (384, 240)):
        assert hidden_refusal(d_pair, d_hidden) is not None
    assert hidden_refusal(256, 128) is None and hidden_refusal(384, 384) is None


def test_cuda_gate_admits_the_shape_on_sm120_only() -> None:
    shape, bf16 = (1, 256, 256, 384), torch.bfloat16
    assert sm80_wide.shape_ok(shape, bf16, 256, 256, sm120=True)
    assert not sm80_wide.shape_ok(shape, bf16, 256, 256)  # A100
    assert not sm80_wide.shape_ok(shape, torch.float32, 256, 256, sm120=True)
    assert not sm80_wide.shape_ok(shape, bf16, 128, 256, sm120=True)  # bidirectional, 128 a direction
    assert not sm80_wide.shape_ok(shape, bf16, 128, 128, sm120=True)


def _run(module, pair, mask, dy, train):
    for p in module.parameters():
        p.grad = None
    x = pair.clone().requires_grad_(train)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=pair.dtype == torch.bfloat16):
        y = module(x, mask)
    out = {"y": y.detach()}
    if train:
        y.backward(dy.to(y.dtype))
        out["dpair"] = x.grad
        out.update({k: p.grad.clone() for k, p in module.named_parameters()})
    return out


def _error(x, gold):
    return ((x.double() - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt().clamp_min(1e-300)).item()


@pytest.mark.skipif(CAPABILITY is None, reason="needs a GPU")
@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_accuracy_against_fp64(backend: str, outgoing: bool, train: bool) -> None:
    if backend == "cuda" and CAPABILITY != (12, 0):
        pytest.skip("the CUDA route of this shape in this file is the RTX 5090's")
    length, ratios = 208, {}
    for seed in range(3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        ref = TriangleMultiplication(384, d_hidden=256, outgoing=outgoing, p_drop=0.0).cuda().float()
        C.randomize(ref, g)
        ref.set_master_weights()
        ref.train(train)
        mask = (torch.arange(length, device="cuda") < length - 13)[None]
        pair = torch.randn(1, length, length, 384, device="cuda", generator=g).bfloat16()
        dy = torch.randn(1, length, length, 384, device="cuda", generator=g).bfloat16()
        kern = copy.deepcopy(ref).set_backend(backend)
        with torch.set_grad_enabled(train):
            assert kern.unsupported(pair, mask) is None
        gold_module = copy.deepcopy(ref)
        gold_module.set_master_weights(False)
        gold = _run(gold_module.double(), pair.double(), mask, dy.double(), train)
        base, got = _run(ref, pair, mask, dy, train), _run(kern, pair, mask, dy, train)
        assert got.keys() == gold.keys()
        for key in gold:
            ratios.setdefault(key, []).append(_error(got[key], gold[key]) / max(_error(base[key], gold[key]), 1e-30))
    worst = {key: statistics.median(v) for key, v in ratios.items()}
    assert max(worst.values()) < 1.1, worst
