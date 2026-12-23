"""TriMul inference at the odd 64-multiple token lengths (64, 192, 320, 448, 576, 704 ...): the H100 CUDA path serves every width (one
direction, both directions, B samples) without padding to the next 128. Training takes 128-token buckets and refuses these lengths.

Accuracy is the engine's own measure (``measure.accuracy``: every output against the fp64 gold, the light against the PyTorch backend's
error)."""
import copy
import dataclasses

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure import accuracy as A
from foldjet_engine.measure import config as C
from foldjet_engine.modules import BidirectionalTriangleMultiplication, TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul paths")

_CFG = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})


def _case(module, mode, length, **kwargs):
    for case in C.cases(_CFG):
        if (
            case.module == module
            and case.mode == mode
            and case.kwargs.get("d_hidden") == kwargs.get("d_hidden")  # d_pair=64 has a hidden-64 row and the protenix hidden-128 row
            and all(case.kwargs.get(k) == v for k, v in kwargs.items())
        ):
            return dataclasses.replace(case, length=length)
    raise LookupError((module, mode, kwargs))


def _lights(case):
    recs = A.measure_case(case, _CFG, device=torch.device("cuda"))
    cuda = [r for r in recs if r["backend"] == "cuda"]
    assert cuda and cuda[0]["status"] == "measured", cuda
    return cuda[0]


_CELLS = [
    ("TriangleMultiplication", {"d_pair": 64, "outgoing": True}),
    ("TriangleMultiplication", {"d_pair": 64, "d_hidden": 128, "outgoing": False}),
    ("TriangleMultiplication", {"d_pair": 128, "outgoing": False}),
    ("TriangleMultiplication", {"d_pair": 256, "outgoing": True}),
    ("TriangleMultiplication", {"d_pair": 320, "outgoing": False}),
    ("TriangleMultiplication", {"d_pair": 384, "outgoing": False}),
    ("TriangleMultiplication", {"d_pair": 448, "outgoing": True}),
    ("TriangleMultiplication", {"d_pair": 512, "outgoing": False}),
    ("TriangleMultiplicationRF3", {"d_pair": 64, "outgoing": True}),
    ("TriangleMultiplicationRF3", {"d_pair": 128, "outgoing": False}),
    ("BidirectionalTriangleMultiplication", {"d_pair": 64}),
    ("BidirectionalTriangleMultiplication", {"d_pair": 128}),
    ("BidirectionalTriangleMultiplication", {"d_pair": 256}),
    ("BidirectionalTriangleMultiplication", {"d_pair": 384}),
    ("BidirectionalTriangleMultiplication", {"d_pair": 512}),
]
# the whole matrix at L192 (a 64-token chunk row and a half 128 tile), and the ends of the ladder (64, 576, 704) at a spread of widths
_ENDS = [(64, 0), (64, 3), (64, 8), (64, 11), (64, 14), (576, 2), (576, 5), (576, 13), (704, 1), (704, 10)]
_CASES = [(m, k, 192) for m, k in _CELLS] + [(*_CELLS[i], n) for n, i in _ENDS]


@needs_h100
@pytest.mark.parametrize("module,kwargs,length", _CASES, ids=lambda v: v if isinstance(v, (str, int)) else ",".join(f"{k}={x}" for k, x in v.items()))
def test_served_and_accurate_against_fp64(module, kwargs, length):
    try:
        case = _case(module, "eval", length, **kwargs)
    except LookupError:
        pytest.skip("no requirement row for this cell")
    rec = _lights(case)
    assert rec["light"] in ("GREEN", "YELLOW"), rec


def _module(d, bidirectional, outgoing, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    cls = BidirectionalTriangleMultiplication if bidirectional else TriangleMultiplication
    ref = (cls(d, p_drop=0.25) if bidirectional else cls(d, outgoing=outgoing, p_drop=0.25)).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    return ref, g


@needs_h100
@pytest.mark.parametrize("length", [192, 320])
@pytest.mark.parametrize("d,bidirectional", [(64, True), (128, False), (256, True), (384, False), (512, False)])
def test_inference_batched_samples_equal_one_sample_calls(d, bidirectional, length):
    """B samples in one launch give each sample's one-sample result, without a pad to the next 128."""
    ref, g = _module(d, bidirectional, True, 1)
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(2, length, length, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(2, length, dtype=torch.bool, device="cuda")
    mask[:, length - 11 :] = False
    mask[:, 3] = False
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert kern.unsupported(pair, mask) is None
        y = kern(pair, mask)
        for b in range(2):
            one = kern(pair[b : b + 1].contiguous(), mask[b : b + 1])
            assert (one.float() - y[b : b + 1].float()).abs().max().item() <= 2**-6 * one.float().abs().max().item()


@needs_h100
def test_length_granules_64_for_inference_128_for_training():
    assert trimul_h100.LENGTH_GRANULE == 64
    for n in (64, 192, 320, 448, 576, 704):
        assert trimul_h100._inference_length(n) and not trimul_h100._training_length(n)
    assert not trimul_h100._inference_length(100) and trimul_h100._training_length(256)
