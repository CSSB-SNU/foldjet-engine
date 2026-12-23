"""A CUDA-graph capture outside ``static_weights()`` reads the weights as they are at replay time: capture after an eager warm-up, update the
weights in place, replay, and compare with the eager call on the updated weights. Covers the weight packs of the H100 AttentionPairBias
inference, the folded K3 weights of the H100 TriangleMultiplication port and the cast weights of the A100 8 x 8 pair-weighted averaging
(its pack function is plain torch, so it runs here too)."""

from __future__ import annotations

import typing

import pytest
import torch

from foldjet_engine.capture import clear_weight_caches
from foldjet_engine.measure import config as C
from foldjet_engine.modules import AttentionPairBias, TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _replays_live(call, params) -> None:
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    first = call().clone()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                out = call()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, first), "replay before any update"
            for factor in (1.25, 1.125):
                for p in params:
                    p.mul_(factor)
                graph.replay()
                torch.cuda.synchronize()
                got = out.clone()
                ref = call()
                torch.cuda.synchronize()
                assert not torch.equal(ref, first), "the update must change the eager output"
                assert torch.equal(got, ref), (factor, float((got.float() - ref.float()).abs().max()))
    finally:
        del graph
        clear_weight_caches()


def _module(build, dtype: str):
    torch.manual_seed(0)
    m = build().cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    out: typing.Any = C.cast(m, dtype)
    return out.eval().requires_grad_(False).set_backend("cuda")


@pytest.mark.skipif(not _H100, reason="H100 (sm_90)")
@pytest.mark.parametrize("length", [128, 192])
@pytest.mark.parametrize("dtype,act", [("bfloat16", torch.bfloat16), ("master", torch.bfloat16), ("float32", torch.float32)])
def test_attention_pair_bias(monkeypatch, dtype: str, act: torch.dtype, length: int) -> None:
    from foldjet_engine.kernels.integrations import attention_pair_bias_b200 as A

    name = "_inference32_packs" if dtype == "float32" else "_inference_packs"
    calls, real = [], getattr(A, name)

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(A, name, spy)
    m = _module(lambda: AttentionPairBias(384, 128, 16), dtype)
    inp = m.make_inputs(length=length, samples=1, depth=None, dtype=act, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        assert m.unsupported(**inp) is None, m.unsupported(**inp)
        m(**inp)
    assert calls, f"the call is not served through {name}"
    _replays_live(lambda: m(**inp), list(m.parameters()))


@pytest.mark.skipif(not _H100, reason="H100 (sm_90)")
@pytest.mark.parametrize(("d", "length"), [(256, 192), (384, 256)])
def test_triangle_multiplication_folded_weights(monkeypatch, d: int, length: int) -> None:
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as T

    calls, real = [], T._folded

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(T, "_folded", spy)
    m = _module(lambda: TriangleMultiplication(d), "bfloat16")
    inp = m.make_inputs(length=length, samples=1, depth=None, dtype=torch.bfloat16, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    with torch.no_grad():
        assert m.unsupported(**inp) is None, m.unsupported(**inp)
        m(**inp)
    assert calls, "the call is not served through _folded"
    # the output projection and its gate: bf16 parameters that the fold reads as they are (no cast cache between them and the fold)
    _replays_live(lambda: m(**inp), [m.to_out.weight, m.to_gate.weight])


@pytest.mark.skipif(not _H100, reason="H100 (sm_90) CI card; the function under test is plain torch")
@pytest.mark.parametrize("which", range(7))
def test_pwa_extra_sm80_weights(which: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_extra_sm80 as P

    g = torch.Generator(device="cuda").manual_seed(0)
    shapes = [(128,), (128,), (64, 128), (64, 128), (512,), (512,), (8, 512), (128, 64)]
    leaves = [torch.rand(s, device="cuda", generator=g) + 0.5 for s in shapes]
    slot = [0, 1, 2, 3, 4, 6, 7]  # output slot 5 is the zero bias of ln_pair
    _replays_live(lambda: P._weights(leaves)[slot[which]].clone(), [leaves[[0, 1, 2, 3, 4, 6, 7][which]]])
