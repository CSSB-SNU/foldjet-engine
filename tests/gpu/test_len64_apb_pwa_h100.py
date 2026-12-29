"""AttentionPairBias and MSAPairWeightedAveraging at the odd 64-multiples (64, 192, 320, 448, ...) on H100.

The cuda backend serves the odd lengths natively in inference (no padding to the next multiple of 128, no refusal); its output matches the
module's pytorch backend to the bf16 rounding floor. Training takes 128-token buckets: a training call at an odd length is refused.
"""

from __future__ import annotations

import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.attention import AttentionPairBias
from foldjet_engine.modules.msa import MSAPairWeightedAveraging

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")


def _built(module: torch.nn.Module) -> typing.Any:
    module = module.cuda().float()
    C.randomize(module, torch.Generator(device="cuda").manual_seed(0))
    built: typing.Any = C.cast(module, "master")
    return built


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12))


def _run(m, inp: dict, backend: str, train: bool):
    m.set_backend(backend)
    m.train(train)
    inp = {k: (v.detach().clone().requires_grad_(train and v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inp.items()}
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
        if backend == "cuda":
            assert m.unsupported(**inp) is None
        out = m(**inp)
    if not train:
        return out, []
    out.float().square().sum().backward()
    grads = [v.grad for v in inp.values() if torch.is_tensor(v) and v.grad is not None]
    grads += [p.grad for p in m.parameters() if p.grad is not None]
    m.zero_grad(set_to_none=True)
    return out, grads


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448])
@pytest.mark.parametrize("train", [False])  # inference only: training takes 128-token buckets
@pytest.mark.parametrize("d_pair,heads", [(128, 16), (128, 12), (256, 16)])
def test_apb_odd_64_matches_pytorch(length: int, train: bool, d_pair: int, heads: int) -> None:
    m = _built(AttentionPairBias(d_single=384, d_pair=d_pair, n_head=heads))
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = m.make_inputs(length=length, samples=1, depth=None, dtype=torch.bfloat16, device="cuda", generator=g)
    inp["mask"] = (torch.arange(length, device="cuda") < length - 5)[None]
    a, ga = _run(m, inp, "cuda", train)
    b, gb = _run(m, inp, "pytorch", train)
    assert torch.isfinite(a.float()).all() and _rel(a, b) < 0.02
    assert len(ga) == len(gb) and all(_rel(x, y) < 0.08 for x, y in zip(ga, gb, strict=True))


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448])
@pytest.mark.parametrize("train", [False])  # inference only: training takes 128-token buckets
@pytest.mark.parametrize("d_msa,d_pair,d_hidden", [(64, 128, 32), (64, 256, 32), (128, 512, 8), (192, 448, 8)])
def test_pwa_odd_64_matches_pytorch(length: int, train: bool, d_msa: int, d_pair: int, d_hidden: int) -> None:
    m = _built(MSAPairWeightedAveraging(d_msa=d_msa, d_pair=d_pair, n_head=8, d_hidden=d_hidden, p_drop=0.0))
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = m.make_inputs(length=length, samples=1, depth=32, dtype=torch.bfloat16, device="cuda", generator=g)
    a, ga = _run(m, inp, "cuda", train)
    b, gb = _run(m, inp, "pytorch", train)
    assert torch.isfinite(a.float()).all() and _rel(a, b) < 0.02
    assert len(ga) == len(gb) and all(_rel(x, y) < 0.08 for x, y in zip(ga, gb, strict=True))


@needs_h100
@pytest.mark.parametrize("length", [320, 448])
@pytest.mark.parametrize("depth", [4, 260])
def test_pwa_fwd3_cluster2_is_bit_identical_at_odd_64(length: int, depth: int) -> None:
    """the cluster-multicast instantiation the odd 64-multiples run (two CTAs share the W chunk of one i-pair): same output and o"""
    from foldjet_engine.kernels.integrations import pwa_train as P

    assert P._fwd3_cs(length, depth) == 2 and P._fwd3_cs(256, depth) == 1 and P._fwd3_cs(192, depth) == 1
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*shape):
        return (torch.randn(*shape, device="cuda", generator=g) * 0.5).bfloat16()

    w16 = torch.softmax(torch.randn(8, length, length, device="cuda", generator=g), -1).bfloat16()
    v, y, wg, wo, m = r(8, length, depth * 32), r(depth, length, 64), r(256, 64), r(64, 256), r(depth, length, 64)
    dm = (torch.rand(length, 64, device="cuda", generator=g) > 0.2).bfloat16()
    f3 = P._k()["fwd3"]
    one = f3.pwa_fwd3(w16, v, y, wg, wo, m, True, 1, 3, 1, 0, dm, 1.25)
    two = f3.pwa_fwd3(w16, v, y, wg, wo, m, True, 1, 3, 2, 0, dm, 1.25)
    assert all(torch.equal(a, b) for a, b in zip(one, two, strict=True))


@needs_h100
@pytest.mark.parametrize("build,depth", [(lambda: AttentionPairBias(d_single=384, d_pair=128, n_head=16), None), (lambda: MSAPairWeightedAveraging(d_msa=64, d_pair=128, n_head=8, d_hidden=32, p_drop=0.0), 32)])
def test_training_at_odd_64_is_served_by_padding(build, depth) -> None:
    """Training at an odd multiple of 64 on the H100: main refused it (training buckets are 128 tokens); design pads it to the next multiple of
    128 inside the module (the pad and the cut are autograd ops; its own tests check the gradients), so the merged tree serves it."""
    m = _built(build()).set_backend("cuda").train()
    inp = m.make_inputs(length=192, samples=1, depth=depth, dtype=torch.bfloat16, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    inp = {k: (v.requires_grad_(v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inp.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        why = m.unsupported(**inp)
    assert why is None, why
