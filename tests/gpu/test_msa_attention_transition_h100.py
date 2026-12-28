"""``modules.msa_attention_transition`` on the H100: the averaging's gated output projection and the MSA Transition behind it as one kernel
(``kernels/pair_weighted_averaging/cuda/out_transition_sm90.cu``).

Claims tested: (1) as close to the fp64 reference as the two modules, at padded lengths, depth tails and with a key mask; (2) repeated calls agree;
(3) graph replay is the eager result, also after the inputs changed in place; (4) a call it does not serve is the two modules, bit for bit."""

import copy

import pytest
import torch

from foldjet_engine.kernels.integrations import msa_attention_transition_h100 as fused
from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed
from foldjet_engine.modules import MSAPairWeightedAveraging, Transition, msa_attention_transition
from foldjet_engine.modules.primitives import key_mask

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _case(length: int, depth: int, masked: bool, d_hidden: int = 8, scale: float = 1.0):
    g = torch.Generator(device="cuda").manual_seed(length + depth)
    pwa, tr = MSAPairWeightedAveraging(64, 128, 8, d_hidden).cuda().eval(), Transition(64, 4).cuda().eval()
    C.randomize(pwa, g)
    C.randomize(tr, g)
    msa = (torch.randn(1, depth, length, 64, device="cuda", generator=g) * scale).bfloat16()
    pair = torch.randn(1, length, length, 128, device="cuda", generator=g).bfloat16()
    return pwa, tr, msa, pair, key_mask(1, length, device="cuda") if masked else None


def _cuda(*modules):
    for m in modules:
        m.set_backend("cuda")


def _run(fn, *args):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args[2].dtype != torch.float64):
        return fn(*args)


def _split(pwa, tr, msa, pair, mask):
    return tr(pwa(msa, pair, mask))


@pytest.mark.parametrize(
    "length,depth,masked,scale",
    [
        (64, 64, False, 1.0),
        (128, 1, True, 1.0),
        (200, 100, True, 1.0),
        (256, 512, True, 30.0),
        (384, 300, False, 1.0),
        (512, 1024, True, 1.0),
    ],
)
def test_accuracy(length, depth, masked, scale) -> None:
    pwa, tr, msa, pair, mask = _case(length, depth, masked, scale=scale)
    gold = _run(_split, copy.deepcopy(pwa).double(), copy.deepcopy(tr).double(), msa.double(), pair.double(), mask)
    _cuda(pwa, tr)
    with torch.no_grad():
        assert fused.refusal(pwa, tr, msa, pair, mask) is None
    a, b = _run(_split, pwa, tr, msa, pair, mask), _run(msa_attention_transition, pwa, tr, msa, pair, mask)
    assert b.shape == msa.shape and b.dtype == torch.bfloat16 and torch.isfinite(b).all()
    ea, eb = (a.double() - gold).abs(), (b.double() - gold).abs()
    print(f"L{length} S{depth}: rms {ea.pow(2).mean().sqrt():.5e} -> {eb.pow(2).mean().sqrt():.5e}, max {ea.max():.4e} -> {eb.max():.4e}")
    assert float(eb.pow(2).mean()) <= 1.01 * float(ea.pow(2).mean())
    assert float(eb.max()) <= 1.1 * float(ea.max())
    for _ in range(3):
        assert torch.equal(_run(msa_attention_transition, pwa, tr, msa, pair, mask), b)


@pytest.mark.parametrize("length,depth", [(256, 512), (512, 200)])
def test_graph_replay(length, depth) -> None:
    pwa, tr, msa, pair, mask = _case(length, depth, True)
    _cuda(pwa, tr)
    other = msa.flip(1) * 0.5
    args = (pwa, tr, msa, pair, mask)
    eager = _run(msa_attention_transition, *args).clone()
    eager2 = _run(msa_attention_transition, pwa, tr, other, pair, mask).clone()
    out: dict = {}

    def step():
        out["m"] = _run(msa_attention_transition, *args)

    step()
    graph = speed._capture(step, torch.cuda.Stream())
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out["m"], eager)
    msa.copy_(other)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out["m"], eager2)


def test_unserved_calls_are_the_two_modules() -> None:
    pwa, tr, msa, pair, mask = _case(128, 128, True, d_hidden=32)
    _cuda(pwa, tr)
    with torch.no_grad():
        assert fused.refusal(pwa, tr, msa, pair, mask)
    assert torch.equal(_run(msa_attention_transition, pwa, tr, msa, pair, mask), _run(_split, pwa, tr, msa, pair, mask))
    pwa, tr, msa, pair, mask = _case(128, 128, True)
    _cuda(pwa, tr)
    assert "autograd" in fused.refusal(pwa, tr, msa, pair, mask)
    pwa.eval(), tr.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        msa_attention_transition(pwa, tr, msa, pair, mask).float().sum().backward()
    assert pwa.to_value.weight.grad is not None and tr.squeeze.weight.grad is not None
    tr.set_backend("pytorch")
    with torch.no_grad():
        assert fused.refusal(pwa, tr, msa, pair, mask)
