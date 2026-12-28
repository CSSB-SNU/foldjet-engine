"""The fused PairformerBlock boundary kernel (``kernels/pair_block/cuda/tail_transition_sm90.cu``): the ending-node TriangleAttention tail
and the pair Transition in one kernel, H100, bf16, d_pair 128.

Claims tested: (1) the fused call is TAKEN where ``pair_block_h100_sm90.refusal`` says so; (2) its output equals the unfused composition
(``tri_atten_ending`` then ``transition_pair``, each on its own cuda kernels) BIT FOR BIT, at L 128 .. 768, B 1 / 5, with a key mask, for
both bias orientations (the miniworld block, AF3's); (3) fp64 gold: its error is no worse than the unfused block's (they are equal);
(4) graph replay == eager; (5) a call that records autograd, or runs live dropout, or has L off the 64 grid is refused (the unfused path
serves it)."""

import pytest
import torch

from foldjet_engine.kernels.integrations import pair_block_h100_sm90 as fused
from foldjet_engine.measure import config as C
from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig
from foldjet_engine.modules.primitives import key_mask

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _block(model: str, seed: int = 0) -> PairformerBlock:
    torch.manual_seed(seed)
    m = PairformerBlock(PairformerConfig(model=model, p_drop=0.25)).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(seed))
    return C.cast(m, "master").set_backend("cuda").eval()  # pyright: ignore[reportReturnType]


def _inputs(b: int, length: int, masked: bool):
    g = torch.Generator(device="cuda").manual_seed(1)
    pair = torch.randn(b, length, length, 128, device="cuda", generator=g).to(torch.bfloat16)
    mask = key_mask(b, length, device="cuda") if masked else None
    return pair, mask


def _run(m, pair, mask, enabled: bool):
    old, fused.FUSE = fused.FUSE, "d" if enabled else ""
    try:
        with torch.no_grad():
            return m(pair, mask)
    finally:
        fused.FUSE = old


@torch.no_grad()
def _taken(m, pair, mask) -> bool:
    ending = m.tri_atten_ending
    return fused.refusal(ending, m.transition_pair, m.tri_atten_starting(pair, mask), mask) is None


@pytest.mark.parametrize("model", ["miniworld", "af3"])
@pytest.mark.parametrize(
    "b,length,masked",
    [
        (1, 128, False),
        (1, 128, True),
        (5, 128, True),
        (1, 192, True),
        (5, 320, False),
        (1, 256, True),
        (5, 256, False),
        (1, 384, True),
        (5, 384, True),
        (1, 512, True),
        (1, 640, False),
        (1, 768, True),
        (5, 512, True),
    ],
)
def test_bit_identical_to_the_unfused_composition(model, b, length, masked):
    m = _block(model)
    pair, mask = _inputs(b, length, masked)
    assert _taken(m, pair, mask), fused.refusal(m.tri_atten_ending, m.transition_pair, pair, mask)
    ref = _run(m, pair, mask, False)
    out = _run(m, pair, mask, True)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert torch.equal(out, ref), (
        f"max |diff| {(out.float() - ref.float()).abs().max().item():.3e}, {int((out != ref).sum())} elements differ"
    )


@pytest.mark.parametrize("model", ["miniworld", "af3"])
def test_fp64_gold_no_worse_than_the_unfused_block(model):
    m = _block(model)
    pair, mask = _inputs(1, 256, True)
    ref = PairformerBlock(m.config).cuda().double()
    ref.load_state_dict({k: v.double() for k, v in m.state_dict().items()})
    ref.set_backend("pytorch").eval()
    with torch.no_grad():
        gold = ref(pair.double(), mask)

    def err(x):
        return ((x.double() - gold).abs().max() / gold.abs().max()).item()

    e_fused, e_unfused = err(_run(m, pair, mask, True)), err(_run(m, pair, mask, False))
    assert e_fused <= max(e_unfused, 8e-3), (e_fused, e_unfused)


def test_graph_replay_equals_eager(monkeypatch):
    m = _block("af3")
    pair, mask = _inputs(1, 256, True)
    eager = _run(m, pair, mask, True)
    monkeypatch.setattr(fused, "FUSE", "d")
    with torch.no_grad():
        for _ in range(2):
            m(pair, mask)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = m(pair, mask)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@torch.no_grad()
def test_refusals():
    m = _block("miniworld")
    pair, mask = _inputs(1, 128, True)
    x = m.tri_atten_starting(pair, mask)
    assert fused.refusal(m.tri_atten_ending, m.transition_pair, x, mask) is None
    # autograd recording
    with torch.enable_grad():
        p = pair.clone().requires_grad_(True)
        assert "autograd" in fused.refusal(m.tri_atten_ending, m.transition_pair, p, mask)
    # live dropout
    m.train()
    assert fused.refusal(m.tri_atten_ending, m.transition_pair, x, mask) is not None
    m.eval()
    # a length off the 64 grid
    p160, m160 = _inputs(1, 160, True)
    assert fused.refusal(m.tri_atten_ending, m.transition_pair, p160, m160) is not None
    # a block with a pytorch child
    m.transition_pair.set_backend("pytorch")
    assert "cuda backend" in fused.refusal(m.tri_atten_ending, m.transition_pair, x, mask)


def test_the_fused_kernel_is_what_runs(monkeypatch):
    """Equality of two outputs proves nothing if both came from the unfused path: count the fused calls and look at the kernels launched."""
    m = _block("af3")
    pair, mask = _inputs(1, 128, True)
    calls = []
    real = fused.forward
    monkeypatch.setattr(fused, "forward", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    _run(m, pair, mask, False)
    assert not calls
    _run(m, pair, mask, True)
    assert len(calls) == 1
    from torch.profiler import ProfilerActivity, profile

    counts = {}
    for en in (False, True):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _run(m, pair, mask, en)
            torch.cuda.synchronize()
        counts[en] = {e.key: e.count for e in prof.key_averages()}

    def n(en: bool, part: str) -> int:
        return sum(c for k, c in counts[en].items() if part in k)

    assert n(True, "tail_transition_sm90") == 1 and n(False, "tail_transition_sm90") == 0
    # the fused call replaces the ending node's tail kernel (the starting node keeps its own) and the Transition kernel
    assert n(False, "tri_tail_sm90") == 2 and n(True, "tri_tail_sm90") == 1
    assert n(False, "transition_fwd_fused") == 1 and n(True, "transition_fwd_fused") == 0
