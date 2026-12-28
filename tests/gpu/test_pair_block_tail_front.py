"""The fused PairformerBlock boundary ``C`` (``kernels/pair_block/cuda/tail_front_sm90.cu``): the starting-node TriangleAttention tail and the
ending node's front in one kernel, H100, bf16, d_pair 128, alone and together with ``D`` (ending tail + Transition).

Claims tested: (1) the fused call is taken where ``pair_block_h100_sm90`` says so and replaces the kernels it fuses; (2) its output equals the
unfused composition BIT FOR BIT at L 128 .. 1024 and the odd 64-multiples, B 1 / 5, with and without a key mask, for both bias
orientations and both kernel schedules; (3) repeated calls agree (no race between the staged stores and the prefetched loads); (4) fp64 gold:
no worse than the unfused block; (5) graph replay == eager; (6) autograd / dropout / another backend are refused."""

import pytest
import torch

from foldjet_engine.kernels.integrations import pair_block_h100_sm90 as fused
from foldjet_engine.kernels.pair_block import cuda as pbc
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
    return pair, key_mask(b, length, device="cuda") if masked else None


def _run(m, pair, mask, fuse: str):
    old, fused.FUSE = fused.FUSE, fuse
    try:
        with torch.no_grad():
            return m(pair, mask)
    finally:
        fused.FUSE = old


@pytest.mark.parametrize("model", ["miniworld", "af3"])
@pytest.mark.parametrize(
    "b,length,masked",
    [
        (1, 128, True),
        (5, 128, False),
        (1, 192, True),
        (5, 192, False),
        (1, 256, True),
        (1, 320, False),
        (5, 320, True),
        (1, 384, True),
        (5, 384, False),
        (1, 512, True),
        (1, 768, False),
        (1, 1024, True),
        (1, 1088, True),
    ],
)
def test_bit_identical_to_the_unfused_composition(model, b, length, masked):
    m = _block(model)
    pair, mask = _inputs(b, length, masked)
    with torch.no_grad():
        assert fused.tail_front_refusal(m.tri_atten_starting, m.tri_atten_ending, pair, mask) is None
    ref = _run(m, pair, mask, "")
    for prefetch in (True, False):
        old, pbc.PREFETCH = pbc.PREFETCH, prefetch
        try:
            for fuse in ("C", "CD", "CD"):
                out = _run(m, pair, mask, fuse)
                assert out.dtype == ref.dtype and out.shape == ref.shape
                n = int((out != ref).sum())
                assert torch.equal(out, ref), (
                    f"{fuse} prefetch {prefetch}: {n} elements differ, max {(out.float() - ref.float()).abs().max().item():.3e}"
                )
        finally:
            pbc.PREFETCH = old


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

    e_fused, e_unfused = err(_run(m, pair, mask, "CD")), err(_run(m, pair, mask, ""))
    assert e_fused <= e_unfused, (e_fused, e_unfused)


@pytest.mark.parametrize("length", [256, 320])
def test_graph_replay_equals_eager(length):
    m = _block("af3")
    pair, mask = _inputs(1, length, True)
    eager = _run(m, pair, mask, "CD")
    old, fused.FUSE = fused.FUSE, "CD"
    try:
        with torch.no_grad():
            for _ in range(2):
                m(pair, mask)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = m(pair, mask)
    finally:
        fused.FUSE = old
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)


def test_the_input_pair_is_not_written():
    m = _block("af3")
    pair, mask = _inputs(1, 256, True)
    keep = pair.clone()
    _run(m, pair, mask, "CD")
    assert torch.equal(pair, keep)


@torch.no_grad()
def test_refusals():
    m = _block("miniworld")
    pair, mask = _inputs(1, 128, True)
    s, e = m.tri_atten_starting, m.tri_atten_ending
    assert fused.tail_front_refusal(s, e, pair, mask) is None
    with torch.enable_grad():
        assert "autograd" in fused.tail_front_refusal(s, e, pair.clone().requires_grad_(True), mask)
    m.train()
    assert "dropout" in fused.tail_front_refusal(s, e, pair, mask)
    m.eval()
    s.set_backend("pytorch")
    assert "cuda backend" in fused.tail_front_refusal(s, e, pair, mask)


@pytest.mark.parametrize("model", ["miniworld", "af3"])
def test_the_fused_kernel_is_what_runs(model):
    from torch.profiler import ProfilerActivity, profile

    m = _block(model)
    pair, mask = _inputs(1, 256, True)
    counts = {}
    for fuse in ("", "CD"):
        _run(m, pair, mask, fuse)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _run(m, pair, mask, fuse)
            torch.cuda.synchronize()
        counts[fuse] = {e.key: e.count for e in prof.key_averages()}

    def n(fuse: str, part: str) -> int:
        return sum(c for k, c in counts[fuse].items() if part in k)

    assert n("", "tri_tail_sm90") == 2 and n("", "tri_front_sm90") == 2 and n("", "tail_front_sm90") == 0
    assert n("CD", "tail_front_sm90") == 1 and n("CD", "tail_transition_sm90") == 1
    assert n("CD", "tri_tail_sm90") == 0 and n("CD", "tri_front_sm90") == 1
