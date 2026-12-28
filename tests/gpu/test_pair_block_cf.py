"""The PairformerBlock boundary kernels with colabfold-cuda's device code (``kernels/pair_block/cuda/*_cf.cu``), H100, bf16, d_pair 128:
``B`` incoming triangle multiplication's tail + starting node's front, ``C`` starting tail + ending front, ``D`` ending tail + Transition.

Claims tested: (1) with C + D and with all three, the block's error against fp64 is no larger than the unfused block's (rms and
max), at B 1 / 5 / 3, even and odd multiples of 64, with and without a key mask, for both bias orientations; (2) repeated calls agree and
the programmatic dependent launch does not change a bit; (3) graph replay == eager, also after the captured input was overwritten and after a
parameter was written; (4) the input pair is not written; (5) the fused kernels are what runs; (6) what is not served is refused."""

import pytest
import torch

from foldjet_engine.kernels.integrations import pair_block_h100_sm90 as fused
from foldjet_engine.kernels.pair_block import cuda as pbc
from foldjet_engine.measure import config as C
from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig
from foldjet_engine.modules.primitives import key_mask

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _block(model: str) -> PairformerBlock:
    torch.manual_seed(0)
    m = PairformerBlock(PairformerConfig(model=model, p_drop=0.25)).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    return C.cast(m, "master").set_backend("cuda").eval()  # pyright: ignore[reportReturnType]


def _pair(b: int, length: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(b, length, length, 128, device="cuda", generator=g).to(torch.bfloat16)


@pytest.fixture
def run(monkeypatch):
    def call(m, pair, mask, fuse: str):
        monkeypatch.setattr(fused, "FUSE", fuse)
        with torch.no_grad():
            return m(pair, mask)

    return call


def _refusals(m, pair, mask):
    s, e = m.tri_atten_starting, m.tri_atten_ending
    return (
        fused.trimul_front_refusal(m.tri_multi_incoming, s, pair, mask),
        fused.tail_front_refusal(s, e, pair, mask),
        fused.refusal(e, m.transition_pair, pair, mask),
    )


@pytest.mark.parametrize("model", ["miniworld", "af3"])
@pytest.mark.parametrize(
    "b,length,masked", [(5, 128, False), (1, 192, True), (3, 192, True), (1, 256, True), (1, 320, False), (2, 256, True)]
)
def test_fp64_error_no_larger_than_the_unfused_block(run, monkeypatch, model, b, length, masked):
    """rms: every input. Maximum: one element's bf16 rounding, which moves either way by 10 % from input to input, so its mean over the inputs
    (within 5 %)."""
    m = _block(model)
    mask = key_mask(b, length, device="cuda") if masked else None
    ref = PairformerBlock(m.config).cuda().double()
    ref.load_state_dict({k: v.double() for k, v in m.state_dict().items()})
    ref.set_backend("pytorch").eval()
    fuses, worst = ("", "CD", "BCD"), {}
    for seed in range(8):
        pair = _pair(b, length, seed)
        with torch.no_grad():
            assert _refusals(m, pair, mask) == (None, None, None)
            gold = ref(pair.double(), mask)
        rms = {}
        for fuse in fuses:
            d = run(m, pair, mask, fuse).double() - gold
            rms[fuse] = (d.pow(2).mean() / gold.pow(2).mean()).sqrt().item()
            worst.setdefault(fuse, []).append((d.abs().max() / gold.abs().max()).item())
        assert max(rms["CD"], rms["BCD"]) <= rms[""], (seed, rms)
    mean = {fuse: sum(v) / len(v) for fuse, v in worst.items()}
    assert max(mean["CD"], mean["BCD"]) <= 1.05 * mean[""], mean

    keep = pair.clone()
    for fuse in ("C", "D", "BCD"):
        out = run(m, pair, mask, fuse)
        assert torch.equal(out, run(m, pair, mask, fuse)), f"{fuse}: repeated calls differ"
        with monkeypatch.context() as mp:
            mp.setattr(pbc, "PDL", False)
            assert torch.equal(out, run(m, pair, mask, fuse)), f"{fuse}: PDL changes the output"
    assert torch.equal(pair, keep), "the input pair was written"


@pytest.mark.parametrize("length", [256, 320])
def test_graph_replay_follows_the_input_and_the_parameters(run, length):
    m = _block("af3")
    pair, other, mask = _pair(1, length), 2 * _pair(1, length, 7) + 1, key_mask(1, length, device="cuda")
    first, second = run(m, pair, mask, "BCD"), run(m, other, mask, "BCD")
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        out = m(pair, mask)
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, first)
    pair.copy_(other)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, second)
    # the folded weights follow a parameter write in the next eager call
    with torch.no_grad():
        for p in (m.tri_multi_incoming.to_out.weight, m.tri_atten_starting.ln_pair.weight, m.transition_pair.expand_a.weight):
            p.mul_(1.5)
    assert torch.equal(run(m, pair, mask, "BCD"), run(_copy(m), pair, mask, "BCD"))
    assert not torch.equal(run(m, pair, mask, "BCD"), second)


def _copy(m):
    import copy

    return copy.deepcopy(m)


def test_the_fused_kernels_are_what_runs(run):
    from torch.profiler import ProfilerActivity, profile

    m = _block("af3")
    pair, mask = _pair(1, 256), key_mask(1, 256, device="cuda")
    run(m, pair, mask, "BCD")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(m, pair, mask, "BCD")
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() for _ in range(e.count)]
    for part, count in (
        ("trimul_tail_front_sm90_cf", 1),
        ("tail_transition_sm90_cf", 1),
        ("tail_front_sm90_cf", 2),
        ("tri_tail", 0),
        ("tri_front", 0),
    ):
        assert sum(part in n for n in names) == count, (part, names)


@torch.no_grad()
def test_refusals():
    m = _block("miniworld")
    pair, mask = _pair(1, 256), key_mask(1, 256, device="cuda")
    incoming, starting = m.tri_multi_incoming, m.tri_atten_starting
    assert fused.trimul_front_refusal(incoming, starting, pair, mask) is None
    assert "incoming" in fused.trimul_front_refusal(m.tri_multi_outgoing, starting, pair, mask)
    assert fused.trimul_front_refusal(incoming, starting, pair[:, :224, :224], mask[:, :224]) is not None
    with torch.enable_grad():
        assert "autograd" in fused.trimul_front_refusal(incoming, starting, pair.clone().requires_grad_(True), mask)
    m.train()
    assert "dropout" in fused.trimul_front_refusal(incoming, starting, pair, mask)
    m.eval()
    incoming.set_backend("pytorch")
    assert "cuda backend" in fused.trimul_front_refusal(incoming, starting, pair, mask)
