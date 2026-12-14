"""TokenDiTProtenix on the H100 fused inference block at the widths of ``conditioned_transition/cuda/token_dit_wide.cu``: cond 512
(OpenDDE-v2) and pair 448 (Mol-1). The cuda backend serves them (no refusal), against the float64 pytorch gold within the family's bounds,
a captured call replays the eager bits, and FoldJet's TokenDiTStack call pattern (shared conditioning, one pair object, key mask, OpenDDE's
extra pair bias) stays on the fused block."""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) fused token DiT"
)

SHAPES = {
    "opendde_v2": dict(d_single=768, d_cond=512, d_pair=256, n_head=16, n=2),
    "mol1": dict(d_single=768, d_cond=384, d_pair=448, n_head=16, n=2),
}
#: max |x - gold| / max |gold| bounds: master (bf16) as the bf16 standard, float32 the TF32 core's (the neighbouring rows measure ~4e-4)
BOUND = {"master": 8e-3, "float32": 2e-3}


def _err(x, gold):
    return ((x.double() - gold).abs().max() / gold.abs().max()).item()


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("stream,samples", [("token_single", 1), ("token_single", 5), ("token_single_shared_cond", 5)])
@pytest.mark.parametrize("dtype", ["float32", "master"])
def test_wide_widths_served_accurate_and_graph_exact(shape, stream, samples, dtype):
    from foldjet_engine.measure import config as C

    case = C.Case(
        row=0, module="TokenDiTProtenix", model="", stream=stream, kwargs=SHAPES[shape], length=256, depth=None, samples=samples,
        dtype=dtype, mode="eval", seed=0,
    )
    m = C.build(case, device="cuda")
    x = C.inputs(case, m, device="cuda")
    bf16 = C.autocast(case) is not None
    gold_m = copy.deepcopy(m).double().set_backend("pytorch")
    with torch.no_grad():
        gold = gold_m(**{k: (v.double() if v.is_floating_point() else v) for k, v in x.items()})
        m.set_backend("cuda")
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            assert m.unsupported(**x) is None
            eager = m(**x).clone()
            assert _err(eager, gold) <= BOUND[dtype]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                m(**x)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = m(**x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(y, eager)


@pytest.mark.parametrize("shape,key,extra", [("opendde_v2", "opendde", True), ("mol1", "protenix_v2", False)])
def test_foldjet_stack_pattern_stays_fused(shape, key, extra, monkeypatch):
    from foldjet_engine.kernels.conditioned_transition import cuda as ct
    from foldjet_engine.measure import config as C
    from foldjet_engine.modules.token_dit import TokenDiT

    kw, S, L = SHAPES[shape], 5, 256
    g = torch.Generator(device="cuda").manual_seed(0)
    blocks = []
    for _ in range(2):
        b = TokenDiT(key, kw["d_single"], kw["d_cond"], kw["d_pair"], kw["n_head"], kw["n"]).cuda().eval()
        C.randomize(b, g)
        blocks.append(b)
    act = torch.randn(S, L, 768, device="cuda", generator=g).bfloat16()
    sc = torch.randn(L, kw["d_cond"], device="cuda", generator=g).bfloat16()
    pair = torch.randn(1, L, L, kw["d_pair"], device="cuda", generator=g).bfloat16()
    km = torch.ones(1, L, dtype=torch.bool, device="cuda")
    km[:, L - 19 :] = False
    eb = {"extra_pair_bias": torch.randn(L, L, device="cuda", generator=g) * 0.5} if extra else {}
    calls = []
    orig = ct.token_inference
    monkeypatch.setattr(ct, "token_inference", lambda *a, **k: calls.append(1) or orig(*a, **k))

    def step(backend):
        x, cond = act[:, None], sc.expand(S, L, kw["d_cond"])[:, None]  # TokenDiTStack: cond broadcast over S (stride 0)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for b in blocks:
                b.set_backend(backend)
                if backend == "cuda":
                    assert b.unsupported(x, cond, pair, km, **eb) is None
                x = b(x, cond, pair, km, **eb)
        return x[:, 0].float()

    ref, out = step("pytorch"), step("cuda")
    assert len(calls) == 2  # every block on the fused H100 block
    assert ((out - ref).abs().max() / ref.abs().max()).item() < 3e-2
