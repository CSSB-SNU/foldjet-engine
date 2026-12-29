"""The four Boltz-2 step row ops (modules/boltz_step_rows.py): the H100 kernels equal the module's reference (fp32 maths, bf16 stores) to one
bf16 rounding, and the reference equals an fp64 statement of the release's torch glue (``index_add_`` mean, ``[:, tok]`` gather, LayerNorm +
Linear head); a captured CUDA graph replays to the eager result bitwise; the call outside the range is refused, not run."""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.modules.boltz_step_rows import (
    AtomEncoderIn,
    AtomGatherAdd,
    AtomPositionHead,
    AtomTokenPool,
    fold_position_head,
    token_segments,
)

pytestmark = [pytest.mark.gpu]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _rel(a, b):
    d = a.double() - b.double()
    return (d.pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt()).item(), (d.abs().max() / b.double().abs().max()).item()


@pytest.mark.skipif(not H100, reason="H100 (sm_90a) kernels")
@pytest.mark.parametrize(("length", "samples"), [(896, 1), (3584, 4), (1000 * 14 // 14 * 14, 3)])
def test_rows_match_reference_and_fp64(length: int, samples: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    for cls, bf16_out in ((AtomEncoderIn, True), (AtomTokenPool, True), (AtomGatherAdd, True), (AtomPositionHead, False)):
        ref, cu = cls(backend="pytorch"), cls(backend="cuda")
        inp = ref.make_inputs(length=length, samples=samples, depth=None, dtype=torch.float32, device="cuda", generator=g)
        assert cu.unsupported(**inp) is None
        want, got = ref(**inp), cu(**inp)
        assert got.dtype == (torch.bfloat16 if bf16_out else torch.float32)
        rms, mx = _rel(got, want)
        # one bf16 rounding of the stored result (fp32 sums in a different order can flip a last bit)
        assert rms < (3e-3 if bf16_out else 1e-5), (cls.__name__, rms)
        assert mx < (1e-2 if bf16_out else 1e-4), (cls.__name__, mx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_reference_is_the_release_glue_in_fp64() -> None:
    g = torch.Generator(device="cuda").manual_seed(1)
    atoms, a, n_tok = 14 * 40, 2, 40
    tok = torch.arange(atoms, device="cuda") // 14
    seg = token_segments(tok, n_tok)
    h = torch.randn(a, atoms, 768, device="cuda", generator=g).bfloat16()
    s = torch.randn(n_tok, 768, device="cuda", generator=g)
    got = AtomTokenPool()(h, seg, s)
    d = F.relu(h.double())
    mean = torch.zeros(a, n_tok, 768, device="cuda", dtype=torch.float64).index_add_(1, tok, d) / (torch.bincount(tok).double() + 1e-6)[None, :, None]
    assert _rel(got, mean + s.double())[1] < 1e-2
    y = torch.randn(a, n_tok, 128, device="cuda", generator=g).bfloat16()
    skip = torch.randn(a, atoms, 128, device="cuda", generator=g).bfloat16()
    assert _rel(AtomGatherAdd()(y, seg, skip), y.double()[:, tok] + skip.double())[1] < 1e-2
    x = torch.randn(a, atoms, 128, device="cuda", generator=g).bfloat16()
    w, b, wp = torch.randn(128, device="cuda"), torch.randn(128, device="cuda"), torch.randn(3, 128, device="cuda")
    wg, bw = fold_position_head(w, b, wp)
    want = F.linear(F.layer_norm(x.double(), (128,), w.double(), b.double(), 1e-5), wp.double())
    assert _rel(AtomPositionHead()(x, wg, bw), want)[1] < 1e-4


@pytest.mark.skipif(not H100, reason="H100 (sm_90a) kernels")
def test_graph_replay_is_bitwise_and_refusals() -> None:
    g = torch.Generator(device="cuda").manual_seed(2)
    mods = [(c(backend="cuda"), c) for c in (AtomEncoderIn, AtomTokenPool, AtomGatherAdd, AtomPositionHead)]
    for m, _c in mods:
        inp = m.make_inputs(length=2048, samples=2, depth=None, dtype=torch.float32, device="cuda", generator=g)
        eager = m(**inp).clone()
        m(**inp)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = m(**inp)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
    enc = AtomEncoderIn(backend="cuda")
    bad = enc.make_inputs(length=64, samples=1, depth=None, dtype=torch.float32, device="cuda", generator=g)
    bad["r"] = bad["r"].double()
    assert enc.unsupported(**bad) is not None


@pytest.mark.skipif(not H100, reason="H100 (sm_90a) kernels")
def test_fp32_stream_variants_match_reference_and_fp64() -> None:
    """The fp32-stream forms: ``AtomEncoderIn(stream="fp32")`` stores fp32, ``AtomGatherAdd`` / ``AtomPositionHead`` read an fp32 stream; the
    fp32 sums are not rounded, so the result sits within fp32 round-off of fp64 (the bf16 forms are one bf16 rounding)."""
    g = torch.Generator(device="cuda").manual_seed(7)
    r = 10.0 * torch.randn(3, 1500, 3, device="cuda", generator=g)
    q0, wr = torch.randn(1500, 128, device="cuda", generator=g), 0.5 * torch.randn(128, 3, device="cuda", generator=g)
    q = AtomEncoderIn(stream="fp32", backend="cuda")(r, q0, wr)
    assert q.dtype == torch.float32
    assert _rel(q, q0.double()[None] + r.double() @ wr.double().T)[1] < 1e-6
    tok = torch.arange(1500, device="cuda") // 14
    tok[-100:] = -1
    seg = token_segments(tok, 108)
    y = torch.randn(3, 108, 128, device="cuda", generator=g).bfloat16()
    want = q.double() + y.double()[:, tok.clamp(min=0)] * (tok >= 0)[None, :, None]
    got = AtomGatherAdd(backend="cuda")(y, seg, q)
    assert got.dtype == torch.float32 and _rel(got, want)[1] < 1e-6
    w, b, wp = torch.randn(128, device="cuda"), torch.randn(128, device="cuda"), torch.randn(3, 128, device="cuda")
    wg, bw = fold_position_head(w, b, wp)
    ref = F.linear(F.layer_norm(got.double(), (128,), w.double(), b.double(), 1e-5), wp.double())
    assert _rel(AtomPositionHead(backend="cuda")(got, wg, bw), ref)[1] < 1e-4
