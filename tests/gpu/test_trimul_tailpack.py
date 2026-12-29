"""Tail-packed any-L inference K3 and K1 (``FJE_TRIMUL_TAILPACK`` / ``_K1``): the 16 / 32-token tail chunk of every pair row is packed (4 / 2 rows per 64-token
work item). y must equal the unpacked route bit for bit (same products in the same order per token)."""

import pytest
import torch

from foldjet_engine import _switches
from foldjet_engine.modules import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul paths")


def _module(d, hidden, outgoing, seed=1):
    from foldjet_engine.measure import config as C

    g = torch.Generator(device="cuda").manual_seed(seed)
    ref = TriangleMultiplication(d, d_hidden=hidden, outgoing=outgoing, p_drop=0.0).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    return ref, g


@needs_h100
@pytest.mark.parametrize("length,outgoing", [(208, True), (272, False), (336, True), (160, False), (144, True)])
def test_tail_packed_k3_is_bit_identical(length, outgoing):
    ref, g = _module(384, 256, outgoing)
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, 384, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 11 :] = False
    out = {}
    for tag, k3, k1 in (("plain", 0, 0), ("k3", 1, 0), ("k1", 0, 1), ("both", 1, 1), ("bal", 2, 0), ("balk1", 2, 1)):
        with _switches.override(FJE_TRIMUL_TAILPACK=k3, FJE_TRIMUL_TAILPACK_K1=k1), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert kern.unsupported(pair, mask) is None
            out[tag] = kern(pair, mask).clone()
    for tag in ("k3", "k1", "both", "bal", "balk1"):
        assert torch.equal(out["plain"], out[tag]), (tag, float((out["plain"].float() - out[tag].float()).abs().max()))


class _Graph:
    """One captured inference call; ``self.inputs`` keeps everything the graph reads alive for as long as it is replayed (a graph owns no inputs)."""

    def __init__(self, module, length):
        g = torch.Generator(device="cuda").manual_seed(length)
        x = torch.randn(1, length, length, 384, device="cuda", dtype=torch.bfloat16, generator=g)
        keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
        keep[:, length - 7 :] = False
        self.out = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                self.ref = module(x, keep).clone()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out["y"] = module(x, keep)
        torch.cuda.synchronize()
        self.inputs = (x, keep)


@needs_h100
@pytest.mark.parametrize("lengths", [(208, 272), (272, 336)])
def test_tail_packed_graph_replays_equal_eager(lengths):
    ref, _ = _module(384, 256, True)
    kern = ref.set_backend("cuda").eval()
    with _switches.override(FJE_TRIMUL_TAILPACK=2, FJE_TRIMUL_TAILPACK_K1=1):
        graphs = [_Graph(kern, n) for n in lengths]
        for _ in range(20):
            for gr in graphs:
                gr.graph.replay()
        torch.cuda.synchronize()
        for gr in graphs:
            assert torch.equal(gr.out["y"], gr.ref)


def _spy(monkeypatch):
    """Records the ``tail`` argument of every K1 / K3 build the row-padded route asks for."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_direct as D
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_static as S

    calls = {"k1": [], "k3": []}
    k1, k3 = D._kernel, S.output_kernel

    def spy_k1(*a, **kw):
        calls["k1"].append(bool(kw.get("tail", False)))
        return k1(*a, **kw)

    def spy_k3(*a, **kw):
        calls["k3"].append(bool(kw.get("tail", False)))
        return k3(*a, **kw)

    monkeypatch.setattr(D, "_kernel", spy_k1)
    monkeypatch.setattr(S, "output_kernel", spy_k3)
    return calls


@needs_h100
@pytest.mark.parametrize("length", [144, 160, 208, 272, 336])
def test_rfd4_route_defaults_to_tail_packing_others_do_not(length, monkeypatch):
    """The module flag the RFD4 adapter sets (``skip_masked_rows``) selects the packed K1 / K3 by default (bit-identical to the opt-out); the
    same module without the flag (every other model) and the explicit opt-out (switches "0") launch the unpacked kernels."""
    ref, g = _module(384, 256, True)
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, 384, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 11 :] = False

    def run(flag, **sw):
        kern.skip_masked_rows = flag
        calls = _spy(monkeypatch)
        with _switches.override(**sw), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = kern(pair, mask).clone()
        return y, calls

    y_rfd4, c_rfd4 = run(True)
    y_other, c_other = run(False)
    y_out, c_out = run(True, FJE_TRIMUL_TAILPACK=0, FJE_TRIMUL_TAILPACK_K1=0)
    assert any(c_rfd4["k1"]) and any(c_rfd4["k3"]), c_rfd4
    for c in (c_other, c_out):
        assert c["k3"] and not any(c["k1"]) and not any(c["k3"]), c
    assert torch.equal(y_rfd4, y_other) and torch.equal(y_rfd4, y_out)


@needs_h100
def test_rfd4_default_tail_graph_replays_equal_eager_all_lengths():
    """Replay stress of the default RFD4 route: one graph per tail length, interleaved replays, each equal to its eager opt-out value."""
    ref, _ = _module(384, 256, True)
    kern = ref.set_backend("cuda").eval()
    kern.skip_masked_rows = True
    lengths = (144, 160, 208, 272, 336)
    with _switches.override(FJE_TRIMUL_TAILPACK=0, FJE_TRIMUL_TAILPACK_K1=0):
        refs = {}
        for n in lengths:
            gr = _Graph(kern, n)
            refs[n] = gr.ref
            del gr
        torch.cuda.synchronize()
    graphs = [_Graph(kern, n) for n in lengths]
    for _ in range(30):
        for gr in graphs:
            gr.graph.replay()
    torch.cuda.synchronize()
    for n, gr in zip(lengths, graphs, strict=False):
        assert torch.equal(gr.out["y"], gr.ref), n
        assert torch.equal(gr.ref, refs[n]), n
