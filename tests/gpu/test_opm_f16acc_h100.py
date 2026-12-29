"""OuterProductMean F16ACC (EXPERIMENTAL, opt-in): colabfold-cuda's fp16-accumulating 3-warpgroup kernel (csrc/opm_fused_cf3wg.cuh).

Off by default; on, it must stay within the engine's fp64 bound (no worse than the bf16 reference), recompute in fp32 where an update overflows
(the guard kernel, in eager calls and in CUDA graph replay alike), and replay in a CUDA graph as it runs eagerly."""

import pytest
import torch

from foldjet_engine.kernels.integrations import opm_train
from foldjet_engine.modules import OuterProductMean

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90a) only")
dev = torch.device("cuda")
bf = torch.bfloat16


def _module(seed, gscale=1.0, backend="cuda"):
    torch.manual_seed(seed)
    m = OuterProductMean(64, 128, 32, backend="pytorch").to(dev).eval()
    with torch.no_grad():
        m.ln_msa.weight.copy_(gscale * (1 + 0.1 * torch.randn(64, device=dev)))
        m.ln_msa.bias.copy_(0.1 * torch.randn(64, device=dev))
        for lin in (m.to_left, m.to_right):
            lin.weight.copy_(torch.randn_like(lin.weight) / 8.0)
        m.to_out.weight.copy_(torch.randn_like(m.to_out.weight) / 32.0)
        m.to_out.bias.copy_(0.1 * torch.randn(128, device=dev))
    return m.set_backend(backend) if backend != "pytorch" else m


def _inputs(L, S, seed, maskp=0.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(1, S, L, 64, device=dev, generator=g).to(bf)
    k = torch.ones(1, S, L, dtype=torch.bool, device=dev)
    if maskp:
        k = torch.rand(1, S, L, device=dev, generator=g) > maskp
        k[:, 0] = True
    return x, k


def _rel(x, gold):
    return ((x.double() - gold).abs().max() / gold.abs().max()).item()


@pytest.fixture
def f16acc(monkeypatch):
    monkeypatch.setattr(opm_train, "F16ACC", True)
    monkeypatch.setattr(opm_train, "F16ACC_MIN_S", 0)
    monkeypatch.setattr(opm_train, "F16ACC_MIN_N", 0)
    calls = {"n": 0}
    orig = opm_train._forward_f16acc

    def counted(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(opm_train, "_forward_f16acc", counted)
    return calls


def test_off_runs_the_main_routes(f16acc, monkeypatch):
    monkeypatch.setattr(opm_train, "F16ACC", False)
    x, k = _inputs(256, 256, 5)
    with torch.no_grad(), torch.autocast("cuda", bf):
        _module(0)(x, k)
    assert f16acc["n"] == 0


@pytest.mark.parametrize(
    "L,S,maskp,residual", [(256, 128, 0.0, False), (256, 512, 0.3, True), (320, 200, 0.2, False), (512, 1024, 0.0, False)]
)
def test_fp64_bound(f16acc, L, S, maskp, residual):
    x, k = _inputs(L, S, 1, maskp)
    z = torch.randn(1, L, L, 128, device=dev).to(bf) if residual else None
    kw = {"residual": z} if residual else {}
    with torch.no_grad():
        gold = _module(0, backend="pytorch").double()(x.double(), k, **({"residual": z.double()} if residual else {})).double()
        with torch.autocast("cuda", bf):
            ref = _module(0, backend="pytorch")(x, k, **kw)
            out = _module(0)(x, k, **kw)
    assert f16acc["n"] == 1
    assert torch.isfinite(out).all()
    assert _rel(out, gold) <= max(_rel(ref, gold), 8e-3)


def test_gate_defaults(f16acc, monkeypatch):
    monkeypatch.setattr(opm_train, "F16ACC_MIN_S", 1024)
    monkeypatch.setattr(opm_train, "F16ACC_MIN_N", 384)
    with torch.no_grad(), torch.autocast("cuda", bf):
        _module(0)(*_inputs(256, 1024, 5))
        _module(0)(*_inputs(384, 512, 5))
        assert f16acc["n"] == 0
        _module(0)(*_inputs(384, 1024, 5))
    assert f16acc["n"] == 1


def _ovf():
    return int(opm_train._F16ACC_LAST_OVF[0].item())


@pytest.mark.parametrize("gscale,S", [(64.0, 512), (128.0, 512), (128.0, 2048)])
def test_overflow_guard_recomputes(f16acc, monkeypatch, gscale, S):
    x, k = _inputs(256, S, 2)
    with torch.no_grad():
        gold = _module(0, gscale, backend="pytorch").double()(x.double(), k).double()
        with torch.autocast("cuda", bf):
            m = _module(0, gscale)
            out = m(x, k)
            assert _ovf() == 1
            monkeypatch.setattr(opm_train, "F16ACC", False)
            main = m(x, k)
            monkeypatch.setattr(opm_train, "F16ACC", True)
            monkeypatch.setattr(opm_train, "F16ACC_GUARD", False)
            bare = m(x, k)
    assert f16acc["n"] == 2
    assert not torch.isfinite(bare).all()  # the guard is what repairs it
    assert torch.isfinite(out).all()
    assert _rel(out, gold) <= max(_rel(main, gold), 8e-3)


def test_overflow_guard_in_graph_replay(f16acc):
    x, k = _inputs(256, 512, 2)
    m = _module(0, gscale=64.0)
    with torch.no_grad():
        gold = _module(0, 64.0, backend="pytorch").double()(x.double(), k).double()
        with torch.autocast("cuda", bf):
            ref = _module(0, 64.0, backend="pytorch")(x, k)
            eager = m(x, k)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
                out = m(x, k)
            g.replay()
            torch.cuda.synchronize()
            assert _ovf() == 1 and torch.isfinite(out).all()
            assert torch.equal(out, eager)
            assert _rel(out, gold) <= max(_rel(ref, gold), 8e-3)
            k0 = k.clone()
            ks = torch.rand(k.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(7)) > 0.95
            ks[:, 0] = True
            k.copy_(ks)  # 5 % of the rows: sums 20x smaller, no overflow, the guard must stay a no-op
            g.replay()
            small = m(x, k)
            torch.cuda.synchronize()
            assert _ovf() == 0 and torch.equal(out, small)
            k.copy_(k0)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager)


def test_graph_replay_equals_eager(f16acc):
    x, k = _inputs(384, 256, 3)
    m = _module(0)
    with torch.no_grad(), torch.autocast("cuda", bf):
        eager = m(x, k)
        m(x, k)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            out = m(x, k)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
        x.copy_(_inputs(384, 256, 4)[0])
        g.replay()
        eager2 = m(x, k)
        torch.cuda.synchronize()
        assert torch.equal(out, eager2)


def test_concurrent_streams_own_overflow_words(f16acc):
    """Two calls on two streams at once, one overflowing: the other must stay bit-identical to its result alone (eager and graph replay)."""
    x, k = _inputs(256, 512, 2)
    big, small = _module(0, gscale=64.0), _module(1)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.no_grad(), torch.autocast("cuda", bf):
        alone_small = small(x, k)
        alone_big = big(x, k)
        assert _ovf() == 1
        torch.cuda.synchronize()
        outs = []
        for _ in range(8):
            for st, mod in ((s1, big), (s2, small)):
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    outs.append(mod(x, k))
        torch.cuda.synchronize()
        for i, o in enumerate(outs):
            assert torch.equal(o, alone_big if i % 2 == 0 else alone_small)
        g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        for g, st, mod in ((g1, s1, big), (g2, s2, small)):
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st), torch.cuda.graph(g, stream=st):
                out = mod(x, k)
            outs.append(out)
        torch.cuda.synchronize()
        gb, gs = outs[-2], outs[-1]
        for _ in range(8):
            with torch.cuda.stream(s1):
                g1.replay()
            with torch.cuda.stream(s2):
                g2.replay()
        torch.cuda.synchronize()
        assert torch.equal(gb, alone_big) and torch.equal(gs, alone_small)
