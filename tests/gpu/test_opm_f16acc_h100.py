"""OuterProductMean F16ACC (EXPERIMENTAL, opt-in): colabfold-cuda's fp16-accumulating 3-warpgroup kernel (csrc/opm_fused_cf3wg.cuh).

Off by default; on, it must stay within the engine's fp64 bound (no worse than the bf16 reference), rerun the exact route in eager calls where an
update overflows, and replay in a CUDA graph as it runs eagerly."""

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


def test_overflow_reruns_exact(f16acc):
    x, k = _inputs(256, 512, 2)
    m = _module(0, gscale=128.0)
    with torch.no_grad(), torch.autocast("cuda", bf):
        out = m(x, k)
        opm_train.F16ACC = False
        exact = m(x, k)
    assert f16acc["n"] == 1 and int(next(iter(opm_train._F16ACC_OVF.values())).item()) == 1
    assert torch.equal(out, exact)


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
