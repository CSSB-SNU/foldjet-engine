"""H100 TriangleAttention inference with 32-channel heads and the gate in the core's epilogue, on the colabfold-cuda cores (``core_short`` / ``core_stream``;
the width-generic path and the wide front): error against an fp64 reference no worse than the fp16 core's, interleaved operands, bf16 gates, head groups,
the transposed bias, dead key tiles; graph replay == eager, also after the inputs changed; the modules with the route on and off; the dispatch."""

import copy

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
SC = 32**-0.5


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(B, L, H, masked=False, stds=(1.0, 2.0, 1.0), seed=0):
    """q, k, v, g (views of one q | k | v | g tensor, as the GEMM route makes them), bias / scale, mask."""
    gen = torch.Generator("cuda").manual_seed(seed)
    sq, sb, sv = stds
    x = torch.randn(B, L, L, 4, H, 32, device="cuda", generator=gen).half()
    x[..., :2, :, :] *= sq
    x[..., 2, :, :] *= sv
    q, k, v, g = (x[:, :, :, i] for i in range(4))
    bias = (torch.randn(B, H, L, L, device="cuda", generator=gen) * sb / SC).half()
    mask = None
    if masked:
        mask = torch.rand(B, L, device="cuda", generator=gen) > 0.2
        mask[:, 0] = True
        mask[0, max(L // 2 - 5, 1) :] = False  # dead trailing key tiles in one element
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
    return q, k, v, g, bias.contiguous(), mask


def _err(out, q, k, v, g, bias, rows):
    num = den = dmax = rmax = 0.0
    for b in range(q.shape[0]):
        for r in rows:
            s = (torch.einsum("qhd,khd->hqk", q[b, r].double(), k[b, r].double()) + bias[b].double()) * SC
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v[b, r].double()) * torch.sigmoid(g[b, r].double())
            d = out[b, r].double() - ref
            num, den = num + d.pow(2).sum().item(), den + ref.pow(2).sum().item()
            dmax, rmax = max(dmax, d.abs().max().item()), max(rmax, ref.abs().max().item())
    return (num / den) ** 0.5, dmax / rmax


@pytest.mark.parametrize("L", [64, 128, 192, 256, 320, 384, 576])
@pytest.mark.parametrize(
    "B,H,masked,stds",
    [(1, 2, False, (1, 2, 1)), (1, 8, False, (1, 2, 1)), (1, 10, True, (1, 2, 1)), (2, 8, True, (1, 2, 1)), (1, 16, False, (3, 20, 500))],
)
def test_gated_error_not_above_the_fp16_core(L: int, B: int, H: int, masked: bool, stds: tuple) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    q, k, v, g, bias, mask = _inputs(B, L, H, masked, stds)
    core = t64.core_h16() if L % 128 else hs._core_h16()
    old = core.triattn_fwd_h16(q, k, v, t64.pad_bias(bias), SC, False, g, False, **hs.key_args(mask, L))[3]
    rows = (0, L // 2 + 1, L - 1)
    ro, mo = _err(old, q, k, v, g, bias, rows)
    cores = [t64.core_short().triattn_short] * (L <= 256) + [t64.core_stream().triattn_stream] * (L >= 128)
    first = None
    for f in cores:
        new = f(q, k, v, bias, SC, mask, gate=g)
        rn, mn = _err(new, q, k, v, g, bias, rows)
        print(f"L{L} B{B} H{H} {stds} {f.__name__}: rms {rn:.3e} max {mn:.3e}, fp16 core {ro:.3e} {mo:.3e}")
        assert torch.isfinite(new).all()
        assert rn <= 1.03 * ro and mn <= 1.5 * mo
        assert (new.double() - old.double()).norm() <= 3 * ro * old.double().norm()  # every pair row
        assert first is None or torch.equal(first, new)  # both cores: the same sums
        first = new
        # contiguous operands, the transposed bias, no key mask: the same bits
        assert torch.equal(new, f(q.contiguous(), k.contiguous(), v.contiguous(), bias, SC, mask, gate=g.contiguous()))
        assert torch.equal(new, f(q, k, v, bias.transpose(-1, -2).contiguous(), SC, None, True, gate=g))
        # a bf16 gate: the gate-free output, rounded, times its sigmoid
        gb = g.bfloat16().contiguous()
        o = f(q, k, v, bias, SC, mask)
        want = o.float() * torch.sigmoid(gb.float())
        assert (f(q, k, v, bias, SC, mask, gate=gb).float() - want).abs().max() <= 2**-7 * want.abs().max()
    if L >= 128:  # the task order changes nothing
        for hg in {1, H // 2, H}:
            assert torch.equal(first, t64.core_stream().triattn_stream(q, k, v, bias, SC, mask, gate=g, head_group=hg))


@pytest.mark.parametrize("L", [64, 128, 256, 320, 512])
def test_graph_replay_follows_the_inputs(L: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    def core(q, k, v, g, bias, mask):
        return t64._stream(q, k, v, bias, SC, False, g, False, {"key_mask": mask})[3]

    buf = _inputs(1, L, 8, True, seed=1)
    want = core(*buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = core(*buf)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want)
    new = _inputs(1, L, 8, True, stds=(3.0, 20.0, 500.0), seed=2)
    new[5][0, L - 9 :] = True  # another number of live key tiles than at capture
    new[4].copy_(torch.where(new[5][:, None, None, :], torch.nan_to_num(new[4], neginf=0.0), float("-inf")))
    for a, b in zip(buf, new, strict=True):
        a.copy_(b)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, core(*new)) and not torch.equal(out, want)


@pytest.mark.parametrize("d,h,kw", [(256, 8, {}), (256, 8, {"model": "af3"}), (320, 10, {}), (512, 16, {}), (320, 10, {"model": "af3"})])
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [128, 192, 256, 320, 384])
def test_module_error_not_above_the_fp16_core(monkeypatch: pytest.MonkeyPatch, d: int, h: int, kw: dict, starting: bool, L: int) -> None:
    """Orientation, masks and padding of the bias through the whole module: the update against the fp32 reference module, with the route on and off."""
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
    from foldjet_engine.measure.config import randomize
    from foldjet_engine.modules.triangle import TriangleAttention

    torch.manual_seed(0)
    m = TriangleAttention(d, h, starting=starting, master_weights=True, backend="cuda", **kw).cuda().eval()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    x = torch.randn(1, L, L, d, device="cuda", generator=torch.Generator("cuda").manual_seed(5)).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 70 :] = False
    mask[0, 3] = False
    ref_m = copy.deepcopy(m).float().set_backend("pytorch")
    calls = []
    real = t64._stream

    def spy(*a, **k):
        r = real(*a, **k)
        calls.append(r is not None)
        return r

    monkeypatch.setattr(t64, "_stream", spy)
    with torch.no_grad():
        new = m(x, mask)
        assert (d, L) == (320, 128) or (calls and all(calls))  # (that one stays on the bf16 route)
        monkeypatch.setattr(t64, "stream_serves", lambda *a, **k: False)
        old = m(x, mask)
        ref = ref_m(x.float(), mask).double()
    assert (d, L) == (320, 128) or not any(calls[1:])
    en, eo = (float((o.double() - ref).norm() / (ref - x.double()).norm()) for o in (new, old))
    print(f"d{d} L{L} {'start' if starting else 'end'} {kw}: new {en:.3e}, fp16 core {eo:.3e}")
    assert torch.isfinite(new).all() and en <= 1.03 * eo


def test_dispatch() -> None:
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    lengths = (64, 128, 192, 256, 320, 1024)
    assert [t64.cf_route(L, 1, 8, True) for L in lengths] == ["short", "stream", "stream", "short", "stream", "stream"]
    assert [t64.cf_route(L, 1, 4, True) for L in lengths] == ["short", None, "short", "short", "stream", "stream"]
    assert [t64.cf_route(L, 1, 2, True) for L in lengths] == ["short", "short", "short", "short", "stream", "stream"]
    assert [t64.cf_route(L, 1, 4) for L in lengths] == ["short"] * 4 + ["stream"] * 2
    assert t64.cf_route(330, 1, 8, True) is None
