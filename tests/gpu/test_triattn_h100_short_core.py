"""H100 TriangleAttention inference core for pairs of 64 - 256 tokens (``triattn_short_cf_sm90.cu``, resident bias): error against an fp64 reference no worse
than the fp16 cores it replaces, with masks, batches, wide logits and large values; the transposed bias; both item shapes; a fully masked element; graph
replay == eager, also after the inputs changed; the dispatch."""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
SC = 32**-0.5


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(B, L, masked, stds=(1.0, 2.0, 1.0), seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    sq, sb, sv = stds
    q, k, v = ((torch.randn(B, L, L, 4, 32, device="cuda", generator=g) * s).half() for s in (sq, sq, sv))
    bias = (torch.randn(B, 4, L, L, device="cuda", generator=g) * sb / SC).half()
    mask = None
    if masked:
        mask = torch.rand(B, L, device="cuda", generator=g) > 0.2
        mask[:, 0] = True
        mask[0, max(L // 2 - 5, 1) :] = False  # dead trailing key tiles in one element
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
    return q, k, v, bias.contiguous(), mask


def _err(out, q, k, v, bias, rows):
    """(rms, max) relative error on some pair rows of every element."""
    num = den = 0.0
    dmax = rmax = 0.0
    for b in range(q.shape[0]):
        for r in rows:
            s = (torch.einsum("qhd,khd->hqk", q[b, r].double(), k[b, r].double()) + bias[b].double()) * SC
            ref = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v[b, r].double())
            d = out[b, r].double() - ref
            num, den = num + d.pow(2).sum().item(), den + ref.pow(2).sum().item()
            dmax, rmax = max(dmax, d.abs().max().item()), max(rmax, ref.abs().max().item())
    return (num / den) ** 0.5, dmax / rmax


@pytest.mark.parametrize("L", [64, 128, 192, 256])
@pytest.mark.parametrize(
    "B,masked,stds", [(1, False, (1, 2, 1)), (3, True, (1, 2, 1)), (13, False, (1, 2, 1)), (1, True, (4, 30, 1)), (1, False, (2, 5, 3000))]
)
def test_error_not_above_the_fp16_core(L: int, B: int, masked: bool, stds: tuple) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    q, k, v, bias, mask = _inputs(B, L, masked, stds)
    short = t64.core_short().triattn_short
    new = short(q, k, v, bias, SC, mask)
    core = t64.core_h16() if L % 128 else hs._core_h16()
    old = core.triattn_fwd_h16(q, k, v, t64.pad_bias(bias), SC, False, **hs.key_args(mask, L))[0]
    rows = (0, 1, L // 2 + 1, L - 1)
    (rn, mn), (ro, mo) = _err(new, q, k, v, bias, rows), _err(old, q, k, v, bias, rows)
    print(f"L{L} B{B} masked {masked} {stds}: new rms {rn:.3e} max {mn:.3e}, fp16 core {ro:.3e} {mo:.3e}")
    assert torch.isfinite(new).all()
    assert rn <= 1.03 * ro and mn <= 1.5 * mo
    # every pair row, not only the sampled ones: the same as the fp16 core up to rounding
    assert (new.double() - old.double()).norm() <= 3 * ro * old.double().norm()
    # the transposed bias and the other item shape are the same sums, and a bias padded to a wider row is the same read
    assert torch.equal(new, short(q, k, v, bias.transpose(-1, -2).contiguous(), SC, mask, True))
    assert torch.equal(new, short(q, k, v, t64.pad_bias(bias), SC, mask))
    for query_tiles in (1, 2):
        assert torch.equal(new, short(q, k, v, bias, SC, mask, False, query_tiles))
    # skipping the dead key tiles changes nothing
    if masked:
        assert torch.equal(new, short(q, k, v, bias, SC, None))


@pytest.mark.parametrize("L", [128, 192])
def test_fully_masked_element_is_zero(L: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    q, k, v, bias, _ = _inputs(2, L, False)
    mask = torch.ones(2, L, dtype=torch.bool, device="cuda")
    mask[1] = False
    bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
    out = t64.core_short().triattn_short(q, k, v, bias, SC, mask)
    assert torch.isfinite(out).all() and out[1].abs().max() == 0 and out[0].abs().max() > 0


@pytest.mark.parametrize("L", [64, 192, 256])
def test_graph_replay_follows_the_inputs(L: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    short = t64.core_short().triattn_short
    buf = _inputs(1, L, True, seed=1)
    want = short(*buf[:4], SC, buf[4])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = short(*buf[:4], SC, buf[4])
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want)
    new = _inputs(1, L, True, stds=(3.0, 20.0, 500.0), seed=2)
    new[4][0, L - 9 :] = True  # another number of live key tiles than at capture
    new[3].copy_(torch.where(new[4][:, None, None, :], torch.nan_to_num(new[3], neginf=0.0), float("-inf")))
    for a, b in zip(buf, new, strict=True):
        a.copy_(b)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, short(*new[:4], SC, new[4]))
    assert not torch.equal(out, want)


def test_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    monkeypatch.delenv("FJE_T64_INFER", raising=False)
    monkeypatch.setattr(t64, "core_short", lambda: SimpleNamespace(triattn_short=lambda *a, **k: "short"))
    monkeypatch.setattr(t64, "core_stream", lambda: SimpleNamespace(triattn_stream=lambda *a, **k: "stream"))

    def core(L, B):
        x = torch.empty(B, L, L, 4, 32, dtype=torch.half)
        return t64.fwd_odd(x, x, x, torch.empty(B, 4, L, L, dtype=torch.half), SC)[0]

    assert [core(L, 1) for L in (64, 128, 192, 256, 320)] == ["short"] * 4 + ["stream"]
    assert [core(L, 2) for L in (64, 128, 192, 256, 320)] == ["short", "short", "stream", "short", "stream"]
