"""Transition at D 64 on H100: the forward with the weights resident in shared memory (``wide/d64_fwd_res.cu``) against the kernels that stream
them once per tile and against fp64: output, saves (xn, rstd, c1), gradients, graph replay."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")

D, EPS = 64, 1e-5


def _case(rows: int, n: int, shift: float):
    """Weights whose gate activations a have the mean ``shift`` (LN(x) keeps one constant column): the closed-gate tail of the sigmoid."""
    g = torch.Generator(device="cuda").manual_seed(rows + n)

    def r(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    gamma, beta = 1 + 0.2 * r(D), 0.2 * r(D)
    gamma[0], beta[0] = 0.0, 8.0
    wa, wb, ws = r(n * D, D) / 8, r(n * D, D) / 8, r(D, n * D) / 8
    wa[:, 0] = shift / 8
    return (r(rows, D) * 2).bfloat16(), gamma, beta, wa.bfloat16(), wb.bfloat16(), ws.bfloat16()


def _fp64(x, gamma, beta, wa, wb, ws):
    x, gamma, beta, wa, wb, ws = (t.double() for t in (x, gamma, beta, wa, wb, ws))
    mean = x.mean(-1, keepdim=True)
    rstd = (x.var(-1, unbiased=False, keepdim=True) + EPS).rsqrt()
    xn = (x - mean) * rstd * gamma + beta
    a = xn @ wa.T
    return x + (a * a.sigmoid() * (xn @ wb.T)) @ ws.T, xn, rstd[:, 0], (mean * rstd)[:, 0]


@needs_h100
@pytest.mark.parametrize("n", [4, 2])
@pytest.mark.parametrize("shift", [0.0, -8.0, -30.0, 30.0])
@pytest.mark.parametrize("rows", [64, 192, 8448, 25344 + 64, 98304])
def test_resident_forward(rows: int, shift: float, n: int) -> None:
    from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as F

    x, gamma, beta, wa, wb, ws = _case(rows, n, shift)
    ext, wst = F._ext_for(x, n=n), ws.t().contiguous()
    args = (x, gamma, beta, wa, wb, wst, EPS)
    base = ext.fwd_small(*args, F._d64_variant(rows))
    out = ext.fwd_res(*args, False)[0]
    ref, xn64, rstd64, c164 = _fp64(x, gamma, beta, wa, wb, ws)
    err, err_base = ((o.double() - ref).norm() / (ref - x.double()).norm() for o in (out, base))
    assert err <= err_base * 1.002 + 1e-9
    assert float((out != base).double().mean()) < 2e-3  # rare roundings to the neighbouring bf16 value (one shared reciprocal)
    # with the saves: the same output, and what the backward reads
    saved, xn, rstd, c1 = ext.fwd_res(*args, True)
    assert torch.equal(saved, out)
    assert (xn.double() - xn64).norm() / xn64.norm() < 2.5e-3
    assert ((rstd.double() - rstd64) / rstd64).abs().max() < 2e-6
    assert (c1.double() - c164).abs().max() < 2e-6 * max(1.0, float(c164.abs().max()))
    if rows % 128 == 0:
        _, xn_b, rstd_b, c1_b = ext.fwd(*args, True)
        assert float((xn != xn_b).double().mean()) < 1e-3
        assert ((rstd - rstd_b) / rstd_b).abs().max() < 2e-6 and (c1 - c1_b).abs().max() < 1e-6


@needs_h100
def test_non_finite_and_extreme_rows() -> None:
    """A NaN row stays in its row; activations far past the exponent cap give finite, closed (a < 0) or open (a > 0) gates."""
    from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as F

    x, gamma, beta, wa, wb, ws = _case(384, 4, 0.0)
    wa[:, 0] = torch.where(torch.arange(256, device="cuda") % 2 == 0, -400.0, 400.0).bfloat16()  # a around -3200 / +3200, in one pair
    args = (gamma, beta, wa, wb, ws.t().contiguous(), EPS)
    ext = F._ext_for(x, n=4)
    out = ext.fwd_res(x, *args, False)[0]
    ref = _fp64(x, gamma, beta, wa, wb, ws)[0]
    assert out.isfinite().all() and (out.double() - ref).norm() / ref.norm() < 5e-3
    bad = x.clone()
    bad[70, 3] = float("nan")
    got = ext.fwd_res(bad, *args, False)[0]
    assert got[70].isnan().all()
    keep = torch.arange(384, device="cuda") != 70
    assert torch.equal(got[keep], out[keep])


@needs_h100
@pytest.mark.parametrize("rows", [(256, 128), (384, 384)])
def test_module_grads_and_graph_replay(rows: tuple[int, int], monkeypatch) -> None:
    from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as F

    x, gamma, beta, wa, wb, ws = _case(rows[0] * rows[1], 4, -1.0)
    x = x.view(1, *rows, D)
    dy = torch.randn_like(x.float()).bfloat16()

    def grads(fn, cast):
        leaves = [cast(t).detach().requires_grad_() for t in (x, gamma, beta, wa.float(), wb.float(), ws.float())]
        out = fn(*leaves)
        out.backward(cast(dy) if out.dtype == torch.float64 else dy)
        return [out.detach(), *(t.grad for t in leaves)]

    def ours(*leaves):
        return F.transition_wide_sm90a(*leaves, EPS)

    def ref(x_, *w):
        return _fp64(x_.view(-1, D), *w)[0].view_as(x_)

    new = grads(ours, lambda t: t.clone())
    monkeypatch.setattr(F, "D64_RESIDENT", False)
    base = grads(ours, lambda t: t.clone())
    monkeypatch.setattr(F, "D64_RESIDENT", True)
    gold = grads(ref, lambda t: t.double())
    for name, a, b, r in zip(("out", "dx", "dgamma", "dbeta", "dwa", "dwb", "dws"), new, base, gold, strict=True):
        ea, eb = ((t.double() - r).norm() / r.norm() for t in (a, b))
        print(f"{rows} {name}: {float(ea):.4e} (streamed weights {float(eb):.4e})")
        assert ea <= eb * 1.05 + 1e-7, name

    with torch.no_grad():
        eager = F.transition_wide_sm90a(x, gamma, beta, wa, wb, ws, EPS).clone()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            out = F.transition_wide_sm90a(x, gamma, beta, wa, wb, ws, EPS)
        for _ in range(3):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager)
