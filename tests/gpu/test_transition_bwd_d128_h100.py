"""D128 fused Transition backward on H100 (bf16, n = 4 / 2): the two kernels behind ``transition_fused_bwd_native`` (the two-warpgroup one for
few rows, ``transition_bwd_fused_wgspec`` from 16384 rows at n = 4 and 65536 at n = 2).

Accuracy: the error against fp64 of every output is at most the error of the same contract evaluated by PyTorch (bf16 at the contract's
rounding points, fp32 sums). Graph replay equals the eager call bit for bit. The row counts give a DX CTA zero, one, two and more tiles and
leave the last wave uneven.
"""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90a) kernel"),
]

NAMES = ("dx", "dgamma", "dbeta", "dWa", "dWb", "dWs")


def _inputs(rows: int, n: int):
    g = torch.Generator(device="cuda").manual_seed(rows + n)
    rand = lambda *s: torch.randn(*s, device="cuda", generator=g)
    bf = torch.bfloat16
    x, dy, gamma = rand(rows, 128).to(bf), rand(rows, 128).to(bf), 1 + 0.1 * rand(128)
    wa, wb, ws = (0.2 * rand(128 * n, 128)).to(bf), (0.2 * rand(128 * n, 128)).to(bf), (0.05 * rand(128, 128 * n)).to(bf)
    xf = x.float()
    mean, rstd = xf.mean(1), (xf.var(1, unbiased=False) + 1e-5).rsqrt()
    xn = ((xf - mean[:, None]) * rstd[:, None] * gamma).to(bf)
    return dy, x, xn, rstd, mean * rstd, gamma, wa, wb, ws


def _contract(args, dtype, rnd):
    """The backward in ``dtype`` with ``rnd`` at the contract's bf16 rounding points; fp64 (no rounding) recomputes the saved values from x."""
    dy, x, xn, rstd, c1, gamma, wa, wb, ws = (t.to(dtype) for t in args)
    if dtype is torch.float64:
        mean = x.mean(1)
        rstd = (x.var(1, unbiased=False) + 1e-5).rsqrt()
        c1 = mean * rstd
        xn = (x * rstd[:, None] - c1[:, None]) * gamma
    a, b, dh = xn @ wa.T, xn @ wb.T, rnd(dy @ ws)
    sig = torch.sigmoid(a)
    silu = a * sig
    h, da, db = rnd(silu * b), rnd(dh * b * (sig + silu * (1 - sig))), rnd(dh * silu)
    dxn = rnd(da @ wa + db @ wb)
    xhat, w = x * rstd[:, None] - c1[:, None], gamma * dxn
    dx = rnd(rnd((w - xhat * (w * xhat).mean(1, keepdim=True) - w.mean(1, keepdim=True)) * rstd[:, None]) + dy)
    return dx, (dxn * xhat).sum(0), dxn.sum(0), da.T @ xn, db.T @ xn, dy.T @ h


@pytest.mark.parametrize(
    "n, rows",
    [(4, 8192), (4, 16384), (4, 137 * 128), (4, 65536), (4, 519 * 128), (2, 16384), (2, 65536), (2, 523 * 128)],
)
def test_backward_accuracy_and_replay(n, rows):
    from foldjet_engine.kernels.transition.cuda import fused_sm90a as F
    from foldjet_engine.kernels.transition.cuda.fused_sm90a import num_sms

    args = _inputs(rows, n)
    c = F.transition_candidates(num_sms(torch.device("cuda")), backward=True, n=n)[0]
    fn = F._ext(c["ctas"], c["dw_repl"], True, n).transition_fused_bwd_native
    eager = [t.clone() for t in fn(*args, True)]
    rounded = fn(*args, False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*args, True)
    for _ in range(3):
        for t in out:
            t.zero_()
        graph.replay()
        torch.cuda.synchronize()
        for name, got, want in zip(NAMES, out, eager, strict=True):
            assert torch.equal(got, want), f"{name}: replay differs from eager"

    gold = _contract(args, torch.float64, lambda t: t)
    ref = _contract(args, torch.float32, lambda t: t.to(torch.bfloat16).float())
    for name, got, r, g in zip(NAMES, eager, ref, gold, strict=True):
        err, bound = ((v.double() - g).norm() / g.norm() for v in (got, r))
        peak, peak_bound = ((v.double() - g).abs().max() for v in (got, r))
        assert err <= 1.02 * bound, f"{name}: rms {err:.3e} against {bound:.3e} of the PyTorch contract"
        assert peak <= 1.25 * peak_bound, f"{name}: max {peak:.3e} against {peak_bound:.3e}"
    for name, got, want in zip(NAMES[3:], rounded[3:], eager[3:], strict=True):
        assert got.dtype is torch.bfloat16 and torch.equal(got, want.to(torch.bfloat16)), f"{name}: bf16 output is not the rounded fp32 one"
