"""The two H100 OuterProductMean prologue schedules for 64-bucket lengths: the d_msa 192 forward prologue on a 64-token tile
(``ops_x_wgmma.cu``; the bits of ``ops_x.cu``) and the d_msa 256 prologue backward on a persistent balanced grid (against fp64)."""

from __future__ import annotations

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)"),
]


@pytest.mark.parametrize("length", [64, 100, 128, 192, 320])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_prologue_x_t64_bit_identical(length, masked, train, bias, monkeypatch):
    from foldjet_engine.kernels.outer_product_mean.cuda import sm80

    g = torch.Generator(device="cuda").manual_seed(length)
    s = 160
    m = torch.randn(s, length, 192, device="cuda", generator=g).bfloat16()
    mask = (torch.rand(s, length, device="cuda", generator=g) > 0.2).to(torch.uint8) if masked else None
    lnw = torch.rand(192, device="cuda", generator=g) + 0.5
    lnb = torch.randn(192, device="cuda", generator=g) * 0.1
    wl, wr = ((torch.randn(32, 192, device="cuda", generator=g) * 0.07).bfloat16() for _ in range(2))
    b = [torch.randn(32, device="cuda", generator=g) * 0.1 for _ in range(2)] if bias else [None, None]
    out = {}
    for v in (0, 2):
        monkeypatch.setattr(sm80, "X_PROLOGUE_VARIANT", v)
        out[v] = sm80.prologue(m, mask, lnw, lnb, wl, wr, 1e-5, train, None, *b)
    for x, y in zip(out[0], out[2], strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize(("depth", "length"), [(1024, 64), (1024, 128), (1024, 192), (512, 320), (384, 192), (256, 448)])
def test_prologue_bwd_256_balanced(depth, length):
    from foldjet_engine.kernels.integrations import opm_train

    ext = opm_train._ext(torch.device("cuda"), native=True, tma=False, cm=256, cz=512)
    g = torch.Generator(device="cuda").manual_seed(depth + length)
    bf = torch.bfloat16
    s, n, cm = depth, length, 256
    da, db = (torch.randn(s, n * 32, device="cuda", generator=g).to(bf) for _ in range(2))
    m = torch.randn(s, n, cm, device="cuda", generator=g).to(bf)
    var, mean = torch.var_mean(m.float(), dim=-1, correction=0)
    stats = torch.stack([mean, torch.rsqrt(var + 1e-5)], -1).contiguous()
    mask = (torch.rand(s, n, device="cuda", generator=g) > 0.2).to(bf)
    gamma = torch.rand(cm, device="cuda", generator=g) + 0.5
    beta = torch.randn(cm, device="cuda", generator=g) * 0.1
    wa, wb = ((torch.randn(32, cm, device="cuda", generator=g) * 0.06) for _ in range(2))
    bwp = torch.cat([(wa * gamma).t(), (wb * gamma).t()], dim=1).to(bf).contiguous()
    out = ext.opm_prologue_bwd(da, db, m, stats, mask, gamma, beta, 1e-5, bwp, n, s)
    again = ext.opm_prologue_bwd(da, db, m, stats, mask, gamma, beta, 1e-5, bwp, n, s)
    for x, y in zip(out, again, strict=True):  # the unit -> CTA assignment is fixed: no run-to-run difference
        assert torch.equal(x, y)

    d = torch.cat([da.view(-1, 32), db.view(-1, 32)], dim=1).double() * mask.view(-1, 1).double()
    xh = (m.view(-1, cm).double() - stats[..., 0].view(-1, 1).double()) * stats[..., 1].view(-1, 1).double()
    w = bwp.double().t() / gamma.double()  # the projection the kernel multiplied by, without the folded gamma
    dy = d @ w
    gg = dy * gamma.double()
    dm = stats[..., 1].view(-1, 1).double() * (gg - gg.mean(-1, keepdim=True) - xh * (gg * xh).mean(-1, keepdim=True))
    y = xh * gamma.double() + beta.double()
    dw = d.t() @ y
    gold = [dm.view(1, s, n, cm), dw[:32], dw[32:], (dy * xh).sum(0), dy.sum(0)]
    for name, x, r in zip(("dm", "dWa", "dWb", "dgamma", "dbeta"), out, gold, strict=True):
        rms = float((x.double().view_as(r) - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt())
        assert rms < 2e-2, (name, rms)
