"""pwa_fwd4 (the fused PWA forward at N % 128 == 64): as close to the fp64 reference as pwa_fwd3, deterministic, o bit-identical."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")
H, C, D = 8, 32, 64


def _inputs(n: int, s: int):
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*shape):
        return (torch.randn(*shape, device="cuda", generator=g) * 0.5).bfloat16()

    w16 = torch.softmax(torch.randn(H, n, n, device="cuda", generator=g), -1).bfloat16()
    return w16, r(H, n, s * C), r(s, n, D), r(H * C, D), r(D, H * C), r(s, n, D)


def _reference(w16, v, y, wg, wo, m, dmask, dscale):
    s, n = m.shape[0], m.shape[1]
    o = torch.einsum("hij,hjk->hik", w16.double(), v.double()).reshape(H, n, s, C).permute(2, 1, 0, 3)  # [s, i, h, c]
    gate = torch.sigmoid(torch.einsum("sid,hcd->sihc", y.double(), wg.double().reshape(H, C, D)))
    upd = torch.einsum("sihc,dhc->sid", o * gate, wo.double().reshape(D, H, C))
    if dmask is not None:
        upd = upd * dmask.double()[None] * dscale
    return m.double() + upd


def _rel(a, b):
    return float((a.double() - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def _check(n: int, s: int, ctas: int, nst: int, masked: bool) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    w16, v, y, wg, wo, m = _inputs(n, s)
    dm = (torch.rand(n, D, device="cuda") > 0.2).bfloat16() if masked else None
    dscale = 1.25 if masked else 1.0
    out3, o3 = k["fwd3"].pwa_fwd3(w16, v, y, wg, wo, m, True, 1, 3, 1, 0, dm, dscale)
    out4, o4 = k["fwd4"].pwa_fwd4(w16, v, y, wg, wo, m, True, nst, ctas, dm, dscale)
    again, _ = k["fwd4"].pwa_fwd4(w16, v, y, wg, wo, m, True, nst, ctas, dm, dscale)
    assert torch.equal(o3, o4) and torch.equal(out4, again)
    ref = _reference(w16, v, y, wg, wo, m, dm, dscale)
    assert _rel(out4, ref) <= 1.02 * _rel(out3, ref) + 1e-9 and _rel(out4, ref) < 5e-3
    assert float((out4.double() - ref).abs().max()) <= 1.5 * float((out3.double() - ref).abs().max())


@needs_h100
@pytest.mark.parametrize("n", [192, 320, 448])
@pytest.mark.parametrize("masked", [False, True])
def test_fwd4_accuracy(n: int, masked: bool) -> None:
    _check(n, 24, 0, 3, masked)


@needs_h100
@pytest.mark.parametrize("s,ctas,nst", [(2, 0, 3), (10, 0, 3), (10, 1, 3), (24, 5, 2), (384, 0, 3), (384, 77, 3)])
def test_fwd4_schedules(s: int, ctas: int, nst: int) -> None:
    """odd s-pair counts (one paired tile has a single live consumer), any grid size, both ring depths"""
    _check(192, s, ctas, nst, True)
