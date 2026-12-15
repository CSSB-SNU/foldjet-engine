"""PWA inference at N % 128 == 64 on H100: the tail-row kernels (pwa_fwd_odd.cu below N 512, pwa_gateout_odd.cu from 512) against the padded
pwa_fwd3 / pwa_gateout they replace.

The paired tail tile and the full tiles run pwa_fwd3's / pwa_gateout's arithmetic: bit-identical.  The split tail tile (N 192 / 448) sums the
heads of the tail rows as (h0..h3) + (h4..h7): the full rows stay bit-identical and the tail rows differ by at most one bf16 rounding step.
"""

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


@needs_h100
@pytest.mark.parametrize("n", [192, 320, 448])
@pytest.mark.parametrize("s", [2, 4, 6, 12, 260])
def test_fwd_odd_matches_fwd3(n: int, s: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    w16, v, y, wg, wo, m = _inputs(n, s)
    ref, _ = k["fwd3"].pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)
    cs, pair = P._odd_fwd_mode(n, s)
    out = k["fwd_odd"].pwa_fwd_odd(w16, v, y, wg, wo, m, cs, pair, 0)
    assert torch.equal(out[:, : n - 64], ref[:, : n - 64])
    if pair:
        assert torch.equal(out, ref)
    else:
        tail = (out[:, n - 64 :].float() - ref[:, n - 64 :].float()).abs()
        assert float(tail.max()) <= 2.0 ** -7 * float(ref.float().abs().max())
    # both tail forms, whatever the mode: the other one on the same inputs
    for c2, p2 in ((1, False), (1, s % 4 == 0)):
        o2 = k["fwd_odd"].pwa_fwd_odd(w16, v, y, wg, wo, m, c2, p2, 0)
        assert torch.equal(o2[:, : n - 64], ref[:, : n - 64])
        if p2:
            assert torch.equal(o2, ref)


@needs_h100
@pytest.mark.parametrize("n", [576, 704, 832])
@pytest.mark.parametrize("s", [4, 12, 260])
def test_gateout_odd_matches_gateout(n: int, s: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    _, v, y, wg, wo, m = _inputs(n, s)
    o = torch.randn(H, n, s * C, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)).bfloat16()
    ref = k["gateout"].pwa_gateout(o, y, wg, wo, m, 1, 4, None, 1.0)
    out = k["gateout_odd"].pwa_gateout_odd(o, y, wg, wo, m, 1, 4, None, 1.0)
    assert torch.equal(out, ref)
