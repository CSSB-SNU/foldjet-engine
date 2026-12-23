"""PWA inference forward, native 64-row kernel (pwa_fwd64.cu) on H100: every N % 64 == 0 against pwa_fwd3 (padded to 128 where N % 128 == 64).

The kernel runs pwa_fwd3's arithmetic on 64-row tiles (row-pair tiles at N % 128 == 0, s-pair tiles otherwise): bit-identical output.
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
@pytest.mark.parametrize("n", [64, 128, 192, 256, 320, 384, 448, 512, 576, 704, 960])
@pytest.mark.parametrize("s", [4, 8, 12, 260])
def test_fwd64_matches_fwd3(n: int, s: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    w16, v, y, wg, wo, m = _inputs(n, s)
    ref, _ = k["fwd3"].pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)
    for cs in (1, 2):
        if (s // 4) % cs:
            continue
        for row in (True, False):
            out = k["fwd64"].pwa_fwd64(w16, v, y, wg, wo, m, cs, 0, row)
            assert torch.equal(out, ref), (cs, row)


@needs_h100
@pytest.mark.parametrize("n", [64, 320])
def test_native64_dispatch(n: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    assert P._native64(k, n, 384)
    assert not P._native64(k, n, 6)  # S % 4 != 0: the previous routes
    assert P._native64(k, 448, 384) and not P._native64(k, 448, 1024)  # 448: the split route from S 1024
    for other in (128, 192, 576):  # 128-multiples: pwa_fwd3; 192 below S 512: the tail-tile kernel; from 512: the split path
        assert not P._native64(k, other, 384)
