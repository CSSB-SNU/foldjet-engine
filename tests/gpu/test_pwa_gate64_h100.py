"""PWA gate / out pass and key contraction on H100 at every multiple of 64: the native 64-row kernel (pwa_gate64_sm90.cu) against pwa_gateout (N % 128 == 0) /
pwa_gateout_odd (N % 128 == 64), and the cuBLASLt picks of pwa_lt against torch.bmm.  Both are bit-identical by construction."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")

H, C, D = 8, 32, 64


@needs_h100
@pytest.mark.parametrize("n", [128, 192, 320, 512, 576, 640, 704, 832, 896])
@pytest.mark.parametrize("s", [4, 12, 260])
@pytest.mark.parametrize("drop", [False, True])
def test_gate64_matches_shipped_kernels(n: int, s: int, drop: bool) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*shape):
        return (torch.randn(*shape, device="cuda", generator=g) * 0.5).bfloat16()

    o, y, m, wg, wo = r(H, n, s * C), r(s, n, D), r(s, n, D), r(H * C, D), r(D, H * C)
    dm, sc = ((r(n, D) > 0).bfloat16(), 1.25) if drop else (None, 1.0)
    if n % 128 == 0:
        ref = k["gateout"].pwa_gateout(o, y, wg, wo, m, 1, 4, dm, sc)
    else:
        ref = k["gateout_odd"].pwa_gateout_odd(o, y, wg, wo, m, 1, 4, dm, sc)
    assert torch.equal(k["gate64"].pwa_gate64(o, y, wg, wo, m, 1, 4, dm, sc), ref)


@needs_h100
def test_gate64_n64() -> None:
    """N 64 (no shipped kernel): against the fp32 reference of the same arithmetic."""
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k()
    s = 8
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*shape):
        return (torch.randn(*shape, device="cuda", generator=g) * 0.5).bfloat16()

    o, y, m, wg, wo = r(H, 64, s * C), r(s, 64, D), r(s, 64, D), r(H * C, D), r(D, H * C)
    out = k["gate64"].pwa_gate64(o, y, wg, wo, m, 1, 4, None, 1.0).float()
    gate = torch.sigmoid((y.float() @ wg.float().T).view(s, 64, H, C))  # [s, i, h, c]
    oo = o.float().view(H, 64, s, C).permute(2, 1, 0, 3)  # [s, i, h, c]
    ref = m.float() + ((oo * gate).reshape(s, 64, H * C) @ wo.float().T)
    assert float((out - ref).abs().max()) < 0.05 * float(ref.abs().max())


@needs_h100
@pytest.mark.parametrize("key", [(576, 12288), (832, 12288), (896, 16384), (768, 12288)])
def test_lt_bmm_bit_equal(key: tuple[int, int]) -> None:
    from foldjet_engine.kernels.integrations import pwa_lt as L

    n, sc = key
    assert key in L.LT_PWA
    g = torch.Generator(device="cuda").manual_seed(0)
    w = torch.softmax(torch.randn(H, n, n, device="cuda", generator=g), -1).bfloat16()
    v = torch.randn(H, n, sc, device="cuda", generator=g).bfloat16()
    assert torch.equal(L.bmm(w, v), torch.bmm(w, v))
    # twice in a row (the workspace counter is re-zeroed per call) and under a CUDA graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = L.bmm(w, v)
    for _ in range(3):
        graph.replay()
        assert torch.equal(o, torch.bmm(w, v))
