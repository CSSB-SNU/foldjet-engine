"""``FJE_TRIATTN_KVSPLIT`` (opt-in): the granule-16 key-side backward with a masked 128-key last tile (no 64-key tail tasks) and, at 1, the last partial wave cut into one-row tasks
(``triattn_bwd_ugs_sm90.cu``). dK / dV are the same ordered sums per (row, key): the module's output, input gradient and every parameter gradient equal the plain granule-16
route bit for bit, and stay within the float64 tolerance of the existing fine-granule tests."""

import pytest
import torch

from foldjet_engine import _switches
from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up
from foldjet_engine.modules.triangle import TriangleAttention

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _step(m, x, dy, mask):
    xi = x.clone().requires_grad_(True)
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16):
        y = m(xi, mask=mask)
    y.backward(dy)
    return [y.detach(), xi.grad, *(p.grad for p in m.parameters() if p.grad is not None)]


# (L, B): (240, 1) 960 tasks / 132 SMs -> 36 one-row halves; (208, 1) 832 -> 40; (272, 1) 1632 -> 48; (160, 1) 640 -> rem 112 (no cut); (144, 2) 1152 -> rem 96 (no cut); (80, 1) one key tile
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize(("L", "B"), [(240, 1), (208, 1), (272, 1), (160, 1), (144, 2), (80, 1)])
def test_kvsplit_equals_the_plain_fine_route_bit_for_bit(L: int, B: int, starting: bool) -> None:
    _needs_h100()
    torch.manual_seed(0)
    m = TriangleAttention(128, 4, starting=starting, master_weights=True, backend="cuda", p_drop=0.0).cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    g = torch.Generator(device="cuda").manual_seed(L)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 5 :] = False
    ref = None
    for mode in ("0", "2", "1"):
        with up.fine_granule(), _switches.override(FJE_TRIATTN_KVSPLIT=mode):
            out = _step(m, x, dy, mask)
        torch.cuda.synchronize()
        if ref is None:
            ref = out
            continue
        for a, b in zip(out, ref, strict=True):
            assert torch.equal(a, b), f"KVSPLIT={mode} differs from the plain route (max abs {(a.float() - b.float()).abs().max().item():.3e})"
