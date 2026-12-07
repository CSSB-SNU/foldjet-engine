"""H100 TriangleAttention inference: a batch element whose keys are all masked (batch padding) gives finite values, never NaN.  Every
row of such an element has a softmax row sum of 0: the 16- and 32-channel-head cores must not divide by it (they write a 0 attention
output there, as the 64-channel cores do; the PyTorch reference's dtype-minimum fill averages all keys instead -- the element is
padding, so only finiteness is required).  The other batch element keeps the bits it has when run alone."""

import pytest
import torch

from foldjet_engine.modules.triangle import TriangleAttention

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _module(d: int, h: int, kw: dict, starting: bool) -> TriangleAttention:
    torch.manual_seed(0)
    m = TriangleAttention(d, h, starting=starting, master_weights=True, backend="cuda", **kw).cuda().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    return m


CASES = [
    (128, 4, {}, 384),  # 32-channel heads
    (128, 4, {"model": "af3"}, 384),
    (256, 8, {}, 384),
    (64, 4, {}, 384),  # 16-channel heads
    (64, 4, {"model": "af3"}, 256),
    (64, 4, {}, 128),
    (128, 4, {}, 128),
]


@pytest.mark.parametrize("d,h,kw,L", CASES)
@pytest.mark.parametrize("starting", [True, False])
def test_fully_masked_element(d: int, h: int, kw: dict, L: int, starting: bool) -> None:
    _needs_h100()
    m = _module(d, h, kw, starting)
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(2, L, L, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(2, L, dtype=torch.bool, device="cuda")
    mask[0, L - 50 :] = False
    mask[1] = False  # batch padding: no key attended
    with torch.no_grad():
        y = m(x, mask)
        alone = m(x[:1].contiguous(), mask[:1].contiguous())
    assert torch.isfinite(y).all(), "NaN / inf in the output"
    assert torch.equal(y[:1], alone), "the attended element changed"
