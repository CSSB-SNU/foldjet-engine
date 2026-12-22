"""H100 TriangleAttention training with no parameter requiring grad (a design run descends the input only): the fused backward does not run
the weight-gradient kernels and the input gradient is the one a full backward gives (bitwise: the kernels that make it are the same)."""

import pytest
import torch

from foldjet_engine.kernels.integrations import triattn_h100_sm90 as tri
from foldjet_engine.modules.triangle import TriangleAttention

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [128, 192, 320])
def test_input_gradient_unchanged_without_weight_gradients(starting: bool, L: int) -> None:
    _needs_h100()
    torch.manual_seed(0)
    m = TriangleAttention(128, 4, starting=starting, master_weights=True, backend="cuda", p_drop=0.0).cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    g = torch.Generator(device="cuda").manual_seed(L)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 37 :] = False

    def run() -> torch.Tensor:
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16):
            y = m(xi, mask=mask)
        y.backward(dy)
        return xi.grad

    full = run()  # the parameters want gradients
    assert all(p.grad is not None for p in m.parameters())
    m.requires_grad_(False)
    m.zero_grad(set_to_none=True)
    assert tri.FUSED_NOWG
    frozen = run()
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(frozen, full)
