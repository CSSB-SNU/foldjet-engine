"""H100 Transition training with no parameter requiring grad (a design run descends the input only): the D128 fused backward is built with no
weight role (``DW_REPL`` 0), makes no parameter gradient, and the input gradient is the one the full backward gives (bitwise: the input role is
the same code on the same tiles, the weight role never feeds it)."""

import pytest
import torch

from foldjet_engine.kernels.transition.cuda import fused_sm90a as F
from foldjet_engine.modules.transition import Transition

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) only")


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize(("n", "rows"), [(4, 128 * 7), (4, 192 * 192), (2, 128 * 40), (4, 128 * 1)])
def test_input_gradient_unchanged_without_weight_gradients(n: int, rows: int, master: bool) -> None:
    torch.manual_seed(0)
    m = Transition(128, n, master_weights=master, backend="cuda").cuda()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * p.shape[-1] ** -0.5 if p.dim() > 1 else 1 + 0.1 * torch.randn_like(p))
    x = torch.randn(1, rows, 128, device="cuda").bfloat16()
    dy = torch.randn_like(x)

    def run() -> torch.Tensor:
        xi = x.clone().requires_grad_(True)
        y = m(xi)
        y.backward(dy)
        return xi.grad

    full = run()  # the parameters want gradients
    assert all(p.grad is not None for p in m.parameters())
    m.requires_grad_(False)
    m.zero_grad(set_to_none=True)
    assert F.FROZEN_BWD
    frozen = run()
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(frozen, full)


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize(("d", "n", "rows"), [(256, 4, 128 * 24), (256, 2, 128 * 33), (384, 2, 128 * 12), (512, 2, 128 * 9), (64, 4, 128 * 30)])
def test_wide_input_gradient_unchanged_without_weight_gradients(d: int, n: int, rows: int, master: bool) -> None:
    """The wide chain (D 64 / 256 / 384 / 512): the weight-gradient GEMMs and their casts do not run, dx is the full backward's bit for bit
    (D 64 runs its one kernel whole, so it is the identity check)."""
    torch.manual_seed(0)
    m = Transition(d, n, master_weights=master, backend="cuda").cuda()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * p.shape[-1] ** -0.5 if p.dim() > 1 else 1 + 0.1 * torch.randn_like(p))
    x = torch.randn(1, rows, d, device="cuda").bfloat16()
    dy = torch.randn_like(x)

    def run() -> torch.Tensor:
        xi = x.clone().requires_grad_(True)
        y = m(xi)
        y.backward(dy)
        return xi.grad

    full = run()
    assert all(p.grad is not None for p in m.parameters())
    m.requires_grad_(False)
    m.zero_grad(set_to_none=True)
    frozen = run()
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(frozen, full)
