"""H100 D256 Transition training on a row count that is not a whole number of 128-row tiles, with ``FJE_T256_PAD128=1`` (opt-in, default off): the call runs the fused
forward and backward on zero-padded whole tiles. Rows are independent, so the valid rows of the output and of every gradient are the padded on-grid run's bit for bit,
and the route is taken only with the switch on."""

import pytest
import torch

from foldjet_engine import _switches
from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as W
from foldjet_engine.modules.transition import Transition

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) only")


def _module(master: bool, frozen: bool) -> Transition:
    torch.manual_seed(0)
    m = Transition(256, 4, master_weights=master, backend="cuda").cuda()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * p.shape[-1] ** -0.5 if p.dim() > 1 else 1 + 0.1 * torch.randn_like(p))
    if frozen:
        m.requires_grad_(False)
    return m


def _run(m: Transition, x: torch.Tensor, dy: torch.Tensor):
    xi = x.clone().requires_grad_(True)
    y = m(xi)
    y.backward(dy)
    return y.detach(), xi.grad, [None if p.grad is None else p.grad.clone() for p in m.parameters()]


def test_switch_gates_the_route() -> None:
    x = torch.empty(1, 64 * 5, 256, device="cuda", dtype=torch.bfloat16)
    assert not W.pad128_applies(256, 64 * 5)
    with _switches.override(FJE_T256_PAD128=1):
        assert W.pad128_applies(256, 64 * 5)
        assert not W.pad128_applies(256, 128 * 5)
        assert not W.pad128_applies(128, 64 * 5)
    del x


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize("rows", [64, 64 * 5, 64 * 203, 128 * 7 + 17])
def test_valid_rows_equal_the_padded_on_grid_run(rows: int, frozen: bool) -> None:
    m = _module(master=False, frozen=frozen)
    padded = -rows % 128
    x = torch.randn(1, rows, 256, device="cuda").bfloat16()
    dy = torch.randn_like(x)
    zx = torch.cat([x, torch.zeros(1, padded, 256, device="cuda", dtype=x.dtype)], 1)
    zdy = torch.cat([dy, torch.zeros(1, padded, 256, device="cuda", dtype=x.dtype)], 1)
    ry, rdx, rg = _run(m, zx, zdy)  # on-grid, whole tiles: the shipped kernels
    m.zero_grad(set_to_none=True)
    with _switches.override(FJE_T256_PAD128=1):
        y, dx, g = _run(m, x, dy)
    assert torch.equal(y, ry[:, :rows])
    assert torch.equal(dx, rdx[:, :rows])
    if not frozen:  # the padded rows add exact zeros to every weight gradient (zero dy rows)
        for a, b in zip(g, rg, strict=True):
            assert torch.equal(a, b)
