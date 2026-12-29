"""TriangleAttentionAF2's update-only form (``forward(pair, mask, residual=False)``) on the H100: the same function minus the residual
add, the update resolved to its own magnitude, ``dpair`` of the update alone, parameter gradients unchanged, a dead instance's zeros,
and a refusal (never a silent ``pair + update``) where a backend has no such form."""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.modules.triangle import TriangleAttention, TriangleAttentionAF2

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

WIDTHS = [(128, 4), (64, 4)]
BACKENDS = ["pytorch", "cuda", "triton"]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _make(d: int, heads: int, starting: bool, seed: int) -> TriangleAttentionAF2:
    g = torch.Generator().manual_seed(seed)
    m = TriangleAttention(d, heads, d_hidden=d, starting=starting, p_drop=0.0, model="af2")
    assert isinstance(m, TriangleAttentionAF2)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (0.3 if p.dim() > 1 else 0.2))
    return m


def _bf16(m: TriangleAttentionAF2, backend: str) -> TriangleAttentionAF2:
    m = m.cuda().to(torch.bfloat16)
    m.set_backend(backend)
    return m


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d,heads", WIDTHS)
def test_triattn_af2_residual_false_returns_the_update(d: int, heads: int, backend: str, starting: bool) -> None:
    """Adding ``pair`` back in fp32 reproduces the residual forward to bf16's own rounding."""
    _needs_h100()
    torch.manual_seed(0)
    m = _bf16(_make(d, heads, starting, 3), backend)
    x = torch.randn(1, 215, 215, d, device="cuda", dtype=torch.bfloat16) * 0.6
    with torch.no_grad():
        full = m(x, None)
        update = m(x, None, residual=False)
    assert m.backend == backend and m.unsupported(x, None, residual=False) is None
    assert update.dtype == x.dtype and float(update.float().abs().max()) > 0.0
    scale = max(float(full.float().abs().max()), 1e-30)
    assert float((update.float() + x.float() - full.float()).abs().max()) / scale < 1e-2


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_triattn_af2_residual_false_resolves_a_small_update(backend: str, starting: bool) -> None:
    """The reason the flag exists. LayerNorm is scale-invariant, so a large carrier leaves the update the same size and only grows
    ulp(|x|): the update returned on its own must beat the one recovered as (x + update) - x, against fp64.

    The per-block gain is MODEST at moderate carriers and grows with them. Measured on the released evoformer ending node (L 215),
    ratio of the recovered error to the direct error at carriers 1 / 8 / 40 / 200: cuda 1.00 / 1.02 / 1.51 / 5.86, triton 1.02 / 1.04 /
    1.45 / 5.22 -- 1.5x at 40x, not the 5.9x asserted here at 200x. The direct error floors at the kernel's own bf16 error. The pytorch
    backend is a control for the statements, not a kernel under test (3.34 at 200x), so it is not asserted on."""
    _needs_h100()
    torch.manual_seed(0)
    gold = _make(128, 4, starting, 4).double().cuda()
    gold.set_backend("pytorch")
    xb = (torch.randn(1, 215, 215, 128, device="cuda", dtype=torch.float32) * 0.6 * 200.0).to(torch.bfloat16)
    mb = _bf16(_make(128, 4, starting, 4), backend)
    with torch.no_grad():
        want = gold(xb.double(), None, residual=False)  # the exact update OF THE BF16 INPUT
        direct = mb(xb, None, residual=False).double()
        recovered = mb(xb, None).double() - xb.double()

    def err(got: torch.Tensor) -> float:
        return float((got - want).pow(2).mean().sqrt())

    assert err(direct) < err(recovered) / 4, f"direct {err(direct):.3e} vs recovered {err(recovered):.3e}"


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("d,heads", WIDTHS)
def test_triattn_af2_cuda_residual_false_gradient(d: int, heads: int, starting: bool) -> None:
    """``dpair`` is the update's own gradient (the residual form's is this plus the cotangent); parameter gradients are equal."""
    _needs_h100()
    torch.manual_seed(0)
    cot = torch.randn(1, 215, 215, d, device="cuda", dtype=torch.bfloat16) * 0.1
    x0 = torch.randn(1, 215, 215, d, device="cuda", dtype=torch.bfloat16) * 0.6
    grads = {}
    for residual in (True, False):
        m = _bf16(_make(d, heads, starting, 5), "cuda")
        x = x0.clone().requires_grad_(True)
        m(x, None, residual=residual).backward(cot)
        grads[residual] = (x.grad.detach().float(), {k: p.grad.detach().float() for k, p in m.named_parameters()})
    dx_res, gp_res = grads[True]
    dx_upd, gp_upd = grads[False]
    scale = max(float(dx_res.abs().max()), 1e-30)
    assert float((dx_upd + cot.float() - dx_res).abs().max()) / scale < 2e-2
    for key, g in gp_res.items():
        assert torch.equal(g, gp_upd[key]), key


def test_triattn_af2_residual_false_dead_instance_is_zeros() -> None:
    _needs_h100()
    m = _bf16(_make(128, 4, True, 6), "cuda").eval()  # a dead instance short-circuits at inference only
    m.dead = True
    x = torch.randn(1, 128, 128, 128, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(m(x, None, residual=False), torch.zeros_like(x))
        assert torch.equal(m(x, None), x)


def test_triattn_other_variants_refuse_the_update_only_form() -> None:
    _needs_h100()
    """A class without the form says so through ``unsupported``; the call never returns ``pair + update`` in its place."""
    m = TriangleAttention(128, 4, d_hidden=128, starting=True, p_drop=0.0, model="af3")
    for backend in ("cuda", "triton"):
        m.set_backend(backend)
        x = torch.zeros(1, 128, 128, 128, dtype=torch.bfloat16, device="cuda")
        assert "no update-only form" in (m.unsupported(x, None, residual=False) or "")


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("d,heads", WIDTHS)
def test_triattn_af2_frozen_weights_skip_the_parameter_gradients(d: int, heads: int, starting: bool) -> None:
    """A design run descends the pair only: with no parameter requiring grad the backward skips every weight gradient and ``dpair`` is
    bit-identical to the one computed next to them."""
    _needs_h100()
    torch.manual_seed(0)
    x0 = torch.randn(1, 215, 215, d, device="cuda", dtype=torch.bfloat16) * 0.6
    cot = torch.randn_like(x0) * 0.1
    dx = {}
    for frozen in (False, True):
        m = _make(d, heads, starting, 8).cuda()  # fp32 masters under a bf16 activation (the connector's form)
        m.set_backend("cuda")
        for p in m.parameters():
            p.requires_grad_(not frozen)
        x = x0.clone().requires_grad_(True)
        m(x, None, residual=False).backward(cot)
        dx[frozen] = x.grad.detach().clone()
        for p in m.parameters():
            assert (p.grad is None) == frozen
    assert torch.equal(dx[False], dx[True])
