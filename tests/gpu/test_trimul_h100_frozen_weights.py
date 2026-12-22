"""H100 TriMul training (D128, one direction) with no parameter requiring grad (a design run descends the pair only): B1 and B7 run their
``*_nowg`` members (no weight, LayerNorm-affine or bias gradient is made, no partial buffers, no reduction) and the input gradient is the one
a full backward gives, bit for bit (the derivative planes, the ring and the consumers are the same instructions)."""

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_single
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


@pytest.mark.parametrize("model", [None, "af2"])
@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("length", [128, 192, 256])
def test_input_gradient_unchanged_without_weight_gradients(
    length: int, outgoing: bool, master: bool, model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _needs_h100()
    torch.manual_seed(0)
    kw = {"model": model} if model else {}
    m = TriangleMultiplication(128, d_hidden=128, outgoing=outgoing, p_drop=0.0, master_weights=master, backend="cuda", **kw).cuda().train()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() > 1:
                p.normal_(0, 128**-0.5)
            elif name.endswith(("ln_pair.weight", "ln_out.weight")):
                p.normal_(1.0, 0.05)
            else:
                p.normal_(0.0, 0.3)
    g = torch.Generator(device="cuda").manual_seed(length)
    x = torch.randn(1, length, length, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, length, length, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[0, length - 29 :] = False

    def run() -> torch.Tensor:
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16):
            y = m(xi, mask)
        y.backward(dy)
        return xi.grad

    full = run()  # the parameters want gradients
    assert all(p.grad is not None for p in m.parameters())
    m.requires_grad_(False)
    m.zero_grad(set_to_none=True)
    assert h100_single.FROZEN_BWD
    monkeypatch.setattr(h100_single, "FROZEN_AF2", True)  # the AlphaFold 2 members are opt-in
    calls = []
    real = h100_single.Plan

    class Spy(real):
        def __init__(self, *a, **k):
            if k.get("saved") is not None:  # the backward Plan (the forward one has no saved tensors)
                calls.append(k.get("frozen", False))
            super().__init__(*a, **k)

    monkeypatch.setattr(h100_single, "Plan", Spy)
    frozen = run()
    assert calls and all(calls)  # every backward Plan of the frozen run was the frozen one
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(frozen, full)


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("length", [192, 215, 256])
def test_b200style_input_gradient_unchanged_without_weight_gradients(length: int, outgoing: bool, master: bool, monkeypatch) -> None:
    """The B200-style schedule (D 256, hidden 256: ESMFold2's pair stack): no weight-gradient GEMM, no xn emission, dx bit for bit."""
    _needs_h100()
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as BS

    torch.manual_seed(0)
    m = TriangleMultiplication(256, d_hidden=256, outgoing=outgoing, p_drop=0.0, master_weights=master, backend="cuda").cuda().train()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() > 1:
                p.normal_(0, 256**-0.5)
            elif name.endswith(("ln_pair.weight", "ln_out.weight")):
                p.normal_(1.0, 0.05)
            else:
                p.normal_(0.0, 0.3)
    g = torch.Generator(device="cuda").manual_seed(length)
    x = torch.randn(1, length, length, 256, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, length, length, 256, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[0, length - 29 :] = False

    def run() -> torch.Tensor:
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16):
            y = m(xi, mask)
        y.backward(dy)
        return xi.grad

    full = run()
    assert all(p.grad is not None for p in m.parameters())
    m.requires_grad_(False)
    m.zero_grad(set_to_none=True)
    wgrad_flags = []
    real = BS.backward

    def spy(*a, **k):
        wgrad_flags.append(a[10] if len(a) > 10 else k.get("wgrad", True))
        return real(*a, **k)

    monkeypatch.setattr(BS, "backward", spy)
    frozen = run()
    assert wgrad_flags and not any(wgrad_flags)  # the schedule's backward ran, without weight gradients
    assert all(p.grad is None for p in m.parameters())
    assert torch.equal(frozen, full)
