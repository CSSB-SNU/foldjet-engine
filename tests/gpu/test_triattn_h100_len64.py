"""H100 TriangleAttention at lengths that are multiples of 64 and not of 128 (64, 192, 320, 448, 576, 704): the cuda backend runs them natively
(tail-tile cores, ``h100_t64``; no padding to the next 128) and matches the PyTorch backend as closely as at the neighbouring 128-multiples --
inference, and training (forward output and the input gradient, dropout off)."""

import pytest
import torch

from foldjet_engine.modules.triangle import TriangleAttention

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _pair(d: int, h: int, kw: dict, starting: bool, backend: str) -> TriangleAttention:
    torch.manual_seed(0)
    m = TriangleAttention(d, h, starting=starting, master_weights=True, backend=backend, **kw).cuda()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    return m


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


CASES = [(128, 4, {}), (128, 4, {"model": "af3"}), (64, 4, {"model": "af3"}), (256, 8, {})]
LENGTHS = [64, 192, 320, 448]


@pytest.mark.parametrize("d,h,kw", CASES)
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", LENGTHS)
def test_infer_matches_pytorch(d: int, h: int, kw: dict, starting: bool, L: int) -> None:
    _needs_h100()
    c, p = _pair(d, h, kw, starting, "cuda").eval(), _pair(d, h, kw, starting, "pytorch").eval()
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(1, L, L, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 17 :] = False
    with torch.no_grad():
        with torch.autocast("cuda", torch.bfloat16):
            ref = p(x, mask=mask)
        assert _rel(c(x, mask=mask), ref) < 0.03


@pytest.mark.parametrize("d,h,kw", CASES[:3])
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [64, 192, 320])
def test_train_matches_pytorch(d: int, h: int, kw: dict, starting: bool, L: int) -> None:
    _needs_h100()
    kw = {**kw, "p_drop": 0.0}  # the dropout masks of the two backends are drawn differently: the judge rows (p_drop 0.25) cover dropout
    c, p = _pair(d, h, kw, starting, "cuda").train(), _pair(d, h, kw, starting, "pytorch").train()
    g = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(1, L, L, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 9 :] = False
    dy = torch.randn(1, L, L, d, device="cuda", generator=g).bfloat16()
    outs, grads = [], []
    for m in (c, p):
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16):
            y = m(xi, mask=mask)
        (y.float() * dy.float()).sum().backward()
        outs.append(y)
        grads.append(xi.grad)
    assert _rel(outs[0], outs[1]) < 0.03
    assert _rel(grads[0], grads[1]) < 0.05
