"""H100 TriangleAttention training at lengths that are multiples of 64 and not of 128 (masked-tail kernels, ``h100_up64``), and
AttentionPairBias training at such lengths: output, input gradient and every parameter gradient against a float64 PyTorch reference,
the masked-tail path no less accurate than the padded one (same module, ``h100_up64.ENABLED`` off)."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up
from foldjet_engine.modules.attention import AttentionPairBias
from foldjet_engine.modules.triangle import TriangleAttention

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _init(m):
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    return m


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


def _run(m, x, mask, dy, dt, extra=()):
    xi = x.detach().clone().to(dt).requires_grad_(True)
    ex = [e.detach().clone().to(dt).requires_grad_(True) for e in extra]
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=dt == torch.bfloat16):
        y = m(xi, *ex, mask=mask)
    y.backward(dy.to(y.dtype))
    grads = [xi.grad, *(e.grad for e in ex), *(p.grad for p in m.parameters() if p.grad is not None)]
    return y.detach(), grads


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [192, 320, 448])
def test_triangle_attention_masked_tail_vs_float64(starting: bool, L: int) -> None:
    _needs_h100()
    torch.manual_seed(0)
    mk = lambda backend: _init(
        TriangleAttention(128, 4, starting=starting, master_weights=True, backend=backend, p_drop=0.0).cuda().train()
    )
    c = mk("cuda")
    torch.manual_seed(0)
    ref = mk("pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 37 :] = False  # a partly masked last tile
    y_ref, g_ref = _run(ref, x, mask, dy, torch.float64)
    errs = {}
    for tag, on in (("padded", False), ("native", True)):
        up.ENABLED = on
        try:
            y, gr = _run(c, x, mask, dy, torch.bfloat16)
        finally:
            up.ENABLED = True
        errs[tag] = [_rel(y, y_ref), *(_rel(a, b) for a, b in zip(gr, g_ref, strict=True))]
    for e_nat, e_pad in zip(errs["native"], errs["padded"], strict=True):
        assert e_nat < 1.2e-2, (errs, [n for n, _ in c.named_parameters()])
        assert e_nat <= 1.25 * e_pad + 1e-4


@pytest.mark.parametrize("L", [192, 320])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_attention_pair_bias_trains_off_the_128_granule(L: int, dt: torch.dtype) -> None:
    _needs_h100()
    torch.manual_seed(0)
    mk = lambda backend: _init(AttentionPairBias(384, 128, 16, master_weights=True, backend=backend).cuda().train())
    c = mk("cuda")
    torch.manual_seed(0)
    ref = mk("pytorch").double()
    assert (
        c._supports_cuda(
            torch.randn(1, L, 384, device="cuda", dtype=dt), torch.randn(1, L, L, 128, device="cuda", dtype=dt).requires_grad_(True)
        )
        is None
    )
    g = torch.Generator(device="cuda").manual_seed(L)
    s = torch.randn(1, L, 384, device="cuda", generator=g).to(dt)
    p = torch.randn(1, L, L, 128, device="cuda", generator=g).to(dt)
    dy = torch.randn(1, L, 384, device="cuda", generator=g).to(dt)
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 21 :] = False
    y_ref, g_ref = _run(ref, s, mask, dy, torch.float64, (p,))
    y, gr = _run(c, s, mask, dy, dt, (p,))
    tol = 1.2e-2 if dt == torch.bfloat16 else 4e-3
    assert _rel(y, y_ref) < tol
    for a, b in zip(gr, g_ref, strict=True):
        assert _rel(a, b) < tol
