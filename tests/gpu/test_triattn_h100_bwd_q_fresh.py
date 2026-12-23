"""H100 TriangleAttention training at lengths that are multiples of 128: the query-side backward's dbias slabs written by their first group
(``FRESH_DBIAS``, summed by one kernel) and the L2 eviction hints of its loads / reduces (``TB_L2H``), the backward reading the forward's
weight packs (``SHARE_PACK``): input and parameter gradients against float64 PyTorch, no worse than the zero-filled slabs, bitwise
reproducible, and the frozen-weights form equal to the full backward's input gradient."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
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


def _run(m, x, mask, dy, dt):
    xi = x.detach().clone().to(dt).requires_grad_(True)
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=dt == torch.bfloat16):
        y = m(xi, mask=mask)
    y.backward(dy.to(y.dtype))
    return y.detach(), [xi.grad, *(p.grad for p in m.parameters() if p.grad is not None)]


@pytest.mark.parametrize("defs", [(), ("TB_L2H=3",), ("TB_L2H=7",)])
@pytest.mark.parametrize(
    "L, B, starting, slabs",
    [(128, 1, True, 0), (256, 1, True, 0), (256, 2, False, 8), (384, 1, False, 0), (384, 2, True, 8), (512, 1, True, 0)],
)
def test_fresh_slabs_and_l2_hints_vs_float64(defs, L: int, B: int, starting: bool, slabs: int) -> None:
    _needs_h100()
    torch.manual_seed(0)
    mk = lambda backend: _init(
        TriangleAttention(128, 4, starting=starting, master_weights=True, backend=backend, p_drop=0.0).cuda().train()
    )
    c = mk("cuda")
    torch.manual_seed(0)
    ref = mk("pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L + B)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 29 :] = False
    _, g_ref = _run(ref, x, mask, dy, torch.float64)
    saved = (hs.FRESH_DBIAS, hs.SHARE_PACK, hs.BWD_DEFS, hs.BWD_Q_SLABS)
    try:
        hs.FRESH_DBIAS, hs.SHARE_PACK, hs.BWD_DEFS, hs.BWD_Q_SLABS = False, False, (), slabs
        _, g_old = _run(c, x, mask, dy, torch.bfloat16)
        hs.FRESH_DBIAS, hs.SHARE_PACK, hs.BWD_DEFS = True, True, defs
        _, gr = _run(c, x, mask, dy, torch.bfloat16)
        _, gr2 = _run(c, x, mask, dy, torch.bfloat16)
        for p in c.parameters():
            p.requires_grad_(False)  # frozen weights: the input gradient alone (NOWG)
        xi = x.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16):
            c(xi, mask=mask).backward(dy)
    finally:
        hs.FRESH_DBIAS, hs.SHARE_PACK, hs.BWD_DEFS, hs.BWD_Q_SLABS = saved
    for a, b in zip(gr, gr2, strict=True):
        assert torch.equal(a, b)  # the slab order is fixed: a run reproduces itself
    for a, b, o in zip(gr, g_ref, g_old, strict=True):
        assert _rel(a, b) < 1.2e-2
        assert _rel(a, b) <= 1.25 * _rel(o, b) + 1e-4
    assert _rel(xi.grad, gr[0]) < 2e-3
