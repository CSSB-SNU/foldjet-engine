"""H100: the pair ops at a length that is not a multiple of the kernels' granule -- a binder design runs 215 tokens and
backpropagates every step.

- ``TriangleAttentionAF2`` (AlphaFold 2's gate / out-projection biases on the engine's bias orientation) trains on the width-generic
  sm90 kernels at any L: the integration already zero-pads the pair to a multiple of 128, masks the padded keys and cuts the padded
  rows off, so the real block's forward, input gradient and parameter gradients are the same numbers the padded-by-the-caller call
  gives, bit for bit.
- ``TriangleMultiplication`` trains at any L through ``trimul_h100.update_padded`` (the same construction, at the TriMul granule),
  at d_pair 128 (the AlphaFold 2 evoformer width) and 256 (ESMFold2's pair update).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleAttention, TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _grads(module, pair, cot, mask):
    x = pair.clone().requires_grad_(True)
    y = module(x, mask)
    y.backward(cot)
    g = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    for p in module.parameters():
        p.grad = None
    return y.detach().clone(), x.grad.detach().clone(), g


def _padded_by_the_caller(module, pair, cot, mask, granule):
    """What a caller that pads to ``granule`` itself would get for the real block."""
    L = pair.shape[1]
    lp = -(-L // granule) * granule
    x = F.pad(pair, (0, 0, 0, lp - L, 0, lp - L)).contiguous()
    c = F.pad(cot, (0, 0, 0, lp - L, 0, lp - L)).contiguous()
    keep = torch.zeros(pair.shape[0], lp, dtype=torch.bool, device=pair.device)
    keep[:, :L] = True if mask is None else mask
    xr = x.clone().requires_grad_(True)
    y = module(xr, keep)
    y.backward(c)
    g = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    for p in module.parameters():
        p.grad = None
    return y.detach()[:, :L, :L].contiguous(), xr.grad.detach()[:, :L, :L].contiguous(), g


def _err(a, b):
    return float((a.double() - b.double()).abs().max())


@pytest.mark.parametrize("starting", [True, False])
def test_af2_triangle_attention_trains_at_215(starting: bool) -> None:
    _needs_h100()
    L, C = 215, 128
    torch.manual_seed(0)
    m = TriangleAttention(C, 4, d_hidden=C, starting=starting, p_drop=0.0, model="af2", master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    assert m.to_gate.bias is not None and m.to_out.bias is not None
    pair = torch.randn(1, L, L, C, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn(1, L, L, C, device="cuda", dtype=torch.bfloat16) * 0.1
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")

    assert m._cuda_route(pair.clone().requires_grad_(True), mask)[0] == "sm90"
    y, dx, gp = _grads(m, pair, cot, mask)
    yp, dxp, gpp = _padded_by_the_caller(m, pair, cot, mask, 128)
    assert _err(y, yp) == 0.0
    assert _err(dx, dxp) == 0.0
    for k in gp:
        assert _err(gp[k], gpp[k]) == 0.0, k

    # and against the module's own fp32 reference
    ref = TriangleAttention(C, 4, d_hidden=C, starting=starting, p_drop=0.0, model="af2", backend="pytorch").cuda().float()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            p.copy_(m.get_parameter(n).float())
    yr, dxr, _gr = _grads(ref, pair.float(), cot.float(), mask)
    scale = yr.abs().max().item()
    assert _err(y, yr) < 2e-2 * scale
    assert _err(dx, dxr) < 5e-2 * dxr.abs().max().item()

    # inference at the same length takes the width-generic sm90 kernels, not h100_dh (``sm90_any_length``)
    assert m.sm90_any_length is True
    with torch.no_grad():
        assert m._cuda_route(pair, mask)[0] == "sm90"
        yi = m(pair, mask)
        yip = m(F.pad(pair, (0, 0, 0, 128 - L % 128, 0, 128 - L % 128)),
                torch.cat([mask, torch.zeros(1, 128 - L % 128, dtype=torch.bool, device="cuda")], 1))[:, :L, :L]
        ri = ref(pair.float(), mask)
    assert _err(yi, yip) == 0.0
    assert _err(yi, ri) < 2e-2 * ri.abs().max().item()


@pytest.mark.parametrize("d_pair", [128, 256])
def test_trimul_trains_at_215_through_the_padded_route(d_pair: int) -> None:
    _needs_h100()
    L = 215
    torch.manual_seed(0)
    m = TriangleMultiplication(d_pair, d_hidden=d_pair, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    pair = torch.randn(1, L, L, d_pair, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn(1, L, L, d_pair, device="cuda", dtype=torch.bfloat16) * 0.1
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")

    from foldjet_engine.kernels.integrations import trimul_h100
    from foldjet_engine.modules.triangle import _trimul_cuda_route

    with torch.enable_grad():
        route = _trimul_cuda_route(m, pair.clone().requires_grad_(True), mask, 0.0, bidirectional=False)[0]
    assert route == "train_padded"
    assert trimul_h100.training_pad(L) == 256

    y, dx, gp = _grads(m, pair, cot, mask)
    yp, dxp, gpp = _padded_by_the_caller(m, pair, cot, mask, trimul_h100.TRAINING_GRANULE)
    assert _err(y, yp) == 0.0
    assert _err(dx, dxp) == 0.0
    # The parameter gradients are sums over every token of the call.  The row-padded form (d_pair 256: R x Lp planes, not
    # Lp x Lp) sums the same terms in another order, so they are judged against the fp64 reference -- the accuracy standard --
    # and must sit as close to it as the square padding does.  (At d_pair 128 the route is the square one and they are equal.)
    ref64 = TriangleMultiplication(d_pair, d_hidden=d_pair, outgoing=True, p_drop=0.0, backend="pytorch").cuda().double()
    with torch.no_grad():
        for n, p in ref64.named_parameters():
            p.copy_(m.get_parameter(n).double())
    _, _, gr64 = _grads(ref64, pair.double(), cot.double(), mask)
    for k in gp:
        rms = lambda a, b: float((a.double() - b.double()).pow(2).mean().sqrt())  # noqa: E731
        scale = float(gr64[k].pow(2).mean().sqrt())
        assert rms(gp[k], gr64[k]) <= 1.1 * rms(gpp[k], gr64[k]) + 1e-3 * scale, k
        assert _err(gp[k], gpp[k]) <= 1e-3 * float(gr64[k].abs().max()), k

    ref = TriangleMultiplication(d_pair, d_hidden=d_pair, outgoing=True, p_drop=0.0, backend="pytorch").cuda().float()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            p.copy_(m.get_parameter(n).float())
    yr, dxr, _ = _grads(ref, pair.float(), cot.float(), mask)
    assert _err(y, yr) < 2e-2 * yr.abs().max().item()
    assert _err(dx, dxr) < 5e-2 * dxr.abs().max().item()


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("residual", [True, False])
def test_af2_triangle_attention_reference_takes_a_bf16_pair_next_to_fp32_masters(starting: bool, residual: bool) -> None:
    """The ``pytorch`` backend is the control every update-only measurement is compared against, and with fp32 master matrices under a
    bf16 pair it used to raise ``expected mat1 and mat2 to have the same dtype: BFloat16 != float`` -- it was the one backend of the
    class not wrapped in :func:`master_autocast`. It must run, and run the projections in bf16 exactly as an explicit autocast does
    (so it is the same statements as the other backends', not a different computation)."""
    _needs_h100()
    L, C = 64, 128
    torch.manual_seed(0)
    m = TriangleAttention(C, 4, d_hidden=C, starting=starting, p_drop=0.0, model="af2", master_weights=True, backend="pytorch").cuda()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    pair = torch.randn(1, L, L, C, device="cuda", dtype=torch.bfloat16) * 0.5
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")

    y = m(pair, mask, residual=residual)
    assert y.dtype == torch.bfloat16 and y.shape == pair.shape

    with torch.autocast("cuda", dtype=torch.bfloat16):  # what master_autocast is meant to supply, written out
        expected = m._residual(pair, mask, None, residual)
    assert torch.equal(y, expected)
