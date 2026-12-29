"""H100: the one-direction D128 TriMul training path at multiples of 64 (``trimul_h100.D128_GRANULE_64``).

The native D128 kernels (K1 / save-K3 / B1 / B7 and the plane contractions) were only reachable at multiples of 128: a design bucket
of 64 tokens (L 192 / 320 / 448 / 576) ran padded to the next multiple of 128 (``update_padded``: pad + cut copies, 1.8-1.6x the
device time). At a multiple of 64 the kernels read the pair unpadded. Judged here:

- the route: L % 64 == 0 trains directly ("train"), any other length pads to the 64 grid ("train_padded", ``training_pad(L, 64)``);
- the forward and the input gradient equal the padded-to-the-128-grid run bit for bit (a partly masked pair included);
- every parameter gradient (sums over all tokens, another tile count = another fp32 accumulation order) sits as close to the float64
  reference as the padded run does (rms / max);
- B = 2 samples take the same kernels.
"""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication, _trimul_cuda_route

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _run(module, pair, cot, keep, granule64):
    old = (trimul_h100.D128_GRANULE_64, trimul_h100.D64_GRANULE_64)
    trimul_h100.D128_GRANULE_64 = trimul_h100.D64_GRANULE_64 = granule64
    try:
        x = pair.clone().requires_grad_(True)
        route = _trimul_cuda_route(module, x, keep, 0.0, bidirectional=False)[0]
        y = module(x, keep)
        y.backward(cot)
    finally:
        trimul_h100.D128_GRANULE_64, trimul_h100.D64_GRANULE_64 = old
    grads = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    for p in module.parameters():
        p.grad = None
    return route, y.detach().clone(), x.grad.detach().clone(), grads


def _stats(a, ref):
    d = a.double() - ref.double()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


@pytest.mark.parametrize("width", [128, 64])
@pytest.mark.parametrize(
    "length,batch,partial_mask,route",
    [(192, 1, False, "train"), (192, 1, True, "train"), (320, 1, True, "train"), (448, 1, False, "train"), (192, 2, True, "train"),
     (170, 1, True, "train_padded"), (215, 1, True, "train_padded")],
)
def test_train_at_the_64_grid_equals_the_128_grid_padding(width, length, batch, partial_mask, route):
    _needs_h100()
    torch.manual_seed(0)
    keep = torch.ones(batch, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
        keep[:, 3] = False
    for outgoing in (True, False):
        module = TriangleMultiplication(d_pair=width, d_hidden=width, outgoing=outgoing, p_drop=0.0, master_weights=True, backend="cuda").cuda()
        with torch.no_grad():
            randomize(module, torch.Generator(device="cuda").manual_seed(1))
        pair = torch.randn(batch, length, length, width, device="cuda", dtype=torch.bfloat16) * 0.5
        cot = torch.randn_like(pair) * 0.1

        r_new, y1, dx1, g1 = _run(module, pair, cot, keep, True)
        r_old, y0, dx0, g0 = _run(module, pair, cot, keep, False)
        assert r_new == route, r_new
        assert r_old == ("train" if length % 128 == 0 else "train_padded"), r_old
        if route == "train_padded":
            assert trimul_h100.training_pad(length, 64) == -(-length // 64) * 64
        assert y1.is_contiguous() and y1.shape == pair.shape
        assert torch.equal(y0, y1), _stats(y0, y1)
        assert torch.equal(dx0, dx1), _stats(dx0, dx1)

        ref = TriangleMultiplication(width, d_hidden=width, outgoing=outgoing, p_drop=0.0, backend="pytorch").cuda().double()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                p.copy_(module.get_parameter(n).double())
        x64 = pair.double().requires_grad_(True)
        y64 = ref(x64, keep)
        y64.backward(cot.double())
        rms_y, max_y = _stats(y1, y64.detach())
        rms_dx, max_dx = _stats(dx1, x64.grad)
        scale_y, scale_dx = float(y64.detach().pow(2).mean().sqrt()), float(x64.grad.pow(2).mean().sqrt())
        print(f"D{width} L{length} B{batch} out={outgoing}: y rms {rms_y:.3e} max {max_y:.3e} (scale {scale_y:.3e}); dx rms {rms_dx:.3e} max {max_dx:.3e} (scale {scale_dx:.3e})")
        assert rms_y < 2e-2 * scale_y
        assert rms_dx < 5e-2 * scale_dx
        assert g0.keys() == g1.keys()
        for k, p in ref.named_parameters():
            if p.grad is None:
                continue
            e1, e0 = _stats(g1[k], p.grad), _stats(g0[k], p.grad)
            scale = float(p.grad.pow(2).mean().sqrt())
            print(f"   grad {k}: new rms {e1[0]:.3e} max {e1[1]:.3e}; 128-grid padding rms {e0[0]:.3e} max {e0[1]:.3e}; scale {scale:.3e}")
            assert e1[0] <= 1.1 * e0[0] + 1e-3 * scale, k
            assert e1[1] <= 1.1 * e0[1] + 1e-3 * float(p.grad.abs().max()), k


@pytest.mark.parametrize("width", [128, 64])
def test_row_dropout_at_the_64_grid_equals_the_128_grid_padding(width):
    """p_drop > 0 (not a design setting, but the same route): the caller's row-dropout draw reaches the 64-grid kernels as it reaches the
    padded ones, so with the same generator state the outputs agree bit for bit."""
    _needs_h100()
    length = 192
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    keep[:, length - 5 :] = False
    module = TriangleMultiplication(d_pair=width, d_hidden=width, outgoing=True, p_drop=0.25, master_weights=True, backend="cuda").cuda()
    module.train()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    pair = torch.randn(1, length, length, width, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn_like(pair) * 0.1
    outs = []
    for flag in (True, False):
        torch.manual_seed(5)
        outs.append(_run(module, pair, cot, keep, flag))
    (r1, y1, dx1, g1), (r0, y0, dx0, g0) = outs
    assert (r1, r0) == ("train", "train_padded")
    assert torch.equal(y0, y1)
    assert torch.equal(dx0, dx1)
    for k in g0:
        assert float((g0[k].double() - g1[k].double()).abs().max()) <= 1e-3 * float(g0[k].double().abs().max()), k
