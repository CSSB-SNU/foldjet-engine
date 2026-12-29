"""H100: the row-padded TriMul training form on the unpadded pair (``trimul_h100.ROWPAD_UNPADDED``, the masked-tail K1 / K3 and the
gate / LN_in backward rows of ``h100_b200style_unpad``) computes the numbers of the pad / cut copies it replaces -- forward, input
gradient and every parameter gradient, bit for bit -- for an even length, an odd length (one padded row) and a partly masked pair,
and sits as close to a float64 reference as the padded path does (rms / max)."""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _run(module, pair, cot, keep, lp, unpadded):
    old = trimul_h100.ROWPAD_UNPADDED
    trimul_h100.ROWPAD_UNPADDED = unpadded
    try:
        x = pair.clone().requires_grad_(True)
        y = trimul_h100.update_rowpadded(module, x, keep, lp)
        y.backward(cot)
    finally:
        trimul_h100.ROWPAD_UNPADDED = old
    grads = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    for p in module.parameters():
        p.grad = None
    return y.detach().clone(), x.grad.detach().clone(), grads


def _stats(a, ref):
    d = a.double() - ref.double()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


@pytest.mark.parametrize("length,partial_mask", [(192, False), (191, False), (215, True), (170, True)])
def test_unpadded_rowpad_equals_pad_cut_copies(length, partial_mask):
    _needs_h100()
    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for outgoing in (True, False):
        module.outgoing = outgoing
        pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
        cot = torch.randn_like(pair) * 0.1
        keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
        if partial_mask:
            keep[:, length - 7 :] = False
            keep[:, 3] = False
        lp = trimul_h100.training_pad(length)
        assert trimul_h100.rowpad_training_serves(module, pair, bidirectional=False) == lp

        y0, dx0, g0 = _run(module, pair, cot, keep, lp, False)
        y1, dx1, g1 = _run(module, pair, cot, keep, lp, True)
        assert y1.is_contiguous() and y1.shape == pair.shape
        assert torch.equal(y0, y1), float((y0.double() - y1.double()).abs().max())
        assert torch.equal(dx0, dx1), float((dx0.double() - dx1.double()).abs().max())
        assert g0.keys() == g1.keys()
        for k in g0:
            assert torch.equal(g0[k], g1[k]), k

        ref = TriangleMultiplication(256, d_hidden=256, outgoing=outgoing, p_drop=0.0, backend="pytorch").cuda().double()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                p.copy_(module.get_parameter(n).double())
        x64 = pair.double().requires_grad_(True)
        y64 = ref(x64, keep)
        y64.backward(cot.double())
        rms_y, max_y = _stats(y1, y64.detach())
        rms_dx, max_dx = _stats(dx1, x64.grad)
        scale_y, scale_dx = float(y64.detach().pow(2).mean().sqrt()), float(x64.grad.pow(2).mean().sqrt())
        print(f"L{length} outgoing={outgoing} y rms {rms_y:.3e} max {max_y:.3e} (scale {scale_y:.3e}); dx rms {rms_dx:.3e} max {max_dx:.3e} (scale {scale_dx:.3e})")
        assert rms_y < 2e-2 * scale_y
        assert rms_dx < 5e-2 * scale_dx


@pytest.mark.parametrize("length", [192, 195, 208])
def test_unpadded_rowpad_frozen_weights_without_unit_scale(length):
    """The ef2inv trunk form (no parameter requires grad: the backward descends the pair only, ``wgrad`` False) and the unit dropout scale
    left out (``h100_b200style.UNPAD_NODS``: K3 and the gate backward skip their per-element ds loads, the same products): y and dx equal
    the trainable, unit-scale run's bit for bit, and sit as close to float64 as the padded path does."""
    _needs_h100()
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as B

    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    keep[:, length - 5 :] = False
    lp = trimul_h100.training_pad(length)
    for outgoing in (True, False):
        module.outgoing = outgoing
        pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
        cot = torch.randn_like(pair) * 0.1
        old = B.UNPAD_NODS
        try:
            B.UNPAD_NODS = False
            y0, dx0, _ = _run(module, pair, cot, keep, lp, True)   # trainable weights, unit dropout scale
            for p in module.parameters():
                p.requires_grad_(False)
            B.UNPAD_NODS = True
            y1, dx1, g1 = _run(module, pair, cot, keep, lp, True)   # frozen weights, no scale
        finally:
            B.UNPAD_NODS = old
            for p in module.parameters():
                p.requires_grad_(True)
        assert not g1
        assert torch.equal(y0, y1), float((y0.double() - y1.double()).abs().max())
        assert torch.equal(dx0, dx1), float((dx0.double() - dx1.double()).abs().max())
        ref = TriangleMultiplication(256, d_hidden=256, outgoing=outgoing, p_drop=0.0, backend="pytorch").cuda().double()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                p.copy_(module.get_parameter(n).double())
        x64 = pair.double().requires_grad_(True)
        y64 = ref(x64, keep)
        y64.backward(cot.double())
        rms_y, max_y = _stats(y1, y64.detach())
        rms_dx, max_dx = _stats(dx1, x64.grad)
        scale_y, scale_dx = float(y64.detach().pow(2).mean().sqrt()), float(x64.grad.pow(2).mean().sqrt())
        print(f"L{length} outgoing={outgoing} frozen y rms {rms_y:.3e} max {max_y:.3e} (scale {scale_y:.3e}); dx rms {rms_dx:.3e} max {max_dx:.3e} (scale {scale_dx:.3e})")
        assert rms_y < 2e-2 * scale_y
        assert rms_dx < 5e-2 * scale_dx
