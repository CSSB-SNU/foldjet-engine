"""H100: the one-direction D128 TriMul training form on the row-padded plane ``[1, L, Lp, 128]`` (``trimul_h100.update_rowpadded_d128``).

A caller's tight extent L (not a multiple of 64) runs L x Lp tokens through the native K1 / save-K3 / B1 / B7 and the contraction over the
real L x L block, where the square padding runs Lp x Lp. Judged here against the float64 reference (rms / max) and against the square
padding of the same call: y, dx, every parameter gradient, the frozen-weights form (dx alone), a partly masked pair, and that the default
route (flag off) stays the square padding.
"""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _stats(a, ref):
    d = a.double() - ref.double()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


def _run(module, pair, cot, keep, rowpad, frozen=False, unpad=True):
    old, old_unpad = trimul_h100.ROWPAD_D128, trimul_h100.ROWPAD_D128_UNPAD
    trimul_h100.ROWPAD_D128 = rowpad
    trimul_h100.ROWPAD_D128_UNPAD = unpad
    try:
        x = pair.clone().requires_grad_(True)
        with torch.no_grad():
            lp = trimul_h100.rowpad_d128_serves(module, pair, bidirectional=False)
        y = module(x, keep)
        y.backward(cot)
    finally:
        trimul_h100.ROWPAD_D128 = old
        trimul_h100.ROWPAD_D128_UNPAD = old_unpad
    grads = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    for p in module.parameters():
        p.grad = None
    return lp, y.detach().clone(), x.grad.detach().clone(), grads


@pytest.mark.parametrize("length", [133, 157, 197, 261, 325, 144, 208, 272])
@pytest.mark.parametrize("partial_mask", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_rowpadded_d128_matches_float64_and_the_square_padding(length, partial_mask, frozen):
    _needs_h100()
    torch.manual_seed(0)
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
        keep[:, 3] = False
    for outgoing in (True, False):
        module = TriangleMultiplication(d_pair=128, d_hidden=128, outgoing=outgoing, p_drop=0.0, master_weights=not frozen, backend="cuda").cuda()
        with torch.no_grad():
            randomize(module, torch.Generator(device="cuda").manual_seed(1))
        if frozen:
            for p in module.parameters():
                p.requires_grad_(False)
        pair = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        cot = torch.randn_like(pair) * 0.1
        lp, y1, dx1, g1 = _run(module, pair, cot, keep, True)
        lp0, y0, dx0, g0 = _run(module, pair, cot, keep, False)
        _, yp, dxp, gp = _run(module, pair, cot, keep, True, unpad=False)  # the padded-plane form (two copies): the copy-free form must equal it
        print(f"   copy-free vs padded plane: y equal {bool(torch.equal(y1, yp))} dx equal {bool(torch.equal(dx1, dxp))} grads equal {all(torch.equal(g1[k], gp[k]) for k in g1)}")
        assert torch.equal(y1, yp) and torch.equal(dx1, dxp)
        assert lp == -(-length // 64) * 64 and lp0 is None
        ref = TriangleMultiplication(128, d_hidden=128, outgoing=outgoing, p_drop=0.0, backend="pytorch").cuda().double()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                p.copy_(module.get_parameter(n).double())
        x64 = pair.double().requires_grad_(True)
        y64 = ref(x64, keep)
        y64.backward(cot.double())
        sy, sdx = float(y64.detach().pow(2).mean().sqrt()), float(x64.grad.pow(2).mean().sqrt())
        e1, e0 = _stats(y1, y64.detach()), _stats(y0, y64.detach())
        d1, d0 = _stats(dx1, x64.grad), _stats(dx0, x64.grad)
        print(f"L{length} out={outgoing} frozen={frozen}: y rms {e1[0]:.3e} max {e1[1]:.3e} (square {e0[0]:.3e}/{e0[1]:.3e}); dx rms {d1[0]:.3e} max {d1[1]:.3e} (square {d0[0]:.3e}/{d0[1]:.3e}); scale {sy:.3e}/{sdx:.3e}")
        assert y1.is_contiguous() and y1.shape == pair.shape
        assert e1[0] <= 1.1 * e0[0] + 1e-3 * sy and e1[1] <= 1.1 * e0[1] + 1e-3 * float(y64.detach().abs().max())
        assert d1[0] <= 1.1 * d0[0] + 1e-3 * sdx and d1[1] <= 1.1 * d0[1] + 1e-3 * float(x64.grad.abs().max())
        assert g0.keys() == g1.keys()
        for k, p in ref.named_parameters():
            if p.grad is None or frozen:
                continue
            a1, a0 = _stats(g1[k], p.grad), _stats(g0[k], p.grad)
            scale = float(p.grad.pow(2).mean().sqrt())
            print(f"   grad {k}: rowpad rms {a1[0]:.3e} max {a1[1]:.3e}; square {a0[0]:.3e} / {a0[1]:.3e}; scale {scale:.3e}")
            assert a1[0] <= 1.1 * a0[0] + 1e-3 * scale, k
            assert a1[1] <= 1.1 * a0[1] + 1e-3 * float(p.grad.abs().max()), k


def test_default_route_is_the_square_padding_and_multiples_of_64_are_untouched():
    _needs_h100()
    module = TriangleMultiplication(d_pair=128, d_hidden=128, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    assert trimul_h100.ROWPAD_D128 is False
    pair = torch.randn(1, 157, 157, 128, device="cuda", dtype=torch.bfloat16)
    assert trimul_h100.rowpad_d128_serves(module, pair, bidirectional=False) is None
    trimul_h100.ROWPAD_D128 = True
    try:
        assert trimul_h100.rowpad_d128_serves(module, pair, bidirectional=False) == 192
        assert trimul_h100.rowpad_d128_serves(module, pair[:, :192, :192].new_zeros(1, 192, 192, 128), bidirectional=False) is None
        assert trimul_h100.rowpad_d128_serves(module, pair.new_zeros(1, 188, 188, 128), bidirectional=False) == 192  # copy-free: no fill limit
        trimul_h100.ROWPAD_D128_UNPAD = False
        assert trimul_h100.rowpad_d128_serves(module, pair.new_zeros(1, 188, 188, 128), bidirectional=False) is None  # padded plane: 188 > 0.9 * 192
    finally:
        trimul_h100.ROWPAD_D128 = False
        trimul_h100.ROWPAD_D128_UNPAD = True


@pytest.mark.parametrize("length", [133, 197, 240])
def test_masked_plane_forms_are_shared_inside_a_capture_and_equal_the_per_call_forms(length):
    """A masked call (the design step hands ONE mask to its N blocks): ``_d128_forms`` builds the plane mask once per capture (``shared_form``);
    the forms equal the per-call ones, and a captured pair of blocks replays to the eager result (bit-identical)."""
    _needs_h100()
    torch.manual_seed(0)
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    keep[:, length - 9 :] = False
    lp = -(-length // 64) * 64
    rows = -(-length // trimul_h100.ROWPAD_D128_ROWS) * trimul_h100.ROWPAD_D128_ROWS
    mask_plane, ones = trimul_h100._d128_forms(keep.device, length, lp, rows, keep)
    k = torch.zeros(1, lp, dtype=torch.bool, device="cuda")
    k[:, :length] = keep
    assert torch.equal(mask_plane, (k[:, :rows, None] & k[:, None, :]).reshape(rows, lp).to(torch.bfloat16))
    assert torch.equal(ones, torch.ones((lp, 128), dtype=torch.bfloat16, device="cuda"))
    module = TriangleMultiplication(d_pair=128, d_hidden=128, outgoing=True, p_drop=0.0, master_weights=False, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    old = trimul_h100.ROWPAD_D128
    trimul_h100.ROWPAD_D128 = True
    try:
        with torch.no_grad():
            eager = module(module(pair, keep), keep)
            module(pair, keep)  # warm-up on a side stream before the capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = module(module(pair, keep), keep)
            graph.replay()
            torch.cuda.synchronize()
    finally:
        trimul_h100.ROWPAD_D128 = old
    assert torch.equal(out, eager)
