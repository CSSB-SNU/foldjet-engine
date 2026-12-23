"""H100: the row-padded TriMul training form with FROZEN weights (a design run: only the pair descends) -- the cached weight forms (casts, LN fold,
packed [w1; wg]), the shared token / pair masks, the un-zeroed contraction pad strips, the dead-pad-token gate / LN_in / LN_out backward and the
live-token dxn GEMM -- computes y bit for bit as the per-call route, dx within the accuracy of the per-call route against float64, also
inside a CUDA graph captured under ``static_weights()`` and replayed."""

import pytest
import torch

from foldjet_engine.capture import static_weights
from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

_FLAGS = (("FROZEN_FORMS", HB), ("PAD_SKIP", HB), ("DXN_LIVE", HB), ("FROZEN_FORMS_KEEP", trimul_h100))


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _set(on):
    old = [getattr(mod, name) for name, mod in _FLAGS]
    for name, mod in _FLAGS:
        setattr(mod, name, on)
    return old


def _restore(old):
    for (name, mod), v in zip(_FLAGS, old, strict=True):
        setattr(mod, name, v)


def _step(module, pair, cot, keep, lp):
    x = pair.clone().requires_grad_(True)
    y = trimul_h100.update_rowpadded(module, x, keep, lp)
    y.backward(cot)
    return y.detach().clone(), x.grad.detach().clone()


def _rms(a, ref):
    d = a.double() - ref.double()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


@pytest.mark.parametrize("length,partial_mask", [(208, False), (195, False), (160, True), (201, True)])
def test_frozen_forms_match_per_call_route(length, partial_mask):
    _needs_h100()
    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    ref_module = TriangleMultiplication(256, d_hidden=256, outgoing=True, p_drop=0.0, backend="pytorch").cuda().double()
    for outgoing in (True, False):
        module.outgoing = ref_module.outgoing = outgoing
        with torch.no_grad():
            for n, p in ref_module.named_parameters():
                p.copy_(module.get_parameter(n).double())
        pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
        cot = torch.randn_like(pair) * 0.1
        keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
        if partial_mask:
            keep[:, length - 7 :] = False
            keep[:, 3] = False
        lp = trimul_h100.training_pad(length)
        assert trimul_h100.rowpad_training_serves(module, pair, bidirectional=False) == lp
        old = _set(False)
        try:
            y0, dx0 = _step(module, pair, cot, keep, lp)
        finally:
            _restore(old)
        for _ in range(2):   # the second call serves the cached forms
            y1, dx1 = _step(module, pair, cot, keep, lp)
        assert torch.equal(y0, y1), "frozen forms changed y"
        x64 = pair.double().requires_grad_(True)
        y64 = ref_module(x64, keep)
        y64.backward(cot.double())
        r0, r1 = _rms(dx0, x64.grad), _rms(dx1, x64.grad)
        # real tokens only: dx is the real [L, L] block already
        assert r1[0] <= 1.1 * r0[0] + 1e-7 and r1[1] <= 1.25 * r0[1] + 1e-6, (length, outgoing, r0, r1)
        assert torch.isfinite(dx1).all()


def test_frozen_forms_graph_replay():
    _needs_h100()
    torch.manual_seed(0)
    length = 195
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn_like(pair) * 0.1
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    lp = trimul_h100.training_pad(length)
    y0, dx0 = _step(module, pair, cot, keep, lp)
    g = torch.cuda.CUDAGraph()
    out = {}
    with static_weights(), torch.cuda.graph(g):
        out["y"], out["dx"] = _step(module, pair, cot, keep, lp)
    for _ in range(2):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out["y"], y0)
        assert _rms(out["dx"], dx0)[1] <= 1e-2 * float(dx0.abs().max())


@pytest.mark.parametrize("length,partial_mask", [(208, False), (195, True), (201, True)])
def test_frozen_glue_is_bit_identical(length, partial_mask):
    """FROZEN_GLUE (the dt GEMM without the cuBLAS workspace memset, one memset for s1 / s2) leaves y and dx bit for bit as the two-fill / torch.mm route."""
    _needs_h100()
    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn_like(pair) * 0.1
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
    lp = trimul_h100.training_pad(length)
    old = HB.FROZEN_GLUE
    try:
        for outgoing in (True, False):
            module.outgoing = outgoing
            outs = []
            for glue in (False, True):
                HB.FROZEN_GLUE = glue
                for _ in range(2):
                    res = _step(module, pair, cot, keep, lp)
                outs.append(res)
            assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]), (length, outgoing)
    finally:
        HB.FROZEN_GLUE = old


@pytest.mark.parametrize("length,partial_mask", [(208, False), (195, True), (201, True), (160, False)])
def test_frozen_membwd_is_bit_identical(length, partial_mask):
    """FJ_TM_MEMBWD (``h100_b200style_unpad_mlp``: the frozen gate / LN_out / LN_in backward rows with more loads in flight, no discarded column sums,
    LN_in reading the saved interleaved statistics) leave y and dx bit for bit as the skip kernels."""
    _needs_h100()
    from foldjet_engine import _switches

    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn_like(pair) * 0.1
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
        keep[:, 3] = False
    lp = trimul_h100.training_pad(length)
    for outgoing in (True, False):
        module.outgoing = outgoing
        outs = []
        for flag in ("0", "1"):
            with _switches.override(FJ_TM_MEMBWD=flag):
                for _ in range(2):
                    res = _step(module, pair, cot, keep, lp)
            outs.append(res)
        assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]), (length, outgoing)


@pytest.mark.parametrize("length,partial_mask", [(208, False), (195, True), (201, True), (160, False)])
def test_frozen_dxnln_is_bit_identical(length, partial_mask):
    """FJ_TM_DXNLN (``h100_b200style_unpad_dxnln``: the dxn GEMM with the LN_in backward in its epilogue) leaves y and dx bit for bit as the
    cuBLAS dxn + ``lnin_bwd`` of FJ_TM_MEMBWD."""
    _needs_h100()
    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=True, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn_like(pair) * 0.1
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
        keep[:, 3] = False
    lp = trimul_h100.training_pad(length)
    old = HB.DXNLN
    try:
        for outgoing in (True, False):
            module.outgoing = outgoing
            outs = []
            for flag in (False, True):
                HB.DXNLN = flag
                for _ in range(2):
                    res = _step(module, pair, cot, keep, lp)
                outs.append(res)
            assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]), (length, outgoing)
    finally:
        HB.DXNLN = old
