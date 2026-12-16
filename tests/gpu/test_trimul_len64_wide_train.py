"""One-sample D256 / D384 / D512 TriMul training at odd multiples of 64 on the preserved wide plan (``trimul_h100.LEGACY_ODD64_TRAINING``):
which cells it serves, the two forms of the contraction + gate backward there, and y and every gradient
against fp64."""

import copy

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.kernels.trimul_inproj.cuda import h100_wide_training as W
from foldjet_engine.modules import BidirectionalTriangleMultiplication, TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul paths")


@needs_h100
@pytest.mark.parametrize("length", [192, 320, 448, 576])  # the 64 x 64 kernel, and from 576 cuBLAS + the epilogue kernel
@pytest.mark.parametrize("direction", [0, 1, 2])
def test_contraction_gate_backward_matches_torch(direction, length):
    D, n = 256, length
    H = D if direction else 2 * D
    M = n * n
    g = torch.Generator(device="cuda").manual_seed(7)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).bfloat16()
    dt, ab, pre = r(H, n, n), r(2 * H, n, n), r(2 * H * 2, M)
    mask = (torch.rand(n, n, device="cuda", generator=g) > 0.2).bfloat16()
    gp = list(torch.empty(4, H, M, device="cuda", dtype=torch.bfloat16).unbind())
    W._contract_gp_odd(dt, ab, pre, mask, gp, direction)
    left, right = ab[:H].double(), ab[H:].double()
    t = dt.double()
    out = H if direction == 1 else 0 if direction == 2 else D
    dl = torch.cat((t[:out] @ right[:out], right[out:] @ t[out:].transpose(-1, -2)))
    dr = torch.cat((t[:out].transpose(-1, -2) @ left[:out], left[out:] @ t[out:]))
    planes = pre.double().view(2, H // 32, 2, 32, M)
    for side, d in enumerate((dl, dr)):
        v = d.bfloat16().double().reshape(H, M) * mask.double().reshape(1, M)
        gate = planes[side, :, 0].reshape(H, M).sigmoid()
        proj = planes[side, :, 1].reshape(H, M)
        for got, ref in ((gp[2 * side], v * gate), (gp[2 * side + 1], v * proj * gate * (1 - gate))):
            assert (got.double() - ref).abs().max() <= 2**-6 * ref.abs().max()
            assert (got.double() - ref).square().mean().sqrt() <= 2**-8 * ref.square().mean().sqrt()


def _module(d, kind, seed=1):
    from foldjet_engine.measure import config as C

    g = torch.Generator(device="cuda").manual_seed(seed)
    m = BidirectionalTriangleMultiplication(d, p_drop=0.0) if kind == "bidirectional" else TriangleMultiplication(d, outgoing=kind == "outgoing", p_drop=0.0)
    m = m.cuda().float()
    C.randomize(m, g)
    m.set_master_weights()
    return m, g


@needs_h100
@pytest.mark.parametrize(
    "d,kind,length",
    [(512, "outgoing", 192), (512, "incoming", 320), (512, "outgoing", 448), (512, "bidirectional", 192), (512, "bidirectional", 320),
     (384, "outgoing", 192), (384, "incoming", 192), (384, "bidirectional", 192),
     (256, "outgoing", 192), (256, "incoming", 192), (256, "bidirectional", 192), (256, "bidirectional", 448),
     (256, "outgoing", 320), (256, "incoming", 320), (384, "outgoing", 320), (384, "incoming", 320), (384, "bidirectional", 320)],
)
def test_served_and_accurate_against_fp64(d, kind, length, monkeypatch):
    calls = []
    real = W._contract_gp_odd
    monkeypatch.setattr(W, "_contract_gp_odd", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    ref, g = _module(d, kind)
    pair = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, length, length, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 7 :] = False
    r64 = copy.deepcopy(ref).double().set_backend("pytorch").train()
    x = pair.double().requires_grad_(True)
    y = r64(x, mask)
    y.backward(dy.double())
    want = [y.detach(), x.grad, *(p.grad for p in r64.parameters())]
    names = ["y", "dx", *(name for name, _ in r64.named_parameters())]
    del r64
    errors = {}
    for backend in ("pytorch", "cuda"):
        m = copy.deepcopy(ref).set_backend(backend).train()
        xx = pair.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if backend == "cuda":
                assert trimul_h100._legacy_native_faster(m, xx, False) and not trimul_h100._b200style_serves(m, xx)
                assert m.unsupported(xx, mask) is None
            yy = m(xx, mask)
        yy.backward(dy.to(yy.dtype))
        got = [yy.detach(), xx.grad, *(p.grad for p in m.parameters())]
        errors[backend] = [float((a.double() - b).square().mean().sqrt() / b.square().mean().sqrt()) for a, b in zip(got, want, strict=True)]
    # bidirectional D256 takes dl / dr from cuBLAS into its recomputing source kernel; every other cell runs _contract_gp_odd
    assert bool(calls) == (not (d == 256 and kind == "bidirectional"))
    for name, e_cuda, e_torch in zip(names, errors["cuda"], errors["pytorch"], strict=True):
        assert e_cuda <= max(0.008, 1.25 * e_torch), (name, e_cuda, e_torch)


def test_route_table():
    class Uni:
        outgoing = True
        d_hidden = 512

    class Bi:
        d_hidden = 512

    def pair(n, b=1, d=512):
        return torch.empty((b, n, n, d), dtype=torch.bfloat16, device="meta")

    for module in (Uni(), Bi()):
        for n in (192, 320, 448, 576, 704):
            assert trimul_h100._legacy_native_faster(module, pair(n), False)
            assert not trimul_h100._legacy_native_faster(module, pair(n, b=2), False)
        for n in (128, 256, 512, 640, 832):
            assert not trimul_h100._legacy_native_faster(module, pair(n), False)
    skipping = Bi()
    skipping.skip_masked_rows = True
    assert not trimul_h100._legacy_native_faster(skipping, pair(320), False)
