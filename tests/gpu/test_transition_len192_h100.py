"""H100 Transition inference forward routes for row counts whose 128-row tiles leave a part-filled last wave: the D 256 96-row-tile kernel (bf16 and
fp32) and the hidden-split expand of the D 512 fp32 forward, each against the whole-tile kernel it stands in for."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="sm_90a kernels"
)

from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as W


@pytest.fixture(autouse=True)
def _tf32():
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32 = was


def _case(rows, d, n, dtype):
    g = torch.Generator("cuda").manual_seed(rows + d + n)
    kw = {"device": "cuda", "generator": g}
    x = torch.randn(rows, d, **kw).to(dtype)
    gamma = torch.rand(d, **kw) + 0.5
    beta = torch.randn(d, **kw) * 0.1
    wa = (torch.randn(n * d, d, **kw) / d**0.5).to(dtype)
    wb = (torch.randn(n * d, d, **kw) / d**0.5).to(dtype)
    ws = (torch.randn(d, n * d, **kw) / (n * d) ** 0.5).to(dtype)
    return x, gamma, beta, wa, wb, ws


def _reference(x, gamma, beta, wa, wb, ws):
    h = torch.nn.functional.layer_norm(x.double(), (x.shape[-1],), gamma.double(), beta.double(), 1e-5)
    return x.double() + (torch.nn.functional.silu(h @ wa.double().T) * (h @ wb.double().T)) @ ws.double().T


def _errors(out, ref):
    e = out.double() - ref
    return e.pow(2).mean().sqrt().item(), e.abs().max().item()


def test_route_selection():
    assert W.rt96_applies(256, 192 * 192, 132)
    for side in (128, 256, 320, 384, 448, 512, 576, 640, 704, 768):
        assert not W.rt96_applies(256, side * side, 132), side
    assert not W.rt96_applies(384, 192 * 192, 132)
    assert W._f32_expand_split(192 * 192, 132) == 2
    for side in (128, 256, 320, 384, 448, 512, 576, 640, 704, 768):
        assert W._f32_expand_split(side * side, 132) == 1, side


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("rows", [384, 36864])
def test_d256_bf16_96_row_tiles_bitwise(monkeypatch, rows, n):
    x, gamma, beta, wa, wb, ws = _case(rows, 256, n, torch.bfloat16)
    wst = ws.t().contiguous()
    with torch.no_grad():
        monkeypatch.setattr(W, "RT96_D256", False)
        base = W._fwd_launch(x, gamma, beta, wa, wb, ws, 1e-5, False, wst)
        monkeypatch.setattr(W, "RT96_D256", True)
        new = W._fwd_launch(x, gamma, beta, wa, wb, ws, 1e-5, False, wst)
    for a, b in zip(new[:1], base, strict=False):
        assert torch.equal(a, b)


@pytest.mark.parametrize("rows", [384, 36864])
def test_d256_f32_96_row_tiles(monkeypatch, rows):
    x, gamma, beta, wa, wb, ws = _case(rows, 256, 2, torch.float32)
    with torch.no_grad():
        args = W._f32_inputs(x, gamma, beta, wa, wb, ws, cache=False)
        monkeypatch.setattr(W, "RT96_D256", False)
        base = W._f32_launch(*args, 1e-5, 1, False)
        monkeypatch.setattr(W, "RT96_D256", True)
        new = W._f32_launch(*args, 1e-5, 1, False)
        ref = _reference(x, gamma, beta, wa, wb, ws)
    (rms, mx), (rms0, mx0) = _errors(new[0], ref), _errors(base[0], ref)
    assert rms <= 1.1 * rms0 and mx <= 1.5 * mx0, (rms, rms0, mx, mx0)


@pytest.mark.parametrize("split", [2, 4, 8])
@pytest.mark.parametrize("rows", [200, 36864])
def test_d512_f32_expand_split_bitwise(monkeypatch, rows, split):
    x, gamma, beta, wa, wb, ws = _case(rows, 512, 2, torch.float32)
    with torch.no_grad():
        args = W._f32_inputs(x, gamma, beta, wa, wb, ws, cache=False)
        monkeypatch.setattr(W, "_f32_expand_split", lambda rows_, sms: 1)
        base = W._f32_launch(*args, 1e-5, 1, False)
        monkeypatch.setattr(W, "_f32_expand_split", lambda rows_, sms: split)
        new = W._f32_launch(*args, 1e-5, 1, False)
    for a, b in zip(new[:1], base, strict=False):
        assert torch.equal(a, b)
