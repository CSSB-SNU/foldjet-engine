"""ESM3 trunk ops (``RotaryQK``, ``SwiGLUGate``, ``QKNormRotary``, ``AddLayerNorm``): the cuda backend against the pytorch reference and against float64 (the accuracy standard)."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu


def _modules():
    from foldjet_engine.modules import RotaryQK, SwiGLUGate
    from foldjet_engine.modules.esm3 import rotary_tables

    return RotaryQK, SwiGLUGate, rotary_tables


@pytest.mark.parametrize(("heads", "d_head"), [(24, 64), (20, 64), (8, 128), (3, 20)])  # (3, 20): not a multiple of 16: the scalar kernel
@pytest.mark.parametrize(("batch", "length"), [(1, 64), (16, 256), (3, 192)])
@pytest.mark.parametrize("packed", [False, True])
def test_rotary_cuda_is_the_reference_and_close_to_float64(heads, d_head, batch, length, packed):
    RotaryQK, _, tables = _modules()
    torch.manual_seed(0)
    width = heads * d_head
    cos, sin = tables(length, d_head, "cuda")
    if packed:  # a column block of the packed qkv projection (row stride 3 * width): the attention without q / k LayerNorm
        qkv = torch.randn(batch, length, 3 * width, device="cuda").bfloat16()
        q, k, _ = qkv.chunk(3, dim=-1)
    else:
        q, k = (torch.randn(batch, length, width, device="cuda").bfloat16() for _ in range(2))
    ref_m, cuda_m = RotaryQK(heads, d_head).cuda(), RotaryQK(heads, d_head, backend="cuda").cuda()
    assert cuda_m.unsupported(q, k, cos, sin) is None
    ref, out = ref_m(q, k, cos, sin), cuda_m(q, k, cos, sin)
    for r, o in zip(ref, out, strict=True):
        assert o.shape == (batch, length, heads, d_head) and torch.equal(r, o)
    gold = RotaryQK(heads, d_head).double()(q.double(), k.double(), cos.double(), sin.double())
    for g, o, r in zip(gold, out, ref, strict=True):
        assert (o.double() - g).abs().max() <= (r.double() - g).abs().max() + 1e-12


@pytest.mark.parametrize("hidden", [4096, 3584])
@pytest.mark.parametrize("rows", [(1, 64), (16, 256), (3, 192)])
def test_swiglu_cuda_is_the_reference_and_close_to_float64(hidden, rows):
    _, SwiGLUGate, _ = _modules()
    torch.manual_seed(0)
    x = (3 * torch.randn(*rows, 2 * hidden, device="cuda")).bfloat16()
    ref_m, cuda_m = SwiGLUGate(hidden).cuda(), SwiGLUGate(hidden, backend="cuda").cuda()
    assert cuda_m.unsupported(x) is None
    ref, out = ref_m(x), cuda_m(x)
    assert out.shape == (*rows, hidden) and torch.equal(ref, out)
    gold = SwiGLUGate(hidden).double()(x.double())
    assert (out.double() - gold).abs().max() <= (ref.double() - gold).abs().max() + 1e-12


def test_cuda_backend_refuses_what_it_does_not_serve():
    RotaryQK, SwiGLUGate, tables = _modules()
    cos, sin = tables(64, 64, "cuda")
    q = torch.randn(1, 64, 24 * 64, device="cuda")  # fp32
    assert "bfloat16" in RotaryQK(24, 64, backend="cuda").unsupported(q, q, cos, sin)
    assert "float32" in SwiGLUGate(4096, backend="cuda").unsupported(torch.randn(1, 64, 8192, device="cuda").half())
    assert SwiGLUGate(4096, backend="cuda").unsupported(torch.randn(1, 64, 8192, device="cpu").bfloat16()) is not None


@pytest.mark.parametrize("v_heads", [256, 128])
@pytest.mark.parametrize(("batch", "length", "real"), [(1, 64, 64), (4, 224, 200), (16, 256, 256), (2, 1024, 1000)])
def test_geometric_attention_cuda_matches_the_reference_to_fp32_rounding(v_heads, batch, length, real):
    import torch.nn.functional as F

    from foldjet_engine.modules import GeometricAttentionCore

    torch.manual_seed(0)
    # slices of one projection (row strides of the real caller), last dim contiguous
    big = 3 * torch.randn(batch, length, 5 * v_heads, 3, device="cuda")
    qd, kd, qr, kr, val = (big[:, :, i * v_heads : (i + 1) * v_heads] for i in range(5))
    rw, dw = (F.softplus(torch.randn(v_heads, device="cuda")) for _ in range(2))
    valid = torch.arange(length, device="cuda")[None].expand(batch, length) < real
    valid = valid.contiguous()
    args = (qd, kd, qr, kr, val, rw, dw, valid)
    ref_m, cuda_m = GeometricAttentionCore(v_heads).cuda(), GeometricAttentionCore(v_heads, backend="cuda").cuda()
    assert cuda_m.unsupported(*args) is None
    ref, out = ref_m(*args), cuda_m(*args)
    assert out.shape == (batch, length, v_heads, 3) and torch.isfinite(out).all()
    gold = GeometricAttentionCore(v_heads).double()(*(a.double() if a.is_floating_point() else a for a in args))
    err_cuda, err_ref = (out.double() - gold).abs().max().item(), (ref.double() - gold).abs().max().item()
    assert err_cuda <= max(2 * err_ref, 1e-5)
    assert torch.equal(out, cuda_m(*args))  # run to run


@pytest.mark.parametrize("hidden", [4096, 3584])
def test_swiglu_fp32_cuda_is_the_reference(hidden):
    _, SwiGLUGate, _ = _modules()
    torch.manual_seed(0)
    x = 3 * torch.randn(3, 192, 2 * hidden, device="cuda")
    ref_m, cuda_m = SwiGLUGate(hidden).cuda(), SwiGLUGate(hidden, backend="cuda").cuda()
    assert cuda_m.unsupported(x) is None
    ref, out = ref_m(x), cuda_m(x)
    assert out.dtype == torch.float32 and out.shape == (3, 192, hidden) and torch.equal(ref, out)


def _errors(out, ref, gold):
    """``(rms, max)`` error of ``out`` and of ``ref`` against ``gold`` (float64)."""
    e, r = (out.double() - gold).flatten(), (ref.double() - gold).flatten()
    return e.square().mean().sqrt().item(), e.abs().max().item(), r.square().mean().sqrt().item(), r.abs().max().item()


def _as_accurate_as_the_reference(out, ref, gold):
    rms, mx, ref_rms, ref_mx = _errors(out, ref, gold)
    ulp = 2.0**-8 * gold.abs().max().item() if out.dtype == torch.bfloat16 else 1e-6 * gold.abs().max().item()
    assert rms <= 1.05 * ref_rms + 1e-9, (rms, ref_rms)
    assert mx <= ref_mx + 2 * ulp, (mx, ref_mx)


@pytest.mark.parametrize(("heads", "d_head"), [(24, 64), (20, 64), (8, 128)])
@pytest.mark.parametrize(("batch", "length"), [(1, 64), (16, 256), (3, 192)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qk_norm_rotary_cuda_is_as_accurate_as_the_reference(heads, d_head, batch, length, dtype):
    from foldjet_engine.modules import QKNormRotary

    _, _, tables = _modules()
    torch.manual_seed(0)
    width = heads * d_head
    cos, sin = tables(length, d_head, "cuda")
    qkv = (2 * torch.randn(batch, length, 3 * width, device="cuda") + 1).to(dtype)
    qw, kw = (1 + 0.1 * torch.randn(width, device="cuda") for _ in range(2))
    ref_m, cuda_m = QKNormRotary(heads, d_head).cuda(), QKNormRotary(heads, d_head, backend="cuda").cuda()
    assert cuda_m.unsupported(qkv, qw, kw, cos, sin) is None
    ref, out = ref_m(qkv, qw, kw, cos, sin), cuda_m(qkv, qw, kw, cos, sin)
    gold = QKNormRotary(heads, d_head).double()(qkv.double(), qw.double(), kw.double(), cos.double(), sin.double())
    for r, o, g in zip(ref, out, gold, strict=True):
        assert o.shape == (batch, length, heads, d_head) and o.dtype == dtype
        _as_accurate_as_the_reference(o, r, g)


@pytest.mark.parametrize("width", [1536, 1280, 1024])
@pytest.mark.parametrize("rows", [(1, 64), (16, 256), (3, 192)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("alpha", [1.0, 0.8660254037844386])
def test_add_layernorm_cuda_is_as_accurate_as_the_reference(width, rows, dtype, alpha):
    from foldjet_engine.modules import AddLayerNorm

    torch.manual_seed(0)
    x, y = ((2 * torch.randn(*rows, width, device="cuda") + 1).to(dtype) for _ in range(2))
    weight = 1 + 0.1 * torch.randn(width, device="cuda")
    ref_m, cuda_m = AddLayerNorm(width, alpha).cuda(), AddLayerNorm(width, alpha, backend="cuda").cuda()
    assert cuda_m.unsupported(x, y, weight) is None
    ref, out = ref_m(x, y, weight), cuda_m(x, y, weight)
    gold = AddLayerNorm(width, alpha).double()(x.double(), y.double(), weight.double())
    for r, o, g in zip(ref, out, gold, strict=True):
        assert o.shape == x.shape and o.dtype == dtype
        _as_accurate_as_the_reference(o, r, g)
    bias = 0.1 * torch.randn(width, device="cuda")
    ref_b, out_b = ref_m(x, y, weight, bias), cuda_m(x, y, weight, bias)
    gold_b = AddLayerNorm(width, alpha).double()(x.double(), y.double(), weight.double(), bias.double())
    _as_accurate_as_the_reference(out_b[1], ref_b[1], gold_b[1])


def test_fused_ops_refuse_what_they_do_not_serve():
    from foldjet_engine.modules import AddLayerNorm, QKNormRotary

    _, _, tables = _modules()
    cos, sin = tables(64, 64, "cuda")
    qkv = torch.randn(1, 64, 3 * 24 * 64, device="cuda").bfloat16()
    w = torch.ones(24 * 64, device="cuda")
    assert "fp32" in QKNormRotary(24, 64, backend="cuda").unsupported(qkv, w.bfloat16(), w, cos, sin)
    assert "bfloat16 or float32" in QKNormRotary(24, 64, backend="cuda").unsupported(qkv.half(), w, w, cos, sin)
    x = torch.randn(1, 64, 1536, device="cuda").bfloat16()
    assert "fp32" in AddLayerNorm(1536, 1.0, backend="cuda").unsupported(x, x, w.bfloat16())
    assert AddLayerNorm(1536, 1.0, backend="cuda").unsupported(x[:, :, :1500], x[:, :, :1500], w) is not None
