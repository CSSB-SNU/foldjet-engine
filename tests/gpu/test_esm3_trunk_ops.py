"""ESM3 trunk ops (``RotaryQK``, ``SwiGLUGate``): the cuda backend against the pytorch reference (bit for bit) and against float64 (the accuracy standard)."""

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
    assert "bfloat16" in SwiGLUGate(4096, backend="cuda").unsupported(torch.randn(1, 64, 8192, device="cuda"))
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
