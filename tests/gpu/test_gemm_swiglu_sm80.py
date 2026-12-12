"""A100 (sm_80) fused SwiGLU expand GEMM (``kernels/conditioned_transition/cuda/gemm_swiglu_sm80``): h = bf16(silu(a) b) with
[a | b] = x [Wa; Wb]^T against an fp64 reference -- no worse than the unfused cuBLAS GEMM + SwiGLU row pass it replaces -- at whole and
ragged row counts and every tile configuration; the 8-row weight interleave; and the gate (bf16 inference on an A100 only).
The module-level paths that call it are covered by test_token_cond_pack_sm80 and the conditioned-transition sm80 tests."""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.a100]


def _a100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0)


requires_a100 = pytest.mark.skipif(not _a100(), reason="A100 (sm_80) kernel")


def _rel(y: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = y.double() - ref
    s = ref.pow(2).mean().sqrt()
    return (d.pow(2).mean().sqrt() / s).item(), (d.abs().max() / s).item()


@requires_a100
@pytest.mark.parametrize(("m", "k", "h"), [(2560, 768, 1536), (1000, 768, 1536), (130, 384, 768), (5120, 768, 1536), (64, 128, 256)])
@pytest.mark.parametrize("cfg", [0, 1, 2])
def test_matches_fp64_and_beats_unfused(m, k, h, cfg):
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_swiglu_sm80 as gs
    from foldjet_engine.kernels.conditioned_transition.cuda import sm80 as kt

    g = torch.Generator(device="cuda").manual_seed(m + k)
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    w = (torch.randn(2 * h, k, device="cuda", generator=g) / k**0.5).bfloat16()
    with torch.no_grad():
        ab = x.double() @ w.double().t()
        ref = torch.nn.functional.silu(ab[:, :h]) * ab[:, h:]
        y = gs.gemm_swiglu(x, w, cfg)
        un = kt.swiglu_fwd(torch.mm(x, w.t()))
    assert y.shape == (m, h) and y.dtype is torch.bfloat16
    rms, mx = _rel(y, ref)
    rms_u, mx_u = _rel(un, ref)
    assert rms < 2.5e-3 and mx < 8e-2, (rms, mx)
    assert rms <= rms_u * 1.05 and mx <= mx_u * 1.05, ((rms, mx), (rms_u, mx_u))


@requires_a100
def test_interleave8_layout():
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_swiglu_sm80 as gs

    h, k = 256, 64
    w = torch.randn(2 * h, k, device="cuda").bfloat16()
    w8 = gs.pack(w)
    expect = torch.stack([w[:h].view(h // 8, 8, k), w[h:].view(h // 8, 8, k)], dim=1).reshape(2 * h, k)
    assert torch.equal(w8, expect)
    assert gs.pack(w) is w8  # one copy per weight version
    w.add_(1.0)
    assert gs.pack(w) is not w8  # an in-place update makes a new one


@requires_a100
def test_gate():
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_swiglu_sm80 as gs

    x = torch.randn(256, 768, device="cuda").bfloat16()
    w = torch.randn(3072, 768, device="cuda").bfloat16()
    with torch.no_grad():
        assert gs.serves(x, w)
        assert not gs.serves(x.float(), w.float())  # fp32 / TF32 stays unfused
        assert not gs.serves(x[:, :760], w[:, :760])  # K not a multiple of 32
        assert not gs.serves(x, w[:2944])  # H not a multiple of 128
    wg = w.clone().requires_grad_(True)
    assert not gs.serves(x, wg)  # training keeps [a | b] for its backward: unfused
    with torch.no_grad():
        assert gs.serves(x, wg)
