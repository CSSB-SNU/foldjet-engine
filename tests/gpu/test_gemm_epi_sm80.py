"""A100 (sm_80) fused-epilogue GEMMs (``kernels/conditioned_transition/cuda/gemm_epi_sm80``) against fp64 -- each no worse than the
unfused cuBLAS GEMM + row pass it replaces -- at whole and ragged row counts and every tile: the SwiGLU expand (the 8-row weight
interleave) and the gated residual (row-strided x as the attention's og, a gate table with row period P). Plus the gates (bf16 inference
on an A100 only). The module paths that call them are covered by test_token_cond_pack_sm80 and the conditioned-transition sm80 tests."""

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
def test_swiglu_matches_fp64(m, k, h, cfg):
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_epi_sm80 as ge
    from foldjet_engine.kernels.conditioned_transition.cuda import sm80 as kt

    if (2 * h) % ge._TILE_N[cfg]:
        pytest.skip("tile width does not divide 2H")
    g = torch.Generator(device="cuda").manual_seed(m + k)
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    w = (torch.randn(2 * h, k, device="cuda", generator=g) / k**0.5).bfloat16()
    with torch.no_grad():
        ab = x.double() @ w.double().t()
        ref = torch.nn.functional.silu(ab[:, :h]) * ab[:, h:]
        y = ge.swiglu_expand(x, w, lambda a, b: pytest.fail("unfused"), cfg)
        un = kt.swiglu_fwd(torch.mm(x, w.t()))
    assert y.shape == (m, h) and y.dtype is torch.bfloat16
    rms, mx = _rel(y, ref)
    rms_u, mx_u = _rel(un, ref)
    assert rms < 2.5e-3 and mx < 8e-2, (rms, mx)
    assert rms <= rms_u * 1.05 and mx <= mx_u * 1.05, ((rms, mx), (rms_u, mx_u))


@requires_a100
@pytest.mark.parametrize(
    ("m", "k", "n", "p"), [(2560, 768, 768, 512), (5120, 1536, 768, 512), (1000, 768, 768, 500), (2560, 1536, 384, 2560), (96, 64, 192, 32)]
)
@pytest.mark.parametrize("cfg", [0, 1, 2])
@pytest.mark.parametrize("strided", [False, True])
def test_gated_residual_matches_fp64(m, k, n, p, cfg, strided):
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_epi_sm80 as ge
    from foldjet_engine.kernels.conditioned_transition.cuda import sm80 as kt

    if n % ge._TILE_N[cfg]:
        pytest.skip("tile width does not divide N")
    g = torch.Generator(device="cuda").manual_seed(m + k + n)
    x = torch.randn(m, 4 * k if strided else k, device="cuda", generator=g).bfloat16()[:, :k]  # strided: q's columns of the projection
    w = (torch.randn(n, k, device="cuda", generator=g) / k**0.5).bfloat16()
    res = torch.randn(m, n, device="cuda", generator=g).bfloat16()
    gate = torch.randn(p, n, device="cuda", generator=g).bfloat16()
    with torch.no_grad():
        ref = res.double() + torch.sigmoid(gate.double()[torch.arange(m, device="cuda") % p]) * (x.double() @ w.double().t())
        y = ge.gated_residual(x, w, res, gate, lambda: pytest.fail("unfused"), cfg)
        un = kt.gate_res_fwd(res, torch.mm(x, w.t()), gate)
    rms, mx = _rel(y, ref)
    rms_u, mx_u = _rel(un, ref)
    assert rms < 2.5e-3 and mx < 3e-2, (rms, mx)
    assert rms <= rms_u * 1.05 and mx <= mx_u * 1.05, ((rms, mx), (rms_u, mx_u))


@requires_a100
@pytest.mark.parametrize(("m", "k", "n", "p"), [(20480, 256, 128, 4096), (1000, 256, 128, 500), (2560, 768, 768, 512), (96, 64, 192, 32)])
@pytest.mark.parametrize("cfg", [0, 1, 2])
def test_gated_residual_fp32_stream_matches_fp64(m, k, n, p, cfg):
    """The atom block's squeeze: an fp32 residual stream, the gate a column slice of a wider bf16 table (row stride > N)."""
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_epi_sm80 as ge

    if n % ge._TILE_N[cfg]:
        pytest.skip("tile width does not divide N")
    g = torch.Generator(device="cuda").manual_seed(m + k + n)
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    w = (torch.randn(n, k, device="cuda", generator=g) / k**0.5).bfloat16()
    res = 4 * torch.randn(m, n, device="cuda", generator=g)
    table = torch.randn(p, 3 * n, device="cuda", generator=g).bfloat16()
    gate = table[:, n : 2 * n]
    with torch.no_grad():
        ref = res.double() + torch.sigmoid(gate.double()[torch.arange(m, device="cuda") % p]) * (x.double() @ w.double().t())
        y = ge.gated_residual_f32(x, w, res, gate, lambda: pytest.fail("unfused"), cfg)
        un = (res + torch.sigmoid(gate.float()[torch.arange(m, device="cuda") % p]) * torch.mm(x, w.t()).float()).bfloat16()
    assert y.dtype is torch.bfloat16
    rms, mx = _rel(y, ref)
    rms_u, mx_u = _rel(un, ref)
    assert rms <= rms_u * 1.05 and mx <= mx_u * 1.05, ((rms, mx), (rms_u, mx_u))


@requires_a100
def test_interleave8_layout():
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_epi_sm80 as ge

    h, k = 256, 64
    w = torch.randn(2 * h, k, device="cuda").bfloat16()
    w8 = ge.pack_swiglu(w)
    expect = torch.stack([w[:h].view(h // 8, 8, k), w[h:].view(h // 8, 8, k)], dim=1).reshape(2 * h, k)
    assert torch.equal(w8, expect)
    assert ge.pack_swiglu(w) is w8  # one copy per weight version
    w.add_(1.0)
    assert ge.pack_swiglu(w) is not w8  # an in-place update makes a new one


@requires_a100
def test_gates():
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_epi_sm80 as ge

    x = torch.randn(256, 768, device="cuda").bfloat16()
    w = torch.randn(3072, 768, device="cuda").bfloat16()
    res = torch.randn(256, 3072, device="cuda").bfloat16()
    with torch.no_grad():
        assert ge.serves(x, w)
        assert not ge.serves(x.float(), w.float())  # fp32 / TF32 stays unfused
        assert not ge.serves(x[:, :760], w[:, :760])  # K not a multiple of 32
        assert ge.gated_residual_cfg(x, w, res, res[:128]) is not None
        assert ge.gated_residual_cfg(x, w, res, res[:100]) is None  # P does not divide M
        assert ge.gated_residual_cfg(x, w, res, res[:128, :3000]) is None
    wg = w.clone().requires_grad_(True)
    assert not ge.serves(x, wg)  # training keeps the GEMM output for its backward: unfused
    with torch.no_grad():
        assert ge.serves(x, wg)
