"""colabfold-cuda's DiT GEMM tile forms in bf16 (``kernels/conditioned_transition/cuda/gemm_bf16_persist_sm90.cu``, routed by ``dit_gemm_route``).

- Every tile form against the float64 product of the same bf16 operands: rms and max error no larger than cuBLAS's own (f32 accumulate, one
  rounding), with and without the f32 bias epilogue, at row counts that are and are not a multiple of the tile, a strided A operand.
- PDL on == PDL off (bitwise) and graph replay == eager (bitwise).
- The routed token DiT block (``token_inference``) == the cuBLAS block (route off), bitwise, for the AF3 block at A in {1, 5, 48}.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

#: (N, K, bias, forms that fit)
PRODUCTS = [(3072, 768, True, (0, 1, 2)), (768, 768, False, (0, 1, 2)), (768, 1536, False, (0, 1, 2))]
ROWS = [64, 320, 640, 1280, 1600, 2560, 3840, 6144]


def _err(o: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = o.double() - ref
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), (d.abs().max() / ref.abs().max()).item()


@pytest.fixture(scope="module")
def gemm():
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_bf16_persist as G

    return G.DitGemm(0), G


@pytest.mark.parametrize(("N", "K", "bias", "forms"), PRODUCTS)
@pytest.mark.parametrize("M", ROWS)
def test_forms_match_fp64_as_closely_as_cublas(gemm, N, K, bias, forms, M):
    g, _G = gemm
    torch.manual_seed(M + N)
    buf = torch.randn(M, 3072 if K == 768 and not bias else K, device="cuda", dtype=torch.bfloat16)
    x = buf[:, :K]  # a strided A (the out product reads a column view of the q|k|v|g buffer)
    w = (torch.randn(N, K, device="cuda") / K**0.5).bfloat16()
    b = torch.randn(N, device="cuda").bfloat16() if bias else None
    ref = x.double() @ w.double().t() + (b.double() if bias else 0)
    cub = torch.addmm(b, x, w.t()) if bias else x @ w.t()
    ec = _err(cub, ref)
    for v in forms:
        out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        g(x, w, out, b, v)
        e = _err(out, ref)
        assert e[0] <= ec[0] * 1.02 + 1e-7 and e[1] <= ec[1] * 1.02 + 1e-7, (v, e, ec)
        # PDL on == off, bitwise
        out2 = torch.empty_like(out)
        g(x, w, out2, b, v, True)
        assert torch.equal(out, out2)


@pytest.mark.parametrize("v", [0, 1, 2])
def test_graph_replay_equals_eager(gemm, v):
    g, _ = gemm
    M, N, K = 2560, 768, 768
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(N, K, device="cuda") / K**0.5).bfloat16()
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    g(x, w, out, None, v)
    eager = out.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        g(x, w, out, None, v, True)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g(x, w, out, None, v, True)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.parametrize("A", [1, 5, 48])
@pytest.mark.parametrize("L", [128, 384, 512])
def test_routed_block_equals_cublas_block(A, L):
    from foldjet_engine.kernels.conditioned_transition.cuda import dit_gemm_route as R
    from foldjet_engine.modules import TokenDiT

    torch.manual_seed(0)
    blk = TokenDiT("protenix", 768, 384, 128, 16, 2)
    for p in blk.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else torch.nn.init.normal_(p, mean=0.3, std=0.2)
    blk = blk.float().cuda().eval().requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(A, 1, L, 768, device="cuda", generator=g).bfloat16()
    cond = (torch.randn(1, 1, L, 384, device="cuda", generator=g) * 2 + 0.7).bfloat16().expand(A, 1, L, 384)
    pair = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, device="cuda", dtype=torch.bool)
    blk.set_backend("cuda")
    saved = R._MODE
    try:
        outs = {}
        for mode in ("0", "1"):
            R._MODE = mode
            with torch.no_grad():
                outs[mode] = blk(x, cond, pair, mask).float()
    finally:
        R._MODE = saved
    assert torch.equal(outs["0"], outs["1"])
