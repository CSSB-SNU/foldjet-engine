"""colabfold-cuda #870's one-wave short-M forms of the token DiT GEMMs (``gemm_bf16_persist_sm90.cu`` variants 3 and 4, routed by
``dit_gemm_route`` with ``FOLDJET_ENGINE_TOKEN_H100_DIT_SHORT``, default on).

- Variant 3 (transposed 64 weight rows x 48 / 24 token rows: out, squeeze) and variant 4 (64 x 192 / 96: q|k|v|g with bias) are bit-identical
  to cuBLAS's bf16 product (f32 accumulate, k in order, one rounding) at row counts inside and outside a tile, with a strided A operand; and
  no further from the float64 product than cuBLAS.
- A captured graph replayed after its inputs change == eager on the new inputs (the rows are read after the PDL wait).
- The token DiT block with the short forms == the block on cuBLAS (route off), bitwise, at A = 1 (M <= 528) and A = 5 (not routed).
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

ROWS = [1, 7, 24, 48, 63, 128, 200, 256, 257, 264, 265, 333, 384, 512, 528]
#: (name, N, K, bias, variant)
PRODUCTS = [("out", 768, 768, False, 3), ("down", 768, 1536, False, 3), ("qkvg", 3072, 768, True, 4)]


def _err(o: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = o.double() - ref
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), (d.abs().max() / ref.abs().max()).item()


@pytest.fixture(scope="module")
def gemm():
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_bf16_persist as G

    return G.DitGemm(0)


@pytest.mark.parametrize(("name", "N", "K", "bias", "v"), PRODUCTS)
@pytest.mark.parametrize("M", ROWS)
def test_short_forms_bit_identical_to_cublas(gemm, name, N, K, bias, v, M):
    torch.manual_seed(M * 7 + N)
    buf = torch.randn(M, 3072 if name == "out" else K, device="cuda", dtype=torch.bfloat16)
    x = buf[:, :K]  # out reads a column view of the q|k|v|g buffer
    w = (torch.randn(N, K, device="cuda") / K**0.5).bfloat16()
    b = torch.randn(N, device="cuda").bfloat16() if bias else None
    cub = torch.addmm(b, x, w.t()) if bias else x @ w.t()
    for pdl in (False, True):
        out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
        gemm(x, w, out, b, v, pdl)
        assert torch.equal(out, cub), (name, M, pdl, (out.float() - cub.float()).abs().max().item())
    if M >= 24:
        ref = x.double() @ w.double().t() + (b.double() if bias else 0)
        e, ec = _err(out, ref), _err(cub, ref)
        assert e[0] <= ec[0] * 1.0001 + 1e-9 and e[1] <= ec[1] * 1.0001 + 1e-9


@pytest.mark.parametrize(("M", "v", "N", "K"), [(200, 3, 768, 768), (512, 3, 768, 1536), (256, 4, 3072, 768)])
def test_graph_replay_on_new_inputs(gemm, M, v, N, K):
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(N, K, device="cuda") / K**0.5).bfloat16()
    b = torch.randn(N, device="cuda").bfloat16() if v == 4 else None
    y = torch.empty(M, K, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

    def body():  # a producer kernel right before the GEMM (the PDL predecessor), then the GEMM on its output
        torch.mul(x, 1.5, out=y)
        gemm(y, w, out, b, v, True)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        body()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for seed in range(3):
        torch.manual_seed(100 + seed)
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        y2 = x * 1.5
        ref = torch.addmm(b, y2, w.t()) if b is not None else y2 @ w.t()
        assert torch.equal(out, ref), seed


def test_route_table():
    from foldjet_engine.kernels.conditioned_transition.cuda import dit_gemm_route as R

    saved = R._SHORT, R._MODE
    try:
        R._SHORT, R._MODE = True, "0"
        assert R.pick(528, 768, 768, False) == 3 and R.pick(529, 768, 768, False) is None
        assert R.pick(256, 3072, 768, True) == 4 and R.pick(257, 3072, 768, True) is None
        assert R.pick(256, 768, 1536, False) is None  # squeeze stays on cuBLAS
        R._SHORT = False
        assert R.pick(128, 768, 768, False) is None
    finally:
        R._SHORT, R._MODE = saved


@pytest.mark.parametrize("A", [1, 5])
@pytest.mark.parametrize("L", [128, 192, 256, 512])
def test_short_block_equals_cublas_block(A, L):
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
    saved = R._SHORT, R._MODE
    try:
        outs = {}
        for short in (False, True):
            R._SHORT, R._MODE = short, "0"
            with torch.no_grad():
                outs[short] = blk(x, cond, pair, mask).float()
    finally:
        R._SHORT, R._MODE = saved
    assert torch.equal(outs[False], outs[True])
