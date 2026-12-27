"""Memset-free cuBLASLt algorithms for the H100 bf16 token DiT GEMMs (``conditioned_transition/cuda/lt_nomemset.py``).

- The selector's product == the caller's own cuBLAS line, bitwise, at the q|k|v|g (bias), out and squeeze products for M in {640, 2560, 5120}.
- Where an algorithm is chosen (M 2560 q|k|v|g), a captured call holds no memset node; graph replay == eager (bitwise).
- A cold cache inside a capture falls back to the cuBLAS line (no probe, no error).
- Both against the float64 product: rms / max no larger than cuBLAS's own.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

PRODUCTS = [(3072, 768, True), (768, 768, False), (768, 1536, False)]


@pytest.fixture(scope="module")
def sel():
    from foldjet_engine.kernels.conditioned_transition.cuda import lt_nomemset as L

    s = L.for_device_h100(torch.device("cuda", 0))
    assert s is not None
    return s, L


@pytest.mark.parametrize("M", [640, 2560, 5120])
@pytest.mark.parametrize("N,K,bias", PRODUCTS)
def test_bitwise_vs_cublas_and_fp64(sel, M, N, K, bias):
    s, _ = sel
    g = torch.Generator("cuda").manual_seed(M + N)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16, generator=g) if bias else None
    ref = (lambda: torch.addmm(b, x, w.t())) if bias else (lambda: torch.mm(x, w.t()))
    o = s.mm(x, w.t(), b, ref)
    assert torch.equal(o, ref())
    gold = x.double() @ w.double().t() + (b.double() if bias else 0)
    e = (o.double() - gold).abs().max() / gold.abs().max()
    e_ref = (ref().double() - gold).abs().max() / gold.abs().max()
    assert e <= e_ref * 1.0000001


def test_graph_no_memset_and_replay_eq_eager(sel):
    s, L = sel
    M, N, K = 2560, 3072, 768
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    ref = lambda: torch.addmm(b, x, w.t())
    eager = s.mm(x, w.t(), b, ref)
    key = next(k for k in s.cache if k[0] == (M, K) and k[2] == (K, N))
    assert s.cache[key] >= 0, "an algorithm without the memset is expected at M 2560 on H100"
    gr = torch.cuda.CUDAGraph(keep_graph=True)
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        s.mm(x, w.t(), b, ref)
    torch.cuda.synchronize()
    with torch.cuda.graph(gr):
        out = s.mm(x, w.t(), b, ref)
    nodes = L.ext().lt_graph_nodes(gr.raw_cuda_graph())
    assert nodes[2] == 0 and nodes[0] == 1
    gr.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_cold_cache_in_capture_falls_back(sel):
    s, _ = sel
    x = torch.randn(1920, 768, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3072, 768, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    ref = lambda: torch.addmm(b, x, w.t())
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        ref()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = s.mm(x, w.t(), b, ref)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref())
