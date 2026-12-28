"""The fastest bit-identical cuBLASLt algorithm for the H100 token DiT training GEMMs (``lt_nomemset.Selector._fastest``, >= ``FAST_ROWS`` rows)."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

BF = torch.bfloat16
# (N, K, bias, backward): forward x [M, K] W [N, K]^T; backward d [M, K] W [K, N]
PRODUCTS = [
    (3072, 384, False, False),
    (3072, 768, True, False),
    (3072, 768, False, False),
    (768, 1536, False, False),
    (1536, 768, False, True),
    (768, 768, False, True),
    (384, 3072, False, True),
]


def _case(M, N, K, bias, backward):
    g = torch.Generator("cuda").manual_seed(M + N + K)
    x = torch.randn(M, K, device="cuda", dtype=BF, generator=g)
    w = torch.randn(K, N, device="cuda", dtype=BF, generator=g) if backward else torch.randn(N, K, device="cuda", dtype=BF, generator=g).t()
    b = torch.randn(N, device="cuda", dtype=BF, generator=g) if bias else None
    return x, w, b, (lambda: torch.addmm(b, x, w)) if bias else (lambda: torch.mm(x, w))


@pytest.mark.parametrize("M", [6144, 24576])
@pytest.mark.parametrize("N,K,bias,backward", PRODUCTS)
def test_bits_fp64_and_replay(M, N, K, bias, backward):
    from foldjet_engine.kernels.conditioned_transition.cuda import lt_nomemset as L

    s = L.Selector(torch.device("cuda", 0))
    x, w, b, ref = _case(M, N, K, bias, backward)
    out, base = s.mm(x, w, b, ref), ref()
    assert not [e for e in s.errors if "probe:" in e], s.errors
    assert len(s.log) == 1  # one winner was timed against the reference
    assert torch.equal(out, base)
    gold = x[:2048].double() @ w.double() + (b.double() if bias else 0)
    assert (out[:2048].double() - gold).norm() / gold.norm() < 1.8e-3  # one bf16 rounding of the fp32 accumulation
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = s.mm(x, w, b, ref)
    x.copy_(x.flip(0))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, ref())


def test_fp32_output_and_small_products_keep_the_old_rule(monkeypatch):
    from foldjet_engine.kernels.conditioned_transition.cuda import lt_nomemset as L

    monkeypatch.setattr(L.Selector, "_fastest", lambda *a: pytest.fail("the fastest-candidate rule ran"))
    s = L.Selector(torch.device("cuda", 0))
    x, w, _, ref = _case(2560, 768, 768, False, False)
    assert torch.equal(s.mm(x, w, None, ref), ref())
    d = torch.randn(6144, 768, device="cuda", dtype=BF)
    y = torch.randn(6144, 768, device="cuda", dtype=BF)
    ref32 = lambda: torch.mm(d.t(), y, out_dtype=torch.float32)
    assert torch.equal(s.mm(d.t(), y, None, ref32, fp32_out=True), ref32())
