"""warm CUDA-graph time of front / core / tail / module of the d_pair-128 H100 eval path.  usage: python parts.py L..."""
import sys
import time

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64


def bench(fn, n=40, rounds=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    best = 1e9
    for _ in range(rounds):
        t = time.perf_counter()
        for _ in range(n):
            g.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / n * 1e6)
    return best


dev = "cuda"
torch.manual_seed(0)
for L in map(int, sys.argv[1:]):
    B, H, D = 1, 4, 32
    q, k, v = (torch.randn(B, L, L, H, D, device=dev).half() for _ in range(3))
    bias = t64.pad_bias(torch.randn(B, H, L, L, device=dev).half())
    core = t64.core_h16()
    tc = bench(lambda: core.triattn_fwd_h16(q, k, v, bias, D**-0.5, False)[0])
    fe = t64._front_tail()
    x = torch.randn(L * L, 128, device=dev).bfloat16()
    lnw, lnb = torch.ones(128, device=dev), torch.zeros(128, device=dev)
    w = [torch.randn(128, 128, device=dev) * 0.05 for _ in range(3)]
    wg, wb, wo = torch.randn(128, 128, device=dev) * 0.05, torch.randn(4, 128, device=dev) * 0.05, torch.randn(128, 128, device=dev) * 0.05
    w4, wb16, wo16 = hs._pack_params(*w, wg, wb, wo)
    empty = torch.empty(0, device=dev)
    tf = bench(lambda: fe.tri_front(x, lnw, lnb, 1e-5, w4, wb16, empty.bool(), B, L, D**-0.5, False, True, False, True)[0])
    o = torch.randn(L * L, 128, device=dev).bfloat16()
    tt = bench(lambda: fe.tri_tail(empty.bfloat16(), o, x, wo16, empty.bfloat16(), L, False, None, bo=None, gb=None, wg=w4[3 * 128:], lnw=lnw, lnb=lnb, eps=1e-5))
    print(f"L={L} front {tf:.1f} core {tc:.1f} tail {tt:.1f} sum {tf+tc+tt:.1f} us", flush=True)
