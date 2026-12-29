"""us per pair row of old128 / n64 / n64d at L with a varying number of pair rows N (wave quantization: the task count is B*H*ceil(N/3)*(L/128) for n64d)."""
import sys
import time

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

L = int(sys.argv[1]); dh = 32
old = hs.core_h16(); old_o = t64.core_h16(); n64 = t64.core_n64(); n64d = t64.core_n64d()
odd = L % 128 == 64
for N in map(int, sys.argv[2:]):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, N, L, 4, dh, device="cuda").half() for _ in range(3))
    bias = (torch.randn(1, 4, L, L, device="cuda") * 2).half()
    bp = t64.pad_bias(bias)
    fns = {"old": lambda: (old_o if odd else old).triattn_fwd_h16(q, k, v, bp, dh**-0.5, False)[0],
           "n64": lambda: n64.triattn_fwd_n64(q, k, v, bp, dh**-0.5, False)[0],
           "n64d": lambda: n64d.triattn_fwd_n64(q, k, v, bp, dh**-0.5, False)[0]}
    out = {}
    for n, f in fns.items():
        for _ in range(3): f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): f()
        best = 1e9
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(20): g.replay()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t) / 20 * 1e6)
        out[n] = best
    t3 = 4 * ((N + 2) // 3) * (L // 128)
    print(f"QUANT L={L} N={N} n64d_tasks={t3} waves={t3/132:.2f} " + " ".join(f"{n} {out[n]:.1f}us ({out[n]/N*1000:.0f}ns/row)" for n in out), flush=True)
