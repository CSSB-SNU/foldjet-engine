"""time one core: usage python speed.py base|o64 DH L...   (env O64_DEFS=A;B for o64)"""
import os
import sys
import time

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

which, dh = sys.argv[1], int(sys.argv[2])
dev = "cuda"
if which == "base":
    core = t64.core_h16(); fn = lambda q, k, v, bp, sc: core.triattn_fwd_h16(q, k, v, bp, sc, False)[0]
elif which == "n64":
    core = getattr(t64, os.environ.get("N64CORE", "core_n64"))(tuple(x for x in os.environ.get("O64_DEFS", "").split(";") if x)); fn = lambda q, k, v, bp, sc: core.triattn_fwd_n64(q, k, v, bp, sc, False)[0]
else:
    core = t64.core_o64(tuple(x for x in os.environ.get("O64_DEFS", "").split(";") if x)); fn = lambda q, k, v, bp, sc: core.triattn_fwd_o64(q, k, v, bp, sc, False)[0]
for L in map(int, sys.argv[3:]):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, L, L, 4, dh, device=dev).half() for _ in range(3))
    bp = t64.pad_bias((torch.randn(1, 4, L, L, device=dev) * 2).half())
    f = lambda: fn(q, k, v, bp, dh**-0.5)
    for _ in range(3): f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): f()
    best = 1e9
    for _rd in range(9):
        t = time.perf_counter()
        for _ in range(30): g.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / 30 * 1e6)
    print(f"{which} {os.environ.get('O64_DEFS','')} dh={dh} L={L} {best:.1f}us", flush=True)
