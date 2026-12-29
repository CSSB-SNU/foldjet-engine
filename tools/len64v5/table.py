"""old-128 route vs native-64 routes, same process, warm CUDA graph, interleaved rounds, minimum.
usage: python table.py DH L...   routes: old128 (production core_h16 at 128-multiples, the tail-tile base core with padded bias at odd 64-multiples),
w64c2 / w64c3 (native 64-query / 64-key core, 2 / 3 consumer warpgroups, no padding), o64 (odd lengths only: 128-query layout + 64-key tail pipeline + four-row tail tasks)."""
import os
import sys
import time

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

dev = "cuda"
dh = int(sys.argv[1])
routes = os.environ.get("ROUTES", "old128,w64c2,n64").split(",")
old_even = hs.core_h16()
old_odd = t64.core_h16()
w64 = t64.core_w64()
n64 = t64.core_n64() if "n64" in routes else None
n64d = (t64.load_extension(name="triattn_h100_core_n64d_altbase_v1", sources=[os.environ["ALT_SRC"]], extra_cuda_cflags=t64._flags(), verbose=True) if os.environ.get("ALT_SRC") else t64.core_n64d(tuple(x for x in os.environ.get("O64_DEFS", "").split(";") if x)) if "n64d" in routes else None)
B, H = 1, 4
for L in map(int, sys.argv[2:]):
    odd = L % 128 == 64
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, L, L, H, dh, device=dev).half() for _ in range(3))
    bias = (torch.randn(B, H, L, L, device=dev) * 2).half()
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    fns = {}
    fns["old128"] = (lambda: (old_odd if odd else old_even).triattn_fwd_h16(q, k, v, bp, sc, False)[0])
    for cw in (2, 3):
        fns[f"w64c{cw}"] = (lambda cw=cw: w64.triattn_fwd_w64(q, k, v, bias, sc, False, None, True, None, None, False, cw)[0])
    if n64d is not None:
        fns["n64d"] = lambda: n64d.triattn_fwd_n64(q, k, v, bp, sc, False)[0]
    if n64 is not None:
        fns["n64"] = lambda: n64.triattn_fwd_n64(q, k, v, bp, sc, False)[0]
    names = [r for r in routes if r in fns]
    graphs = {}
    for n in names:
        for _ in range(3):
            fns[n]()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fns[n]()
        graphs[n] = g
    best = dict.fromkeys(names, 1000000000.0)
    for _rd in range(9):
        for n in names:
            t = time.perf_counter()
            for _ in range(30):
                graphs[n].replay()
            torch.cuda.synchronize()
            best[n] = min(best[n], (time.perf_counter() - t) / 30 * 1e6)
    print(f"TABLE dh={dh} L={L} " + " ".join(f"{n} {best[n]:.1f}" for n in names) + f"  | best/old128 {min(best.values())/best['old128']:.3f}" + "".join(f" {n}/old128 {best[n]/best['old128']:.3f}" for n in names if n.startswith("n64")), flush=True)
