"""Module-level cliff table, one process: TriangleAttention (dh 32: d128 H4) and TriangleAttentionAF3 (dh 16: d64 H4, gated), cuda vs pytorch,
L = 64..960 step 64, warm CUDA graph, interleaved rounds, minimum.  The cuda backend is timed with both odd-length cores
(``t64.N64Q_L`` toggled in the process: column old = core_n64d at every odd 64-multiple, column n64d = the production routing with core_n64q).
usage: python module_table.py [dh ...]   env LS=64,128,... to restrict."""

import os
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
from foldjet_engine.modules.triangle import TriangleAttention

dev = "cuda"
KW = {32: (128, 4, {}), 16: (64, 4, {"model": "af3"})}
LS = [int(x) for x in os.environ.get("LS", ",".join(str(64 * i) for i in range(1, 16))).split(",")]
ROUTES = {"old": {32: (0, -1), 16: (0, -1)}, "n64d": dict(t64.N64Q_L)}  # odd lengths on core_n64d only ("old") / with core_n64q where t64.N64Q_L routes it ("n64d" column)


def mk(dh, backend):
    d, h, kw = KW[dh]
    torch.manual_seed(0)
    m = TriangleAttention(d, h, starting=True, master_weights=True, backend=backend, **kw).cuda().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    return m


def graph_time(fn, reps=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(3):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1e3 / (3 * reps))
    return best


for dh in map(int, sys.argv[1:] or ["32", "16"]):
    d = KW[dh][0]
    mc, mp = mk(dh, "cuda"), mk(dh, "pytorch")
    res = {r: {} for r in (*ROUTES, "torch")}
    for L in LS:
        x = torch.randn(1, L, L, d, device=dev, dtype=torch.bfloat16)
        mask = torch.ones(1, L, dtype=torch.bool, device=dev)
        mask[0, L - 17 :] = False
        with torch.no_grad():
            for r, ev in ROUTES.items():
                t64.N64Q_L = ev
                res[r][L] = graph_time(lambda: mc(x, mask=mask))

            def ref():
                with torch.autocast("cuda", torch.bfloat16):
                    return mp(x, mask=mask)

            res["torch"][L] = graph_time(ref, 3)
        x = None  # free the activation before the next L (del would leave the name unbound for the lint pass)
    print(f"\n== module dh={dh} (d={d}); us per call, per-token ns = us/L^2*1e3... cliff = pt(L)/mean(pt(L-64), pt(L+64)) ==")
    print("   L |  n64d  n64q | n64q/n64d | cliff_n64d cliff_n64q | torch")
    for i, L in enumerate(LS):
        def cl(r):
            if 0 < i < len(LS) - 1:
                pt = lambda l: res[r][l] / l**2
                return pt(L) / (0.5 * (pt(LS[i - 1]) + pt(LS[i + 1])))
            return float("nan")
        print(f"{L:4d} | {res['old'][L]:6.1f} {res['n64d'][L]:6.1f} | {res['n64d'][L] / res['old'][L]:7.3f} | {cl('old'):8.3f} {cl('n64d'):9.3f} | {res['torch'][L]:7.1f}")
