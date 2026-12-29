"""per-task timeline of the n64d consumer warpgroup 0 (clock64 cycles): qwait (Q arrival), fill1 (first QK^T), fill2 (second), loop, epilogue.  usage: python trace.py L [N]"""
import os
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

core = t64.core_n64d(("N64_TRACE=1", *[d for d in os.environ.get("TRACE_DEFS", "").split(";") if d]))
L = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else L
dh = 32
torch.manual_seed(0)
q, k, v = (torch.randn(1, N, L, 4, dh, device="cuda").half() for _ in range(3))
bias = (torch.randn(1, 4, L, L, device="cuda") * 2).half()
for _ in range(3):
    core.triattn_fwd_n64(q, k, v, bias, dh**-0.5, False)
torch.cuda.synchronize()
grid = torch.cuda.get_device_properties(0).multi_processor_count
tr = core.triattn_trace(grid).double()   # [grid, 16, 6]
nk = L // 64
rows = []
for c in range(grid):
    for t in range(16):
        r = tr[c, t]
        if r[5] == 0:
            continue
        rows.append(r)
R = torch.stack(rows)
qw, f1, f2, lp, ep = (R[:, 1] - R[:, 0]), (R[:, 2] - R[:, 1]), (R[:, 3] - R[:, 2]), (R[:, 4] - R[:, 3]), (R[:, 5] - R[:, 4])
tot = R[:, 5] - R[:, 0]
m = lambda x: x.median().item()
print(f"TRACE L={L} N={N} nk={nk} tasks={len(rows)} median cycles: qwait {m(qw):.0f} fill1 {m(f1):.0f} fill2 {m(f2):.0f} loop {m(lp):.0f} (per sub-step {m(lp)/(3*nk-2):.0f}) epilogue {m(ep):.0f} total {m(tot):.0f}")
print(f"TRACE fractions: qwait {m(qw)/m(tot):.3f} fill {(m(f1)+m(f2))/m(tot):.3f} loop {m(lp)/m(tot):.3f} epilogue {m(ep)/m(tot):.3f}", flush=True)
