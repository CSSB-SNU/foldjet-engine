"""n64d trace by task kind (static schedule: task t = cta + lt * grid; kind B when t >= TA) and per-CTA span (wave quantisation).  usage: python trace2.py L [N]  (needs N64_TRACE; static schedule: N * 4 * ... < 16 * grid tasks)"""
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

core = t64.core_n64d(("N64_TRACE=1",))
L = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else L
dh, H = 32, 4
torch.manual_seed(0)
q, k, v = (torch.randn(1, N, L, H, dh, device="cuda").half() for _ in range(3))
bias = (torch.randn(1, H, L, L, device="cuda") * 2).half()
for _ in range(3):
    core.triattn_fwd_n64(q, k, v, bias, dh**-0.5, False)
torch.cuda.synchronize()
grid = torch.cuda.get_device_properties(0).multi_processor_count
tr = core.triattn_trace(grid).double()
nb = L // 64
NG3, NG6 = (N + 2) // 3, (N + 5) // 6
TA, TB = H * (nb // 2) * NG3, H * (nb % 2) * NG6
ntasks = TA + TB
grid = min(grid, ntasks)
print(f"L={L} N={N} nb={nb} tasks A={TA} B={TB} grid={grid} tasks/CTA={ntasks / grid:.2f}")
ka, kb, spans = [], [], []
for c in range(grid):
    ts = [lt for lt in range(16) if tr[c, lt, 5] != 0]
    if not ts: continue
    spans.append((tr[c, ts[-1], 5] - tr[c, ts[0], 0]).item())
    for lt in ts:
        t = c + lt * grid
        r = tr[c, lt]
        (ka if t < TA else kb).append(((r[5] - r[0]).item(), (r[4] - r[3]).item(), (r[1] - r[0]).item()))
med = lambda xs, i: sorted(x[i] for x in xs)[len(xs) // 2] if xs else float("nan")
for name, xs in (("A", ka), ("B", kb)):
    print(f"kind {name}: n={len(xs)} median total {med(xs,0):.0f} loop {med(xs,1):.0f} qwait {med(xs,2):.0f} cycles")
sp = sorted(spans)
print(f"CTA span cycles: min {sp[0]:.0f} median {sp[len(sp)//2]:.0f} max {sp[-1]:.0f}  (max/median {sp[-1]/sp[len(sp)//2]:.3f})")
