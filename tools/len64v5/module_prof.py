"""Per-kernel GPU time inside the TriangleAttention module (cuda backend), torch.profiler (CUPTI), warm, mean of N calls.
usage: python module_prof.py DH L...   Prints per L the kernels sorted by time, then a one-line group split
(front GEMM / layernorm+elementwise / attention / back GEMM / other) and per-token ns of each group."""

import sys

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet_engine.modules.triangle import TriangleAttention

KW = {32: (128, 4, {}), 16: (64, 4, {"model": "af3"})}


def mk(dh, backend):
    d, h, kw = KW[dh]
    torch.manual_seed(0)
    m = TriangleAttention(d, h, starting=True, master_weights=True, backend=backend, **kw).cuda().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    return m


dh = int(sys.argv[1])
d = KW[dh][0]
m = mk(dh, "cuda")
N = 5
for L in map(int, sys.argv[2:]):
    x = torch.randn(1, L, L, d, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 17 :] = False
    with torch.no_grad():
        for _ in range(3):
            m(x, mask=mask)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(N):
                m(x, mask=mask)
            torch.cuda.synchronize()
    ev = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    agg = {}
    for e in ev:
        agg.setdefault(e.name, [0.0, 0])
        agg[e.name][0] += e.device_time
        agg[e.name][1] += 1
    tot = sum(v[0] for v in agg.values()) / N
    print(f"\n## dh={dh} L={L}  GPU busy {tot:.1f} us/call, {tot / L**2 * 1e3:.3f} ns/token")
    for n, (t, c) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        print(f"  {t / N:8.1f} us  x{c // N}  {n[:110]}")
