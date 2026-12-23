"""trunk_scale.py: CUDA-graph replay time of one RFD4Trunk pass (random init, inference, bf16 autocast, backend cuda) at extent N with R real rows.
usage: trunk_scale.py N:R [N:R ...]   (env PROF=1: kernel table of one replay at each case)"""
import os
import sys

import torch

from foldjet_engine.modules.rfd4 import RFD4Trunk

dev = "cuda"
torch.manual_seed(0)
m = RFD4Trunk(backend="cuda").to(dev).eval()
for p in m.parameters():
    if p.dim() > 1 and p.requires_grad:
        torch.nn.init.normal_(p, std=0.05)


def case(N, R):
    s = torch.randn(1, N, 768, device=dev)
    z = torch.randn(1, N, N, 384, device=dev).bfloat16()
    c = torch.randn(1, N, 256, device=dev)
    mask = torch.zeros(1, N, dtype=torch.bool, device=dev)
    mask[:, :R] = True
    return s.bfloat16(), z, c.bfloat16(), mask


res = {}
for spec in sys.argv[1:]:
    N, R = map(int, spec.split(":"))
    s, z, c, mask = case(N, R)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        why = m._supports_cuda(s, z, c, mask)
        print(spec, "supports_cuda:", why, flush=True)
        for _ in range(3):
            m(s, z, c, mask)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = m(s, z, c, mask)
        g.replay(); torch.cuda.synchronize()
        ts = []
        for _ in range(9):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                g.replay()
            b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) / 10)
        ts = sorted(ts[1:])
        print(f"TRUNK {spec} median {ts[len(ts)//2]:.3f} ms  min {ts[0]:.3f} max {ts[-1]:.3f}", flush=True)
        if os.environ.get("PROF"):
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                g.replay(); torch.cuda.synchronize()
            rows = sorted(((getattr(e, "self_device_time_total", 0), e.count, e.key) for e in pr.key_averages() if e.count), reverse=True)
            tot = sum(r[0] for r in rows)
            print(f"PROF {spec} kernel total {tot/1e3:.3f} ms")
            for t, cn, k in rows[:22]:
                print(f"  {t/1e3:8.3f} ms x{cn:3d}  {k[:120]}")
