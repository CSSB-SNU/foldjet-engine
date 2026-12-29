"""Kernel breakdown of one module step (eval, CUDA kernels summed by name) at several lengths.
usage: python prof.py KIND L1,L2 [--A 5] [--dtype bfloat16]"""
import sys

import torch

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "pad_bound"))
import importlib.util

spec = importlib.util.spec_from_file_location("bound_mod", __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "pad_bound", "bound.py"))
src = open(spec.origin).read().replace("\nmain()\n", "\n")
ns = {}
exec(compile(src, "bound.py", "exec"), ns)
from torch.profiler import ProfilerActivity, profile

kind = sys.argv[1]; lens = [int(x) for x in sys.argv[2].split(",")]
A = int(sys.argv[sys.argv.index("--A") + 1]) if "--A" in sys.argv else 5
dt = sys.argv[sys.argv.index("--dtype") + 1] if "--dtype" in sys.argv else "bfloat16"
for L in lens:
    st = ns["build_eval"](kind, L, A, dt)
    for _ in range(3): st()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): st()
        torch.cuda.synchronize()
    rows = {}
    for e in p.key_averages():
        if e.device_time_total > 0:
            rows[e.key] = e.device_time_total / 5
    tot = sum(rows.values())
    print(f"== {kind} L={L} A={A} {dt} total_us={tot:.1f}")
    for k, v in sorted(rows.items(), key=lambda x: -x[1])[:22]:
        print(f"  {v:8.1f} {100*v/tot:5.1f}%  {k[:110]}")
