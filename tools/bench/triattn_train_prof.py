"""Kernel table of one TriangleAttention training step (forward + backward), eager steady state, summed over names (us per step).

    python tools/bench/triattn_train_prof.py --flavour af2 --length 256 [--stmt "up.AF2_FUSED_128=True"] [--frozen]
"""

import argparse
import sys

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from triattn_train_ab import build, inputs, make_step  # noqa: E402

from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up  # noqa: E402,F401

p = argparse.ArgumentParser()
p.add_argument("--flavour", default="boltz")
p.add_argument("--length", type=int, default=256)
p.add_argument("--stmt", default="")
p.add_argument("--frozen", action="store_true")
p.add_argument("--starting", type=int, default=1)
a = p.parse_args()
exec(a.stmt)
x, dy, mask = inputs(a.length, 1)
m = build(a.flavour, bool(a.starting), "cuda")
step, _ = make_step(m, x, dy, mask, a.frozen, a.flavour)
for _ in range(5):
    step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        step()
    torch.cuda.synchronize()
tot = 0.0
rows = []
for e in prof.key_averages():
    t = e.device_time_total / 10
    tot += t
    rows.append((t, e.count // 10, e.key))
for t, c, k in sorted(rows, reverse=True)[:22]:
    print(f"{t:8.1f} us  x{c}  {k[:100]}")
print(f"TOTAL kernel time {tot:.1f} us per step  ({a.flavour} L={a.length} stmt={a.stmt!r} frozen={a.frozen})")
