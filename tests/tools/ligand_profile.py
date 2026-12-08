"""Where the time goes: CUDA kernel table of one LigandMPNN step (ours), grouped by stage via record_function ranges.

usage: python ligand_profile.py L [eval|train] [variant, e.g. "ours triton bf16"]
"""

import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(__file__))
from ligand_bench import build, dev, synthetic  # noqa: E402

L = int(sys.argv[1])
train = (sys.argv[2] if len(sys.argv) > 2 else "eval") == "train"
variant = sys.argv[3] if len(sys.argv) > 3 else "ours triton bf16"
ck = torch.load(os.path.join(os.environ["FOLDJET_LIGAND_PARAMS"], "ligandmpnn_v_32_010_25.pt"), map_location="cpu", weights_only=False)
fd = synthetic(L, 25)
m, step = build(variant, ck, fd, train)
for _ in range(3):
    step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    step()
    torch.cuda.synchronize()
rows = [e for e in prof.key_averages() if e.device_time_total > 0 and e.device_type.name == "CUDA"] if False else prof.key_averages()
rows = sorted(rows, key=lambda e: -e.self_device_time_total)
tot = sum(e.self_device_time_total for e in rows)
print(f"total device time {tot / 1e3:.3f} ms")
for e in rows[:28]:
    print(f"{e.self_device_time_total / 1e3:8.3f} ms {100 * e.self_device_time_total / tot:5.1f}% x{e.count:3d}  {e.key[:100]}")
