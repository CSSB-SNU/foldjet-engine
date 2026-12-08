"""Top GPU kernels of one whole pass (grad pass by default, argv 'ng' for the no-grad pass) on the engine config + shared bias:
imports whole_pass's model setup without its timing loop (WP_SETUP_ONLY=1)."""
import os, sys
os.environ["WP_SETUP_ONLY"] = "1"
sys.argv = [sys.argv[0], "shared"] + sys.argv[1:]
from collections import defaultdict
import torch
import whole_pass as W
f = W.ng if "ng" in sys.argv else W.gp
for _ in range(3): f()
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    f(); torch.cuda.synchronize()
ks, kn = defaultdict(float), defaultdict(int)
for e in prof.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        ks[e.name[:80]] += e.device_time; kn[e.name[:80]] += 1
tot = sum(ks.values())
print(f"== {'no-grad' if 'ng' in sys.argv else 'grad'} pass: kernel sum {tot / 1e3:.2f} ms, {sum(kn.values())} kernels", flush=True)
for k, v in sorted(ks.items(), key=lambda kv: -kv[1])[:45]:
    print(f"  {v / 1e3:7.3f} ms {100 * v / tot:5.1f} % x{kn[k]:3d}  {k}", flush=True)
