"""Per-kernel GPU time of the cuda MSAPairWeightedAveraging forward (S 384) at 768 / 832 / 896 (and 576 neighbours): usage python tl.py L,L,..."""
import copy
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet_engine.measure import config as C
from foldjet_engine.modules.msa import MSAPairWeightedAveraging

m = C.cast(copy.deepcopy(MSAPairWeightedAveraging(d_msa=64, d_pair=128, n_head=8, d_hidden=32, p_drop=0.0).cuda().float()), "master")
m.set_backend("cuda"); m.eval()
for L in [int(x) for x in sys.argv[1].split(",")]:
    inp = m.make_inputs(length=L, samples=1, depth=384, dtype=torch.bfloat16, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3): m(**inp)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(5): m(**inp)
            torch.cuda.synchronize()
    tot = 0; rows = []
    for e in p.key_averages():
        if e.device_time_total > 0 and e.key != "": rows.append((e.device_time_total / 5, e.key[:70], e.count // 5))
    rows.sort(reverse=True)
    print(f"== L {L}  total {sum(r[0] for r in rows):.0f} us", flush=True)
    for r in rows[:7]: print(f"   {r[0]:8.1f} us x{r[2]}  {r[1]}", flush=True)
