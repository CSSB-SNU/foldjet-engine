"""Per-kernel CUDA time of chosen cases (cuda backend, warm), one JSON line per case.
usage: python prof.py OUT.jsonl SPEC...   SPEC = Module|kwargsjson|mode|L1,L2,..."""
import copy, dataclasses, json, sys, collections
import torch
from torch.profiler import profile, ProfilerActivity
from foldjet_engine.measure import config as C, speed as S
from foldjet_engine.modules.primitives import unpadded_masks

cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
cases = {}
for case in C.cases(cfg):
    cases.setdefault((case.module, json.dumps(case.kwargs, sort_keys=True), case.mode), case)
dev = torch.device("cuda")
out = open(sys.argv[1], "a")
for spec in sys.argv[2:]:
    mod, kw, mode, lens = spec.split("|")[:4]
    kwd = json.loads(kw)
    case0 = next(c for (m_, k_, md_), c in cases.items() if m_ == mod and md_ == mode and all(c.kwargs.get(a) == b for a, b in kwd.items()))
    for L in [int(x) for x in lens.split(",")]:
        case = dataclasses.replace(case0, length=L)
        base = C.build(case, device=dev)
        m = copy.deepcopy(base)
        with unpadded_masks():
            inputs = C.inputs(case, m, device=dev)
        step = S.make_step(m, inputs, backend="cuda", train=mode == "train", autocast=C.autocast(case), seed=0, compile_mode=None, keep_expanded=C.keeps_expanded(case))
        for _ in range(4):
            step()
        torch.cuda.synchronize()
        N = 10
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(N):
                step()
            torch.cuda.synchronize()
        agg = collections.OrderedDict()
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                a = agg.setdefault(e.name[:90], [0.0, 0]); a[0] += e.device_time / N; a[1] += 1
        tot = sum(v[0] for v in agg.values())
        rec = {"module": mod, "kwargs": kwd, "mode": mode, "L": L, "total_us": round(tot, 1),
               "kernels": [[k, round(v[0], 1), v[1] // N] for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])[:14]]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(mod, kwd, mode, L, "total_us", rec["total_us"], flush=True)
        for k in rec["kernels"]:
            print("   %9.1f us x%-3d %s" % (k[1], k[2], k[0]), flush=True)
        step = m = inputs = None
        torch.cuda.empty_cache()
