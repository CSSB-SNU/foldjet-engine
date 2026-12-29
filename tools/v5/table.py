"""Per length: plain (old schedule) / new (balanced schedule) / pytorch warm CUDA-graph time, cuda backend, eval. Resumable.
usage: python table.py OUT.jsonl SPEC...  SPEC = Module|kwargsjson|L1,L2,..     (env BAL_FLAGS = mod:ATTR,... switches for the old schedule; TM_BUDGET s)"""
import copy
import dataclasses
import importlib
import json
import os
import sys
import time

import torch

import foldjet_engine.kernels.integrations.pwa_train as _P
from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed as S
from foldjet_engine.modules.primitives import BackendUnsupported, unpadded_masks

if os.environ.get("SPLITMIN"): _P._SPLIT_MIN_N = int(os.environ["SPLITMIN"])
for _kv in [x for x in os.environ.get("SETATTR", "").split(",") if x]:
    _a, _v = _kv.split("=")
    setattr(_P, _a, int(_v))
T0 = time.time()
BUDGET = float(os.environ.get("TM_BUDGET", "500"))
flags = [f.split(":") for f in os.environ.get("BAL_FLAGS", "").split(",") if f]
mods = [(importlib.import_module(m), a) for m, a in flags]
done = set()
if os.path.exists(sys.argv[1]):
    for line in open(sys.argv[1]):
        r = json.loads(line); done.add((r["module"], json.dumps(r["kwargs"], sort_keys=True), r["L"]))
out = open(sys.argv[1], "a")
cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
cases = {}
for case in C.cases(cfg):
    cases.setdefault((case.module, json.dumps(case.kwargs, sort_keys=True), case.mode), case)
dev = torch.device("cuda")
timer = S._Timer(dev, True)


def run(case, base, backend, bal):
    for m_, a in mods:
        setattr(m_, a, bal)
    torch._dynamo.reset()
    m = copy.deepcopy(base)
    with unpadded_masks():
        inputs = C.inputs(case, m, device=dev)
    try:
        step = S.make_step(m, inputs, backend=backend, train=False, autocast=C.autocast(case), seed=0, compile_mode=None, keep_expanded=C.keeps_expanded(case))
        return round(min(S.measure(step, timer, timing="graph", warmup=3, iterations=40)["median_ms"] for _ in range(2)), 4)
    except BackendUnsupported as e:
        return "unsupported: " + str(e)[:100]
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:150]
    finally:
        step = m = inputs = None
        torch.cuda.empty_cache()


for spec in sys.argv[2:]:
    mod, kw, lens = spec.split("|")[:3]
    kwd = json.loads(kw)
    case0 = next(c for (m_, k_, md_), c in cases.items() if m_ == mod and md_ == "eval" and all(c.kwargs.get(a) == b for a, b in kwd.items()))
    for L in [int(x) for x in lens.split(",")]:
        if (mod, json.dumps(kwd, sort_keys=True), L) in done:
            continue
        if time.time() - T0 > BUDGET:
            print("budget; rerun to resume", flush=True); sys.exit(0)
        case = dataclasses.replace(case0, length=L)
        base = C.build(case, device=dev)
        rec = {"module": mod, "kwargs": kwd, "L": L}
        for tag, on in (("old_ms", False), ("new_ms", True), ("new_ms", True), ("old_ms", False)):
            if tag == "old_ms" and not mods:
                rec[tag] = None
                continue
            v = run(case, base, "cuda", on)
            rec[tag] = v if tag not in rec or isinstance(v, str) else min(v, rec[tag]) if not isinstance(rec[tag], str) else v
        rec["pytorch_ms"] = run(case, base, "pytorch", True)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(rec, flush=True)
for m_, a in mods:
    setattr(m_, a, True)
