"""Run chosen module cases (accuracy vs fp64 + warm CUDA-graph time, cuda and pytorch) at chosen lengths, one JSON line per case.

usage: python trimul_case.py OUT.jsonl SPEC [SPEC...]   SPEC = Module|kwargsjson|mode|L1,L2,...[|nopt]   (nopt: skip the pytorch timing)
"""
import copy, dataclasses, json, sys, time, traceback
import torch
from foldjet_engine.measure import config as C, accuracy as A, speed as S
from foldjet_engine.modules.primitives import BackendUnsupported, unpadded_masks

import os
T0 = time.time()
BUDGET = float(os.environ.get("TM_BUDGET", "520"))
done = set()
if os.path.exists(sys.argv[1]):
    for line in open(sys.argv[1]):
        r = json.loads(line); done.add((r["module"], json.dumps(r["kwargs"], sort_keys=True), r["mode"], r["L"]))
out = open(sys.argv[1], "a")
cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
table = {n: r for n, r in C.rows(cfg)}
dev = torch.device("cuda")
timer = S._Timer(dev, True)
cases = {}
for case in C.cases(cfg):
    cases.setdefault((case.module, json.dumps(case.kwargs, sort_keys=True), case.mode), case)
for spec in sys.argv[2:]:
    mod, kw, mode, lens, *rest = spec.split("|")
    kwd = json.loads(kw)
    key = (mod, json.dumps(kwd, sort_keys=True), mode)
    if key not in cases:
        print("NO CASE", key, [k for k in cases if k[0] == mod][:6], flush=True)
        continue
    for L in [int(x) for x in lens.split(",")]:
        if (mod, json.dumps(kwd, sort_keys=True), mode, L) in done:
            continue
        if time.time() - T0 > BUDGET:
            print("budget reached; rerun to resume", flush=True)
            sys.exit(0)
        case = dataclasses.replace(cases[key], length=L)
        rec = {"module": mod, "kwargs": kwd, "mode": mode, "L": L}
        t0 = time.time()
        try:
            if "noacc" in rest:
                raise RuntimeError("noacc")
            recs = A.measure_case(case, cfg, device=dev)
            rec["acc"] = [{k: r.get(k) for k in ("backend", "status", "reason", "err_backend", "err_pytorch", "light", "tensor") } for r in recs]
        except Exception as exc:
            rec["acc"] = [{"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]}]
        try:
            base = C.build(case, device=dev)
            sp = {}
            for b in (["cuda"] if "nopt" in rest else ["cuda", "pytorch"]):
                try:
                    torch._dynamo.reset()
                    m = copy.deepcopy(base)
                    with unpadded_masks():
                        inputs = C.inputs(case, m, device=dev)
                    step = S.make_step(m, inputs, backend=b, train=mode == "train", autocast=C.autocast(case), seed=0, compile_mode=None, keep_expanded=C.keeps_expanded(case))
                    sp[b] = round(S.measure(step, timer, timing="graph", warmup=3, iterations=30)["median_ms"], 4)
                except BackendUnsupported as e:
                    sp[b] = "unsupported: " + str(e)[:120]
                except Exception as e:
                    sp[b] = f"{type(e).__name__}: {e}"[:200]
                step = m = inputs = None
                torch.cuda.empty_cache()
            rec["ms"] = sp
        except Exception as exc:
            rec["ms"] = f"{type(exc).__name__}: {exc}"[:200]
        rec["wall"] = round(time.time() - t0, 1)
        out.write(json.dumps(rec) + "\n"); out.flush()
        a = {r.get("backend"): (r.get("status"), r.get("light"), r.get("err_backend")) for r in rec["acc"]}
        print(mod, kwd, mode, L, rec.get("ms"), a.get("cuda"), flush=True)
