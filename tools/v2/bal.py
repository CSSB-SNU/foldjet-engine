"""Balanced vs plain schedule: bitwise-equal outputs and warm CUDA-graph time, cuda backend, eval.
usage: python bal.py OUT.jsonl MODULE_ATTR SPEC...  SPEC = Module|kwargsjson|L1,L2,..   (flag module path in env BAL_FLAGS = mod:ATTR,mod:ATTR)"""
import copy, dataclasses, importlib, json, os, sys
import torch
from foldjet_engine.measure import config as C, speed as S
from foldjet_engine.measure.speed import _context
from foldjet_engine.modules.primitives import unpadded_masks

flags = [f.split(":") for f in os.environ["BAL_FLAGS"].split(",")]
mods = [(importlib.import_module(m), a) for m, a in flags]
cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
cases = {}
for case in C.cases(cfg):
    cases.setdefault((case.module, json.dumps(case.kwargs, sort_keys=True), case.mode), case)
dev = torch.device("cuda")
timer = S._Timer(dev, True)
out = open(sys.argv[1], "a")


def setflag(v):
    for m, a in mods:
        setattr(m, a, eval(os.environ.get("BAL_ON" if v else "BAL_OFF", str(v))))   # non-boolean switches: BAL_ON / BAL_OFF


for spec in sys.argv[2:]:
    mod, kw, lens = spec.split("|")[:3]
    kwd = json.loads(kw)
    case0 = next(c for (m_, k_, md_), c in cases.items() if m_ == mod and md_ == "eval" and all(c.kwargs.get(a) == b for a, b in kwd.items()))
    for L in [int(x) for x in lens.split(",")]:
        case = dataclasses.replace(case0, length=L)
        base = C.build(case, device=dev)
        rec = {"module": mod, "kwargs": kwd, "L": L}
        outs = {}
        for tag, v in (("plain", False), ("bal", True), ("bal", True), ("plain", False)):
            setflag(v)
            torch._dynamo.reset()
            m = copy.deepcopy(base)
            with unpadded_masks():
                inputs = C.inputs(case, m, device=dev)
            step = S.make_step(m, inputs, backend="cuda", train=False, autocast=C.autocast(case), seed=0, compile_mode=None, keep_expanded=C.keeps_expanded(case))
            with torch.no_grad(), _context(False, C.autocast(case)):
                o = m._forward_cuda(**inputs)
            outs[tag] = [t.clone() for t in (o if isinstance(o, (tuple, list)) else [o])]
            t_ = round(S.measure(step, timer, timing="graph", warmup=3, iterations=40)["median_ms"], 4)
            rec[tag + "_ms"] = min(t_, rec.get(tag + "_ms", 1e9))
            step = m = inputs = None
        rec["bitwise"] = all(torch.equal(a, b) for a, b in zip(outs["plain"], outs["bal"]))
        rec["ratio"] = round(rec["bal_ms"] / rec["plain_ms"], 4)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(rec, flush=True)
        torch.cuda.empty_cache()
setflag(True)
