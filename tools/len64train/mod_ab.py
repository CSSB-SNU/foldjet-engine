"""module step (judge harness: S.make_step / S.measure, warm CUDA graph) with the OLD (base branch) or NEW odd-length training kernels swapped in one
process, interleaved ABAB, min of medians.  usage: python mod_ab.py OUT.jsonl "Module|kwargsjson|mode" L1,L2,...   (+ --acc: accuracy of the new kernels vs fp64)"""
import copy, json, sys, time, torch
from foldjet_engine.measure import accuracy as A, config as C, speed as S
from foldjet_engine.modules.primitives import unpadded_masks
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
import abase

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out, spec, lens = args[0], args[1], [int(x) for x in args[2].split(",")]
acc = "--acc" in sys.argv
mod, kw, mode = spec.split("|")
kwargs = json.loads(kw)
dev = torch.device("cuda")
timer = S._Timer(dev, True)
new_core, new_bwd = t64._core_bf16, t64._bwd
old_core, old_bwd = abase.core, abase.bwd
cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"]})

def step_time(case, base, variant, backend="cuda"):
    t64._core_bf16, t64._bwd = (old_core, old_bwd) if variant == "old" else (new_core, new_bwd)
    module = copy.deepcopy(base)
    with unpadded_masks():
        inputs = C.inputs(case, module, device=dev)
    step = S.make_step(module, inputs, backend=backend, train=mode == "train", autocast=C.autocast(case), seed=0, compile_mode=None,
                       keep_expanded=C.keeps_expanded(case))
    r = S.measure(step, timer, timing="graph", warmup=3, iterations=30)
    step = module = inputs = None
    torch.cuda.synchronize(dev)
    return r["median_ms"]

with open(out, "a") as sink:
    for L in lens:
        case = C.Case(row=0, module=mod, model="", stream="token_pair", kwargs=kwargs, length=L, depth=None, samples=1, dtype="master", mode=mode, seed=0)
        rec = {"mod": mod, "kw": kwargs, "mode": mode, "L": L}
        base = C.build(case, device=dev)
        t = {"old": [], "new": []}
        for _ in range(3):
            for v in ("old", "new"):
                t[v].append(step_time(case, base, v))
        rec["old_ms"], rec["new_ms"] = min(t["old"]), min(t["new"])
        rec["pytorch_ms"] = 0.0 if "--nopt" in sys.argv else min(step_time(case, base, "new", "pytorch") for _ in range(2))
        if acc:
            t64._core_bf16, t64._bwd = new_core, new_bwd
            recs = A.measure_case(case, cfg, device=dev)
            rec["acc"] = [{k: r.get(k) for k in ("backend", "status", "err_backend", "err_pytorch", "tol", "light", "tensor")} for r in recs]
        sink.write(json.dumps(rec, default=str) + "\n"); sink.flush()
        print(f"{mod} {kw} {mode} L={L} old {rec['old_ms']:.4f} new {rec['new_ms']:.4f} pytorch {rec['pytorch_ms']:.4f} ({rec['new_ms']/rec['old_ms']:.3f})" + (f" acc {[(a.get('backend'), a.get('light'), a.get('err_backend'), a.get('tol')) for a in rec['acc']]}" if acc else ""), flush=True)
        del base
        torch.cuda.empty_cache()
