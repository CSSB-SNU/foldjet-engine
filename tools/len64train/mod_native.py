"""full-module train step, warm CUDA graph, old route vs all-native route (FJE_T64_ALL=1, FJE_T64_FWD=native, FJE_T64_KV=native), interleaved ABAB in one
process, min of medians.  usage: python mod_native.py OUT.jsonl "Module|kwargsjson|mode" L1,L2,...   [--fwd-only | --kv-only]"""
import copy, json, os, sys, torch
from foldjet_engine.measure import config as C, speed as S
from foldjet_engine.modules.primitives import unpadded_masks

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out, spec, lens = args[0], args[1], [int(x) for x in args[2].split(",")]
SPECS = {"d128": ("TriangleAttention", {"d_pair": 128, "n_head": 4, "starting": True}), "d64": ("TriangleAttentionAF3", {"d_pair": 64, "n_head": 4, "starting": True})}
mod, kwargs = SPECS[spec]
mode = "train"
kw = json.dumps(kwargs)
dev = torch.device("cuda")
timer = S._Timer(dev, True)
native = {"FJE_T64_ALL": "1", "FJE_T64_FWD": "native", "FJE_T64_KV": "native"}
OLD = {"FJE_T64_FWD": "old", "FJE_T64_KV": "old"}
if "--fwd-only" in sys.argv: native.pop("FJE_T64_KV")
if "--kv-only" in sys.argv: native.pop("FJE_T64_FWD")
ROUTES = {"old": OLD, "policy": {}, "native": native}


def step_time(case, base, route):
    for k in ("FJE_T64_ALL", "FJE_T64_FWD", "FJE_T64_KV"):
        os.environ.pop(k, None)
    os.environ.update(ROUTES[route])
    module = copy.deepcopy(base)
    with unpadded_masks():
        inputs = C.inputs(case, module, device=dev)
    step = S.make_step(module, inputs, backend="cuda", train=mode == "train", autocast=C.autocast(case), seed=0, compile_mode=None,
                       keep_expanded=C.keeps_expanded(case))
    r = S.measure(step, timer, timing="graph", warmup=3, iterations=30)
    step = module = inputs = None
    torch.cuda.synchronize(dev)
    return r["median_ms"]


with open(out, "a") as sink:
    for L in lens:
        case = C.Case(row=0, module=mod, model="", stream="token_pair", kwargs=kwargs, length=L, depth=None, samples=1, dtype="master", mode=mode, seed=0)
        base = C.build(case, device=dev)
        t = {"old": [], "policy": [], "native": []}
        for _ in range(3):
            for v in ("old", "policy", "native"):
                t[v].append(step_time(case, base, v))
        rec = {"mod": mod, "kw": kwargs, "mode": mode, "L": L, "old_ms": min(t["old"]), "policy_ms": min(t["policy"]), "native_ms": min(t["native"])}
        sink.write(json.dumps(rec) + "\n")
        sink.flush()
        o, p, n = rec['old_ms'], rec['policy_ms'], rec['native_ms']
        print(f"{mod} {kw} L={L} old {o:.4f} policy {p:.4f} ({p / o:.3f}) native {n:.4f}", flush=True)
        del base
        torch.cuda.empty_cache()
