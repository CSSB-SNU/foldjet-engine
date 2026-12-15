"""TriangleAttention family at 64-multiple lengths: accuracy (rms/max vs fp64, via measure.accuracy) + warm CUDA-graph time, cuda vs pytorch.

usage: python tri.py OUT.jsonl SPEC [SPEC ...]      SPEC = Module|kwargsjson|mode|L1,L2,...[|nopt]   (nopt: skip the pytorch timing)
e.g.  TriangleAttention|{"d_pair":128,"n_head":4,"starting":false}|eval|128,192,256
Resumable per (spec, length): lines already in OUT are skipped.
"""
import copy, dataclasses, json, os, sys, time
import torch
from foldjet_engine.measure import accuracy as A, config as C, speed as S
from foldjet_engine.modules.primitives import BackendUnsupported, unpadded_masks


def case_of(module, kwargs, mode, length):
    return C.Case(row=0, module=module, model="", stream="token_pair", kwargs=kwargs, length=length, depth=None, samples=1,
                  dtype="master", mode=mode, seed=0)


def timed(case, base, backend, dev, timer, iters=30, warmup=3):
    rec = {"backend": backend}
    module = inputs = step = None
    try:
        if backend not in type(base).backends:
            raise BackendUnsupported(backend)
        torch._dynamo.reset()
        module = copy.deepcopy(base)
        with unpadded_masks():
            inputs = C.inputs(case, module, device=dev)
        step = S.make_step(module, inputs, backend=backend, train=case.mode == "train", autocast=C.autocast(case), seed=0,
                           compile_mode=None, keep_expanded=C.keeps_expanded(case))
        rec.update(status="ok", **S.measure(step, timer, timing="graph", warmup=warmup, iterations=iters))
    except BackendUnsupported as exc:
        rec.update(status="unsupported", reason=str(exc)[:300])
    except Exception as exc:
        rec.update(status="failed", reason=S._reason(exc)[:400])
    finally:
        step = module = inputs = None
        torch._dynamo.reset()
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    return rec


def main():
    out = sys.argv[1]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["jk"] for l in open(out)}
    dev = torch.device("cuda")
    timer = S._Timer(dev, True)
    cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"]})
    with open(out, "a") as sink:
        for spec in sys.argv[2:]:
            mod, kw, mode, ls, *rest = spec.split("|")
            kwargs = json.loads(kw)
            for L in [int(x) for x in ls.split(",")]:
                jk = f"{mod}|{kw}|{mode}|{L}"
                if jk in done:
                    continue
                case = case_of(mod, kwargs, mode, L)
                rec = {"jk": jk, "mod": mod, "kw": kwargs, "mode": mode, "L": L}
                t0 = time.time()
                try:
                    recs = A.measure_case(case, cfg, device=dev)
                    rec["acc"] = [{k: r.get(k) for k in ("backend", "status", "reason", "err_backend", "err_pytorch", "tol", "light", "tensor")} for r in recs]
                except Exception as exc:
                    rec["acc"] = [{"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:400]}]
                base = C.build(case, device=dev)
                rec["speed"] = [timed(case, base, b, dev, timer) for b in (["cuda"] if rest and rest[0] == "nopt" else ["cuda", "pytorch"])]
                del base
                rec["wall"] = round(time.time() - t0, 1)
                sink.write(json.dumps(rec, default=str) + "\n")
                sink.flush()
                c = next((s for s in rec["speed"] if s["backend"] == "cuda"), {})
                p = next((s for s in rec["speed"] if s["backend"] == "pytorch"), {})
                print(jk, "cuda", c.get("median_ms", c.get("status")), c.get("reason", ""), "pt", p.get("median_ms", p.get("status")), "acc",
                      [(a.get("backend"), a.get("status"), a.get("err_backend"), a.get("tol")) for a in rec["acc"]], flush=True)


main()
