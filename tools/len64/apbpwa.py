"""64-token bucketing probe: every module class / dims row of requirements_module.csv at the odd 64-multiple lengths and the
neighbouring 128-multiples; cuda vs pytorch: served?, accuracy vs fp64, warm CUDA-graph time. Resumable (jsonl + start markers).

usage: python probe.py OUT.jsonl [--budget SECONDS] [--list]
Atom streams: atoms = 8 x tokens (1024 atoms per 128 tokens, the ladder's ratio).
"""
import argparse, copy, csv, dataclasses, json, os, signal, sys, time, traceback
import torch
from foldjet_engine.measure import config as C, accuracy as A, speed as S
from foldjet_engine.modules.primitives import BackendUnsupported, unpadded_masks

ODD = [64, 192, 320, 448, 576, 704, 832, 960]
PHASE_A = {192, 448, 704, 128, 256, 384, 512, 640, 768}  # first pass: three odd lengths + their neighbours


def plan():
    """Deduplicated cases (module, stream, kwargs, dtype, mode, samples=min, depth=min) -> token lengths to measure."""
    cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
    table = {n: r for n, r in C.rows(cfg)}
    out = {}
    for case in C.cases(cfg):
        r = table[case.row]
        u = 8 if case.stream.startswith("atom") else 1
        ladder = sorted(C._ints(r["lengths"]))
        tl = [x // u for x in ladder if x % u == 0]
        if not tl or max(tl) < 64:
            continue
        lo, hi = min(tl), max(tl)
        odd = [t for t in ODD if lo / 2 <= t <= (hi if hi < 1024 else 960) and (t < 128 or t % 128 == 64)]
        if not odd:
            continue
        neigh = [t for t in tl if t <= 1024 and t % 128 == 0]
        key = (case.module, case.stream, json.dumps(case.kwargs, sort_keys=True), case.dtype, case.mode, case.samples, case.depth)
        e = out.setdefault(key, {"case": case, "u": u, "tl": set(), "rows": set()})
        e["tl"] |= set(odd) | set(neigh)
        e["rows"].add(case.row)
    jobs = []
    for key, e in out.items():
        for t in sorted(e["tl"]):
            jobs.append((t, key, e))
    jobs.sort(key=lambda j: (j[0] not in PHASE_A, j[0], j[1]))
    return jobs


def jkey(t, key):
    return json.dumps([t, *key])


class Timeout(Exception):
    pass


def alarm(*_):
    raise Timeout("case timeout")


def timed(case, base, backend, dev, timer, iters=30, warmup=3):
    rec = {"backend": backend}
    module = inputs = step = None
    try:
        if backend not in type(base).backends:
            raise BackendUnsupported(f"no backend {backend!r}")
        torch._dynamo.reset()
        module = copy.deepcopy(base)
        with unpadded_masks():
            inputs = C.inputs(case, module, device=dev)
        t0 = time.perf_counter()
        step = S.make_step(module, inputs, backend=backend, train=case.mode == "train", autocast=C.autocast(case), seed=0,
                           compile_mode=None, keep_expanded=C.keeps_expanded(case))
        rec.update(status="ok", **S.measure(step, timer, timing="graph", warmup=warmup, iterations=iters))
        rec["first_s"] = round(time.perf_counter() - t0, 2)
    except BackendUnsupported as exc:
        rec.update(status="unsupported", reason=str(exc)[:500])
    except Timeout:
        raise
    except Exception as exc:
        rec.update(status="skipped" if isinstance(exc, torch.cuda.OutOfMemoryError) else "failed", reason=S._reason(exc)[:600])
        if rec["status"] == "failed":
            try:  # does eager run?
                step = module = None
                module = copy.deepcopy(base)
                with unpadded_masks():
                    inputs = C.inputs(case, module, device=dev)
                st = S.make_step(module, inputs, backend=backend, train=case.mode == "train", autocast=C.autocast(case), seed=0,
                                 compile_mode=None, keep_expanded=C.keeps_expanded(case))
                st(); torch.cuda.synchronize()
                rec["eager_ok"] = True
            except Exception as e2:
                rec["eager_ok"] = False
                rec["eager_reason"] = S._reason(e2)[:300]
    finally:
        step = module = inputs = None
        torch._dynamo.reset()
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--budget", type=float, default=480)
    ap.add_argument("--case-timeout", type=int, default=300)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="", help="substring filter on module name")
    ap.add_argument("--tokens", default="", help="comma list of token lengths")
    ap.add_argument("--modes", default="", help="eval,train")
    ap.add_argument("--dtypes", default="", help="float32,master")
    ap.add_argument("--kw", default="", help="substring of the kwargs json (e.g. \"n_head\": 16)")
    ap.add_argument("--nospeed", action="store_true")
    a = ap.parse_args()
    jobs = plan()
    if a.tokens:
        jobs = [j for j in jobs if j[0] in {int(x) for x in a.tokens.split(",")}]
    if a.modes:
        jobs = [j for j in jobs if j[1][4] in a.modes.split(",")]
    if a.dtypes:
        jobs = [j for j in jobs if j[1][3] in a.dtypes.split(",")]
    if a.kw:
        jobs = [j for j in jobs if a.kw in j[1][2]]
    if a.only:
        jobs = [j for j in jobs if a.only in j[1][0]]
    if a.list:
        print(len(jobs), "cases;", len({j[1] for j in jobs}), "configs")
        return
    done, started = set(), {}
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            (done.add if r["ev"] == "done" else lambda k: started.__setitem__(k, started.get(k, 0) + 1))(r["jk"])
    cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"]})
    dev = torch.device("cuda")
    timer = S._Timer(dev, True)
    T0 = time.time()
    signal.signal(signal.SIGALRM, alarm)
    nrun = 0
    with open(a.out, "a") as sink:
        def w(d):
            sink.write(json.dumps(d, default=str) + "\n"); sink.flush()
        for t, key, e in jobs:
            jk = jkey(t, key)
            if jk in done:
                continue
            if time.time() - T0 > a.budget:
                break
            if started.get(jk, 0) >= 3:
                w({"ev": "done", "jk": jk, "tokens": t, "key": key[:5], "status": "abandoned", "reason": "started twice without finishing (timeout/kill)"})
                continue
            case = dataclasses.replace(e["case"], length=t * e["u"])
            w({"ev": "start", "jk": jk})
            out = {"ev": "done", "jk": jk, "tokens": t, "length": case.length, "module": case.module, "stream": case.stream,
                   "kwargs": case.kwargs, "dtype": case.dtype, "mode": case.mode, "samples": case.samples, "depth": case.depth,
                   "rows": sorted(e["rows"]), "odd": t % 128 != 0}
            t0 = time.time()
            signal.alarm(a.case_timeout)
            try:
                try:
                    recs = A.measure_case(case, cfg, device=dev)
                    out["acc"] = [{k: r.get(k) for k in ("backend", "status", "reason", "err_backend", "err_pytorch", "tol", "light", "tensor", "seconds")} for r in recs]
                except Timeout:
                    raise
                except Exception as exc:
                    out["acc"] = [{"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:400]}]
                base = None
                try:
                    base = C.build(case, device=dev)
                    out["speed"] = [] if a.nospeed else [timed(case, base, b, dev, timer) for b in C.backends_of(cfg, case)]
                except Timeout:
                    raise
                except Exception as exc:
                    out["speed"] = [{"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:400]}]
                del base
            except Timeout:
                out["timeout"] = a.case_timeout
            finally:
                signal.alarm(0)
            out["wall_s"] = round(time.time() - t0, 1)
            torch.cuda.empty_cache()
            w(out)
            nrun += 1
            print(f"[{nrun}] {case.label} {out['wall_s']}s", flush=True)
    print("job end; remaining:", sum(1 for t, k, e in jobs if jkey(t, k) not in done) - nrun, flush=True)


main()
