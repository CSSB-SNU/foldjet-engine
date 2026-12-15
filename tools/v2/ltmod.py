"""In-graph module A/B of the cuBLASLt contraction configurations: for each case the contraction keys of one call are captured, every heuristic
candidate of a key is installed in the key's table (LT_CONFIGS / LT_UNI / LT_BIDIR) and the module is timed (warm CUDA graph, interleaved rounds,
min of medians); outputs are compared bitwise with the table as shipped.
usage: python ltmod.py OUT.jsonl Module|kwargsjson|L1,L2,...  [...]"""
import copy, ctypes, dataclasses, json, sys
import torch
from foldjet_engine.measure import config as C, speed as S
from foldjet_engine.measure.speed import _context
from foldjet_engine.modules.primitives import unpadded_masks
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as M, _h100_bmm_lt_uni as UNI, _h100_bmm_lt_bidir as BI

ROUNDS = 7
lib = ctypes.CDLL("libcublasLt.so.12", mode=ctypes.RTLD_GLOBAL)
handle = ctypes.c_void_p(); lib.cublasLtCreate(ctypes.byref(handle))
orig = M.contract
captured = []


def spy(a, b, out, table=None):
    captured.append((a.shape[-1], M._square_planes(a), a.shape[0], M._square_planes(b), table))
    return orig(a, b, out, table=table)


def candidates(n, P, ta, tb):
    desc, lay, pref = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    lib.cublasLtMatmulDescCreate(ctypes.byref(desc), M._COMPUTE_32F, 0)
    M._lt_set(lib.cublasLtMatmulDescSetAttribute, desc, 3, int(tb), ctypes.c_int32)
    M._lt_set(lib.cublasLtMatmulDescSetAttribute, desc, 4, int(ta), ctypes.c_int32)
    lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), M._CUDA_R_16BF, ctypes.c_uint64(n), ctypes.c_uint64(n), ctypes.c_int64(n))
    M._lt_set(lib.cublasLtMatrixLayoutSetAttribute, lay, 5, P, ctypes.c_int32)
    M._lt_set(lib.cublasLtMatrixLayoutSetAttribute, lay, 6, n * n, ctypes.c_int64)
    lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    M._lt_set(lib.cublasLtMatmulPreferenceSetAttribute, pref, 1, 0, ctypes.c_uint64)
    res = (M._HeurResult * 512)(); cnt = ctypes.c_int(0)
    lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, lay, lay, lay, lay, pref, 512, res, ctypes.byref(cnt))
    out = []
    for i in range(cnt.value):
        r = res[i]
        if r.state or r.ws:
            continue
        got = []
        for attr, ct in ((0, ctypes.c_int32), (1, ctypes.c_uint32), (5, ctypes.c_uint32), (8, ctypes.c_uint16), (2, ctypes.c_uint32)):
            v, w = ct(0), ctypes.c_size_t(0)
            lib.cublasLtMatmulAlgoConfigGetAttribute(r.algo, attr, ctypes.byref(v), ctypes.sizeof(v), ctypes.byref(w))
            got.append(v.value)
        if got[0] == M._LT_ALGO and got[4] == 1:
            out.append(tuple(got[1:4]))
    return out


cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
cases = {}
for case in C.cases(cfg):
    cases.setdefault((case.module, json.dumps(case.kwargs, sort_keys=True), case.mode), case)
dev = torch.device("cuda")
timer = S._Timer(dev, True)
out = open(sys.argv[1], "a")


def table_of(t):
    return M.LT_CONFIGS if t is None else t


for spec in sys.argv[2:]:
    mod, kw, lens = spec.split("|")[:3]
    kwd = json.loads(kw)
    case0 = next(c for (m_, k_, md_), c in cases.items() if m_ == mod and md_ == "eval" and all(c.kwargs.get(a) == b for a, b in kwd.items()))
    for L in [int(x) for x in lens.split(",")]:
        case = dataclasses.replace(case0, length=L)
        base = C.build(case, device=dev)

        def make():
            torch._dynamo.reset()
            m = copy.deepcopy(base)
            with unpadded_masks():
                inputs = C.inputs(case, m, device=dev)
            step = S.make_step(m, inputs, backend="cuda", train=False, autocast=C.autocast(case), seed=0, compile_mode=None, keep_expanded=C.keeps_expanded(case))
            return m, inputs, step

        def run(m, inputs):
            with torch.no_grad(), _context(False, C.autocast(case)):
                o = m._forward_cuda(**inputs)
            return [t.clone() for t in (o if isinstance(o, (tuple, list)) else [o])]

        M.contract = spy
        captured.clear()
        m, inputs, step = make()
        ref = run(m, inputs)
        M.contract = orig
        keys = sorted({(n, ta, P, tb, id(t)): (n, ta, P, tb, t) for (n, ta, P, tb, t) in captured}.values(), key=lambda k: (k[1], k[3]))
        for (n, ta, P, tb, tab) in keys:
            T = table_of(tab)
            key = (n, ta, P)
            cur = T.get(key)
            cands = [c for c in candidates(n, P, ta, tb) if c != cur]
            names = {id(UNI.LT_UNI): "LT_UNI", id(BI.LT_BIDIR): "LT_BIDIR", id(M.LT_CONFIGS): "LT_CONFIGS"}
            rec = {"module": mod, "kwargs": kwd, "L": L, "key": list(key), "tb": tb, "table": names.get(id(T), "?"), "current": cur, "cands": {}}
            times = {None if cur is None else "cur": []}
            labels = ["cur"] + [str(c) for c in cands]
            for lb in labels:
                times[lb] = []
            outs = {}
            for r in range(ROUNDS):
                for lb, c in zip(labels, [cur] + cands):
                    if c is None:
                        T.pop(key, None)
                    else:
                        T[key] = c
                    m, inputs, step = make()
                    if lb not in outs:
                        outs[lb] = run(m, inputs)
                    times[lb].append(round(S.measure(step, timer, timing="graph", warmup=3, iterations=40)["median_ms"] * 1000, 1))
                    step = m = inputs = None
            if cur is None:
                T.pop(key, None)
            else:
                T[key] = cur
            rec["cur_us"] = min(times["cur"])
            for lb in labels[1:]:
                rec["cands"][lb] = {"us": min(times[lb]), "ratio": round(min(times[lb]) / min(times["cur"]), 3), "bit": all(torch.equal(x, y) for x, y in zip(outs[lb], outs["cur"]))}
            best = sorted(rec["cands"].items(), key=lambda kv: kv[1]["us"])[:3]
            rec["best"] = best
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(json.dumps({k: rec[k] for k in ("module", "kwargs", "L", "key", "tb", "table", "current", "cur_us", "best")}), flush=True)
        torch.cuda.empty_cache()
