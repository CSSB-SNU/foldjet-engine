"""cuBLASLt (algorithm 66, no workspace) sweep of the TriMul contraction at chosen (L, a transposed, planes) keys, against the default ``bmm`` pick.
   python lt_sweep.py OUT.jsonl L1,L2,.. P1,P2,.. [--only KEYFILE] [--rounds 5]
For every key: all heuristic candidates are timed (stage 1), the best three and the default are re-timed interleaved (stage 2); the best candidate's
output is checked bitwise equal to ``bmm``. One jsonl record per key: best config, ratio vs default."""
import argparse, ctypes, json, statistics
import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as H

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("lengths"); ap.add_argument("planes")
ap.add_argument("--only", default=None, help="jsonl of earlier records: re-sweep only the keys whose ratio <= 0.97")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--budget", type=float, default=520)
a = ap.parse_args()
import time
T0 = time.time()
dev = torch.device("cuda")
lib, handles, _ = H._lt()
handle = ctypes.c_void_p(); lib.cublasLtCreate(ctypes.byref(handle))
done = set()
try:
    for line in open(a.out):
        r = json.loads(line); done.add((r["L"], r["ta"], r["P"]))
except FileNotFoundError:
    pass
keys = [(L, ta, P) for L in map(int, a.lengths.split(",")) for P in map(int, a.planes.split(",")) for ta in (False, True)]
if a.only:
    good = set()
    for line in open(a.only):
        r = json.loads(line)
        if r.get("ratio") is not None and r["ratio"] <= 0.97:
            good.add((r["L"], r["ta"], r["P"]))
    keys = [k for k in keys if k in good]


def candidates(n, batch, ta, tb):
    desc, lay, pref = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    lib.cublasLtMatmulDescCreate(ctypes.byref(desc), H._COMPUTE_32F, 0)
    H._lt_set(lib.cublasLtMatmulDescSetAttribute, desc, 3, int(ta), ctypes.c_int32)
    H._lt_set(lib.cublasLtMatmulDescSetAttribute, desc, 4, int(tb), ctypes.c_int32)
    lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), H._CUDA_R_16BF, ctypes.c_uint64(n), ctypes.c_uint64(n), ctypes.c_int64(n))
    H._lt_set(lib.cublasLtMatrixLayoutSetAttribute, lay, 5, batch, ctypes.c_int32)
    H._lt_set(lib.cublasLtMatrixLayoutSetAttribute, lay, 6, n * n, ctypes.c_int64)
    lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    H._lt_set(lib.cublasLtMatmulPreferenceSetAttribute, pref, 1, 0, ctypes.c_uint64)
    res = (H._HeurResult * 32)(); cnt = ctypes.c_int(0)
    lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, lay, lay, lay, lay, pref, 32, res, ctypes.byref(cnt))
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
        if got[0] == H._LT_ALGO and got[4] == 1:
            out.append((tuple(got[1:4]), desc, lay, (ctypes.c_uint64 * 8)(*r.algo)))
    return out


def run(c, A, B, O):
    _, desc, lay, algo = c
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    s = lib.cublasLtMatmul(handle, desc, ctypes.byref(one), ctypes.c_void_p(B.data_ptr()), lay, ctypes.c_void_p(A.data_ptr()), lay, ctypes.byref(zero),
                           ctypes.c_void_p(O.data_ptr()), lay, ctypes.c_void_p(O.data_ptr()), lay, algo, None, ctypes.c_size_t(0),
                           ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if s:
        raise RuntimeError(s)


def timed(fn, reps=6, inner=8):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(inner):
            fn()
        e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / inner)
    return statistics.median(ts)


for L, ta, P in keys:
    if (L, ta, P) in done:
        continue
    if time.time() - T0 > a.budget:
        print("budget reached"); break
    torch.manual_seed(0)
    X = (torch.randn(P, L, L, device=dev) * 0.5).to(torch.bfloat16)
    Y = (torch.randn(P, L, L, device=dev) * 0.5).to(torch.bfloat16)
    O = torch.empty(P, L, L, device=dev, dtype=torch.bfloat16); O2 = torch.empty_like(O)
    A_, B_ = (X.transpose(1, 2), Y) if ta else (X, Y.transpose(1, 2))
    tb = not ta
    base = lambda: H.bmm(A_, B_, O2)
    base(); ref = O2.clone()
    cs = candidates(L, P, tb, ta)  # (op of first operand b, op of second operand a), as in contract
    t1 = []
    for c in cs:
        try:
            t1.append((timed(lambda: run(c, A_, B_, O), 3, 4), c))
        except Exception:
            pass
    t1.sort(key=lambda x: x[0]); top = [c for _, c in t1[:3]]
    res = {id(c): [] for c in top}; rb = []
    for _ in range(a.rounds):
        rb.append(timed(base))
        for c in top:
            res[id(c)].append(timed(lambda: run(c, A_, B_, O)))
    db = min(rb); best = None
    for c in top:
        m = min(res[id(c)])
        if best is None or m < best[0]:
            best = (m, c)
    rec = {"L": L, "ta": ta, "P": P, "default_ms": db, "n_cand": len(cs)}
    if best:
        run(best[1], A_, B_, O); torch.cuda.synchronize()
        rec.update(best=list(best[1][0]), best_ms=best[0], ratio=best[0] / db, bitwise=bool(torch.equal(O, ref)))
    print(rec, flush=True)
    open(a.out, "a").write(json.dumps(rec) + "\n")
    del X, Y, O, O2, ref
    torch.cuda.empty_cache()
