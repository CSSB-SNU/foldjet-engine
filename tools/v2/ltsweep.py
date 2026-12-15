"""cuBLASLt candidates of the TriMul contraction: every heuristic result (up to 512 requested), timed (CUDA events, 30 calls x 5 rounds), bitwise vs bmm.
usage: python ltsweep.py OUT.jsonl P:L:ta[:tb] ...   (ta/tb 0/1: operand a / b transposed view)"""
import ctypes, json, sys
import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as M

lib = ctypes.CDLL("libcublasLt.so.12", mode=ctypes.RTLD_GLOBAL)
handle = ctypes.c_void_p(); lib.cublasLtCreate(ctypes.byref(handle))
out = open(sys.argv[1], "a")
dev = torch.device("cuda")


def planes(P, n, t):
    x = torch.randn(P, n, n, device=dev, dtype=torch.bfloat16)
    return x.transpose(1, 2) if t else x


for spec in sys.argv[2:]:
    f = spec.split(":")
    P, n, ta = int(f[0]), int(f[1]), int(f[2])
    tb = int(f[3]) if len(f) > 3 else 0
    a, b = planes(P, n, ta), planes(P, n, tb)
    ref = torch.empty(P, n, n, device=dev, dtype=torch.bfloat16)
    torch.bmm(a, b, out=ref)
    o = torch.empty_like(ref)
    desc, lay, pref = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    lib.cublasLtMatmulDescCreate(ctypes.byref(desc), M._COMPUTE_32F, 0)
    M._lt_set(lib.cublasLtMatmulDescSetAttribute, desc, 3, tb, ctypes.c_int32)
    M._lt_set(lib.cublasLtMatmulDescSetAttribute, desc, 4, ta, ctypes.c_int32)
    lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), M._CUDA_R_16BF, ctypes.c_uint64(n), ctypes.c_uint64(n), ctypes.c_int64(n))
    M._lt_set(lib.cublasLtMatrixLayoutSetAttribute, lay, 5, P, ctypes.c_int32)
    M._lt_set(lib.cublasLtMatrixLayoutSetAttribute, lay, 6, n * n, ctypes.c_int64)
    lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    M._lt_set(lib.cublasLtMatmulPreferenceSetAttribute, pref, 1, 0, ctypes.c_uint64)
    results = (M._HeurResult * 512)()
    count = ctypes.c_int(0)
    st = lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, lay, lay, lay, lay, pref, 512, results, ctypes.byref(count))
    print(spec, "status", st, "candidates", count.value, flush=True)
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    stream = torch.cuda.current_stream().cuda_stream
    rows = []
    for i in range(count.value):
        r = results[i]
        if r.state or r.ws:
            continue
        got = []
        for attr, ctype in ((0, ctypes.c_int32), (1, ctypes.c_uint32), (5, ctypes.c_uint32), (8, ctypes.c_uint16), (2, ctypes.c_uint32)):
            v, w = ctype(0), ctypes.c_size_t(0)
            lib.cublasLtMatmulAlgoConfigGetAttribute(r.algo, attr, ctypes.byref(v), ctypes.sizeof(v), ctypes.byref(w))
            got.append(v.value)
        algo = (ctypes.c_uint64 * 8)(*r.algo)

        def run():
            return lib.cublasLtMatmul(handle, desc, ctypes.byref(one), ctypes.c_void_p(b.data_ptr()), lay, ctypes.c_void_p(a.data_ptr()), lay, ctypes.byref(zero),
                                      ctypes.c_void_p(o.data_ptr()), lay, ctypes.c_void_p(o.data_ptr()), lay, algo, None, ctypes.c_size_t(0), ctypes.c_void_p(stream))
        if run():
            continue
        torch.cuda.synchronize()
        eq = bool(torch.equal(o, ref))
        ts = []
        for _ in range(5):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(30):
                run()
            e.record(); e.synchronize()
            ts.append(s.elapsed_time(e) / 30 * 1000)
        rows.append({"i": i, "cfg": got, "us": round(min(ts), 1), "eq": eq, "waves": round(r.waves, 2)})
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(30):
            torch.bmm(a, b, out=o)
        e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / 30 * 1000)
    rows.sort(key=lambda r: r["us"])
    rec = {"spec": spec, "bmm_us": round(min(ts), 1), "best": rows[:8], "n": len(rows)}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(json.dumps(rec), flush=True)
