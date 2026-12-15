"""pwa_fwd_odd v2 vs pwa_fwd3: variants (cluster size, paired tail), time + accuracy vs fwd3. usage: python odd2.py OUT.jsonl [S]"""
import json, sys, torch
from foldjet_engine.kernels.integrations import pwa_train as P
k = P._k()
f3 = k["fwd3"]
fo = P._build("miniworld_pwa_fwd_odd", "pwa_fwd_odd.cu")
H, C, D, dev = 8, 32, 64, "cuda"
S = int(sys.argv[2]) if len(sys.argv) > 2 else 384
out = open(sys.argv[1], "a")
def emit(r): out.write(json.dumps(r) + "\n"); out.flush(); print(r, flush=True)
def t(fn, n=30):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
def mk(N, S):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    return w16, r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
for N in (192, 320, 448):
    w16, v, y, wg, wo, m = mk(N, S)
    ref, _ = f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)
    rec = dict(N=N, S=S, fwd3=t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)))
    if S % 4 == 0 and N >= 320:
        rec["fwd3_cs2"] = t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 2, 0, None, 1.0))
    emit(rec)
    for cs, pair in ((1, 0), (1, 1), (2, 0), (2, 1)):
        o = fo.pwa_fwd_odd(w16, v, y, wg, wo, m, cs, bool(pair), 0)
        d = (o.float() - ref.float()).abs()
        emit(dict(N=N, S=S, cs=cs, pair=pair, us=t(lambda: fo.pwa_fwd_odd(w16, v, y, wg, wo, m, cs, bool(pair), 0)),
                  bit_equal=bool((o == ref).all()), full_rows_equal=bool((o[:, : N - 64] == ref[:, : N - 64]).all()), maxdiff=float(d.max()), nbad=int((d > 0).sum())))
    del w16, v, y, wg, wo, m, ref
    torch.cuda.empty_cache()
