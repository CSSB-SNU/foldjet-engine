"""split route (cuBLAS bmm + pwa_gateout) vs fused pwa_fwd3, kernel level: python bench_split.py OUT.jsonl N,N,... [S]"""
import sys, json, torch
from foldjet_engine.kernels.integrations import pwa_train as P
k = P._k(); f3 = k["fwd3"]; go = k["gateout"]
H, C, D = 8, 32, 64
Ns = [int(x) for x in sys.argv[2].split(",")]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 384
dev = "cuda"; out = open(sys.argv[1], "a")
def t(fn, n=20):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return ms[len(ms) // 2] * 1000
for N in Ns:
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    v, y, wg, wo, m = r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
    rec = dict(N=N, fused=round(t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)), 1),
               bmm=round(t(lambda: torch.bmm(w16, v)), 1))
    o = torch.bmm(w16, v)
    rec["gateout"] = round(t(lambda: go.pwa_gateout(o, y, wg, wo, m, 1, 4, None, 1.0)), 1)
    out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
