"""pwa_fwd3 micro-benchmark: time vs N / grid cap / cluster size / stages (S=384 as the 64/128/32 case)."""
import sys, json, torch
from foldjet_engine.kernels.integrations import pwa_train as P
k = P._k()["fwd3"]
H, C, D, S = 8, 32, 64, int(sys.argv[2]) if len(sys.argv) > 2 else 384
dev = "cuda"
out = open(sys.argv[1], "a")
def t(fn, n=20):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return ms[len(ms) // 2] * 1000
for N in (128, 192, 256, 320, 384):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    v, y, wg, wo, m = r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
    for cs in (1, 2):
        for nst in (3, 2):
            if cs == 2 and nst == 2: continue
            for mc in (0, 16, 33, 44, 66, 88, 132):
                if cs == 2 and mc > 66: continue
                us = t(lambda: k.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, nst, cs, mc, None, 1.0))
                rec = dict(N=N, cs=cs, nst=nst, max_clusters=mc, us=round(us, 1)); out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
