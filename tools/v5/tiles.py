"""time of a full tile vs a tail tile of pwa_fwd_odd (one tile kind only, round robin; low and full contention). usage: python tiles.py OUT.jsonl"""
import json
import sys

import torch

from foldjet_engine.kernels.integrations import pwa_train as P

fo = P._build("miniworld_pwa_fwd_odd", "pwa_fwd_odd.cu")
H, C, D, dev = 8, 32, 64, "cuda"
out = open(sys.argv[1], "a")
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
S = 384
for N in (192, 320, 448):
    w16, v, y, wg, wo, m = mk(N, S)
    NIF = N // 128; F = NIF * S // 2; TL = S // 2
    for ctas in (16, 132):
        for sched, nt, name in ((12, F, "full"), (22, TL, "tail")):
            us = t(lambda: fo.pwa_fwd_odd(w16, v, y, wg, wo, m, 3, sched, True, True, ctas))
            per_cta = -(-nt // ctas)
            rec = {"N": N, "ctas": ctas, "kind": name, "tiles": nt, "per_cta": per_cta, "us": us, "us_per_tile": round(us / per_cta, 2)}
            out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
