"""cuBLAS contraction o = bmm(w, v) at the odd 64-multiples: whole vs row splits / column splits (per-token vs the 128-multiple neighbours). usage: python bmm.py OUT.jsonl"""
import json
import sys

import torch

H, C, S, dev = 8, 32, 384, "cuda"
out = open(sys.argv[1], "a")
def t(fn, n=40):
    for _ in range(5): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
for N in (768, 832, 896, 576, 640, 512):
    w = torch.randn(H, N, N, device=dev).bfloat16(); v = torch.randn(H, N, S * C, device=dev).bfloat16(); o = torch.empty(H, N, S * C, device=dev, dtype=torch.bfloat16)
    rec = {"N": N, "whole_us": t(lambda: torch.bmm(w, v, out=o))}
    ref = torch.bmm(w, v)
    def rows(a):
        def f():
            torch.bmm(w[:, :a], v, out=o[:, :a]); torch.bmm(w[:, a:], v, out=o[:, a:])
        return f
    def cols(k):
        def f():
            c = S * C // k
            for i in range(k): torch.bmm(w, v[:, :, i * c:(i + 1) * c], out=o[:, :, i * c:(i + 1) * c])
        return f
    for a in (N - 64, N - 128, N - 192, N // 2 // 64 * 64):
        if 0 < a < N: rec[f"rows{a}_us"] = t(rows(a))
    for k in (2, 3): rec[f"cols{k}_us"] = t(cols(k))
    rows(N - 64)(); rec["rows_exact"] = bool((o == ref).all())
    print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n"); out.flush()
