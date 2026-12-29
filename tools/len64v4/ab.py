"""core A/B in one process: the base kernel (h16 t64 from its own unmodified source, bias padded) vs the w64 core, warm CUDA graph,
interleaved rounds, minimum; rms / max of each vs an fp64 reference.  usage: python ab.py DH VARIANT[,VARIANT..] L...
VARIANT = cw2 | cw3, optionally :D1;D2 (extra defines)."""
import sys
import time

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

dev = "cuda"
dh = int(sys.argv[1])
variants = sys.argv[2].split(",")
base = t64.core_h16()


def make(v):
    cw, _, d = v.partition(":")
    m = t64.core_w64(tuple(x for x in d.split(";") if x))
    return m, int(cw[2:])


mods = [make(v) for v in variants]


def ref(q, k, v, bias, scale):
    out = []
    for n in range(q.shape[1]):   # row by row (memory)
        s = torch.einsum("bqhd,bkhd->bhqk", q[:, n].double(), k[:, n].double()) * scale + bias.double() * scale
        p = torch.nan_to_num(torch.softmax(s, -1), nan=0.0)
        out.append(torch.einsum("bhqk,bkhd->bqhd", p, v[:, n].double()))
    return torch.stack(out, 1)


def err(a, b):
    d = a.double() - b
    return f"rms {d.pow(2).mean().sqrt().item() / b.pow(2).mean().sqrt().item():.2e} max {d.abs().max().item():.2e}"


torch.manual_seed(0)
for L in map(int, sys.argv[3:]):
    B, H = 1, 4
    q, k, v = (torch.randn(B, L, L, H, dh, device=dev).half() for _ in range(3))
    bias = (torch.randn(B, H, L, L, device=dev) * 2).half()   # bias / scale
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    mask = torch.ones(B, L, dtype=torch.bool, device=dev)
    fns = [lambda: base.triattn_fwd_h16(q, k, v, bp, sc, False)[0]]
    for m, cw in mods:
        fns.append(lambda m=m, cw=cw: m.triattn_fwd_w64(q, k, v, bias, sc, False, None, True, None, None, False, cw)[0])
    outs = [f() for f in fns]
    torch.cuda.synchronize()
    acc = ""
    if L <= 384:
        r = ref(q, k, v, bias, sc)
        acc = " | ".join(f"{n}: {err(o, r)}" for n, o in zip(["base", *variants], outs, strict=False))
    graphs = []
    for f in fns:
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        graphs.append(g)
    best = [1e9] * len(graphs)
    for _rd in range(9):
        for i, g in enumerate(graphs):
            t = time.perf_counter()
            for _ in range(30):
                g.replay()
            torch.cuda.synchronize()
            best[i] = min(best[i], (time.perf_counter() - t) / 30 * 1e6)
    print(f"dh={dh} L={L} base {best[0]:.1f}us " + " ".join(f"{n} {b:.1f}us" for n, b in zip(variants, best[1:], strict=False)), flush=True)
    if acc:
        print("   " + acc, flush=True)
