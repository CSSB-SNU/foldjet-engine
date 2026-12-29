"""core A/B in one process: base (h16 t64 core from its own unmodified source, padded bias) vs n64 core; warm CUDA graph, interleaved rounds, min.
accuracy vs fp64 (several seeds, B, N, mask).  usage: python ab.py DH L [L...]  (env AB_ACC=1 accuracy only, AB_SPEED=0 no timing)"""
import os
import sys
import time

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

dev = "cuda"
dh = int(sys.argv[1])
from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

new = getattr(t64, os.environ.get("N64CORE", "core_n64"))(tuple(x for x in os.environ.get("O64_DEFS", "").split(";") if x))


def ref(q, k, v, bias, scale):
    out = []
    for n in range(q.shape[1]):
        s = torch.einsum("bqhd,bkhd->bhqk", q[:, n].double(), k[:, n].double()) * scale + bias.double() * scale
        p = torch.nan_to_num(torch.softmax(s, -1), nan=0.0)
        out.append(torch.einsum("bhqk,bkhd->bqhd", p, v[:, n].double()))
    return torch.stack(out, 1)


def err(a, b):
    d = a.double() - b
    return d.pow(2).mean().sqrt().item() / b.pow(2).mean().sqrt().item(), d.abs().max().item()


def acc(L, B, N, H, seed, masked):
    torch.manual_seed(seed)
    q, k, v = (torch.randn(B, N, L, H, dh, device=dev).half() for _ in range(3))
    bias = (torch.randn(B, H, L, L, device=dev) * 2).half()
    kw = {}
    if masked:
        mask = torch.rand(B, L, device=dev) > 0.3
        mask[:, 0] = True
        mask[0, L // 2 :] = False  # whole dead trailing tiles in batch 0
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        kw = {"key_mask": mask.contiguous()}
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    r = ref(q, k, v, bias, sc)
    ob = (t64.core_h16() if L % 128 else hs.core_h16()).triattn_fwd_h16(q, k, v, bp, sc, False, **kw)[0]
    on = new.triattn_fwd_n64(q, k, v, bp, sc, False, **kw)[0]
    torch.cuda.synchronize()
    eb, en = err(ob, r), err(on, r)
    print(f"  acc L={L} B={B} N={N} seed={seed} mask={int(masked)} base rms {eb[0]:.2e} max {eb[1]:.2e} | n64 rms {en[0]:.2e} max {en[1]:.2e}"
          f" | new-vs-base maxdiff {(on.double()-ob.double()).abs().max().item():.2e}", flush=True)


for L in map(int, sys.argv[2:]):
    if os.environ.get("AB_ACC", "1") == "1":
        for (B, N, H, seed, m) in [(1, L, 4, 0, False), (1, L, 4, 1, False), (2, 37, 4, 2, True), (1, 5, 4, 3, False), (3, 7, 2, 4, True)]:
            if L > 384 and N == L and not os.environ.get("AB_BIG"):
                N = 96
            acc(L, B, N, H, seed, m)
    if os.environ.get("AB_SPEED", "1") != "1":
        continue
    B, H = 1, 4
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, L, L, H, dh, device=dev).half() for _ in range(3))
    bias = (torch.randn(B, H, L, L, device=dev) * 2).half()
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    # the same base core the accuracy pass above compares against: the t64 source at the 64 sizes, h100_sm90's at the 128 ones
    base = t64.core_h16() if L % 128 else hs.core_h16()
    fns = [lambda: base.triattn_fwd_h16(q, k, v, bp, sc, False)[0], lambda: new.triattn_fwd_n64(q, k, v, bp, sc, False)[0]]
    graphs = []
    for f in fns:
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        graphs.append(g)
    best = [1e9] * 2
    for _rd in range(9):
        for i, g in enumerate(graphs):
            t = time.perf_counter()
            for _ in range(30):
                g.replay()
            torch.cuda.synchronize()
            best[i] = min(best[i], (time.perf_counter() - t) / 30 * 1e6)
    print(f"dh={dh} L={L} base {best[0]:.1f}us n64 {best[1]:.1f}us ratio {best[1]/best[0]:.3f}", flush=True)
