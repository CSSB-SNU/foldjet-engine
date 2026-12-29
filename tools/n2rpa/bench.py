"""n2rpa: ReducedPairAttention CUDA-graph same-process alternating A/B of (rows, dbg) arms, plus accuracy vs fp64 on valid rows.
usage: bench.py time L,L,.. S REPS arm,arm,..   (arm = rows[:dbg], e.g. 0 / 1 / 1:1 ; 'pt' = fp32 pytorch)
       bench.py acc  L,L,.. S rows,rows,.. """
import math
import statistics
import sys

import torch

from foldjet_engine.kernels.reduced_pair_attention import cuda as K
from foldjet_engine.modules.reduced_pair_attention import ReducedPairAttention, _reference

dev = "cuda"
mod = ReducedPairAttention()

def inputs(L, S, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return mod.make_inputs(length=L, samples=S, depth=None, dtype=torch.float32, device=dev, generator=g)

def cuda_fwd(d, rows=0, dbg=0):
    return K._device_ext(d["z"].device).forward(d["q"].contiguous(), d["kv"].contiguous(), d["z"], d["w"], d["bias"], d["mask"], math.sqrt(1/32), math.sqrt(.5), 1e5, dbg, rows)

def rel(x, g, sl=None):
    x, g = x.double(), g.double()
    g2 = g
    if sl is not None: x, g2 = x[:, sl], g[:, sl]
    return ((x - g2).abs().max() / g.abs().max()).item()

mode, Ls, S = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
if mode == "dump":
    path = sys.argv[4]; res = {}
    for L in Ls:
        d = inputs(L, S)
        for r in [int(x) for x in sys.argv[5].split(",")]: res[(L, r)] = cuda_fwd(d, r).cpu()
    torch.save(res, path)
elif mode == "cmp":
    a, b = torch.load(sys.argv[4]), torch.load(sys.argv[5])
    for k in a: print(k, "bit-identical", torch.equal(a[k], b[k]), flush=True)
elif mode == "acc":
    rows_l = [int(x) for x in sys.argv[4].split(",")]
    for L in Ls:
        d = inputs(L, S); lv = L - max(1, L // 8)
        gold = _reference(**{k: v.double() for k, v in d.items()})
        pt = _reference(**d)
        print(f"--- L={L} S={S}  pt_fp32 all {rel(pt,gold):.3e} valid {rel(pt,gold,slice(0,lv)):.3e}")
        base = None
        for r in rows_l:
            o = cuda_fwd(d, r)
            if base is None: base = o
            print(f"  rows={r}: all {rel(o,gold):.3e} valid {rel(o,gold,slice(0,lv)):.3e} bit-identical-to-first={torch.equal(o, base)}", flush=True)
else:
    REPS = int(sys.argv[4]); arms = sys.argv[5].split(","); NC = 20
    for L in Ls:
        d = inputs(L, S); graphs = {}; outs = {}
        s = torch.cuda.Stream()
        for a in arms:
            if a == "pt":
                f = lambda: _reference(**d)
            else:
                r, _, dbg = a.partition(":"); r = int(r); dbg = int(dbg or 0)
                f = (lambda r=r, dbg=dbg: cuda_fwd(d, r, dbg))
            with torch.cuda.stream(s):
                for _ in range(3): o = f()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(NC): o = f()
            graphs[a] = g; outs[a] = o.clone()
        times = {a: [] for a in arms}
        for rep in range(REPS):
            for a in (arms if rep % 2 == 0 else arms[::-1]):
                for _ in range(2): graphs[a].replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(5): graphs[a].replay()
                e1.record(); torch.cuda.synchronize()
                times[a].append(e0.elapsed_time(e1) / (5 * NC) * 1000)
        print(f"=== L={L} S={S} us/call graph, {REPS} reps (2 dropped)", flush=True)
        ref = outs[arms[0]]
        for a in arms:
            t = times[a][2:]
            print(f"  {a:8s} median {statistics.median(t):8.2f} min {min(t):8.2f} max {max(t):8.2f}  bit-id-to-{arms[0]}={torch.equal(outs[a], ref)}", flush=True)
