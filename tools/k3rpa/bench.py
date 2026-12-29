"""k3rpa: ReducedPairAttention accuracy (cuda / pytorch vs fp64) and same-process alternating A/B of the CTA row count. Run via sbatch only."""
import math
import os
import statistics

import torch

from foldjet_engine.kernels.reduced_pair_attention import cuda as K
from foldjet_engine.modules.reduced_pair_attention import ReducedPairAttention, _reference

dev = "cuda"
MODE = os.environ.get("MODE", "acc")
LS = [int(x) for x in os.environ.get("LS", "80,208,528").split(",")]
mod = ReducedPairAttention()

def inputs(L, S, seed=0, allmask=False):
    g = torch.Generator(device=dev).manual_seed(seed)
    d = mod.make_inputs(length=L, samples=S, depth=None, dtype=torch.float32, device=dev, generator=g)
    if allmask: d["mask"] = torch.ones_like(d["mask"])
    return d

def rel(x, g, sl=None):
    x, g = x.double(), g.double()
    if sl is not None: x, g2 = x[:, sl], g[:, sl]
    else: g2 = g
    return ((x - g2).abs().max() / g.abs().max()).item()

def cuda_fwd(d, rows=0):
    return K._device_ext(d["z"].device).forward(d["q"].contiguous(), d["kv"].contiguous(), d["z"], d["w"], d["bias"], d["mask"], math.sqrt(1/32), math.sqrt(.5), 1e5, 0, rows)

if MODE == "acc":
    for allmask in (False, True):
        for L in LS:
            d = inputs(L, 1, allmask=allmask)
            lv = L - max(1, L // 8)
            dd = {k: v.double() for k, v in d.items()}
            torch.backends.cuda.matmul.allow_tf32 = False
            gold = _reference(**dd)
            pt32 = _reference(**d)
            torch.backends.cuda.matmul.allow_tf32 = True
            pttf = _reference(**d)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ptbf = _reference(**d)
            torch.backends.cuda.matmul.allow_tf32 = False
            cu = cuda_fwd(d)
            val, msk = slice(0, lv), slice(lv, L)
            print(f"--- L={L} mask={'all-ones' if allmask else 'tail masked (L//8 rows)'}  out dtype pt_bf16={ptbf.dtype}")
            for name, x in (("cuda", cu), ("pt_fp32", pt32), ("pt_tf32", pttf), ("pt_bf16autocast(measurer ref)", ptbf)):
                print(f"  {name:32s} all {rel(x,gold):.3e}  valid-rows {rel(x,gold,val):.3e}" + ("" if allmask else f"  masked-rows {rel(x,gold,msk):.3e}"))
            # cuda vs the pytorch fp32 (what the module test compares)
            print(f"  cuda vs pt_fp32 {rel(cu, pt32):.3e}; |gold| max {gold.abs().max().item():.3f}")
else:
    ARMS = [int(x) for x in os.environ.get("ARMS", "0,1,2,4").split(",")]
    S = int(os.environ.get("S", "1")); REPS = int(os.environ.get("REPS", "11")); NC = 20
    for L in LS:
        d = inputs(L, S)
        outs = {}
        graphs = {}
        s = torch.cuda.Stream()
        for r in ARMS:
            try:
                with torch.cuda.stream(s):
                    for _ in range(3): o = cuda_fwd(d, r)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(NC): o = cuda_fwd(d, r)
                graphs[r] = g; outs[r] = o.clone()
            except Exception as e:
                print(f"L={L} rows={r}: {type(e).__name__} {str(e)[:100]}")
        # pytorch reference graph too
        with torch.cuda.stream(s):
            for _ in range(3): _reference(**d)
        torch.cuda.synchronize()
        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            for _ in range(NC): _reference(**d)
        graphs["pt"] = gp
        keys = list(graphs)
        times = {k: [] for k in keys}
        for rep in range(REPS):
            order = keys if rep % 2 == 0 else keys[::-1]
            for k in order:
                for _ in range(2): graphs[k].replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(5): graphs[k].replay()
                e1.record(); torch.cuda.synchronize()
                times[k].append(e0.elapsed_time(e1) / (5 * NC) * 1000)  # us per call
        ref = outs.get(0)
        print(f"=== L={L} S={S} (us/call, graph, {REPS} reps, first 2 dropped)  CTA rows: auto smem-fit", flush=True)
        for k in keys:
            t = times[k][2:]
            bit = "" if k in ("pt", 0) or ref is None or k not in outs else f"  bit-identical-to-auto={torch.equal(outs[k], ref)}"
            print(f"  arm {k!s:5s} median {statistics.median(t):8.2f}  min {min(t):8.2f} max {max(t):8.2f}{bit}")
