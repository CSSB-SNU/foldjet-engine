"""A/B of revisions of triattn_h16_n64d_sm90.cu in one process: bitwise comparison against the first revision and warm CUDA-graph timing (interleaved rounds, minimum).

The sources are read from env AB_DIR as n64d_<rev>.cu (``git show <rev>:<path>``); env AB_REVS is the comma-separated revision list, the first is the baseline.
usage: python ab_revs.py build REV | python ab_revs.py bits DH L... | python ab_revs.py time DH L..."""

import os
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

D = os.environ["AB_DIR"]
REVS = os.environ["AB_REVS"].split(",")


def load(rev: str):
    t64.ensure_cuda_home()
    return t64.load_extension(name=f"triattn_h100_core_n64d_ab_{rev}_v1", sources=[f"{D}/n64d_{rev}.cu"], extra_cuda_cflags=t64._flags(), verbose=False)


mode = sys.argv[1]
if mode == "build":
    print("built", load(sys.argv[2]).__file__, flush=True)
    raise SystemExit
exts = {r: load(r) for r in REVS}
dh = int(sys.argv[2])
H = 4
sc = dh**-0.5
bad = 0
for L in map(int, sys.argv[3:]):
    if mode == "bits":
        n = 0
        for B, N, kind in ((1, L, "none"), (2, 37, "mask"), (1, 5, "none"), (2, 9, "tiles"), (3, 7, "mask")):
            torch.manual_seed(2)
            q, k, v = (torch.randn(B, N, L, H, dh, device="cuda").half() for _ in range(3))
            bias = torch.randn(B, H, L, L, device="cuda") * 2
            kw = {}
            if kind != "none":
                keep = torch.ones(B, L, dtype=torch.bool, device="cuda")
                keep[:, L - (17 if kind == "mask" or L <= 128 else 128) :] = False
                bias = bias.masked_fill(~keep[:, None, None, :], float("-inf"))
                kw = {"key_mask": keep} if kind == "mask" else {"key_tiles": torch.full((B,), (L + 127) // 128, dtype=torch.int32, device="cuda")}
            bias = t64.pad_bias(bias.half())
            g = torch.randn(B, N, L, H, dh, device="cuda").bfloat16()
            for gate in (None, g):
                outs = {r: e.triattn_fwd_n64(q, k, v, bias, sc, True, gate, True, **kw) for r, e in exts.items()}
                a = outs[REVS[0]]
                for r in REVS[1:]:
                    b = outs[r]
                    same = all(torch.equal(a[i].view(torch.uint8), b[i].view(torch.uint8)) for i in (0, 1, 3))
                    n += 1
                    if not same:
                        bad += 1
                        print(f"DIFFER dh={dh} L={L} B={B} N={N} {kind} gate={gate is not None} rev={r}")
        print(f"bits dh={dh} L={L}: {n} comparisons", flush=True)
    else:
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, L, L, H, dh, device="cuda").half() for _ in range(3))
        bias = t64.pad_bias((torch.randn(1, H, L, L, device="cuda") * 2).half())
        graphs = {}
        reps = 40 if L <= 384 else 10
        for r, e in exts.items():
            fn = lambda e=e: e.triattn_fwd_n64(q, k, v, bias, sc, False)
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for _ in range(reps):
                    fn()
            gr.replay()
            graphs[r] = gr
        best = dict.fromkeys(REVS, 1e9)
        for _ in range(15):
            for r, gr in graphs.items():
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                gr.replay()
                e1.record()
                torch.cuda.synchronize()
                best[r] = min(best[r], e0.elapsed_time(e1) * 1e3 / reps)
        base = best[REVS[0]]
        print(f"time dh={dh} L={L:4d} " + "  ".join(f"{r} {t:7.1f}us ({t / base:.3f})" for r, t in best.items()), flush=True)
        del graphs
if mode == "bits":
    print(f"bits dh={dh}: {bad} differing comparisons")
