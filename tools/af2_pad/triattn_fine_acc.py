"""AF2 TriangleAttention at a 16-row extent: the granule-16 kernels (``h100_up64.fine_granule``) vs the padded-to-128 route vs float64 (relative rms of y and of every gradient),
plus fwd+bwd CUDA-graph time of both routes (interleaved rounds, drop cold + 2nd, min of per-round medians + spread).
usage: python triattn_fine_acc.py OUT.jsonl L1,L2,... [--rounds 5]"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0] + "/tests/gpu")
import test_triattn_h100_up64 as T

from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up

outp, lens = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 5
ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
for L in lens:
    for starting in (True, False):
        for residual in (True, False):
            torch.manual_seed(0); c = T._af2(starting, "cuda")
            torch.manual_seed(0); ref = T._af2(starting, "pytorch").double()
            g = torch.Generator(device="cuda").manual_seed(L)
            x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
            dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
            mask = torch.ones(1, L, dtype=torch.bool, device="cuda"); mask[:, L - 37:] = False
            y_ref, g_ref = T._run_af2(ref, x, mask, dy, torch.float64, residual)
            rec = {"L": L, "starting": starting, "residual": residual}
            graphs = {}
            for tag, level in (("padded", 0), ("fine", 1)):
                with up.fine_granule(level) if level else up.fine_granule(0):
                    y, gr = T._run_af2(c, x, mask, dy, torch.bfloat16, residual)
                    rec[f"y_{tag}"] = T._rel(y, y_ref)
                    rec[f"g_max_{tag}"] = max(T._rel(a, b) for a, b in zip(gr, g_ref, strict=False) if a is not None)
                    rec[f"dx_{tag}"] = T._rel(gr[0], g_ref[0])
                    def f():
                        xi = x.detach().clone().requires_grad_(True)
                        with torch.autocast("cuda", torch.bfloat16):
                            yy = c(xi, mask, residual=residual)
                        yy.backward(dy)
                    s = torch.cuda.Stream()
                    with torch.cuda.stream(s):
                        for _ in range(3): f()
                    torch.cuda.synchronize()
                    gg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gg, stream=s): f()
                    graphs[tag] = gg
            ts = {"padded": [], "fine": []}
            for r in range(rounds + 2):
                for tag in ("padded", "fine") if r % 2 == 0 else ("fine", "padded"):
                    graphs[tag].replay(); torch.cuda.synchronize()
                    ev[0].record()
                    for _ in range(20): graphs[tag].replay()
                    ev[1].record(); torch.cuda.synchronize()
                    if r >= 2: ts[tag].append(ev[0].elapsed_time(ev[1]) / 20 * 1e3)
            for tag in ts:
                rec[f"{tag}_us"] = min(ts[tag]); rec[f"{tag}_spread"] = (max(ts[tag]) - min(ts[tag])) / min(ts[tag])
            rec["speedup"] = min(ts["padded"]) / min(ts["fine"])
            print(json.dumps({k: (float(f"{v:.3e}") if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            open(outp, "a").write(json.dumps(rec) + "\n")
