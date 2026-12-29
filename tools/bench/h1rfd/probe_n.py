"""probe_n.py N:R ...: does each non-attention trunk piece take extent N (pair update, pair bias), and its CUDA-graph time vs the 64-multiple around it."""
import os
import sys
import torch
from foldjet_engine.modules.rfd4 import RFD4PairUpdate
from foldjet_engine.kernels.rfd4_pair_bias.cuda.attn_ops import shared_bias

dev = "cuda"
torch.manual_seed(0)
pu = RFD4PairUpdate(backend="cuda").to(dev).eval()
for p in pu.parameters():
    if p.dim() > 1 and p.requires_grad:
        torch.nn.init.normal_(p, std=0.05)
W = torch.randn(12, 384, device=dev) * 0.05
w = torch.ones(384, device=dev)


def timeit(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay(); torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(10):
            g.replay()
        b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / 10)
    if os.environ.get("PROF"):
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            g.replay(); torch.cuda.synchronize()
        rows = sorted(((getattr(e, "self_device_time_total", 0), e.count, e.key) for e in pr.key_averages() if e.count), reverse=True)
        for t, cn, k in rows[:14]:
            print(f"    {t/1e3:7.3f} ms x{cn:2d} {k[:100]}")
    return sorted(ts[1:])[3]


for spec in sys.argv[1:]:
    N, R = map(int, spec.split(":"))
    s = torch.randn(1, N, 768, device=dev).bfloat16()
    z = torch.randn(1, N, N, 384, device=dev).bfloat16()
    mask = torch.zeros(1, N, dtype=torch.bool, device=dev); mask[:, :R] = True
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        print(spec, "pair update supports:", pu._supports_cuda(s, z, mask), flush=True)
        try:
            print(f"PAIRUPD {spec} {timeit(lambda: pu(s, z, mask)):.3f} ms", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"PAIRUPD {spec} FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        try:
            print(f"BIAS {spec} {timeit(lambda: shared_bias(z, mask, 1e-5, [(w, W), (w, W)], False)):.3f} ms", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"BIAS {spec} FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
