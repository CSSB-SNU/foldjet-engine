"""pwa_fwd4 diagnosis: per-kernel times (torch.profiler), grid sweep (aligned grids have no cut tiles), S sweep, per-segment clock stamps."""
import sys, torch
from pathlib import Path
from torch.profiler import profile, ProfilerActivity
from foldjet_engine.kernels._nvcc import load_extension as load
from foldjet_engine.kernels.integrations import pwa_train as P
import foldjet_engine.kernels.integrations as I
csrc = Path(I.__file__).with_name("csrc")
k = P._k(); f3, f4 = k["fwd3"], k["fwd4"]
dbg = load(name="pwa_fwd4_dbg", sources=[str(csrc / "pwa_fwd4.cu")], extra_include_paths=[str(csrc)],
           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden", "-DPWA_DBG=1"], extra_cflags=["-O3", "-fvisibility=hidden"])
H, C, D, dev = 8, 32, 64, "cuda"
def t(fn, n=20):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
def mk(N, S):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    return w16, r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
for N in (192,):
    w16, v, y, wg, wo, m = mk(N, 384)
    run3 = lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)
    run4 = lambda mc=0, nst=3: f4.pwa_fwd4(w16, v, y, wg, wo, m, False, nst, mc, None, 1.0)
    print("fwd3", t(run3), flush=True)
    for mc in (0, 96, 72, 48):
        print("fwd4 ctas", mc or 132, "us", t(lambda: run4(mc)), flush=True)
    for name, fn in (("fwd3", run3), ("fwd4", run4)):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(10): fn()
            torch.cuda.synchronize()
        agg = {}
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA: agg[e.name[:60]] = agg.get(e.name[:60], 0) + e.device_time / 10
        print(name, {k_: round(v_, 1) for k_, v_ in agg.items()}, flush=True)
    for mc in (0, 96):
        for _ in range(2): dbg.pwa_fwd4(w16, v, y, wg, wo, m, False, 3, mc, None, 1.0)
        torch.cuda.synchronize()
        d = dbg.dbg_get().view(2, 132, 16)
        G = mc or 132
        x = d[0, :G]
        nsg = 3 if mc == 0 else 3
        print("dbg ctas", G, "consumer 0; cycles from kernel start: per segment (heads done, cut-tile done, tile done)")
        for g in (0, 1, 2, 3, 40, 41, 100, G - 1):
            if g < G:
                print("  cta", g, [int(a - x[g, 0]) for a in x[g, 1:13]], flush=True)
        for c in (0, 1):
            dur = (d[c, :G, 1:].max(1).values - d[c, :G, 0])
            print("  consumer", c, "CTA duration cycles min/median/max", int(dur.min()), int(dur.median()), int(dur.max()), "start skew", int(d[c, :G, 0].max() - d[c, :G, 0].min()), flush=True)
for S in (48, 192, 768):
    w16, v, y, wg, wo, m = mk(192, S)
    print("S", S, "fwd3", t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)), "fwd4", t(lambda: f4.pwa_fwd4(w16, v, y, wg, wo, m, False, 3, 0, None, 1.0)), flush=True)
