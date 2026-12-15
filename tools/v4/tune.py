"""runtime-tunable experiments on pwa_fwd_odd (PWA_TUNE build): consumer-1 start delay. usage: python tune.py OUT.jsonl"""
import json, sys, torch
from pathlib import Path
from foldjet_engine.kernels._nvcc import load_extension as load
import foldjet_engine.kernels.integrations as I
csrc = Path(I.__file__).with_name("csrc")
fo = load(name="pwa_fwd_odd_tune", sources=[str(csrc / "pwa_fwd_odd.cu")], extra_include_paths=[str(csrc)],
          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden", "-DPWA_TUNE=1"], extra_cflags=["-O3", "-fvisibility=hidden"])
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
for N in (192, 320, 448):
    w16, v, y, wg, wo, m = mk(N, 384)
    for delay in (0, 500, 1000, 2000, 4000):
        fo.tune_set(0, delay)
        rec = dict(N=N, delay=delay, **{f"sched{s}": t(lambda: fo.pwa_fwd_odd(w16, v, y, wg, wo, m, 3, s, True, True, 0)) for s in (0, 1, 2)})
        out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
