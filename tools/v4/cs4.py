"""pwa_fwd3 at cluster size 4 (experiment copy with the (3, 4) instantiation) vs cs 1 / 2: usage python cs4.py OUT.jsonl"""
import json, sys, torch
from pathlib import Path
from foldjet_engine.kernels._nvcc import load_extension as load
import foldjet_engine.kernels.integrations as I
csrc = Path(I.__file__).with_name("csrc")
f4 = load(name="pwa_fwd3_cs4x", sources=[str(Path(__file__).with_name("exp_fwd3_cs4.cu"))], extra_include_paths=[str(csrc)],
          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden"], extra_cflags=["-O3", "-fvisibility=hidden"])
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
for N in (192, 256, 320, 384, 448, 512):
    w16, v, y, wg, wo, m = mk(N, 384)
    rec = dict(N=N)
    for cs in (1, 2, 4):
        rec[f"cs{cs}"] = t(lambda: f4.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, cs, 0, None, 1.0))
    a = f4.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)[0]; b = f4.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 4, 0, None, 1.0)[0]
    rec["cs4_equal"] = bool((a == b).all())
    out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
