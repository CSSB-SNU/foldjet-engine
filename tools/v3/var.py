"""timing of pwa_fwd4 build variants (defines); PWA_VAR_NOSYNC skips the cut-tile fence / counter (output of cut tiles is then WRONG; timing only)"""
import subprocess, sys, torch
from pathlib import Path
from foldjet_engine.kernels._nvcc import load_extension as load
import foldjet_engine.kernels.integrations as I
csrc = Path(I.__file__).with_name("csrc")
subprocess.run([sys.executable, "ptxas.py", "pwa_fwd3.cu", "pwa_fwd4.cu"])
def build(tag, defs):
    return load(name="pwa_fwd4_" + tag, sources=[str(csrc / "pwa_fwd4.cu")], extra_include_paths=[str(csrc)],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden", *defs], extra_cflags=["-O3", "-fvisibility=hidden"])
exts = {"cur": build("cur", []), "nosync": build("nosync", ["-DPWA_VAR_NOSYNC=1"])}
H, C, D, dev = 8, 32, 64, "cuda"
def t(fn, n=20):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
for N in (192,):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    v, y, wg, wo, m = r(H, N, 384 * C), r(384, N, D), r(H * C, D), r(D, H * C), r(384, N, D)
    for tag, e in exts.items():
        for mc in (0, 96):
            print(N, tag, "ctas", mc or 132, "us", t(lambda: e.pwa_fwd4(w16, v, y, wg, wo, m, False, 3, mc, None, 1.0)), flush=True)
