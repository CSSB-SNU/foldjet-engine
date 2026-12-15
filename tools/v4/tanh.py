"""Gate variants of pwa_fwd_odd (exact ex2+rcp vs tanh.approx): time, and fp64 rms/max of the kernel output. usage: python tanh.py OUT.jsonl [S]"""
import json, pathlib, sys, tempfile, torch
from foldjet_engine.kernels.integrations import pwa_train as P
from foldjet_engine.kernels._nvcc import load_extension as load
src = (pathlib.Path(P.__file__).with_name("csrc") / "pwa_fwd_odd.cu").read_text()
TANH = ('__device__ __forceinline__ float gate_tanh(float o, float g) { float t; asm("tanh.approx.f32 %0,%1;" : "=f"(t) : "f"(0.5f * g)); '
        'return o * fmaf(0.5f, t, 0.5f); }\n')
old = ["const float u0 = o[0] / (1.f + __expf(-gg[0])), u1 = o[1] / (1.f + __expf(-gg[1]));",
       "const float u2 = o[2] / (1.f + __expf(-gg[2])), u3 = o[3] / (1.f + __expf(-gg[3]));"]
new = ["const float u0 = gate_tanh(o[0], gg[0]), u1 = gate_tanh(o[1], gg[1]);", "const float u2 = gate_tanh(o[2], gg[2]), u3 = gate_tanh(o[3], gg[3]);"]
assert all(x in src for x in old)
s2 = src
for a, b in zip(old, new): s2 = s2.replace(a, b)
s2 = s2.replace("#include <torch/extension.h>", "#include <torch/extension.h>\n" + TANH, 1)
d = pathlib.Path(tempfile.mkdtemp()); (d / "pwa_fwd_odd_tanh.cu").write_text(s2)
for f in pathlib.Path(P.__file__).with_name("csrc").glob("*.cuh"): (d / f.name).write_text(f.read_text())
fx = P._build("miniworld_pwa_fwd_odd", "pwa_fwd_odd.cu")
ft = load(name="miniworld_pwa_fwd_odd_tanh_exp", sources=[str(d / "pwa_fwd_odd_tanh.cu")],
          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden"], extra_cflags=["-O3", "-fvisibility=hidden"])
f3 = P._k()["fwd3"]
H, C, D, dev = 8, 32, 64, "cuda"
S = int(sys.argv[2]) if len(sys.argv) > 2 else 384
out = open(sys.argv[1], "a")
def emit(r): out.write(json.dumps(r) + "\n"); out.flush(); print(r, flush=True)
def t(fn, n=30):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
def ref64(w16, v, y, wg, wo, m):
    Hh, N, _ = w16.shape; Ss = y.shape[0]
    o = torch.einsum("hij,hjsc->shic", w16.double(), v.double().view(Hh, N, Ss, C))      # [S,H,N,C]
    g = torch.sigmoid(y.double() @ wg.double().T).view(Ss, N, Hh, C).permute(0, 2, 1, 3)  # [S,H,N,C]
    return m.double() + (o * g).permute(0, 2, 1, 3).reshape(Ss, N, Hh * C) @ wo.double().T
def st(a, r): dd = a.double() - r; return float(dd.pow(2).mean().sqrt() / r.pow(2).mean().sqrt()), float(dd.abs().max() / r.abs().max())
for N in (128, 192, 320, 448):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    v, y, wg, wo, m = r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
    ref = ref64(w16, v, y, wg, wo, m)
    rec = dict(N=N, S=S)
    if N % 128 == 0:
        fe = lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)
        rec["exact_us"] = t(fe); rec["exact_rms_max"] = st(fe()[0] if isinstance(fe(), tuple) else fe(), ref)
    else:
        fe = lambda: fx.pwa_fwd_odd(w16, v, y, wg, wo, m, 1, False, 0)
        ftn = lambda: ft.pwa_fwd_odd(w16, v, y, wg, wo, m, 1, False, 0)
        rec["exact_us"], rec["tanh_us"] = t(fe), t(ftn)
        rec["exact_rms_max"], rec["tanh_rms_max"] = st(fe(), ref), st(ftn(), ref)
    emit(rec)
