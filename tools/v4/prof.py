"""cycle breakdown of pwa_fwd_odd consumers (PWA_PROF build): where a CTA's cycles go. usage: python prof.py OUT.jsonl"""
import json, sys, torch
from pathlib import Path
from foldjet_engine.kernels._nvcc import load_extension as load
import foldjet_engine.kernels.integrations as I
csrc = Path(I.__file__).with_name("csrc")
fo = load(name="pwa_fwd_odd_prof", sources=[str(csrc / "pwa_fwd_odd.cu")], extra_include_paths=[str(csrc)],
          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden", "-DPWA_PROF=1"], extra_cflags=["-O3", "-fvisibility=hidden"])
H, C, D, dev = 8, 32, 64, "cuda"
out = open(sys.argv[1], "a")
def mk(N, S):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    return w16, r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
for N in (320,):
    w16, v, y, wg, wo, m = mk(N, 384)
    for sched, ctas in ((12, 132), (22, 132), (12, 16)):
        for _ in range(3): fo.pwa_fwd_odd(w16, v, y, wg, wo, m, 3, sched, True, True, ctas)
        torch.cuda.synchronize()
        d = fo.prof_get().view(132, 2, 8).float()[:ctas]
        for c in (0, 1):
            x = d[:, c]
            names = ["fullstage_wait", "wait<1>", "wait<0>_drain", "epilogue_issue", "fullW_wait", "total"]
            rec = dict(N=N, sched=sched, ctas=ctas, consumer=c, **{n: int(x[:, i].mean()) for i, n in enumerate(names)})
            out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
