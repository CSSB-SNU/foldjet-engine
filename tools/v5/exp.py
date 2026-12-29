"""Ablation micro-bench of pwa_fwd_odd (exp_odd.cu with -D flags), same process, S=384. usage: python exp.py OUT.jsonl Ns VARIANTS (e.g. 192,320,448 base,W,V,EPI1,EPI2)"""
import json
import os
import sys
from pathlib import Path

import torch

from foldjet_engine.kernels._nvcc import load_extension
from foldjet_engine.kernels.integrations import pwa_train as P

HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "src/foldjet_engine/kernels/integrations/csrc"
FLAGS = {"base": [], "W": ["-DABL_W"], "V": ["-DABL_V"], "WV": ["-DABL_W", "-DABL_V"], "EPI1": ["-DABL_EPI=1"], "EPI2": ["-DABL_EPI=2"],
         "EPI2WV": ["-DABL_EPI=2", "-DABL_W", "-DABL_V"], "SCHED": ["-DSCHED_UNIT=1"], "SCHEDEPI1": ["-DSCHED_UNIT=1", "-DABL_EPI=1"], "PF1": ["-DPF=1"], "PF2": ["-DPF=2"], "PF3": ["-DPF=3"], "PF2S": ["-DPF=2", "-DSCHED_UNIT=1"], "PIPE": ["-DPIPE"], "PIPES": ["-DPIPE", "-DSCHED_UNIT=1"], "TAIL": ["-DABL_KIND=1"], "FULL": ["-DABL_KIND=2"]}
def ext(v, src="exp_odd.cu"):
    return load_extension(name=f"v5_{src[:-3]}_{v}", sources=[str(HERE / src)],
        extra_include_paths=[str(CSRC)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden", *FLAGS[v]], extra_cflags=["-O3", "-fvisibility=hidden"])
H, C, D, dev = 8, 32, 64, "cuda"
def t(fn, n=40):
    for _ in range(5): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
def mk(N, S):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    return w16, r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
if __name__ == "__main__":
    out = open(sys.argv[1], "a"); Ns = [int(x) for x in sys.argv[2].split(",")]; vs = sys.argv[3].split(",")
    S = 384
    exts = {v: ext(v) for v in vs}
    prod = P._build("miniworld_pwa_fwd_odd", "pwa_fwd_odd.cu"); f3 = P._build("miniworld_pwa_fwd3", "pwa_fwd3.cu")
    for N in Ns:
        a = mk(N, S); mode = P._odd_fwd_mode(N, S)
        rec = {"N": N, "mode": list(mode)}
        rec["prod"] = t(lambda: prod.pwa_fwd_odd(*a, *mode, 0))
        rec["padded_fwd3"] = t(lambda: f3.pwa_fwd3(*a, False, 1, 3, P._fwd3_cs(N, S), 0, None, 1.0))
        for v in vs:
            for md in os.environ.get("MODES", "").split(",") if os.environ.get("MODES") else [None]:
                mm = mode if md is None else (int(md.split(":")[0]), bool(int(md.split(":")[1])))
                rec[v + ("" if md is None else "@" + md)] = t(lambda: exts[v].pwa_fwd_odd(*a, *mm, 0))
        out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
