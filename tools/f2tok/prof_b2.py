"""Kernel table + graph time of one token DiT module (eval, cuda, A samples) at several lengths; run it under either tree (PYTHONPATH).
usage: python prof_b2.py CLASS DTYPE L1,L2 [A] [shared]   e.g. TokenDiTBoltz2 master 64,192 5"""
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed as S

cls, dtype, lens = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
A = int(sys.argv[4]) if len(sys.argv) > 4 else 5
stream = "token_single_shared_cond" if len(sys.argv) > 5 else "token_single"
kw = {"d_single": 768, "d_cond": 768 if cls == "TokenDiTBoltz2" else 384, "d_pair": 128, "n_head": 16, "n": 2}
timer = S._Timer(torch.device("cuda"), True)
for L in lens:
    case = C.Case(row=0, module=cls, model="x", stream=stream, kwargs=kw, length=L, depth=None, samples=A, dtype=dtype, mode="eval", seed=0)
    dev = torch.device("cuda"); m = C.build(case, device=dev); inp = C.inputs(case, m, device=dev)
    st = S.make_step(m, inp, backend="cuda", train=False, autocast=C.autocast(case), seed=0, compile_mode=None)
    for _ in range(3): st()
    ts = [S.measure(st, timer, timing="graph", warmup=3, iterations=20)["median_ms"] * 1e3 for _ in range(7)][2:]
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): st()
        torch.cuda.synchronize()
    rows = {e.key[:90]: e.device_time_total / 5 for e in p.key_averages() if e.device_time_total > 0}
    print(f"== {cls} {dtype} L={L} A={A} graph_us min={min(ts):.1f} spread={(max(ts)-min(ts))/min(ts):.3f}", flush=True)
    for k, v in sorted(rows.items(), key=lambda x: -x[1])[:14]:
        print(f"  {v:7.1f}  {k}", flush=True)
