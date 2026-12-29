"""Kernel level, S 384 (or S arg), same process: native pwa_fwd64 (cs 1 / 2) vs the old-128 route (pwa_fwd3 padded / pwa_fwd_odd as served), bit equality vs pwa_fwd3.
usage: python b64.py OUT.jsonl N,N,.. [S]"""
import json
import sys
from pathlib import Path

from exp import mk, t

from foldjet_engine.kernels._nvcc import load_extension
from foldjet_engine.kernels.integrations import pwa_train as P

CSRC = Path(P.__file__).with_name("csrc")
f64 = load_extension(name="v5_pwa_fwd64", sources=[str(CSRC / "pwa_fwd64.cu")], extra_include_paths=[str(CSRC)],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xcompiler=-fvisibility=hidden"], extra_cflags=["-O3", "-fvisibility=hidden"])
f3 = P._build("miniworld_pwa_fwd3", "pwa_fwd3.cu"); fo = P._build("miniworld_pwa_fwd_odd", "pwa_fwd_odd.cu")
out = open(sys.argv[1], "a"); S = int(sys.argv[3]) if len(sys.argv) > 3 else 384
for N in [int(x) for x in sys.argv[2].split(",")]:
    a = mk(N, S); rec = {"N": N, "S": S}
    try:
        old = lambda: f3.pwa_fwd3(*a, False, 1, 3, P._fwd3_cs(N, S), 0, None, 1.0)[0]
        ref = old(); rec["old128_us"] = t(old)
    except Exception as e:
        ref = None; rec["old128_us"] = f"{type(e).__name__}: {str(e)[:80]}"
    if N % 128 == 64 and N >= 192:
        mode = P._odd_fwd_mode(N, S); rec["odd_us"] = t(lambda: fo.pwa_fwd_odd(*a, *mode, 0))
    for cs, rm in ((1, True), (2, True), (1, False)):
        key = f"n64_cs{cs}" + ("" if rm else "_spair")
        try:
            o = f64.pwa_fwd64(*a, cs, 0, rm); rec[f"{key}_us"] = t(lambda: f64.pwa_fwd64(*a, cs, 0, rm))
            if ref is not None: rec[f"{key}_maxdiff"] = float((o.float() - ref.float()).abs().max())
        except Exception as e:
            rec[f"{key}_us"] = f"{type(e).__name__}: {str(e)[:80]}"
    out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
