import sys
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
for v in sys.argv[1:]:
    t64._bwd(tuple(x for x in v.split(",") if x and x != "none")); print("built", v, flush=True)
