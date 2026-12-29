import sys

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

for v in sys.argv[1:]:
    m = t64.core_w64(tuple(x for x in v.split(";") if x))
    print("built", v or "default", m.__file__, flush=True)
