import sys

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

m = t64.core_n64d(tuple(x for x in sys.argv[1:] if x))
print("built", m.__file__, flush=True)
