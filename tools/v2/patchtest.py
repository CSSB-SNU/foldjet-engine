import sys
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_balance as B
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
src = (T.SOURCES / "inference" / "tmn_kernels.cuh").read_text()
try:
    out = B.patch(src)
    print("K1 patch OK", len(src), len(out))
except AssertionError as e:
    print("K1 patch FAIL", str(e)[:300])
