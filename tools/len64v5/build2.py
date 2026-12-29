from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

for n, f in (("old_even", hs.core_h16), ("old_odd", t64.core_h16), ("w64", t64.core_w64), ("n64", t64.core_n64)):
    print("built", n, f().__file__, flush=True)
