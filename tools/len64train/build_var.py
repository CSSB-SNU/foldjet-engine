"""build fwd core variants (defs groups) so the GPU job only loads them.  usage: python build_var.py "A" "B" ..."""
import sys
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
t64._skipdefs = (lambda: ())
for v in sys.argv[1:]:
    defs = tuple(x for x in v.split(",") if x and x != "none")
    t64._core_bf16(defs); print("built", v, flush=True)
