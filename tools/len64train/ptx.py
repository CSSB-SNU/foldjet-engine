"""ptxas register / spill report of the bwd kernels: this worktree's source and the base branch's, rebuilt under dummy names."""
from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension
from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90 import _flags
import abase
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
ensure_cuda_home()
for nm, src in (("base", abase.BASE + "triattn_bwd_t64_sm90.cu"), ("new", str(t64._SRC / "triattn_bwd_t64_sm90.cu"))):
    print("=====", nm, flush=True)
    load_extension(name=f"triattn_ptx_{nm}_v1", sources=[src], extra_cuda_cflags=[*_flags(), "-Xptxas", "-v"], verbose=True)
