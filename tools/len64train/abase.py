"""the base branch's (len64-all) odd-length training kernels, built from ITS source under their own names (same flags as h100_t64)."""
import functools
from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension
from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90 import _flags
BASE = "/home/psk6950/fje-wt/len64-all/src/foldjet_engine/kernels/triangle_attention/cuda/h100_sources/"

@functools.lru_cache(maxsize=None)
def core():
    ensure_cuda_home()
    return load_extension(name="triattn_h100_core_t64_BASE_v1", sources=[BASE + "triattn_t64_sm90.cu"], extra_cuda_cflags=[*_flags()], verbose=False)

@functools.lru_cache(maxsize=None)
def bwd():
    ensure_cuda_home()
    return load_extension(name="triattn_h100_bwd_t64_BASE_v1", sources=[BASE + "triattn_bwd_t64_sm90.cu"], extra_cuda_cflags=[*_flags()], verbose=False)
