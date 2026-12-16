"""one fwd + bwd_kv call of the old (128-kernel) or native-64 training core inside a profiler window.  usage: python prof_native.py old|native S"""
import sys, torch
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
route, S = sys.argv[1], int(sys.argv[2]); N = S; dev, H, D = "cuda", 4, 32
nat = route == "native"
core, bw = (t64._core_native(), t64._bwd()) if nat else (hs._core(), hs._bwd())
torch.manual_seed(0)
mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
q, k, v, do = mk(), mk(), mk(), mk()
sb = torch.randn(1, H, S, S, device=dev).bfloat16()
o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
def run():
    core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
    bw.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5, None, None, True) if nat else bw.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5)
for _ in range(2): run()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
run()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
