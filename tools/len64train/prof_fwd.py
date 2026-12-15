"""one fwd call of the old 128-kernel core, the native 64-key-step core (n64) or the 128-key-step native core (n128) in a profiler window.  usage: python prof_fwd.py old|n64|n128 S"""
import sys, torch
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
route, S = sys.argv[1], int(sys.argv[2]); N = S; dev, H, D = "cuda", 4, 32
core = {"old": hs._core, "n64": t64._core_native, "n128": t64._core_native128}[route]()
torch.manual_seed(0)
mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
q, k, v = mk(), mk(), mk()
sb = torch.randn(1, H, S, S, device=dev).bfloat16()
run = lambda: core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
for _ in range(2): run()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
run()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
