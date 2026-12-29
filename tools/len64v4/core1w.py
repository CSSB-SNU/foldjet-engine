import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

L = int(sys.argv[1]); cw = int(sys.argv[2]); dev = "cuda"
q, k, v = (torch.randn(1, L, L, 4, 32, device=dev).half() for _ in range(3))
bias = torch.randn(1, 4, L, L, device=dev).half()
m = t64.core_w64()
f = lambda: m.triattn_fwd_w64(q, k, v, bias, 32**-0.5, False, None, True, None, None, False, cw)
for _ in range(3): f()
torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStart(); f(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
