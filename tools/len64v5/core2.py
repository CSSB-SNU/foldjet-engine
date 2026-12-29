import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

which, L = sys.argv[1], int(sys.argv[2])
torch.manual_seed(0)
q, k, v = (torch.randn(1, L, L, 4, 32, device="cuda").half() for _ in range(3))
bias = (torch.randn(1, 4, L, L, device="cuda") * 2).half()
if which == "old": f = lambda: hs.core_h16().triattn_fwd_h16(q, k, v, bias, 32**-0.5, False)
elif which == "n64d": f = lambda: t64.core_n64d().triattn_fwd_n64(q, k, v, bias, 32**-0.5, False)
else: f = lambda: t64.core_n64().triattn_fwd_n64(q, k, v, bias, 32**-0.5, False)
for _ in range(3): f()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart(); f(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
