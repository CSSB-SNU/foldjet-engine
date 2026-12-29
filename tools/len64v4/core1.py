"""run the d_pair-128 (dh 32, 4 heads) core of module MODNAME once inside a profiler window.  usage: python core1.py L [so-loader]"""
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

L = int(sys.argv[1])
dev = "cuda"
torch.manual_seed(0)
q, k, v = (torch.randn(1, L, L, 4, 32, device=dev).half() for _ in range(3))
bias = t64.pad_bias(torch.randn(1, 4, L, L, device=dev).half())
core = t64.core_h16()
for _ in range(3):
    core.triattn_fwd_h16(q, k, v, bias, 32**-0.5, False)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
core.triattn_fwd_h16(q, k, v, bias, 32**-0.5, False)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
