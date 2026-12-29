"""n64d vs the base core at large N (dynamic schedule + skipped-slot path): same inputs, B=1, N=L; prints max/rms difference.  usage: python dyn_check.py DH L..."""
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

dh = int(sys.argv[1])
new, old = t64.core_n64d(), t64.core_h16()
for L in map(int, sys.argv[2:]):
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, L, L, 4, dh, device="cuda").half() for _ in range(3))
    bias = (torch.randn(1, 4, L, L, device="cuda") * 2).half()
    a = new.triattn_fwd_n64(q, k, v, t64.pad_bias(bias), dh**-0.5, False)[0].float()
    b = old.triattn_fwd_h16(q, k, v, t64.pad_bias(bias), dh**-0.5, False)[0].float()
    print(f"dyn L={L} N={L}: maxdiff {(a - b).abs().max().item():.3e} rms {(a - b).pow(2).mean().sqrt().item():.3e} ref rms {b.pow(2).mean().sqrt().item():.3e}")
