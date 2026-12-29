"""hang isolation: python dbg.py DEFS(;-separated) S  -- one w64 launch, watchdog named hang, error vs fp64 if it returns"""
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

m = t64.core_w64(tuple(x for x in sys.argv[1].split(";") if x))
S = int(sys.argv[2]); B, H, dh = 1, 4, 32
torch.manual_seed(0)
q, k, v = (torch.randn(B, S, S, H, dh, device="cuda").half() for _ in range(3))
bias = (torch.randn(B, H, S, S, device="cuda") * 2).half(); sc = dh ** -0.5
o = m.triattn_fwd_w64(q, k, v, bias, sc, False, None, True, None, None, False, 2)[0]
torch.cuda.synchronize()
r = []
for n in range(S):
    s = torch.einsum("bqhd,bkhd->bhqk", q[:, n].double(), k[:, n].double()) * sc + bias.double() * sc
    r.append(torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), v[:, n].double()))
r = torch.stack(r, 1); d = o.double() - r
print(f"S={S} OK rms {d.pow(2).mean().sqrt().item()/r.pow(2).mean().sqrt().item():.2e} max {d.abs().max().item():.2e}")
