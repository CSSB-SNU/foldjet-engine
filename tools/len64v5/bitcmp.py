"""n64d (current source) vs an older source (env ALT_SRC) on the same inputs: bitwise equality of the output (and the gated output).  usage: python bitcmp.py DH L..."""
import os
import sys

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

dh = int(sys.argv[1])
new = t64.core_n64d()
old = t64.load_extension(name="triattn_h100_core_n64d_altbase_v1", sources=[os.environ["ALT_SRC"]], extra_cuda_cflags=t64._flags(), verbose=False)
for L in map(int, sys.argv[2:]):
    for N, B in ((L, 1), (37, 2), (5, 1)):
        torch.manual_seed(2)
        q, k, v = (torch.randn(B, N, L, 4, dh, device="cuda").half() for _ in range(3))
        bias = t64.pad_bias((torch.randn(B, 4, L, L, device="cuda") * 2).half())
        g = torch.randn(B, N, L, 4, dh, device="cuda").bfloat16()
        ok = []
        for kw in ({}, {"gate": g}):
            a = new.triattn_fwd_n64(q, k, v, bias, dh**-0.5, True, **kw)
            b = old.triattn_fwd_n64(q, k, v, bias, dh**-0.5, True, **kw)
            ok += [torch.equal(x, y) for x, y in zip(a[:1] + a[3:], b[:1] + b[3:], strict=False)] + [torch.equal(a[1], b[1])]
        print(f"bitcmp dh={dh} L={L} N={N} B={B}: {'IDENTICAL' if all(ok) else 'DIFFER ' + str(ok)}")
