"""bwd_q (row-split kernel) time per slab count P (TB_SLABS) at odd lengths.  usage: python q_slabs.py S..."""
import os, sys, torch
from kern import bench
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
dev, H, D = "cuda", 4, 32
e, core = t64._bwd(), t64._core_bf16()
for S in map(int, sys.argv[1:]):
    N = S
    g = torch.Generator(device=dev).manual_seed(S)
    mk = lambda: torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16()
    q, k, v, do = mk(), mk(), mk(), mk()
    sb = t64.pad_bias(torch.randn(1, H, S, S, device=dev, generator=g).bfloat16())
    o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
    delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    db = torch.zeros(1, H, S, S, device=dev)
    res = []
    for P in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16):
        os.environ["TB_SLABS"] = str(P)
        res.append((P, min(bench(lambda: e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, db, None), rounds=3) for _ in range(3))))
    print(f"S={S} " + " ".join(f"P{p}:{t:.1f}" for p, t in res), flush=True)
