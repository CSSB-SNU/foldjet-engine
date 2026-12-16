"""bwd_q time: static slab partition vs stream-K (TB_SK=1), interleaved.  usage: python q_sk.py S..."""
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
    t = {"0": [], "1": []}
    for _ in range(4):
        for m in ("0", "1"):
            os.environ["TB_SK"] = m
            t[m].append(bench(lambda: e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, db, None), rounds=3))
    print(f"S={S} static {min(t['0']):.1f} stream-K {min(t['1']):.1f} ratio {min(t['1'])/min(t['0']):.3f}", flush=True)
