"""t64 kernels vs the originals at multiples of 128 (same inputs): is the t64 code itself slower?  usage: python even_cmp.py S..."""
import sys, torch
from kern import bench
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
dev, H, D = "cuda", 4, 32
for S in map(int, sys.argv[1:]):
    N = S
    torch.manual_seed(0)
    mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
    q, k, v, do, gt = mk(), mk(), mk(), mk(), mk()
    sb = torch.randn(1, H, S, S, device=dev).bfloat16()
    c0, c1 = hs._core(), t64._core_bf16(("T64_SKIPK=0", "T64_SKIPQ=0")) if False else t64._core_bf16()
    o, lse, _, _ = c0.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True)[:4]
    r1 = c1.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True)
    eq = torch.equal(o, r1[0]) and torch.equal(lse, r1[1])
    delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    b0, b1 = hs._bwd(), t64._bwd()
    tf = [bench(lambda c=c: c.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True), rounds=3) for c in (c0, c1) for _ in range(2)]
    tk = [bench(lambda b=b: b.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5), rounds=3) for b in (b0, b1) for _ in range(2)]
    db = torch.zeros(1, H, S, S, device=dev)
    tq = [bench(lambda: hs.bwd_q(b0, q, k, v, sb, do, lse, delta, D ** -0.5, db), rounds=3) for _ in range(2)] + [bench(lambda: b1.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, db, None), rounds=3) for _ in range(2)]
    print(f"S={S} fwd orig {min(tf[:2]):.1f} t64 {min(tf[2:]):.1f} eq={eq} | kv orig {min(tk[:2]):.1f} t64 {min(tk[2:]):.1f} | q orig {min(tq[:2]):.1f} t64(q8) {min(tq[2:]):.1f}", flush=True)
