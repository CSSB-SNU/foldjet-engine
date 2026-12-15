"""bwd (kv, q) new vs the base branch's kernels: bit-equality of dk, dv, dq, dbias over S, N (incl. N % 2 != 0) and interleaved timing.  usage: python bwd_ab.py [--noeq] S..."""
import sys, torch
from kern import bench
import abase
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
dev, H, D = "cuda", 4, 32
noeq = "--noeq" in sys.argv
new, old, core = t64._bwd(), abase.bwd(), t64._core_bf16()
def run(e, q, k, v, sb, do, lse, delta, S):
    dk, dv = e.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5)
    db = torch.zeros(1, H, S, S, device=dev)
    dq = e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, db, None)
    return dk, dv, dq, db
for S in [int(a) for a in sys.argv[1:] if a != "--noeq"]:
    for N in ((S - 3, 5, S) if not noeq else (S,)):
        g = torch.Generator(device=dev).manual_seed(S + N)
        mk = lambda: torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16()
        q, k, v, do = mk(), mk(), mk(), mk()
        bias = torch.randn(1, H, S, S, device=dev, generator=g).bfloat16() * 3
        bias[..., S - 5:] = float("-inf")
        sb = t64.pad_bias(bias)
        o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
        delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
        if not noeq:
            ra, rb = run(old, q, k, v, sb, do, lse, delta, S), run(new, q, k, v, sb, do, lse, delta, S)
            print(f"S={S} N={N} dk/dv/dq/dbias equal {[torch.equal(a, b) for a, b in zip(ra, rb)]}", flush=True)
    db = torch.zeros(1, H, S, S, device=dev)
    ts = {"old": [[], []], "new": [[], []]}
    for _ in range(3):
        for nm, e in (("old", old), ("new", new)):
            ts[nm][0].append(bench(lambda: e.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5), rounds=3))
            ts[nm][1].append(bench(lambda: e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, db, None), rounds=3))
    print(f"S={S} kv old {min(ts['old'][0]):.1f} new {min(ts['new'][0]):.1f} ({min(ts['new'][0])/min(ts['old'][0]):.3f}) | q old {min(ts['old'][1]):.1f} new {min(ts['new'][1]):.1f} ({min(ts['new'][1])/min(ts['old'][1]):.3f})", flush=True)
