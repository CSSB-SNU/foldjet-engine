"""bwd (kv, q) variants of the t64 backward (defs groups): bit-equality vs the first and interleaved timing.  usage: python bwd_var.py "A" "B" -- S..."""
import sys, torch
from kern import bench
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
dev, H, D = "cuda", 4, 32
i = sys.argv.index("--")
variants = sys.argv[1:i]
Ss = [int(a) for a in sys.argv[i + 1:]]
from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
exts = [hs._bwd() if v == "orig" else t64._bwd(tuple(x for x in v.split(",") if x and x != "none")) for v in variants]
core = t64._core_bf16()
for S in Ss:
    N = S
    g = torch.Generator(device=dev).manual_seed(S)
    mk = lambda: torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16()
    q, k, v, do = mk(), mk(), mk(), mk()
    sb = t64.pad_bias(torch.randn(1, H, S, S, device=dev, generator=g).bfloat16())
    o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
    delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    def kv(e): return e.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5)
    def qq(e):
        db = torch.zeros(1, H, S, S, device=dev)
        return e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, db, None), db
    rk, rq = kv(exts[0]), qq(exts[0])
    eqk = [all(torch.equal(a, b) for a, b in zip(rk, kv(e))) for e in exts]
    eqq = [all(torch.equal(a, b) for a, b in zip(rq, qq(e))) for e in exts]
    dbz = torch.zeros(1, H, S, S, device=dev)
    tk = [[] for _ in exts]; tq = [[] for _ in exts]
    for _ in range(3):
        for j, e in enumerate(exts):
            tk[j].append(bench(lambda: kv(e), rounds=3))
            tq[j].append(bench(lambda: e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, dbz, None), rounds=3))
    print(f"S={S} kv: " + " | ".join(f"{variants[j]}: {min(tk[j]):.1f} ({min(tk[j])/min(tk[0]):.3f}) eq={eqk[j]}" for j in range(len(exts))), flush=True)
    print(f"S={S} q : " + " | ".join(f"{variants[j]}: {min(tq[j]):.1f} ({min(tq[j])/min(tq[0]):.3f}) eq={eqq[j]}" for j in range(len(exts))), flush=True)
