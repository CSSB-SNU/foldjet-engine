"""per-task-group time of fwd / bwd_kv / bwd_q: t(N) at rows N = 256 / 512 / 1024 for each S (slope us per 128 rows = per row-pair-of-tasks, intercept = launch).
usage: python ntask.py S..."""
import sys, torch
from kern import bench, engines
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
dev, H, D = "cuda", 4, 32
for S in map(int, sys.argv[1:]):
    core, bw, odd = engines(S)
    res = {"fwd": [], "kv": [], "q": []}
    Ns = (264, 528, 1056)
    for N in Ns:
        torch.manual_seed(0)
        mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
        q, k, v, do = mk(), mk(), mk(), mk()
        bias = torch.randn(1, H, S, S, device=dev).bfloat16()
        sb = t64.pad_bias(bias) if odd else bias
        o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
        delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
        dbias = torch.zeros(1, H, S, S, device=dev)
        res["fwd"].append(bench(lambda: core.triattn_fwd(q, k, v, sb, D ** -0.5, True)))
        res["kv"].append(bench(lambda: bw.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5)))
        fq = (lambda: bw.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, dbias, None)) if odd else (lambda: hs.bwd_q(bw, q, k, v, sb, do, lse, delta, D ** -0.5, dbias))
        res["q"].append(bench(fq))
    for kname, t in res.items():
        sl = (t[2] - t[0]) / (Ns[2] - Ns[0]) * 128  # us per 128 rows
        ic = t[0] - sl * Ns[0] / 128
        print(f"S={S} {'odd ' if odd else 'even'} {kname:3s} t(N)={[round(x,1) for x in t]} slope/128rows {sl:6.2f} us  (per row per S^2: {sl/128/S**2*1e6:.3f} ps)  intercept {ic:6.1f}", flush=True)
