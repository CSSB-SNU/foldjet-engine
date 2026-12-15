"""per-kernel warm CUDA-graph time (us) of the training core: fwd (lse), bwd_kv, bwd_q at N = S rows.  usage: python kern.py S...
Odd 64-multiples run the t64 kernels, multiples of 128 the originals (as the dispatch)."""
import sys, time, torch
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs

def bench(fn, n=30, rounds=5):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    best = 1e9
    for _ in range(rounds):
        t = time.perf_counter()
        for _ in range(n): g.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / n * 1e6)
    return best

def engines(S):
    if t64.odd64(S): return t64._core_bf16(), t64._bwd(), True
    return hs._core(), hs._bwd(), False

if __name__ == "__main__":
    dev, H, D = "cuda", 4, 32
    for S in map(int, sys.argv[1:]):
        N = S
        torch.manual_seed(0)
        mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
        q, k, v, do = mk(), mk(), mk(), mk()
        bias = torch.randn(1, H, S, S, device=dev).bfloat16()
        sb = t64.pad_bias(bias) if t64.odd64(S) else bias
        core, bw, odd = engines(S)
        o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
        delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
        tf = bench(lambda: core.triattn_fwd(q, k, v, sb, D ** -0.5, True))
        tk = bench(lambda: bw.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5))
        dbias = torch.zeros(1, H, S, S, device=dev)
        if odd: fq = lambda: bw.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, dbias, None)
        else: fq = lambda: hs.bwd_q(bw, q, k, v, sb, do, lse, delta, D ** -0.5, dbias)
        tq = bench(fq)
        w = S ** 3 / 1e6
        print(f"S={S} {'odd ' if odd else 'even'} fwd {tf:7.1f} ({tf/w:.3f}/M) kv {tk:7.1f} ({tk/w:.3f}/M) q {tq:7.1f} ({tq/w:.3f}/M) sum {tf+tk+tq:7.1f}", flush=True)
