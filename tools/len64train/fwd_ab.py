"""fwd core: new vs base (same process): bit-equality (out, lse, gate u) over S, N; interleaved CUDA-graph timing.  usage: python fwd_ab.py [--noeq] S..."""
import sys, torch
from kern import bench
import abase
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
dev, H, D = "cuda", 4, 32
noeq = "--noeq" in sys.argv
new, old = t64._core_bf16(), abase.core()
for S in [int(a) for a in sys.argv[1:] if a != "--noeq"]:
    if not noeq:
        for N in (S, S - 3, 7, 64, 1):
            g = torch.Generator(device=dev).manual_seed(S + N)
            mk = lambda: torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16()
            q, k, v, gt = mk(), mk(), mk(), mk()
            bias = torch.randn(1, H, S, S, device=dev, generator=g).bfloat16() * 3
            bias[..., S - 5:] = float("-inf")
            sb = t64.pad_bias(bias)
            ra, rb = old.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True), new.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True)
            eq = [torch.equal(ra[i], rb[i]) for i in (0, 1, 3)]
            print(f"S={S} N={N} out/lse/u equal {eq}  flags {ra[2].tolist()} {rb[2].tolist()}", flush=True)
    N = S
    torch.manual_seed(0)
    mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
    q, k, v, gt = mk(), mk(), mk(), mk()
    sb = t64.pad_bias(torch.randn(1, H, S, S, device=dev).bfloat16())
    ts = {"old": [], "new": []}
    for _ in range(3):
        for nm, c in (("old", old), ("new", new)):
            ts[nm].append(bench(lambda: c.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True), rounds=3))
    print(f"S={S} fwd(lse+gate) old {min(ts['old']):.1f} new {min(ts['new']):.1f} us  ratio {min(ts['new'])/min(ts['old']):.3f}", flush=True)
