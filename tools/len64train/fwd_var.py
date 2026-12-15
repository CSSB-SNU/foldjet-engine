"""fwd core variants (defs strings, ';'-separated groups of ','-separated -D): bit-equality vs the first and interleaved timing.  usage: python fwd_var.py "A" "B" -- S..."""
import sys, torch
from kern import bench
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
dev, H, D = "cuda", 4, 32
i = sys.argv.index("--")
variants = sys.argv[1:i]
Ss = [int(a) for a in sys.argv[i + 1:]]
exts = []
for v in variants:
    defs = tuple(x for x in v.split(",") if x and x != "none")
    t64._skipdefs = (lambda: ())  # explicit defs only
    exts.append(t64._core_bf16(defs))
for S in Ss:
    N = S
    g = torch.Generator(device=dev).manual_seed(S)
    mk = lambda: torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16()
    q, k, v, gt = mk(), mk(), mk(), mk()
    sb = t64.pad_bias(torch.randn(1, H, S, S, device=dev, generator=g).bfloat16())
    ref = exts[0].triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True)
    eq = [all(torch.equal(ref[i2], e.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True)[i2]) for i2 in (0, 1, 3)) for e in exts]
    ts = [[] for _ in exts]
    for _ in range(3):
        for j, e in enumerate(exts):
            ts[j].append(bench(lambda: e.triattn_fwd(q, k, v, sb, D ** -0.5, True, gt, True), rounds=3))
    print(f"S={S} " + " | ".join(f"{variants[j]}: {min(ts[j]):.1f}us ({min(ts[j])/min(ts[0]):.3f}) eq={eq[j]}" for j in range(len(exts))), flush=True)
