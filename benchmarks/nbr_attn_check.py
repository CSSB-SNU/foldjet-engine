"""Accuracy (against an fp64 reference of the same inputs) and speed of the neighbour-attention kernels: Triton vs CUDA (and an optional
second CUDA source, e.g. the previous version, built as its own extension).
  python benchmarks/nbr_attn_check.py [--atoms 32768] [--pair {bf16,fp32}] [--wdtype {bf16,fp32}] [--nbr {rand,knn}] [--base path/to/old.cu]
--nbr knn: neighbours are the 32 nearest atoms of a chain-like point cloud (what the refine model feeds; adjacent atoms share neighbours),
--nbr rand: random indices within +-200 of the atom (the old synthetic benchmark; almost no reuse between neighbouring atoms)."""
import argparse
from pathlib import Path

import torch

from foldjet_engine.kernels.neighbor_attention.cuda import neighbor_attention_cuda
from foldjet_engine.kernels.neighbor_attention.triton import neighbor_attention_fwd

p = argparse.ArgumentParser()
p.add_argument("--atoms", type=int, default=32768)
p.add_argument("--pair", default="bf16")
p.add_argument("--wdtype", default="bf16")
p.add_argument("--nbr", default="knn")
p.add_argument("--base", default="")
p.add_argument("--no-triton", action="store_true")
args = p.parse_args()
torch.manual_seed(0)
dev = "cuda"
N, K, H, HD, DP, PV = args.atoms, 32, 8, 256, 64, 128
rows = N
pd = torch.bfloat16 if args.pair == "bf16" else torch.float32
wd = torch.bfloat16 if args.wdtype == "bf16" else torch.float32
q, k, v = (torch.randn(rows, HD, device=dev).bfloat16() for _ in range(3))
if args.nbr == "rand":
    # neighbours: mostly close in index (like atoms of one chain), some padding
    base = torch.arange(N, device=dev)[:, None]
    nbr = (base + torch.randint(-200, 200, (N, K), device=dev)).clamp(0, rows - 1).contiguous()
    valid = torch.rand(N, K, device=dev) > 0.15
else:
    x = (torch.randn(N, 3, device=dev) * 1.5).cumsum(0).contiguous()  # chain-like cloud
    am = torch.rand(N, device=dev) > 0.05
    nbr = torch.cat([torch.cdist(x[i:i + 2048], x).masked_fill(~am[None], float("inf")).topk(K, largest=False).indices
                     for i in range(0, N, 2048)]).contiguous()
    valid = am[nbr].contiguous()
valid[:7] = False  # atoms without a valid neighbour
pair = torch.randn(N, K, DP, device=dev).to(pd)
wb = (torch.randn(H, DP, device=dev) * 0.3).to(wd)
wv = (torch.randn(PV, DP, device=dev) * 0.3).to(wd)
span = (nbr - torch.arange(N, device=dev)[:, None]).abs().float()
print(f"neighbours: {args.nbr}; mean |index offset| {span.mean().item():.1f}, distinct rows per 8 consecutive atoms "
      f"{sum(torch.unique(nbr[i:i + 8]).numel() for i in range(1000, 1400, 8)) / 50:.1f} of 256")


def ref64():
    f = torch.float64
    kg, vg = k.to(f)[nbr].view(N, K, H, HD // H), v.to(f)[nbr].view(N, K, H, HD // H)
    lg = torch.einsum("nhd,nkhd->nkh", q.to(f).view(N, H, HD // H), kg) * (HD // H) ** -0.5 + pair.to(f) @ wb.to(f).T
    lg = lg.masked_fill(~valid[..., None], float("-inf"))
    a = torch.softmax(lg, 1).nan_to_num(0.0)
    o = torch.einsum("nkh,nkhd->nhd", a, vg).reshape(N, HD)
    pv = (pair.to(f) @ wv.to(f).T).view(N, K, H, PV // H)
    op = torch.einsum("nkh,nkhc->nhc", a, pv).reshape(N, PV)
    return o, op


ro, rop = ref64()
fns = {"cuda": lambda: neighbor_attention_cuda(q, k, v, nbr, valid, pair, wb, wv)}
if not args.no_triton:
    fns["triton"] = lambda: neighbor_attention_fwd(q, k, v, nbr, valid, pair, wb, wv)
if args.base:
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    ma, mi = torch.cuda.get_device_capability()
    ext = load_extension(name=f"nbr_attn_base_sm{ma}{mi}", sources=[str(Path(args.base))],
                         extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", "--use_fast_math", *gencodes(f"{ma}{mi}")],
                         extra_cflags=["-O3", "-std=c++17"], verbose=False)
    fns["base"] = lambda: tuple(ext.neighbor_attention(q, k, v, nbr, valid, pair, wb, wv, (HD // H) ** -0.5))
outs = {n: f() for n, f in fns.items()}
for name, (o, op) in outs.items():
    for what, x_, r in (("o", o, ro), ("op", op, rop)):
        e = (x_.double() - r)
        print(f"{name:7s} {what:2s} rms err {e.pow(2).mean().sqrt().item():.3e}  max err {e.abs().max().item():.3e}  (ref rms {r.pow(2).mean().sqrt().item():.3f})  nan {torch.isnan(x_).any().item()}")
for other in ("triton", "base"):
    if other in outs:
        d = (outs["cuda"][0].float() - outs[other][0].float()).abs().max().item(), (outs["cuda"][1].float() - outs[other][1].float()).abs().max().item()
        print(f"cuda vs {other} max |diff|: o {d[0]:.3e} op {d[1]:.3e}")
print(f"atoms without valid neighbour: cuda o==0 {bool((outs['cuda'][0][:7] == 0).all())} op==0 {bool((outs['cuda'][1][:7] == 0).all())}")


def bench(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n * 1000


print(f"atoms {N}: " + ", ".join(f"{n} {bench(f):.1f} us" for n, f in fns.items()))
