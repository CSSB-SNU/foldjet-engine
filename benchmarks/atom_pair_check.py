"""atom pair-feature kernel check: CUDA (pair.cu) and Triton against an fp64 torch reference, plus timing.
   python benchmarks/atom_pair_check.py [--atoms 32768] [--batch 2]"""
import argparse
import time

import torch

from foldjet_engine.kernels.atom_graph.cuda import atom_pair_features_cuda, knn, pair_supported
from foldjet_engine.kernels.atom_graph.triton import atom_pair_features_fwd

ap = argparse.ArgumentParser()
ap.add_argument("--atoms", type=int, default=32768)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--clip", type=int, default=32)
args = ap.parse_args()
dev = "cuda"
B, P, K, DP, M, E, CLIP = args.batch, args.atoms // args.batch, 32, 64, 4, 8, args.clip
g = torch.Generator(device=dev).manual_seed(0)
x = (torch.randn(B, P, 3, device=dev, generator=g) * 1.5).cumsum(1).contiguous()
x_in = (x + 0.3 * torch.randn(B, P, 3, device=dev, generator=g)).contiguous()
ref = (torch.randn(B, P, 3, device=dev, generator=g) * 2).contiguous()
obs = torch.rand(B, P, device=dev, generator=g) > 0.2
ref_ok = torch.rand(B, P, device=dev, generator=g) > 0.2
j = torch.arange(P, device=dev)
res = (j // 8).expand(B, P).contiguous()                 # 8 atoms per residue
chain = (j // 2048).expand(B, P).contiguous()
seq = (j // 8 + 5 * (j // 2048)).expand(B, P).contiguous()
bonded = torch.full((B, P, M), -1, dtype=torch.long, device=dev)
for m, off in enumerate([-2, -1, 1, 2]):
    t = j + off
    bonded[:, :, m] = torch.where((t >= 0) & (t < P), t, torch.full_like(t, -1))
excl = torch.full((B, P, E), -1, dtype=torch.long, device=dev)
exsep = torch.zeros((B, P, E), dtype=torch.long, device=dev)
for m, (off, c) in enumerate([(-3, 3), (-2, 2), (-1, 1), (1, 1), (2, 2), (3, 3)]):
    t = j + off
    excl[:, :, m] = torch.where((t >= 0) & (t < P), t, torch.full_like(t, -1))
    exsep[:, :, m] = c
amask = torch.ones(B, P, dtype=torch.bool, device=dev)
nbr, _ = knn(x, amask, bonded, K)


def lin(o, i):
    return torch.randn(o, i, device=dev, generator=g) / i ** 0.5


weights = (lin(DP, 73), 0.1 * torch.randn(DP, device=dev, generator=g), lin(DP, DP), 0.1 * torch.randn(DP, device=dev, generator=g), lin(DP, 33),
           0.1 * torch.randn(DP, device=dev, generator=g), 0.3 * torch.randn(2 * CLIP + 2, DP, device=dev, generator=g),
           0.3 * torch.randn(5, DP, device=dev, generator=g), 1 + 0.1 * torch.randn(DP, device=dev, generator=g), 0.1 * torch.randn(DP, device=dev, generator=g))
call = (x, x_in, obs, res, chain, seq, ref, ref_ok, bonded, excl, exsep, nbr, weights)
print("pair_supported:", pair_supported(x, nbr, bonded, excl, exsep, res, chain, seq, weights))


def reference(dt=torch.float64):
    w = [t.to(dt) for t in weights]
    xx, xi, rf = x.to(dt), x_in.to(dt), ref.to(dt)
    base = torch.arange(B, device=dev)[:, None, None] * P
    oth = (nbr + base).reshape(-1)
    take = lambda v: v.reshape(B * P, *v.shape[2:])[oth].view(B, P, K, *v.shape[2:])  # noqa: E731
    dv = take(xx) - xx[:, :, None]
    d_now = dv.norm(dim=-1)
    both = (obs[..., None] & take(obs)).to(dt)
    d_in = (take(xi) - xi[:, :, None]).norm(dim=-1)
    bnd = ((nbr[..., None] == bonded[:, :, None]).any(-1)).to(dt)
    sr = res[..., None] == take(res)
    sc = chain[..., None] == take(chain)
    d_ref = (take(rf) - rf[:, :, None]).norm(dim=-1)
    known = (sr & ref_ok[..., None] & take(ref_ok)).to(dt)

    def rbf(d):
        c = torch.cat([0.8 + torch.arange(24, device=dev, dtype=dt) * (4.2 / 23), 5.0 + torch.arange(8, device=dev, dtype=dt) * (15.0 / 7)])
        wd = torch.cat([torch.full((24,), 0.18, device=dev, dtype=dt), torch.full((8,), 2.0, device=dev, dtype=dt)])
        return torch.exp(-(((d[..., None] - c) / wd) ** 2))

    feats = torch.cat([rbf(d_now), rbf(d_in) * both[..., None], (dv / 4).clamp(-3, 3), both[..., None], bnd[..., None], sr.to(dt)[..., None],
                       sc.to(dt)[..., None], (d_now / 10).clamp(max=3)[..., None], ((d_in / 10).clamp(max=3) * both)[..., None]], -1)
    h = torch.nn.functional.silu(feats @ w[0].T + w[1])
    pair = h @ w[2].T + w[3]
    off = (take(seq) - seq[..., None]).clamp(-CLIP, CLIP) + CLIP
    off = torch.where(sc, off, torch.full_like(off, 2 * CLIP + 1))
    pair = pair + w[6][off]
    sep = (torch.where(nbr[..., None] == excl[:, :, None], exsep[:, :, None], torch.zeros_like(exsep[:, :, None]))).sum(-1)
    pair = pair + w[7][sep]
    pair = pair + torch.cat([rbf(d_ref) * known[..., None], known[..., None]], -1) @ w[4].T + w[5]
    return torch.nn.functional.layer_norm(pair, (DP,), w[8], w[9], 1e-5)


r64 = reference()
outs = {}
for name, fn in (("cuda", lambda: atom_pair_features_cuda(*call, clip=CLIP)), ("triton", lambda: atom_pair_features_fwd(*call, clip=CLIP))):
    o = fn()
    outs[name] = o
    err = (o.double() - r64).abs()
    print(f"{name:6s} rms {err.pow(2).mean().sqrt().item():.3e} max {err.max().item():.3e}  nan {int(torch.isnan(o.float()).any())}")
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    print(f"{name:6s} {(time.perf_counter() - t) / 20 * 1e6:8.1f} us")
d = (outs["cuda"].double() - outs["triton"].double()).abs()
print(f"cuda vs triton: rms {d.pow(2).mean().sqrt().item():.3e} max {d.max().item():.3e}")
