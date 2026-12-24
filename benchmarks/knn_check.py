"""knn.cu check: neighbour sets and timing against the previous one-thread-per-atom kernel (knn_v1.cu)."""
import sys, time
from pathlib import Path
import torch
from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension
from foldjet_engine.kernels.atom_graph.cuda import knn as knn_new

ensure_cuda_home()
ma, mi = torch.cuda.get_device_capability()
old = load_extension(name=f"atom_knn_old_sm{ma}{mi}", sources=[sys.argv[1]],
                     extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(f"{ma}{mi}")], extra_cflags=["-O3", "-std=c++17"], verbose=False)

def make(B, P, M=8, frac_pad=0.1, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    step = torch.randn(B, P, 3, device="cuda", generator=g) * 1.5
    x = step.cumsum(1).contiguous()                     # chain-like cloud
    am = torch.rand(B, P, device="cuda", generator=g) > frac_pad
    j = torch.arange(P, device="cuda")
    bonded = torch.full((B, P, M), -1, dtype=torch.long, device="cuda")
    for m, off in enumerate([-2, -1, 1, 2]):
        t = j + off
        bonded[:, :, m] = torch.where((t >= 0) & (t < P), t, torch.full_like(t, -1))
    return x, am.contiguous(), bonded.contiguous()

def canon(idx, valid):
    key = torch.where(valid, idx, torch.full_like(idx, 1 << 40))
    return key.sort(-1).values

for B, P, K in [(1, 300, 32), (4, 5000, 32), (8, 4096, 32), (2, 20000, 32), (1, 129, 16)]:
    x, am, bonded = make(B, P)
    i0, v0 = old.knn(x, am, bonded, K)
    i1, v1 = knn_new(x, am, bonded, K)
    same = torch.equal(canon(i0, v0), canon(i1, v1)) and torch.equal(v0, v1)
    # tie-tolerant fallback: compare distances of neighbour sets
    def dists(i, v):
        d = (torch.gather(x, 1, i.flatten(1).unsqueeze(-1).expand(-1, -1, 3)).view(B, P, K, 3) - x.unsqueeze(2)).pow(2).sum(-1)
        return torch.where(v, d, torch.full_like(d, 1e30)).sort(-1).values
    dd = (dists(i0, v0) - dists(i1, v1)).abs().max().item()
    for f in (lambda: old.knn(x, am, bonded, K), lambda: knn_new(x, am, bonded, K)):
        f(); torch.cuda.synchronize()
    def tm(f):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(10): f()
        torch.cuda.synchronize(); return (time.perf_counter() - t) / 10 * 1e3
    print(f"B{B} P{P} K{K}: sets_equal={same} max|d-d'|={dd:.3g}  old {tm(lambda: old.knn(x, am, bonded, K)):.3f} ms  new {tm(lambda: knn_new(x, am, bonded, K)):.3f} ms", flush=True)
