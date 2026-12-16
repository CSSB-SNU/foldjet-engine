"""training forward core: old route (128-multiples: original h100_sm90 core; odd 64-multiples: base branch t64 core) vs native-64 core, same process:
rms / max error vs fp64 (N = 8 and 5 pair rows) and time (N = S).  usage: python fwd_native.py S..."""
import sys, torch
from kern import bench
import abase
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
dev, H, D = "cuda", 4, 32
nat = t64._core_native()
nat128 = t64._core_native(("N64_BN=128",))
nd = t64._core_n64d()
def ref64(q, k, v, bias):   # bias = sbias[..., :S] (bias / scale)
    s = (torch.einsum("bnqhd,bnkhd->bnhqk", q.double(), k.double()) + bias[:, None].double()) * D ** -0.5
    return torch.einsum("bnhqk,bnkhd->bnqhd", torch.softmax(s, -1), v.double())
def err(o, r): return ((o.double() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item(), (o.double() - r).abs().max().item()
for S in map(int, sys.argv[1:]):
    odd = t64.odd64(S) if False else (S % 128 != 0)
    old = abase.core() if odd else hs._core()
    g = torch.Generator(device=dev).manual_seed(S)
    def mk(N): return [torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16() for _ in range(3)]
    bias = torch.randn(1, H, S, S, device=dev, generator=g).bfloat16() * 3
    sbn = t64.pad_bias(bias); sbo = sbn if odd else bias
    row = []
    for N in (8, 5):
        q, k, v = mk(N)
        r = ref64(q, k, v, bias)
        eo = err(old.triattn_fwd(q, k, v, sbo, D ** -0.5, True)[0], r); en = err(nat.triattn_fwd(q, k, v, sbn, D ** -0.5, True)[0], r); e2 = err(nat128.triattn_fwd(q, k, v, sbn, D ** -0.5, True)[0], r); e3 = err(nd.triattn_fwd(q, k, v, sbn, D ** -0.5, True)[0], r)
        row.append(f"N={N} old rms {eo[0]:.2e} max {eo[1]:.2e} | native rms {en[0]:.2e} max {en[1]:.2e} | n128 rms {e2[0]:.2e} | n64d rms {e3[0]:.2e} max {e3[1]:.2e}")
    q, k, v = mk(S)
    fo = lambda: old.triattn_fwd(q, k, v, sbo, D ** -0.5, True)
    fn = lambda: nat.triattn_fwd(q, k, v, sbn, D ** -0.5, True)
    f2 = lambda: nat128.triattn_fwd(q, k, v, sbn, D ** -0.5, True)
    f3 = lambda: nd.triattn_fwd(q, k, v, sbn, D ** -0.5, True)
    to, tn, t2, t3 = [], [], [], []
    for _ in range(3):
        to.append(bench(fo, rounds=3)); tn.append(bench(fn, rounds=3)); t2.append(bench(f2, rounds=3)); t3.append(bench(f3, rounds=3))
    print(f"S={S} fwd old {min(to):.1f} native {min(tn):.1f} ({min(tn)/min(to):.3f}) n128 {min(t2):.1f} ({min(t2)/min(to):.3f}) n64d {min(t3):.1f} ({min(t3)/min(to):.3f}) || " + " || ".join(row), flush=True)
