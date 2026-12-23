"""acc_trunk.py N:R ...: RFD4Trunk (cuda, inference, bf16 autocast, random init) at extent N / R real rows against an fp64 pytorch reference on the same
weights and inputs (valid rows only): rms and max abs error of s and z; and the cuda trunk at the old extent (the next 64-multiple) against the same reference."""
import copy
import sys

import torch

from foldjet_engine.modules.rfd4 import RFD4Trunk

dev = "cuda"
torch.manual_seed(0)
m = RFD4Trunk(backend="cuda").to(dev).eval()
for p in m.parameters():
    if p.dim() > 1 and p.requires_grad:
        torch.nn.init.normal_(p, std=0.05)
ref = copy.deepcopy(m).double().set_backend("pytorch").eval()


def inputs(N, R, base):
    s, z, c = base
    mask = torch.zeros(1, N, dtype=torch.bool, device=dev); mask[:, :R] = True
    return s[:, :N].clone(), z[:, :N, :N].clone(), c[:, :N].clone(), mask


def err(a, b, R):
    a, b = a[:, :R].double(), b[:, :R].double()
    d = (a - b)
    return d.pow(2).mean().sqrt().item(), d.abs().max().item(), b.pow(2).mean().sqrt().item()


g = torch.Generator(device=dev).manual_seed(1)
NMAX = 512
base = (torch.randn(1, NMAX, 768, device=dev, generator=g).bfloat16(), torch.randn(1, NMAX, NMAX, 384, device=dev, generator=g).bfloat16(), torch.randn(1, NMAX, 256, device=dev, generator=g).bfloat16())
for spec in sys.argv[1:]:
    N, R = map(int, spec.split(":"))
    old = -(-R // 64) * 64
    outs = {}
    for tag, n in (("new", N), ("old", old)):
        s, z, c, mask = inputs(n, R, base)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            outs[tag] = m(s, z, c, mask)
        if tag == "new":
            with torch.no_grad():
                so, zo = ref(s.double(), z.double(), c.double(), mask)
            rs = (so, zo)
    for tag in ("new", "old"):
        es = err(outs[tag][0], rs[0], R)
        ez = err(outs[tag][1][:, :, :R], rs[1][:, :, :R], R)
        print(f"ACC {spec} {tag:3s} extent {N if tag == 'new' else old}: s rms {es[0]:.3e} max {es[1]:.3e} (ref rms {es[2]:.2e}); z rms {ez[0]:.3e} max {ez[1]:.3e} (ref rms {ez[2]:.2e})", flush=True)
    d = err(outs["new"][0], outs["old"][0], R)
    print(f"ACC {spec} new-vs-old s rms {d[0]:.3e} max {d[1]:.3e}", flush=True)
