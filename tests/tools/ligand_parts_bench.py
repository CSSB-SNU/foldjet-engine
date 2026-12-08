"""CUDA-graph time (forward and forward + backward) of the three ligand kernels' autograd Functions at real shapes (B=1).

usage: python ligand_parts_bench.py L [M=25]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from ligand_bench import graph_time  # noqa: E402

from foldjet_engine.modules.mpnn import ligand as lg  # noqa: E402

L = int(sys.argv[1])
M = int(sys.argv[2]) if len(sys.argv) > 2 else 25
dev = "cuda"
g = torch.Generator(device=dev)
g.manual_seed(0)


def rnd(*shape, scale=0.5, grad=False):
    return (scale * torch.randn(*shape, device=dev, generator=g)).requires_grad_(grad)


backbone, coords = rnd(1, L, 4, 3, scale=4.0), rnd(1, L, M, 3, scale=5.0)
types = torch.randint(1, 119, (1, L, M), device=dev, generator=g)
mask = (torch.rand(1, L, M, device=dev, generator=g) < 0.8).float()
mask[..., 0] = 1.0
cases = {}


def pair_case():
    p = [rnd(128, 16, scale=0.1, grad=True), rnd(128, grad=True), rnd(128, grad=True), rnd(128, 128, scale=0.1, grad=True), rnd(128, grad=True)]
    return lambda: lg._LigandPairFeatures.apply(coords, *p, 1e-5), p


def node_case():
    p = [rnd(120, 64, grad=True), rnd(128, 148, scale=0.1, grad=True), rnd(128, grad=True), rnd(128, grad=True), rnd(128, grad=True),
         rnd(128, 128, scale=0.1, grad=True), rnd(128, grad=True)]
    return lambda: lg._LigandNodeFeatures.apply(backbone, coords, types, *p, 1e-5), p


def message_case(context: bool):
    groups, rows = (L, M) if context else (L * M, M)
    x1 = rnd(groups, rows, 128, grad=True)
    x2 = rnd(groups, rows, 128, grad=True) if context else None
    base, emask = rnd(groups, 128, grad=True), (torch.rand(groups, rows, device=dev, generator=g) < 0.8).float()
    emask[:, 0] = 1.0
    p = [rnd(128, 384 if context else 256, scale=0.05, grad=True), rnd(128, 128, scale=0.05, grad=True), rnd(128, grad=True)]
    tensors = [t for t in (x1, x2, base, *p) if t is not None]
    return lambda: lg._LigandMessageReduce.apply(x1, x2, base, emask, *p, 30.0), tensors


for name, (fn, tensors) in {
    "message atom (pair edges)": message_case(False),
    "message context": message_case(True),
    "pair features": pair_case(),
    "node features": node_case(),
}.items():
    def fwd():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return fn()

    def both():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fn()
        out.float().sum().backward()

    f_ms, f_mem = graph_time(fwd)
    b_ms, b_mem = graph_time(both)
    for t in tensors:
        t.grad = None
    print(f"RESULT L={L} M={M} {name:28s} fwd {f_ms:8.3f} ms   fwd+bwd {b_ms:8.3f} ms   bwd {b_ms - f_ms:8.3f} ms   peak {b_mem:5.2f} GiB", flush=True)
