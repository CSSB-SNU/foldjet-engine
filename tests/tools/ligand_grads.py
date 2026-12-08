"""Gradient accuracy of LigandMPNN training: parameter-gradient relative errors of the bf16 backends against the fp64 PyTorch backend.

usage: python ligand_grads.py [L=128] [M=25]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu"))
from test_mpnn_ligand import _gradients, _inputs, _random_model  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 128
M = int(sys.argv[2]) if len(sys.argv) > 2 else 25
ref_model = _random_model("pytorch", M).train()
inputs = _inputs(ref_model, L)
ref_model = ref_model.double()
ref = _gradients(ref_model, {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inputs.items()}, False)
errs = {}
for backend in ("pytorch", "triton"):
    g = _gradients(_random_model(backend, M).train(), inputs, True)
    errs[backend] = {n: ((g[n] - ref[n]).norm() / ref[n].norm().clamp_min(1e-12)).item() for n in ref}
groups = {
    "ligand context (features, atom/context layers, W_v/W_c/V_C)": lambda n: n.startswith(("ligand_features", "context_", "atom_")),
    "backbone features + encoder": lambda n: n.startswith(("backbone_features", "encoder", "edge_input")),
    "decoder + embedding + output": lambda n: n.startswith(("decoder", "sequence_embedding", "output_projection")),
}
print(f"L={L} M={M}: relative L2 error of parameter gradients vs fp64 PyTorch (median / max over tensors)")
for label, sel in groups.items():
    for backend in ("pytorch", "triton"):
        v = sorted(e for n, e in errs[backend].items() if sel(n))
        print(f"  {label:62s} {backend:8s} n={len(v):3d} median {v[len(v) // 2]:.2e} max {v[-1]:.2e}")
