"""Share of the LigandMPNN training step spent in the ligand context: graph time of the step with and without ``ligand_context``.

usage: python ligand_ctx_share.py L [variant, "_" for spaces]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from ligand_bench import build, graph_time, synthetic  # noqa: E402

L = int(sys.argv[1])
variant = (sys.argv[2] if len(sys.argv) > 2 else "ours_triton_bf16").replace("_", " ")
ck = torch.load(os.path.join(os.environ["FOLDJET_LIGAND_PARAMS"], "ligandmpnn_v_32_010_25.pt"), map_location="cpu", weights_only=False)
fd = synthetic(L, 25)
for mode in ("eval", "train"):
    torch.manual_seed(0)
    m, step = build(variant, ck, fd, mode == "train")
    full = graph_time(step)[0]
    original = m.ligand_context
    m.ligand_context = lambda encoder_nodes, backbone, residue_mask, ligand: encoder_nodes + 0.0 * backbone.sum()
    torch.manual_seed(0)
    without = graph_time(step)[0]
    m.ligand_context = original
    print(f"RESULT {mode} L={L} {variant}: step {full:.3f} ms, without ligand context {without:.3f} ms, context {full - without:.3f} ms", flush=True)
