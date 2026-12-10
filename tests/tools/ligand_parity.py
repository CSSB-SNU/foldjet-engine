"""LigandMPNN parity: ours (pytorch / triton) against the ORIGINAL (fp32 and fp64) on the original's own featurization.

usage: python ligand_parity.py PDB CHECKPOINT [backends=pytorch,triton]   (needs FOLDJET_UPSTREAM_LIGAND, prody)
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from ligand_reference import load_original, make_features  # noqa: E402

from foldjet_engine.modules.mpnn.ligand import LigandMPNN  # noqa: E402
from foldjet_engine.modules.mpnn import share_ligand_context  # noqa: E402
from foldjet_engine.modules.mpnn.ligand_dauparas import ligand_config_from_checkpoint, load_ligand_state_dict  # noqa: E402


def ours_inputs(fd, order, dtype):
    dev = fd["X"].device
    L = fd["X"].shape[1]
    return dict(
        backbone=fd["X"].to(dtype), sequence=fd["S"].long(), residue_mask=fd["mask"].bool(), residue_index=fd["R_idx"].long(),
        chain_index=fd["chain_labels"].long(), decoding_order=order.long(),
        patch_index=torch.arange(L, device=dev)[None].contiguous(),
        ligand_coordinates=fd["Y"].to(dtype), ligand_types=fd["Y_t"].long(), ligand_mask=fd["Y_m"].to(dtype),
    )


def run(pdb, ckpt, backends=("pytorch", "triton"), seed=0, dev="cuda"):
    model0, ck = load_original(ckpt, dev)
    fd = make_features(pdb, ck["atom_context_num"], dev, seed)
    with torch.no_grad():
        ref32 = model0.score(fd, use_sequence=True)
    order = ref32["decoding_order"]
    # fp64 original
    torch.set_default_dtype(torch.float64)
    model64, _ = load_original(ckpt, dev)
    model64 = model64.double()
    fd64 = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in fd.items()}
    # the original hard-codes `.float()` on its one-hot inputs: make it promote to fp64 for this reference run only
    float_orig = torch.Tensor.float
    torch.Tensor.float = lambda self: self.double()
    try:
        with torch.no_grad():
            ref64 = model64.score(fd64, use_sequence=True)
    finally:
        torch.Tensor.float = float_orig
    torch.set_default_dtype(torch.float32)
    lg64, lp64 = ref64["logits"], ref64["log_probs"]
    assert torch.equal(ref64["decoding_order"], order), "decoding order differs between fp32 and fp64 runs"

    def err(a, b):
        d = (a.double() - b.double()).abs()
        return f"mean {d.mean().item():.2e} max {d.max().item():.2e}"

    print(f"{os.path.basename(pdb)} L={fd['S'].shape[1]} M={ck['atom_context_num']} ligand atoms/res max {int(fd['Y_m'].sum(-1).max())}")
    print(f"  original fp32 vs original fp64:  dlogp {err(ref32['log_probs'], lp64)} | dlogit {err(ref32['logits'], lg64)}")
    results = {}
    for backend in backends:
        for label, dtype, autocast, eps in (
            ("fp64 eps", torch.float64, False, 1e-6), ("fp64", torch.float64, False, 0.0), ("fp32", torch.float32, False, 0.0),
            ("bf16", torch.float32, True, 0.0),
        ):
            if backend == "triton" and label != "bf16":
                continue
            cfg = ligand_config_from_checkpoint(ck, dropout=0.0, distance_epsilon=eps)
            model = LigandMPNN(cfg, backend=backend)
            load_ligand_state_dict(model, ck["model_state_dict"])
            model = model.to(dev, dtype).eval()
            inputs = ours_inputs(fd, order, dtype)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                lp = model(**inputs, return_log_prob=True)
            # the shared atom-atom stack, forced even where share_ligand_context would not return it
            share = share_ligand_context(inputs["ligand_coordinates"], inputs["ligand_types"], inputs["ligand_mask"], max_fraction=float("inf"))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                lp_shared = model(**inputs, **share, return_log_prob=True)
            for name, value in ((label, lp.detach()), (f"{label} shared", lp_shared)):
                results[(backend, name)] = value
                print(f"  ours {backend:7s} {name:15s}: vs orig fp64 dlogp {err(value, lp64)} | vs orig fp32 {err(value, ref32['log_probs'])}"
                      f" | argmax agree w/ fp64 {(value.argmax(-1) == lp64.argmax(-1)).float().mean().item():.4f}")
            print(f"  {'':23s} shared vs not shared: {err(lp_shared, lp)}")
    return results


if __name__ == "__main__":
    # usage: PDB[,PDB..] CHECKPOINT[,CHECKPOINT..] [backends]
    backends = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("pytorch", "triton")
    for pdb in sys.argv[1].split(","):
        for ckpt in sys.argv[2].split(","):
            print("==", ckpt)
            run(pdb, ckpt, backends)
            torch.cuda.empty_cache()
