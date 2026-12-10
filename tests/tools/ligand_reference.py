"""Dump the ORIGINAL LigandMPNN's featurization and teacher-forced score of one PDB (released weights) for parity checks.

usage: python ligand_reference.py PDB CHECKPOINT OUT.pt [seed] [use_sequence=1]
Needs FOLDJET_UPSTREAM_LIGAND (a checkout of dauparas/LigandMPNN) and prody on the path.
"""

import os
import sys

import torch

UP = os.environ["FOLDJET_UPSTREAM_LIGAND"]
sys.path.insert(0, UP)
from data_utils import featurize, parse_PDB  # noqa: E402
from model_utils import ProteinMPNN  # noqa: E402


def load_original(checkpoint_path: str, device: str = "cuda"):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ProteinMPNN(
        node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
        k_neighbors=ck["num_edges"], device=device, atom_context_num=ck["atom_context_num"], model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=False,
    )
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), ck


def make_features(pdb: str, atom_context_num: int, device: str = "cuda", seed: int = 0):
    protein_dict, *_ = parse_PDB(pdb, device=device, parse_all_atoms=False)
    protein_dict["chain_mask"] = torch.ones_like(protein_dict["mask"], dtype=torch.int32)
    fd = featurize(protein_dict, cutoff_for_score=8.0, use_atom_context=True, number_of_ligand_atoms=atom_context_num,
                   model_type="ligand_mpnn")
    fd["batch_size"] = 1
    fd["symmetry_residues"] = [[]]
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    fd["randn"] = torch.randn([1, fd["mask"].shape[1]], device=device, generator=g)
    return fd


if __name__ == "__main__":
    pdb, ckpt, out = sys.argv[1:4]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    use_sequence = bool(int(sys.argv[5])) if len(sys.argv) > 5 else True
    model, ck = load_original(ckpt)
    fd = make_features(pdb, ck["atom_context_num"], seed=seed)
    with torch.no_grad():
        res = model.score(fd, use_sequence=use_sequence)
    print({k: (tuple(v.shape), v.dtype) for k, v in fd.items() if torch.is_tensor(v)})
    print("ligand atoms per residue (valid): min/max", fd["Y_m"].sum(-1).min().item(), fd["Y_m"].sum(-1).max().item())
    torch.save({"features": {k: v.cpu() if torch.is_tensor(v) else v for k, v in fd.items()},
                "logits": res["logits"].cpu(), "log_probs": res["log_probs"].cpu(), "decoding_order": res["decoding_order"].cpu()}, out)
    print("saved", out, res["log_probs"].shape)
