"""Load a released LigandMPNN checkpoint (``ligandmpnn_v_32_{005,010,020,030}_{25,16}.pt``) into :class:`LigandMPNN`.

The checkpoint holds ``model_state_dict`` (the original's ``ProteinMPNN(model_type="ligand_mpnn")``), ``num_edges`` (32) and
``atom_context_num`` (25 or 16); use :func:`ligand_config_from_checkpoint` for the matching config.
"""

from __future__ import annotations

import torch

from foldjet_engine.modules.mpnn.dauparas import convert_dauparas_state_dict
from foldjet_engine.modules.mpnn.ligand import LigandMPNN, LigandMPNNConfig


def ligand_config_from_checkpoint(checkpoint: dict, **overrides) -> LigandMPNNConfig:
    return LigandMPNNConfig(
        k_neighbors=int(checkpoint["num_edges"]), neighbor_scale=30, atom_context_num=int(checkpoint["atom_context_num"]), **overrides
    )


def convert_ligand_state_dict(source: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The released parameter names and layouts as :class:`LigandMPNN`'s (the shared encoder / decoder / features through
    :func:`convert_dauparas_state_dict`)."""
    out = convert_dauparas_state_dict(source)

    def copy(ours: str, theirs: str, *, bias: bool = True) -> None:
        out[f"{ours}.weight"] = source[f"{theirs}.weight"]
        if bias:
            out[f"{ours}.bias"] = source[f"{theirs}.bias"]

    copy("ligand_features.type_projection", "features.type_linear")
    copy("ligand_features.node_projection", "features.node_project_down")
    copy("ligand_features.node_norm", "features.norm_nodes")
    copy("ligand_features.atom_projection", "features.y_nodes", bias=False)
    copy("ligand_features.pair_projection", "features.y_edges", bias=False)
    copy("ligand_features.pair_norm", "features.norm_y_edges")
    copy("ligand_features.atom_norm", "features.norm_y_nodes")
    copy("context_node_projection", "W_v")
    copy("context_input_projection", "W_c")
    copy("atom_node_projection", "W_nodes_y")
    copy("atom_pair_projection", "W_edges_y")
    copy("context_output_projection", "V_C", bias=False)
    copy("context_output_norm", "V_C_norm")
    for stack, theirs_stack in (("atom_layers", "y_context_encoder_layers"), ("context_layers", "context_encoder_layers")):
        index = 0
        while f"{theirs_stack}.{index}.W1.weight" in source:
            ours, theirs = f"{stack}.{index}", f"{theirs_stack}.{index}"
            copy(f"{ours}.node_message.input_projection", f"{theirs}.W1")
            copy(f"{ours}.node_message.hidden_projection", f"{theirs}.W2")
            copy(f"{ours}.node_message.output_projection", f"{theirs}.W3")
            copy(f"{ours}.node_message.norm", f"{theirs}.norm1")
            copy(f"{ours}.node_transition.expand_projection", f"{theirs}.dense.W_in")
            copy(f"{ours}.node_transition.output_projection", f"{theirs}.dense.W_out")
            copy(f"{ours}.node_transition.norm", f"{theirs}.norm2")
            index += 1
    return out


def load_ligand_state_dict(model: LigandMPNN, source: dict[str, torch.Tensor]) -> None:
    """Strict load of a released ``model_state_dict`` (every parameter of the original is used; nothing is left over)."""
    converted = convert_ligand_state_dict(source)
    used = {k for k in source if not k.startswith("features.embeddings")}
    model.load_state_dict(converted, strict=True)
    if len(converted) < len(used):
        raise ValueError("the checkpoint has parameters this loader does not map")
