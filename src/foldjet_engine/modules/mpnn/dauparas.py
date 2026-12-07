"""Load a dauparas/ProteinMPNN (full-backbone, vanilla or soluble) state dict into :class:`ProteinMPNN`.

The released weights need ``ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30)``.
"""

from __future__ import annotations

import torch

from foldjet_engine.modules.mpnn.module import ProteinMPNN


def convert_dauparas_state_dict(source: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The released parameter names and layouts as this module's."""
    out: dict[str, torch.Tensor] = {}

    def copy(ours: str, theirs: str, *, bias: bool = True) -> None:
        out[f"{ours}.weight"] = source[f"{theirs}.weight"]
        if bias:
            out[f"{ours}.bias"] = source[f"{theirs}.bias"]

    # their one-hot Linear(66, 16) is our lookup table [bucket, channel] plus a bias
    out["backbone_features.relative_position.embedding.weight"] = source["features.embeddings.linear.weight"].T.contiguous()
    out["backbone_features.relative_position.bias"] = source["features.embeddings.linear.bias"]
    copy("backbone_features.edge_projection", "features.edge_embedding", bias=False)
    copy("backbone_features.edge_norm", "features.norm_edges")
    copy("edge_input_projection", "W_e")
    copy("sequence_embedding", "W_s", bias=False)
    copy("output_projection", "W_out")
    for stack, theirs_stack in (("encoder", "encoder_layers"), ("decoder", "decoder_layers")):
        index = 0
        while f"{theirs_stack}.{index}.W1.weight" in source:
            ours, theirs = f"{stack}.layers.{index}", f"{theirs_stack}.{index}"
            blocks = [("node_message", ("W1", "W2", "W3", "norm1"))]
            if stack == "encoder":
                blocks.append(("edge_message", ("W11", "W12", "W13", "norm3")))
            for block, (first, hidden, last, norm) in blocks:
                copy(f"{ours}.{block}.input_projection", f"{theirs}.{first}")
                copy(f"{ours}.{block}.hidden_projection", f"{theirs}.{hidden}")
                copy(f"{ours}.{block}.output_projection", f"{theirs}.{last}")
                copy(f"{ours}.{block}.norm", f"{theirs}.{norm}")
            copy(f"{ours}.node_transition.expand_projection", f"{theirs}.dense.W_in")
            copy(f"{ours}.node_transition.output_projection", f"{theirs}.dense.W_out")
            copy(f"{ours}.node_transition.norm", f"{theirs}.norm2")
            index += 1
    return out


def load_dauparas_state_dict(model: ProteinMPNN, source: dict[str, torch.Tensor]) -> None:
    """Strict load of a released ``model_state_dict``."""
    model.load_state_dict(convert_dauparas_state_dict(source), strict=True)
