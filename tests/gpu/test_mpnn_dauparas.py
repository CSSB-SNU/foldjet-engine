"""Parity with dauparas/ProteinMPNN under its released weights.

Needs a checkout of https://github.com/dauparas/ProteinMPNN named by ``FOLDJET_UPSTREAM_MPNN``; skipped without it.
"""

import os
import sys

import pytest
import torch

from foldjet_engine.modules.mpnn.dauparas import load_dauparas_state_dict
from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

ROOT = os.environ.get("FOLDJET_UPSTREAM_MPNN")
pytestmark = pytest.mark.skipif(ROOT is None or not torch.cuda.is_available(), reason="needs FOLDJET_UPSTREAM_MPNN and a GPU")


# tolerances: mean |log-prob difference| against the upstream fp32 forward
@pytest.mark.parametrize("backend,autocast,tolerance", [("pytorch", False, 1e-3), ("pytorch", True, 2e-2), ("triton", True, 2e-2)])
def test_released_weights_match_upstream(backend, autocast, tolerance):
    sys.path.insert(0, ROOT)
    import protein_mpnn_utils as upstream

    checkpoint = torch.load(f"{ROOT}/vanilla_model_weights/v_48_020.pt", map_location="cpu", weights_only=True)
    reference_model = upstream.ProteinMPNN(
        num_letters=21, node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
        augment_eps=0.0, k_neighbors=48,
    )
    reference_model.load_state_dict(checkpoint["model_state_dict"])
    reference_model.cuda().eval()
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30), backend=backend)
    load_dauparas_state_dict(model, checkpoint["model_state_dict"])
    model.cuda().eval()

    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    inputs = model.make_inputs(length=300, samples=2, depth=None, dtype=torch.float32, device="cuda", generator=generator)
    inputs["residue_mask"] = torch.ones_like(inputs["residue_mask"])
    mask = inputs["residue_mask"].float()
    randn = torch.randn(mask.shape, device="cuda", generator=generator)
    inputs["decoding_order"] = torch.argsort(1.0001 * randn.abs())

    with torch.no_grad():
        reference = reference_model(
            inputs["backbone"], inputs["sequence"], mask, mask, inputs["residue_index"], inputs["chain_index"], randn
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            output = model(**inputs, return_log_prob=True)
    assert (output.float() - reference).abs().mean().item() < tolerance


def _trace(length, generator):
    """A C-alpha trace with 3.8 A steps (a helix of two chains, noise on top): the bonds the orientation features read exist."""
    import math

    index = torch.arange(length, dtype=torch.float32)
    angle = index * math.radians(100.0)
    helix = torch.stack([2.3 * torch.cos(angle), 2.3 * torch.sin(angle), 1.5 * index], -1)
    return (helix + 0.15 * torch.randn(helix.shape, generator=generator)).cuda()


@pytest.mark.parametrize("backend,autocast,tolerance", [("pytorch", False, 1e-3), ("triton", True, 2e-2)])
def test_calpha_only_weights_match_upstream(backend, autocast, tolerance):
    sys.path.insert(0, ROOT)
    import protein_mpnn_utils as upstream

    checkpoint = torch.load(f"{ROOT}/ca_model_weights/v_48_020.pt", map_location="cpu", weights_only=True)
    reference_model = upstream.ProteinMPNN(
        ca_only=True, num_letters=21, node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
        augment_eps=0.0, k_neighbors=48,
    )
    reference_model.load_state_dict(checkpoint["model_state_dict"])
    reference_model.cuda().eval()
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30, ca_only=True), backend=backend)
    load_dauparas_state_dict(model, checkpoint["model_state_dict"])
    model.cuda().eval()

    generator = torch.Generator()
    generator.manual_seed(0)
    length = 160
    trace = torch.stack([_trace(length, generator), _trace(length, generator) + 30.0])  # [2, L, 3]
    backbone = torch.zeros(2, length, 4, 3, device="cuda")
    backbone[:, :, 1] = trace
    residue_index = torch.arange(length, device="cuda").repeat(2, 1)
    residue_index[:, 100:] += 40  # a chain break inside the trace
    chain_index = (torch.arange(length, device="cuda") >= 100).long().repeat(2, 1)
    mask = torch.ones(2, length, device="cuda")
    sequence = torch.randint(0, 20, (2, length), device="cuda")
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1)
    randn = torch.randn(mask.shape, device="cuda", generator=generator)
    order = torch.argsort(1.0001 * randn.abs())
    with torch.no_grad():
        reference = reference_model(trace, sequence, mask, mask, residue_index, chain_index, randn)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            output = model(
                backbone, sequence, mask, residue_index, chain_index, order, torch.arange(length, device="cuda").expand(2, length), return_log_prob=True
            )
    assert (output.float() - reference).abs().mean().item() < tolerance
