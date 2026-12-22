"""The Calpha-only ProteinMPNN features: a function of the trace's relative geometry, in the original's layout (CPU, random weights)."""

import math

import torch

from foldjet_engine.modules.mpnn import CABackboneFeatures, ProteinMPNN, ProteinMPNNConfig


def _trace(length=70, seed=0):
    generator = torch.Generator().manual_seed(seed)
    index = torch.arange(length, dtype=torch.float32)
    angle = index * math.radians(100.0)
    helix = torch.stack([2.3 * torch.cos(angle), 2.3 * torch.sin(angle), 1.5 * index], -1)
    return helix + 0.1 * torch.randn(helix.shape, generator=generator)


def _inputs(trace, batch=2):
    length = trace.shape[0]
    backbone = torch.zeros(batch, length, 4, 3)
    backbone[:, :, 1] = trace
    residue_index = torch.arange(length).repeat(batch, 1)
    residue_index[:, 40:] += 20
    chain_index = (torch.arange(length) >= 40).long().repeat(batch, 1)
    return backbone, torch.ones(batch, length), residue_index, chain_index


def test_features_are_invariant_to_a_rigid_motion_and_ignore_n_c_o():
    torch.manual_seed(0)
    features = CABackboneFeatures(128, k_neighbors=16).eval().double()  # fp64: the quaternions are ill-conditioned near 180 degrees in fp32
    backbone, mask, residue_index, chain_index = _inputs(_trace())
    backbone, mask = backbone.double(), mask.double()
    with torch.no_grad():  # the quaternion columns of a near-identity relative rotation (the self edge, a periodic helix) are sqrt(round-off) in the original too: fixed by the upstream parity test, not here
        features.edge_projection.weight[:, -4:] = 0.0
    graph = features(backbone, mask, residue_index, chain_index)
    assert graph.edge_features.shape == (2, 70, 16, 128)
    assert torch.isfinite(graph.edge_features).all()

    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0] = -rotation[:, 0]
    moved = backbone.clone()
    moved[:, :, 1] = backbone[:, :, 1] @ rotation.T  # a rotation about the origin: the original zero-pads the chain ends, so a translation is not a symmetry there
    moved[:, :, [0, 2, 3]] = 7.0  # the other atoms are never read
    other = features(moved, mask, residue_index, chain_index)
    torch.testing.assert_close(other.edge_features, graph.edge_features, atol=2e-4, rtol=2e-4)
    assert torch.equal(other.neighbor_indices, graph.neighbor_indices)


def test_a_masked_residue_is_nobody_s_valid_neighbour():
    torch.manual_seed(0)
    features = CABackboneFeatures(128, k_neighbors=8).eval()
    backbone, mask, residue_index, chain_index = _inputs(_trace(30))
    mask[:, 10:14] = 0.0
    graph = features(backbone, mask, residue_index, chain_index)
    taken = graph.neighbor_indices[0][graph.edge_mask[0].bool()]
    assert not ((taken >= 10) & (taken < 14)).any()
    assert (graph.edge_features[0, 10:14] == 0).all()


def test_the_calpha_model_runs_end_to_end_and_ignores_the_other_backbone_atoms():
    torch.manual_seed(0)
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=16, neighbor_scale=30, ca_only=True)).eval()
    backbone, mask, residue_index, chain_index = _inputs(_trace(50))
    sequence = torch.randint(0, 20, (2, 50))
    order = torch.argsort(torch.rand(2, 50))
    patch = torch.arange(50).expand(2, 50)
    with torch.no_grad():
        a = model(backbone, sequence, mask, residue_index, chain_index, order, patch, return_log_prob=True)
        backbone[:, :, [0, 2, 3]] = 3.0
        b = model(backbone, sequence, mask, residue_index, chain_index, order, patch, return_log_prob=True)
    assert a.shape == (2, 50, 21)
    torch.testing.assert_close(a, b)
