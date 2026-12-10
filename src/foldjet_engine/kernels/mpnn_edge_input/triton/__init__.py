"""Triton implementation of ProteinMPNN's masked edge input projection (forward and backward)."""

from foldjet_engine.kernels.mpnn_edge_input.triton.main import masked_edge_projection

__all__ = ["masked_edge_projection"]
