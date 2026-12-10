"""Triton implementation of the fused ProteinMPNN residual transition (forward and backward)."""

from foldjet_engine.kernels.mpnn_transition.triton.main import residual_transition

__all__ = ["residual_transition"]
