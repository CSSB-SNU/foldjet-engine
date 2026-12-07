"""Triton implementation of ProteinMPNN's output projection with its log-softmax (forward and backward)."""

from foldjet_engine.kernels.mpnn_output.triton.main import output_projection

__all__ = ["output_projection"]
