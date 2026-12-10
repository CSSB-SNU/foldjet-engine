"""The ProteinMPNN statements that sit between the big stages: the edge input projection with its structural mask, and the output projection
with its log-softmax / logits layout. Each is a :class:`~foldjet_engine.modules.primitives.BackendModule` (state-dict compatible with the
``nn.Linear`` it replaces); ``_forward_pytorch`` is the reference.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine.modules.mpnn._functional import KERNEL_WIDTH
from foldjet_engine.modules.primitives import BackendModule


def _gemm_dtype_unsupported(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> str | None:
    """The shared dtype rule of these kernels: fp32 / bf16 operands whose GEMM is bf16 (bf16 autocast, or bf16 activations and parameters)."""
    if x.device.type != "cuda" or weight.device != x.device or bias is None or bias.device != x.device:
        return "the Triton kernels run on CUDA tensors only (parameters on the input's device, with a bias)"
    if x.dtype not in {torch.float32, torch.bfloat16} or weight.dtype not in {torch.float32, torch.bfloat16} or bias.dtype != weight.dtype:
        return f"input {x.dtype}, parameters {weight.dtype} / {bias.dtype}: the kernels take fp32 / bf16 (one parameter dtype)"
    if not (weight.is_contiguous() and bias.is_contiguous()):
        return "the projection parameters must be contiguous"
    autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    if not autocast_bf16 and not (x.dtype is torch.bfloat16 and weight.dtype is torch.bfloat16):
        return "the kernels' GEMM is bf16: run under bf16 autocast, or with bf16 activations and bf16 parameters"
    return None


class EdgeInputProjection(BackendModule, nn.Linear):
    """``where(edge_mask, W x + b, 0)`` over the edge features ``[B, L, K, 128]``: the first statement of ``ProteinMPNN.encode_backbone``.

    ``"triton"`` (``kernels/mpnn_edge_input``): one kernel forward (the features read once in their dtype, the bf16 result written once;
    the reference casts, multiplies and masks in three launches) and one persistent kernel backward (masked gradient, ``dX``, ``dW`` and ``db``
    in one pass over the edges). Range: CUDA ``[..., 128]`` fp32 / bf16 features, a mask of the leading shape, bf16 GEMM (bf16 autocast, or bf16
    features and parameters); the output is bf16.
    """

    backends = ("pytorch", "triton")
    backend_versions: ClassVar[dict[str, int]] = {"triton": 1}

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, backend: str = "pytorch") -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.set_backend(backend)

    def _forward_pytorch(self, edge_features: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        edge_states = F.linear(edge_features, self.weight, self.bias)
        return torch.where(edge_mask.bool().unsqueeze(-1), edge_states, torch.zeros_like(edge_states))

    def _supports_triton(self, edge_features: torch.Tensor, edge_mask: torch.Tensor) -> str | None:
        why = _gemm_dtype_unsupported(edge_features, self.weight, self.bias)
        if why is not None:
            return why
        if tuple(self.weight.shape) != (KERNEL_WIDTH, KERNEL_WIDTH):
            return f"projection {tuple(self.weight.shape)}: the kernel is built for [128, 128]"
        if edge_features.shape[-1] != KERNEL_WIDTH or edge_features.numel() == 0:
            return f"edge features {tuple(edge_features.shape)}: the kernel is built for non-empty [..., 128]"
        if tuple(edge_mask.shape) != tuple(edge_features.shape[:-1]) or edge_mask.device != edge_features.device or edge_mask.requires_grad:
            return "edge_mask must be a constant tensor of the edge features' leading shape on their device"
        return None

    def _forward_triton(self, edge_features: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_edge_input.triton import masked_edge_projection

        return masked_edge_projection(edge_features, self.weight, self.bias, edge_mask)


class OutputProjection(BackendModule, nn.Linear):
    """The output projection of ``ProteinMPNN.score_sequence``: logits ``[B, V, L]`` (a permuted view), or with ``return_log_prob`` the
    log-probabilities ``[B, L, V]``.

    ``"triton"`` (``kernels/mpnn_output``): the GEMM, the bf16 logits and the fp32 log-softmax in one forward kernel, the log-softmax
    gradient, ``dX``, ``dW`` and ``db`` in one backward kernel. Range: CUDA ``[..., 128]`` fp32 / bf16 states, ``V <= 32``, bf16 GEMM (as
    :class:`EdgeInputProjection`).
    """

    backends = ("pytorch", "triton")
    backend_versions: ClassVar[dict[str, int]] = {"triton": 1}

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, backend: str = "pytorch") -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.set_backend(backend)

    def _forward_pytorch(self, node_states: torch.Tensor, return_log_prob: bool = False) -> torch.Tensor:
        logits = F.linear(node_states, self.weight, self.bias)
        if return_log_prob:
            return F.log_softmax(logits, dim=-1)
        return logits.permute(0, 2, 1)

    def _supports_triton(self, node_states: torch.Tensor, return_log_prob: bool = False) -> str | None:
        why = _gemm_dtype_unsupported(node_states, self.weight, self.bias)
        if why is not None:
            return why
        if self.in_features != KERNEL_WIDTH or node_states.shape[-1] != KERNEL_WIDTH or node_states.dim() != 3 or node_states.numel() == 0:
            return f"states {tuple(node_states.shape)}: the kernel is built for non-empty [B, L, 128]"
        if self.out_features > 32:
            return f"output width {self.out_features}: the kernel takes at most 32"
        return None

    def _forward_triton(self, node_states: torch.Tensor, return_log_prob: bool = False) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_output.triton import output_projection

        out = output_projection(node_states, self.weight, self.bias, log_prob=return_log_prob)
        return out if return_log_prob else out.permute(0, 2, 1)
