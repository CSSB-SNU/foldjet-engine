"""The decoding masks of ProteinMPNN (``modules.mpnn.module.build_decoding_masks``) in two kernels instead of a scatter, three gathers
and the elementwise passes between them.

``_group_kernel`` walks the decoding order: residue ``order[t]`` gets the group ``patch[t]`` and is part of the fixed motif when ``t``
is below the item's fixed length. ``_masks_kernel`` then reads, per edge ``i -> j``: ``past = group[i] > group[j]``, or ``j`` in the
motif, except the self edge of a motif residue; ``past_mask = edge_mask * past`` and ``future_mask = edge_mask * (not past)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key


@configured(
    "mpnn_decoding_group_triton",
    key=["shape_key"],
    default=dict(BLOCK=256, num_warps=4, num_stages=1),
)
@triton.jit
def _group_kernel(order_ptr, patch_ptr, fixed_ptr, group_ptr, motif_ptr, rows, L, shape_key, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # flat (b, t)
    in_range = row < rows
    batch = row // L
    step = row - batch * L
    node = batch * L + tl.load(order_ptr + row, mask=in_range, other=0)
    tl.store(group_ptr + node, tl.load(patch_ptr + row, mask=in_range, other=0), mask=in_range)
    fixed = tl.load(fixed_ptr + batch, mask=in_range, other=0)
    tl.store(motif_ptr + node, (step < fixed).to(tl.int8), mask=in_range)


@configured(
    "mpnn_decoding_masks_triton",
    key=["shape_key"],
    default=dict(BLOCK=256, num_warps=4, num_stages=1),
)
@triton.jit
def _masks_kernel(idx_ptr, mask_ptr, group_ptr, motif_ptr, future_ptr, past_ptr, edges, L, K, shape_key, BLOCK: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = edge < edges
    query = edge // K
    base = (query // L) * L
    neighbor = base + tl.load(idx_ptr + edge, mask=in_range, other=0)
    past = tl.load(group_ptr + query, mask=in_range, other=0) > tl.load(group_ptr + neighbor, mask=in_range, other=0)
    past = past | (tl.load(motif_ptr + neighbor, mask=in_range, other=0) != 0)
    past = past & ((neighbor != query) | (tl.load(motif_ptr + query, mask=in_range, other=0) == 0))
    valid = tl.load(mask_ptr + edge, mask=in_range, other=0.0)
    tl.store(past_ptr + edge, tl.where(past, valid, 0.0), mask=in_range)
    tl.store(future_ptr + edge, tl.where(past, 0.0, valid), mask=in_range)


def _fake(neighbor_indices: torch.Tensor, edge_mask: torch.Tensor, order: torch.Tensor, patch: torch.Tensor, fixed: torch.Tensor):
    shape = (*neighbor_indices.shape, 1)
    return edge_mask.new_empty(shape), edge_mask.new_empty(shape)


@opaque(fake=_fake, name="mpnn_decoding_masks")
def decoding_masks_op(
    neighbor_indices: torch.Tensor, edge_mask: torch.Tensor, order: torch.Tensor, patch: torch.Tensor, fixed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(future_mask, past_mask)``, ``[B, L, K, 1]`` in the dtype of ``edge_mask``. All inputs contiguous: ``neighbor_indices`` /
    ``edge_mask`` ``[B, L, K]``, ``order`` / ``patch`` ``[B, L]`` int64, ``fixed`` ``[B]`` int64 (0: no fixed positions)."""
    batch, length, neighbors = neighbor_indices.shape
    rows, edges = batch * length, neighbor_indices.numel()
    device = neighbor_indices.device
    group = torch.empty(rows, device=device, dtype=torch.int64)
    motif = torch.empty(rows, device=device, dtype=torch.int8)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK"]),)  # noqa: E731
    _group_kernel[grid](order, patch, fixed, group, motif, rows, length, shape_key=both_key(rows))
    future = torch.empty(batch, length, neighbors, 1, device=device, dtype=edge_mask.dtype)
    past = torch.empty_like(future)
    grid_edges = lambda meta: (triton.cdiv(edges, meta["BLOCK"]),)  # noqa: E731
    _masks_kernel[grid_edges](
        neighbor_indices, edge_mask, group, motif, future, past, edges, length, neighbors, shape_key=both_key(edges)
    )
    return future, past


__all__ = ["decoding_masks_op"]
