"""The masked CA distance matrix the KNN selection ranks (replaces ``cdist`` -> mask -> row max -> adjust: seven ATen passes over ``[B, L, L]``).

``adjusted[b, i, j] = d`` for a valid pair (both residues present, same segment) and ``row_max_i + 100`` for any other, where ``row_max_i``
is the largest valid distance of row ``i`` (0 when it has none) -- the statement of ``BackboneFeatures._nearest_neighbors``. The distance
is the direct ``sqrt(sum (a - b)^2)`` in fp32 (the ATen ``cdist`` of this size goes through a ``|a|^2 + |b|^2 - 2 a.b`` matmul, which loses
~1e-3 A at coordinates of 50 A); the selection ``torch.topk(adjusted, k, largest=False)`` stays ATen's. ``edge_mask`` is the same predicate
gathered at the chosen neighbours (``_edge_mask_kernel``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key


@triton.jit
def _pair_valid(row_ok, key_ok, seg_row, seg_key, HAS_SEGMENT: tl.constexpr):
    valid = row_ok[:, None] & key_ok[None, :]
    if HAS_SEGMENT:
        valid = valid & (seg_row[:, None] == seg_key[None, :])
    return valid


@configured(
    "mpnn_knn_adjusted_triton",
    key=["shape_key"],
    default=dict(BLOCK_M=16, BLOCK_N=256, num_warps=4, num_stages=1),
)
@triton.jit
def _adjusted_kernel(
    ca_ptr,
    mask_ptr,
    segment_ptr,
    out_ptr,
    rows,
    L,
    shape_key,
    HAS_SEGMENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64) * BLOCK_M
    row = first + tl.arange(0, BLOCK_M)  # flat (b, i)
    in_range = row < rows
    batch = row // L
    i = (row - batch * L).to(tl.int32)
    x = tl.load(ca_ptr + row * 3 + 0, mask=in_range, other=0.0).to(tl.float32)
    y = tl.load(ca_ptr + row * 3 + 1, mask=in_range, other=0.0).to(tl.float32)
    z = tl.load(ca_ptr + row * 3 + 2, mask=in_range, other=0.0).to(tl.float32)
    row_ok = in_range & (tl.load(mask_ptr + row, mask=in_range, other=0.0) != 0.0)
    seg_row = tl.load(segment_ptr + i, mask=in_range, other=0) if HAS_SEGMENT else i
    columns = tl.arange(0, BLOCK_N)
    row_max = tl.zeros((BLOCK_M,), tl.float32)
    for start in range(0, L, BLOCK_N):
        key = start + columns
        key_in = key < L
        key_row = batch[:, None] * L + key[None, :]
        kx = tl.load(ca_ptr + key_row * 3 + 0, mask=key_in[None, :] & in_range[:, None], other=0.0).to(tl.float32)
        ky = tl.load(ca_ptr + key_row * 3 + 1, mask=key_in[None, :] & in_range[:, None], other=0.0).to(tl.float32)
        kz = tl.load(ca_ptr + key_row * 3 + 2, mask=key_in[None, :] & in_range[:, None], other=0.0).to(tl.float32)
        key_ok = (tl.load(mask_ptr + key_row, mask=key_in[None, :] & in_range[:, None], other=0.0) != 0.0) & key_in[None, :]
        valid = row_ok[:, None] & key_ok
        if HAS_SEGMENT:
            seg_key = tl.load(segment_ptr + key, mask=key_in, other=-1)
            valid = valid & (seg_row[:, None] == seg_key[None, :])
        dx, dy, dz = x[:, None] - kx, y[:, None] - ky, z[:, None] - kz
        d = tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
        row_max = tl.maximum(row_max, tl.max(tl.where(valid, d, 0.0), axis=1))
    fill = row_max + 100.0
    for start in range(0, L, BLOCK_N):
        key = start + columns
        key_in = key < L
        key_row = batch[:, None] * L + key[None, :]
        load_mask = key_in[None, :] & in_range[:, None]
        kx = tl.load(ca_ptr + key_row * 3 + 0, mask=load_mask, other=0.0).to(tl.float32)
        ky = tl.load(ca_ptr + key_row * 3 + 1, mask=load_mask, other=0.0).to(tl.float32)
        kz = tl.load(ca_ptr + key_row * 3 + 2, mask=load_mask, other=0.0).to(tl.float32)
        key_ok = (tl.load(mask_ptr + key_row, mask=load_mask, other=0.0) != 0.0) & key_in[None, :]
        valid = row_ok[:, None] & key_ok
        if HAS_SEGMENT:
            seg_key = tl.load(segment_ptr + key, mask=key_in, other=-1)
            valid = valid & (seg_row[:, None] == seg_key[None, :])
        dx, dy, dz = x[:, None] - kx, y[:, None] - ky, z[:, None] - kz
        d = tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
        tl.store(out_ptr + row[:, None] * L + key[None, :], tl.where(valid, d, fill[:, None]), mask=load_mask)


def _adjusted_fake(ca: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool) -> torch.Tensor:
    return ca.new_empty(ca.shape[0], ca.shape[1], ca.shape[1], dtype=torch.float32)


@opaque(fake=_adjusted_fake, name="mpnn_knn_adjusted")
def adjusted_distances_op(ca: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool) -> torch.Tensor:
    """``[B, L, L]`` fp32 ranking matrix of the masked KNN (``ca`` [B, L, 3] contiguous, ``residue_mask`` [B, L] 0/1,
    ``segment`` [L] int ids when ``has_segment``)."""
    batch, length = ca.shape[:2]
    rows = batch * length
    out = torch.empty(batch, length, length, device=ca.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)  # noqa: E731
    _adjusted_kernel[grid](
        ca, residue_mask, segment, out, rows, length, shape_key=both_key(rows), HAS_SEGMENT=has_segment
    )
    return out


@configured(
    "mpnn_edge_mask_triton",
    key=["shape_key"],
    default=dict(BLOCK=256, num_warps=4, num_stages=1),
)
@triton.jit
def _edge_mask_kernel(
    idx_ptr,
    mask_ptr,
    segment_ptr,
    out_ptr,
    total,
    L,
    K,
    shape_key,
    HAS_SEGMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = e < total
    bl = e // K
    b = bl // L
    i = (bl - b * L).to(tl.int32)
    j = tl.load(idx_ptr + e, mask=ok, other=0).to(tl.int64)
    valid = (tl.load(mask_ptr + bl, mask=ok, other=0.0) != 0.0) & (tl.load(mask_ptr + b * L + j, mask=ok, other=0.0) != 0.0)
    if HAS_SEGMENT:
        valid = valid & (tl.load(segment_ptr + i, mask=ok, other=0) == tl.load(segment_ptr + j.to(tl.int32), mask=ok, other=-1))
    tl.store(out_ptr + e, valid.to(out_ptr.dtype.element_ty), mask=ok)


def _edge_mask_fake(idx: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool) -> torch.Tensor:
    return idx.new_empty(idx.shape, dtype=residue_mask.dtype)


@opaque(fake=_edge_mask_fake, name="mpnn_knn_edge_mask")
def edge_mask_op(idx: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool) -> torch.Tensor:
    """``pair_mask`` gathered at the neighbours: ``[B, L, K]`` in the residue mask's dtype."""
    batch, length, neighbors = idx.shape
    out = torch.empty(idx.shape, device=idx.device, dtype=residue_mask.dtype)
    total = idx.numel()
    grid = lambda meta: (triton.cdiv(total, meta["BLOCK"]),)  # noqa: E731
    _edge_mask_kernel[grid](idx, residue_mask, segment, out, total, length, neighbors, shape_key=both_key(total), HAS_SEGMENT=has_segment)
    return out


@configured(
    "mpnn_knn_select_triton",
    key=["shape_key"],
    default=dict(num_warps=4, num_stages=1),
)
@triton.jit
def _select_kernel(
    ca_ptr,
    mask_ptr,
    segment_ptr,
    out_ptr,
    L,
    K,
    shape_key,
    HAS_SEGMENT: tl.constexpr,
    LP: tl.constexpr,
    KP: tl.constexpr,
):
    """One query row per program: the exact ``K`` smallest of the masked ranking row, sorted ascending (ties: lowest key index first).

    The row (``LP`` = L rounded up to a power of two, padding = +inf) lives in registers: its fp32 bits are order-preserving for
    non-negative floats, so the K-th smallest value is found by 31 count bisections over the bits, the selection is every element below it
    plus the lowest-index ties at it, and a sort of the ``(bits << 32 | index)`` keys (unselected = int64 max) puts the winners first.
    """
    row = tl.program_id(0).to(tl.int64)
    batch = row // L
    i = (row - batch * L).to(tl.int32)
    key = tl.arange(0, LP)
    in_key = key < L
    base = (batch * L + key) * 3
    x = tl.load(ca_ptr + row * 3 + 0).to(tl.float32)
    y = tl.load(ca_ptr + row * 3 + 1).to(tl.float32)
    z = tl.load(ca_ptr + row * 3 + 2).to(tl.float32)
    dx = x - tl.load(ca_ptr + base + 0, mask=in_key, other=0.0).to(tl.float32)
    dy = y - tl.load(ca_ptr + base + 1, mask=in_key, other=0.0).to(tl.float32)
    dz = z - tl.load(ca_ptr + base + 2, mask=in_key, other=0.0).to(tl.float32)
    d = tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
    valid = (tl.load(mask_ptr + row) != 0.0) & (tl.load(mask_ptr + batch * L + key, mask=in_key, other=0.0) != 0.0) & in_key
    if HAS_SEGMENT:
        valid = valid & (tl.load(segment_ptr + i) == tl.load(segment_ptr + key, mask=in_key, other=-1))
    fill = tl.max(tl.where(valid, d, 0.0), axis=0) + 100.0
    d = tl.where(valid, d, fill)
    d = tl.where(in_key, d, float("inf"))
    bits = d.to(tl.int32, bitcast=True)
    low = tl.full((), 0, tl.int32)
    high = tl.full((), 0x7F800000, tl.int32)
    for _ in range(31):
        mid = low + (high - low) // 2
        enough = tl.sum((bits <= mid).to(tl.int32), axis=0) >= K
        high = tl.where(enough, mid, high)
        low = tl.where(enough, low, mid + 1)
    below = bits < high
    tie = bits == high
    need = K - tl.sum(below.to(tl.int32), axis=0)
    selected = below | (tie & (tl.cumsum(tie.to(tl.int32), axis=0) <= need))
    composite = (bits.to(tl.int64) << 32) | key.to(tl.int64)
    # compact the K winners (in index order) into the row's output slots, then sort just those K
    position = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    tl.store(out_ptr + row * K + position, composite, mask=selected)
    tl.debug_barrier()
    slot = tl.arange(0, KP)
    packed = tl.load(out_ptr + row * K + slot, mask=slot < K, other=0x7FFFFFFFFFFFFFFF)
    ordered = tl.sort(packed, 0)
    tl.debug_barrier()
    tl.store(out_ptr + row * K + slot, ordered & 0xFFFFFFFF, mask=slot < K)


def _select_fake(ca: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool, k: int) -> torch.Tensor:
    return ca.new_empty(ca.shape[0], ca.shape[1], k, dtype=torch.int64)


@opaque(fake=_select_fake, name="mpnn_knn_select")
def knn_select_op(ca: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool, k: int) -> torch.Tensor:
    """``[B, L, k]`` int64 indices of the ``k`` nearest valid keys of each row (``k <= L``, ``L`` at most ``MAX_SELECT_LENGTH``)."""
    batch, length = ca.shape[:2]
    out = torch.empty(batch, length, k, device=ca.device, dtype=torch.int64)
    _select_kernel[(batch * length,)](
        ca, residue_mask, segment, out, length, k, shape_key=both_key(batch * length), HAS_SEGMENT=has_segment, LP=triton.next_power_of_2(length), KP=triton.next_power_of_2(k)
    )
    return out


#: The row lives in registers: beyond this length the ranking-matrix + ``topk`` route is used.
MAX_SELECT_LENGTH = 4096
