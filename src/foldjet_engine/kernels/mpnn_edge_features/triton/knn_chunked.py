"""Exact KNN selection beyond the one-program-per-row range of ``knn.knn_select_op`` (length > ``knn.MAX_SELECT_LENGTH``).

The single-kernel selection keeps a whole ranking row in registers, which stops at 4096 keys; above it the ranking matrix
``[B, L, L]`` was written and ATen's ``topk`` ran over it (at L = 8192: 16 % of an inference step). This route cuts the key axis into
chunks of ``CHUNK`` (1024) keys instead and needs no matrix:

1. ``_chunk_select_kernel`` (grid rows x chunks): the same exact selection as ``knn._select_kernel`` -- the ``K`` smallest ranking values
   of the chunk by 31 count bisections over the order-preserving fp32 bits, ties lowest key index first -- written as ``(bits << 32 |
   key)`` composites into a ``[rows, chunks, 64]`` scratch;
2. ``_merge_kernel`` (grid rows): sorts the ``chunks x K`` composites of a row and writes the first ``K`` keys.

The result equals ``knn_select_op``'s: composites order by (ranking value, key index), the ``K`` best of a union are among the ``K`` best
of its parts, and an invalid pair (masked residue / other segment) ranks last at one value (a finite sentinel above every distance; the
ranking matrix's ``row_max + 100`` orders the same way, since it is above every valid distance and constant over the row's invalid
keys). Distances are the same direct fp32 ones.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import device_constant, opaque
from foldjet_engine.kernels._launch_config import configured, gpu_key, table
from foldjet_engine.kernels._shape_key import both_key

#: keys per program of the first stage (a power of two): the row's chunk lives in registers
CHUNK = 1024
#: the scratch holds one slot per winner, padded to this (>= every supported K)
SLOTS = 64
#: the scratch (rows x chunks x 64 slots x 8 B) stays within 2 GiB: length 32768 at batch 1, 8192 at batch 8
MAX_CHUNKED_LENGTH = 32768
_MAX_SCRATCH_BYTES = 2**31


def fits(batch: int, length: int, k: int) -> bool:
    """Whether this route serves a ``[batch, length]`` selection of ``k`` neighbours (scratch size, slots)."""
    return length <= MAX_CHUNKED_LENGTH and k <= SLOTS and batch * length * triton.cdiv(length, CHUNK) * SLOTS * 8 <= _MAX_SCRATCH_BYTES
#: a ranking value no distance reaches (finite: below the +inf of the padding)
_INVALID = tl.constexpr(3.0e38)
OP = "mpnn_knn_select_chunk_triton"


@configured(OP, key=["shape_key"], default=dict(num_warps=4, num_stages=1))
@triton.jit
def _chunk_select_kernel(
    ca_ptr,
    mask_ptr,
    segment_ptr,
    scratch_ptr,
    L,
    K,
    chunks,
    shape_key,
    HAS_SEGMENT: tl.constexpr,
    CH: tl.constexpr,
    SLOTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    batch = row // L
    i = (row - batch * L).to(tl.int32)
    key = chunk * CH + tl.arange(0, CH)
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
    d = tl.where(valid, d, _INVALID)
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
    position = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    tl.store(scratch_ptr + (row * chunks + chunk) * SLOTS + position, composite, mask=selected)


@configured(OP.replace("select_chunk", "select_merge"), key=["shape_key"], default=dict(num_warps=4, num_stages=1))
@triton.jit
def _merge_kernel(
    scratch_ptr,
    out_ptr,
    K,
    chunks,
    shape_key,
    SLOTS: tl.constexpr,
    CHUNKS_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, SLOTS)
    chunk = tl.arange(0, CHUNKS_P)
    inside = (chunk[:, None] < chunks) & (slot[None, :] < K)
    packed = tl.load(scratch_ptr + (row * chunks + chunk[:, None]) * SLOTS + slot[None, :], mask=inside, other=0x7FFFFFFFFFFFFFFF)
    ordered = tl.sort(tl.reshape(packed, (CHUNKS_P * SLOTS,)), 0)
    position = tl.arange(0, CHUNKS_P * SLOTS)
    tl.store(out_ptr + row * K + position, ordered & 0xFFFFFFFF, mask=position < K)


def _fake(ca: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool, k: int) -> torch.Tensor:
    return ca.new_empty(ca.shape[0], ca.shape[1], k, dtype=torch.int64)


@opaque(fake=_fake, name="mpnn_knn_select_chunked")
def knn_select_chunked_op(ca: torch.Tensor, residue_mask: torch.Tensor, segment: torch.Tensor, has_segment: bool, k: int) -> torch.Tensor:
    """``[B, L, k]`` int64 indices of the ``k`` nearest valid keys of each row (``k <= 64``, ``k <= L <= MAX_CHUNKED_LENGTH``), sorted
    ascending by distance, ties lowest index first: ``knn.knn_select_op``'s result for any length."""
    batch, length = ca.shape[:2]
    rows = batch * length
    chunks = triton.cdiv(length, CHUNK)
    scratch = torch.empty(rows, chunks, SLOTS, device=ca.device, dtype=torch.int64)
    out = torch.empty(batch, length, k, device=ca.device, dtype=torch.int64)
    key = both_key(rows)
    _chunk_select_kernel[(rows, chunks)](
        ca, residue_mask, segment, scratch, length, k, chunks, key, HAS_SEGMENT=has_segment, CH=CHUNK, SLOTS=SLOTS
    )
    _merge_kernel[(rows,)](scratch, out, k, chunks, key, SLOTS=SLOTS, CHUNKS_P=triton.next_power_of_2(chunks))
    return out


@device_constant
def tuned_for_this_card() -> bool:
    """Whether the current card's launch table carries this route (opt-in per card; the others keep the ranking matrix + ``topk``)."""
    return OP in table("mpnn_edge_features", gpu_key())


__all__ = ["fits", "knn_select_chunked_op", "tuned_for_this_card"]
