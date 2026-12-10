"""Gradient of the ProteinMPNN edge features with respect to the five atoms of every residue.

``dy`` (the LayerNorm backward of the saved projection output) times the radial weight block gives the gradient of every radial-basis
channel; one kernel then folds the 16 centres of each of the 25 atom pairs into a distance gradient and scatters it along the unit
vector to both atoms with fp32 atomic adds (not bitwise reproducible). A zero distance has a zero gradient, as ``vector_norm`` and
``cdist`` define it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

_T = torch.Tensor


@configured("mpnn_edge_features_bwd_dcoord_triton", key=["shape_key"], default=dict(BLOCK_M=64, num_warps=4, num_stages=1))
@triton.jit
def _dcoord_kernel(
    drbf_ptr,
    atoms_ptr,
    idx_ptr,
    pair_a_ptr,
    pair_b_ptr,
    grad_ptr,
    rows,
    L,
    K,
    shape_key,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    in_range = row < rows
    bl = row // K
    tgt = (bl // L) * L + tl.load(idx_ptr + row, mask=in_range, other=0).to(tl.int64)
    src_base = (bl * 15).to(tl.int32)
    tgt_base = (tgt * 15).to(tl.int32)
    cols = tl.arange(0, 16)
    centre = 2.0 + cols.to(tl.float32) * (20.0 / 15.0)
    for pair in range(0, 25):
        a = tl.load(pair_a_ptr + pair).to(tl.int32)
        b = tl.load(pair_b_ptr + pair).to(tl.int32)
        dx = tl.load(atoms_ptr + src_base + a * 3, mask=in_range, other=0.0).to(tl.float32) - tl.load(
            atoms_ptr + tgt_base + b * 3, mask=in_range, other=0.0
        ).to(tl.float32)
        dy = tl.load(atoms_ptr + src_base + a * 3 + 1, mask=in_range, other=0.0).to(tl.float32) - tl.load(
            atoms_ptr + tgt_base + b * 3 + 1, mask=in_range, other=0.0
        ).to(tl.float32)
        dz = tl.load(atoms_ptr + src_base + a * 3 + 2, mask=in_range, other=0.0).to(tl.float32) - tl.load(
            atoms_ptr + tgt_base + b * 3 + 2, mask=in_range, other=0.0
        ).to(tl.float32)
        distance = tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
        z = (distance[:, None] - centre[None, :]) * 0.8  # 1 / sigma, sigma = 20 / 16
        slope = -1.6 * z * tl.exp(-(z * z))  # d exp(-z^2) / d distance
        upstream = tl.load(drbf_ptr + row[:, None] * 400 + (pair * 16 + cols)[None, :], mask=in_range[:, None], other=0.0)
        scale = tl.sum(upstream * slope, axis=1) / tl.where(distance > 0.0, distance, 1.0)
        scale = tl.where(distance > 0.0, scale, 0.0)
        tl.atomic_add(grad_ptr + src_base + a * 3, scale * dx, mask=in_range, sem="relaxed")
        tl.atomic_add(grad_ptr + src_base + a * 3 + 1, scale * dy, mask=in_range, sem="relaxed")
        tl.atomic_add(grad_ptr + src_base + a * 3 + 2, scale * dz, mask=in_range, sem="relaxed")
        tl.atomic_add(grad_ptr + tgt_base + b * 3, -scale * dx, mask=in_range, sem="relaxed")
        tl.atomic_add(grad_ptr + tgt_base + b * 3 + 1, -scale * dy, mask=in_range, sem="relaxed")
        tl.atomic_add(grad_ptr + tgt_base + b * 3 + 2, -scale * dz, mask=in_range, sem="relaxed")


def _fake(dy: _T, weight_radial: _T, atoms: _T, idx: _T, pair_a: _T, pair_b: _T) -> _T:
    return atoms.new_empty(atoms.shape, dtype=torch.float32)


@opaque(fake=_fake, name="mpnn_edge_features_coordinate_grad")
def coordinate_grad_op(dy: _T, weight_radial: _T, atoms: _T, idx: _T, pair_a: _T, pair_b: _T) -> _T:
    """``d atoms`` ``[B, L, 5, 3]`` fp32 from ``dy`` ``[rows, 128]`` and the radial weight block ``[128, 400]``."""
    rows = idx.numel()
    with torch.autocast("cuda", enabled=False):
        drbf = dy.float() @ weight_radial.float()
    grad = torch.zeros(atoms.shape, device=atoms.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)  # noqa: E731
    _dcoord_kernel[grid](
        drbf, atoms, idx, pair_a, pair_b, grad, rows, atoms.shape[1], idx.shape[-1], shape_key=both_key(rows),
    )  # fmt: skip
    return grad


__all__ = ["coordinate_grad_op"]
