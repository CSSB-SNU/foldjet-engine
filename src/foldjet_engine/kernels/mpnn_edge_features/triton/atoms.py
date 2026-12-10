"""The five atoms per residue the edge features read: the residue-masked N, CA, C, O and the virtual CB, in one pass (the ATen
statement is a where, three selects, two subtractions, a cross product, three scaled additions and a cat)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key


@configured(
    "mpnn_backbone_atoms_triton",
    key=["shape_key"],
    default=dict(BLOCK=256, num_warps=4, num_stages=1),
)
@triton.jit
def _atoms_kernel(backbone_ptr, mask_ptr, out_ptr, rows, shape_key, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = row < rows
    present = in_range & (tl.load(mask_ptr + row, mask=in_range, other=0) != 0)
    source = backbone_ptr + row * 12
    target = out_ptr + row * 15
    for t in tl.static_range(12):
        value = tl.where(present, tl.load(source + t, mask=in_range, other=0.0), 0.0)
        tl.store(target + t, value, mask=in_range)
    nx = tl.where(present, tl.load(source + 0, mask=in_range, other=0.0).to(tl.float32), 0.0)
    ny = tl.where(present, tl.load(source + 1, mask=in_range, other=0.0).to(tl.float32), 0.0)
    nz = tl.where(present, tl.load(source + 2, mask=in_range, other=0.0).to(tl.float32), 0.0)
    ax = tl.where(present, tl.load(source + 3, mask=in_range, other=0.0).to(tl.float32), 0.0)
    ay = tl.where(present, tl.load(source + 4, mask=in_range, other=0.0).to(tl.float32), 0.0)
    az = tl.where(present, tl.load(source + 5, mask=in_range, other=0.0).to(tl.float32), 0.0)
    cx = tl.where(present, tl.load(source + 6, mask=in_range, other=0.0).to(tl.float32), 0.0)
    cy = tl.where(present, tl.load(source + 7, mask=in_range, other=0.0).to(tl.float32), 0.0)
    cz = tl.where(present, tl.load(source + 8, mask=in_range, other=0.0).to(tl.float32), 0.0)
    bx, by, bz = ax - nx, ay - ny, az - nz
    dx, dy, dz = cx - ax, cy - ay, cz - az
    cb_x = ax - 0.58273431 * (by * dz - bz * dy) + 0.56802827 * bx - 0.54067466 * dx
    cb_y = ay - 0.58273431 * (bz * dx - bx * dz) + 0.56802827 * by - 0.54067466 * dy
    cb_z = az - 0.58273431 * (bx * dy - by * dx) + 0.56802827 * bz - 0.54067466 * dz
    tl.store(target + 12, cb_x.to(out_ptr.dtype.element_ty), mask=in_range)
    tl.store(target + 13, cb_y.to(out_ptr.dtype.element_ty), mask=in_range)
    tl.store(target + 14, cb_z.to(out_ptr.dtype.element_ty), mask=in_range)


def _fake(backbone: torch.Tensor, residue_mask: torch.Tensor) -> torch.Tensor:
    return backbone.new_empty(backbone.shape[0], backbone.shape[1], 5, 3)


@opaque(fake=_fake, name="mpnn_backbone_atoms")
def backbone_atoms_op(backbone: torch.Tensor, residue_mask: torch.Tensor) -> torch.Tensor:
    """``[B, L, 5, 3]`` (N, CA, C, O, CB) from a contiguous ``[B, L, 4, 3]`` backbone and a contiguous ``[B, L]`` presence mask."""
    rows = backbone.shape[0] * backbone.shape[1]
    out = torch.empty(backbone.shape[0], backbone.shape[1], 5, 3, device=backbone.device, dtype=backbone.dtype)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK"]),)  # noqa: E731
    _atoms_kernel[grid](backbone, residue_mask, out, rows, shape_key=both_key(rows))
    return out


__all__ = ["backbone_atoms_op"]
