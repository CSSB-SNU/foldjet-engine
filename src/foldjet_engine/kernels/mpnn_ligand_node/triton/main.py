"""The residue / ligand-atom feature chain of LigandMPNN in one kernel. Per residue ``r`` (backbone N, CA, C, O; CB from them) and ligand
atom ``y`` (one row)::

    D     = [rbf(|N - y|), rbf(|CA - y|), rbf(|C - y|), rbf(|O - y|), rbf(|CB - y|)]   # 5 x 16, distances sqrt(. + 1e-6)
    f     = [D, type_embedding[element], angles(frame(N, CA, C), y)]                    # 80 + 64 + 4
    v     = layer_norm(f @ W_node^T + b_node) * gamma + beta
    out   = v @ W_ctx^T + b_ctx                                                          # bf16 [rows, 128]  (the context edge input)

(``type_embedding`` is the element one-hot projection, precomputed per element by the caller.) The projection operands are bf16 with fp32
accumulation and the projection output is rounded to bf16 before the LayerNorm, as the module's autocast statements do. Forward only.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

WIDTH = tl.constexpr(128)
NUM_RBF = tl.constexpr(16)
TYPE_WIDTH = tl.constexpr(64)


@triton.jit
def _rbf(distance, centre):
    z = (distance[:, None] - centre[None, :]) * (16.0 / 20.0)
    return tl.exp(-z * z)


@triton.jit
def _block(rbf, w_ptr, cols, k, stride, offset):
    weight = tl.load(w_ptr + cols[None, :] * stride + (offset + k)[:, None]).to(tl.bfloat16)  # [16, 128] = W[n, offset + k]
    return tl.dot(rbf.to(tl.bfloat16), weight)


@configured(
    "mpnn_ligand_node_features_fwd_triton",
    key=["shape_key", "M"],
    default=[dict(BLOCK_M=32, num_warps=4, num_stages=1), dict(BLOCK_M=64, num_warps=4, num_stages=1), dict(BLOCK_M=16, num_warps=2, num_stages=1)],
)
@triton.jit
def _node_kernel(
    backbone_ptr,
    coords_ptr,
    types_ptr,
    type_table_ptr,
    w_node_ptr,
    b_node_ptr,
    gamma_ptr,
    beta_ptr,
    w_ctx_ptr,
    b_ctx_ptr,
    out_ptr,
    rows,
    eps,
    shape_key,
    M: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = row < rows
    residue = row // M
    y_base = row * 3
    b_base = residue * 12
    yx = tl.load(coords_ptr + y_base, mask=valid, other=0.0)
    yy = tl.load(coords_ptr + y_base + 1, mask=valid, other=0.0)
    yz = tl.load(coords_ptr + y_base + 2, mask=valid, other=0.0)
    nx = tl.load(backbone_ptr + b_base, mask=valid, other=0.0)
    ny = tl.load(backbone_ptr + b_base + 1, mask=valid, other=0.0)
    nz = tl.load(backbone_ptr + b_base + 2, mask=valid, other=0.0)
    ax = tl.load(backbone_ptr + b_base + 3, mask=valid, other=0.0)
    ay = tl.load(backbone_ptr + b_base + 4, mask=valid, other=0.0)
    az = tl.load(backbone_ptr + b_base + 5, mask=valid, other=0.0)
    cx = tl.load(backbone_ptr + b_base + 6, mask=valid, other=0.0)
    cy = tl.load(backbone_ptr + b_base + 7, mask=valid, other=0.0)
    cz = tl.load(backbone_ptr + b_base + 8, mask=valid, other=0.0)
    ox = tl.load(backbone_ptr + b_base + 9, mask=valid, other=0.0)
    oy = tl.load(backbone_ptr + b_base + 10, mask=valid, other=0.0)
    oz = tl.load(backbone_ptr + b_base + 11, mask=valid, other=0.0)
    # virtual CB: -0.58273431 (b x c) + 0.56802827 b - 0.54067466 c + CA, b = CA - N, c = C - CA
    bx, by, bz = ax - nx, ay - ny, az - nz
    ccx, ccy, ccz = cx - ax, cy - ay, cz - az
    kx = by * ccz - bz * ccy
    ky = bz * ccx - bx * ccz
    kz = bx * ccy - by * ccx
    cbx = -0.58273431 * kx + 0.56802827 * bx - 0.54067466 * ccx + ax
    cby = -0.58273431 * ky + 0.56802827 * by - 0.54067466 * ccy + ay
    cbz = -0.58273431 * kz + 0.56802827 * bz - 0.54067466 * ccz + az

    k = tl.arange(0, NUM_RBF)
    centre = 2.0 + k.to(tl.float32) * (20.0 / 15.0)
    cols = tl.arange(0, WIDTH)
    stride: tl.constexpr = 148
    acc = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    d = tl.sqrt_rn((nx - yx) * (nx - yx) + (ny - yy) * (ny - yy) + (nz - yz) * (nz - yz) + 1e-6)
    acc += _block(_rbf(d, centre), w_node_ptr, cols, k, stride, 0)
    d = tl.sqrt_rn((ax - yx) * (ax - yx) + (ay - yy) * (ay - yy) + (az - yz) * (az - yz) + 1e-6)
    acc += _block(_rbf(d, centre), w_node_ptr, cols, k, stride, 16)
    d = tl.sqrt_rn((cx - yx) * (cx - yx) + (cy - yy) * (cy - yy) + (cz - yz) * (cz - yz) + 1e-6)
    acc += _block(_rbf(d, centre), w_node_ptr, cols, k, stride, 32)
    d = tl.sqrt_rn((ox - yx) * (ox - yx) + (oy - yy) * (oy - yy) + (oz - yz) * (oz - yz) + 1e-6)
    acc += _block(_rbf(d, centre), w_node_ptr, cols, k, stride, 48)
    d = tl.sqrt_rn((cbx - yx) * (cbx - yx) + (cby - yy) * (cby - yy) + (cbz - yz) * (cbz - yz) + 1e-6)
    acc += _block(_rbf(d, centre), w_node_ptr, cols, k, stride, 64)

    # the element embedding: 64 precomputed channels gathered per atom
    element = tl.load(types_ptr + row, mask=valid, other=0).to(tl.int64)
    t = tl.arange(0, TYPE_WIDTH)
    embedding = tl.load(type_table_ptr + element[:, None] * TYPE_WIDTH + t[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
    weight = tl.load(w_node_ptr + cols[None, :] * stride + (80 + t)[:, None]).to(tl.bfloat16)  # [64, 128]
    acc += tl.dot(embedding, weight)

    # local-frame angles: e1 = normalize(N - CA), e2 = normalize((C - CA) - e1 (e1 . (C - CA))), e3 = e1 x e2; local = (e1, e2, e3) . (y - CA)
    v1x, v1y, v1z = nx - ax, ny - ay, nz - az
    n1 = tl.maximum(tl.sqrt_rn(v1x * v1x + v1y * v1y + v1z * v1z), 1e-12)
    e1x, e1y, e1z = v1x / n1, v1y / n1, v1z / n1
    dot = e1x * ccx + e1y * ccy + e1z * ccz
    ux, uy, uz = ccx - e1x * dot, ccy - e1y * dot, ccz - e1z * dot
    n2 = tl.maximum(tl.sqrt_rn(ux * ux + uy * uy + uz * uz), 1e-12)
    e2x, e2y, e2z = ux / n2, uy / n2, uz / n2
    e3x = e1y * e2z - e1z * e2y
    e3y = e1z * e2x - e1x * e2z
    e3z = e1x * e2y - e1y * e2x
    vx, vy, vz = yx - ax, yy - ay, yz - az
    l0 = e1x * vx + e1y * vy + e1z * vz
    l1 = e2x * vx + e2y * vy + e2z * vz
    l2 = e3x * vx + e3y * vy + e3z * vz
    rxy = tl.sqrt_rn(l0 * l0 + l1 * l1 + 1e-8)
    rxyz = tl.sqrt_rn(l0 * l0 + l1 * l1 + l2 * l2) + 1e-8
    f1, f2, f3, f4 = l0 / rxy, l1 / rxy, rxy / rxyz, l2 / rxyz
    slot = tl.arange(0, 16)
    angles = tl.where(slot[None, :] == 0, f1[:, None], 0.0)
    angles = tl.where(slot[None, :] == 1, f2[:, None], angles)
    angles = tl.where(slot[None, :] == 2, f3[:, None], angles)
    angles = tl.where(slot[None, :] == 3, f4[:, None], angles)
    weight = tl.load(w_node_ptr + cols[None, :] * stride + (144 + slot)[:, None], mask=(slot < 4)[:, None], other=0.0).to(tl.bfloat16)
    acc += tl.dot(angles.to(tl.bfloat16), weight)

    projected = (acc + tl.load(b_node_ptr + cols).to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    mean = tl.sum(projected, axis=1) / WIDTH
    centred = projected - mean[:, None]
    rstd = 1.0 / tl.sqrt_rn(tl.sum(centred * centred, axis=1) / WIDTH + eps)
    normed = (centred * rstd[:, None] * tl.load(gamma_ptr + cols).to(tl.float32)[None, :] + tl.load(beta_ptr + cols).to(tl.float32)[None, :]).to(
        tl.bfloat16
    )
    w_ctx = tl.load(w_ctx_ptr + cols[None, :] * WIDTH + cols[:, None]).to(tl.bfloat16)
    out = tl.dot(normed, w_ctx)
    out = (out + tl.load(b_ctx_ptr + cols).to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16)
    tl.store(out_ptr + row[:, None] * WIDTH + cols[None, :], out, mask=valid[:, None])


def _fake(
    backbone: torch.Tensor, coords: torch.Tensor, types: torch.Tensor, type_table: torch.Tensor, w_node: torch.Tensor, b_node: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, w_ctx: torch.Tensor, b_ctx: torch.Tensor, eps: float,
):
    return coords.new_empty(*coords.shape[:-1], 128, dtype=torch.bfloat16)


@opaque(fake=_fake, name="mpnn_ligand_node_features")
def _node_op(
    backbone: torch.Tensor, coords: torch.Tensor, types: torch.Tensor, type_table: torch.Tensor, w_node: torch.Tensor, b_node: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, w_ctx: torch.Tensor, b_ctx: torch.Tensor, eps: float,
) -> torch.Tensor:
    """``[R, M, 128]`` bf16 for ``backbone [R, 4, 3]``, ``coords [R, M, 3]`` fp32, ``types [R, M]`` int, ``type_table [120, 64]``."""
    residues, atoms = coords.shape[:2]
    rows = residues * atoms
    out = torch.empty(residues, atoms, 128, device=coords.device, dtype=torch.bfloat16)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)  # noqa: E731
    _node_kernel[grid](
        backbone, coords, types, type_table, w_node, b_node, gamma, beta, w_ctx, b_ctx, out, rows, float(eps), shape_key=both_key(rows), M=atoms
    )
    return out


def ligand_node_features(backbone, coordinates, types, type_table, w_node, b_node, gamma, beta, w_ctx, b_ctx, eps: float) -> torch.Tensor:
    """``backbone [B, L, 4, 3]`` fp32, ``coordinates [B, L, M, 3]`` fp32, ``types [B, L, M]`` -> ``[B, L, M, 128]`` bf16."""
    batch, length, atoms = coordinates.shape[:3]
    out = _node_op(
        backbone.reshape(batch * length, 4, 3).float().contiguous(),
        coordinates.reshape(batch * length, atoms, 3).float().contiguous(),
        types.reshape(batch * length, atoms).contiguous(),
        type_table.contiguous(),
        w_node.contiguous(),
        b_node.contiguous(),
        gamma.contiguous(),
        beta.contiguous(),
        w_ctx.contiguous(),
        b_ctx.contiguous(),
        eps,
    )
    return out.reshape(batch, length, atoms, 128)


__all__ = ["ligand_node_features"]
