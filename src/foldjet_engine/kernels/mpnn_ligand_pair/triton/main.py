"""The atom-pair feature chain of LigandMPNN in one kernel: per residue and ligand-atom pair ``(i, j)``::

    d    = sqrt(|y_i - y_j|^2 + 1e-6)                   # fp32
    rbf  = exp(-((d - mu_k) / sigma)^2), 16 centres in [2, 22]
    e    = rbf @ W_pair^T                               # bf16 operands, bf16-rounded like the module's autocast linear
    y    = layer_norm(e) * gamma + beta                 # fp32
    out  = y @ W_y^T + b_y                              # bf16 [rows, 128]

so the ``[B, L, M, M, 128]`` intermediates of the pair projection and the LayerNorm are never written (the original and the PyTorch backend
write and re-read each of them). No gradient to the coordinates; the parameter gradients are the backward kernel below.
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


@configured(
    "mpnn_ligand_pair_features_fwd_triton",
    key=["shape_key", "M"],
    default=[
        dict(BLOCK_M=64, num_warps=4, num_stages=2),
        dict(BLOCK_M=128, num_warps=8, num_stages=2),
        dict(BLOCK_M=32, num_warps=4, num_stages=2),
    ],
)
@triton.jit
def _pair_kernel(
    coords_ptr,
    w_pair_ptr,
    gamma_ptr,
    beta_ptr,
    w_y_ptr,
    b_y_ptr,
    out_ptr,
    rows,
    eps,
    shape_key,
    M: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = row < rows
    residue = row // (M * M)
    pair = row - residue * (M * M)
    atom_i = pair // M
    atom_j = pair - atom_i * M
    pi = (residue * M + atom_i) * 3
    pj = (residue * M + atom_j) * 3
    dx = tl.load(coords_ptr + pi, mask=valid, other=0.0) - tl.load(coords_ptr + pj, mask=valid, other=0.0)
    dy = tl.load(coords_ptr + pi + 1, mask=valid, other=0.0) - tl.load(coords_ptr + pj + 1, mask=valid, other=0.0)
    dz = tl.load(coords_ptr + pi + 2, mask=valid, other=0.0) - tl.load(coords_ptr + pj + 2, mask=valid, other=0.0)
    distance = tl.sqrt_rn(dx * dx + dy * dy + dz * dz + 1e-6)
    k = tl.arange(0, NUM_RBF)
    centre = 2.0 + k.to(tl.float32) * (20.0 / (NUM_RBF - 1))
    z = (distance[:, None] - centre[None, :]) * (NUM_RBF / 20.0)
    rbf = tl.exp(-z * z)
    cols = tl.arange(0, WIDTH)
    w_pair = tl.load(w_pair_ptr + cols[None, :] * NUM_RBF + k[:, None]).to(tl.bfloat16)  # [16, 128]
    projected = tl.dot(rbf.to(tl.bfloat16), w_pair).to(tl.bfloat16).to(tl.float32)
    mean = tl.sum(projected, axis=1) / WIDTH
    centred = projected - mean[:, None]
    rstd = 1.0 / tl.sqrt_rn(tl.sum(centred * centred, axis=1) / WIDTH + eps)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)
    beta = tl.load(beta_ptr + cols).to(tl.float32)
    normed = (centred * rstd[:, None] * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
    w_y = tl.load(w_y_ptr + cols[None, :] * WIDTH + cols[:, None]).to(tl.bfloat16)  # [k, n] = W_y[n, k]
    out = tl.dot(normed, w_y)
    out = (out + tl.load(b_y_ptr + cols).to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16)
    tl.store(out_ptr + row[:, None] * WIDTH + cols[None, :], out, mask=valid[:, None])


def _fake(coords, w_pair, gamma, beta, w_y, b_y, atoms, eps):
    return coords.new_empty(coords.shape[0] * atoms * atoms, WIDTH, dtype=torch.bfloat16)


@opaque(fake=_fake, name="mpnn_ligand_pair_features")
def _pair_op(
    coords: torch.Tensor,
    w_pair: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w_y: torch.Tensor,
    b_y: torch.Tensor,
    atoms: int,
    eps: float,
) -> torch.Tensor:
    """``[R * atoms, 128]`` bf16 for ``coords [R, atoms * 3]`` fp32 (R residues)."""
    residues = coords.shape[0]
    rows = residues * atoms * atoms
    out = torch.empty(rows, WIDTH, device=coords.device, dtype=torch.bfloat16)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)  # noqa: E731
    _pair_kernel[grid](coords, w_pair, gamma, beta, w_y, b_y, out, rows, float(eps), shape_key=both_key(rows), M=atoms)
    return out


def ligand_pair_features(
    coordinates: torch.Tensor,
    w_pair: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w_y: torch.Tensor,
    b_y: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``coordinates [B, L, M, 3]`` fp32 -> ``[B, L, M, M, 128]`` bf16."""
    batch, length, atoms = coordinates.shape[:3]
    out = _pair_op(
        coordinates.reshape(batch * length, atoms * 3).float().contiguous(),
        w_pair.contiguous(),
        gamma.contiguous(),
        beta.contiguous(),
        w_y.contiguous(),
        b_y.contiguous(),
        atoms,
        eps,
    )
    return out.reshape(batch, length, atoms, atoms, WIDTH)




@configured(
    "mpnn_ligand_pair_features_bwd_triton",
    key=["shape_key", "M"],
    scratch=("dw_pair_ptr", "dgamma_ptr", "dbeta_ptr", "db_y_ptr"),
    default=[
        dict(BLOCK_M=64, num_warps=8, num_stages=1),
        dict(BLOCK_M=32, num_warps=4, num_stages=1),
        dict(BLOCK_M=64, num_warps=4, num_stages=1),
        dict(BLOCK_M=128, num_warps=8, num_stages=1),
    ],
)
@triton.jit
def _pair_bwd_kernel(
    coords_ptr,
    w_pair_ptr,
    gamma_ptr,
    beta_ptr,
    w_y_ptr,
    dy_ptr,
    dy2_ptr,
    dw_pair_ptr,
    dgamma_ptr,
    dbeta_ptr,
    db_y_ptr,
    rows,
    eps,
    shape_key,
    M: tl.constexpr,
    HAS_DY2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Parameter gradients of the chain above for the output gradient ``dy [rows, 128]`` (+ ``dy2``, the gradient from a second consumer
    of the output, summed here instead of by a pass of its own): a persistent program recomputes the forward of each
    tile (radial basis, projection, LayerNorm) and keeps four gradients as register accumulators, one partial per program; ``dW_y`` is :func:`_pair_dwy_kernel`."""
    tiles = tl.cdiv(rows, BLOCK_M)
    cols = tl.arange(0, WIDTH)
    k = tl.arange(0, NUM_RBF)
    centre = 2.0 + k.to(tl.float32) * (20.0 / (NUM_RBF - 1))
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)
    beta = tl.load(beta_ptr + cols).to(tl.float32)
    dw_pair = tl.zeros((WIDTH, NUM_RBF), tl.float32)
    dgamma = tl.zeros((WIDTH,), tl.float32)
    dbeta = tl.zeros((WIDTH,), tl.float32)
    db_y = tl.zeros((WIDTH,), tl.float32)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row = tile.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        valid = row < rows
        residue = row // (M * M)
        pair = row - residue * (M * M)
        atom_i = pair // M
        atom_j = pair - atom_i * M
        pi = (residue * M + atom_i) * 3
        pj = (residue * M + atom_j) * 3
        dx = tl.load(coords_ptr + pi, mask=valid, other=0.0) - tl.load(coords_ptr + pj, mask=valid, other=0.0)
        dyy = tl.load(coords_ptr + pi + 1, mask=valid, other=0.0) - tl.load(coords_ptr + pj + 1, mask=valid, other=0.0)
        dz = tl.load(coords_ptr + pi + 2, mask=valid, other=0.0) - tl.load(coords_ptr + pj + 2, mask=valid, other=0.0)
        distance = tl.sqrt_rn(dx * dx + dyy * dyy + dz * dz + 1e-6)
        z = (distance[:, None] - centre[None, :]) * (NUM_RBF / 20.0)
        rbf = tl.exp(-z * z).to(tl.bfloat16)
        w_pair = tl.load(w_pair_ptr + cols[None, :] * NUM_RBF + k[:, None]).to(tl.bfloat16)  # [16, 128]
        projected = tl.dot(rbf, w_pair).to(tl.bfloat16).to(tl.float32)
        mean = tl.sum(projected, axis=1) / WIDTH
        centred = projected - mean[:, None]
        rstd = 1.0 / tl.sqrt_rn(tl.sum(centred * centred, axis=1) / WIDTH + eps)
        xhat = centred * rstd[:, None]

        dy = tl.load(dy_ptr + row[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        if HAS_DY2:
            dy2 = tl.load(dy2_ptr + row[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0)
            dy = (dy.to(tl.float32) + dy2.to(tl.float32)).to(tl.bfloat16)  # as the bf16 sum of the two gradients rounds
        db_y += tl.sum(dy.to(tl.float32), axis=0)
        w_y = tl.load(w_y_ptr + cols[:, None] * WIDTH + cols[None, :]).to(tl.bfloat16)  # [n, k] = W_y[n, k]
        d_normed = tl.dot(dy, w_y)
        dgamma += tl.sum(d_normed * xhat, axis=0)
        dbeta += tl.sum(d_normed, axis=0)
        d_xhat = d_normed * gamma[None, :]
        d_projected = rstd[:, None] * (
            d_xhat - (tl.sum(d_xhat, axis=1) / WIDTH)[:, None] - xhat * (tl.sum(d_xhat * xhat, axis=1) / WIDTH)[:, None]
        )
        dw_pair += tl.dot(tl.trans(d_projected.to(tl.bfloat16)), rbf)
    program = tl.program_id(0)
    tl.store(dw_pair_ptr + program * WIDTH * NUM_RBF + cols[:, None] * NUM_RBF + k[None, :], dw_pair)
    tl.store(dgamma_ptr + program * WIDTH + cols, dgamma)
    tl.store(dbeta_ptr + program * WIDTH + cols, dbeta)
    tl.store(db_y_ptr + program * WIDTH + cols, db_y)


# A kernel of its own: with the [128, 128] accumulator inside the kernel above, the two together spill (RTX 5090, 6e6 rows: 354 spill slots,
# 8.1 ms; split 6.6 ms). The second recompute of the pair chain and the second read of ``dy`` cost less than that.
@configured(
    "mpnn_ligand_pair_features_dwy_bwd_triton",
    key=["shape_key", "M"],
    scratch=("dw_y_ptr",),
    default=[
        dict(BLOCK_M=128, num_warps=8, num_stages=1),
        dict(BLOCK_M=64, num_warps=8, num_stages=1),
        dict(BLOCK_M=32, num_warps=4, num_stages=1),
    ],
)
@triton.jit
def _pair_dwy_kernel(
    coords_ptr,
    w_pair_ptr,
    gamma_ptr,
    beta_ptr,
    dy_ptr,
    dy2_ptr,
    dw_y_ptr,
    rows,
    eps,
    shape_key,
    M: tl.constexpr,
    HAS_DY2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """``dW_y = dy^T y`` with ``y`` (the normalised pair projection) recomputed per tile; one partial per program."""
    tiles = tl.cdiv(rows, BLOCK_M)
    cols = tl.arange(0, WIDTH)
    k = tl.arange(0, NUM_RBF)
    centre = 2.0 + k.to(tl.float32) * (20.0 / (NUM_RBF - 1))
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)
    beta = tl.load(beta_ptr + cols).to(tl.float32)
    dw_y = tl.zeros((WIDTH, WIDTH), tl.float32)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row = tile.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        valid = row < rows
        residue = row // (M * M)
        pair = row - residue * (M * M)
        atom_i = pair // M
        atom_j = pair - atom_i * M
        pi = (residue * M + atom_i) * 3
        pj = (residue * M + atom_j) * 3
        dx = tl.load(coords_ptr + pi, mask=valid, other=0.0) - tl.load(coords_ptr + pj, mask=valid, other=0.0)
        dyy = tl.load(coords_ptr + pi + 1, mask=valid, other=0.0) - tl.load(coords_ptr + pj + 1, mask=valid, other=0.0)
        dz = tl.load(coords_ptr + pi + 2, mask=valid, other=0.0) - tl.load(coords_ptr + pj + 2, mask=valid, other=0.0)
        distance = tl.sqrt_rn(dx * dx + dyy * dyy + dz * dz + 1e-6)
        z = (distance[:, None] - centre[None, :]) * (NUM_RBF / 20.0)
        rbf = tl.exp(-z * z).to(tl.bfloat16)
        w_pair = tl.load(w_pair_ptr + cols[None, :] * NUM_RBF + k[:, None]).to(tl.bfloat16)  # [16, 128]
        projected = tl.dot(rbf, w_pair).to(tl.bfloat16).to(tl.float32)
        mean = tl.sum(projected, axis=1) / WIDTH
        centred = projected - mean[:, None]
        rstd = 1.0 / tl.sqrt_rn(tl.sum(centred * centred, axis=1) / WIDTH + eps)
        normed = (centred * rstd[:, None] * gamma[None, :] + beta[None, :]).to(tl.bfloat16)

        dy = tl.load(dy_ptr + row[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        if HAS_DY2:
            dy2 = tl.load(dy2_ptr + row[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0)
            dy = (dy.to(tl.float32) + dy2.to(tl.float32)).to(tl.bfloat16)  # as in the kernel above
        dw_y = tl.dot(tl.trans(dy), normed, dw_y)
    tl.store(dw_y_ptr + tl.program_id(0) * WIDTH * WIDTH + cols[:, None] * WIDTH + cols[None, :], dw_y)


def _backward_fake(coords, w_pair, gamma, beta, w_y, dy, dy2, atoms, eps):
    f = lambda *s: coords.new_empty(*s, dtype=torch.float32)  # noqa: E731
    return f(WIDTH, NUM_RBF), f(WIDTH), f(WIDTH), f(WIDTH, WIDTH), f(WIDTH)


@opaque(fake=_backward_fake, name="mpnn_ligand_pair_features_bwd")
def _pair_backward_op(
    coords: torch.Tensor,
    w_pair: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w_y: torch.Tensor,
    dy: torch.Tensor,
    dy2: torch.Tensor,
    atoms: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dw_pair [128, 16], dgamma, dbeta, dw_y [128, 128], db_y)`` fp32 for ``coords [R, atoms * 3]`` and ``dy [R * atoms * atoms, 128]``
    (``dy2``: a second output gradient of that shape, or a 1-element dummy)."""
    rows = dy.shape[0]
    device = coords.device
    programs = 2 * torch.cuda.get_device_properties(device).multi_processor_count
    z = lambda *s: torch.zeros(programs, *s, device=device, dtype=torch.float32)  # noqa: E731
    dw_pair, dgamma, dbeta, dw_y, db_y = z(WIDTH, NUM_RBF), z(WIDTH), z(WIDTH), z(WIDTH, WIDTH), z(WIDTH)
    grid = lambda meta: (min(programs, triton.cdiv(rows, meta["BLOCK_M"])),)  # noqa: E731
    _pair_bwd_kernel[grid](
        coords, w_pair, gamma, beta, w_y, dy, dy2, dw_pair, dgamma, dbeta, db_y, rows, float(eps), shape_key=both_key(rows), M=atoms,
        HAS_DY2=dy2.numel() > 1,
    )
    grid_y = lambda meta: (min(programs, triton.cdiv(rows, meta["BLOCK_M"])),)  # noqa: E731
    _pair_dwy_kernel[grid_y](
        coords, w_pair, gamma, beta, dy, dy2, dw_y, rows, float(eps), shape_key=both_key(rows), M=atoms, HAS_DY2=dy2.numel() > 1
    )
    return dw_pair.sum(0), dgamma.sum(0), dbeta.sum(0), dw_y.sum(0), db_y.sum(0)


def ligand_pair_features_backward(
    coordinates: torch.Tensor,
    w_pair: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w_y: torch.Tensor,
    grads: tuple[torch.Tensor, ...],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parameter gradients ``(dw_pair, dgamma, dbeta, dw_y, db_y)`` (fp32) of :func:`ligand_pair_features` for the output gradients ``grads``
    (``[B, L, M, M, 128]`` each, one per consumer of the output; their sum is the gradient)."""
    batch, length, atoms = coordinates.shape[:3]
    first = grads[0]
    for extra in grads[1:-1]:
        first = first + extra
    second = grads[-1] if len(grads) > 1 else None
    return _pair_backward_op(
        coordinates.reshape(batch * length, atoms * 3).float().contiguous(),
        w_pair.contiguous(),
        gamma.contiguous(),
        beta.contiguous(),
        w_y.contiguous(),
        first.reshape(-1, WIDTH).to(torch.bfloat16).contiguous(),
        second.reshape(-1, WIDTH).to(torch.bfloat16).contiguous() if second is not None else coordinates.new_empty(1, dtype=torch.bfloat16),
        atoms,
        eps,
    )


__all__ = ["ligand_pair_features", "ligand_pair_features_backward"]
