"""ProteinMPNN's edge input projection and structural mask as one kernel: ``where(edge_mask, W x + b, 0)`` on ``[rows, 128]`` edge features.

The reference runs three launches (the autocast cast of the fp32 edge features to bf16, the GEMM, the ``where``) over edge-sized tensors;
here the features are read once in their own dtype, cast to bf16 in registers, multiplied, rounded to bf16 (the GEMM output of the
reference) and masked, and the bf16 result is written once.

Backward: one persistent kernel. Each program loops over its row tiles: masks the incoming gradient, writes ``dX = (mask * dY) W`` and
accumulates ``dW = (mask * dY)^T X`` and ``db`` in registers; the ``[programs, 128, 128]`` partials are reduced by one deterministic sum. No
cast copy of the features, no masked-gradient tensor.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

WIDTH = 128


def _shape_key(rows: int, **axes: int) -> int:
    return both_key(rows, **axes)


@functools.cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


@configured("mpnn_edge_input_fwd_triton", key=["shape_key"], default=dict(BLOCK_M=64, num_warps=4, num_stages=2))
@triton.jit
def _edge_input_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    mask_ptr,
    out_ptr,
    rows,
    shape_key,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    tile_off = local[:, None] * WIDTH + cols[None, :]
    x = tl.load(x_ptr + row0 * WIDTH + tile_off, mask=valid[:, None], other=0.0).to(tl.bfloat16)
    w = tl.load(w_ptr + cols[None, :] * WIDTH + cols[:, None]).to(tl.bfloat16)  # [in, out]
    bias = tl.load(b_ptr + cols).to(tl.float32)
    projected = (tl.dot(x, w) + bias[None, :]).to(tl.bfloat16)
    keep = tl.load(mask_ptr + row0 + local, mask=valid, other=0.0).to(tl.float32) != 0.0
    tl.store(out_ptr + row0 * WIDTH + tile_off, tl.where(keep[:, None], projected, 0.0).to(tl.bfloat16), mask=valid[:, None])


@configured("mpnn_edge_input_bwd_triton", key=["shape_key"], default=dict(BLOCK_M=64, num_warps=8, num_stages=2))
@triton.jit
def _edge_input_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    mask_ptr,
    dx_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    rows,
    shape_key,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    tiles = tl.cdiv(rows, BLOCK_M)
    local = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, WIDTH)
    w = tl.load(w_ptr + cols[:, None] * WIDTH + cols[None, :]).to(tl.bfloat16)  # [out, in]
    dw = tl.zeros((WIDTH, WIDTH), tl.float32)
    db = tl.zeros((WIDTH,), tl.float32)
    for tile in range(program, tiles, programs):
        row0 = tile.to(tl.int64) * BLOCK_M
        valid = local < rows - row0
        tile_off = local[:, None] * WIDTH + cols[None, :]
        keep = tl.load(mask_ptr + row0 + local, mask=valid, other=0.0).to(tl.float32) != 0.0
        dy = tl.load(dy_ptr + row0 * WIDTH + tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
        dy = tl.where(keep[:, None], dy, 0.0).to(tl.bfloat16)
        tl.store(dx_ptr + row0 * WIDTH + tile_off, tl.dot(dy, w), mask=valid[:, None])
        x = tl.load(x_ptr + row0 * WIDTH + tile_off, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        dw = tl.dot(tl.trans(dy), x, dw)
        db += tl.sum(dy.to(tl.float32), axis=0)
    tl.store(dw_partial_ptr + program * WIDTH * WIDTH + cols[:, None] * WIDTH + cols[None, :], dw)
    tl.store(db_partial_ptr + program * WIDTH + cols, db)


def _forward_fake(x, weight, bias, mask):
    return x.new_empty(x.shape, dtype=torch.bfloat16)


@opaque(fake=_forward_fake, name="mpnn_edge_input_fwd_v1")
def _forward_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``x`` ``[rows, 128]`` fp32 / bf16, ``mask`` ``[rows]`` (any float / bool dtype) -> bf16 ``[rows, 128]``."""
    rows = x.shape[0]
    out = torch.empty((rows, WIDTH), device=x.device, dtype=torch.bfloat16)
    _edge_input_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)](x, weight, bias, mask, out, rows, _shape_key(rows), WIDTH=WIDTH)
    return out


def _backward_fake(dy, x, weight, mask, programs: int):
    return (
        x.new_empty(x.shape),
        weight.new_empty(weight.shape, dtype=torch.float32),
        weight.new_empty(WIDTH, dtype=torch.float32),
    )


@opaque(fake=_backward_fake, name="mpnn_edge_input_bwd_v1")
def _backward_op(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor, programs: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dX in ``x``'s dtype, dW fp32, db fp32). ``programs``: the persistent grid (at most; fewer when the tiles are fewer)."""
    rows = x.shape[0]
    dx = torch.empty_like(x)
    dw_partial = torch.empty((programs, WIDTH, WIDTH), device=x.device, dtype=torch.float32)
    db_partial = torch.empty((programs, WIDTH), device=x.device, dtype=torch.float32)
    launched = [0]

    def grid(meta):
        launched[0] = min(programs, triton.cdiv(rows, meta["BLOCK_M"]))
        return (launched[0],)

    _edge_input_bwd_kernel[grid](dy, x, weight, mask, dx, dw_partial, db_partial, rows, _shape_key(rows), WIDTH=WIDTH)
    with torch.autocast("cuda", enabled=False):
        return dx, dw_partial[: launched[0]].sum(dim=0), db_partial[: launched[0]].sum(dim=0)


class _MaskedEdgeProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mask):
        out = _forward_op(x, weight, bias, mask)
        ctx.save_for_backward(x, weight, mask)
        ctx.dtypes = (weight.dtype, bias.dtype)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, mask = ctx.saved_tensors
        programs = 2 * _sm_count(x.device.index if x.device.index is not None else torch.cuda.current_device())
        dx, dw, db = _backward_op(dy.contiguous(), x, weight, mask, programs)
        return dx, dw.to(ctx.dtypes[0]), db.to(ctx.dtypes[1]), None


def masked_edge_projection(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
    """``where(edge_mask, x @ weight.T + bias, 0)`` as bf16, ``x`` ``[..., 128]`` (fp32 / bf16), ``edge_mask`` ``x.shape[:-1]``."""
    flat = x.reshape(-1, WIDTH).contiguous()
    mask = edge_mask.reshape(-1).contiguous()
    return _MaskedEdgeProjection.apply(flat, weight, bias, mask).reshape(x.shape)


__all__ = ["masked_edge_projection"]
