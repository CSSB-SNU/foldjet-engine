"""The node-side blocks of an encoder layer's packed ``[query, edge, neighbour]`` projection, no-grad: ONE kernel.

::

    query    = bf16(x @ Wq^T + b)           (the bias with the query block)
    neighbour = bf16(x @ Wn^T)

Under autocast the reference is two ``F.linear`` calls on slices of the packed ``[128, 384]`` weight: each casts its weight slice to bf16
(one elementwise kernel) and runs one GEMM, so a pair costs four launches of a few microseconds each, and an evaluation step at short length
is a chain of ~100 dependent launches. This kernel reads the fp32 (or bf16) packed weight where it lies, casts the node states in registers
and writes both bf16 results: the same roundings (bf16 operands, fp32 accumulation, one bf16 rounding of each output).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import device_constant, opaque
from foldjet_engine.kernels._launch_config import configured, gpu_key, table
from foldjet_engine.kernels._shape_key import both_key

OP = "mpnn_node_message_fwd_project_triton"


@configured(OP, key=["shape_key"], default=dict(BLOCK_M=16, num_warps=4, num_stages=1))
@triton.jit
def _node_projection_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    query_ptr,
    neighbor_ptr,
    rows,
    shape_key,
    WEIGHT_STRIDE: tl.constexpr,
    NEIGHBOR_OFFSET: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    columns = tl.arange(0, WIDTH)
    offsets = local[:, None] * WIDTH + columns[None, :]
    x = tl.load(x_ptr + row0 * WIDTH + offsets, mask=valid[:, None], other=0.0).to(tl.bfloat16)
    # [in, out] views of the [out, in] blocks of the packed weight
    query = tl.dot(x, tl.load(weight_ptr + columns[:, None] + columns[None, :] * WEIGHT_STRIDE).to(tl.bfloat16))
    query = query + tl.load(bias_ptr + columns).to(tl.float32)[None, :]
    tl.store(query_ptr + row0 * WIDTH + offsets, query.to(tl.bfloat16), mask=valid[:, None])
    neighbor = tl.dot(x, tl.load(weight_ptr + NEIGHBOR_OFFSET + columns[:, None] + columns[None, :] * WEIGHT_STRIDE).to(tl.bfloat16))
    tl.store(neighbor_ptr + row0 * WIDTH + offsets, neighbor.to(tl.bfloat16), mask=valid[:, None])


def _fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, neighbor_offset: int) -> list[torch.Tensor]:
    return [x.new_empty(x.shape, dtype=torch.bfloat16), x.new_empty(x.shape, dtype=torch.bfloat16)]


@opaque(fake=_fake, name="mpnn_node_projection_fwd_v1")
def _launch(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, neighbor_offset: int) -> list[torch.Tensor]:
    rows, width = x.shape
    query = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    neighbor = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    _node_projection_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)](
        x,
        weight,
        bias,
        query,
        neighbor,
        rows,
        both_key(rows),
        WEIGHT_STRIDE=weight.stride(0),
        NEIGHBOR_OFFSET=neighbor_offset,
        WIDTH=width,
    )
    return [query, neighbor]


@device_constant
def tuned_for_this_card() -> bool:
    """Whether the current card's launch tables carry this kernel (opt-in per card, like the one-kernel edge tail)."""
    return OP in table("mpnn_node_message", gpu_key())


def triton_node_projection(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, neighbor_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(x Wq^T + b), bf16(x Wn^T))`` with ``Wq`` = ``weight[:, :128]`` and ``Wn`` = ``weight[:, neighbor_offset : neighbor_offset + 128]``
    of the packed ``[128, 384]`` projection (fp32 or bf16, any row stride); ``x`` ``[rows, 128]`` contiguous (fp32 or bf16)."""
    query, neighbor = _launch(x, weight, bias, neighbor_offset)
    return query, neighbor


__all__ = ["triton_node_projection", "tuned_for_this_card"]
