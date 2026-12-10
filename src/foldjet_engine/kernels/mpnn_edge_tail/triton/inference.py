"""No-save ProteinMPNN encoder edge tail for inference: ONE kernel, ONE edge-sized read and ONE edge-sized write.

::

    pre    = bf16(edge @ W1e^T + query[group] + neighbor[index])
    hidden = bf16(gelu(bf16(gelu(pre) @ W2^T + b2)) @ W3^T + b3)      (the update)
    out    = layer_norm(bf16(edge + update))

The saved-activation forward (``compute.py``) is three kernels that write six edge-sized tensors for the backward (preactivation, the
activations, the hidden values, the pre-norm values, the output); under ``no_grad`` nothing reads them. This kernel keeps the chain in
registers and shared memory per row tile, so a launch moves 2 x 256 B per edge row instead of 8 x 256 B and the three GEMMs run
back to back (RTX 5090, 196608 rows: 232 us against 310 us for the three kernels). The roundings are those of the saved-activation
forward -- the preactivation is one fp32 sum rounded once, the GEMM outputs, the activations and the pre-norm values are bf16, the
LayerNorm statistics fp32 -- so the two forwards agree to the accumulation order of the GEMMs. No dropout (evaluation only).

The three weights are read where they are used (L1 / L2 keep them): holding them in registers across tiles made every config slower
(register spills at 4 warps, 255 registers). ``W1_ROW_STRIDE``: the edge block of the packed ``[128, 384]`` projection is a slice.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import device_constant, opaque
from foldjet_engine.kernels._launch_config import configured, gpu_key, table
from foldjet_engine.kernels._shape_key import both_key

#: The op's name in the launch tables, the requirements and the pretuner.
OP = "mpnn_edge_tail_fwd_fused_nosave_triton"


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@configured(
    OP,
    key=["shape_key"],
    default=dict(BLOCK_M1=64, TILES=1, num_warps=8, num_stages=1),
)
@triton.jit
def _edge_tail_fused_kernel(
    edge_ptr,
    query_ptr,
    table_ptr,
    index_ptr,
    w1_ptr,
    w2_ptr,
    b2_ptr,
    w3_ptr,
    b3_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    rows,
    shape_key,
    eps,
    W1_ROW_STRIDE: tl.constexpr,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    TILES: tl.constexpr,
):
    columns = tl.arange(0, WIDTH)
    local = tl.arange(0, BLOCK_M1)
    # [in, out] views of the nn.Linear [out, in] weights: the transpose is addressing, never a copy
    w1_pointers = w1_ptr + columns[:, None] + columns[None, :] * W1_ROW_STRIDE
    w2_pointers = w2_ptr + columns[:, None] + columns[None, :] * WIDTH
    w3_pointers = w3_ptr + columns[:, None] + columns[None, :] * WIDTH
    b2 = tl.load(b2_ptr + columns).to(tl.float32)
    b3 = tl.load(b3_ptr + columns).to(tl.float32)
    gamma = tl.load(gamma_ptr + columns).to(tl.float32)
    beta = tl.load(beta_ptr + columns).to(tl.float32)
    for tile in range(TILES):
        row0 = (tl.program_id(0).to(tl.int64) * TILES + tile) * BLOCK_M1  # the tile's first row (int64)
        valid = local < rows - row0
        offsets = local[:, None] * WIDTH + columns[None, :]  # in-tile (int32)
        edge = tl.load(edge_ptr + row0 * WIDTH + offsets, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        group0 = row0 // NEIGHBORS  # int64; the tile's groups relative to it stay int32
        groups = ((row0 - group0 * NEIGHBORS).to(tl.int32) + local) // NEIGHBORS
        query = tl.load(query_ptr + group0 * WIDTH + groups[:, None] * WIDTH + columns[None, :], mask=valid[:, None], other=0.0)
        neighbor_rows = tl.load(index_ptr + row0 + local, mask=valid, other=0)
        neighbor = tl.load(table_ptr + neighbor_rows[:, None] * WIDTH + columns[None, :], mask=valid[:, None], other=0.0)

        projected = tl.dot(edge, tl.load(w1_pointers).to(tl.bfloat16))
        preactivation = (projected + query.to(tl.float32) + neighbor.to(tl.float32)).to(tl.bfloat16)
        activated = _gelu(preactivation.to(tl.float32)).to(tl.bfloat16)
        hidden = (tl.dot(activated, tl.load(w2_pointers).to(tl.bfloat16)) + b2[None, :]).to(tl.bfloat16)
        activated_hidden = _gelu(hidden.to(tl.float32)).to(tl.bfloat16)
        update = (tl.dot(activated_hidden, tl.load(w3_pointers).to(tl.bfloat16)) + b3[None, :]).to(tl.float32)

        values = (edge.to(tl.float32) + update).to(tl.bfloat16).to(tl.float32)
        mean = tl.sum(values, axis=1) / WIDTH
        centered = values - mean[:, None]
        rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=1) / WIDTH + eps)
        normalized = centered * rstd[:, None] * gamma[None, :] + beta[None, :]
        tl.store(out_ptr + row0 * WIDTH + offsets, normalized.to(tl.bfloat16), mask=valid[:, None])


def _fake(edge, query, table, index, w1, w2, b2, w3, b3, gamma, beta, eps: float, w1_row_stride: int) -> torch.Tensor:
    return torch.empty_like(edge)


@opaque(fake=_fake, name="mpnn_edge_tail_fused_nosave_fwd_v1")
def _launch(
    edge: torch.Tensor,
    query: torch.Tensor,
    table: torch.Tensor,
    index: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    w1_row_stride: int,
) -> torch.Tensor:
    rows, width = edge.shape
    if rows % query.shape[0]:
        raise ValueError(f"{rows} edge rows do not divide into {query.shape[0]} nodes")
    neighbors = rows // query.shape[0]
    out = torch.empty_like(edge)
    _edge_tail_fused_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M1"] * meta["TILES"]),)](
        edge,
        query,
        table,
        index,
        w1,
        w2,
        b2,
        w3,
        b3,
        gamma,
        beta,
        out,
        rows,
        both_key(rows, NEIGHBORS=neighbors),
        eps,
        W1_ROW_STRIDE=w1_row_stride,
        NEIGHBORS=neighbors,
        WIDTH=width,
    )
    return out


@device_constant
def tuned_for_this_card() -> bool:
    """Whether the launch tables of the current card carry this kernel (it is opt-in per card: a card without an entry keeps the three
    saved-activation kernels, whose tables it has tuned)."""
    return OP in table("mpnn_edge_tail", gpu_key())


def triton_edge_tail_inference(
    edge: torch.Tensor,
    query: torch.Tensor,
    table_: torch.Tensor,
    index: torch.Tensor,
    edge_weight: torch.Tensor,
    hidden_weight: torch.Tensor,
    hidden_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``layer_norm(edge + W3 gelu(W2 gelu(edge W1e^T + query + table[index]) + b2) + b3)`` for no-grad evaluation.

    ``edge`` ``[rows, 128]`` bf16 contiguous; ``query`` ``[nodes, 128]`` (``rows`` = ``nodes`` x neighbours, row ``r`` belongs to node
    ``r // neighbours``), ``table_`` ``[nodes, 128]``, ``index`` int64 ``[rows]`` into ``table_``; ``edge_weight`` the ``[128, 128]`` edge
    block of the packed projection (any row stride), the other weights ``[128, 128]`` contiguous (fp32 or bf16, the GEMMs run in bf16);
    returns bf16 ``[rows, 128]``."""
    return _launch(
        edge, query, table_, index, edge_weight, hidden_weight, hidden_bias, output_weight, output_bias, norm_weight, norm_bias, float(eps),
        edge_weight.stride(0),
    )  # fmt: skip


__all__ = ["triton_edge_tail_inference", "tuned_for_this_card"]
