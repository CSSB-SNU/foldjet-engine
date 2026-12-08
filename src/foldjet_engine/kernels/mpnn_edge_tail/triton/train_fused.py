"""ProteinMPNN encoder edge tail in training: one forward kernel, one backward dX kernel, one split-K weight-gradient kernel.

The same chain, roundings and dropout stream as ``compute.py`` (three forward and four backward kernels), with the intermediates
that only the next stage read kept in the program instead of going through memory. Per edge row and in units of one ``[128]`` bf16
vector the traffic is::

    compute.py   forward 10 (3 + 3 + 4)      backward 15 (norm 4, dX 4 + 4, edge 3)
    here         forward  5 (edge in; pre, hidden, values, out)
                 backward 8 (dout, values, hidden, pre in; dupdate, dhidden, dpre, dedge out)

The two GELU outputs are not stored at all: the weight-gradient kernel recomputes them from ``pre`` / ``hidden`` on load.
"""

from __future__ import annotations

import functools

import torch

import triton
import triton.language as tl

from foldjet_engine.kernels._launch_config import configured, gpu_key, table
from foldjet_engine.kernels._shape_key import BOTH_ROWS, _floor_clamp, both_key

#: The op names in the launch tables, the requirements and the pretuner.
FORWARD_OP = "mpnn_edge_tail_fwd_fused_saveact_triton"
BACKWARD_OP = "mpnn_edge_tail_bwd_fused_saveact_triton"
WGRAD_OP = "mpnn_edge_tail_wgrad_triton"


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _gelu_grad(x):
    return 0.5 * (1.0 + tl.erf(x * 0.7071067811865476)) + x * 0.3989422804014327 * tl.exp(-0.5 * x * x)


@configured(
    FORWARD_OP,
    key=["shape_key", "DROPOUT"],
    default=dict(BLOCK_M1=32, num_warps=4, num_stages=1),
)
@triton.jit
def _forward_kernel(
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
    seed_ptr,
    out_ptr,
    preactivation_ptr,
    hidden_ptr,
    values_ptr,
    keep_ptr,
    rows,
    shape_key,
    keep_probability,
    dropout_scale,
    eps,
    W1_ROW_STRIDE: tl.constexpr,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    DROPOUT: tl.constexpr,
):
    """``compute._project_edge`` + ``_project_hidden`` + ``_project_output`` of a row tile."""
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
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M1
    row_block = row0 + local
    valid = row_block < rows
    live = valid[:, None]
    offsets = row_block[:, None] * WIDTH + columns[None, :]
    edge = tl.load(edge_ptr + offsets, mask=live, other=0.0).to(tl.bfloat16)
    groups = row_block // NEIGHBORS
    query = tl.load(query_ptr + groups[:, None] * WIDTH + columns[None, :], mask=live, other=0.0).to(tl.float32)
    neighbor_rows = tl.load(index_ptr + row_block, mask=valid, other=0)
    neighbor = tl.load(table_ptr + neighbor_rows[:, None] * WIDTH + columns[None, :], mask=live, other=0.0).to(tl.float32)

    projected = tl.dot(edge, tl.load(w1_pointers).to(tl.bfloat16))
    preactivation = (projected + query + neighbor).to(tl.bfloat16)
    tl.store(preactivation_ptr + offsets, preactivation, mask=live)
    activated = _gelu(preactivation.to(tl.float32)).to(tl.bfloat16)
    hidden = (tl.dot(activated, tl.load(w2_pointers).to(tl.bfloat16)) + b2[None, :]).to(tl.bfloat16)
    tl.store(hidden_ptr + offsets, hidden, mask=live)
    activated_hidden = _gelu(hidden.to(tl.float32)).to(tl.bfloat16)
    update = tl.dot(activated_hidden, tl.load(w3_pointers).to(tl.bfloat16)) + b3[None, :]
    if DROPOUT:
        # the int32 element offset: the same Philox stream as compute._project_output
        keep = tl.rand(tl.load(seed_ptr), offsets.to(tl.int32), n_rounds=7) < keep_probability
        update = tl.where(keep, update * dropout_scale, 0.0)
        bits = tl.reshape(keep, (BLOCK_M1, WIDTH // 32, 32)).to(tl.uint32)
        words = tl.sum(bits << tl.arange(0, 32)[None, None, :], axis=2)
        word_offsets = row_block[:, None] * (WIDTH // 32) + tl.arange(0, WIDTH // 32)[None, :]
        tl.store(keep_ptr + word_offsets, words, mask=live)
    values = (edge.to(tl.float32) + update).to(tl.bfloat16)
    tl.store(values_ptr + offsets, values, mask=live)
    values_f32 = values.to(tl.float32)
    mean = tl.sum(values_f32, axis=1) / WIDTH
    centered = values_f32 - mean[:, None]
    rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=1) / WIDTH + eps)
    normalized = centered * rstd[:, None] * gamma[None, :] + beta[None, :]
    tl.store(out_ptr + offsets, normalized.to(tl.bfloat16), mask=live)


@configured(
    BACKWARD_OP,
    key=["shape_key", "DROPOUT"],
    default=dict(BLOCK_M1=32, num_warps=4, num_stages=1),
    reset_to_zero=["grad_norm_weight_ptr", "grad_norm_bias_ptr", "grad_output_bias_ptr", "grad_hidden_bias_ptr", "grad_query_ptr"],
)
@triton.jit
def _backward_kernel(
    grad_out_ptr,
    values_ptr,
    keep_ptr,
    hidden_ptr,
    preactivation_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    gamma_ptr,
    grad_update_ptr,
    grad_hidden_ptr,
    grad_preactivation_ptr,
    grad_edge_ptr,
    grad_query_ptr,
    grad_norm_weight_ptr,
    grad_norm_bias_ptr,
    grad_output_bias_ptr,
    grad_hidden_bias_ptr,
    rows,
    groups_total,
    shape_key,
    dropout_scale,
    eps,
    W1_ROW_STRIDE: tl.constexpr,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    DROPOUT: tl.constexpr,
):
    """``compute._norm_backward`` + both ``_project_backward`` + ``_edge_backward`` of a row tile.

    The neighbour gradient stays outside (ATen's sort-and-segment reduction over the returned ``grad_preactivation``): the rows of a
    tile hit distinct neighbours, so an in-kernel scatter is one fp32 atomic per element.
    """
    columns = tl.arange(0, WIDTH)
    local = tl.arange(0, BLOCK_M1)
    gamma = tl.load(gamma_ptr + columns).to(tl.float32)
    # [out, in] weights as stored: backward contracts over `out`
    w3_pointers = w3_ptr + columns[:, None] * WIDTH + columns[None, :]
    w2_pointers = w2_ptr + columns[:, None] * WIDTH + columns[None, :]
    w1_pointers = w1_ptr + columns[:, None] * W1_ROW_STRIDE + columns[None, :]
    sum_norm_weight = tl.zeros((WIDTH,), tl.float32)
    sum_norm_bias = tl.zeros((WIDTH,), tl.float32)
    sum_output_bias = tl.zeros((WIDTH,), tl.float32)
    sum_hidden_bias = tl.zeros((WIDTH,), tl.float32)
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M1
    row_block = row0 + local
    valid = row_block < rows
    live = valid[:, None]
    offsets = row_block[:, None] * WIDTH + columns[None, :]

    values = tl.load(values_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    mean = tl.sum(values, axis=1) / WIDTH
    centered = values - mean[:, None]
    rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=1) / WIDTH + eps)
    normalized = centered * rstd[:, None]
    grad_out = tl.load(grad_out_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    scaled = grad_out * gamma[None, :]
    grad_values = rstd[:, None] * (
        scaled - (tl.sum(scaled, axis=1) / WIDTH)[:, None] - normalized * (tl.sum(scaled * normalized, axis=1) / WIDTH)[:, None]
    )
    sum_norm_weight += tl.sum(tl.where(live, grad_out * normalized, 0.0), axis=0)
    sum_norm_bias += tl.sum(tl.where(live, grad_out, 0.0), axis=0)
    grad_update = grad_values
    if DROPOUT:
        word_offsets = row_block[:, None] * (WIDTH // 32) + columns[None, :] // 32
        words = tl.load(keep_ptr + word_offsets, mask=live, other=0).to(tl.uint32)
        keep = ((words >> (columns[None, :] % 32)) & 1) != 0
        grad_update = tl.where(keep, grad_values * dropout_scale, 0.0)
    sum_output_bias += tl.sum(tl.where(live, grad_update, 0.0), axis=0)
    grad_update_low = grad_update.to(tl.bfloat16)
    tl.store(grad_update_ptr + offsets, grad_update_low, mask=live)
    residual = grad_values.to(tl.bfloat16)

    hidden = tl.load(hidden_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    grad_hidden = tl.dot(grad_update_low, tl.load(w3_pointers).to(tl.bfloat16)) * _gelu_grad(hidden)
    sum_hidden_bias += tl.sum(tl.where(live, grad_hidden, 0.0), axis=0)
    grad_hidden_low = grad_hidden.to(tl.bfloat16)
    tl.store(grad_hidden_ptr + offsets, grad_hidden_low, mask=live)

    preactivation = tl.load(preactivation_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    grad_preactivation = (tl.dot(grad_hidden_low, tl.load(w2_pointers).to(tl.bfloat16)) * _gelu_grad(preactivation)).to(tl.bfloat16)
    tl.store(grad_preactivation_ptr + offsets, grad_preactivation, mask=live)
    grad_edge = tl.dot(grad_preactivation, tl.load(w1_pointers).to(tl.bfloat16)) + residual.to(tl.float32)
    tl.store(grad_edge_ptr + offsets, grad_edge.to(tl.bfloat16), mask=live)

    # the query gradient: broadcast over the neighbour axis in forward, so a tile reduces it to a few atomics
    grad_preactivation_f32 = tl.where(live, grad_preactivation.to(tl.float32), 0.0)
    groups = row_block // NEIGHBORS
    first_group = row0 // NEIGHBORS
    for span in tl.static_range((BLOCK_M1 + NEIGHBORS - 2) // NEIGHBORS + 1):
        group = first_group + span
        selected = valid & (groups == group)
        tl.atomic_add(
            grad_query_ptr + group * WIDTH + columns,
            tl.sum(tl.where(selected[:, None], grad_preactivation_f32, 0.0), axis=0),
            mask=(group < groups_total) & (columns < WIDTH),
            sem="relaxed",
        )
    tl.atomic_add(grad_norm_weight_ptr + columns, sum_norm_weight, sem="relaxed")
    tl.atomic_add(grad_norm_bias_ptr + columns, sum_norm_bias, sem="relaxed")
    tl.atomic_add(grad_output_bias_ptr + columns, sum_output_bias, sem="relaxed")
    tl.atomic_add(grad_hidden_bias_ptr + columns, sum_hidden_bias, sem="relaxed")


@configured(
    WGRAD_OP,
    key=["shape_key", "GELU"],
    default=dict(BLOCK_R=32, PARTS=170, num_warps=4, num_stages=2),
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _wgrad_kernel(
    grad_ptr,
    input_ptr,
    out_ptr,
    rows,
    shape_key,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    PARTS: tl.constexpr,
    GELU: tl.constexpr,
):
    """``out[o, i] += sum_r grad[r, o] * f(input[r, i])`` (``f`` = GELU of the bf16 pre-activation, or the identity).

    Split-K: program ``p`` of ``PARTS`` walks the row tiles ``p, p + PARTS, ...`` into one ``[128, 128]`` fp32 accumulator and adds
    it into the zeroed output.
    """
    columns = tl.arange(0, WIDTH)
    accumulator = tl.zeros((WIDTH, WIDTH), tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(rows, BLOCK_R), tl.num_programs(0)):
        row_block = tile.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        live = (row_block < rows)[:, None]
        offsets = row_block[:, None] * WIDTH + columns[None, :]
        grad = tl.load(grad_ptr + offsets, mask=live, other=0.0)
        value = tl.load(input_ptr + offsets, mask=live, other=0.0)
        if GELU:
            value = _gelu(value.to(tl.float32)).to(tl.bfloat16)
        accumulator = tl.dot(tl.trans(grad), value, accumulator)
    tl.atomic_add(out_ptr + columns[:, None] * WIDTH + columns[None, :], accumulator, sem="relaxed")


# ---- launchers (called from the opaque ops of compute.py, whose outputs they match) ----
def enabled(rows: int, neighbors: int, device: torch.device) -> bool:
    """Whether the current card's launch table carries the fused backward at this row bucket and neighbour count. The path is opt-in
    per measured bucket: any other launch (another card, short inputs, another K) keeps the seven kernels of ``compute.py``."""
    return f"M={_floor_clamp(rows, BOTH_ROWS)},NEIGHBORS={neighbors}" in _buckets(gpu_key(device))


@functools.cache
def _buckets(gpu: str) -> frozenset[str]:
    return frozenset(key.split("|")[1] for key in table("mpnn_edge_tail", gpu).get(BACKWARD_OP, {}))


def _low(dtype: torch.dtype, *weights: torch.Tensor) -> list[torch.Tensor]:
    """The weights in the GEMM dtype, converted once per launch. A kernel reads a whole [128, 128] weight for every row tile; fp32
    masters (autocast training) made these two kernels 1.7x slower than bf16 ones (RTX 5090, 460800 rows: 964 vs 559 us forward,
    1237 vs 677 us backward). The same round-to-nearest the in-kernel cast applies."""
    return [w.to(dtype) for w in weights]


def forward(edge, query, neighbor_table, index, w1, w2, b2, w3, b3, gamma, beta, seed, eps, dropout_probability, neighbors):
    """``(out, preactivation, hidden, values, keep)``, the five outputs of ``compute._launch_forward``."""
    w1, w2, w3 = _low(edge.dtype, w1, w2, w3)
    rows, width = edge.shape
    dropout = dropout_probability > 0.0
    out, preactivation, hidden, values = (torch.empty_like(edge) for _ in range(4))
    keep = torch.empty(rows * (width // 32) if dropout else 1, device=edge.device, dtype=torch.int32)
    _forward_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M1"]),)](
        edge,
        query,
        neighbor_table,
        index,
        w1,
        w2,
        b2,
        w3,
        b3,
        gamma,
        beta,
        seed,
        out,
        preactivation,
        hidden,
        values,
        keep,
        rows,
        both_key(rows, NEIGHBORS=neighbors),
        1.0 - dropout_probability,
        1.0 / (1.0 - dropout_probability) if dropout else 1.0,
        eps,
        W1_ROW_STRIDE=w1.stride(0),
        NEIGHBORS=neighbors,
        WIDTH=width,
        DROPOUT=dropout,
    )
    return out, preactivation, hidden, values, keep


def weight_gradient(grad: torch.Tensor, activation: torch.Tensor, gelu: bool) -> torch.Tensor:
    """``grad.t() @ f(activation)`` for bf16 ``[rows, 128]`` operands, rounded to their dtype as the cuBLAS call is."""
    rows, width = grad.shape
    out = torch.zeros(width, width, device=grad.device, dtype=torch.float32)
    _wgrad_kernel[lambda meta: (min(meta["PARTS"], triton.cdiv(rows, meta["BLOCK_R"])),)](
        grad, activation, out, rows, both_key(rows), WIDTH=width, GELU=gelu
    )
    return out.to(grad.dtype)


def backward(
    grad_out, preactivation, hidden, values, keep, edge, index, w1, w2, w3, gamma, nodes, eps, dropout_probability, neighbors
):
    """The ten gradients of ``compute._launch_backward``, in its order."""
    w1, w2, w3 = _low(edge.dtype, w1, w2, w3)
    rows, width = edge.shape
    dropout = dropout_probability > 0.0
    grad_update, grad_hidden, grad_preactivation, grad_edge = (torch.empty_like(edge) for _ in range(4))
    # one accumulator per gradient, all filled by the one launch
    zeros = lambda *shape: torch.zeros(shape, device=edge.device, dtype=torch.float32)
    grad_norm_weight, grad_norm_bias, grad_output_bias, grad_hidden_bias = (zeros(width) for _ in range(4))
    grad_query = zeros(nodes, width)
    _backward_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M1"]),)](
        grad_out,
        values,
        keep,
        hidden,
        preactivation,
        w1,
        w2,
        w3,
        gamma,
        grad_update,
        grad_hidden,
        grad_preactivation,
        grad_edge,
        grad_query,
        grad_norm_weight,
        grad_norm_bias,
        grad_output_bias,
        grad_hidden_bias,
        rows,
        nodes,
        both_key(rows, NEIGHBORS=neighbors),
        1.0 / (1.0 - dropout_probability) if dropout else 1.0,
        eps,
        W1_ROW_STRIDE=w1.stride(0),
        NEIGHBORS=neighbors,
        WIDTH=width,
        DROPOUT=dropout,
    )
    return (
        grad_edge,
        grad_query,
        torch.ops.aten.embedding_dense_backward(grad_preactivation, index, nodes, -1, False),
        weight_gradient(grad_preactivation, edge, gelu=False),
        weight_gradient(grad_hidden, preactivation, gelu=True),
        weight_gradient(grad_update, hidden, gelu=True),
        grad_hidden_bias,
        grad_output_bias,
        grad_norm_weight,
        grad_norm_bias,
    )
