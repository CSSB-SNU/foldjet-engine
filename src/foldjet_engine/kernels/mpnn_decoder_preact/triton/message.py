"""ProteinMPNN decoder message, training and evaluation, as one autograd function over the packed ``[128, 512]`` projection.

::

    pre[l, k] = q[l] + (f + p) E[l, k] We^T + p S[n] + f enc[n]          q = x Wq^T + b,  S = s Ws^T + x Wn^T,  enc = x_enc Wn^T
    r[l]      = sum_k w_k gelu(Wh gelu(pre[l, k]) + bh) / K               (and scale[l] = sum_k w_k / K)

Forward: ``mpnn_decoder_preact_fwd_node`` (the three node-sized projections in one pass, TF32 with fp32 accumulation) and the one-kernel
message ``mpnn_decoder_preact_fwd_gemm_gelu_reduce`` (training keeps the bf16 ``pre`` and hidden projection).

Backward: ``mpnn_decoder_preact_bwd_message`` runs the chain from the saved tensors per node:
``dE`` (written), ``dbh`` (per-program partials), the operands of ``dWh`` / ``dWe`` (two tall library matmuls), ``dq`` and the neighbour scatters ``dS`` / ``denc``
(relaxed fp32 atomics: the order of the adds is not fixed). ``mpnn_decoder_preact_bwd_node`` turns ``dq`` / ``dS`` / ``denc`` into ``dx`` / ``ds`` /
``dx_enc`` / ``db``; ``mpnn_decoder_preact_bwd_node_dw`` into the node blocks of ``dW``.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key
from foldjet_engine.kernels.mpnn_decoder_preact.triton import message_bwd_fused
from foldjet_engine.kernels.mpnn_decoder_preact.triton.main import _message_fused_kernel

WIDTH = 128
#: columns of the packed weight: query, edge, sequence, neighbour blocks
PACKED = 4 * WIDTH


@functools.cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _gelu_grad(x):
    cdf = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    return cdf + x * 0.3989422804014327 * tl.exp(-0.5 * x * x)


# ---------------------------------------------------------------------------------------------------------------- node side, forward
@configured("mpnn_decoder_preact_fwd_node_triton", key=["shape_key"], default=dict(BLOCK_M=16, CHUNK=32, num_warps=4, num_stages=1))
@triton.jit
def _node_fwd_kernel(
    x_ptr,
    s_ptr,
    e_ptr,
    w_ptr,
    b_ptr,
    q_ptr,
    seq_ptr,
    enc_ptr,
    rows,
    shape_key,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    inner = tl.arange(0, CHUNK)
    query = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    sequence = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    encoder = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    base = row0 * WIDTH
    for start in range(0, WIDTH, CHUNK):
        k = start + inner
        offset = local[:, None] * WIDTH + k[None, :]
        x = tl.load(x_ptr + base + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        s = tl.load(s_ptr + base + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        e = tl.load(e_ptr + base + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        # W[out, in]: the [CHUNK, WIDTH] (in, out) tile of one block
        wq = tl.load(w_ptr + cols[None, :] * (4 * WIDTH) + k[:, None]).to(tl.float32)
        ws = tl.load(w_ptr + cols[None, :] * (4 * WIDTH) + 2 * WIDTH + k[:, None]).to(tl.float32)
        wn = tl.load(w_ptr + cols[None, :] * (4 * WIDTH) + 3 * WIDTH + k[:, None]).to(tl.float32)
        query = tl.dot(x, wq, query, input_precision="tf32")
        sequence = tl.dot(s, ws, sequence, input_precision="tf32")
        sequence = tl.dot(x, wn, sequence, input_precision="tf32")
        encoder = tl.dot(e, wn, encoder, input_precision="tf32")
    bias = tl.load(b_ptr + cols).to(tl.float32)
    offset = base + local[:, None] * WIDTH + cols[None, :]
    tl.store(q_ptr + offset, query + bias[None, :], mask=valid[:, None])
    tl.store(seq_ptr + offset, sequence, mask=valid[:, None])
    tl.store(enc_ptr + offset, encoder, mask=valid[:, None])


# ---------------------------------------------------------------------------------------------------------------- message, backward
@configured(
    "mpnn_decoder_preact_bwd_message_triton",
    key=["shape_key", "NEED_DE"],
    default=dict(GROUPS=1, SUB=64, num_warps=4, num_stages=1),
    reset_to_zero=["grad_seq_ptr", "grad_enc_ptr"],
    scratch=("partial_ptr",),
)
@triton.jit
def _message_bwd_kernel(
    grad_reduced_ptr,
    pre_ptr,
    hidden_ptr,
    index_ptr,
    weight_ptr,
    future_ptr,
    past_ptr,
    hidden_weight_ptr,
    mask_ptr,
    grad_hidden_ptr,
    activated_ptr,
    scaled_ptr,
    grad_edge_ptr,
    grad_q_ptr,
    grad_seq_ptr,
    grad_enc_ptr,
    partial_ptr,
    groups_total,
    shape_key,
    neighbor_scale,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    SUB: tl.constexpr,
    GROUPS: tl.constexpr,
    NEED_DE: tl.constexpr,
):
    """``GROUPS`` nodes per program in tiles of ``SUB`` edges, from the saved ``pre`` / ``hidden``. Writes ``dh``, ``gelu(pre)`` and
    ``(f + p) dpre`` (the operands of the two weight gradients, tall matmuls of the library), ``dE``, ``dq``, the neighbour scatters
    and this program's partial ``dbh``."""
    program = tl.program_id(0)
    columns = tl.arange(0, WIDTH)
    sub = tl.arange(0, SUB)
    # [out, in] weights, loaded where used: the L1 keeps them and they take no shared memory across the dots
    edge_out_in = weight_ptr + columns[:, None] * (4 * WIDTH) + WIDTH + columns[None, :]
    hidden_out_in = hidden_weight_ptr + columns[:, None] * WIDTH + columns[None, :]
    d_hidden_bias = tl.zeros((WIDTH,), tl.float32)

    for slot in range(GROUPS):
        group = program.to(tl.int64) * GROUPS + slot
        alive = group < groups_total
        row0 = group * NEIGHBORS
        grad_reduced = tl.load(grad_reduced_ptr + group * WIDTH + columns, mask=alive, other=0.0).to(tl.float32)
        grad_query = tl.zeros((WIDTH,), tl.float32)
        for first in range(0, NEIGHBORS, SUB):
            window = first + sub
            valid = (window < NEIGHBORS) & alive
            offset = row0 * WIDTH + window[:, None] * WIDTH + columns[None, :]
            pre = tl.load(pre_ptr + offset, mask=valid[:, None], other=0.0).to(tl.float32)
            hidden = tl.load(hidden_ptr + offset, mask=valid[:, None], other=0.0).to(tl.float32)
            weights = tl.load(mask_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
            grad_hidden = grad_reduced[None, :] * (weights / neighbor_scale)[:, None] * _gelu_grad(hidden)
            grad_hidden_low = grad_hidden.to(tl.bfloat16)
            d_hidden_bias += tl.sum(grad_hidden, axis=0)
            tl.store(grad_hidden_ptr + offset, grad_hidden_low, mask=valid[:, None])
            tl.store(activated_ptr + offset, _gelu(pre).to(tl.bfloat16), mask=valid[:, None])
            grad_pre = tl.dot(grad_hidden_low, tl.load(hidden_out_in).to(tl.bfloat16)) * _gelu_grad(pre)

            future = tl.load(future_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
            past = tl.load(past_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
            grad_query += tl.sum(grad_pre, axis=0)
            scaled = (grad_pre * (future + past)[:, None]).to(tl.bfloat16)
            tl.store(scaled_ptr + offset, scaled, mask=valid[:, None])
            if NEED_DE:
                tl.store(grad_edge_ptr + offset, tl.dot(scaled, tl.load(edge_out_in).to(tl.bfloat16)), mask=valid[:, None])
            rows = tl.load(index_ptr + row0 + window, mask=valid, other=0).to(tl.int64)
            node_offsets = rows[:, None] * WIDTH + columns[None, :]
            tl.atomic_add(grad_seq_ptr + node_offsets, grad_pre * past[:, None], mask=(valid & (past != 0.0))[:, None], sem="relaxed")
            tl.atomic_add(grad_enc_ptr + node_offsets, grad_pre * future[:, None], mask=(valid & (future != 0.0))[:, None], sem="relaxed")
        tl.store(grad_q_ptr + group * WIDTH + columns, grad_query, mask=alive)
    tl.store(partial_ptr + program * WIDTH + columns, d_hidden_bias)


# ---------------------------------------------------------------------------------------------------------------- node side, backward
@configured("mpnn_decoder_preact_bwd_node_triton", key=["shape_key"], default=dict(BLOCK_M=16, CHUNK=32, num_warps=4, num_stages=1))
@triton.jit
def _node_bwd_kernel(
    dq_ptr,
    dseq_ptr,
    denc_ptr,
    w_ptr,
    dx_ptr,
    ds_ptr,
    de_ptr,
    db_partial_ptr,
    rows,
    shape_key,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CHUNK: tl.constexpr,
):
    program = tl.program_id(0)
    row0 = program.to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    offset = row0 * WIDTH + local[:, None] * WIDTH + cols[None, :]
    inner = tl.arange(0, CHUNK)
    dx = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    ds = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    de = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    for start in range(0, WIDTH, CHUNK):
        k = start + inner
        chunk_offset = row0 * WIDTH + local[:, None] * WIDTH + k[None, :]
        dq = tl.load(dq_ptr + chunk_offset, mask=valid[:, None], other=0.0)
        dseq = tl.load(dseq_ptr + chunk_offset, mask=valid[:, None], other=0.0)
        denc = tl.load(denc_ptr + chunk_offset, mask=valid[:, None], other=0.0)
        rows_of_w = k[:, None] * (4 * WIDTH) + cols[None, :]  # W[out, in]: the [CHUNK, WIDTH] tile of one block
        wq = tl.load(w_ptr + rows_of_w).to(tl.float32)
        ws = tl.load(w_ptr + rows_of_w + 2 * WIDTH).to(tl.float32)
        wn = tl.load(w_ptr + rows_of_w + 3 * WIDTH).to(tl.float32)
        dx = tl.dot(dq, wq, dx, input_precision="tf32")
        dx = tl.dot(dseq, wn, dx, input_precision="tf32")
        de = tl.dot(denc, wn, de, input_precision="tf32")
        ds = tl.dot(dseq, ws, ds, input_precision="tf32")
    tl.store(dx_ptr + offset, dx, mask=valid[:, None])
    tl.store(de_ptr + offset, de, mask=valid[:, None])
    tl.store(ds_ptr + offset, ds, mask=valid[:, None])
    tl.store(db_partial_ptr + program * WIDTH + cols, tl.sum(tl.load(dq_ptr + offset, mask=valid[:, None], other=0.0), axis=0))


@configured(
    "mpnn_decoder_preact_bwd_node_dw_triton",
    key=["shape_key"],
    default=dict(BLOCK_M=64, PROGRAMS=64, num_warps=4, num_stages=1),
    scratch=("partial_ptr",),
)
@triton.jit
def _node_dw_kernel(
    dq_ptr,
    dseq_ptr,
    denc_ptr,
    x_ptr,
    s_ptr,
    e_ptr,
    partial_ptr,
    rows,
    shape_key,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PROGRAMS: tl.constexpr,
):
    """Grid ``(3, P)``: block 0 = ``dq^T x``, 1 = ``dseq^T s``, 2 = ``dseq^T x + denc^T x_enc``; program ``i`` of a block owns the row tiles
    ``i, i + P, ...``. Partial slot ``[P, 3, 128, 128]``."""
    block = tl.program_id(0)
    program = tl.program_id(1)
    programs = tl.num_programs(1)
    local = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, WIDTH)
    accumulator = tl.zeros((WIDTH, WIDTH), tl.float32)
    grad_ptr = dq_ptr
    value_ptr = x_ptr
    if block == 1:
        grad_ptr = dseq_ptr
        value_ptr = s_ptr
    if block == 2:
        grad_ptr = dseq_ptr
    for row_tile in range(program, tl.cdiv(rows, BLOCK_M), programs):
        row0 = row_tile.to(tl.int64) * BLOCK_M
        valid = local < rows - row0
        offset = row0 * WIDTH + local[:, None] * WIDTH + cols[None, :]
        grad = tl.load(grad_ptr + offset, mask=valid[:, None], other=0.0)
        value = tl.load(value_ptr + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        accumulator = tl.dot(tl.trans(grad), value, accumulator, input_precision="tf32")
        if block == 2:
            grad = tl.load(denc_ptr + offset, mask=valid[:, None], other=0.0)
            value = tl.load(e_ptr + offset, mask=valid[:, None], other=0.0).to(tl.float32)
            accumulator = tl.dot(tl.trans(grad), value, accumulator, input_precision="tf32")
    base = (program * 3 + block) * (WIDTH * WIDTH)
    tl.store(partial_ptr + base + cols[:, None] * WIDTH + cols[None, :], accumulator)


# ---------------------------------------------------------------------------------------------------------------- ops
def _forward_fake(x, edge_states, s, x_enc, flat_indices, weight, bias, future, past, hidden_weight, hidden_bias, mask, scale: int,
                  save: bool):  # fmt: skip
    rows = edge_states.numel() // (edge_states.shape[-1] * edge_states.shape[-2])
    return (
        x.new_empty(x.shape, dtype=torch.float32),
        x.new_empty(rows, dtype=torch.float32),
        x.new_empty((rows, WIDTH), dtype=torch.float32),
        x.new_empty((rows, WIDTH), dtype=torch.float32),
        x.new_empty((rows, WIDTH), dtype=torch.float32),
        edge_states.new_empty(edge_states.shape if save else 0),
        edge_states.new_empty(edge_states.shape if save else 0),
    )


@opaque(fake=_forward_fake, name="mpnn_decoder_message_fwd")
def _forward_op(
    x: torch.Tensor,
    edge_states: torch.Tensor,
    s: torch.Tensor,
    x_enc: torch.Tensor,
    flat_indices: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    hidden_weight: torch.Tensor,
    hidden_bias: torch.Tensor,
    mask: torch.Tensor,
    scale: int,
    save: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(r ``[B, L, 128]`` fp32, bias scale ``[B*L]``, q, S, enc ``[B*L, 128]``, and with ``save`` the bf16 ``pre`` and hidden
    projection ``[B, L, K, 128]`` of the backward; empty otherwise)."""
    neighbors = edge_states.shape[-2]
    rows = edge_states.numel() // (WIDTH * neighbors)
    query = torch.empty((rows, WIDTH), device=x.device, dtype=torch.float32)
    sequence = torch.empty_like(query)
    encoder = torch.empty_like(query)
    _node_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)](
        x, s, x_enc, weight, bias, query, sequence, encoder, rows, both_key(rows), WIDTH=WIDTH
    )
    reduced = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    bias_scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    pre = edge_states.new_empty(edge_states.shape if save else 0)
    hidden = edge_states.new_empty(edge_states.shape if save else 0)
    _message_fused_kernel[lambda meta: (triton.cdiv(rows, meta["GROUPS"]),)](
        edge_states,
        query,
        sequence,
        encoder,
        flat_indices,
        weight[:, WIDTH : 2 * WIDTH],
        future,
        past,
        hidden_weight,
        hidden_bias,
        mask,
        reduced,
        bias_scale,
        pre,
        hidden,
        rows,
        both_key(rows, NEIGHBORS=neighbors),
        scale,
        EDGE_WEIGHT_STRIDE=PACKED,
        NEIGHBORS=neighbors,
        WIDTH=WIDTH,
        SAVE=save,
    )
    return reduced, bias_scale, query, sequence, encoder, pre, hidden


def _message_backward_stored(grad_reduced, pre, hidden, edge_states, flat_indices, weight, future, past, hidden_weight, mask, scale, need_de):
    """The message kernel that stores the operands of the two weight gradients (``mpnn_decoder_preact_bwd_message``):
    ``(dE, dq, dS, denc, (dh, gelu(pre), (f + p) dpre), dbh)``. Used where ``message_bwd_fused`` is not enabled."""
    neighbors = edge_states.shape[-2]
    rows = edge_states.numel() // (WIDTH * neighbors)
    edges = rows * neighbors
    device = edge_states.device
    grad_edge = torch.empty_like(edge_states) if need_de else edge_states.new_empty(0)
    grad_hidden = torch.empty((edges, WIDTH), device=device, dtype=torch.bfloat16)
    activated = torch.empty_like(grad_hidden)
    scaled = torch.empty_like(grad_hidden)
    grad_q = torch.empty((rows, WIDTH), device=device, dtype=torch.float32)
    grad_seq = torch.zeros((rows, WIDTH), device=device, dtype=torch.float32)
    grad_enc = torch.zeros((rows, WIDTH), device=device, dtype=torch.float32)
    partial = torch.empty((rows, WIDTH), device=device, dtype=torch.float32)
    launched = [0]

    def message_grid(meta):
        launched[0] = triton.cdiv(rows, meta["GROUPS"])
        return (launched[0],)

    _message_bwd_kernel[message_grid](
        grad_reduced,
        pre,
        hidden,
        flat_indices,
        weight,
        future,
        past,
        hidden_weight,
        mask,
        grad_hidden,
        activated,
        scaled,
        grad_edge,
        grad_q,
        grad_seq,
        grad_enc,
        partial,
        rows,
        both_key(rows, NEIGHBORS=neighbors),
        scale,
        NEIGHBORS=neighbors,
        WIDTH=WIDTH,
        NEED_DE=need_de,
    )
    with torch.autocast("cuda", enabled=False):
        grad_hidden_bias = partial[: launched[0]].sum(dim=0)
    return grad_edge, grad_q, grad_seq, grad_enc, (grad_hidden, activated, scaled), grad_hidden_bias


def _backward_fake(
    grad_reduced, x, edge_states, s, x_enc, pre, hidden, flat_indices, weight, future, past, hidden_weight, mask, scale: int,
    need_de: bool, incoming,
):  # fmt: skip
    f = dict(dtype=torch.float32)
    return (
        edge_states.new_empty(edge_states.shape) if need_de else edge_states.new_empty(0),
        x.new_empty(x.shape, **f),
        x.new_empty(x.shape, **f),
        x.new_empty(x.shape, **f),
        x.new_empty((WIDTH, PACKED), **f),
        x.new_empty(WIDTH, **f),
        x.new_empty((WIDTH, WIDTH), **f),
        x.new_empty(WIDTH, **f),
    )


@opaque(fake=_backward_fake, name="mpnn_decoder_message_bwd")
def _backward_op(
    grad_reduced: torch.Tensor,
    x: torch.Tensor,
    edge_states: torch.Tensor,
    s: torch.Tensor,
    x_enc: torch.Tensor,
    pre: torch.Tensor,
    hidden: torch.Tensor,
    flat_indices: torch.Tensor,
    weight: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    hidden_weight: torch.Tensor,
    mask: torch.Tensor,
    scale: int,
    need_de: bool,
    incoming: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dE, dx, ds, dx_enc, dW ``[128, 512]``, db, dWh, dbh); everything but ``dE`` in fp32."""
    neighbors = edge_states.shape[-2]
    rows = edge_states.numel() // (WIDTH * neighbors)
    edges = rows * neighbors
    device = x.device
    fused = message_bwd_fused.enabled(rows, neighbors, True) and not torch.are_deterministic_algorithms_enabled()
    if fused:
        grad_edge, grad_q, grad_seq, grad_enc, grad_edge_weight, grad_hidden_weight, grad_hidden_bias = message_bwd_fused.fused_message_backward(
            grad_reduced, pre, hidden, edge_states, flat_indices, weight[:, WIDTH : 2 * WIDTH], hidden_weight, mask, future, past,
            scale, need_de, incoming,
        )  # fmt: skip
    else:
        grad_edge, grad_q, grad_seq, grad_enc, operands, grad_hidden_bias = _message_backward_stored(
            grad_reduced, pre, hidden, edge_states, flat_indices, weight, future, past, hidden_weight, mask, scale, need_de
        )
        if incoming is not None:
            grad_edge += incoming
    dx = torch.empty(x.shape, device=device, dtype=torch.float32)
    ds = torch.empty_like(dx)
    de = torch.empty_like(dx)
    db_partial = torch.empty((triton.cdiv(rows, 16), WIDTH), device=device, dtype=torch.float32)
    launched_node = [0]

    def node_grid(meta):
        launched_node[0] = triton.cdiv(rows, meta["BLOCK_M"])
        return (launched_node[0],)

    _node_bwd_kernel[node_grid](grad_q, grad_seq, grad_enc, weight, dx, ds, de, db_partial, rows, both_key(rows), WIDTH=WIDTH)

    sms = _sm_count(device.index if device.index is not None else torch.cuda.current_device())
    dw_programs = [0]
    max_dw = min(triton.cdiv(rows, 32), sms)
    dw_partial = torch.empty((max_dw, 3, WIDTH, WIDTH), device=device, dtype=torch.float32)

    def dw_grid(meta):
        dw_programs[0] = min(max_dw, meta["PROGRAMS"], triton.cdiv(rows, meta["BLOCK_M"]))
        return (3, dw_programs[0])

    _node_dw_kernel[dw_grid](grad_q, grad_seq, grad_enc, x, s, x_enc, dw_partial, rows, both_key(rows), WIDTH=WIDTH)
    with torch.autocast("cuda", enabled=False):
        if not fused:
            grad_hidden, activated, scaled = operands
            grad_edge_weight = torch.mm(scaled.t(), edge_states.reshape(edges, WIDTH), out_dtype=torch.float32)
            grad_hidden_weight = torch.mm(grad_hidden.t(), activated, out_dtype=torch.float32)
        blocks = dw_partial[: dw_programs[0]].sum(dim=0)
        grad_weight = torch.cat((blocks[0], grad_edge_weight, blocks[1], blocks[2]), dim=1)
        grad_bias = db_partial[: launched_node[0]].sum(dim=0)
    return grad_edge, dx, ds, de, grad_weight, grad_bias, grad_hidden_weight, grad_hidden_bias


class _DecoderMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, edge_states, s, x_enc, flat_indices, weight, bias, future, past, hidden_weight, hidden_bias, mask, scale, save, pass_edge):
        reduced, bias_scale, _, _, _, pre, hidden = _forward_op(
            x, edge_states, s, x_enc, flat_indices, weight, bias, future, past, hidden_weight, hidden_bias, mask, scale, save
        )
        ctx.mark_non_differentiable(bias_scale)
        if save:
            ctx.save_for_backward(x, edge_states, s, x_enc, pre, hidden, flat_indices, weight, future, past, hidden_weight, mask)
            ctx.scale = scale
            ctx.dtypes = (x.dtype, s.dtype, x_enc.dtype, weight.dtype, bias.dtype, hidden_weight.dtype, hidden_bias.dtype)
        if not pass_edge:
            return reduced, bias_scale
        ctx.set_materialize_grads(False)  # no consumer of the edge handle: its gradient arrives as None, not as zeros
        return reduced, bias_scale, edge_states

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_reduced, _grad_scale, grad_pass=None):
        x, edge_states, s, x_enc, pre, hidden, flat_indices, weight, future, past, hidden_weight, mask = ctx.saved_tensors
        need = ctx.needs_input_grad
        grad_edge, dx, ds, de, dw, db, dwh, dbh = _backward_op(
            grad_reduced.contiguous(), x, edge_states, s, x_enc, pre, hidden, flat_indices, weight, future, past, hidden_weight,
            mask, ctx.scale, bool(need[1]), None if grad_pass is None else grad_pass.contiguous(),
        )  # fmt: skip
        x_dtype, s_dtype, e_dtype, w_dtype, b_dtype, hw_dtype, hb_dtype = ctx.dtypes
        return (
            dx.to(x_dtype) if need[0] else None,
            grad_edge if need[1] else None,
            ds.to(s_dtype) if need[2] else None,
            de.to(e_dtype) if need[3] else None,
            None,
            dw.to(w_dtype) if need[5] else None,
            db.to(b_dtype) if need[6] else None,
            None,
            None,
            dwh.to(hw_dtype) if need[9] else None,
            dbh.to(hb_dtype) if need[10] else None,
            None,
            None,
            None,
            None,
        )


def decoder_message(
    x: torch.Tensor,
    edge_states: torch.Tensor,
    s: torch.Tensor,
    x_enc: torch.Tensor,
    flat_indices: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    hidden_weight: torch.Tensor,
    hidden_bias: torch.Tensor,
    edge_mask: torch.Tensor,
    neighbor_scale: int,
    pass_edge_states: bool = False,
) -> tuple[torch.Tensor, ...]:
    """``(r, scale)``: the reduced hidden features ``[B, L, 128]`` (fp32) and ``sum_k w_k / K`` ``[B*L]`` of one decoder layer.

    ``x`` / ``s`` / ``x_enc`` ``[B, L, 128]`` contiguous fp32 / bf16; ``edge_states`` bf16 ``[B, L, K, 128]``; ``flat_indices`` int64 into the
    flattened ``B*L`` node axis; ``weight`` the packed ``[128, 512]`` projection (query, edge, sequence, neighbour blocks) with ``bias``;
    ``future`` / ``past`` / ``edge_mask`` per-edge float weights ``[B*L*K]``.

    ``pass_edge_states``: a third result, the edge states for the NEXT consumer of the same tensor. Where the one-kernel backward is enabled,
    that consumer's edge gradient then arrives here and is added in the kernel's pass; everywhere else it is ``edge_states`` itself."""
    save = torch.is_grad_enabled() and any(t.requires_grad for t in (x, edge_states, s, x_enc, weight, bias, hidden_weight, hidden_bias))
    neighbors = edge_states.shape[-2]
    pass_edge = (
        pass_edge_states
        and save
        and message_bwd_fused.enabled(edge_states.numel() // (neighbors * WIDTH), neighbors, True)
        and not torch.are_deterministic_algorithms_enabled()
    )
    result = _DecoderMessage.apply(
        x, edge_states, s, x_enc, flat_indices, weight, bias, future, past, hidden_weight, hidden_bias, edge_mask, neighbor_scale, save, pass_edge
    )
    if pass_edge or not pass_edge_states:
        return result
    return (*result, edge_states)


__all__ = ["decoder_message"]
