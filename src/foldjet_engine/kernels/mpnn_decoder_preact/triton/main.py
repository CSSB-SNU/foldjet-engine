"""ProteinMPNN decoder preactivation: gather + mask-weighted sum + the edge GEMM in one kernel, its backward, and (eval) its fusion
into the message reduction.

The decoder layer's packed projection is, per edge ``(l, k)`` with neighbour ``n = idx[l, k]``::

    pre[l, k] = q[l] + (f + p) * (E[l, k] @ We^T) + p * S[n] + f * enc[n]

``q`` = ``W_q x_l + b`` (node-sized), ``S`` = ``W_seq s + W_nbr x`` and ``enc`` = ``W_nbr x_enc`` (node-sized tables, computed by the caller:
the sequence-term gather and the current-node gather of the reference share the mask ``p``, so their node-side sum is gathered once),
``f`` / ``p`` the future / past masks of ``build_decoding_masks`` (read as per-edge weights, any float values), ``E`` the encoder edge
states (the one edge-sized read).  The reference materialises nine edge-sized tensors for this; here the tile is built in registers.

* ``mpnn_decoder_preact_fwd_gemm_gather``: writes ``pre`` (bf16, the contract of the message training kernels).
* ``mpnn_decoder_preact_fwd_gemm_gelu_reduce``: eval, forward only: the same tile feeds ``sum_k w_k gelu(W_h gelu(pre) + b_h) / K``
  directly (the body of ``mpnn_message_fwd_gemm_gelu_reduce``), so ``pre`` is neither written nor read.
* ``mpnn_decoder_preact_bwd_dx``: from ``dpre``: ``dE = ((f+p) dpre) We``, ``dWe = ((f+p) dpre)^T E`` (one fp32 partial per program, one
  atomic add of it), ``dq = sum_k dpre`` (exact per-group sums, no atomics), and the scatters ``dS[n] += p dpre``, ``denc[n] += f dpre``.
  The mask gradient is zero (non-differentiable).

Accuracy: ``pre`` is accumulated in fp32 and rounded to bf16 once (the reference rounds five times).  Determinism: ``dS``, ``denc`` and
``dWe`` are fp32 atomic adds (the order of the adds is not fixed, as in ``F.embedding``'s backward); everything else is deterministic.
The launcher refuses under ``torch.use_deterministic_algorithms`` (see the module's ``_supports_triton``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

_BUILT_FOR_WIDTH = 128


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


def _block_rows(neighbors: int) -> int:
    block = 16
    while block < neighbors:
        block *= 2
    return block


@triton.jit
def _preact_tile(
    edge_ptr,
    q_ptr,
    seq_ptr,
    enc_ptr,
    index_ptr,
    future_ptr,
    past_ptr,
    edge_weight,
    group,
    alive,
    row0,
    window,
    valid,
    columns,
    WIDTH: tl.constexpr,
):
    """The bf16 preactivation tile ``[BLOCK_M1, WIDTH]`` of one neighbour group (rows past the group's neighbours are zeros)."""
    tile = window[:, None] * WIDTH + columns[None, :]
    edge = tl.load(edge_ptr + row0 * WIDTH + tile, mask=valid[:, None], other=0.0).to(tl.bfloat16)
    query = tl.load(q_ptr + group * WIDTH + columns, mask=alive, other=0.0).to(tl.float32)
    future = tl.load(future_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
    past = tl.load(past_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
    rows = tl.load(index_ptr + row0 + window, mask=valid, other=0).to(tl.int64)
    sequence = tl.load(
        seq_ptr + rows[:, None] * WIDTH + columns[None, :], mask=(valid & (past != 0.0))[:, None], other=0.0
    ).to(tl.float32)
    encoder = tl.load(
        enc_ptr + rows[:, None] * WIDTH + columns[None, :], mask=(valid & (future != 0.0))[:, None], other=0.0
    ).to(tl.float32)
    projected = tl.dot(edge, edge_weight)
    return (query[None, :] + (future + past)[:, None] * projected + past[:, None] * sequence + future[:, None] * encoder).to(tl.bfloat16)


@configured("mpnn_decoder_preact_fwd_gemm_gather_triton", key=["shape_key"], default=dict(GROUPS=4, num_warps=4, num_stages=1))
@triton.jit
def _preact_fwd_kernel(
    edge_ptr,
    q_ptr,
    seq_ptr,
    enc_ptr,
    index_ptr,
    edge_weight_ptr,
    future_ptr,
    past_ptr,
    preact_ptr,
    groups_total,
    shape_key,
    EDGE_WEIGHT_STRIDE: tl.constexpr,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    GROUPS: tl.constexpr,
):
    columns = tl.arange(0, WIDTH)
    window = tl.arange(0, BLOCK_M1)
    window_valid = window < NEIGHBORS
    edge_weight = tl.load(edge_weight_ptr + columns[:, None] + columns[None, :] * EDGE_WEIGHT_STRIDE).to(tl.bfloat16)
    for slot in range(GROUPS):
        group = tl.program_id(0).to(tl.int64) * GROUPS + slot
        alive = group < groups_total
        valid = window_valid & alive
        row0 = group * NEIGHBORS
        pre = _preact_tile(
            edge_ptr, q_ptr, seq_ptr, enc_ptr, index_ptr, future_ptr, past_ptr, edge_weight, group, alive, row0, window, valid, columns, WIDTH
        )
        tl.store(preact_ptr + row0 * WIDTH + window[:, None] * WIDTH + columns[None, :], pre, mask=valid[:, None])


@configured(
    "mpnn_decoder_preact_fwd_gemm_gelu_reduce_triton", key=["shape_key"], default=dict(GROUPS=4, num_warps=8, num_stages=1)
)
@triton.jit
def _message_fused_kernel(
    edge_ptr,
    q_ptr,
    seq_ptr,
    enc_ptr,
    index_ptr,
    edge_weight_ptr,
    future_ptr,
    past_ptr,
    hidden_weight_ptr,
    hidden_bias_ptr,
    mask_ptr,
    reduced_ptr,
    groups_total,
    shape_key,
    neighbor_scale,
    EDGE_WEIGHT_STRIDE: tl.constexpr,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    GROUPS: tl.constexpr,
):
    columns = tl.arange(0, WIDTH)
    window = tl.arange(0, BLOCK_M1)
    window_valid = window < NEIGHBORS
    edge_weight = tl.load(edge_weight_ptr + columns[:, None] + columns[None, :] * EDGE_WEIGHT_STRIDE).to(tl.bfloat16)
    hidden_weight = tl.load(hidden_weight_ptr + columns[:, None] + columns[None, :] * WIDTH).to(tl.bfloat16)
    hidden_bias = tl.load(hidden_bias_ptr + columns).to(tl.bfloat16)
    for slot in range(GROUPS):
        group = tl.program_id(0).to(tl.int64) * GROUPS + slot
        alive = group < groups_total
        valid = window_valid & alive
        row0 = group * NEIGHBORS
        pre = _preact_tile(
            edge_ptr, q_ptr, seq_ptr, enc_ptr, index_ptr, future_ptr, past_ptr, edge_weight, group, alive, row0, window, valid, columns, WIDTH
        )
        activated = _gelu(pre.to(tl.float32)).to(tl.bfloat16)
        hidden = (tl.dot(activated, hidden_weight) + hidden_bias[None, :]).to(tl.bfloat16)
        gated = _gelu(hidden.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        weights = tl.load(mask_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
        reduced = tl.sum(tl.where(valid[:, None], gated * weights[:, None], 0.0), axis=0)
        tl.store(reduced_ptr + group * WIDTH + columns, reduced / neighbor_scale, mask=alive & (columns < WIDTH))


@configured(
    "mpnn_decoder_preact_bwd_dx_triton",
    key=["shape_key", "NEED_DE", "NEED_DW"],
    default=dict(GROUPS=4, num_warps=8, num_stages=3),
    reset_to_zero=["grad_seq_ptr", "grad_enc_ptr", "grad_weight_ptr"],
)
@triton.jit
def _preact_bwd_kernel(
    grad_pre_ptr,
    edge_ptr,
    index_ptr,
    edge_weight_ptr,
    future_ptr,
    past_ptr,
    grad_edge_ptr,
    grad_q_ptr,
    grad_seq_ptr,
    grad_enc_ptr,
    grad_weight_ptr,
    groups_total,
    shape_key,
    EDGE_WEIGHT_STRIDE: tl.constexpr,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    GROUPS: tl.constexpr,
    NEED_DE: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    columns = tl.arange(0, WIDTH)
    window = tl.arange(0, BLOCK_M1)
    window_valid = window < NEIGHBORS
    if NEED_DE:
        edge_weight_rows = tl.load(edge_weight_ptr + columns[:, None] * EDGE_WEIGHT_STRIDE + columns[None, :]).to(tl.bfloat16)
    if NEED_DW:
        grad_weight = tl.zeros((WIDTH, WIDTH), tl.float32)
    for slot in range(GROUPS):
        group = tl.program_id(0).to(tl.int64) * GROUPS + slot
        alive = group < groups_total
        valid = window_valid & alive
        row0 = group * NEIGHBORS
        tile = window[:, None] * WIDTH + columns[None, :]
        grad_pre = tl.load(grad_pre_ptr + row0 * WIDTH + tile, mask=valid[:, None], other=0.0).to(tl.float32)
        future = tl.load(future_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
        past = tl.load(past_ptr + row0 + window, mask=valid, other=0.0).to(tl.float32)
        rows = tl.load(index_ptr + row0 + window, mask=valid, other=0).to(tl.int64)

        tl.store(grad_q_ptr + group * WIDTH + columns, tl.sum(grad_pre, axis=0), mask=alive & (columns < WIDTH))
        if NEED_DE or NEED_DW:
            scaled = (grad_pre * (future + past)[:, None]).to(tl.bfloat16)
        if NEED_DE:
            tl.store(grad_edge_ptr + row0 * WIDTH + tile, tl.dot(scaled, edge_weight_rows), mask=valid[:, None])
        if NEED_DW:
            edge = tl.load(edge_ptr + row0 * WIDTH + tile, mask=valid[:, None], other=0.0).to(tl.bfloat16)
            grad_weight += tl.dot(tl.trans(scaled), edge)
        tl.atomic_add(
            grad_seq_ptr + rows[:, None] * WIDTH + columns[None, :],
            grad_pre * past[:, None],
            mask=(valid & (past != 0.0))[:, None],
        )
        tl.atomic_add(
            grad_enc_ptr + rows[:, None] * WIDTH + columns[None, :],
            grad_pre * future[:, None],
            mask=(valid & (future != 0.0))[:, None],
        )
    if NEED_DW:
        tl.atomic_add(grad_weight_ptr + columns[:, None] * WIDTH + columns[None, :], grad_weight)


def _key(groups: int, neighbors: int) -> int:
    return both_key(groups, NEIGHBORS=neighbors)


def _grid(groups: int):
    return lambda meta: (triton.cdiv(groups, meta["GROUPS"]),)


def _dims(edge_states: torch.Tensor) -> tuple[int, int, int]:
    width, neighbors = edge_states.shape[-1], edge_states.shape[-2]
    return width, neighbors, edge_states.numel() // (neighbors * width)


# ---------------------------------------------------------------------------------------------------------------- forward -> pre
def _preact_fake(edge_states, query, sequence, encoder, flat_indices, edge_weight, future, past) -> torch.Tensor:
    return torch.empty_like(edge_states, dtype=torch.bfloat16)


@opaque(fake=_preact_fake, name="mpnn_decoder_preact_fwd_v1")
def _preact_op(
    edge_states: torch.Tensor,
    query: torch.Tensor,
    sequence: torch.Tensor,
    encoder: torch.Tensor,
    flat_indices: torch.Tensor,
    edge_weight: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
) -> torch.Tensor:
    width, neighbors, groups = _dims(edge_states)
    preact = torch.empty_like(edge_states, dtype=torch.bfloat16)
    _preact_fwd_kernel[_grid(groups)](
        edge_states,
        query,
        sequence,
        encoder,
        flat_indices,
        edge_weight,
        future,
        past,
        preact,
        groups,
        _key(groups, neighbors),
        EDGE_WEIGHT_STRIDE=edge_weight.stride(0),
        NEIGHBORS=neighbors,
        WIDTH=width,
        BLOCK_M1=_block_rows(neighbors),
    )
    return preact


def _preact_bwd_fake(grad_pre, edge_states, flat_indices, edge_weight, future, past, nodes, need_de, need_dw):
    return [
        torch.empty_like(edge_states) if need_de else edge_states.new_empty(0),
        grad_pre.new_empty(*edge_states.shape[:-2], edge_states.shape[-1], dtype=torch.float32),
        grad_pre.new_empty(nodes, edge_states.shape[-1], dtype=torch.float32),
        grad_pre.new_empty(nodes, edge_states.shape[-1], dtype=torch.float32),
        grad_pre.new_empty(edge_states.shape[-1], edge_states.shape[-1], dtype=torch.float32),
    ]


@opaque(fake=_preact_bwd_fake, name="mpnn_decoder_preact_bwd_v1")
def _preact_bwd_op(
    grad_pre: torch.Tensor,
    edge_states: torch.Tensor,
    flat_indices: torch.Tensor,
    edge_weight: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    nodes: int,
    need_de: bool,
    need_dw: bool,
) -> list[torch.Tensor]:
    width, neighbors, groups = _dims(edge_states)
    device = edge_states.device
    grad_edge = torch.empty_like(edge_states) if need_de else edge_states.new_empty(0)
    grad_q = torch.empty(*edge_states.shape[:-2], width, device=device, dtype=torch.float32)
    grad_seq = torch.zeros(nodes, width, device=device, dtype=torch.float32)
    grad_enc = torch.zeros(nodes, width, device=device, dtype=torch.float32)
    grad_weight = torch.zeros(width, width, device=device, dtype=torch.float32)
    _preact_bwd_kernel[_grid(groups)](
        grad_pre,
        edge_states,
        flat_indices,
        edge_weight,
        future,
        past,
        grad_edge,
        grad_q,
        grad_seq,
        grad_enc,
        grad_weight,
        groups,
        _key(groups, neighbors),
        EDGE_WEIGHT_STRIDE=edge_weight.stride(0),
        NEIGHBORS=neighbors,
        WIDTH=width,
        BLOCK_M1=_block_rows(neighbors),
        NEED_DE=need_de,
        NEED_DW=need_dw,
    )
    return [grad_edge, grad_q, grad_seq, grad_enc, grad_weight]


class _DecoderPreact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge_states, query, sequence, encoder, flat_indices, edge_weight, future, past):
        ctx.save_for_backward(edge_states, flat_indices, edge_weight, future, past)
        ctx.dtypes = (query.dtype, sequence.dtype, encoder.dtype, edge_weight.dtype)
        ctx.nodes = sequence.numel() // sequence.shape[-1]
        return _preact_op(edge_states, query, sequence, encoder, flat_indices, edge_weight, future, past)

    @staticmethod
    def backward(ctx, grad_pre):
        edge_states, flat_indices, edge_weight, future, past = ctx.saved_tensors
        query_dtype, sequence_dtype, encoder_dtype, weight_dtype = ctx.dtypes
        need = ctx.needs_input_grad
        grad_edge, grad_q, grad_seq, grad_enc, grad_weight = _preact_bwd_op(
            grad_pre.contiguous(), edge_states, flat_indices, edge_weight, future, past, ctx.nodes, bool(need[0]), bool(need[5])
        )
        node_shape = grad_q.shape  # [B, L, 128]
        return (
            grad_edge if need[0] else None,
            grad_q.to(query_dtype) if need[1] else None,
            grad_seq.view(node_shape).to(sequence_dtype) if need[2] else None,
            grad_enc.view(node_shape).to(encoder_dtype) if need[3] else None,
            None,
            grad_weight.to(weight_dtype) if need[5] else None,
            None,
            None,
        )


def triton_decoder_preact(
    edge_states: torch.Tensor,
    query: torch.Tensor,
    sequence: torch.Tensor,
    encoder: torch.Tensor,
    flat_indices: torch.Tensor,
    edge_weight: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
) -> torch.Tensor:
    """``pre[l, k] = q[l] + (f + p) E[l, k] We^T + p S[n] + f enc[n]`` as a bf16 ``[B, L, K, 128]`` with its autograd backward.

    ``edge_states`` bf16 ``[B, L, K, 128]`` contiguous; ``query`` ``[B, L, 128]``; ``sequence`` / ``encoder`` ``[B, L, 128]`` node tables
    (fp32 or bf16); ``flat_indices`` int64 ``[B, L, K]`` into the flattened ``B*L`` node axis; ``edge_weight`` the ``[128, 128]`` edge
    block of the packed weight (row stride free, fp32 or bf16); ``future`` / ``past`` float ``[B*L*K]`` per-edge weights."""
    return _DecoderPreact.apply(edge_states, query, sequence, encoder, flat_indices, edge_weight, future, past)


# ---------------------------------------------------------------------------------------------------------------- eval fusion
def _reduce_fake(edge_states, query, sequence, encoder, flat_indices, edge_weight, future, past, hidden_weight, hidden_bias, mask, scale):
    return query.new_empty(*query.shape[:-1], edge_states.shape[-1], dtype=torch.float32)


@opaque(fake=_reduce_fake, name="mpnn_decoder_message_inference_v1")
def _reduce_op(
    edge_states: torch.Tensor,
    query: torch.Tensor,
    sequence: torch.Tensor,
    encoder: torch.Tensor,
    flat_indices: torch.Tensor,
    edge_weight: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    hidden_weight: torch.Tensor,
    hidden_bias: torch.Tensor,
    mask: torch.Tensor,
    neighbor_scale: int,
) -> torch.Tensor:
    width, neighbors, groups = _dims(edge_states)
    reduced = torch.empty(*query.shape[:-1], width, device=query.device, dtype=torch.float32)
    _message_fused_kernel[_grid(groups)](
        edge_states,
        query,
        sequence,
        encoder,
        flat_indices,
        edge_weight,
        future,
        past,
        hidden_weight,
        hidden_bias,
        mask,
        reduced,
        groups,
        _key(groups, neighbors),
        neighbor_scale,
        EDGE_WEIGHT_STRIDE=edge_weight.stride(0),
        NEIGHBORS=neighbors,
        WIDTH=width,
        BLOCK_M1=_block_rows(neighbors),
    )
    return reduced


def triton_decoder_message_reduce_inference(
    edge_states: torch.Tensor,
    query: torch.Tensor,
    sequence: torch.Tensor,
    encoder: torch.Tensor,
    flat_indices: torch.Tensor,
    edge_weight: torch.Tensor,
    future: torch.Tensor,
    past: torch.Tensor,
    hidden_weight: torch.Tensor,
    hidden_bias: torch.Tensor,
    edge_mask: torch.Tensor,
    neighbor_scale: int,
) -> torch.Tensor:
    """Forward only: ``sum_k w_k gelu(W_h gelu(pre_k) + b_h) / neighbor_scale`` (fp32 ``[B, L, 128]``) with ``pre`` built in registers
    (see :func:`triton_decoder_preact` for the arguments; ``edge_mask`` the float per-edge weights ``[B*L*K]``)."""
    return _reduce_op(
        edge_states, query, sequence, encoder, flat_indices, edge_weight, future, past, hidden_weight, hidden_bias, edge_mask, neighbor_scale
    )


__all__ = ["triton_decoder_message_reduce_inference", "triton_decoder_preact"]
