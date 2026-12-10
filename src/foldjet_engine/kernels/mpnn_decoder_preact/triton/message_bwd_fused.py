"""The whole edge-sized backward of a ProteinMPNN node message in ONE split-K kernel, for the decoder and the encoder layers.

::

    pre[l, k] = ... + E[l, k] We^T + ...        hidden = gelu(pre) Wh^T + bh        r[l] = sum_k w_k gelu(hidden[l, k]) / K

From ``dr`` and the saved bf16 ``pre`` / ``hidden``, per row tile::

    dh      = dr[l] w_k / K * gelu'(hidden)          dbh += sum_r dh           dWh += dh^T gelu(pre)
    dpre    = (dh Wh) * gelu'(pre)                   dq[l] += sum_k dpre       scatter dpre to the neighbour's node row
    g       = dpre              (encoder)            dE   = g We               dWe += g^T E
              dpre * (f + p)    (decoder, MASKED)

The older chain stored ``dh``, ``gelu(pre)`` and ``g`` (or ``dpre``) and read them back in library GEMMs: edge-sized traffic of 10 to 14
``[128]`` bf16 vectors per edge, here 4 (``hidden``, ``pre``, ``E`` in, ``dE`` out). Each program walks the row tiles ``p, p + P, ...``
and keeps the two ``[128, 128]`` weight gradients in fp32 until it ends.

The weights arrive in bf16 (cast once per launch): they are re-read for every row tile. Determinism: every node- and weight-sized output
is a relaxed fp32 atomic add, so the launcher is used only without ``torch.use_deterministic_algorithms``. Opt-in per card and bucket:
:func:`enabled` is true only where the launch table carries the key (measured faster there); every other launch keeps the older kernels.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import device_constant
from foldjet_engine.kernels._launch_config import configured, gpu_key, table
from foldjet_engine.kernels._shape_key import BOTH_ROWS, _floor_clamp, both_key

#: The op name in the launch tables, the requirements and the pretuner.
OP = "mpnn_decoder_preact_bwd_message_fused_triton"
WIDTH = 128


@triton.jit
def _gelu_grad(x):
    return 0.5 * (1.0 + tl.erf(x * 0.7071067811865476)) + x * 0.3989422804014327 * tl.exp(-0.5 * x * x)


@configured(
    OP,
    key=["shape_key", "MASKED"],
    default=dict(SUB=32, PARTS=170, num_warps=8, num_stages=1),
    reset_to_zero=[
        "grad_query_ptr",
        "grad_table_ptr",
        "grad_table2_ptr",
        "grad_edge_weight_ptr",
        "grad_hidden_weight_ptr",
        "grad_hidden_bias_ptr",
    ],
)
@triton.jit
def _message_bwd_fused_kernel(
    grad_reduced_ptr,
    pre_ptr,
    hidden_ptr,
    edge_ptr,
    index_ptr,
    edge_weight_ptr,
    hidden_weight_ptr,
    mask_ptr,
    future_ptr,
    past_ptr,
    grad_edge_ptr,
    grad_query_ptr,
    grad_table_ptr,
    grad_table2_ptr,
    grad_edge_weight_ptr,
    grad_hidden_weight_ptr,
    grad_hidden_bias_ptr,
    incoming_ptr,
    rows,
    shape_key,
    neighbor_scale,
    NEIGHBORS: tl.constexpr,
    WIDTH: tl.constexpr,
    SUB: tl.constexpr,
    PARTS: tl.constexpr,
    MASKED: tl.constexpr,
    NEED_DE: tl.constexpr,
    INCOMING: tl.constexpr,
):
    """``grad_table`` takes the neighbour scatter: ``p dpre`` with ``MASKED`` (and ``grad_table2`` takes ``f dpre``), else ``dpre``."""
    columns = tl.arange(0, WIDTH)
    sub = tl.arange(0, SUB)
    # [out, in] bf16 weights, loaded where used: the L1 keeps them and they take no registers across the dots
    edge_out_in = edge_weight_ptr + columns[:, None] * WIDTH + columns[None, :]
    hidden_out_in = hidden_weight_ptr + columns[:, None] * WIDTH + columns[None, :]
    d_hidden_bias = tl.zeros((WIDTH,), tl.float32)
    d_edge_weight = tl.zeros((WIDTH, WIDTH), tl.float32)
    d_hidden_weight = tl.zeros((WIDTH, WIDTH), tl.float32)

    for tile in range(tl.program_id(0), tl.cdiv(rows, SUB), tl.num_programs(0)):
        row0 = tile.to(tl.int64) * SUB
        row = row0 + sub
        valid = row < rows
        live = valid[:, None]
        offset = row[:, None] * WIDTH + columns[None, :]
        node = row // NEIGHBORS
        pre = tl.load(pre_ptr + offset, mask=live, other=0.0).to(tl.float32)
        hidden = tl.load(hidden_ptr + offset, mask=live, other=0.0).to(tl.float32)
        weights = tl.load(mask_ptr + row, mask=valid, other=0.0).to(tl.float32)
        grad_reduced = tl.load(grad_reduced_ptr + node[:, None] * WIDTH + columns[None, :], mask=live, other=0.0).to(tl.float32)
        grad_hidden = grad_reduced * (weights / neighbor_scale)[:, None] * _gelu_grad(hidden)
        d_hidden_bias += tl.sum(grad_hidden, axis=0)
        grad_hidden_low = grad_hidden.to(tl.bfloat16)
        activated = (0.5 * pre * (1.0 + tl.erf(pre * 0.7071067811865476))).to(tl.bfloat16)
        d_hidden_weight = tl.dot(tl.trans(grad_hidden_low), activated, d_hidden_weight)
        grad_pre = tl.dot(grad_hidden_low, tl.load(hidden_out_in)) * _gelu_grad(pre)

        if MASKED:
            future = tl.load(future_ptr + row, mask=valid, other=0.0).to(tl.float32)
            past = tl.load(past_ptr + row, mask=valid, other=0.0).to(tl.float32)
            scaled = (grad_pre * (future + past)[:, None]).to(tl.bfloat16)
        else:
            scaled = grad_pre.to(tl.bfloat16)
        edge = tl.load(edge_ptr + offset, mask=live, other=0.0)
        d_edge_weight = tl.dot(tl.trans(scaled), edge, d_edge_weight)
        if NEED_DE:
            grad_edge = tl.dot(scaled, tl.load(edge_out_in))
            if INCOMING:
                grad_edge += tl.load(incoming_ptr + offset, mask=live, other=0.0).to(tl.float32)
            tl.store(grad_edge_ptr + offset, grad_edge, mask=live)

        neighbor = tl.load(index_ptr + row, mask=valid, other=0).to(tl.int64)
        node_offsets = neighbor[:, None] * WIDTH + columns[None, :]
        if MASKED:
            tl.atomic_add(grad_table_ptr + node_offsets, grad_pre * past[:, None], mask=(valid & (past != 0.0))[:, None], sem="relaxed")
            tl.atomic_add(grad_table2_ptr + node_offsets, grad_pre * future[:, None], mask=(valid & (future != 0.0))[:, None], sem="relaxed")
        else:
            tl.atomic_add(grad_table_ptr + node_offsets, grad_pre, mask=live, sem="relaxed")

        # dq: the tile's rows belong to a few consecutive nodes, one fp32 add of each node's partial sum
        first = row0 // NEIGHBORS
        for span in tl.static_range((SUB + NEIGHBORS - 2) // NEIGHBORS + 1):
            group = first + span
            selected = valid & (node == group)
            tl.atomic_add(
                grad_query_ptr + group * WIDTH + columns,
                tl.sum(tl.where(selected[:, None], grad_pre, 0.0), axis=0),
                mask=(group * NEIGHBORS < rows) & (columns < WIDTH),
                sem="relaxed",
            )

    weight_offsets = columns[:, None] * WIDTH + columns[None, :]
    tl.atomic_add(grad_edge_weight_ptr + weight_offsets, d_edge_weight, sem="relaxed")
    tl.atomic_add(grad_hidden_weight_ptr + weight_offsets, d_hidden_weight, sem="relaxed")
    tl.atomic_add(grad_hidden_bias_ptr + columns, d_hidden_bias, sem="relaxed")


@functools.cache
def _keys(gpu: str) -> frozenset[tuple[str, ...]]:
    return frozenset(tuple(key.split("|")[1:3]) for key in table("mpnn_decoder_preact", gpu).get(OP, {}))


@device_constant
def enabled(nodes: int, neighbors: int, masked: bool) -> bool:
    """Whether the current card's launch table carries this kernel at this node bucket and neighbour count."""
    return (f"M={_floor_clamp(nodes, BOTH_ROWS)},NEIGHBORS={neighbors}", f"MASKED={int(masked)}") in _keys(gpu_key())


def fused_message_backward(
    grad_reduced: torch.Tensor,
    pre: torch.Tensor,
    hidden: torch.Tensor,
    edge_states: torch.Tensor,
    index: torch.Tensor,
    edge_weight: torch.Tensor,
    hidden_weight: torch.Tensor,
    mask: torch.Tensor,
    future: torch.Tensor | None,
    past: torch.Tensor | None,
    neighbor_scale: int,
    need_de: bool,
    incoming: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """``(dE, dq, dA, dB, dWe, dWh, dbh)``: ``dE`` shaped like ``edge_states`` (empty without ``need_de``), everything else fp32.

    ``pre`` / ``hidden`` / ``edge_states`` contiguous bf16 ``[B, L, K, 128]``; ``grad_reduced`` ``[B, L, 128]``; ``index`` int64 per edge into the
    flattened node axis; ``edge_weight`` ``[128, 128]`` (any stride) and ``hidden_weight``; ``mask`` the per-edge reduction weight. With
    ``future`` / ``past`` (decoder): ``dA = sum p dpre``, ``dB = sum f dpre`` over the neighbours; without (encoder): ``dA = sum dpre`` and
    ``dB`` is empty. Both ``[B*L, 128]``. ``incoming`` (bf16, shaped like ``edge_states``): another gradient of the edge states, added to ``dE``
    in the same pass (needs ``need_de``)."""
    neighbors = edge_states.shape[-2]
    rows = edge_states.numel() // WIDTH
    nodes = rows // neighbors
    masked = future is not None
    zeros = lambda *shape: torch.zeros(shape, device=edge_states.device, dtype=torch.float32)
    grad_edge = torch.empty_like(edge_states) if need_de else edge_states.new_empty(0)
    grad_query, grad_table = zeros(nodes, WIDTH), zeros(nodes, WIDTH)
    grad_table2 = zeros(nodes, WIDTH) if masked else zeros(0, WIDTH)
    grad_edge_weight, grad_hidden_weight, grad_hidden_bias = zeros(WIDTH, WIDTH), zeros(WIDTH, WIDTH), zeros(WIDTH)
    low = torch.bfloat16
    _message_bwd_fused_kernel[lambda meta: (min(meta["PARTS"], triton.cdiv(rows, meta["SUB"])),)](
        grad_reduced,
        pre,
        hidden,
        edge_states,
        index,
        edge_weight.to(low).contiguous(),
        hidden_weight.to(low).contiguous(),
        mask,
        future if masked else mask,
        past if masked else mask,
        grad_edge,
        grad_query,
        grad_table,
        grad_table2 if masked else grad_table,
        grad_edge_weight,
        grad_hidden_weight,
        grad_hidden_bias,
        grad_edge if incoming is None else incoming,
        rows,
        both_key(nodes, NEIGHBORS=neighbors),
        neighbor_scale,
        NEIGHBORS=neighbors,
        WIDTH=WIDTH,
        MASKED=masked,
        NEED_DE=need_de,
        INCOMING=incoming is not None,
    )
    return grad_edge, grad_query, grad_table, grad_table2, grad_edge_weight, grad_hidden_weight, grad_hidden_bias


__all__ = ["OP", "enabled", "fused_message_backward"]
