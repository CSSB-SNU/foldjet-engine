"""ProteinMPNN's output projection ``[rows, 128] -> [rows, V]`` (V <= 32; 21 residue types) with its log-softmax: one forward kernel, one
backward kernel.

Forward: the GEMM, the bf16 rounding of the logits (the reference's autocast ``Linear`` output) and, with ``log_prob``, the fp32 log-softmax of
those bf16 values (the reference's autocast ``log_softmax``); the result is the log-probabilities (fp32, saved for backward) or the bf16
logits. Backward: ``dlogits = dy - softmax * sum(dy)`` (log-softmax) from the saved log-probabilities, ``dX = dlogits W`` and the per-program
``dW`` / ``db`` partials, reduced by one deterministic sum.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

WIDTH = 128
MAX_VOCABULARY = 32


def _shape_key(rows: int, **axes: int) -> int:
    return both_key(rows, **axes)


@configured("mpnn_output_fwd_triton", key=["shape_key", "LOG_PROB"], default=dict(BLOCK_M=64, num_warps=4, num_stages=2))
@triton.jit
def _output_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    rows,
    shape_key,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    PADDED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LOG_PROB: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    vocab = tl.arange(0, PADDED)
    in_vocab = vocab < VOCAB
    x = tl.load(x_ptr + row0 * WIDTH + local[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
    w = tl.load(w_ptr + vocab[None, :] * WIDTH + cols[:, None], mask=in_vocab[None, :], other=0.0).to(tl.bfloat16)  # [WIDTH, PADDED]
    bias = tl.load(b_ptr + vocab, mask=in_vocab, other=0.0).to(tl.float32)
    logits = (tl.dot(x, w) + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    store_off = row0 * VOCAB + local[:, None] * VOCAB + vocab[None, :]
    store_mask = valid[:, None] & in_vocab[None, :]
    if LOG_PROB:
        logits = tl.where(in_vocab[None, :], logits, float("-inf"))
        peak = tl.max(logits, axis=1)
        shifted = logits - peak[:, None]
        total = tl.sum(tl.exp(shifted), axis=1)
        tl.store(out_ptr + store_off, shifted - tl.log(total)[:, None], mask=store_mask)
    else:
        tl.store(out_ptr + store_off, logits, mask=store_mask)


@configured("mpnn_output_bwd_triton", key=["shape_key", "LOG_PROB"], default=dict(BLOCK_M=64, num_warps=4, num_stages=2))
@triton.jit
def _output_bwd_kernel(
    dy_ptr,
    y_ptr,
    x_ptr,
    w_ptr,
    dx_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    rows,
    shape_key,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    PADDED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LOG_PROB: tl.constexpr,
):
    program = tl.program_id(0)
    row0 = program.to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    vocab = tl.arange(0, PADDED)
    in_vocab = vocab < VOCAB
    tile_mask = valid[:, None] & in_vocab[None, :]
    vocab_off = row0 * VOCAB + local[:, None] * VOCAB + vocab[None, :]
    dy = tl.load(dy_ptr + vocab_off, mask=tile_mask, other=0.0).to(tl.float32)
    if LOG_PROB:
        y = tl.load(y_ptr + vocab_off, mask=tile_mask, other=float("-inf"))
        dy = dy - tl.exp(y) * tl.sum(dy, axis=1)[:, None]
    dlogits = tl.where(tile_mask, dy, 0.0).to(tl.bfloat16)
    w = tl.load(w_ptr + vocab[:, None] * WIDTH + cols[None, :], mask=in_vocab[:, None], other=0.0).to(tl.bfloat16)  # [PADDED, WIDTH]
    x_off = row0 * WIDTH + local[:, None] * WIDTH + cols[None, :]
    tl.store(dx_ptr + x_off, tl.dot(dlogits, w), mask=valid[:, None])
    x = tl.load(x_ptr + x_off, mask=valid[:, None], other=0.0).to(tl.bfloat16)
    tl.store(dw_partial_ptr + program * PADDED * WIDTH + vocab[:, None] * WIDTH + cols[None, :], tl.dot(tl.trans(dlogits), x))
    tl.store(db_partial_ptr + program * PADDED + vocab, tl.sum(dlogits.to(tl.float32), axis=0))


def _padded(vocabulary: int) -> int:
    return max(16, triton.next_power_of_2(vocabulary))


def _forward_fake(x, weight, bias, log_prob: bool):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32 if log_prob else torch.bfloat16)


@opaque(fake=_forward_fake, name="mpnn_output_fwd_v1")
def _forward_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, log_prob: bool) -> torch.Tensor:
    """``x`` ``[rows, 128]`` fp32 / bf16 -> ``[rows, V]``: fp32 log-probabilities, or bf16 logits."""
    rows, vocabulary = x.shape[0], weight.shape[0]
    out = torch.empty((rows, vocabulary), device=x.device, dtype=torch.float32 if log_prob else torch.bfloat16)
    _output_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)](
        x, weight, bias, out, rows, _shape_key(rows), VOCAB=vocabulary, WIDTH=WIDTH, PADDED=_padded(vocabulary), LOG_PROB=log_prob
    )
    return out


def _backward_fake(dy, y, x, weight, log_prob: bool):
    return (
        x.new_empty(x.shape),
        weight.new_empty(weight.shape, dtype=torch.float32),
        weight.new_empty(weight.shape[0], dtype=torch.float32),
    )


@opaque(fake=_backward_fake, name="mpnn_output_bwd_v1")
def _backward_op(
    dy: torch.Tensor, y: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, log_prob: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dX in ``x``'s dtype, dW fp32 ``[V, 128]``, db fp32 ``[V]``); ``y``: the saved log-probabilities (unread without ``log_prob``)."""
    rows, vocabulary = x.shape[0], weight.shape[0]
    padded = _padded(vocabulary)
    dx = torch.empty_like(x)
    programs = triton.cdiv(rows, 16)  # at most (the smallest BLOCK_M a config may take)
    dw_partial = torch.empty((programs, padded, WIDTH), device=x.device, dtype=torch.float32)
    db_partial = torch.empty((programs, padded), device=x.device, dtype=torch.float32)
    launched = [0]

    def grid(meta):
        launched[0] = triton.cdiv(rows, meta["BLOCK_M"])
        return (launched[0],)

    _output_bwd_kernel[grid](
        dy, y, x, weight, dx, dw_partial, db_partial, rows, _shape_key(rows), VOCAB=vocabulary, WIDTH=WIDTH, PADDED=padded, LOG_PROB=log_prob
    )
    with torch.autocast("cuda", enabled=False):
        return dx, dw_partial[: launched[0]].sum(dim=0)[:vocabulary], db_partial[: launched[0]].sum(dim=0)[:vocabulary]


class _OutputProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, log_prob):
        out = _forward_op(x, weight, bias, log_prob)
        ctx.save_for_backward(x, weight, out if log_prob else x.new_empty(0))
        ctx.log_prob = log_prob
        ctx.dtypes = (weight.dtype, bias.dtype)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, y = ctx.saved_tensors
        dx, dw, db = _backward_op(dy.contiguous(), y, x, weight, ctx.log_prob)
        return dx, dw.to(ctx.dtypes[0]), db.to(ctx.dtypes[1]), None


def output_projection(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, *, log_prob: bool) -> torch.Tensor:
    """``x`` ``[..., 128]`` -> ``[..., V]``: ``log_softmax(x @ weight.T + bias)`` in fp32 (``log_prob``) or the bf16 logits."""
    flat = x.reshape(-1, WIDTH).contiguous()
    return _OutputProjection.apply(flat, weight, bias, log_prob).reshape(*x.shape[:-1], weight.shape[0])


__all__ = ["output_projection"]
