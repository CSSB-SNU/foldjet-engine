"""Fused ProteinMPNN residual transition: ``norm(x + dropout(W2 gelu(W1 x + b1) + b2))`` times an optional per-row mask.

One forward kernel per ``BLOCK_M`` rows: W1 and GELU and W2 in hidden chunks (the 512-wide hidden never leaves registers), then the bias,
dropout, residual, LayerNorm and the row mask in the epilogue. The roundings are the ones of the reference under bf16 autocast (the
hidden pre-activation, the GELU output and the update are bf16 values; the residual, the statistics and the normalisation are fp32).

Backward saves only ``v = x + dropout(update)``, the row statistics and the inputs: one kernel per row tile does the LayerNorm backward
and the dropout backward, RECOMPUTES the hidden (``W1 x``, GELU) chunk by chunk, forms the hidden gradient and ``dx``, and writes the
two transient ``[rows, 512]`` operands (hidden gradient, GELU output) the two weight gradients are cuBLAS GEMMs of (fp32 outputs
straight from the GEMM: no cast kernels). The per-program column sums (LayerNorm gamma / beta, both biases) land in a
``[programs, 896]`` buffer reduced by one deterministic sum.

Dropout: the Philox convention of ``mpnn_edge_tail`` -- ``tl.rand(seed, int32 element offset, n_rounds=7) < keep``, the mask redrawn in
backward from the same seed (nothing mask-sized is stored).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

WIDTH = 128
HIDDEN = 512
_PHILOX_ROUNDS = tl.constexpr(7)
#: per-program column sums of the backward: gamma, beta, output bias, expand bias
_PARTIAL = 3 * WIDTH + HIDDEN


def _shape_key(rows: int, **axes: int) -> int:
    return both_key(rows, **axes)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _gelu_grad(x):
    cdf = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    return cdf + x * 0.3989422804014327 * tl.exp(-0.5 * x * x)


@configured(
    "mpnn_transition_fwd_triton",
    key=["shape_key", "DROPOUT", "HAS_MASK", "SAVE"],
    default=dict(BLOCK_M=32, CHUNK=64, num_warps=4, num_stages=2),
)
@triton.jit
def _transition_fwd_kernel(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    gamma_ptr,
    beta_ptr,
    mask_ptr,
    seed_ptr,
    y_ptr,
    v_ptr,
    mean_ptr,
    rstd_ptr,
    rows,
    shape_key,
    keep_probability,
    dropout_scale,
    eps,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CHUNK: tl.constexpr,
    DROPOUT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    SAVE: tl.constexpr,
    ROUND_V: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    tile_off = local[:, None] * WIDTH + cols[None, :]
    x = tl.load(x_ptr + row0 * WIDTH + tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
    x_bf = x.to(tl.bfloat16)

    accumulator = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    for start in range(0, HIDDEN, CHUNK):
        hidden_columns = start + tl.arange(0, CHUNK)
        w1 = tl.load(w1_ptr + hidden_columns[None, :] * WIDTH + cols[:, None]).to(tl.bfloat16)  # [WIDTH, CHUNK]
        b1 = tl.load(b1_ptr + hidden_columns).to(tl.float32)
        hidden = (tl.dot(x_bf, w1) + b1[None, :]).to(tl.bfloat16)
        activated = _gelu(hidden.to(tl.float32)).to(tl.bfloat16)
        w2 = tl.load(w2_ptr + cols[None, :] * HIDDEN + hidden_columns[:, None]).to(tl.bfloat16)  # [CHUNK, WIDTH]
        accumulator = tl.dot(activated, w2, accumulator)

    b2 = tl.load(b2_ptr + cols).to(tl.float32)
    update = (accumulator + b2[None, :]).to(tl.bfloat16)
    if DROPOUT:
        seed = tl.load(seed_ptr)
        keep = tl.rand(seed, (row0 * WIDTH).to(tl.int32) + tile_off, n_rounds=_PHILOX_ROUNDS) < keep_probability
        dropped = tl.where(keep, update.to(tl.float32) * dropout_scale, 0.0).to(tl.bfloat16)
    else:
        dropped = update
    values = x + dropped.to(tl.float32)
    if ROUND_V:
        values = values.to(tl.bfloat16).to(tl.float32)
    mean = tl.sum(values, axis=1) / WIDTH
    centered = values - mean[:, None]
    rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=1) / WIDTH + eps)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)
    beta = tl.load(beta_ptr + cols).to(tl.float32)
    out = centered * rstd[:, None] * gamma[None, :] + beta[None, :]
    if HAS_MASK:
        row_mask = tl.load(mask_ptr + row0 + local, mask=valid, other=0.0).to(tl.float32)
        out = out * row_mask[:, None]
    tl.store(y_ptr + row0 * WIDTH + tile_off, out, mask=valid[:, None])
    if SAVE:
        tl.store(v_ptr + row0 * WIDTH + tile_off, values, mask=valid[:, None])
        tl.store(mean_ptr + row0 + local, mean, mask=valid)
        tl.store(rstd_ptr + row0 + local, rstd, mask=valid)


@configured(
    "mpnn_transition_bwd_triton",
    key=["shape_key", "DROPOUT", "HAS_MASK"],
    default=dict(BLOCK_M=32, CHUNK=64, num_warps=4, num_stages=1),
)
@triton.jit
def _transition_bwd_kernel(
    dy_ptr,
    x_ptr,
    v_ptr,
    mean_ptr,
    rstd_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    gamma_ptr,
    mask_ptr,
    seed_ptr,
    dx_ptr,
    dh_ptr,
    g_ptr,
    dupdate_ptr,
    x_bf_ptr,
    partial_ptr,
    rows,
    shape_key,
    keep_probability,
    dropout_scale,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CHUNK: tl.constexpr,
    DROPOUT: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    program = tl.program_id(0)
    row0 = program.to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    tile_off = local[:, None] * WIDTH + cols[None, :]
    flat = row0 * WIDTH + tile_off

    dy = tl.load(dy_ptr + flat, mask=valid[:, None], other=0.0).to(tl.float32)
    if HAS_MASK:
        row_mask = tl.load(mask_ptr + row0 + local, mask=valid, other=0.0).to(tl.float32)
        dy = dy * row_mask[:, None]
    values = tl.load(v_ptr + flat, mask=valid[:, None], other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row0 + local, mask=valid, other=0.0)
    rstd = tl.load(rstd_ptr + row0 + local, mask=valid, other=0.0)
    gamma = tl.load(gamma_ptr + cols).to(tl.float32)

    normalized = (values - mean[:, None]) * rstd[:, None]
    scaled = dy * gamma[None, :]
    grad_values = rstd[:, None] * (
        scaled - (tl.sum(scaled, axis=1) / WIDTH)[:, None] - normalized * (tl.sum(scaled * normalized, axis=1) / WIDTH)[:, None]
    )
    base = program * (3 * WIDTH + HIDDEN)
    tl.store(partial_ptr + base + cols, tl.sum(dy * normalized, axis=0))
    tl.store(partial_ptr + base + WIDTH + cols, tl.sum(dy, axis=0))

    if DROPOUT:
        seed = tl.load(seed_ptr)
        keep = tl.rand(seed, (row0 * WIDTH).to(tl.int32) + tile_off, n_rounds=_PHILOX_ROUNDS) < keep_probability
        grad_update = tl.where(keep, grad_values * dropout_scale, 0.0).to(tl.bfloat16)
    else:
        grad_update = grad_values.to(tl.bfloat16)
    tl.store(partial_ptr + base + 2 * WIDTH + cols, tl.sum(grad_update.to(tl.float32), axis=0))
    tl.store(dupdate_ptr + flat, grad_update, mask=valid[:, None])

    x = tl.load(x_ptr + flat, mask=valid[:, None], other=0.0).to(tl.float32)
    x_bf = x.to(tl.bfloat16)
    tl.store(x_bf_ptr + flat, x_bf, mask=valid[:, None])

    grad_x = grad_values
    chunk_cols = tl.arange(0, CHUNK)
    for start in range(0, HIDDEN, CHUNK):
        hidden_columns = start + chunk_cols
        w1 = tl.load(w1_ptr + hidden_columns[None, :] * WIDTH + cols[:, None]).to(tl.bfloat16)  # [WIDTH, CHUNK]
        b1 = tl.load(b1_ptr + hidden_columns).to(tl.float32)
        hidden = (tl.dot(x_bf, w1) + b1[None, :]).to(tl.bfloat16).to(tl.float32)
        hidden_off = row0 * HIDDEN + local[:, None] * HIDDEN + hidden_columns[None, :]
        tl.store(g_ptr + hidden_off, _gelu(hidden).to(tl.bfloat16), mask=valid[:, None])
        w2 = tl.load(w2_ptr + cols[:, None] * HIDDEN + hidden_columns[None, :]).to(tl.bfloat16)  # [WIDTH, CHUNK]
        grad_hidden = (tl.dot(grad_update, w2) * _gelu_grad(hidden)).to(tl.bfloat16)
        tl.store(dh_ptr + hidden_off, grad_hidden, mask=valid[:, None])
        tl.store(partial_ptr + base + 3 * WIDTH + hidden_columns, tl.sum(grad_hidden.to(tl.float32), axis=0))
        w1_rows = tl.load(w1_ptr + hidden_columns[:, None] * WIDTH + cols[None, :]).to(tl.bfloat16)  # [CHUNK, WIDTH]
        grad_x = tl.dot(grad_hidden, w1_rows, grad_x)
    tl.store(dx_ptr + flat, grad_x, mask=valid[:, None])


def _forward_fake(x, w1, b1, w2, b2, gamma, beta, row_mask, seed, eps: float, probability: float, save: bool, round_v: bool, out_dtype):
    rows = x.shape[0]
    out = x.new_empty(x.shape, dtype=out_dtype)
    if save:
        return out, x.new_empty(x.shape), x.new_empty(rows, dtype=torch.float32), x.new_empty(rows, dtype=torch.float32)
    return out, x.new_empty(0), x.new_empty(0, dtype=torch.float32), x.new_empty(0, dtype=torch.float32)


@opaque(fake=_forward_fake, name="mpnn_transition_fwd_v1")
def _forward_op(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    row_mask: torch.Tensor | None,
    seed: torch.Tensor,
    eps: float,
    probability: float,
    save: bool,
    round_v: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x`` ``[rows, 128]`` fp32 / bf16 contiguous -> (output in ``out_dtype``, and with ``save`` the pre-norm values (``x``'s dtype), mean,
    rstd; empty otherwise)."""
    rows = x.shape[0]
    dropout = probability > 0.0
    out = torch.empty((rows, WIDTH), device=x.device, dtype=out_dtype)
    if save:
        values = torch.empty_like(x)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
    else:
        values = x.new_empty(0)
        mean = x.new_empty(0, dtype=torch.float32)
        rstd = x.new_empty(0, dtype=torch.float32)
    _transition_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)](
        x,
        w1,
        b1,
        w2,
        b2,
        gamma,
        beta,
        row_mask if row_mask is not None else x,
        seed,
        out,
        values,
        mean,
        rstd,
        rows,
        _shape_key(rows),
        1.0 - probability,
        1.0 / (1.0 - probability) if dropout else 1.0,
        eps,
        WIDTH=WIDTH,
        HIDDEN=HIDDEN,
        DROPOUT=dropout,
        HAS_MASK=row_mask is not None,
        SAVE=save,
        ROUND_V=round_v,
    )
    return out, values, mean, rstd


def _backward_fake(dy, x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed, probability: float):
    return (
        x.new_empty(x.shape),
        w1.new_empty(w1.shape, dtype=torch.float32),
        w2.new_empty(w2.shape, dtype=torch.float32),
        x.new_empty(_PARTIAL, dtype=torch.float32),
    )


@opaque(fake=_backward_fake, name="mpnn_transition_bwd_v1")
def _backward_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    values: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    gamma: torch.Tensor,
    row_mask: torch.Tensor | None,
    seed: torch.Tensor,
    probability: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dx in ``x``'s dtype, dW1 ``[512, 128]`` fp32, dW2 ``[128, 512]`` fp32, the column sums ``[896]`` fp32: gamma, beta, b2, b1)."""
    rows = x.shape[0]
    dropout = probability > 0.0
    dx = torch.empty_like(x)
    dh = torch.empty((rows, HIDDEN), device=x.device, dtype=torch.bfloat16)
    g = torch.empty((rows, HIDDEN), device=x.device, dtype=torch.bfloat16)
    dupdate = torch.empty((rows, WIDTH), device=x.device, dtype=torch.bfloat16)
    x_bf = torch.empty((rows, WIDTH), device=x.device, dtype=torch.bfloat16)
    max_programs = triton.cdiv(rows, 16)  # the smallest BLOCK_M a config may take
    partial = torch.empty((max_programs, _PARTIAL), device=x.device, dtype=torch.float32)
    launched = [0]

    def grid(meta):
        launched[0] = triton.cdiv(rows, meta["BLOCK_M"])
        return (launched[0],)

    _transition_bwd_kernel[grid](
        dy,
        x,
        values,
        mean,
        rstd,
        w1,
        b1,
        w2,
        gamma,
        row_mask if row_mask is not None else x,
        seed,
        dx,
        dh,
        g,
        dupdate,
        x_bf,
        partial,
        rows,
        _shape_key(rows),
        1.0 - probability,
        1.0 / (1.0 - probability) if dropout else 1.0,
        WIDTH=WIDTH,
        HIDDEN=HIDDEN,
        DROPOUT=dropout,
        HAS_MASK=row_mask is not None,
    )
    with torch.autocast("cuda", enabled=False):
        grad_w1 = torch.mm(dh.t(), x_bf, out_dtype=torch.float32)
        grad_w2 = torch.mm(dupdate.t(), g, out_dtype=torch.float32)
        sums = partial[: launched[0]].sum(dim=0)
    return dx, grad_w1, grad_w2, sums


class _Transition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, gamma, beta, row_mask, seed, eps, probability, save, round_v, out_dtype):
        out, values, mean, rstd = _forward_op(x, w1, b1, w2, b2, gamma, beta, row_mask, seed, eps, probability, save, round_v, out_dtype)
        if save:
            ctx.save_for_backward(x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed)
            ctx.probability = probability
            ctx.dtypes = (w1.dtype, b1.dtype, w2.dtype, b2.dtype, gamma.dtype, beta.dtype)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed = ctx.saved_tensors
        dx, dw1, dw2, sums = _backward_op(dy.contiguous(), x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed, ctx.probability)
        w1_dtype, b1_dtype, w2_dtype, b2_dtype, gamma_dtype, beta_dtype = ctx.dtypes
        grad_gamma, grad_beta, grad_b2, grad_b1 = sums.split((WIDTH, WIDTH, WIDTH, HIDDEN))
        return (
            dx,
            dw1.to(w1_dtype),
            grad_b1.to(b1_dtype),
            dw2.to(w2_dtype),
            grad_b2.to(b2_dtype),
            grad_gamma.to(gamma_dtype),
            grad_beta.to(beta_dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def residual_transition(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    *,
    eps: float,
    probability: float,
    row_mask: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    """``row_mask * norm(x + dropout(W2 gelu(W1 x + b1) + b2))`` on ``x`` ``[..., 128]`` (fp32 or bf16; weights fp32 or bf16, the GEMMs in bf16
    with fp32 accumulation). ``out_dtype``: the output's dtype (default ``x``'s). ``probability`` > 0 draws a fresh Philox seed per call
    unless ``seed`` (an int64 tensor of one element) is given."""
    shape = x.shape
    flat = x.reshape(-1, WIDTH).contiguous()
    if probability > 0.0 and seed is None:
        seed = torch.randint(0, 2**31 - 1, (1,), device=x.device, dtype=torch.int64)
    elif seed is None:
        seed = torch.zeros(1, device=x.device, dtype=torch.int64)
    params = (w1, b1, w2, b2, gamma, beta)
    save = torch.is_grad_enabled() and any(t.requires_grad for t in (x, *params))
    mask = None if row_mask is None else row_mask.reshape(-1).to(torch.float32).contiguous()
    out = _Transition.apply(
        flat,
        *params,
        mask,
        seed,
        float(eps),
        float(probability),
        save,
        x.dtype == torch.bfloat16,
        out_dtype or x.dtype,
    )
    return out.reshape(shape)


__all__ = ["residual_transition"]
