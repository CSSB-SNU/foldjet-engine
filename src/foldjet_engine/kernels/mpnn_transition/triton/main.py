"""Fused ProteinMPNN residual transition: ``norm(x + dropout(W2 gelu(W1 x + b1) + b2))`` times an optional per-row mask, and the same with
the node-message update in front of it (``UPDATE``)::

    x <- norm1(x + dropout(Wo r + scale * bo))          then          row_mask * norm(x + dropout(W2 gelu(W1 x + b1) + b2))

One forward kernel per ``BLOCK_M`` rows: (the update projection, its dropout, residual and LayerNorm;) W1 and GELU and W2 in hidden chunks
(the 512-wide hidden never leaves registers), then the bias, dropout, residual, LayerNorm and the row mask in the epilogue. The roundings
are the ones of the reference under bf16 autocast (the update projection, the hidden pre-activation, the GELU output and the FFN update
are bf16 values; the residuals, the statistics and the normalisations are fp32).

Backward saves only the pre-norm values ``v`` (one or two), the row statistics and the inputs: one kernel per row tile does the LayerNorm
backward and the dropout backward, RECOMPUTES the hidden (``W1 x``, GELU) chunk by chunk, forms the hidden gradient and ``dx`` (with
``UPDATE`` continues through the first LayerNorm and the update projection), and writes the transient operands (hidden gradient ``[rows, 512]``,
GELU output ``[rows, 512]``) the weight gradients are cuBLAS GEMMs of (fp32 outputs straight from the GEMM: no cast kernels). The
per-program column sums (LayerNorm gammas / betas, biases) land in a ``[programs, 896 (+384)]`` buffer reduced by one deterministic sum.

Dropout: the Philox convention of ``mpnn_edge_tail`` -- ``tl.rand(seed, int32 element offset, n_rounds=7) < keep``, the mask redrawn in
backward from the same seed (nothing mask-sized is stored); the update's dropout draws from ``seed[1]``.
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
#: per-program column sums of the backward: gamma, beta, output bias, expand bias; with the update also its gamma, beta, bias
_PARTIAL = 3 * WIDTH + HIDDEN
_PARTIAL_UPDATE = _PARTIAL + 3 * WIDTH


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
    key=["shape_key", "DROPOUT", "HAS_MASK", "SAVE", "UPDATE"],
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
    r_ptr,
    wo_ptr,
    bo_ptr,
    scale_ptr,
    gamma0_ptr,
    beta0_ptr,
    v0_ptr,
    mean0_ptr,
    rstd0_ptr,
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
    UPDATE: tl.constexpr,
    ROUND_V: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    local = tl.arange(0, BLOCK_M)
    valid = local < rows - row0
    cols = tl.arange(0, WIDTH)
    tile_off = local[:, None] * WIDTH + cols[None, :]
    x = tl.load(x_ptr + row0 * WIDTH + tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
    if UPDATE:
        r = tl.load(r_ptr + row0 * WIDTH + tile_off, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        wo = tl.load(wo_ptr + cols[None, :] * WIDTH + cols[:, None]).to(tl.bfloat16)  # [in, out]
        bo = tl.load(bo_ptr + cols).to(tl.float32)
        scale = tl.load(scale_ptr + row0 + local, mask=valid, other=0.0)
        message = tl.dot(r, wo).to(tl.bfloat16).to(tl.float32) + scale[:, None] * bo[None, :]
        if DROPOUT:
            seed0 = tl.load(seed_ptr + 1)
            keep0 = tl.rand(seed0, (row0 * WIDTH).to(tl.int32) + tile_off, n_rounds=_PHILOX_ROUNDS) < keep_probability
            message = tl.where(keep0, message * dropout_scale, 0.0)
        values0 = x + message
        if ROUND_V:
            values0 = values0.to(tl.bfloat16).to(tl.float32)
        mean0 = tl.sum(values0, axis=1) / WIDTH
        centered0 = values0 - mean0[:, None]
        rstd0 = 1.0 / tl.sqrt(tl.sum(centered0 * centered0, axis=1) / WIDTH + eps)
        x = centered0 * rstd0[:, None] * tl.load(gamma0_ptr + cols).to(tl.float32)[None, :] + tl.load(beta0_ptr + cols).to(tl.float32)[None, :]
        if ROUND_V:
            x = x.to(tl.bfloat16).to(tl.float32)
        if SAVE:
            tl.store(v0_ptr + row0 * WIDTH + tile_off, values0, mask=valid[:, None])
            tl.store(mean0_ptr + row0 + local, mean0, mask=valid)
            tl.store(rstd0_ptr + row0 + local, rstd0, mask=valid)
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
    key=["shape_key", "DROPOUT", "HAS_MASK", "UPDATE"],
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
    wo_ptr,
    scale_ptr,
    gamma0_ptr,
    beta0_ptr,
    v0_ptr,
    mean0_ptr,
    rstd0_ptr,
    dx_ptr,
    dh_ptr,
    g_ptr,
    dupdate_ptr,
    x_bf_ptr,
    dmessage_ptr,
    dr_ptr,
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
    UPDATE: tl.constexpr,
    ROUND_V: tl.constexpr,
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
    width_sums: tl.constexpr = 6 * WIDTH + HIDDEN if UPDATE else 3 * WIDTH + HIDDEN
    base = program * width_sums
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

    if UPDATE:
        values0 = tl.load(v0_ptr + flat, mask=valid[:, None], other=0.0).to(tl.float32)
        mean0 = tl.load(mean0_ptr + row0 + local, mask=valid, other=0.0)
        rstd0 = tl.load(rstd0_ptr + row0 + local, mask=valid, other=0.0)
        gamma0 = tl.load(gamma0_ptr + cols).to(tl.float32)
        normalized0 = (values0 - mean0[:, None]) * rstd0[:, None]
        x = normalized0 * gamma0[None, :] + tl.load(beta0_ptr + cols).to(tl.float32)[None, :]
        if ROUND_V:
            x = x.to(tl.bfloat16).to(tl.float32)
    else:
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

    if UPDATE:
        scaled0 = grad_x * gamma0[None, :]
        grad_values0 = rstd0[:, None] * (
            scaled0 - (tl.sum(scaled0, axis=1) / WIDTH)[:, None] - normalized0 * (tl.sum(scaled0 * normalized0, axis=1) / WIDTH)[:, None]
        )
        tl.store(partial_ptr + base + 3 * WIDTH + HIDDEN + cols, tl.sum(grad_x * normalized0, axis=0))
        tl.store(partial_ptr + base + 4 * WIDTH + HIDDEN + cols, tl.sum(grad_x, axis=0))
        grad_message = grad_values0
        if DROPOUT:
            seed0 = tl.load(seed_ptr + 1)
            keep0 = tl.rand(seed0, (row0 * WIDTH).to(tl.int32) + tile_off, n_rounds=_PHILOX_ROUNDS) < keep_probability
            grad_message = tl.where(keep0, grad_message * dropout_scale, 0.0)
        scale = tl.load(scale_ptr + row0 + local, mask=valid, other=0.0)
        tl.store(partial_ptr + base + 5 * WIDTH + HIDDEN + cols, tl.sum(grad_message * scale[:, None], axis=0))
        grad_message_low = grad_message.to(tl.bfloat16)
        tl.store(dmessage_ptr + flat, grad_message_low, mask=valid[:, None])
        wo_rows = tl.load(wo_ptr + cols[:, None] * WIDTH + cols[None, :]).to(tl.bfloat16)  # [out, in]
        tl.store(dr_ptr + flat, tl.dot(grad_message_low, wo_rows), mask=valid[:, None])
        tl.store(dx_ptr + flat, grad_values0, mask=valid[:, None])
    else:
        tl.store(dx_ptr + flat, grad_x, mask=valid[:, None])


# ---------------------------------------------------------------------------------------------------------------- ops
def _forward_fake(
    x, w1, b1, w2, b2, gamma, beta, row_mask, seed, r, wo, bo, scale, gamma0, beta0, eps: float, probability: float, save: bool,
    round_v: bool, out_dtype,
):  # fmt: skip
    out = x.new_empty(x.shape, dtype=out_dtype)

    def values(on):
        return x.new_empty(x.shape if on else 0)

    def stats(on):
        return x.new_empty(x.shape[0] if on else 0, dtype=torch.float32)

    first = save and r is not None
    return out, values(save), stats(save), stats(save), values(first), stats(first), stats(first)


@opaque(fake=_forward_fake, name="mpnn_transition_fwd_v2")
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
    r: torch.Tensor | None,
    wo: torch.Tensor | None,
    bo: torch.Tensor | None,
    scale: torch.Tensor | None,
    gamma0: torch.Tensor | None,
    beta0: torch.Tensor | None,
    eps: float,
    probability: float,
    save: bool,
    round_v: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x`` ``[rows, 128]`` fp32 / bf16 contiguous -> (output in ``out_dtype``, and with ``save`` the pre-norm values (``x``'s dtype), mean,
    rstd of the transition, then of the update; empty otherwise). ``r`` is not ``None``: the update runs first."""
    rows = x.shape[0]
    dropout = probability > 0.0
    update = r is not None
    out = torch.empty((rows, WIDTH), device=x.device, dtype=out_dtype)
    # every returned tensor is its own allocation (a custom op's returns may not alias)
    values, values0 = x.new_empty(0), x.new_empty(0)
    mean, rstd, mean0, rstd0 = (x.new_empty(0, dtype=torch.float32) for _ in range(4))
    if save:
        values = torch.empty_like(x)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        if update:
            values0 = torch.empty_like(x)
            mean0 = torch.empty(rows, device=x.device, dtype=torch.float32)
            rstd0 = torch.empty(rows, device=x.device, dtype=torch.float32)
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
        r if update else x,
        wo if update else w1,
        bo if update else b1,
        scale if update else mean,
        gamma0 if update else gamma,
        beta0 if update else beta,
        values0,
        mean0,
        rstd0,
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
        UPDATE=update,
        ROUND_V=round_v,
    )
    return out, values, mean, rstd, values0, mean0, rstd0


def _backward_fake(
    dy, x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed, r, wo, scale, gamma0, beta0, values0, mean0, rstd0,
    probability: float, round_v: bool,
):  # fmt: skip
    f = dict(dtype=torch.float32)
    return (
        x.new_empty(x.shape),
        w1.new_empty(w1.shape, **f),
        w2.new_empty(w2.shape, **f),
        x.new_empty(_PARTIAL if r is None else _PARTIAL_UPDATE, **f),
        x.new_empty(0) if r is None else x.new_empty(x.shape, **f),
        x.new_empty(0) if r is None else x.new_empty((WIDTH, WIDTH), **f),
    )


@opaque(fake=_backward_fake, name="mpnn_transition_bwd_v2")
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
    r: torch.Tensor | None,
    wo: torch.Tensor | None,
    scale: torch.Tensor | None,
    gamma0: torch.Tensor | None,
    beta0: torch.Tensor | None,
    values0: torch.Tensor,
    mean0: torch.Tensor,
    rstd0: torch.Tensor,
    probability: float,
    round_v: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dx in ``x``'s dtype, dW1 ``[512, 128]`` fp32, dW2 ``[128, 512]`` fp32, the column sums fp32: gamma, beta, b2, b1 (, gamma0, beta0, bo),
    and with the update dr ``[rows, 128]`` and dWo ``[128, 128]`` fp32; empty otherwise)."""
    rows = x.shape[0]
    dropout = probability > 0.0
    update = r is not None
    dx = torch.empty_like(x)
    dh = torch.empty((rows, HIDDEN), device=x.device, dtype=torch.bfloat16)
    g = torch.empty((rows, HIDDEN), device=x.device, dtype=torch.bfloat16)
    dupdate = torch.empty((rows, WIDTH), device=x.device, dtype=torch.bfloat16)
    x_bf = torch.empty((rows, WIDTH), device=x.device, dtype=torch.bfloat16)
    dmessage = torch.empty((rows, WIDTH), device=x.device, dtype=torch.bfloat16) if update else dupdate
    dr = torch.empty((rows, WIDTH), device=x.device, dtype=torch.float32) if update else x.new_empty(0)
    max_programs = triton.cdiv(rows, 16)  # the smallest BLOCK_M a config may take
    width_sums = _PARTIAL_UPDATE if update else _PARTIAL
    partial = torch.empty((max_programs, width_sums), device=x.device, dtype=torch.float32)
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
        wo if update else w1,
        scale if update else mean,
        gamma0 if update else gamma,
        beta0 if update else gamma,
        values0,
        mean0,
        rstd0,
        dx,
        dh,
        g,
        dupdate,
        x_bf,
        dmessage,
        dr,
        partial,
        rows,
        _shape_key(rows),
        1.0 - probability,
        1.0 / (1.0 - probability) if dropout else 1.0,
        WIDTH=WIDTH,
        HIDDEN=HIDDEN,
        DROPOUT=dropout,
        HAS_MASK=row_mask is not None,
        UPDATE=update,
        ROUND_V=round_v,
    )
    with torch.autocast("cuda", enabled=False):
        grad_w1 = torch.mm(dh.t(), x_bf, out_dtype=torch.float32)
        grad_w2 = torch.mm(dupdate.t(), g, out_dtype=torch.float32)
        grad_wo = torch.mm(dmessage.t(), r.to(torch.bfloat16), out_dtype=torch.float32) if update else x.new_empty(0)
        sums = partial[: launched[0]].sum(dim=0)
    return dx, grad_w1, grad_w2, sums, dr, grad_wo


class _Transition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, gamma, beta, row_mask, seed, r, wo, bo, scale, gamma0, beta0, eps, probability, save, round_v,
                out_dtype):  # fmt: skip
        out, values, mean, rstd, values0, mean0, rstd0 = _forward_op(
            x, w1, b1, w2, b2, gamma, beta, row_mask, seed, r, wo, bo, scale, gamma0, beta0, eps, probability, save, round_v, out_dtype
        )
        if save:
            ctx.save_for_backward(x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed, r, wo, scale, gamma0, beta0, values0, mean0,
                                  rstd0)  # fmt: skip
            ctx.probability = probability
            ctx.round_v = round_v
            ctx.dtypes = (w1.dtype, b1.dtype, w2.dtype, b2.dtype, gamma.dtype, beta.dtype)
            ctx.update_dtypes = None if r is None else (r.dtype, wo.dtype, bo.dtype, gamma0.dtype, beta0.dtype)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed, r, wo, scale, gamma0, beta0, values0, mean0, rstd0 = ctx.saved_tensors
        dx, dw1, dw2, sums, dr, dwo = _backward_op(
            dy.contiguous(), x, values, mean, rstd, w1, b1, w2, gamma, row_mask, seed, r, wo, scale, gamma0, beta0, values0, mean0, rstd0,
            ctx.probability, ctx.round_v,
        )  # fmt: skip
        w1_dtype, b1_dtype, w2_dtype, b2_dtype, gamma_dtype, beta_dtype = ctx.dtypes
        if ctx.update_dtypes is None:
            grad_gamma, grad_beta, grad_b2, grad_b1 = sums.split((WIDTH, WIDTH, WIDTH, HIDDEN))
            update_grads = (None, None, None, None, None, None)
        else:
            grad_gamma, grad_beta, grad_b2, grad_b1, grad_gamma0, grad_beta0, grad_bo = sums.split(
                (WIDTH, WIDTH, WIDTH, HIDDEN, WIDTH, WIDTH, WIDTH)
            )
            r_dtype, wo_dtype, bo_dtype, gamma0_dtype, beta0_dtype = ctx.update_dtypes
            update_grads = (
                dr.to(r_dtype),
                dwo.to(wo_dtype),
                grad_bo.to(bo_dtype),
                None,
                grad_gamma0.to(gamma0_dtype),
                grad_beta0.to(beta0_dtype),
            )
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
            *update_grads,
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
    message: torch.Tensor | None = None,
    message_weight: torch.Tensor | None = None,
    message_bias: torch.Tensor | None = None,
    message_scale: torch.Tensor | None = None,
    message_gamma: torch.Tensor | None = None,
    message_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    """``row_mask * norm(x + dropout(W2 gelu(W1 x + b1) + b2))`` on ``x`` ``[..., 128]`` (fp32 or bf16; weights fp32 or bf16, the GEMMs in bf16
    with fp32 accumulation). ``out_dtype``: the output's dtype (default ``x``'s). ``probability`` > 0 draws fresh Philox seeds per call unless
    ``seed`` (an int64 tensor: one element, two with ``message``) is given.

    ``message`` ``[..., 128]`` given: ``x`` is first replaced by ``norm1(x + dropout(message @ Wo^T + scale * bo))`` with ``message_weight``
    ``[128, 128]``, ``message_bias``, ``message_scale`` (one fp32 value per row) and the first norm's affine."""
    shape = x.shape
    flat = x.reshape(-1, WIDTH).contiguous()
    count = 1 if message is None else 2
    if probability > 0.0 and seed is None:
        seed = torch.randint(0, 2**31 - 1, (count,), device=x.device, dtype=torch.int64)
    elif seed is None:
        seed = torch.zeros(count, device=x.device, dtype=torch.int64)
    params = (w1, b1, w2, b2, gamma, beta)
    update = (None,) * 6
    if message is not None:
        update = (
            message.reshape(-1, WIDTH).contiguous(),
            message_weight,
            message_bias,
            message_scale.reshape(-1),
            message_gamma,
            message_beta,
        )
    save = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, *params, *update))
    mask = None if row_mask is None else row_mask.reshape(-1).to(torch.float32).contiguous()
    out = _Transition.apply(
        flat,
        *params,
        mask,
        seed,
        *update,
        float(eps),
        float(probability),
        save,
        x.dtype == torch.bfloat16,
        out_dtype or x.dtype,
    )
    return out.reshape(shape)


__all__ = ["residual_transition"]
