"""One kernel for the message of a LigandMPNN ligand layer (``DecLayerJ`` / the ``DecLayer`` context layer of the original).

Per group ``g`` (a residue for the context layer, a (residue, ligand atom) pair for the atom-pair layer) of ``M`` edge rows::

    pre[g, k]   = base[g] + X1[g, k] @ W1a^T (+ X2[g, k] @ W1b^T)      # the node-side block + bias arrive as ``base`` (fp32 [G, 128])
    reduced[g]  = sum_k mask[g, k] * gelu(W2 gelu(pre[g, k]) + b2) / scale

(the layer's output projection, residual norm and transition follow on the existing transition kernel). Nothing edge-sized is written.
A program owns ``GPT = BLOCK_M // M`` whole groups (``M`` consecutive rows each, no padding to a power of two): the edge block of the
packed first projection (``K = 128`` or ``2 * 128`` for the context layer, whose edge input is the concatenation of two tensors that is
never formed), GELU, the hidden projection, GELU, and the masked per-group sum as one tensor-core dot with a 0/1 segment matrix.
Roundings follow the ProteinMPNN message kernels: the preactivation, the activated value, the projected value and its GELU are bf16.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key

WIDTH = tl.constexpr(128)
MAX_ATOMS = 128  # rows per group: a group's rows fit one tile


@triton.jit
def _tanh(x):
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + _tanh(0.7978845608 * (x + 0.044715 * x * x * x)))



@configured(
    "mpnn_ligand_message_fwd_triton",
    key=["shape_key", "M", "HAS_X2"],
    default=[
        dict(BLOCK_M=64, BLOCK_K=32, num_warps=4, num_stages=2),
        dict(BLOCK_M=128, BLOCK_K=32, num_warps=8, num_stages=2),
        dict(BLOCK_M=64, BLOCK_K=64, num_warps=4, num_stages=2),
        dict(BLOCK_M=128, BLOCK_K=32, num_warps=4, num_stages=1),
    ],
    prune=lambda configs, nargs, **meta: [c for c in configs if c.kwargs["BLOCK_M"] >= int(meta["M"])],
)
@triton.jit
def _message_kernel(
    x1_ptr,
    x2_ptr,
    base_ptr,
    mask_ptr,
    w1_ptr,
    w2_ptr,
    b2_ptr,
    out_ptr,
    pre_ptr,
    projected_ptr,
    groups,
    scale,
    shape_key,
    M: tl.constexpr,
    HAS_X2: tl.constexpr,
    W1_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GPT_PAD: tl.constexpr,
    SAVE: tl.constexpr,  # also write ``pre`` and ``projected`` (bf16, [rows, 128]) for a backward that does not recompute them
):
    GPT: tl.constexpr = BLOCK_M // M
    group0 = tl.program_id(0).to(tl.int64) * GPT
    rows = tl.arange(0, BLOCK_M)
    local_group = rows // M
    group = group0 + local_group
    row_valid = (local_group < GPT) & (group < groups)
    flat_row = group * M + (rows - local_group * M)
    cols = tl.arange(0, WIDTH)

    acc = tl.zeros((BLOCK_M, WIDTH), tl.float32)
    for k0 in range(0, WIDTH, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x1_ptr + flat_row[:, None] * WIDTH + k[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)
        w = tl.load(w1_ptr + cols[None, :] * W1_STRIDE + (WIDTH + k)[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, w)
        if HAS_X2:
            x = tl.load(x2_ptr + flat_row[:, None] * WIDTH + k[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)
            w = tl.load(w1_ptr + cols[None, :] * W1_STRIDE + (2 * WIDTH + k)[:, None]).to(tl.bfloat16)
            acc += tl.dot(x, w)
    base = tl.load(base_ptr + group[:, None] * WIDTH + cols[None, :], mask=row_valid[:, None], other=0.0).to(tl.float32)
    pre = (acc + base).to(tl.bfloat16)
    activated = _gelu(pre.to(tl.float32)).to(tl.bfloat16)
    w2 = tl.load(w2_ptr + cols[None, :] * WIDTH + tl.arange(0, WIDTH)[:, None]).to(tl.bfloat16)
    projected = tl.dot(activated, w2)
    projected = (projected + tl.load(b2_ptr + cols).to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16)
    hidden = _gelu(projected.to(tl.float32)).to(tl.bfloat16)
    if SAVE:
        tl.store(pre_ptr + flat_row[:, None] * WIDTH + cols[None, :], pre, mask=row_valid[:, None])
        tl.store(projected_ptr + flat_row[:, None] * WIDTH + cols[None, :], projected, mask=row_valid[:, None])

    weight = tl.load(mask_ptr + flat_row, mask=row_valid, other=0.0).to(tl.float32)
    segment = tl.arange(0, GPT_PAD)
    selector = (local_group[None, :] == segment[:, None]) & row_valid[None, :]
    selector = tl.where(selector, weight[None, :], 0.0).to(tl.bfloat16)
    reduced = tl.dot(selector, hidden) / scale
    out_group = group0 + segment
    tl.store(out_ptr + out_group[:, None] * WIDTH + cols[None, :], reduced, mask=((segment < GPT) & (out_group < groups))[:, None])


def _fake(x1, x2, base, mask, w1, w2, b2, scale):
    return base.new_empty(base.shape[0], WIDTH, dtype=torch.float32)


def _fake_save(x1, x2, base, mask, w1, w2, b2, scale):
    return (
        base.new_empty(base.shape[0], WIDTH, dtype=torch.float32),
        x1.new_empty(x1.shape[0], WIDTH, dtype=torch.bfloat16),
        x1.new_empty(x1.shape[0], WIDTH, dtype=torch.bfloat16),
    )


def _launch_forward(x1, x2, base, mask, w1, w2, b2, scale, *, save):
    groups = base.shape[0]
    rows = x1.shape[0]
    atoms = rows // groups
    has_x2 = x2.numel() > 1
    out = torch.empty(groups, WIDTH, device=base.device, dtype=torch.float32)
    if save:
        pre = torch.empty(rows, WIDTH, device=base.device, dtype=torch.bfloat16)
        projected = torch.empty(rows, WIDTH, device=base.device, dtype=torch.bfloat16)
    else:
        pre = projected = x1.new_empty(1)
    gpt_pad = max(16, triton.next_power_of_2(max(1, 128 // atoms)))
    grid = lambda meta: (triton.cdiv(groups, meta["BLOCK_M"] // atoms),)  # noqa: E731
    _message_kernel[grid](
        x1,
        x2,
        base,
        mask,
        w1,
        w2,
        b2,
        out,
        pre,
        projected,
        groups,
        float(scale),
        shape_key=both_key(rows),
        M=atoms,
        HAS_X2=has_x2,
        W1_STRIDE=w1.shape[1],
        GPT_PAD=gpt_pad,
        SAVE=save,
    )
    return out, pre, projected


@opaque(fake=_fake, name="mpnn_ligand_message")
def _message_op(
    x1: torch.Tensor,
    x2: torch.Tensor,
    base: torch.Tensor,
    mask: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``reduced [G, 128]`` fp32. ``x1`` / ``x2`` ``[G * M, 128]`` (``x2`` a 1-element dummy when the first projection has one edge block),
    ``base`` ``[G, 128]``, ``mask`` ``[G * M]``, ``w1`` the packed first projection ``[128, 128 + 128 (* 2)]``, ``w2`` / ``b2`` the hidden projection."""
    return _launch_forward(x1, x2, base, mask, w1, w2, b2, scale, save=False)[0]


@opaque(fake=_fake_save, name="mpnn_ligand_message_save")
def _message_save_op(
    x1: torch.Tensor,
    x2: torch.Tensor,
    base: torch.Tensor,
    mask: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`_message_op` that also returns ``pre`` and ``projected`` (``[G * M, 128]`` bf16, the backward's saved activations)."""
    return _launch_forward(x1, x2, base, mask, w1, w2, b2, scale, save=True)


def ligand_message_reduce(
    x1: torch.Tensor,
    x2: torch.Tensor | None,
    base: torch.Tensor,
    mask: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Forward only. ``x1`` (and ``x2``) ``[G, M, 128]`` bf16, ``base`` ``[G, 128]``, ``mask`` ``[G, M]``; returns ``[G, 128]`` fp32."""
    groups, atoms = x1.shape[:2]
    if x2 is None:
        x2 = x1.new_empty(1)
    return _message_op(
        x1.reshape(groups * atoms, WIDTH).contiguous(),
        x2.reshape(-1, WIDTH).contiguous() if x2.numel() > 1 else x2,
        base.contiguous(),
        mask.reshape(-1).to(torch.float32).contiguous(),
        w1.contiguous(),
        w2.contiguous(),
        b2.contiguous(),
        scale,
    )


@triton.jit
def _gelu_grad(x):
    u = 0.7978845608 * (x + 0.044715 * x * x * x)
    t = _tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.7978845608 * (1.0 + 0.134145 * x * x)


# The backward is two kernels, because both weight-gradient accumulators ([128, 128] fp32 each) in one kernel spill (RTX 5090: 16.3 ms
# against 13.0 ms for the pair at 6e6 edge rows):
#   1. _message_bwd_kernel       forward recompute -> d_pre, the per-group dbase, dW2 / db2
#   2. _message_edge_bwd_kernel  d_pre -> the input gradient and the weight gradient of one edge block of the first projection
# Kernel 1 tiles the flat edge rows (group boundaries inside a tile): whole groups per tile pad 14 of 64 rows at M = 25. A program owns
# a contiguous run of whole groups, so a group cut by a tile boundary is finished by the same program (``carry``) without atomics.


@configured(
    "mpnn_ligand_message_bwd_triton",
    key=["shape_key", "M", "HAS_X2"],
    scratch=("dw2_ptr", "db2_ptr"),
    default=[
        dict(BLOCK_M=64, BLOCK_K=64, num_warps=8, num_stages=1),
        dict(BLOCK_M=32, BLOCK_K=64, num_warps=8, num_stages=1),
        dict(BLOCK_M=32, BLOCK_K=32, num_warps=4, num_stages=1),
    ],
)
@triton.jit
def _message_bwd_kernel(
    x1_ptr,
    x2_ptr,
    base_ptr,
    mask_ptr,
    w1_ptr,
    w2_ptr,
    b2_ptr,
    gout_ptr,
    dpre_ptr,
    dbase_ptr,
    dw2_ptr,
    db2_ptr,
    pre_ptr,
    projected_ptr,
    groups,
    groups_per_program,
    scale,
    shape_key,
    M: tl.constexpr,
    HAS_X2: tl.constexpr,
    W1_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAVED: tl.constexpr,  # ``pre`` / ``projected`` come from the forward (``mpnn_ligand_message_save``) instead of being recomputed
):
    """Recompute the forward (``pre``, ``activated``, ``projected``) of ``BLOCK_M`` edge rows, then the chain rule through the masked sum,
    GELU, hidden projection and GELU. Writes ``d_pre`` and ``dbase`` (its per-group sum); the hidden projection's weight / bias gradients are
    register accumulators (one partial per program)."""
    # segments a tile can touch, as a tensor-core-sized power of two
    SEGMENTS: tl.constexpr = (BLOCK_M - 1) // M + 2
    PAD: tl.constexpr = 16 if SEGMENTS <= 16 else (32 if SEGMENTS <= 32 else (64 if SEGMENTS <= 64 else (128 if SEGMENTS <= 128 else 256)))
    program = tl.program_id(0)
    first_group = program * groups_per_program
    end_group = tl.minimum(first_group + groups_per_program, groups)
    row_begin = first_group.to(tl.int64) * M
    row_end = end_group.to(tl.int64) * M
    cols = tl.arange(0, WIDTH)
    rows = tl.arange(0, BLOCK_M)
    segment = tl.arange(0, PAD)
    dw2 = tl.zeros((WIDTH, WIDTH), tl.float32)
    db2 = tl.zeros((WIDTH,), tl.float32)
    carry = tl.zeros((WIDTH,), tl.float32)
    for tile in range(0, tl.cdiv((end_group - first_group) * M, BLOCK_M)):
        row0 = row_begin + tile * BLOCK_M
        flat_row = row0 + rows
        row_valid = flat_row < row_end
        group = flat_row // M
        if SAVED:  # the forward kept ``pre`` and ``projected``: no recompute
            pre = tl.load(pre_ptr + flat_row[:, None] * WIDTH + cols[None, :], mask=row_valid[:, None], other=0.0)
            projected = tl.load(projected_ptr + flat_row[:, None] * WIDTH + cols[None, :], mask=row_valid[:, None], other=0.0)
            activated = _gelu(pre.to(tl.float32)).to(tl.bfloat16)
        else:
            acc = tl.zeros((BLOCK_M, WIDTH), tl.float32)
            for k0 in range(0, WIDTH, BLOCK_K):
                k = k0 + tl.arange(0, BLOCK_K)
                x = tl.load(x1_ptr + flat_row[:, None] * WIDTH + k[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)
                w = tl.load(w1_ptr + cols[None, :] * W1_STRIDE + (WIDTH + k)[:, None]).to(tl.bfloat16)
                acc += tl.dot(x, w)
                if HAS_X2:
                    x = tl.load(x2_ptr + flat_row[:, None] * WIDTH + k[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)
                    w = tl.load(w1_ptr + cols[None, :] * W1_STRIDE + (2 * WIDTH + k)[:, None]).to(tl.bfloat16)
                    acc += tl.dot(x, w)
            base = tl.load(base_ptr + group[:, None] * WIDTH + cols[None, :], mask=row_valid[:, None], other=0.0).to(tl.float32)
            pre = (acc + base).to(tl.bfloat16)
            activated = _gelu(pre.to(tl.float32)).to(tl.bfloat16)
            w2_in_out = tl.load(w2_ptr + cols[None, :] * WIDTH + tl.arange(0, WIDTH)[:, None]).to(tl.bfloat16)
            projected = tl.dot(activated, w2_in_out)
            projected = (projected + tl.load(b2_ptr + cols).to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16)

        weight = tl.load(mask_ptr + flat_row, mask=row_valid, other=0.0).to(tl.float32)
        gout = tl.load(gout_ptr + group[:, None] * WIDTH + cols[None, :], mask=row_valid[:, None], other=0.0)
        d_projected = (gout * (weight / scale)[:, None] * _gelu_grad(projected.to(tl.float32))).to(tl.bfloat16)
        db2 += tl.sum(d_projected.to(tl.float32), axis=0)
        dw2 += tl.dot(tl.trans(d_projected), activated)
        w2_out_in = tl.load(w2_ptr + cols[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]).to(tl.bfloat16)
        d_activated = tl.dot(d_projected, w2_out_in)
        d_pre = (d_activated * _gelu_grad(pre.to(tl.float32))).to(tl.bfloat16)
        tl.store(dpre_ptr + flat_row[:, None] * WIDTH + cols[None, :], d_pre, mask=row_valid[:, None])

        # per-group sums of d_pre: the groups that end in this tile are stored, the open one is carried to the next tile
        group0 = row0 // M
        selector = (((group - group0)[None, :] == segment[:, None]) & row_valid[None, :]).to(tl.bfloat16)
        sums = tl.dot(selector, d_pre)
        sums += tl.where(segment[:, None] == 0, carry[None, :], 0.0)
        out_group = group0 + segment
        row1 = tl.minimum(row0 + BLOCK_M, row_end)
        tl.store(dbase_ptr + out_group[:, None] * WIDTH + cols[None, :], sums, mask=((out_group + 1) * M <= row1)[:, None])
        carry = tl.sum(tl.where((segment == row1 // M - group0)[:, None], sums, 0.0), axis=0)
        carry = tl.where(row1 % M == 0, 0.0, carry)
    tl.store(dw2_ptr + program * WIDTH * WIDTH + cols[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :], dw2)
    tl.store(db2_ptr + program * WIDTH + cols, db2)


@configured(
    "mpnn_ligand_message_edge_bwd_triton",
    key=["shape_key", "FP32_X"],  # x may be fp32 (the atom nodes); the dtype field of a key reads the same, so this keeps the two apart
    scratch=("dw1_ptr",),
    default=[
        dict(BLOCK_M=64, BLOCK_K=64, num_warps=8, num_stages=2),
        dict(BLOCK_M=64, BLOCK_K=32, num_warps=4, num_stages=2),
        dict(BLOCK_M=32, BLOCK_K=32, num_warps=4, num_stages=2),
    ],
)
@triton.jit
def _message_edge_bwd_kernel(
    dpre_ptr,
    x_ptr,
    w1_ptr,
    dx_ptr,
    dw1_ptr,
    n_rows,
    column,
    shape_key,
    W1_STRIDE: tl.constexpr,
    FP32_X: tl.constexpr,  # table key only
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One edge block of the first projection (its columns start at ``column`` of the packed weight): ``dx = d_pre @ W`` and the weight
    gradient ``d_pre^T x`` as a register accumulator (one partial per program)."""
    tiles = tl.cdiv(n_rows, BLOCK_M)
    cols = tl.arange(0, WIDTH)
    rows = tl.arange(0, BLOCK_M)
    dw1 = tl.zeros((WIDTH, WIDTH), tl.float32)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row = tile.to(tl.int64) * BLOCK_M + rows
        valid = row < n_rows
        d_pre = tl.load(dpre_ptr + row[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0)
        x = tl.load(x_ptr + row[:, None] * WIDTH + cols[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        dw1 += tl.dot(tl.trans(d_pre), x)
        for k0 in range(0, WIDTH, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            w = tl.load(w1_ptr + cols[:, None] * W1_STRIDE + (column + k)[None, :]).to(tl.bfloat16)
            tl.store(dx_ptr + row[:, None] * WIDTH + k[None, :], tl.dot(d_pre, w).to(tl.bfloat16), mask=valid[:, None])
    tl.store(dw1_ptr + tl.program_id(0) * WIDTH * WIDTH + cols[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :], dw1)


def ligand_message_reduce_saving(
    x1: torch.Tensor,
    x2: torch.Tensor | None,
    base: torch.Tensor,
    mask: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """:func:`ligand_message_reduce` that also returns ``(pre, projected)`` (``[G * M, 128]`` bf16) for ``ligand_message_backward(saved=)``,
    which then skips the forward recompute."""
    groups, atoms = x1.shape[:2]
    if x2 is None:
        x2 = x1.new_empty(1)
    reduced, pre, projected = _message_save_op(
        x1.reshape(groups * atoms, WIDTH).contiguous(),
        x2.reshape(-1, WIDTH).contiguous() if x2.numel() > 1 else x2,
        base.contiguous(),
        mask.reshape(-1).to(torch.float32).contiguous(),
        w1.contiguous(),
        w2.contiguous(),
        b2.contiguous(),
        scale,
    )
    return reduced, (pre, projected)


def _backward_fake(x1, x2, base, mask, w1, w2, b2, gout, pre, projected, scale):
    return (
        x1.new_empty(x1.shape, dtype=torch.bfloat16),
        x1.new_empty(x2.shape if x2.numel() > 1 else (1,), dtype=torch.bfloat16),
        base.new_empty(base.shape, dtype=torch.float32),
        base.new_empty(w1.shape, dtype=torch.float32),
        base.new_empty(WIDTH, WIDTH, dtype=torch.float32),
        base.new_empty(WIDTH, dtype=torch.float32),
    )


def _num_programs(device: torch.device) -> int:
    return 2 * torch.cuda.get_device_properties(device).multi_processor_count


@opaque(fake=_backward_fake, name="mpnn_ligand_message_bwd")
def _message_backward_op(
    x1: torch.Tensor,
    x2: torch.Tensor,
    base: torch.Tensor,
    mask: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    gout: torch.Tensor,
    pre: torch.Tensor,
    projected: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dx1, dx2 [G*M, 128] bf16, dbase [G, 128], dw1 (the shape of w1, node block zero), dw2 [128, 128], db2 [128])``, the last four fp32."""
    groups = base.shape[0]
    rows = x1.shape[0]
    atoms = rows // groups
    has_x2 = x2.numel() > 1
    device = x1.device
    dpre = torch.empty(rows, WIDTH, device=device, dtype=torch.bfloat16)
    dbase = torch.empty(groups, WIDTH, device=device, dtype=torch.float32)
    programs = _num_programs(device)
    dw2 = torch.zeros(programs, WIDTH, WIDTH, device=device, dtype=torch.float32)
    db2 = torch.zeros(programs, WIDTH, device=device, dtype=torch.float32)
    # whole groups per program; at least about one tile of rows each
    per_program = triton.cdiv(groups, min(programs, triton.cdiv(rows, 64)))
    _message_bwd_kernel[(triton.cdiv(groups, per_program),)](
        x1, x2, base, mask, w1, w2, b2, gout, dpre, dbase, dw2, db2, pre, projected, groups, per_program, float(scale),
        shape_key=both_key(rows), M=atoms, HAS_X2=has_x2, W1_STRIDE=w1.shape[1], SAVED=pre.numel() > 1,
    )
    dw1 = torch.zeros_like(w1, dtype=torch.float32)
    inputs = [x1, x2] if has_x2 else [x1]
    gradients = []
    for block, x in enumerate(inputs):
        column = (block + 1) * WIDTH
        dx = torch.empty(rows, WIDTH, device=device, dtype=torch.bfloat16)
        partial = torch.zeros(programs, WIDTH, WIDTH, device=device, dtype=torch.float32)
        grid = lambda meta: (min(programs, triton.cdiv(rows, meta["BLOCK_M"])),)  # noqa: E731
        _message_edge_bwd_kernel[grid](
            dpre, x, w1, dx, partial, rows, column, shape_key=both_key(rows), W1_STRIDE=w1.shape[1], FP32_X=x.dtype == torch.float32
        )
        dw1[:, column : column + WIDTH] = partial.sum(0)
        gradients.append(dx)
    dx2 = gradients[1] if has_x2 else torch.empty(1, device=device, dtype=torch.bfloat16)
    return gradients[0], dx2, dbase, dw1, dw2.sum(0), db2.sum(0)


def ligand_message_backward(
    x1: torch.Tensor,
    x2: torch.Tensor | None,
    base: torch.Tensor,
    mask: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    gout: torch.Tensor,
    scale: float,
    saved: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of :func:`ligand_message_reduce` for ``gout [G, 128]``: ``(dx1, dx2, dbase, dw1, dw2, db2)`` (``dw1`` holds the edge blocks'
    gradients; the node-side block's is the caller's, it enters through ``base``), shaped like the inputs, fp32 for the parameters."""
    groups, atoms = x1.shape[:2]
    has_x2 = x2 is not None
    x1f = x1.reshape(groups * atoms, WIDTH).contiguous()
    x2f = x2.reshape(-1, WIDTH).contiguous() if has_x2 else x1.new_empty(1)
    dx1, dx2, dbase, dw1, dw2, db2 = _message_backward_op(
        x1f, x2f, base.contiguous(), mask.reshape(-1).to(torch.float32).contiguous(), w1.contiguous(), w2.contiguous(), b2.contiguous(),
        gout.to(torch.float32).contiguous(), *(saved if saved is not None else (x1.new_empty(1), x1.new_empty(1))), scale,
    )
    return (
        dx1.reshape(x1.shape).to(x1.dtype),
        dx2.reshape(x2.shape).to(x2.dtype) if has_x2 else None,
        dbase.to(base.dtype),
        dw1,
        dw2,
        db2,
    )


__all__ = ["ligand_message_reduce", "ligand_message_reduce_saving", "ligand_message_backward"]
