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
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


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
    groups,
    scale,
    shape_key,
    M: tl.constexpr,
    HAS_X2: tl.constexpr,
    W1_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GPT_PAD: tl.constexpr,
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

    weight = tl.load(mask_ptr + flat_row, mask=row_valid, other=0.0).to(tl.float32)
    segment = tl.arange(0, GPT_PAD)
    selector = (local_group[None, :] == segment[:, None]) & row_valid[None, :]
    selector = tl.where(selector, weight[None, :], 0.0).to(tl.bfloat16)
    reduced = tl.dot(selector, hidden) / scale
    out_group = group0 + segment
    tl.store(out_ptr + out_group[:, None] * WIDTH + cols[None, :], reduced, mask=((segment < GPT) & (out_group < groups))[:, None])


def _fake(x1, x2, base, mask, w1, w2, b2, scale):
    return base.new_empty(base.shape[0], WIDTH, dtype=torch.float32)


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
    groups = base.shape[0]
    rows = x1.shape[0]
    atoms = rows // groups
    has_x2 = x2.numel() > 1
    out = torch.empty(groups, WIDTH, device=base.device, dtype=torch.float32)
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
        groups,
        float(scale),
        shape_key=both_key(rows),
        M=atoms,
        HAS_X2=has_x2,
        W1_STRIDE=w1.shape[1],
        GPT_PAD=gpt_pad,
    )
    return out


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
    return 0.5 * (1.0 + tl.erf(x * 0.7071067811865476)) + x * tl.exp(-0.5 * x * x) * 0.3989422804014327


@configured(
    "mpnn_ligand_message_bwd_triton",
    key=["shape_key", "M", "HAS_X2"],
    scratch=("dw2_ptr", "db2_ptr"),
    default=[
        dict(BLOCK_M=64, BLOCK_K=32, num_warps=8, num_stages=1),
        dict(BLOCK_M=32, BLOCK_K=32, num_warps=4, num_stages=1),
        dict(BLOCK_M=64, BLOCK_K=32, num_warps=4, num_stages=1),
        dict(BLOCK_M=128, BLOCK_K=32, num_warps=8, num_stages=1),
    ],
    prune=lambda configs, nargs, **meta: [c for c in configs if c.kwargs["BLOCK_M"] >= int(meta["M"])],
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
    dx1_ptr,
    dx2_ptr,
    dbase_ptr,
    dw2_ptr,
    db2_ptr,
    groups,
    scale,
    shape_key,
    M: tl.constexpr,
    HAS_X2: tl.constexpr,
    W1_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GPT_PAD: tl.constexpr,
):
    """A persistent program walks tiles of ``GPT`` whole groups: recompute the forward (``pre``, ``activated``, ``projected``), then the
    chain rule through the masked sum, GELU, hidden projection, GELU and first projection. It writes ``dpre`` (the weight gradient of the
    first projection is a GEMM beside it), the input gradients ``dx1`` / ``dx2``, the per-group ``dbase`` and keeps the hidden
    projection's weight / bias gradients as register accumulators (one partial per program)."""
    GPT: tl.constexpr = BLOCK_M // M
    tiles = tl.cdiv(groups, GPT)
    cols = tl.arange(0, WIDTH)
    rows = tl.arange(0, BLOCK_M)
    local_group = rows // M
    segment = tl.arange(0, GPT_PAD)
    dw2 = tl.zeros((WIDTH, WIDTH), tl.float32)
    db2 = tl.zeros((WIDTH,), tl.float32)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        group0 = tile.to(tl.int64) * GPT
        group = group0 + local_group
        row_valid = (local_group < GPT) & (group < groups)
        flat_row = group * M + (rows - local_group * M)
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

        offsets = flat_row[:, None] * WIDTH + cols[None, :]
        tl.store(dpre_ptr + offsets, d_pre, mask=row_valid[:, None])
        for k0 in range(0, WIDTH, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            w = tl.load(w1_ptr + cols[:, None] * W1_STRIDE + (WIDTH + k)[None, :]).to(tl.bfloat16)
            tl.store(dx1_ptr + flat_row[:, None] * WIDTH + k[None, :], tl.dot(d_pre, w).to(tl.bfloat16), mask=row_valid[:, None])
            if HAS_X2:
                w = tl.load(w1_ptr + cols[:, None] * W1_STRIDE + (2 * WIDTH + k)[None, :]).to(tl.bfloat16)
                tl.store(dx2_ptr + flat_row[:, None] * WIDTH + k[None, :], tl.dot(d_pre, w).to(tl.bfloat16), mask=row_valid[:, None])
        selector = ((local_group[None, :] == segment[:, None]) & row_valid[None, :]).to(tl.bfloat16)
        d_base = tl.dot(selector, d_pre)
        out_group = group0 + segment
        tl.store(dbase_ptr + out_group[:, None] * WIDTH + cols[None, :], d_base, mask=((segment < GPT) & (out_group < groups))[:, None])
    program = tl.program_id(0)
    tl.store(dw2_ptr + program * WIDTH * WIDTH + cols[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :], dw2)
    tl.store(db2_ptr + program * WIDTH + cols, db2)


def _backward_fake(x1, x2, base, mask, w1, w2, b2, gout, scale):
    return (
        x1.new_empty(x1.shape, dtype=torch.bfloat16),
        x1.new_empty(x1.shape, dtype=torch.bfloat16),
        x1.new_empty(x2.shape if x2.numel() > 1 else (1,), dtype=torch.bfloat16),
        base.new_empty(base.shape, dtype=torch.float32),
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
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dpre [G*M, 128], dx1, dx2, dbase [G, 128] fp32, dw2 [128, 128] fp32, db2 [128] fp32)``; ``dpre`` / ``dx1`` / ``dx2`` bf16."""
    groups = base.shape[0]
    rows = x1.shape[0]
    atoms = rows // groups
    has_x2 = x2.numel() > 1
    device = x1.device
    dpre = torch.empty(rows, WIDTH, device=device, dtype=torch.bfloat16)
    dx1 = torch.empty(rows, WIDTH, device=device, dtype=torch.bfloat16)
    dx2 = torch.empty(rows if has_x2 else 1, *((WIDTH,) if has_x2 else ()), device=device, dtype=torch.bfloat16)
    dbase = torch.empty(groups, WIDTH, device=device, dtype=torch.float32)
    programs = _num_programs(device)
    dw2 = torch.zeros(programs, WIDTH, WIDTH, device=device, dtype=torch.float32)
    db2 = torch.zeros(programs, WIDTH, device=device, dtype=torch.float32)
    gpt_pad = max(16, triton.next_power_of_2(max(1, 128 // atoms)))
    grid = lambda meta: (min(programs, triton.cdiv(groups, meta["BLOCK_M"] // atoms)),)  # noqa: E731
    _message_bwd_kernel[grid](
        x1, x2, base, mask, w1, w2, b2, gout, dpre, dx1, dx2, dbase, dw2, db2, groups, float(scale),
        shape_key=both_key(rows), M=atoms, HAS_X2=has_x2, W1_STRIDE=w1.shape[1], GPT_PAD=gpt_pad,
    )
    return dpre, dx1, dx2, dbase, dw2.sum(0), db2.sum(0)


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
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of :func:`ligand_message_reduce` for ``gout [G, 128]``: ``(dx1, dx2, dbase, dw1, dw2, db2)`` (``dw1`` holds the edge blocks'
    gradients; the node-side block's is the caller's, it enters through ``base``), shaped like the inputs, fp32 for the parameters."""
    groups, atoms = x1.shape[:2]
    has_x2 = x2 is not None
    x1f = x1.reshape(groups * atoms, WIDTH).contiguous()
    x2f = x2.reshape(-1, WIDTH).contiguous() if has_x2 else x1.new_empty(1)
    dpre, dx1, dx2, dbase, dw2, db2 = _message_backward_op(
        x1f, x2f, base.contiguous(), mask.reshape(-1).to(torch.float32).contiguous(), w1.contiguous(), w2.contiguous(), b2.contiguous(),
        gout.to(torch.float32).contiguous(), scale,
    )
    dw1 = torch.zeros_like(w1, dtype=torch.float32)
    dw1[:, WIDTH : 2 * WIDTH] = (dpre.t() @ x1f.to(torch.bfloat16)).float()
    if has_x2:
        dw1[:, 2 * WIDTH : 3 * WIDTH] = (dpre.t() @ x2f.to(torch.bfloat16)).float()
    return (
        dx1.reshape(x1.shape).to(x1.dtype),
        dx2.reshape(x2.shape).to(x2.dtype) if has_x2 else None,
        dbase.to(base.dtype),
        dw1,
        dw2,
        db2,
    )


__all__ = ["ligand_message_reduce", "ligand_message_backward"]
