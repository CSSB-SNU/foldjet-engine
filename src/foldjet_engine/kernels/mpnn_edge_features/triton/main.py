"""Fused edge features of ProteinMPNN: from the neighbour indices to the LayerNorm-ed, masked edge feature in one kernel.

The PyTorch statement writes, per edge ``(b, l, k)``, 25 atom-pair distances, a 16-centre radial basis of each (400 channels, each of
``neg / pow / exp / scale`` a full pass over a ``[B, L, K, 400]`` fp32 tensor), a cat with the 16-channel relative-position
embedding, the 416 -> 128 projection, the LayerNorm and the edge-mask zeroing. Here one program owns a tile of edges and keeps all of it
in registers: for each group of ``GROUP`` atom pairs it builds the ``[BLOCK_M, 16 * GROUP]`` radial-basis tile (fp32), casts it to the
projection's operand dtype and ``tl.dot``s it against the matching rows of the (packed, transposed) weight; the relative-position part is
one row of ``T = (embedding + bias) @ W[:, :16].T`` (66 x 128, a small fp32 matmul) gathered by the edge's bucket; then the LayerNorm
epilogue and the mask.

Numerics (the contract against the PyTorch backend): the distances and the RBF are fp32, the projection operands bf16 (under bf16
autocast or a bf16 weight; fp32 with ``ieee`` dots otherwise) with an fp32 accumulation, the projection output is rounded to the operand
dtype (the PyTorch Linear's output) before the fp32 LayerNorm, the result is returned in the operand dtype (the next consumer casts to
bf16 under autocast anyway). The PyTorch statement adds two bf16-rounded projections in training; here the sum is accumulated in fp32
and rounded once, which is the more accurate one.

Backward (the coordinate gradient, when asked for, is ``coordinates.py``). The forward keeps its rounded projection output ``y`` (``[rows, 128]``,
the size of the result; nothing of the ``[B, L, K, 416]`` input is stored). ``_bwd_dy_kernel`` runs the LayerNorm backward on it and
writes ``dy`` plus per-program partials of the table gradient, ``dgamma`` and ``dbeta``; ``_bwd_dw_kernel`` recomputes the RBF per pair
group and accumulates ``rbf^T @ dy`` per persistent program (one partial per program, summed in program order: reproducible). The
embedding, bias and position-weight gradients are two small fp32 matmuls of the table gradient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key
from foldjet_engine.kernels.mpnn_edge_features.triton.coordinates import coordinate_grad_op

NUM_PAIRS = tl.constexpr(25)
WIDTH = 128
RBF = 16
BUCKETS = 66
#: Rows of the packed weight: 32 pair slots of 16 channels (the largest GROUP is 8; slots past 25 are zero).
_WT_ROWS = 32 * RBF
_MAX_PROGRAMS = 256
_MAX_PROGRAMS_DW = 128
_T = torch.Tensor


@triton.jit
def _preactivation(
    atoms_ptr,
    idx_ptr,
    res_ptr,
    chain_ptr,
    mask_ptr,
    pair_a_ptr,
    pair_b_ptr,
    wt_ptr,
    table_ptr,
    row,
    in_range,
    L,
    K,
    N: tl.constexpr,
    GROUP: tl.constexpr,
    LOWP: tl.constexpr,
):
    """The ``[BLOCK_M, N]`` fp32 projection output of the edges ``row`` (int64 vector), its bucket and its validity.

    Padded rows (``in_range`` false) read index 0 / residue 0 and are masked by the caller.
    """
    bl = row // K
    batch = bl // L
    nbr = tl.load(idx_ptr + row, mask=in_range, other=0).to(tl.int64)
    tgt = batch * L + nbr
    src_base = (bl * 15).to(tl.int32)
    tgt_base = (tgt * 15).to(tl.int32)

    res_s = tl.load(res_ptr + bl, mask=in_range, other=0).to(tl.int64)
    res_t = tl.load(res_ptr + tgt, mask=in_range, other=0).to(tl.int64)
    same = tl.load(chain_ptr + bl, mask=in_range, other=0) == tl.load(chain_ptr + tgt, mask=in_range, other=0)
    offset = tl.minimum(tl.maximum(res_s - res_t + 32, 0), 64)
    bucket = tl.where(same, offset, 65).to(tl.int32)
    valid = in_range & (tl.load(mask_ptr + row, mask=in_range, other=0.0) != 0.0)

    cols = tl.arange(0, 16 * GROUP)
    slot = cols // 16
    centre = 2.0 + (cols % 16).to(tl.float32) * (20.0 / 15.0)
    n = tl.arange(0, N)
    accumulator = tl.zeros((row.shape[0], N), tl.float32)
    for group in range(0, (NUM_PAIRS + GROUP - 1) // GROUP):
        distance = tl.zeros((row.shape[0], 16 * GROUP), tl.float32)
        for i in tl.static_range(GROUP):
            pair = tl.minimum(group * GROUP + i, NUM_PAIRS - 1)
            a = tl.load(pair_a_ptr + pair).to(tl.int32)
            b = tl.load(pair_b_ptr + pair).to(tl.int32)
            squared = tl.zeros((row.shape[0],), tl.float32)
            for t in tl.static_range(3):
                delta = tl.load(atoms_ptr + src_base + a * 3 + t, mask=in_range, other=0.0).to(tl.float32) - tl.load(
                    atoms_ptr + tgt_base + b * 3 + t, mask=in_range, other=0.0
                ).to(tl.float32)
                squared += delta * delta
            distance = tl.where(slot[None, :] == i, tl.sqrt_rn(squared)[:, None], distance)
        z = (distance - centre[None, :]) * 0.960897927  # (16 / 20) * sqrt(log2 e): exp(-z^2) = exp2(-z_scaled^2)
        basis = tl.exp2(-(z * z))
        weight = tl.load(wt_ptr + (group * GROUP * 16 + cols)[:, None] * N + n[None, :])
        if LOWP:
            high = basis.to(tl.bfloat16)
            accumulator = tl.dot(high, weight, accumulator)
        else:
            accumulator = tl.dot(basis, weight, accumulator, input_precision="ieee")
    accumulator += tl.load(table_ptr + bucket[:, None] * N + n[None, :])
    return accumulator, bucket, valid


def _fwd_shape_key(rows: int) -> int:
    return both_key(rows, N=WIDTH)


@configured(
    "mpnn_edge_features_fwd_triton",
    key=["shape_key", "SAVE"],
    default=dict(BLOCK_M=32, GROUP=1, num_warps=4, num_stages=1),
)
@triton.jit
def _fwd_kernel(
    atoms_ptr,
    idx_ptr,
    res_ptr,
    chain_ptr,
    mask_ptr,
    pair_a_ptr,
    pair_b_ptr,
    wt_ptr,
    table_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    saved_ptr,
    rows,
    L,
    K,
    eps,
    shape_key,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP: tl.constexpr,
    LOWP: tl.constexpr,
    SAVE: tl.constexpr,
):
    # 64-bit addressing: the tile's first edge is an int64 scalar; in-tile offsets stay int32.
    first = tl.program_id(0).to(tl.int64) * BLOCK_M
    row = first + tl.arange(0, BLOCK_M)
    in_range = row < rows
    y, bucket, valid = _preactivation(
        atoms_ptr, idx_ptr, res_ptr, chain_ptr, mask_ptr, pair_a_ptr, pair_b_ptr, wt_ptr, table_ptr, row, in_range, L, K, N, GROUP, LOWP
    )
    n = tl.arange(0, N)
    # the projection output in the operand dtype: what the backward reads, and what the LayerNorm normalises in both passes
    if LOWP:
        rounded = y.to(tl.bfloat16)
        if SAVE:
            tl.store(saved_ptr + row[:, None] * N + n[None, :], rounded, mask=in_range[:, None])
        y = rounded.to(tl.float32)
    else:
        if SAVE:
            tl.store(saved_ptr + row[:, None] * N + n[None, :], y, mask=in_range[:, None])
    mean = tl.sum(y, axis=1) / N
    centred = y - mean[:, None]
    rstd = 1.0 / tl.sqrt_rn(tl.sum(centred * centred, axis=1) / N + eps)
    gamma = tl.load(gamma_ptr + n).to(tl.float32)
    beta = tl.load(beta_ptr + n).to(tl.float32)
    result = centred * rstd[:, None] * gamma[None, :] + beta[None, :]
    result = tl.where(valid[:, None], result, 0.0)
    if LOWP:
        tl.store(out_ptr + row[:, None] * N + n[None, :], result.to(tl.bfloat16), mask=in_range[:, None])
    else:
        tl.store(out_ptr + row[:, None] * N + n[None, :], result, mask=in_range[:, None])


@configured(
    "mpnn_edge_features_bwd_dy_triton",
    key=["shape_key"],
    default=dict(BLOCK_M=64, PROGRAMS=170, num_warps=4, num_stages=1),
    scratch=("partial_ptr",),
)
@triton.jit
def _bwd_dy_kernel(
    dout_ptr,
    saved_ptr,
    idx_ptr,
    res_ptr,
    chain_ptr,
    mask_ptr,
    gamma_ptr,
    dy_ptr,
    partial_ptr,
    rows,
    L,
    K,
    eps,
    shape_key,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PROGRAMS: tl.constexpr,
    LOWP: tl.constexpr,
):
    """The LayerNorm backward of the saved projection output: ``dy`` plus one partial ``[130, N]`` per persistent program (rows
    0..65 the relative-position table gradient, 128 ``dgamma``, 129 ``dbeta``)."""
    n = tl.arange(0, N)
    gamma = tl.load(gamma_ptr + n).to(tl.float32)
    dgamma = tl.zeros((N,), tl.float32)
    dbeta = tl.zeros((N,), tl.float32)
    buckets = tl.arange(0, 128)
    dtable = tl.zeros((128, N), tl.float32)
    local = tl.arange(0, BLOCK_M)
    tiles = tl.cdiv(rows, BLOCK_M)
    for tile in range(tl.program_id(0), tiles, PROGRAMS):
        row = tile.to(tl.int64) * BLOCK_M + local
        in_range = row < rows
        bl = row // K
        tgt = (bl // L) * L + tl.load(idx_ptr + row, mask=in_range, other=0).to(tl.int64)
        res_s = tl.load(res_ptr + bl, mask=in_range, other=0).to(tl.int64)
        res_t = tl.load(res_ptr + tgt, mask=in_range, other=0).to(tl.int64)
        same = tl.load(chain_ptr + bl, mask=in_range, other=0) == tl.load(chain_ptr + tgt, mask=in_range, other=0)
        offset = tl.minimum(tl.maximum(res_s - res_t + 32, 0), 64)
        bucket = tl.where(same, offset, 65).to(tl.int32)
        valid = in_range & (tl.load(mask_ptr + row, mask=in_range, other=0.0) != 0.0)

        y = tl.load(saved_ptr + row[:, None] * N + n[None, :], mask=in_range[:, None], other=0.0).to(tl.float32)
        mean = tl.sum(y, axis=1) / N
        centred = y - mean[:, None]
        rstd = 1.0 / tl.sqrt_rn(tl.sum(centred * centred, axis=1) / N + eps)
        xhat = centred * rstd[:, None]
        grad = tl.load(dout_ptr + row[:, None] * N + n[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        dgamma += tl.sum(grad * xhat, axis=0)
        dbeta += tl.sum(grad, axis=0)
        dxhat = grad * gamma[None, :]
        c1 = tl.sum(dxhat, axis=1) / N
        c2 = tl.sum(dxhat * xhat, axis=1) / N
        dy = rstd[:, None] * (dxhat - c1[:, None] - xhat * c2[:, None])
        # d table: the rows of dy summed by relative-position bucket, as a one-hot matmul (exact 0/1 operand) over the fp32 dy
        # (bf16 operands: the bf16 high part and the bf16 remainder, so the sum keeps ~16 mantissa bits)
        onehot = tl.where(bucket[None, :] == buckets[:, None], 1.0, 0.0)
        if LOWP:
            dy_high = dy.to(tl.bfloat16)
            dy_low = (dy - dy_high.to(tl.float32)).to(tl.bfloat16)
            onehot = onehot.to(tl.bfloat16)
            dtable = tl.dot(onehot, dy_high, dtable)
            dtable = tl.dot(onehot, dy_low, dtable)
            tl.store(dy_ptr + row[:, None] * N + n[None, :], dy_high, mask=in_range[:, None])
        else:
            dtable = tl.dot(onehot, dy, dtable, input_precision="ieee")
            tl.store(dy_ptr + row[:, None] * N + n[None, :], dy, mask=in_range[:, None])
    base = partial_ptr + tl.program_id(0).to(tl.int64) * (130 * N)
    tl.store(base + buckets[:, None] * N + n[None, :], dtable)
    tl.store(base + 128 * N + n, dgamma)
    tl.store(base + 129 * N + n, dbeta)


@configured(
    "mpnn_edge_features_bwd_dw_triton",
    key=["shape_key"],
    default=dict(BLOCK_M=64, GROUP=2, PROGRAMS=128, num_warps=4, num_stages=2),
    scratch=("partial_ptr",),
)
@triton.jit
def _bwd_dw_kernel(
    dy_ptr,
    atoms_ptr,
    idx_ptr,
    pair_a_ptr,
    pair_b_ptr,
    partial_ptr,
    rows,
    L,
    K,
    shape_key,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP: tl.constexpr,
    PROGRAMS: tl.constexpr,
    LOWP: tl.constexpr,
):
    groups: tl.constexpr = (NUM_PAIRS + GROUP - 1) // GROUP
    program = tl.program_id(0)
    group = program % groups
    chunk = program // groups
    cols = tl.arange(0, 16 * GROUP)
    slot = cols // 16
    centre = 2.0 + (cols % 16).to(tl.float32) * (20.0 / 15.0)
    n = tl.arange(0, N)
    local = tl.arange(0, BLOCK_M)
    accumulator = tl.zeros((16 * GROUP, N), tl.float32)
    for tile in range(chunk, tl.cdiv(rows, BLOCK_M), PROGRAMS):
        row = tile.to(tl.int64) * BLOCK_M + local
        in_range = row < rows
        bl = row // K
        tgt = (bl // L) * L + tl.load(idx_ptr + row, mask=in_range, other=0).to(tl.int64)
        src_base = (bl * 15).to(tl.int32)
        tgt_base = (tgt * 15).to(tl.int32)
        distance = tl.zeros((BLOCK_M, 16 * GROUP), tl.float32)
        for i in tl.static_range(GROUP):
            pair = tl.minimum(group * GROUP + i, NUM_PAIRS - 1)
            a = tl.load(pair_a_ptr + pair).to(tl.int32)
            b = tl.load(pair_b_ptr + pair).to(tl.int32)
            squared = tl.zeros((BLOCK_M,), tl.float32)
            for t in tl.static_range(3):
                delta = tl.load(atoms_ptr + src_base + a * 3 + t, mask=in_range, other=0.0).to(tl.float32) - tl.load(
                    atoms_ptr + tgt_base + b * 3 + t, mask=in_range, other=0.0
                ).to(tl.float32)
                squared += delta * delta
            distance = tl.where(slot[None, :] == i, tl.sqrt_rn(squared)[:, None], distance)
        z = (distance - centre[None, :]) * 0.960897927  # (16 / 20) * sqrt(log2 e): exp(-z^2) = exp2(-z_scaled^2)
        basis = tl.exp2(-(z * z))
        dy = tl.load(dy_ptr + row[:, None] * N + n[None, :], mask=in_range[:, None], other=0.0)
        if LOWP:
            accumulator = tl.dot(tl.trans(basis.to(tl.bfloat16)), dy, accumulator)
        else:
            accumulator = tl.dot(tl.trans(basis), dy, accumulator, input_precision="ieee")
    rows_out = group * GROUP * 16 + cols
    base = chunk.to(tl.int64) * (groups * GROUP * 16 * N)
    tl.store(partial_ptr + base + rows_out[:, None] * N + n[None, :], accumulator)


def _pack_weight(weight_radial: torch.Tensor, lowp: bool) -> torch.Tensor:
    """``[128, 400]`` -> ``[512, 128]`` (operand dtype, K-major, zero rows for the unused pair slots)."""
    transposed = weight_radial.t()
    return F.pad(transposed, (0, 0, 0, _WT_ROWS - transposed.shape[0])).to(torch.bfloat16 if lowp else torch.float32).contiguous()


def _fwd_fake(atoms: _T, idx: _T, res: _T, chain: _T, mask: _T, pair_a: _T, pair_b: _T, wt: _T, table: _T, gamma: _T, beta: _T, eps: float, lowp: bool, save: bool):
    dtype = torch.bfloat16 if lowp else torch.float32
    return (
        atoms.new_empty((*idx.shape, WIDTH), dtype=dtype),
        atoms.new_empty((idx.numel() if save else 0, WIDTH), dtype=dtype),
    )


@opaque(fake=_fwd_fake, name="mpnn_edge_features_forward_v2")
def _fwd_op(atoms: _T, idx: _T, res: _T, chain: _T, mask: _T, pair_a: _T, pair_b: _T, wt: _T, table: _T, gamma: _T, beta: _T, eps: float, lowp: bool, save: bool) -> tuple[_T, _T]:
    """``(edge features, projection output)``; the second is empty unless ``save``."""
    length = atoms.shape[1]
    neighbors = idx.shape[-1]
    rows = idx.numel()
    dtype = torch.bfloat16 if lowp else torch.float32
    out = torch.empty(*idx.shape, WIDTH, device=atoms.device, dtype=dtype)
    saved = torch.empty(rows if save else 0, WIDTH, device=atoms.device, dtype=dtype)
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)  # noqa: E731
    _fwd_kernel[grid](
        atoms, idx, res, chain, mask, pair_a, pair_b, wt, table, gamma, beta, out, saved, rows, length, neighbors, eps,
        shape_key=_fwd_shape_key(rows), N=WIDTH, LOWP=lowp, SAVE=save,
    )  # fmt: skip
    return out, saved


def _bwd_fake(dout: _T, saved: _T, atoms: _T, idx: _T, res: _T, chain: _T, mask: _T, pair_a: _T, pair_b: _T, gamma: _T, eps: float, lowp: bool):
    return (
        atoms.new_empty((25 * RBF, WIDTH), dtype=torch.float32),
        atoms.new_empty((130, WIDTH), dtype=torch.float32),
        atoms.new_empty((idx.numel(), WIDTH), dtype=torch.bfloat16 if lowp else torch.float32),
    )


@opaque(fake=_bwd_fake, name="mpnn_edge_features_backward_v3")
def _bwd_op(dout: _T, saved: _T, atoms: _T, idx: _T, res: _T, chain: _T, mask: _T, pair_a: _T, pair_b: _T, gamma: _T, eps: float, lowp: bool) -> tuple[_T, _T, _T]:
    """``(d weight_radial^T [400, 128], stats [130, 128], dy [rows, 128])``; the first two fp32, ``stats`` as in ``_bwd_dy_kernel``."""
    length = atoms.shape[1]
    neighbors = idx.shape[-1]
    rows = idx.numel()
    device = atoms.device
    dy = torch.empty(rows, WIDTH, device=device, dtype=torch.bfloat16 if lowp else torch.float32)
    partial_stats = torch.empty(_MAX_PROGRAMS, 130, WIDTH, device=device, dtype=torch.float32)
    launched: list[int] = []

    def grid_dy(meta):
        launched.append(meta["PROGRAMS"])
        return (meta["PROGRAMS"],)

    _bwd_dy_kernel[grid_dy](
        dout.contiguous(), saved, idx, res, chain, mask, gamma, dy, partial_stats, rows, length, neighbors, eps,
        shape_key=_fwd_shape_key(rows), N=WIDTH, LOWP=lowp,
    )  # fmt: skip

    partial = torch.empty(_MAX_PROGRAMS_DW, _WT_ROWS, WIDTH, device=device, dtype=torch.float32)
    launched_dw: list[tuple[int, int]] = []

    def grid_dw(meta):
        groups = (25 + meta["GROUP"] - 1) // meta["GROUP"]
        launched_dw.append((meta["PROGRAMS"], groups * meta["GROUP"] * RBF))
        return (meta["PROGRAMS"] * groups,)

    _bwd_dw_kernel[grid_dw](
        dy, atoms, idx, pair_a, pair_b, partial, rows, length, neighbors, shape_key=_fwd_shape_key(rows), N=WIDTH, LOWP=lowp,
    )  # fmt: skip
    programs_dw, slots = launched_dw[-1]
    # partial layout [chunk, slots, 128] with the chunk stride `slots * 128`: view the written prefix
    written = partial.view(-1)[: programs_dw * slots * WIDTH].view(programs_dw, slots, WIDTH)
    dwt = written.sum(dim=0)[: 25 * RBF].contiguous()
    return dwt, partial_stats[: launched[-1]].sum(dim=0), dy


class _EdgeFeatures(torch.autograd.Function):
    """The kernels plus the two small fp32 matmuls around them (autocast off): the relative-position table
    ``(embedding + bias) @ W[:, :16].T`` and its backward. One node, so the projection weight gets its gradient once, not as two
    zero-filled slice gradients added up."""

    @staticmethod
    def forward(ctx, atoms, idx, res, chain, mask, pair_a, pair_b, embedding, bias, weight, gamma, beta, eps, lowp, save):
        position_width = embedding.shape[1]
        with torch.autocast("cuda", enabled=False):
            summed = embedding.float() + bias.float()
            weight_position = weight[:, :position_width].float().contiguous()
            table = summed @ weight_position.t()
        wt = _pack_weight(weight[:, position_width:], lowp)
        gamma_f = gamma.detach().contiguous()
        beta_f = beta.detach().contiguous()
        out, saved = _fwd_op(atoms, idx, res, chain, mask, pair_a, pair_b, wt, table, gamma_f, beta_f, eps, lowp, save)
        if save:
            weight_radial = weight[:, position_width:] if ctx.needs_input_grad[0] else weight.new_empty(0)
            ctx.save_for_backward(saved, atoms, idx, res, chain, mask, pair_a, pair_b, summed, weight_position, gamma_f, weight_radial)
        ctx.eps, ctx.lowp = eps, lowp
        ctx.dtypes = (embedding.dtype, bias.dtype, weight.dtype, gamma.dtype, beta.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        saved, atoms, idx, res, chain, mask, pair_a, pair_b, summed, weight_position, gamma, weight_radial = ctx.saved_tensors
        dwt, stats, dy = _bwd_op(dout, saved, atoms, idx, res, chain, mask, pair_a, pair_b, gamma, ctx.eps, ctx.lowp)
        d_atoms = None
        if ctx.needs_input_grad[0]:
            d_atoms = coordinate_grad_op(dy, weight_radial, atoms, idx, pair_a, pair_b).to(atoms.dtype)
        embedding_dtype, bias_dtype, weight_dtype, gamma_dtype, beta_dtype = ctx.dtypes
        with torch.autocast("cuda", enabled=False):
            dtable = stats[:BUCKETS]
            d_summed = dtable @ weight_position
            d_position = dtable.t() @ summed
            d_weight = torch.cat((d_position, dwt.t()), dim=1)
        return (
            d_atoms, None, None, None, None, None, None,
            d_summed.to(embedding_dtype), d_summed.sum(0).to(bias_dtype), d_weight.to(weight_dtype),
            stats[128].to(gamma_dtype), stats[129].to(beta_dtype), None, None, None,
        )  # fmt: skip


def edge_features_op(
    atoms: torch.Tensor,
    neighbor_indices: torch.Tensor,
    residue_index: torch.Tensor,
    chain_index: torch.Tensor,
    edge_mask: torch.Tensor,
    pair_a: torch.Tensor,
    pair_b: torch.Tensor,
    embedding: torch.Tensor,
    bias: torch.Tensor,
    weight: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    lowp: bool,
) -> torch.Tensor:
    """``[B, L, K, 128]`` masked LayerNorm-ed edge features (bf16 when ``lowp``, else fp32).

    ``embedding`` ``[66, P]`` and ``bias`` ``[P]`` are the relative-position table, ``weight`` the whole ``[128, P + 400]``
    projection; gradients flow to those three, ``gamma``, ``beta`` and ``atoms``.
    """
    save = torch.is_grad_enabled() and any(t.requires_grad for t in (atoms, embedding, bias, weight, gamma, beta))
    return _EdgeFeatures.apply(
        atoms, neighbor_indices, residue_index, chain_index, edge_mask, pair_a, pair_b, embedding, bias, weight, gamma, beta, eps, lowp, save
    )


__all__ = ["edge_features_op"]
