"""The item-balanced cross entropy of ProteinMPNN (``modules.mpnn.loss.item_balanced_cross_entropy``) as Triton kernels.

``_loss_fwd_kernel`` (grid items x position tiles) takes the fp32 log-softmax of its positions, forms the smoothed token loss and the
supervision weight, and writes its partial ``(sum loss * w, sum w, positions with w > 0)``; ``_loss_finalize_kernel`` (one program)
turns the partials into the per-item losses and the five scalars. ``_loss_bwd_kernel`` recomputes the softmax:
``dlogits = coefficient[item] * w * (softmax - (1 - eps) onehot - eps / C)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._launch_config import configured
from foldjet_engine.kernels._shape_key import both_key


@triton.jit
def _token_terms(logits_ptr, target_ptr, mask_ptr, residue_ptr, position, in_range, classes, ignore, L,
                 CB: tl.constexpr, HAS_RESIDUE: tl.constexpr):  # fmt: skip
    """``(logits - max, sum exp, max, target, weight)`` of the positions ``position`` (flat (item, residue))."""
    item = position // L
    residue = position - item * L
    column = tl.arange(0, CB)
    present = column < classes
    offset = (item * classes)[:, None] * L + column[None, :] * L + residue[:, None]
    logits = tl.load(logits_ptr + offset, mask=in_range[:, None] & present[None, :], other=float("-inf")).to(tl.float32)
    logits = tl.where(in_range[:, None], logits, 0.0)
    largest = tl.max(logits, axis=1)
    shifted = logits - largest[:, None]
    total = tl.sum(tl.exp(shifted), axis=1)
    target = tl.load(target_ptr + position, mask=in_range, other=0)
    weight = tl.load(mask_ptr + position, mask=in_range, other=0).to(tl.float32)
    if HAS_RESIDUE:
        weight *= tl.load(residue_ptr + position, mask=in_range, other=0).to(tl.float32)
    weight = tl.where(in_range & (target != ignore), weight, 0.0)
    return shifted, total, largest, target, weight


@configured("mpnn_loss_fwd_triton", key=["shape_key", "HAS_RESIDUE"], default=dict(BLOCK_M=128, num_warps=4, num_stages=1))
@triton.jit
def _loss_fwd_kernel(
    logits_ptr,
    target_ptr,
    mask_ptr,
    residue_ptr,
    partial_ptr,
    classes,
    ignore,
    L,
    smoothing,
    shape_key,
    CB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_RESIDUE: tl.constexpr,
):
    item = tl.program_id(0)
    tile = tl.program_id(1)
    residue = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    in_range = residue < L
    position = item * L + residue
    shifted, total, largest, target, weight = _token_terms(
        logits_ptr, target_ptr, mask_ptr, residue_ptr, position, in_range, classes, ignore, L, CB, HAS_RESIDUE
    )
    column = tl.arange(0, CB)
    log_total = tl.log(total)
    log_probability = shifted - log_total[:, None]
    chosen = tl.sum(tl.where(column[None, :] == target[:, None], log_probability, 0.0), axis=1)
    mean = tl.sum(tl.where(column[None, :] < classes, log_probability, 0.0), axis=1) / classes
    loss = -((1.0 - smoothing) * chosen + smoothing * mean)
    counted = weight > 0.0
    tiles = tl.cdiv(L, BLOCK_M)
    base = partial_ptr + (item * tiles + tile) * 3
    tl.store(base, tl.sum(tl.where(weight != 0.0, loss * weight, 0.0), axis=0))
    tl.store(base + 1, tl.sum(weight, axis=0))
    tl.store(base + 2, tl.sum(counted.to(tl.float32), axis=0))


@configured("mpnn_loss_finalize_triton", key=["shape_key"], default=dict(BLOCK=64, num_warps=4, num_stages=1))
@triton.jit
def _loss_finalize_kernel(partial_ptr, out_ptr, items, tiles, shape_key, BLOCK: tl.constexpr):
    """``out``: ``[per-item loss (items), per-item weight (items), loss sum, active items, loss, supervised positions, weight]``."""
    lane = tl.arange(0, BLOCK)
    loss_sum = tl.sum(tl.zeros((BLOCK,), tl.float32), axis=0)
    active = tl.sum(tl.zeros((BLOCK,), tl.float32), axis=0)
    supervised = tl.sum(tl.zeros((BLOCK,), tl.float32), axis=0)
    weight_sum = tl.sum(tl.zeros((BLOCK,), tl.float32), axis=0)
    for item in range(0, items):
        numerator = tl.zeros((BLOCK,), tl.float32)
        denominator = tl.zeros((BLOCK,), tl.float32)
        counted = tl.zeros((BLOCK,), tl.float32)
        for start in range(0, tiles, BLOCK):
            tile = start + lane
            inside = tile < tiles
            base = partial_ptr + (item * tiles + tile) * 3
            numerator += tl.load(base, mask=inside, other=0.0)
            denominator += tl.load(base + 1, mask=inside, other=0.0)
            counted += tl.load(base + 2, mask=inside, other=0.0)
        top = tl.sum(numerator, axis=0)
        bottom = tl.sum(denominator, axis=0)
        per_item = tl.where(bottom > 0.0, top / tl.maximum(bottom, 1.0), 0.0)
        tl.store(out_ptr + item, per_item)
        tl.store(out_ptr + items + item, bottom)
        loss_sum += per_item
        active += tl.where(bottom > 0.0, 1.0, 0.0)
        supervised += tl.sum(counted, axis=0)
        weight_sum += bottom
    scalars = out_ptr + 2 * items
    tl.store(scalars, loss_sum)
    tl.store(scalars + 1, active)
    tl.store(scalars + 2, loss_sum / tl.maximum(active, 1.0))
    tl.store(scalars + 3, supervised)
    tl.store(scalars + 4, weight_sum)


@configured("mpnn_loss_bwd_triton", key=["shape_key", "HAS_RESIDUE"], default=dict(BLOCK_M=128, num_warps=4, num_stages=1))
@triton.jit
def _loss_bwd_kernel(
    logits_ptr,
    target_ptr,
    mask_ptr,
    residue_ptr,
    coefficient_ptr,
    grad_ptr,
    classes,
    ignore,
    L,
    smoothing,
    shape_key,
    CB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_RESIDUE: tl.constexpr,
):
    item = tl.program_id(0)
    residue = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    in_range = residue < L
    position = item * L + residue
    shifted, total, largest, target, weight = _token_terms(
        logits_ptr, target_ptr, mask_ptr, residue_ptr, position, in_range, classes, ignore, L, CB, HAS_RESIDUE
    )
    column = tl.arange(0, CB)
    present = column < classes
    probability = tl.exp(shifted) / total[:, None]
    wanted = tl.where(column[None, :] == target[:, None], 1.0 - smoothing, 0.0) + smoothing / classes
    scale = tl.load(coefficient_ptr + item) * weight
    grad = tl.where(scale[:, None] != 0.0, (probability - wanted) * scale[:, None], 0.0)
    offset = item * classes * L + column[None, :] * L + residue[:, None]
    tl.store(grad_ptr + offset, grad.to(grad_ptr.dtype.element_ty), mask=in_range[:, None] & present[None, :])


def _fwd_fake(logits, target, mask, residue_mask, ignore: int, smoothing: float) -> torch.Tensor:
    return logits.new_empty(2 * logits.shape[0] + 5, dtype=torch.float32)


@opaque(fake=_fwd_fake, name="mpnn_loss_forward")
def _fwd_op(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, residue_mask: torch.Tensor | None, ignore: int, smoothing: float
) -> torch.Tensor:
    items, classes, length = logits.shape
    columns = triton.next_power_of_2(classes)
    tiles = [0]
    partial = torch.empty((items * triton.cdiv(length, 32), 3), device=logits.device, dtype=torch.float32)

    def grid(meta):
        tiles[0] = triton.cdiv(length, meta["BLOCK_M"])
        return (items, tiles[0])

    residue = mask if residue_mask is None else residue_mask
    _loss_fwd_kernel[grid](
        logits, target, mask, residue, partial, classes, ignore, length, smoothing,
        both_key(items * length), CB=columns, HAS_RESIDUE=residue_mask is not None,
    )  # fmt: skip
    out = torch.empty(2 * items + 5, device=logits.device, dtype=torch.float32)
    _loss_finalize_kernel[(1,)](partial, out, items, tiles[0], both_key(items * length))
    return out


def _bwd_fake(logits, target, mask, residue_mask, coefficient, ignore: int, smoothing: float) -> torch.Tensor:
    return torch.empty_like(logits)


@opaque(fake=_bwd_fake, name="mpnn_loss_backward")
def _bwd_op(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    residue_mask: torch.Tensor | None,
    coefficient: torch.Tensor,
    ignore: int,
    smoothing: float,
) -> torch.Tensor:
    items, classes, length = logits.shape
    grad = torch.empty_like(logits)
    residue = mask if residue_mask is None else residue_mask
    _loss_bwd_kernel[lambda meta: (items, triton.cdiv(length, meta["BLOCK_M"]))](
        logits, target, mask, residue, coefficient, grad, classes, ignore, length, smoothing, both_key(items * length),
        CB=triton.next_power_of_2(classes), HAS_RESIDUE=residue_mask is not None,
    )  # fmt: skip
    return grad


class _ItemCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target, mask, residue_mask, ignore, smoothing):
        items = logits.shape[0]
        out = _fwd_op(logits, target, mask, residue_mask, ignore, smoothing)
        per_item, weight, loss_sum, active, loss, supervised, weight_sum = out.split((items, items, 1, 1, 1, 1, 1))
        ctx.save_for_backward(logits, target, mask, residue_mask, weight, active)
        ctx.ignore, ctx.smoothing = ignore, smoothing
        ctx.mark_non_differentiable(weight, active, supervised, weight_sum)
        return loss.view(()), loss_sum.view(()), per_item, weight, active.view(()), supervised.view(()), weight_sum.view(())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, grad_sum, grad_per_item, *_):
        logits, target, mask, residue_mask, weight, active = ctx.saved_tensors
        # every output is a function of the per-item losses; an item without supervision has no gradient (its weights are all zero)
        coefficient = (grad_per_item + grad_sum + grad_loss / active.clamp_min(1)) / weight.clamp_min(1)
        return _bwd_op(logits, target, mask, residue_mask, coefficient.contiguous(), ctx.ignore, ctx.smoothing), None, None, None, None, None


def item_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    residue_mask: torch.Tensor | None,
    ignore_index: int,
    label_smoothing: float,
) -> tuple[torch.Tensor, ...]:
    """``(loss, item_loss_sum, per_item_loss, per_item_weight, active_items, supervised_positions, weight)`` in fp32 for fp32 / bf16
    ``logits`` ``[B, C, L]`` (C <= 128), int64 ``target`` and ``[B, L]`` masks, all contiguous; gradient to ``logits`` only."""
    return _ItemCrossEntropy.apply(logits, target, mask, residue_mask, int(ignore_index), float(label_smoothing))


__all__ = ["item_cross_entropy"]
