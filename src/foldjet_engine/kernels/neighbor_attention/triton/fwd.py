"""One program per atom: gather its K neighbours' keys / values / pair features and finish the attention in registers.

    logits[j, h] = q[h] . k[nbr_j, h] / sqrt(dh) + W_bias[h] . pair[j]        a = softmax over the valid j
    o[h, d]      = sum_j a[j, h] v[nbr_j, h, d]
    op[h, c]     = sum_j a[j, h] (W_value pair[j])[h, c]

Nothing of size atoms x K x channels is written to memory; the torch path materialises the gathered k and v, the pair values, the
logits and the weights. Operands are bf16 with fp32 accumulation, the pair bias is added and the softmax taken in fp32. An atom
without a valid neighbour gets zeros."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(
    q_ptr, k_ptr, v_ptr, nbr_ptr, valid_ptr, pair_ptr, wb_ptr, wv_ptr, o_ptr, op_ptr,
    atoms, scale,
    K: tl.constexpr, H: tl.constexpr, HD: tl.constexpr, DP: tl.constexpr, PV: tl.constexpr,
    BK: tl.constexpr, BH: tl.constexpr,
):
    atom = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BK)
    heads = tl.arange(0, BH)
    cols = tl.arange(0, HD)
    dp = tl.arange(0, DP)
    pv = tl.arange(0, PV)

    in_k = j < K
    nbr = tl.load(nbr_ptr + atom * K + j, mask=in_k, other=0).to(tl.int64)
    valid = tl.load(valid_ptr + atom * K + j, mask=in_k, other=0) != 0
    rows = nbr[:, None] * HD + cols[None, :]

    pair = tl.load(pair_ptr + (atom * K + j)[:, None] * DP + dp[None, :], mask=in_k[:, None], other=0.0).to(tl.bfloat16)

    # logits: q.k per head as one GEMM against q laid out block-diagonally
    q = tl.load(q_ptr + atom * HD + cols).to(tl.bfloat16)
    head_of = cols // (HD // H)
    zero = tl.zeros((HD, BH), tl.bfloat16)
    q_blocks = tl.where(head_of[:, None] == heads[None, :], q[:, None], zero)
    key = tl.load(k_ptr + rows, mask=in_k[:, None], other=0.0).to(tl.bfloat16)
    logits = tl.dot(key, q_blocks) * scale
    w_bias = tl.load(wb_ptr + heads[None, :] * DP + dp[:, None], mask=heads[None, :] < H, other=0.0).to(tl.bfloat16)
    logits += tl.dot(pair, w_bias)

    ok = valid[:, None] & (heads[None, :] < H)
    logits = tl.where(ok, logits, -3.0e38)
    top = tl.max(logits, axis=0)
    weight = tl.where(ok, tl.exp(logits - top[None, :]), 0.0)
    total = tl.sum(weight, axis=0)
    a = (weight / tl.where(total > 0, total, 1.0)[None, :]).to(tl.bfloat16)
    a_t = tl.trans(a)  # [BH, BK]

    value = tl.load(v_ptr + rows, mask=in_k[:, None], other=0.0).to(tl.bfloat16)
    o_all = tl.dot(a_t, value)  # [BH, HD]: head h of the weights against every head's columns; keep its own
    o = tl.sum(tl.where(heads[:, None] == head_of[None, :], o_all, 0.0), axis=0)
    tl.store(o_ptr + atom * HD + cols, o.to(o_ptr.dtype.element_ty))

    w_value = tl.load(wv_ptr + pv[None, :] * DP + dp[:, None]).to(tl.bfloat16)
    pair_value = tl.dot(pair, w_value).to(tl.bfloat16)  # [BK, PV]
    op_all = tl.dot(a_t, pair_value)  # [BH, PV]
    op = tl.sum(tl.where(heads[:, None] == (pv // (PV // H))[None, :], op_all, 0.0), axis=0)
    tl.store(op_ptr + atom * PV + pv, op.to(op_ptr.dtype.element_ty))


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@torch.compiler.disable  # compiled by inductor the same kernel ran 4x slower (5.1 against 1.3 ms per block on RTX A6000)
def neighbor_attention_fwd(q, k, v, nbr, valid, pair, w_bias, w_value, *, num_warps: int = 4):
    """q, k, v [N, H*dh]; nbr [N, K] rows of k / v; valid [N, K] bool; pair [N, K, DP]; w_bias [H, DP]; w_value [H*c, DP].
    Returns o [N, H*dh] and op [N, H*c] in q's dtype."""
    n, hd = q.shape
    K = nbr.shape[1]
    heads, dp = w_bias.shape
    pv = w_value.shape[0]
    o, op = q.new_empty((n, hd)), q.new_empty((n, pv))
    _kernel[(n,)](
        q, k, v, nbr, valid.view(torch.uint8) if valid.dtype == torch.bool else valid, pair, w_bias, w_value, o, op,
        n, (hd // heads) ** -0.5,
        K=K, H=heads, HD=hd, DP=dp, PV=pv, BK=max(16, _pow2(K)), BH=max(16, _pow2(heads)),
        num_warps=num_warps,
    )
    return o, op
