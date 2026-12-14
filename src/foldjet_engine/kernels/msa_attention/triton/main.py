"""Portable Triton core of AlphaFold 2's gated MSA attentions: forward and backward, no TMA (any CUDA card).

    o[r, i, h] = sum_j softmax_j(q[r, i, h] . k[r, j, h] * scale + bias[h, i, j] + keymask[r, j]) v[r, j, h]

over R independent attention ROWS that share one head-major ``bias`` plane, with AlphaFold 2's ADDITIVE key mask -- which is per row
(``1e9 (msa_mask[s, j] - 1)``), the one thing the engine's existing shared-bias cores do not take. ``bias`` is optional
(:class:`~foldjet_engine.modules.msa.MSAColumnAttention` has none).

Four kernels: the flash-style forward (with the row log-sum-exp), ``delta = rowsum(dO o)``, dK / dV, and dQ. dbias is a pass of its own
over the (query block, key block) tiles, summing the rows inside the program: no atomics and no per-row buffer, so it is repeatable.

Attention structure after the Triton fused-attention tutorial (python/tutorials/06-fused-attention.py,
https://github.com/triton-lang/triton, MIT, Copyright 2018-2020 Philippe Tillet, 2020-2022 OpenAI).
Licence: licenses/Triton-LICENSE.txt; notice: licenses/THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
#: The same constant for the kernels: a @triton.jit body may only read a global that is a ``tl.constexpr``.
_LOG2E = tl.constexpr(1.4426950408889634)
#: Query / key tile of every pass (no autotuning: the Triton core is the portable fallback, never the H100 answer).
BLOCK = 64
#: The head width is padded to a power of two, at least this (``tl.dot``'s contraction).
MIN_HEAD = 16
#: AlphaFold 2's additive key mask (``1e9 (mask - 1)``) at a magnitude fp32 can carry: the kernel subtracts the row max in fp32, and
#: 1e9 has an fp32 ulp of 64, so AlphaFold 2's own constant destroys every digit of the logit it is added to. At 1e4 a masked key's
#: weight is still exactly 0 for any row with a real key, and a row with none keeps the softmax of its raw logits -- which is what
#: AlphaFold 2's -1e9 means in exact arithmetic. (The same constant as `kernels/msa_attention/cuda/h100.MASK_BIAS`.)
MASK_LOGIT = 1.0e4


def _pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def refusal(x: torch.Tensor, d_head: int) -> str | None:
    """Why the Triton core does not serve the call."""
    if not x.is_cuda:
        return "the Triton kernels run on CUDA tensors only"
    if x.dtype != torch.bfloat16:
        return f"dtype {x.dtype}: the Triton MSA-attention core is bf16 only (its tl.dot would run fp32 operands through TF32)"
    if d_head > 128:
        return f"head width {d_head}: the Triton MSA-attention core takes at most 128 channels a head"
    return None


@triton.jit
def _fwd_kernel(  # noqa: PLR0913
    Q,
    K,
    V,
    BIAS,
    MASK,
    O,
    LSE,
    R,
    H,
    N,
    scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    brh = tl.program_id(1).to(tl.int64)
    h = brh % H
    br = brh // H
    b = br // R
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    qkv = br * N * H * D + h * D
    q_ptr = Q + qkv + offs_m[:, None] * (H * D) + offs_d[None, :]
    q = tl.load(q_ptr, mask=(offs_m[:, None] < N) & (offs_d[None, :] < D), other=0.0)

    m_i = tl.zeros([BM], tl.float32) - float("inf")
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, DP], tl.float32)

    for start_n in range(0, N, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_ok = (offs_n[:, None] < N) & (offs_d[None, :] < D)
        k = tl.load(K + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
        v = tl.load(V + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        if HAS_BIAS:
            bp = BIAS + (b * H + h) * N * N + offs_m[:, None] * N + offs_n[None, :]
            s += tl.load(bp, mask=(offs_m[:, None] < N) & (offs_n[None, :] < N), other=0.0).to(tl.float32)
        if HAS_MASK:
            km = tl.load(MASK + br * N + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            s += km[None, :]
        s = tl.where(offs_n[None, :] < N, s, -float("inf"))
        s *= _LOG2E
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(tl.where(m_i == -float("inf"), -float("inf"), m_i) - m_safe)
        alpha = tl.where(m_ij == -float("inf"), 1.0, alpha)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    acc = acc / l_safe[:, None]
    m_safe = tl.where(m_i == -float("inf"), 0.0, m_i)
    tl.store(LSE + (br * H + h) * N + offs_m, m_safe + tl.math.log2(l_safe), mask=offs_m < N)
    tl.store(
        O + qkv + offs_m[:, None] * (H * D) + offs_d[None, :],
        acc.to(O.dtype.element_ty),
        mask=(offs_m[:, None] < N) & (offs_d[None, :] < D),
    )


@triton.jit
def _delta_kernel(O, DO, DELTA, R, H, N, D: tl.constexpr, DP: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    brh = tl.program_id(1).to(tl.int64)
    h = brh % H
    br = brh // H
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    base = br * N * H * D + h * D + offs_m[:, None] * (H * D) + offs_d[None, :]
    ok = (offs_m[:, None] < N) & (offs_d[None, :] < D)
    o = tl.load(O + base, mask=ok, other=0.0).to(tl.float32)
    do = tl.load(DO + base, mask=ok, other=0.0).to(tl.float32)
    tl.store(DELTA + (br * H + h) * N + offs_m, tl.sum(o * do, 1), mask=offs_m < N)


@triton.jit
def _dkdv_kernel(  # noqa: PLR0913
    Q,
    K,
    V,
    BIAS,
    MASK,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    R,
    H,
    N,
    scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    brh = tl.program_id(1).to(tl.int64)
    h = brh % H
    br = brh // H
    b = br // R
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DP)
    qkv = br * N * H * D + h * D
    kv_ok = (offs_n[:, None] < N) & (offs_d[None, :] < D)
    k = tl.load(K + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
    v = tl.load(V + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
    dk = tl.zeros([BN, DP], tl.float32)
    dv = tl.zeros([BN, DP], tl.float32)
    km = tl.zeros([BN], tl.float32)
    if HAS_MASK:
        km = tl.load(MASK + br * N + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)

    for start_m in range(0, N, BM):
        offs_m = start_m + tl.arange(0, BM)
        q_ok = (offs_m[:, None] < N) & (offs_d[None, :] < D)
        q = tl.load(Q + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], mask=q_ok, other=0.0)
        do = tl.load(DO + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], mask=q_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        if HAS_BIAS:
            bp = BIAS + (b * H + h) * N * N + offs_m[:, None] * N + offs_n[None, :]
            s += tl.load(bp, mask=(offs_m[:, None] < N) & (offs_n[None, :] < N), other=0.0).to(tl.float32)
        if HAS_MASK:
            s += km[None, :]
        lse = tl.load(LSE + (br * H + h) * N + offs_m, mask=offs_m < N, other=0.0)
        p = tl.math.exp2(s * _LOG2E - lse[:, None])
        p = tl.where((offs_n[None, :] < N) & (offs_m[:, None] < N), p, 0.0)
        dv += tl.dot(tl.trans(p).to(do.dtype), do).to(tl.float32)
        dp = tl.dot(do, tl.trans(v)).to(tl.float32)
        delta = tl.load(DELTA + (br * H + h) * N + offs_m, mask=offs_m < N, other=0.0)
        ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
        dk += tl.dot(tl.trans(ds), q).to(tl.float32)

    tl.store(DK + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=kv_ok)
    tl.store(DV + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=kv_ok)


@triton.jit
def _dq_kernel(  # noqa: PLR0913
    Q,
    K,
    V,
    BIAS,
    MASK,
    DO,
    LSE,
    DELTA,
    DQ,
    R,
    H,
    N,
    scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    brh = tl.program_id(1).to(tl.int64)
    h = brh % H
    br = brh // H
    b = br // R
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    qkv = br * N * H * D + h * D
    q_ok = (offs_m[:, None] < N) & (offs_d[None, :] < D)
    q = tl.load(Q + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], mask=q_ok, other=0.0)
    do = tl.load(DO + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], mask=q_ok, other=0.0)
    lse = tl.load(LSE + (br * H + h) * N + offs_m, mask=offs_m < N, other=0.0)
    delta = tl.load(DELTA + (br * H + h) * N + offs_m, mask=offs_m < N, other=0.0)
    dq = tl.zeros([BM, DP], tl.float32)

    for start_n in range(0, N, BN):
        offs_n = start_n + tl.arange(0, BN)
        kv_ok = (offs_n[:, None] < N) & (offs_d[None, :] < D)
        k = tl.load(K + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
        v = tl.load(V + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        if HAS_BIAS:
            bp = BIAS + (b * H + h) * N * N + offs_m[:, None] * N + offs_n[None, :]
            s += tl.load(bp, mask=(offs_m[:, None] < N) & (offs_n[None, :] < N), other=0.0).to(tl.float32)
        if HAS_MASK:
            km = tl.load(MASK + br * N + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            s += km[None, :]
        p = tl.math.exp2(s * _LOG2E - lse[:, None])
        p = tl.where((offs_n[None, :] < N) & (offs_m[:, None] < N), p, 0.0)
        dp = tl.dot(do, tl.trans(v)).to(tl.float32)
        ds = (p * (dp - delta[:, None]) * scale).to(k.dtype)
        dq += tl.dot(ds, k).to(tl.float32)

    tl.store(DQ + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=q_ok)


@triton.jit
def _dbias_kernel(  # noqa: PLR0913
    Q,
    K,
    V,
    BIAS,
    MASK,
    DO,
    LSE,
    DELTA,
    DB,
    R,
    H,
    N,
    scale,
    HAS_MASK: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bh = tl.program_id(2).to(tl.int64)
    h = bh % H
    b = bh // H
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DP)
    tile = (offs_m[:, None] < N) & (offs_n[None, :] < N)
    bp = BIAS + (b * H + h) * N * N + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bp, mask=tile, other=0.0).to(tl.float32)
    acc = tl.zeros([BM, BN], tl.float32)

    for r in range(0, R):
        br = b * R + r
        qkv = br * N * H * D + h * D
        q_ok = (offs_m[:, None] < N) & (offs_d[None, :] < D)
        kv_ok = (offs_n[:, None] < N) & (offs_d[None, :] < D)
        q = tl.load(Q + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], mask=q_ok, other=0.0)
        do = tl.load(DO + qkv + offs_m[:, None] * (H * D) + offs_d[None, :], mask=q_ok, other=0.0)
        k = tl.load(K + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
        v = tl.load(V + qkv + offs_n[:, None] * (H * D) + offs_d[None, :], mask=kv_ok, other=0.0)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * scale + bias
        if HAS_MASK:
            km = tl.load(MASK + br * N + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            s += km[None, :]
        lse = tl.load(LSE + (br * H + h) * N + offs_m, mask=offs_m < N, other=0.0)
        p = tl.math.exp2(s * _LOG2E - lse[:, None])
        p = tl.where(tile, p, 0.0)
        dp = tl.dot(do, tl.trans(v)).to(tl.float32)
        delta = tl.load(DELTA + (br * H + h) * N + offs_m, mask=offs_m < N, other=0.0)
        acc += p * (dp - delta[:, None])

    tl.store(DB + (b * H + h) * N * N + offs_m[:, None] * N + offs_n[None, :], acc, mask=tile)


def _grid_args(q):
    B, R, N, H, D = q.shape
    return B, R, N, H, D, _pow2(max(D, MIN_HEAD))


class _MSAAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, kmask, scale):
        B, R, N, H, D, DP = _grid_args(q)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        bias = None if bias is None else bias.contiguous()
        out = torch.empty_like(q)
        lse = torch.empty(B * R, H, N, device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(N, BLOCK), B * R * H)
        # a kernel never reads the tensor its HAS_ flag switches off, but every pointer argument must be a real one
        _fwd_kernel[grid](
            q, k, v, bias if bias is not None else lse, kmask if kmask is not None else lse, out, lse, R, H, N, scale,
            HAS_BIAS=bias is not None, HAS_MASK=kmask is not None, D=D, DP=DP, BM=BLOCK, BN=BLOCK,
            num_warps=4, num_stages=2,
        )  # fmt: skip
        ctx.save_for_backward(q, k, v, out, lse, *(() if bias is None else (bias,)), *(() if kmask is None else (kmask,)))
        ctx.meta = (scale, bias is not None, kmask is not None)
        return out

    @staticmethod
    def backward(ctx, do):
        scale, has_bias, has_mask = ctx.meta
        saved = list(ctx.saved_tensors)
        q, k, v, out, lse = saved[:5]
        rest = saved[5:]
        bias = rest.pop(0) if has_bias else None
        kmask = rest.pop(0) if has_mask else None
        B, R, N, H, D, DP = _grid_args(q)
        do = do.contiguous()
        delta = torch.empty(B * R, H, N, device=q.device, dtype=torch.float32)
        _delta_kernel[(triton.cdiv(N, BLOCK), B * R * H)](
            out, do, delta, R, H, N, D=D, DP=DP, BM=BLOCK, num_warps=4, num_stages=2
        )
        dq, dk, dv = (torch.empty_like(q) for _ in range(3))
        bp = bias if bias is not None else lse  # unread when HAS_BIAS is off, but a real pointer
        kp = kmask if kmask is not None else lse
        common = dict(HAS_BIAS=has_bias, HAS_MASK=has_mask, D=D, DP=DP, BM=BLOCK, BN=BLOCK, num_warps=4, num_stages=2)
        _dkdv_kernel[(triton.cdiv(N, BLOCK), B * R * H)](q, k, v, bp, kp, do, lse, delta, dk, dv, R, H, N, scale, **common)
        _dq_kernel[(triton.cdiv(N, BLOCK), B * R * H)](q, k, v, bp, kp, do, lse, delta, dq, R, H, N, scale, **common)
        dbias = None
        if has_bias and ctx.needs_input_grad[3]:
            dbias = torch.empty(B, H, N, N, device=q.device, dtype=torch.float32)
            _dbias_kernel[(triton.cdiv(N, BLOCK), triton.cdiv(N, BLOCK), B * H)](
                q, k, v, bp, kp, do, lse, delta, dbias, R, H, N, scale,
                HAS_MASK=has_mask, D=D, DP=DP, BM=BLOCK, BN=BLOCK, num_warps=4, num_stages=2,
            )  # fmt: skip
            dbias = dbias.to(bias.dtype)
        return dq, dk, dv, dbias, None, None


def msa_attention_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor | None,
    mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``softmax_j(q . k * scale + bias[h, i, j] + 1e9 (mask[r, j] - 1)) v`` over the R rows of ``query`` ``[B, R, N, H, D]``.

    ``bias`` ``[B, H, N, N]`` (shared by the rows) or ``None``; ``mask`` ``[B, R, N]`` bool (AlphaFold 2's key mask) or ``None``.
    Forward and backward; the gradient of ``bias`` is summed over the rows inside the kernel (no atomics: repeatable).
    """
    kmask = None
    if mask is not None:
        kmask = torch.zeros(mask.shape[0] * mask.shape[1], mask.shape[2], device=mask.device, dtype=torch.float32)
        kmask.masked_fill_(~mask.reshape(kmask.shape), -MASK_LOGIT)
    return _MSAAttentionTriton.apply(query, key, value, bias, kmask, scale)
