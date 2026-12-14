"""The portable Triton kernels of invariant point attention (``modules/ipa.py``): the fused logits + softmax forward and the fused
softmax backward. No TMA, any CUDA card.

One program per ``(batch, head, query tile)``; the whole key row is held in registers (``BK`` = the next power of two above ``L``), so the
pair bias is read once and the softmax is exact in one pass. The point logit is the bilinear form of ``kernels/ipa/common.py``: two dot
products over the packed features (``d_hidden`` scalar channels, then ``3 n_point_qk`` point channels) and two norm terms the kernel
computes from the same tiles. ``tl.dot`` runs with ``input_precision="ieee"``: the geometry is fp32 and TF32 would throw away the
cancellation in ``<q, k> - |q|^2 / 2 - |k|^2 / 2``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

#: The longest token axis one program's key row covers (the module refuses more with a reason).
MAX_LENGTH = 1024


@triton.jit
def ipa_attn_fwd_kernel(
    QF, KF, BIAS, MASKF, W, ATTN,
    length, sw, scale,
    C: tl.constexpr, JPAD: tl.constexpr, J: tl.constexpr, H: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H
    qo = tl.program_id(1) * BQ + tl.arange(0, BQ)
    ko = tl.arange(0, BK)
    qm = qo < length
    km = ko < length

    w_h = tl.load(W + h)
    f = C + J
    # packed features [B, H, L, C + J]
    qbase = ((b * H + h) * length + qo) * f
    kbase = ((b * H + h) * length + ko) * f
    cs = tl.arange(0, C)
    js = tl.arange(0, JPAD)
    jm = js < J

    qs = tl.load(QF + qbase[:, None] + cs[None, :], mask=qm[:, None], other=0.0)
    ks = tl.load(KF + kbase[:, None] + cs[None, :], mask=km[:, None], other=0.0)
    qp = tl.load(QF + qbase[:, None] + C + js[None, :], mask=qm[:, None] & jm[None, :], other=0.0)
    kp = tl.load(KF + kbase[:, None] + C + js[None, :], mask=km[:, None] & jm[None, :], other=0.0)

    acc = sw * tl.dot(qs, tl.trans(ks), input_precision="ieee")
    acc += w_h * tl.dot(qp, tl.trans(kp), input_precision="ieee")
    acc -= 0.5 * w_h * tl.sum(qp * qp, 1)[:, None]
    acc -= 0.5 * w_h * tl.sum(kp * kp, 1)[None, :]

    pair = ((b * length + qo[:, None]) * length + ko[None, :]) * H + h
    acc += tl.load(BIAS + pair, mask=qm[:, None] & km[None, :], other=0.0)
    mq = tl.load(MASKF + b * length + qo, mask=qm, other=0.0)
    mk = tl.load(MASKF + b * length + ko, mask=km, other=0.0)
    acc += -1e5 * (1.0 - mq[:, None] * mk[None, :])
    acc *= scale

    acc = tl.where(km[None, :], acc, float("-inf"))
    acc = acc - tl.max(acc, 1)[:, None]
    p = tl.exp(acc)
    p = p / tl.sum(p, 1)[:, None]
    tl.store(ATTN + pair, p, mask=qm[:, None] & km[None, :])


@triton.jit
def ipa_attn_bwd_kernel(ATTN, DATTN, DL, length, scale, H: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H
    qo = tl.program_id(1) * BQ + tl.arange(0, BQ)
    ko = tl.arange(0, BK)
    m = (qo < length)[:, None] & (ko < length)[None, :]
    pair = ((b * length + qo[:, None]) * length + ko[None, :]) * H + h
    a = tl.load(ATTN + pair, mask=m, other=0.0)
    da = tl.load(DATTN + pair, mask=m, other=0.0)
    dot = tl.sum(a * da, 1)
    tl.store(DL + pair, scale * a * (da - dot[:, None]), mask=m)


def _tiles(length: int) -> tuple[int, int, int]:
    """``(BQ, BK, num_warps)`` of a call: the key row is one tile, the query tile shrinks as it grows."""
    bk = max(16, triton.next_power_of_2(length))
    bq = 32 if bk <= 256 else 16
    warps = 4 if bk <= 256 else 8
    return bq, bk, warps


def ipa_attn_fwd(qf, kf, bias, mask_f, w, d_hidden: int, scalar_weight: float, logit_scale: float) -> torch.Tensor:
    """``attn`` ``[B, Q, K, H]``: the fused logits (scalar dot, point bilinear form, pair bias, mask, scale) and the softmax over the
    keys. ``qf`` / ``kf`` are ``[B, H, L, d_hidden + 3 n_point_qk]`` fp32."""
    b, n_head, length, f = qf.shape
    j = f - d_hidden
    attn = torch.empty((b, length, length, n_head), dtype=torch.float32, device=qf.device)
    bq, bk, warps = _tiles(length)
    with torch.cuda.device(qf.device):
        ipa_attn_fwd_kernel[(b * n_head, triton.cdiv(length, bq))](
            qf, kf, bias, mask_f, w, attn, length, float(scalar_weight), float(logit_scale),
            C=d_hidden, JPAD=triton.next_power_of_2(j), J=j, H=n_head, BQ=bq, BK=bk, num_warps=warps,
        )
    return attn


def ipa_attn_bwd(attn, d_attn, logit_scale: float) -> torch.Tensor:
    """``logit_scale * attn * (d_attn - sum_k attn d_attn)``: the gradient of the scaled logits, ``[B, Q, K, H]``."""
    b, length, _, n_head = attn.shape
    dl = torch.empty_like(attn)
    bq, bk, warps = _tiles(length)
    with torch.cuda.device(attn.device):
        ipa_attn_bwd_kernel[(b * n_head, triton.cdiv(length, bq))](
            attn, d_attn, dl, length, float(logit_scale), H=n_head, BQ=bq, BK=bk, num_warps=warps,
        )
    return dl
