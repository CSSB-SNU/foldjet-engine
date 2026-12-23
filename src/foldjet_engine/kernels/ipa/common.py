"""What the ``cuda`` and ``triton`` IPA backends share: the packed query / key features, the autograd Function around a pair of
fused attention kernels, and the backward's contractions.

The kernels never evaluate the pairwise squared difference. With ``w_h > 0`` the per-head point weight, AF2's point logit is

    -0.5 w_h sum_p |q_p - k_p|^2  =  w_h ( <q_pt, k_pt> - 0.5 |q_pt|^2 - 0.5 |k_pt|^2 )

so a kernel needs only two dot products a (query, key) pair -- one over the ``d_hidden`` scalar channels, one over the ``3 n_point_qk``
point channels -- plus a row term and a column term it computes from the same loads. That is what ``ipa_attn_fwd`` does, in one pass,
with the mask, the logit scale and the softmax fused in.

The backward is the same identity read the other way. With ``dl`` the gradient of the SCALED logits (what ``ipa_attn_bwd`` returns:
``logit_scale * attn * (dattn - sum_k attn dattn)``) and ``S_q = sum_k dl``, ``S_k = sum_q dl``:

    d/d q_scalar = scalar_weight (dl @ k_scalar)          d/d k_scalar = scalar_weight (dl^T @ q_scalar)
    d/d q_point  = w_h ((dl @ k_point) - q_point S_q)     d/d k_point  = w_h ((dl^T @ q_point) - k_point S_k)
    d/d w_h      = sum_q <q_point, dl @ k_point> - 0.5 sum_q S_q |q_point|^2 - 0.5 sum_k S_k |k_point|^2

-- two batched GEMMs over the packed features and a handful of reductions, never an ``[L, L, H, P]`` tensor.
"""

from __future__ import annotations

import contextlib

import torch


@contextlib.contextmanager
def _ieee_products(on: bool):
    """fp32 ``bmm`` products as IEEE fp32 (no TF32 rounding) for the block when ``on``, whatever the caller's ``allow_tf32`` (restored after).
    The point-weight gradient is a difference of three sums of near-equal size (``bilinear + qn + kn`` below: the identity of the module docstring
    read backwards), so TF32-rounded ``dl @ k`` products leave it 5x further from the float64 value than PyTorch's own direct form (L 215, 12 heads:
    4.8e-3 against 9.0e-4)."""
    old = torch.backends.cuda.matmul.allow_tf32
    if on and old:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def pack_features(scalar: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """``[B, H, L, d_hidden + 3 n_point]`` from ``scalar`` ``[B, L, H, d_hidden]`` and ``point`` ``[B, L, H, 3 n_point]``: one head's
    features contiguous over the tokens, which is the layout both kernels read (and the backward's GEMMs)."""
    return torch.cat([scalar, point], dim=-1).permute(0, 2, 1, 3).contiguous()


class _IPAAttention(torch.autograd.Function):
    """``attn`` ``[B, Q, K, H]`` from the packed features, the pair bias and the per-head point weights, through the backend's fused
    forward and softmax-backward kernels. Differentiable in ``q_scalar``, ``k_scalar``, ``q_point``, ``k_point``, ``bias`` and ``w``."""

    @staticmethod
    def forward(ctx, q_scalar, k_scalar, q_point, k_point, bias, mask_f, w, scalar_weight, logit_scale, fwd, bwd, exact_bwd=False):
        qf = pack_features(q_scalar, q_point)
        kf = pack_features(k_scalar, k_point)
        attn = fwd(qf, kf, bias, mask_f, w, q_scalar.shape[-1], float(scalar_weight), float(logit_scale))
        ctx.save_for_backward(qf, kf, w, attn)
        ctx.shapes = (q_scalar.shape[-1], q_point.shape[-1])
        ctx.consts = (float(scalar_weight), float(logit_scale))
        ctx.bwd = bwd
        ctx.exact_bwd = bool(exact_bwd)
        ctx.needs = (q_scalar.requires_grad, k_scalar.requires_grad, q_point.requires_grad, k_point.requires_grad,
                     bias.requires_grad, w.requires_grad)
        return attn

    @staticmethod
    def backward(ctx, d_attn):
        qf, kf, w, attn = ctx.saved_tensors
        c, j = ctx.shapes
        scalar_weight, logit_scale = ctx.consts
        b, length, _, n_head = attn.shape
        # the fused softmax backward: dl = logit_scale * attn * (d_attn - sum_k attn d_attn), [B, Q, K, H]
        dl = ctx.bwd(attn.contiguous(), d_attn.contiguous(), float(logit_scale))
        # [B, H, Q, K] for the contractions (one copy of an [L, L, H] tensor)
        dlh = dl.permute(0, 3, 1, 2).reshape(b * n_head, length, length)
        qf2 = qf.reshape(b * n_head, length, c + j)
        kf2 = kf.reshape(b * n_head, length, c + j)
        with _ieee_products(ctx.exact_bwd):
            dq = torch.bmm(dlh, kf2).view(b, n_head, length, c + j)          # sum_k dl * k_feature
            dk = torch.bmm(dlh.transpose(1, 2), qf2).view(b, n_head, length, c + j)  # sum_q dl * q_feature
        s_q = dlh.sum(2).view(b, n_head, length)                          # [B, H, Q]
        s_k = dlh.sum(1).view(b, n_head, length)                          # [B, H, K]

        q_point = qf[..., c:]
        k_point = kf[..., c:]
        wv = w.view(1, n_head, 1, 1)
        d_q_scalar = (scalar_weight * dq[..., :c]).permute(0, 2, 1, 3) if ctx.needs[0] else None
        d_k_scalar = (scalar_weight * dk[..., :c]).permute(0, 2, 1, 3) if ctx.needs[1] else None
        d_q_point = (wv * (dq[..., c:] - q_point * s_q.unsqueeze(-1))).permute(0, 2, 1, 3) if ctx.needs[2] else None
        d_k_point = (wv * (dk[..., c:] - k_point * s_k.unsqueeze(-1))).permute(0, 2, 1, 3) if ctx.needs[3] else None
        d_bias = dl if ctx.needs[4] else None
        d_w = None
        if ctx.needs[5]:
            bilinear = (q_point * dq[..., c:]).sum((0, 2, 3))             # sum_{b,q,j} q_pt dq_pt -> [H]
            qn = -0.5 * (s_q * q_point.square().sum(-1)).sum((0, 2))
            kn = -0.5 * (s_k * k_point.square().sum(-1)).sum((0, 2))
            d_w = bilinear + qn + kn
        return (d_q_scalar.contiguous() if d_q_scalar is not None else None,
                d_k_scalar.contiguous() if d_k_scalar is not None else None,
                d_q_point.contiguous() if d_q_point is not None else None,
                d_k_point.contiguous() if d_k_point is not None else None,
                d_bias, None, d_w, None, None, None, None, None)


def ipa_attention(q_scalar, k_scalar, q_point, k_point, bias, mask, w, scalar_weight, logit_scale, *, fwd, bwd, exact_bwd=False):
    """``attn`` ``[B, Q, K, H]`` through ``fwd`` / ``bwd`` (a backend's kernel pair). ``mask`` is a bool ``[B, L]``, True = a real
    token; it is data (no gradient) and is handed to the kernel as AF2's own float factor. ``exact_bwd``: the backward's two contractions run as IEEE
    fp32 products (see :func:`_ieee_products`); the default keeps the caller's TF32 setting."""
    return _IPAAttention.apply(
        q_scalar, k_scalar, q_point, k_point, bias, mask.to(torch.float32), w, scalar_weight, logit_scale, fwd, bwd, exact_bwd
    )
