"""Attention of every atom over its neighbour list, with a pair bias and pair values.

``neighbor_attention`` takes the projected q / k / v and the pair tensor and returns the attended values and pair values. Backend
``triton`` is the fused forward-only kernel; ``pytorch`` is the reference (and the only one that carries gradients)."""

from __future__ import annotations

import torch


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def fused_supported(q, w_bias, w_value) -> bool:
    heads, dp = w_bias.shape
    return (q.is_cuda and q.dtype == torch.bfloat16 and heads <= 16 and _is_pow2(heads) and _is_pow2(dp) and dp >= 16
            and _is_pow2(q.shape[-1]) and q.shape[-1] >= 16 and q.shape[-1] % heads == 0
            and _is_pow2(w_value.shape[0]) and w_value.shape[0] >= 16 and w_value.shape[0] % heads == 0)


def _reference(q, k, v, nbr, valid, pair, w_bias, w_value):
    B, P, hd = q.shape
    K = nbr.shape[2]
    heads = w_bias.shape[0]
    dh, c = hd // heads, w_value.shape[0] // heads
    flat = nbr.flatten(1)[..., None].expand(-1, -1, hd)
    kg = k.gather(1, flat).view(B, P, K, heads, dh)
    vg = v.gather(1, flat).view(B, P, K, heads, dh)
    logits = torch.einsum("bphd,bpkhd->bpkh", q.view(B, P, heads, dh).to(w_bias.dtype), kg.to(w_bias.dtype)) / dh ** 0.5
    logits = logits + pair.to(w_bias.dtype) @ w_bias.T
    logits = logits.masked_fill(~valid[..., None], float("-inf"))
    a = torch.softmax(logits, dim=2).nan_to_num(0.0)
    o = torch.einsum("bpkh,bpkhd->bphd", a, vg.to(w_bias.dtype)).reshape(B, P, hd)
    pv = (pair.to(w_bias.dtype) @ w_value.to(w_bias.dtype).T).view(B, P, K, heads, c)
    op = torch.einsum("bpkh,bpkhc->bphc", a, pv).reshape(B, P, -1)
    return o.to(q.dtype), op.to(q.dtype)


def neighbor_attention(q, k, v, nbr, valid, pair, w_bias, w_value, *, backend: str = "auto"):
    """q, k, v [B, P, H*dh]; nbr [B, P, K] indices into the P atoms of the same sample; valid [B, P, K] bool; pair [B, P, K, DP];
    w_bias [H, DP]; w_value [H*c, DP]. Returns o [B, P, H*dh], op [B, P, H*c]."""
    if backend == "pytorch" or torch.is_grad_enabled() or not fused_supported(q, w_bias, w_value):
        return _reference(q, k, v, nbr, valid, pair, w_bias, w_value)
    B, P, hd = q.shape
    K = nbr.shape[2]
    rows = (nbr + torch.arange(B, device=nbr.device)[:, None, None] * P).reshape(B * P, K)
    if backend in ("auto", "cuda"):
        from foldjet_engine.kernels.neighbor_attention.cuda import neighbor_attention_cuda, supported

        if supported(q, nbr, pair, w_bias, w_value):
            o, op = neighbor_attention_cuda(
                q.reshape(B * P, hd).contiguous(), k.reshape(B * P, hd).contiguous(), v.reshape(B * P, hd).contiguous(), rows.contiguous(),
                valid.reshape(B * P, K).contiguous(), pair.reshape(B * P, K, -1).contiguous(), w_bias.contiguous(), w_value.contiguous())
            return o.view(B, P, hd), op.view(B, P, -1)
    from foldjet_engine.kernels.neighbor_attention.triton import neighbor_attention_fwd

    o, op = neighbor_attention_fwd(
        q.reshape(B * P, hd).contiguous(), k.reshape(B * P, hd).contiguous(), v.reshape(B * P, hd).contiguous(), rows.contiguous(), valid.reshape(B * P, K).contiguous(),
        pair.reshape(B * P, K, -1).contiguous(), w_bias.contiguous(), w_value.contiguous())
    return o.view(B, P, hd), op.view(B, P, -1)
