"""The ``triton`` entry point of invariant point attention: :func:`ipa_attention_triton`."""

from __future__ import annotations

from foldjet_engine.kernels.ipa.common import ipa_attention
from foldjet_engine.kernels.ipa.triton.main import MAX_LENGTH, ipa_attn_bwd, ipa_attn_fwd

__all__ = ["MAX_LENGTH", "ipa_attention_triton"]


def ipa_attention_triton(q_scalar, k_scalar, q_point, k_point, bias, mask, w, scalar_weight, logit_scale):
    """``attn`` ``[B, Q, K, H]`` through the Triton kernels (``main.py``); see ``kernels/ipa/common.py`` for the backward."""
    return ipa_attention(
        q_scalar, k_scalar, q_point, k_point, bias, mask, w, scalar_weight, logit_scale,
        fwd=ipa_attn_fwd, bwd=ipa_attn_bwd, exact_bwd=True,
    )
