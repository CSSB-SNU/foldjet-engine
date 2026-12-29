"""The ``cuda`` entry point of invariant point attention: :func:`ipa_attention_cuda` (H100, sm_90a)."""

from __future__ import annotations

from foldjet_engine.kernels.ipa.cuda import backward as _bwd
from foldjet_engine.kernels.ipa.cuda import forward as _fwd
from foldjet_engine.kernels.ipa.common import ipa_attention

__all__ = ["MAX_LENGTH", "ipa_attention_cuda"]

#: The longest token axis the kernel's register-held key row covers (``kThreads * kKeysPerThread`` in ``ipa_attention.cu``).
MAX_LENGTH = 2048


def _fwd_call(qf, kf, bias, mask_f, w, d_hidden, scalar_weight, logit_scale):
    return _fwd(qf, kf, bias, mask_f, w, int(d_hidden), float(scalar_weight), float(logit_scale))


def _bwd_call(attn, d_attn, logit_scale):
    return _bwd(attn, d_attn, float(logit_scale))


def ipa_attention_cuda(q_scalar, k_scalar, q_point, k_point, bias, mask, w, scalar_weight, logit_scale):
    """``attn`` ``[B, Q, K, H]`` through the H100 kernels (``ipa_attention.cu``); see ``kernels/ipa/common.py`` for the backward."""
    return ipa_attention(
        q_scalar, k_scalar, q_point, k_point, bias, mask, w, scalar_weight, logit_scale,
        fwd=_fwd_call, bwd=_bwd_call,
    )
