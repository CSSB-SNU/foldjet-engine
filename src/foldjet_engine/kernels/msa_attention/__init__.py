"""AlphaFold 2's gated MSA attentions (``modules/msa.py``: ``MSARowAttentionWithPairBias``, ``MSAColumnAttention``,
``MSAColumnGlobalAttention``).

``cuda`` (H100 sm_90a): :mod:`foldjet_engine.kernels.msa_attention.cuda.h100` -- the attention CORE on the engine's own sm_90a pair-bias
kernels (``kernels/augmented_attention/cuda``: ``attn_fwd`` / ``attn_dq`` / ``attn_dkv``), which take A samples sharing ONE head-major bias
plane and an additive per-sample key mask: exactly the shape of an MSA attention, where the pair bias is read once however deep the MSA
is, and AlphaFold 2's key mask is per MSA row. ``triton``: :mod:`foldjet_engine.kernels.msa_attention.triton.main` (portable, forward and
backward, the per-row additive key mask inside the kernel).
"""
