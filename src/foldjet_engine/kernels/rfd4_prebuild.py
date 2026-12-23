"""The prebuild recipe of the RFD4 H100 kernel families (kernels/_prebuild.py, family ``rfd4``).

The eleven ``rfd4_*`` families (autoencoder encoder / trainer, embedding, heads, optimiser, pair-bias attention, pair transition, pair write, step glue,
sequence features, token attention) are H100 (sm_90a) hand CUDA, each ONE shape-independent extension (every size is a launch parameter),
loaded by the function-style connectors and ``modules/rfd4*.py``. No requirements row names them (the RFD4 modules have none), so the list is
fixed (``_prebuild.FIXED_LISTS``): it keeps the loaders' own functions, so a planned artifact has the key
the runtime computes.
"""

from __future__ import annotations


def prebuild(target):
    """One call per extension of the eleven families, on the H100 only."""
    if target.arch != "sm90":
        return
    from foldjet_engine.kernels.rfd4_ae.cuda import ops as ae
    from foldjet_engine.kernels.rfd4_ae.cuda import train_ops as aet
    from foldjet_engine.kernels.rfd4_embed.cuda import ops as embed
    from foldjet_engine.kernels.rfd4_heads.cuda import ops as heads
    from foldjet_engine.kernels.rfd4_optim.cuda import ops as optim
    from foldjet_engine.kernels.rfd4_pair_bias.cuda import attn_ops as pair_bias
    from foldjet_engine.kernels.rfd4_pair_transition.cuda import ops as pair_transition
    from foldjet_engine.kernels.rfd4_pair_write.cuda import ops as pair_write
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops as seqfeat
    from foldjet_engine.kernels.rfd4_step_glue.cuda import ops as step_glue
    from foldjet_engine.kernels.rfd4_token.cuda import ops as token

    yield ae.ext
    yield aet.ext
    yield embed.ext
    yield heads.ext
    yield optim.ext
    yield pair_bias._ext
    yield pair_transition._ext
    yield pair_write.ext
    yield seqfeat.ext
    yield step_glue.ext
    yield token.ext
    yield token.ext_rg
