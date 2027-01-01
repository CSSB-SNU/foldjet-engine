"""The prebuild recipe of the RFD4 H100 kernel families (kernels/_prebuild.py, family ``rfd4``).

The eleven ``rfd4_*`` families (autoencoder encoder / trainer, embedding, heads, optimiser, pair-bias attention, pair transition, pair write, step glue,
sequence features, token attention) are H100 (sm_90a) hand CUDA, each ONE shape-independent extension (every size is a launch parameter),
loaded by the function-style connectors and ``modules/rfd4*.py``. No requirements row names them (the RFD4 modules have none), so the list is
fixed (``_prebuild.FIXED_LISTS``): it keeps the loaders' own functions, so a planned artifact has the key
the runtime computes.
"""

from __future__ import annotations

import functools


def prebuild(target):
    """One call per extension of the RFD4 families (all 12 on H100 sm_90a; 10 sm_86-compatible extensions on RTX A5000/A6000 sm_86)."""
    if target.arch not in ("sm90", "sm86"):
        return
    from foldjet_engine.kernels.rfd4_ae.cuda import ops as ae
    from foldjet_engine.kernels.rfd4_ae.cuda import train_ops as aet
    from foldjet_engine.kernels.rfd4_embed.cuda import ops as embed
    from foldjet_engine.kernels.rfd4_heads.cuda import ops as heads
    from foldjet_engine.kernels.rfd4_optim.cuda import ops as optim
    from foldjet_engine.kernels.rfd4_pair_write.cuda import ops as pair_write
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops as seqfeat
    from foldjet_engine.kernels.rfd4_step_glue.cuda import ops as step_glue
    from foldjet_engine.kernels.rfd4_token.cuda import ops as token

    yield functools.partial(ae.ext, target.arch)
    yield functools.partial(aet.ext, target.arch)
    yield functools.partial(embed.ext, target.arch)
    yield functools.partial(heads.ext, target.arch)
    yield functools.partial(optim.ext, target.arch)
    if target.arch == "sm90":
        from foldjet_engine.kernels.rfd4_pair_bias.cuda import attn_ops as pair_bias
        from foldjet_engine.kernels.rfd4_pair_transition.cuda import ops as pair_transition

        yield pair_bias._ext
        yield pair_transition._ext
    yield functools.partial(pair_write.ext, target.arch)
    yield functools.partial(seqfeat.ext, target.arch)
    yield functools.partial(step_glue.ext, target.arch)
    yield functools.partial(token.ext, target.arch)
    yield functools.partial(token.ext_rg, target.arch)
