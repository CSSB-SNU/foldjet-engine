"""H100 kernels of the AlphaFold 2 MSA attentions (see :mod:`foldjet_engine.kernels.msa_attention.cuda.h100`)."""

from __future__ import annotations

import functools as ft


def prebuild(target, rows):
    """Every build of the MSA-attention core on ``target`` (``kernels/_prebuild.py``), expanded from the requirements ``rows``.

    The core is the engine's own sm_90a pair-bias family (``kernels/augmented_attention/cuda``: ``attn_fwd`` / ``attn_dq`` /
    ``attn_dkv``), so what is planned here is that family's extensions at the ``(DHP, ROW_WIDTH, NWG)`` of each MSA layout the
    requirements carry -- builds no TokenDiT or AttentionPairBias row asks for, which is why the MSA attentions need kernel rows of
    their own (``requirements/requirements_kernel.csv``, family ``msa_attention``). Each call is a call of the runtime's own loader
    (``h100._ext``), so the planned key is the one the runtime computes.

    Per layout (``n_head`` heads of ``d_hidden``, padded to the core's 16 / 32 / 48 / 64):

    * ``attn_fwd`` -- the forward (every row);
    * ``attn_dq`` (its ``RSQDV`` is the REAL head width's) and ``attn_dkv`` with ``DBIAS=0`` -- the backward's two passes (train rows);
    * ``attn_dkv`` with ``DB_PER_SAMPLE=1`` -- the dbias pass, only where there is a bias to differentiate
      (:class:`~foldjet_engine.modules.msa.MSARowAttentionWithPairBias`);
    * the BIAS-FREE build (``BIAS_FREE=1``) of each where the attention has no bias term at all
      (:class:`~foldjet_engine.modules.msa.MSAColumnAttention`).
    """
    from foldjet_engine.kernels._prebuild import _kv

    if target.arch != "sm90":  # no kernel backend on the other cards (docs/h100/msa_attention.md)
        return
    from . import h100

    # (heads, padded head, real head, biased) -> the modes its rows run in
    layouts: dict[tuple[int, int, int, bool], set[str]] = {}
    for r in rows:
        if not r["kernels"]:
            continue
        d = _kv(r["dims"])
        n_head = int(d["n_head"])
        d_head = int(d.get("d_hidden") or int(d["d_msa"]) // n_head)
        pad = h100.padded_head(d_head)
        if pad is None or n_head * pad > h100.MAX_ROW_WIDTH:
            continue  # outside the core's range: those rows run on "pytorch" / "triton" (h100.refusal)
        biased = r["module"] == "MSARowAttentionWithPairBias"
        layouts.setdefault((n_head, pad, d_head, biased), set()).add(r["mode"])

    from . import column

    small_done = False
    for (n_head, pad, d_head, biased), modes in sorted(layouts.items()):
        free = not biased
        # the shallow-MSA (<= 4 rows) fused core of the column attention (kernels/msa_attention/col_small.py): 8 heads of 32
        if free and (n_head, d_head) == (8, 32) and not small_done:
            from foldjet_engine.kernels.msa_attention import col_small

            small_done = True
            yield col_small.ext
        # the column attention's own kernel (col_attn_sm90.cu): one build per head width it serves, forward and backward in one extension
        if free and d_head in column.HEAD_DIMS:
            yield ft.partial(column._ext, d_head)
        yield ft.partial(h100._ext, "attn_fwd", h100._defs(n_head, pad, d_head, bias_free=free))
        if "train" in modes:
            yield ft.partial(h100._ext, "attn_dq", h100._defs(n_head, pad, d_head, dq=True, bias_free=free, extra=("BWD_BF16=1",)))
            yield ft.partial(h100._ext, "attn_dkv", h100._defs(n_head, pad, d_head, bias_free=free, extra=("DBIAS=0", "BWD_BF16=1")))
            if biased:
                yield ft.partial(h100._ext, "attn_dkv", h100._defs(n_head, pad, d_head, extra=("DB_PER_SAMPLE=1", "BWD_BF16=1")))
    # the fused pair-bias pass of the row attention (kernels/msa_attention/pair_bias.py): 8 heads on a 128-wide pair
    if any(
        r["module"] == "MSARowAttentionWithPairBias" and _kv(r["dims"]).get("n_head") == "8" and _kv(r["dims"]).get("d_pair") == "128"
        for r in rows
    ):
        from foldjet_engine.kernels.msa_attention import pair_bias as _pair_bias

        yield _pair_bias.ext
