# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""The wave-balanced schedule (h100_b200style_balance) on the frozen unpadded D256 backward K1 (dplane-pipelined, key-clipped).

The balanced patch is applied over the dplane-pipeline / emitxn / clip headers; the dplane pipeline prefetches the block that starts a unit
(``un.b0``, not block 0) and stops at the unit's last block. Planes / dcat are bit-identical to the unbalanced schedule's (the same MMAs in
the same order per block; the LayerNorm of a tile is recomputed by each range)."""

import hashlib
from functools import lru_cache

from . import _h100_runtime as T
from . import h100_b200style_balance as B


@lru_cache(None)
def headers(base):
    names = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")
    texts = {n: T.read_header(base / n) for n in names}
    s = B.patch(texts["tmn_kernels.cuh"])
    for old, new in (
        ("      prefetch_dpl(0);", "      prefetch_dpl(un.b0);"),
        ("if (b + 1 < NBLK) prefetch_dpl(b + 1);", "if (b + 1 < un.b0 + un.nb) prefetch_dpl(b + 1);"),
    ):
        assert s.count(old) == 1, (old, s.count(old))
        s = s.replace(old, new)
    texts["tmn_kernels.cuh"] = s
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1wb_bal_" + digest)
    for n, t in texts.items():
        T.publish_header(dest / n, t)
    return dest
