# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""Frozen unpadded D256 backward K1 (``mw_b200style_k1wb_d256_dplpipe_unpad``): the dplane loads and the dcat stores through 3-D tensor maps whose
key extent is the R live keys, so the dead pad tokens (key >= R) are neither read nor written (TMA zero-fills the load, drops the store); the
normalised-input emission (``xn``: weight-gradient operand only) is not instantiated. The live tokens' arithmetic is the plain kernel's."""

from functools import lru_cache
from pathlib import Path
import hashlib
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T


@lru_cache(None)
def headers(base):
    names = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")
    payload = Path(__file__).read_bytes() + b"".join(T.read_header(base / n).encode() for n in names)
    dest = T.cache_dir() / ("unpad_clip_" + hashlib.sha256(payload).hexdigest()[:16])
    for name in names:
        s = T.read_header(base / name)
        if name == "tmn_kernels.cuh":

            def replace(old, new):
                nonlocal s
                assert s.count(old) == 1, (old, s.count(old))
                s = s.replace(old, new)

            replace(
                "tma_load_2d(sStage + G::NCWG * 8192 + cw * 4096, &p.tm_dpl, barD_full + cw,\n              iw * p.N + jw, b * 32);",
                "tma_load_3d(sStage + G::NCWG * 8192 + cw * 4096, &p.tm_dpl, barD_full + cw,\n              jw, iw, b * 32);",
            )
            replace(
                'asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\\n"\n'
                '               :: "l"(&p.tm_dcat), "r"(stage_u), "r"(col), "r"(tok) : "memory");',
                'asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\\n"\n'
                '               :: "l"(&p.tm_dcat), "r"(stage_u), "r"(col), "r"(jw), "r"(iw) : "memory");',
            )
        T.publish_header(dest / name, s)
    return dest
