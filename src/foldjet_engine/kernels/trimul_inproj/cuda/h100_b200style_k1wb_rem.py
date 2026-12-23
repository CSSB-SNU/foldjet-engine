# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""Packed remainder tiles for the frozen unpadded D256 backward K1 (``..._unpad_bal_rem``).

A row-padded call of R live rows / keys runs K1's tiles of two rows x 64 keys over ceil(R / 64) key blocks: the last block holds R mod 64 live
keys (8 at R = 200) and computes 64 - R mod 64 dead ones. Here the key blocks are the R // 64 full ones, and the R mod 64 remaining keys of
all rows are packed into *remainder units* of 64 tokens: ``rpu = 64 / rem`` consecutive rows x ``rem`` keys (rem in {4, 8, 16, 32}), two units
per tile (one per consumer warpgroup). R = 200: 300 + 13 tiles instead of 400.

A unit's tokens are in (row, key) order, so the x tile (box [64 ch][rem][rpu], SW128), the dcat store (box [64 col][rem][rpu], SW128) are the
same 128-byte-row smem tiles as a full tile's; the dplane load (box [rem][rpu][32 ch], no swizzle: [channel][row][key] is [channel][token])
lands unswizzled and is read with the unswizzled stmatrix-transpose offsets. Token rows are independent in the MMAs, so dcat is bit-identical
to the plain schedule's. Applied over the wave-balanced header (h100_b200style_k1wb_bal): the tile numbering past ``rem_t0`` is the units'."""

import hashlib
from functools import lru_cache

from . import _h100_runtime as T


def _sub(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


def patch(s):
    s = _sub(
        s,
        "  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off (inserted before the AlphaFold 2 bias pointers)\n};",
        "  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off (inserted before the AlphaFold 2 bias pointers)\n"
        "  int rem_t0, rem_j0, rem_n, rem_rpu, rem_sh, rem_pad0, rem_pad1, rem_pad2;   // packed remainder tiles (h100_b200style_k1wb_rem)\n"
        "  CUtensorMap tm_zr, tm_dplr, tm_dcatr;\n};",
    )
    # producer: the x tile of a remainder tile = two unit boxes
    s = _sub(
        s,
        "        for (int kc = 0; kc < G::NKCA; ++kc) tma_load_3d(sA + kc * G::CHUNK_BYTES, &p.tm_z, barA_full, kc * G::CHUNK_CH, j0, i0);\n      }\n",
        "        if (tile >= p.rem_t0) {\n"
        "#pragma unroll\n"
        "          for (int kc = 0; kc < G::NKCA; ++kc)\n"
        "            for (int u = 0; u < 2; ++u)\n"
        "              tma_load_3d(sA + kc * G::CHUNK_BYTES + u * 8192, &p.tm_zr, barA_full, kc * G::CHUNK_CH, p.rem_j0, ((tile - p.rem_t0) * 2 + u) * p.rem_rpu);\n"
        "        } else {\n"
        "#pragma unroll\n"
        "          for (int kc = 0; kc < G::NKCA; ++kc) tma_load_3d(sA + kc * G::CHUNK_BYTES, &p.tm_z, barA_full, kc * G::CHUNK_CH, j0, i0);\n"
        "        }\n      }\n",
    )
    # consumer: token geometry of the warpgroup / thread rows
    s = _sub(
        s,
        "\n    const int iA = i0 + rowA / BJ, jA = j0 + rowA % BJ, iB = i0 + rowB / BJ, jB = j0 + rowB % BJ;\n",
        "\n    const bool remt = tile >= p.rem_t0;\n"
        "    const int ruw = (tile - p.rem_t0) * 2 + cw;                     // remainder unit of this warpgroup\n"
        "    const int ta = rowA - 64 * cw, tb = rowB - 64 * cw;\n"
        "    const int iA = remt ? ruw * p.rem_rpu + (ta >> p.rem_sh) : i0 + rowA / BJ, jA = remt ? p.rem_j0 + (ta & (p.rem_n - 1)) : j0 + rowA % BJ;\n"
        "    const int iB = remt ? ruw * p.rem_rpu + (tb >> p.rem_sh) : i0 + rowB / BJ, jB = remt ? p.rem_j0 + (tb & (p.rem_n - 1)) : j0 + rowB % BJ;\n",
    )
    s = _sub(
        s,
        "    const int iw = i0 + (64 * cw) / BJ, jw = j0 + (64 * cw) % BJ;",
        "    const int iw = remt ? ruw * p.rem_rpu : i0 + (64 * cw) / BJ, jw = remt ? p.rem_j0 : j0 + (64 * cw) % BJ;",
    )
    s = _sub(
        s,
        "  tma_load_3d(sStage + G::NCWG * 8192 + cw * 4096, &p.tm_dpl, barD_full + cw,\n              jw, iw, b * 32);",
        "  tma_load_3d(sStage + G::NCWG * 8192 + cw * 4096, remt ? &p.tm_dplr : &p.tm_dpl, barD_full + cw,\n              jw, iw, b * 32);",
    )
    s = _sub(
        s,
        "ldsm_x4_t(da[0], dpl_u + sts_off0);\nldsm_x4_t(da[1], dpl_u + sts_off1);",
        "// remainder units: the dplane tile is stored unswizzled\n"
        "const uint32_t dpl_o0 = remt ? (uint32_t)chq * 128 + (uint32_t)((2 * wiw + (idx & 1)) * 16) : sts_off0;\n"
        "ldsm_x4_t(da[0], dpl_u + dpl_o0);\nldsm_x4_t(da[1], dpl_u + dpl_o0 + 16 * 128);",
    )
    s = _sub(s, ':: "l"(&p.tm_dcat), "r"(stage_u), "r"(col), "r"(jw), "r"(iw) : "memory");', ':: "l"(remt ? &p.tm_dcatr : &p.tm_dcat), "r"(stage_u), "r"(col), "r"(jw), "r"(iw) : "memory");')
    s = _sub(s, "tma_prefetch_desc(&p.tm_dcat); tma_prefetch_desc(&p.tm_dpl);", "tma_prefetch_desc(&p.tm_dcat); tma_prefetch_desc(&p.tm_dpl); tma_prefetch_desc(&p.tm_zr); tma_prefetch_desc(&p.tm_dplr); tma_prefetch_desc(&p.tm_dcatr);")
    return s


@lru_cache(None)
def headers(base):
    names = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")
    texts = {n: T.read_header(base / n) for n in names}
    texts["tmn_kernels.cuh"] = patch(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1wb_rem_" + digest)
    for n, t in texts.items():
        T.publish_header(dest / n, t)
    return dest
