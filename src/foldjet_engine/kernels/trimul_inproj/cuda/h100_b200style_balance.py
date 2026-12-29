# SPDX-License-Identifier: Apache-2.0
# Patches tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling; Apache-2.0) into a build source; modified 2026-12-15: the
# wave-balanced tile schedule of the K1 (``k1_unit``). See licenses/THIRD_PARTY_NOTICES.md.
"""The wave-balanced K1 schedule: full waves of whole tiles, then the tail tiles split over the weight blocks.

A persistent K1 gives CTA c the tiles c, c + G, c + 2 G, ... (G = the CTA count, one per SM). A call whose tile count T is not close to a
multiple of G leaves the last wave mostly idle: at the 64-token buckets (L = 192: 288 tiles of 128 tokens on 132 SMs) the kernel runs
ceil(288 / 132) = 3 waves of one tile for 2.18 waves of work, while the 128-multiples (L128 128 tiles, L256 512, L384 1152) sit within
3 % of a whole number of waves. Here the tile loop is cut in two: ``bal_full`` whole waves, and the R = T - bal_full G remaining
tiles, each cut into ``bal_s`` ranges of consecutive weight blocks (each range = every plane channel of those blocks for the tile,
the tile's LayerNorm and gate epilogue repeated per range) dealt to the first R bal_s CTAs, so the last wave is ~1 / bal_s of a tile.

Every plane element is computed by the same MMAs in the same order from the same operands: the planes (and the LN_in statistics, written
identically by the ranges of a tile) are bit-identical to the unbalanced schedule's. ``bal_s = 0`` (every caller that does not set the
two new ``K1Params`` fields) is the old schedule, and the patch is applied only to the sources of balanced builds.
"""

from functools import lru_cache

from . import _h100_runtime as T
from . import h100_b200style as K

_NAMES = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")

_UNIT = r"""
// ---- wave-balanced schedule: unit it of this CTA = (tile, first weight block, block count)
struct K1Unit { int tile, b0, nb; };
template <class P>
TMN_DEVI K1Unit k1_unit(const P& p, int it, int nblk) {
  if (p.bal_s == 0 || it < p.bal_full) return K1Unit{(int)blockIdx.x + it * (int)gridDim.x, 0, nblk};
  const int s = p.bal_s, u = (int)blockIdx.x, np = nblk / 2, q = np / s, r = np % s, part = u % s;
  return K1Unit{p.bal_full * (int)gridDim.x + u / s, 2 * (part * q + (part < r ? part : r)), 2 * (q + (part < r ? 1 : 0))};
}
"""


def _sub(src, old, new, count=1):
    assert src.count(old) == count, (old, src.count(old))
    return src.replace(old, new)


def drop_af2_bias_fields(source):
    """The AlphaFold 2 ``K1Params.bias_g`` / ``bias_p`` pointers (design, BIAS instantiations only) sit in the 512-byte struct's alignment
    padding after ``stats_t``.  The patched K1 builds (wave-balanced, dynamic ring, masked-row skipping) add their own fields after
    ``stats_t`` and never instantiate BIAS (the body reads the pointers only under ``if constexpr (BIAS)``), so they drop them: the
    layout the host packs stays the one these patches always had.  Idempotent."""
    tag = "  // AlphaFold 2 (BIAS instantiations only; nullptr in every other build)"
    if tag not in source:
        return source
    start = source.index(tag)
    last = "  const float* bias_g; const float* bias_p;\n"
    end = source.index(last, start) + len(last)
    return source[:start] + source[end:]


def patch(source):
    head_end = source.index("template <class G, bool HAS_MASK, int LNM, bool SAVE")
    end = source.index("// ============================================================================================================ K3", head_end)
    head, body = source[:head_end], source[head_end:end]
    head = drop_af2_bias_fields(head)
    head = _sub(head, "  int stats_t;\n", "  int stats_t;\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off (inserted before the AlphaFold 2 bias pointers)\n")
    body = _sub(
        body,
        "  const int n_iter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;     // tiles blockIdx.x + it * gridDim.x\n",
        "  const int n_iter = p.bal_s != 0\n"
        "      ? p.bal_full + ((int)blockIdx.x < (p.num_tiles - p.bal_full * (int)gridDim.x) * p.bal_s ? 1 : 0)\n"
        "      : (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;     // tiles blockIdx.x + it * gridDim.x\n"
        "  static_assert(G::SCHED != 6, \"the balanced schedule runs the non-ring producers\");\n",
    )
    body = _sub(body, "        const int tile = (int)blockIdx.x + it * (int)gridDim.x;\n", "        const int tile = k1_unit(p, it, NBLK).tile;\n")
    old = (
        "      const uint32_t per_tile = (uint32_t)(NBLK * SPB);\n"
        "      const uint32_t n_w = G::W_RESIDENT ? (n_iter > 0 ? per_tile : 0u) : (uint32_t)n_iter * per_tile;\n"
        "      for (uint32_t w_iter = 0; w_iter < n_w; ++w_iter) {\n"
    )
    new = (
        "      if (p.bal_s != 0 && !G::W_RESIDENT) {             // balanced schedule: the weight blocks of each unit, in unit order\n"
        "        uint32_t w_iter = 0;\n"
        "        for (int it = 0; it < n_iter; ++it) {\n"
        "          const K1Unit un = k1_unit(p, it, NBLK);\n"
        "          for (int b = un.b0; b < un.b0 + un.nb; ++b) {\n"
        "            for (int h = 0; h < SPB; ++h, ++w_iter) {\n"
        "              const int s = w_iter % NSLOT; const uint32_t u = w_iter / NSLOT;\n"
        "              if (u > 0) mbar_wait(barW_empty + s, (u - 1) & 1);\n"
        "              mbar_arrive_expect_tx(barW_full + s, SLOT_BYTES);\n"
        "              k1_load_weight_slot<G>(p, sW + s * SLOT_BYTES, barW_full + s, h, b);\n"
        "            }\n"
        "          }\n"
        "        }\n"
        "      }\n"
    ) + old.replace(
        "const uint32_t n_w = G::W_RESIDENT ?",
        "const uint32_t n_w = (p.bal_s != 0 && !G::W_RESIDENT) ? 0u : G::W_RESIDENT ?",
    )
    body = _sub(body, old, new)
    # consumer: the unit of this tile iteration
    body = _sub(
        body,
        "    const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;\n    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;\n    if (t_local == n_iter - 1",
        "    const K1Unit un = k1_unit(p, t_local, NBLK);\n    const int tile = un.tile;\n    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;\n"
        "    if (G::W_RESIDENT && p.bal_s != 0) w_iter = (w_iter / (uint32_t)(NBLK * SPB)) * (uint32_t)(NBLK * SPB) + (uint32_t)(un.b0 * SPB);\n"
        "    if (t_local == n_iter - 1",
    )
    body = _sub(body, "b == K1OFF - 1 && wiw == 0", "b == un.b0 + K1OFF - 1 && wiw == 0")
    if "(t_local * NBLK + b) & 1" in head + body:   # the backward front (k1wb, h100_b200style._headers(True)): the dplane barrier parity counts the loads of this CTA
        body = _sub(
            body,
            "(t_local * NBLK + b) & 1",
            "((t_local < p.bal_full || p.bal_s == 0 ? t_local : p.bal_full) * NBLK + (b - un.b0)) & 1",
        )
    body = _sub(
        body,
        "#pragma unroll 1\n      for (int b = 0; b < NBLK; ++b, w_iter += SPB) {",
        "#pragma unroll 1\n      for (int b = un.b0; b < un.b0 + un.nb; ++b, w_iter += SPB) {",
    )
    body = _sub(
        body,
        "#pragma unroll 1\n    for (int b = 0; b < NBLK; b += 2, w_iter += 2 * SPB) {",
        "#pragma unroll 1\n    for (int b = un.b0; b < un.b0 + un.nb; b += 2, w_iter += 2 * SPB) {",
    )
    body = _sub(body, "      if (b + 2 < NBLK) { issue_block(acc0, w_iter + 2 * SPB);", "      if (b + 2 < un.b0 + un.nb) { issue_block(acc0, w_iter + 2 * SPB);")
    return head + _UNIT + body + source[end:]


@lru_cache(None)
def headers(release=False, backward=False):
    """The K1 headers (``K._headers(False)``, or ``K._headers_k1_release()``; ``backward``: ``K._headers(True)``, the dplane-epilogue front k1wb)
    with the balanced schedule; a source directory of its own."""
    import hashlib

    base = K._headers_k1_release() if release else K._headers(backward)
    texts = {name: T.read_header(base / name) for name in _NAMES}
    texts["tmn_kernels.cuh"] = patch(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_balance_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


def plan(tiles, grid, parts):
    """(bal_s, bal_full) for a launch of ``tiles`` tiles on ``grid`` persistent CTAs whose tile splits into ``parts`` equal pieces (K1: the
    pairs of weight blocks, K3: the column blocks), or (0, 0) when the last wave is full enough (or cannot be split): whole waves first,
    the R remaining tiles cut into floor(grid / R) pieces each."""
    if tiles <= 0 or grid <= 0:
        return 0, 0
    full = tiles // grid
    rest = tiles - full * grid
    if rest == 0:
        return 0, 0
    s = min(parts, grid // rest)
    if s < 2:
        return 0, 0
    return s, full


# ------------------------------------------------------------------------------------------------------------------------------ K3
_K3_UNIT = r"""
// ---- wave-balanced schedule: unit it of this CTA = (token tile, first column block, column block count)
TMN_DEVI int k3_units(const Params& p) {
  return p.bal_s != 0 ? p.bal_full + ((int)blockIdx.x < (p.tiles - p.bal_full * (int)gridDim.x) * p.bal_s ? 1 : 0)
                      : (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
}
TMN_DEVI void k3_unit(const Params& p, int it, int& tile, int& cb0, int& ncb) {
  if (p.bal_s == 0 || it < p.bal_full) { tile = (int)blockIdx.x + it * (int)gridDim.x; cb0 = 0; ncb = NCB; return; }
  const int s = p.bal_s, u = (int)blockIdx.x, q = NCB / s, r = NCB % s, part = u % s;
  tile = p.bal_full * (int)gridDim.x + u / s;
  cb0 = part * q + (part < r ? part : r);
  ncb = q + (part < r ? 1 : 0);
}
"""


def patch_k3(source):
    """k3.cu (b200style) with the balanced schedule: whole waves of token tiles, then the tail tiles cut into runs of column blocks
    (each run computes the tile's output-LN statistics in its first block). Not ROWPAD, no K3_XSPF."""
    source = _sub(source, "int M; int tiles;\n  const bf* ds; bf* pv; bf* gv; float* mu; float* rs; int L;\n",
                  "int M; int tiles;\n  const bf* ds; bf* pv; bf* gv; float* mu; float* rs; int L;\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off\n")
    source = _sub(source, "TMN_DEVI uint32_t lds32(", _K3_UNIT + "TMN_DEVI uint32_t lds32(")
    loop = "for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {"
    n = source.count(loop)
    assert n in (2, 3), n  # producer (+ the weight-ring producer when WSTAGES) and the consumer
    source = source.replace(loop, "for (int it_ = 0, n_ = k3_units(p); it_ < n_; ++it_) {\n    int tile, cb0, ncb; k3_unit(p, it_, tile, cb0, ncb);")
    n = source.count("for (int cb = 0; cb < NCB; ++cb) {")
    assert n == 3 or n == 2, n
    source = source.replace("for (int cb = 0; cb < NCB; ++cb) {", "for (int cb = cb0; cb < cb0 + ncb; ++cb) {")
    import re

    source, n = re.subn(r"if\s*\(cb\s*==\s*0\)", "if (cb == cb0)", source)   # the tile's output-LN statistics: each run computes its own
    assert n == 2, n
    if "#if ROWPAD" in source:   # k3.cu: the ROWPAD branch (not compiled here) indexes by tile only
        assert "#if ROWPAD\n        const int c0 = 2 * tile" in source or "tp_item(p, 2 * tile, i0, j0, t0)" in source   # (the tail-packed ROWPAD form, h100_b200style_tailpack)
    return source


# ------------------------------------------------------------------------------------------------------------------------------ k1ssregtune (D512)
_SS_UNIT = r"""
// ---- wave-balanced schedule: unit i of this CTA = (tile, first n-block, block count)
struct K1Unit { int tile, b0, nb; };
TMN_DEVI K1Unit k1u(const Params& p, int i) {
  if (p.bal_s == 0 || i < p.bal_full) return K1Unit{(int)blockIdx.x + i * (int)gridDim.x, 0, NB};
  const int s = p.bal_s, u = (int)blockIdx.x, q = NB / s, r = NB % s, part = u % s;
  return K1Unit{p.bal_full * (int)gridDim.x + u / s, part * q + (part < r ? part : r), q + (part < r ? 1 : 0)};
}
"""


def patch_ss(source):
    """k1ssregtune.cu (the D512 shared-resident forward front) with the balanced schedule: whole waves of 128-token tiles, then the tail tiles
    cut into runs of n128 weight blocks (each run repeats the tile's LayerNorm). Forward only (not BACKWARD, not F8PLANES)."""
    source = _sub(source, "#endif\n};\nTMN_DEVI uint32_t read_word", "#endif\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off\n};\n" + _SS_UNIT + "TMN_DEVI uint32_t read_word")
    source = _sub(
        source,
        "  const int ni = (p.tiles - blockIdx.x + gridDim.x - 1) / gridDim.x;\n",
        "  static_assert(!BACKWARD && !F8PLANES, \"the balanced front is the plain forward\");\n"
        "  const int ni = p.bal_s != 0\n"
        "      ? p.bal_full + ((int)blockIdx.x < (p.tiles - p.bal_full * (int)gridDim.x) * p.bal_s ? 1 : 0)\n"
        "      : (p.tiles - blockIdx.x + gridDim.x - 1) / gridDim.x;\n",
    )
    source = _sub(source, "        const int tok = (blockIdx.x + i * gridDim.x) * MT;\n", "        const int tok = k1u(p, i).tile * MT;\n")
    old = (
        "      for (int i = 0; i < ni * NB * KB; ++i) {\n"
        "        const int slot = i % NS, phase = i / NS;\n"
        "        if (phase) mbar_wait(we + slot, (phase - 1) & 1);\n"
        "        mbar_arrive_expect_tx(wf + slot, SLOT);\n"
        "        tma_load_2d(sw + slot * SLOT, &p.w, wf + slot, (i % KB) * 64, ((i / KB) % NB) * BN);\n"
        "      }\n"
    )
    new = (
        "      if (p.bal_s != 0) {                               // the weight blocks of each unit, in unit order\n"
        "        int i = 0;\n"
        "        for (int u = 0; u < ni; ++u) {\n"
        "          const K1Unit un = k1u(p, u);\n"
        "          for (int b = un.b0; b < un.b0 + un.nb; ++b) {\n"
        "            for (int k = 0; k < KB; ++k, ++i) {\n"
        "              const int slot = i % NS, phase = i / NS;\n"
        "              if (phase) mbar_wait(we + slot, (phase - 1) & 1);\n"
        "              mbar_arrive_expect_tx(wf + slot, SLOT);\n"
        "              tma_load_2d(sw + slot * SLOT, &p.w, wf + slot, k * 64, b * BN);\n"
        "            }\n"
        "          }\n"
        "        }\n"
        "      } else\n"
    ) + old
    source = _sub(source, old, new)
    source = _sub(source, "    const int tok0 = (blockIdx.x + ti * gridDim.x) * MT;\n", "    const K1Unit un = k1u(p, ti);\n    const int tok0 = un.tile * MT;\n")
    source = _sub(source, "    for (int block = 0; block < NB; ++block) {\n", "    for (int block = un.b0; block < un.b0 + un.nb; ++block) {\n")
    return source


# ------------------------------------------------------------------------------------------------------------------------------ K1 ring (schedule 6)
def patch_ring(source):
    """``patch`` for the ring schedule (D256 direct K1: z chunks and weight blocks stream through one ring): the producer walks the units of
    this CTA (a z group, then the unit's weight blocks), so a tail tile cut into runs of weight-block pairs streams only its own blocks."""
    source = patch(source)
    source = _sub(source, '  static_assert(G::SCHED != 6, "the balanced schedule runs the non-ring producers");\n', "")
    old_head = (
        "        const uint32_t groups = (uint32_t)(1 + NBLK);\n"
        "        const uint32_t per_tile_slots = (uint32_t)(G::NKCA + NBLK * SPB);\n"
        "        const uint32_t n_g = (uint32_t)n_iter * groups;\n"
        "        for (uint32_t g = 0; g < n_g; ++g) {\n"
        "          const uint32_t r = g % groups;\n"
        "          const uint32_t w0 = (g / groups) * per_tile_slots + (r == 0 ? 0u : (uint32_t)G::NKCA + (r - 1) * (uint32_t)SPB);\n"
    )
    new_head = (
        "        static_assert(G::NKCA == SPB && !TMN_K1_F8C, \"balanced ring: z groups and weight groups are the same size\");\n"
        "        uint32_t g_all = 0;\n"
        "        for (int it_ = 0; it_ < n_iter; ++it_) {\n"
        "        const K1Unit un_ = k1_unit(p, it_, NBLK);\n"
        "        for (uint32_t r = 0; r <= (uint32_t)un_.nb; ++r) {\n"
        "          const uint32_t w0 = (g_all++) * (uint32_t)SPB;\n"
    )
    source = _sub(source, old_head, new_head)
    source = _sub(source, "            const int tile = (int)blockIdx.x + (int)(g / groups) * (int)gridDim.x;\n", "            const int tile = un_.tile;\n")
    source = _sub(source, "((int)(r - 1) * SPB + j)", "((un_.b0 + (int)r - 1) * SPB + j)", count=source.count("((int)(r - 1) * SPB + j)"))
    # close the extra loop: the ring branch ends with the three-way if / else chain's closing brace of the for loop
    tail = "            for (int j = 1; j < SPB; ++j) mbar_arrive(barW_full + s0 + j);\n          }\n        }\n      } else {\n        __trap();"
    source = _sub(source, tail, "            for (int j = 1; j < SPB; ++j) mbar_arrive(barW_full + s0 + j);\n          }\n        }\n        }\n      } else {\n        __trap();")
    return source


@lru_cache(None)
def headers_ring(release=False):
    """``headers`` with the ring-schedule balanced K1 (``patch_ring``); a source directory of its own (the existing ``headers`` keys stay)."""
    import hashlib

    base = K._headers_k1_release() if release else K._headers(False)
    texts = {name: T.read_header(base / name) for name in _NAMES}
    texts["tmn_kernels.cuh"] = patch_ring(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_balance_ring_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


# ------------------------------------------------------------------------------------------------------------------------------ stats_t (non-FP8)
def patch_stats_t(source):
    """The LN_in statistics of the transposed-read K1 stored at the swapped pair token (``K1Params.stats_t``) in a non-FP8 build too
    (``-DTMN_K1_STATS_T=1``): the single-direction incoming call reads the pair transposed (planes in the outgoing, K-major form) and K3
    reads its statistics at its own (i, j)."""
    return _sub(source, "#if TMN_K1_F8\n        if (p.stats_t != 0) {", "#if TMN_K1_F8 || TMN_K1_STATS_T\n        if (p.stats_t != 0) {")


@lru_cache(None)
def headers_st(bal=False, release=False):
    """The K1 headers (plain, or wave-balanced when ``bal``) with ``patch_stats_t``; a source directory of its own."""
    import hashlib

    base = K._headers_k1_release() if release else K._headers(False)
    texts = {name: T.read_header(base / name) for name in _NAMES}
    src = texts["tmn_kernels.cuh"]
    texts["tmn_kernels.cuh"] = patch_stats_t(patch(src) if bal else src)
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_statst_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


# ------------------------------------------------------------------------------------------------------------------------------ k1sssave (D512 training)
def patch_sssave(source):
    """k1sssave.cu (the D512 shared-resident front of the training forward, ``BACKWARD`` 0: planes, LN_in statistics, the normalised input; and the
    backward front, ``BACKWARD`` 1: dcat) with the balanced schedule: whole waves of 128-token tiles, then the tail tiles cut into runs of n128
    weight blocks (each run repeats the tile's LayerNorm, the statistics and the normalised input it stores are the same bytes in every run). The
    dplane barrier parity of the backward counts the loads of the CTA's own units."""
    source = _sub(source, "  int M, L, tiles, emit_xn;\n};", "  int M, L, tiles, emit_xn;\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off\n};\n" + _SS_UNIT)
    source = _sub(
        source,
        "  const int ni = (p.tiles - blockIdx.x + gridDim.x - 1) / gridDim.x;\n",
        "  const int ni = p.bal_s != 0\n"
        "      ? p.bal_full + ((int)blockIdx.x < (p.tiles - p.bal_full * (int)gridDim.x) * p.bal_s ? 1 : 0)\n"
        "      : (p.tiles - blockIdx.x + gridDim.x - 1) / gridDim.x;\n",
    )
    source = _sub(source, "        const int tok = (blockIdx.x + i * gridDim.x) * MT;\n", "        const int tok = k1u(p, i).tile * MT;\n")
    old = (
        "      for (int i = 0; i < ni * NB * KB; ++i) {\n"
        "        const int slot = i % NS, phase = i / NS;\n"
        "        if (phase) mbar_wait(we + slot, (phase - 1) & 1);\n"
        "        mbar_arrive_expect_tx(wf + slot, SLOT);\n"
        "        tma_load_2d(sw + slot * SLOT, &p.w, wf + slot, (i % KB) * 64, ((i / KB) % NB) * BN);\n"
        "      }\n"
    )
    new = (
        "      if (p.bal_s != 0) {                               // the weight blocks of each unit, in unit order\n"
        "        int i = 0;\n"
        "        for (int u = 0; u < ni; ++u) {\n"
        "          const K1Unit un = k1u(p, u);\n"
        "          for (int b = un.b0; b < un.b0 + un.nb; ++b) {\n"
        "            for (int k = 0; k < KB; ++k, ++i) {\n"
        "              const int slot = i % NS, phase = i / NS;\n"
        "              if (phase) mbar_wait(we + slot, (phase - 1) & 1);\n"
        "              mbar_arrive_expect_tx(wf + slot, SLOT);\n"
        "              tma_load_2d(sw + slot * SLOT, &p.w, wf + slot, k * 64, b * BN);\n"
        "            }\n"
        "          }\n"
        "        }\n"
        "      } else\n"
    ) + old
    source = _sub(source, old, new)
    source = _sub(source, "    const int tok0 = (blockIdx.x + ti * gridDim.x) * MT;\n", "    const K1Unit un = k1u(p, ti);\n    const int tok0 = un.tile * MT;\n")
    source = _sub(source, "    for (int block = 0; block < NB; ++block) {\n", "    for (int block = un.b0; block < un.b0 + un.nb; ++block) {\n")
    source = _sub(source, "if (stelect && (block || ti)) tma_store_wait_read<0>();", "if (stelect && (block != un.b0 || ti)) tma_store_wait_read<0>();")
    source = _sub(
        source,
        "mbar_wait(df+di, ((ti*NB+block)*(NP/64)+part)&1);",
        "mbar_wait(df+di, ((((ti < p.bal_full || p.bal_s == 0) ? ti : p.bal_full)*NB+(block-un.b0))*(NP/64)+part)&1);",
    )
    return source


# ------------------------------------------------------------------------------------------------------------------------------ K1 ring, dynamic tiles
def patch_ring_dyn(source):
    """The ring-schedule K1 (D256 direct, schedule 6) with a dynamic tile scheduler: the CTA's first tile is ``blockIdx.x`` and every further tile
    is claimed from a per-launch counter (``K1Params.dyn_lo`` / ``dyn_hi``: its address, zero-initialised by the caller) by the producer, which
    hands the tile number to the consumer warpgroups through a small shared-memory queue completed by the first z slot's barrier (tile -1: no
    more work). The planes are the same MMAs on the same operands as the static loop's (the tile only decides which tokens a CTA computes), so
    they are bit-identical; the CTAs that finish early take the tail tiles."""
    source = drop_af2_bias_fields(source)
    source = _sub(source, "  int stats_t;\n", "  int stats_t;\n  int dyn_lo, dyn_hi;   // dynamic tile scheduler (h100_b200style_balance.patch_ring_dyn): address of the claim counter\n")
    source = _sub(
        source,
        '  static_assert((G::NBAR + 1) * 8 <= G::SMEM_BAR, "barrier area");\n',
        '  static_assert((G::NBAR + 1) * 8 + 32 <= G::SMEM_BAR, "barrier area");\n'
        "  volatile int* sTile = reinterpret_cast<volatile int*>(bars + G::NBAR + 1);   // dynamic scheduler: tile queue [8]\n",
    )
    old_head = (
        "        const uint32_t groups = (uint32_t)(1 + NBLK);\n"
        "        const uint32_t per_tile_slots = (uint32_t)(G::NKCA + NBLK * SPB);\n"
        "        const uint32_t n_g = (uint32_t)n_iter * groups;\n"
        "        for (uint32_t g = 0; g < n_g; ++g) {\n"
        "          const uint32_t r = g % groups;\n"
        "          const uint32_t w0 = (g / groups) * per_tile_slots + (r == 0 ? 0u : (uint32_t)G::NKCA + (r - 1) * (uint32_t)SPB);\n"
    )
    new_head = (
        "        const uint32_t groups = (uint32_t)(1 + NBLK);\n"
        "        const uint32_t per_tile_slots = (uint32_t)(G::NKCA + NBLK * SPB);\n"
        "        int* const dyn_ctr_ = reinterpret_cast<int*>(((unsigned long long)(unsigned)p.dyn_hi << 32) | (unsigned long long)(unsigned)p.dyn_lo);\n"
        "        for (uint32_t it_ = 0; ; ++it_) {\n"
        "          const int tile_ = it_ == 0 ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(dyn_ctr_, 1);\n"
        "          {\n"
        "            const uint32_t wq = it_ * per_tile_slots; const int sq = (int)(wq % NSLOT); const uint32_t uq = wq / NSLOT;\n"
        "            if (uq > 0) { for (int j = 0; j < G::NKCA; ++j) mbar_wait(barW_empty + sq + j, (uq - 1) & 1); }\n"
        "            sTile[it_ & 7] = tile_ < p.num_tiles ? tile_ : -1;\n"
        "            if (tile_ >= p.num_tiles) { mbar_arrive(barW_full + sq); break; }\n"
        "          }\n"
        "          for (uint32_t r = 0; r < groups; ++r) {\n"
        "          const uint32_t w0 = it_ * per_tile_slots + (r == 0 ? 0u : (uint32_t)G::NKCA + (r - 1) * (uint32_t)SPB);\n"
    )
    source = _sub(source, old_head, new_head)
    source = _sub(source, "            const int tile = (int)blockIdx.x + (int)(g / groups) * (int)gridDim.x;\n", "            const int tile = tile_;\n")
    tail = "            for (int j = 1; j < SPB; ++j) mbar_arrive(barW_full + s0 + j);\n          }\n        }\n      } else {\n        __trap();"
    source = _sub(source, tail, "            for (int j = 1; j < SPB; ++j) mbar_arrive(barW_full + s0 + j);\n          }\n        }\n        }\n      } else {\n        __trap();")
    k3_at = source.index("// ============================================================================================================ K3")
    head, k3 = source[:k3_at], source[k3_at:]
    head = _sub(
        head,
        "  for (int t_local = 0; t_local < n_iter; ++t_local) {\n    const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;\n",
        "  for (int t_local = 0; ; ++t_local) {\n"
        "    mbar_wait(barW_full + (int)(w_iter % NSLOT), (w_iter / NSLOT) & 1u);   // the tile's first z slot: its queue entry is written\n"
        "    const int tile = sTile[t_local & 7];\n"
        "    if (tile < 0) break;\n",
    )
    return head + k3


@lru_cache(None)
def headers_ring_dyn(release=False):
    """The K1 headers with ``patch_ring_dyn``; a source directory of its own (the existing ``headers`` keys stay)."""
    import hashlib

    base = K._headers_k1_release() if release else K._headers(False)
    texts = {name: T.read_header(base / name) for name in _NAMES}
    texts["tmn_kernels.cuh"] = patch_ring_dyn(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_dyn_ring_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest
