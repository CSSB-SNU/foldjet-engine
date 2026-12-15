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


def patch(source):
    head_end = source.index("template <class G, bool HAS_MASK, int LNM, bool SAVE")
    end = source.index("// ============================================================================================================ K3", head_end)
    head, body = source[:head_end], source[head_end:end]
    head = _sub(head, "  int stats_t;\n};", "  int stats_t;\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off\n};")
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
def headers(release=False):
    """The K1 headers (``K._headers(False)``, or ``K._headers_k1_release()``) with the balanced schedule; a source directory of its own."""
    import hashlib

    base = K._headers_k1_release() if release else K._headers(False)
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
    assert "ROWPAD" in source
    source = _sub(source, "  int M; int tiles;\n  const bf* ds; bf* pv; bf* gv; float* mu; float* rs; int L;\n",
                  "  int M; int tiles;\n  const bf* ds; bf* pv; bf* gv; float* mu; float* rs; int L;\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off\n")
    source = _sub(source, "TMN_DEVI uint32_t lds32(", _K3_UNIT + "TMN_DEVI uint32_t lds32(")
    loop = "for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {"
    n = source.count(loop)
    assert n in (2, 3), n  # producer (+ the weight-ring producer when WSTAGES) and the consumer
    source = source.replace(loop, "for (int it_ = 0, n_ = k3_units(p); it_ < n_; ++it_) {\n    int tile, cb0, ncb; k3_unit(p, it_, tile, cb0, ncb);")
    n = source.count("for (int cb = 0; cb < NCB; ++cb) {")
    assert n == 3 or n == 2, n
    source = source.replace("for (int cb = 0; cb < NCB; ++cb) {", "for (int cb = cb0; cb < cb0 + ncb; ++cb) {")
    source = _sub(source, "        if (cb == 0) {                                   // warp wiw", "        if (cb == cb0) {                                 // warp wiw")
    source = _sub(source, "      if (cb == 0) {\n        float* r = red", "      if (cb == cb0) {\n        float* r = red")
    assert "#if ROWPAD\n        const int c0 = 2 * tile" in source
    return source


# ------------------------------------------------------------------------------------------------------------------------------ packaged units
_UNIT_NAMES = ("tmn_kernels.cuh", "tmn_k3_wide.cuh", "tmn_sm90_unit.cuh", "common/tmn_math.cuh")


@lru_cache(None)
def unit_headers():
    """The packaged unit's header directory (``h100_sources/inference``) with the balanced K1 schedule in ``tmn_kernels.cuh``: a source
    directory of its own, put before the original on the include path of a balanced unit build (``tmn_k3_wide.cuh`` and the unit list
    include the patched file from beside themselves). A balanced K1 launch is the same kernel as the packaged one; with ``bal_s = 0`` it is
    the old schedule."""
    import hashlib

    inc = T.SOURCES / "inference"
    texts = {name: T.read_header(inc / name) for name in _UNIT_NAMES}
    texts["tmn_kernels.cuh"] = patch_unit_k3(patch(texts["tmn_kernels.cuh"]))
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("tmn_unit_balance_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


_K3U_UNIT = r"""
// ---- wave-balanced schedule (packaged K3): unit it of this CTA = (token tile, first block pair, end block pair)
struct K3Unit { int tile, p0, p1; };
TMN_DEVI K3Unit k3_unit(const K3Params& p, int it, int npairs) {
  if (p.bal_s == 0 || it < p.bal_full) return K3Unit{(int)blockIdx.x + it * (int)gridDim.x, 0, npairs};
  const int s = p.bal_s, u = (int)blockIdx.x, q = npairs / s, r = npairs % s, part = u % s;
  const int p0 = part * q + (part < r ? part : r);
  return K3Unit{p.bal_full * (int)gridDim.x + u / s, p0, p0 + q + (part < r ? 1 : 0)};
}
"""

_K3U_LOAD = """\
              if (which == 0) {
                mbar_arrive_expect_tx(barW_full + s, G::SLOTP);
#pragma unroll
                for (int kc = 0; kc < NKP; ++kc) tma_load_2d(sW + G::slot_off(s) + kc * 4096, &p.tm_wo, barW_full + s, kc * 64, BN * b);
              } else {
                mbar_arrive_expect_tx(barW_full + s, G::SLOTG);
#pragma unroll
                for (int kc = 0; kc < NKG; ++kc) tma_load_2d(sW + G::slot_off(s) + kc * 4096, &p.tm_wg, barW_full + s, kc * 64, BN * b);
              }
"""


def patch_unit_k3(source):
    """The packaged register-resident K3 (``k3_body``) with the balanced schedule: whole waves of token tiles, then the tail tiles cut into runs
    of block pairs (each run repeats the tile's LayerNorms and z / X loads). Not the split-N tile (BMT == 64: its warpgroups alternate pairs),
    not the wide K3 (``k3w_body``); the host never sets ``bal_s`` for those. The tail unit is the CTA's last: the z chunks of the pairs it
    skips are never released, which nothing waits for."""
    source = _sub(
        source,
        "                         // Np == N); 0 = N.  In the alignment padding (sizeof stays 768).\n};",
        "                         // Np == N); 0 = N.  In the alignment padding (sizeof stays 768).\n  int bal_s, bal_full;   // wave-balanced schedule (h100_b200style_balance): 0 = off\n};",
    )
    at = source.index("TMN_DEVI void k3_body(const K3Params& p) {")
    at = source.rindex("template <class G, int LNM, bool UPD = false>", 0, at)
    source = source[:at] + _K3U_UNIT + source[at:]
    source = _sub(
        source,
        "  const int n_iter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;\n  for (int i = tid; i < CZ; i += G::NTHR) { sGin[i]",
        "  const int n_iter = p.bal_s != 0\n"
        "      ? p.bal_full + ((int)blockIdx.x < (p.num_tiles - p.bal_full * (int)gridDim.x) * p.bal_s ? 1 : 0)\n"
        "      : (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;\n"
        "  for (int i = tid; i < CZ; i += G::NTHR) { sGin[i]",
    )
    source = _sub(
        source,
        "        const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;\n        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;\n        if (t_local > 0) mbar_wait(barX_empty",
        "        const int tile = k3_unit(p, t_local, NB / 2).tile;\n        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;\n        if (t_local > 0) mbar_wait(barX_empty",
    )
    old = (
        "      const uint32_t per_tile = 2u * NB;\n"
        "      const uint32_t n_w = G::W_RESIDENT ? (n_iter > 0 ? per_tile : 0u) : (uint32_t)n_iter * per_tile;\n"
    )
    new = (
        "      if (p.bal_s != 0 && !G::W_RESIDENT) {             // balanced schedule: the weight blocks of each unit, in unit order\n"
        "        uint32_t seq = 0;\n"
        "        for (int it = 0; it < n_iter; ++it) {\n"
        "          const K3Unit un = k3_unit(p, it, NB / 2);\n"
        "          for (int b = 2 * un.p0; b < 2 * un.p1; ++b) {\n"
        "            for (int which = 0; which < 2; ++which, ++seq) {\n"
        "              const int s = seq % NSLOT; const uint32_t u = seq / NSLOT;\n"
        "              if (u > 0) mbar_wait(barW_empty + s, (u - 1) & 1);\n" + _K3U_LOAD + "            }\n          }\n        }\n      }\n"
    ) + old.replace("const uint32_t n_w = G::W_RESIDENT ?", "const uint32_t n_w = (p.bal_s != 0 && !G::W_RESIDENT) ? 0u : G::W_RESIDENT ?")
    source = _sub(source, old, new)
    source = _sub(
        source,
        "    const int tile = (int)blockIdx.x + t_local * (int)gridDim.x;\n    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;\n    const int iw = ",
        "    const K3Unit un = k3_unit(p, t_local, NB / 2);\n    const int tile = un.tile;\n"
        "    // slot sequence base of this unit: a streamed ring counts the blocks of the units in order; a resident one indexes by block\n"
        "    const int sq_base = (G::W_RESIDENT || p.bal_s == 0 || t_local < p.bal_full) ? t_local * NB : p.bal_full * NB - 2 * un.p0;\n"
        "    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;\n    const int iw = ",
    )
    source = _sub(source, "((uint32_t)t_local * NB + (uint32_t)blk_of(qb))", "(uint32_t)(sq_base + blk_of(qb))", 2)
    source = _sub(source, "((uint32_t)t_local * NB + (uint32_t)(2 * P + (u >> 1)))", "(uint32_t)(sq_base + 2 * P + (u >> 1))", 2)
    source = _sub(source, "for (int P = 0; P < NB / 2; ++P) {", "for (int P = un.p0; P < un.p1; ++P) {")
    source = _sub(
        source,
        "      issue(accP0, accG0, 0); PF(9);\n#pragma unroll 1\n      for (int pq = 0; pq < NBW; pq += 2) {",
        "      issue(accP0, accG0, 2 * un.p0); PF(9);\n#pragma unroll 1\n      for (int pq = 2 * un.p0; pq < 2 * un.p1; pq += 2) {",
    )
    source = _sub(source, "if (pq + 2 < NBW) { issue(accP0, accG0, pq + 2);", "if (pq + 2 < 2 * un.p1) { issue(accP0, accG0, pq + 2);")
    return source
