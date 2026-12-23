# SPDX-License-Identifier: Apache-2.0
# Patches b200style/k3.cu (Apache-2.0; built on tmn_kernels.cuh, Anthropic, uplifting-biomolecular-modeling) into the build source.
# See licenses/THIRD_PARTY_NOTICES.md.
"""Tail-packed work items of the any-L (ROWPAD) inference K3.

The ROWPAD K3 walks 64-token chunks of one pair row, CJ = ceil(L / 64) per row. At L % 64 == 16 (or 32) the last chunk of every row
holds 16 (32) real tokens, but it costs a whole 64-token warpgroup work item (a full gate + projection MMA pass, 64-row operand
tiles). Tail packing makes the work items of the CTA schedule

    id < F = rows (CJ - 1)            the full chunks, row-major (pair row id / (CJ - 1), tokens 64 (id % (CJ - 1)) ..)
    id >= F                           a packed tail item: G = 64 / tw pair rows x the tw tail tokens (tw = L - 64 (CJ - 1))

so one work item is 64 tokens either way (a warpgroup's M = 64). A packed item loads / stores through four extra TMA maps whose box is
[tw tokens][G rows] (token m of the tile = row m / tw, column m % tw): the shared-memory tile is the same [64 tok][128 B] image, so the
MMAs, the LN_out statistics and the epilogue are unchanged; only the token -> (row, column) map of the statistics loads differs.
Values per token are identical to the unpacked schedule (the same products in the same order): y is bit-identical.
"""


def tail_geometry(n):
    """(tw, G) of a row length n with a packable tail (tw in {16, 32}, n a multiple of 16), else None."""
    tw = n - 64 * ((n - 1) // 64)
    if n % 16 or tw not in (16, 32) or n < 64:
        return None
    return tw, 64 // tw


def counts(rows, n):
    """(F, items, tiles): full chunks, work items including the packed tail items, CTA tiles (two items each)."""
    tw, g = tail_geometry(n)
    full = rows * ((n - 1) // 64)
    items = full + -(-rows // g)
    return full, items, -(-items // 2)


def patch_k3(body):
    def sub(old, new, count=1):
        nonlocal body
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)

    sub("  CUtensorMap tri, xa, wp, wg, xm, ym;\n", "  CUtensorMap tri, xa, wp, wg, xm, ym;\n  CUtensorMap tri_t, xa_t, xm_t, ym_t;   // tail-packed boxes [tw][G] (h100_b200style_tailpack)\n")
    sub("#if ROWPAD\n  int Np, CJ;\n#endif\n", "#if ROWPAD\n  int Np, CJ;\n  int TF, TG;   // tail packing: the full chunks, the pair rows per packed tail item\n#endif\n")
    helper = (
        "// work item id -> (pair row, first token, packed tail item)\n"
        "TMN_DEVI void tp_item(const Params& p, int id, int& row, int& col, bool& tl) {\n"
        "  tl = id >= p.TF;\n"
        "  if (!tl) { row = id / (p.CJ - 1); col = (id % (p.CJ - 1)) * 64; }\n"
        "  else { row = (id - p.TF) * p.TG; col = (p.CJ - 1) * 64; }\n"
        "}\n"
        "// token m of an item -> flat pair-token index of the (mean, rstd) table, false when the token is outside the pair\n"
        "TMN_DEVI bool tp_tok(const Params& p, bool tl, int row, int col, int m, size_t& ix) {\n"
        "  int r = row, c = col + m;\n"
        "  if (tl) { const int tw = 64 / p.TG; r = row + m / tw; c = col + m % tw; }\n"
        "  ix = (size_t)r * p.L + c;\n"
        "  return r < p.M && c < p.L;\n"
        "}\n\n"
    )
    sub("TMN_DEVI uint32_t lds32(uint32_t a)", helper + "TMN_DEVI uint32_t lds32(uint32_t a)")
    sub(
        "        const int c0 = 2 * tile, c1 = c0 + 1;\n"
        "        const int i0 = c0 / p.CJ, j0 = (c0 % p.CJ) * 64, i1 = c1 / p.CJ, j1 = (c1 % p.CJ) * 64;\n",
        "        int i0, j0, i1, j1; bool t0, t1;\n        tp_item(p, 2 * tile, i0, j0, t0); tp_item(p, 2 * tile + 1, i1, j1, t1);\n",
    )
    sub(
        "              tma_load_3d(a, &p.xa, full + s, kc * 64, j0, i0);\n              tma_load_3d(a + 8192, &p.xa, full + s, kc * 64, j1, i1);\n",
        "              tma_load_3d(a, t0 ? &p.xa_t : &p.xa, full + s, kc * 64, j0, i0);\n              tma_load_3d(a + 8192, t1 ? &p.xa_t : &p.xa, full + s, kc * 64, j1, i1);\n",
    )
    sub(
        "              tma_load_3d(a, &p.tri, full + s, j0, i0, k * 64);\n              tma_load_3d(a + 8192, &p.tri, full + s, j1, i1, k * 64);\n",
        "              if (t0) tma_load_3d(a, &p.tri_t, full + s, j0, k * 64, i0); else tma_load_3d(a, &p.tri, full + s, j0, i0, k * 64);\n              if (t1) tma_load_3d(a + 8192, &p.tri_t, full + s, j1, k * 64, i1); else tma_load_3d(a + 8192, &p.tri, full + s, j1, i1, k * 64);\n",
    )
    sub("tma_prefetch_desc(&p.xm); tma_prefetch_desc(&p.ym);\n", "tma_prefetch_desc(&p.xm); tma_prefetch_desc(&p.ym);\n    tma_prefetch_desc(&p.tri_t); tma_prefetch_desc(&p.xa_t); tma_prefetch_desc(&p.xm_t); tma_prefetch_desc(&p.ym_t);\n")
    # consumer
    sub(
        "  for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {\n    const int tok0 = tile * MT + 64 * w;\n#if ROWPAD\n    const int ci = (2 * tile + w) / p.CJ, cj = ((2 * tile + w) % p.CJ) * 64;   // this warpgroup's chunk: pair row ci, tokens cj .. cj + 63\n",
        "  // the tile body is instantiated once for a packed tail item and once for a full chunk (tl is a constant inside: no runtime swizzle / descriptor selection)\n"
        "  auto run_tile = [&](auto TLC, int tile, int ci, int cj, int cb0, int ncb) {\n    constexpr bool tl = decltype(TLC)::value;\n    const int tok0 = tile * MT + 64 * w;\n#if ROWPAD\n",
    )
    sub(
        "      if (ci < p.M && cj + rowA < p.L) xsA = ldg64f(p.xs + 2 * ((size_t)ci * p.L + cj + rowA));   // ROWPAD: M = pair rows (B L, b-major)\n"
        "      if (ci < p.M && cj + rowB < p.L) xsB = ldg64f(p.xs + 2 * ((size_t)ci * p.L + cj + rowB));\n",
        "      size_t ixa, ixb;\n      if (tp_tok(p, tl, ci, cj, rowA, ixa)) xsA = ldg64f(p.xs + 2 * ixa);\n      if (tp_tok(p, tl, ci, cj, rowB, ixb)) xsB = ldg64f(p.xs + 2 * ixb);\n",
    )
    sub(
        "    const int cii = (2 * tl + w) / p.CJ, cjj = ((2 * tl + w) % p.CJ) * 64;\n"
        "    if (cii < p.M && cjj + rowA < p.L) oa = ldg64f(p.xs + 2 * ((size_t)cii * p.L + cjj + rowA));\n"
        "    if (cii < p.M && cjj + rowB < p.L) ob = ldg64f(p.xs + 2 * ((size_t)cii * p.L + cjj + rowB));\n",
        "    int cii, cjj; bool tll;\n    tp_item(p, 2 * tl + w, cii, cjj, tll);\n    size_t ixa, ixb;\n"
        "    if (tp_tok(p, tll, cii, cjj, rowA, ixa)) oa = ldg64f(p.xs + 2 * ixa);\n    if (tp_tok(p, tll, cii, cjj, rowB, ixb)) ob = ldg64f(p.xs + 2 * ixb);\n",
    )
    sub(
        "          for (int j = 0; j < BN / 64; ++j) tma_load_3d(xcur + j * 8192, &p.xm, xbar, cbi * BN + 64 * j, cj, ci);\n",
        "          for (int j = 0; j < BN / 64; ++j) tma_load_3d(xcur + j * 8192, tl ? &p.xm_t : &p.xm, xbar, cbi * BN + 64 * j, cj, ci);\n",
    )
    sub(
        "        for (int j = 0; j < BN / 64; ++j) tma_store_3d(&p.ym, xcur + j * 8192, cb * BN + 64 * j, cj, ci);\n",
        "        for (int j = 0; j < BN / 64; ++j) tma_store_3d(tl ? &p.ym_t : &p.ym, xcur + j * 8192, cb * BN + 64 * j, cj, ci);\n",
    )
    sub(
        "  }\n  if (elect) tma_store_wait_all();\n}",
        "  };\n  for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {\n    int ci, cj; bool tl0;\n    tp_item(p, 2 * tile + w, ci, cj, tl0);\n"
        "    if (tl0) run_tile(std::true_type{}, tile, ci, cj, 0, NCB); else run_tile(std::false_type{}, tile, ci, cj, 0, NCB);\n  }\n  if (elect) tma_store_wait_all();\n}",
    )
    sub("#include \"tmn_kernels.cuh\"\n", "#include <type_traits>\n#include \"tmn_kernels.cuh\"\n")
    helper2 = (
        "TMN_DEVI uint64_t tp_desc(uint32_t a, int q, bool tl, int tg) {   // the MN-major tri operand: 128B-swizzled chunks, or the packed tail (tg rows x 64 / tg tokens, swizzle 128 / tg bytes)\n"
        "  if (!tl) return smem_desc(a + 2048 * q, 16, 1024, 1);\n"
        "  const uint32_t S = 128 / tg;\n"
        "  return smem_desc(a + 16 * S * q, 64 * S, 8 * S, tg == 4 ? 3 : 2);\n"
        "}\n"
        "TMN_DEVI uint32_t tp_lds(uint32_t a, int r, int lane, bool tl, int tg) {   // channel row r, tokens 2 lane, 2 lane + 1 of the chunk\n"
        "  if (!tl) return lds32(a + swz128(r, 4 * lane));\n"
        "  const int S = 128 / tg, tw = 64 / tg, tok = 2 * lane;\n"
        "  uint32_t off = (tok / tw) * (64 * S) + r * S + (tok % tw) * 2;\n"
        "  off ^= tg == 4 ? (((off >> 7) & 1u) << 4) : (((off >> 7) & 3u) << 4);\n"
        "  return lds32(a + off);\n"
        "}\n"
    )
    sub("smem_desc(a + 2048 * q, 16, 1024, 1)", "tp_desc(a, q, tl, p.TG)")
    sub("template <int TA> TMN_DEVI void mma_n(", helper2 + "template <int TA> TMN_DEVI void mma_n(")
    sub("lds32(a + swz128(0, 4 * lane))", "tp_lds(a, 0, lane, tl, p.TG)", 2)
    sub("lds32(a + swz128(16 * wiw + c, 4 * lane))", "tp_lds(a, 16 * wiw + c, lane, tl, p.TG)", 1)
    sub("#if K3_DESC\n        { const uint64_t da", "#if K3_DESC\n        static_assert(false, \"tail packing: K3_DESC unsupported\");\n        { const uint64_t da", 2)
    return body


# ---------------------------------------------------------------------------------------------------------------------------------- K1
def k1_counts(rows, n, bi, bj):
    """(tiles, F, tiles_j, g, tail_j0): the tail-packed tile count of the K1 (bi x bj tiles; the ragged last column chunk of every row group
    becomes tiles of g = bi bj / tw pair rows x tw tokens), the full tiles, their tile columns, the pair rows of a tail tile, its first token."""
    tw, _ = tail_geometry(n)
    tiles_j = (n - 1) // bj
    full = -(-rows // bi) * tiles_j
    g = bi * bj // tw
    return full + -(-rows // g), full, tiles_j, g, tiles_j * bj


def patch_k1(source):
    """tmn_kernels.cuh (any of the K1 header variants of the non-ring schedules): the tile of index >= ``tp_f`` is a packed tail tile of
    ``tp_g`` pair rows x ``tp_tw`` tokens at column ``tp_j0`` (the same BI BJ tokens); its z tile arrives through ``tm_z_t`` (box [64][tw][g])
    and its planes leave through ``tm_ab_t`` (box [tw][64 / tw][CPB], swizzle 2 tw bytes: the staging buffer's 128-byte rows keep the layout, the
    granule swizzle mask is ``tp_swm``). Every token goes through the same MMAs and epilogue: planes bit-identical."""
    head_end = source.index("template <class G, bool HAS_MASK, int LNM, bool SAVE")
    end = source.index("// ============================================================================================================ K3", head_end)
    head, body = source[:head_end], source[head_end:end]

    def sub(text, old, new, count=1):
        assert text.count(old) == count, (old, text.count(old))
        return text.replace(old, new)

    head = sub(
        head,
        "struct K1ParamsQ : K1Params {\n  CUtensorMap tm_wq[4];\n};",
        "struct K1ParamsQ : K1Params {\n  CUtensorMap tm_wq[4];\n  CUtensorMap tm_z_t, tm_ab_t;   // tail-packed tiles (h100_b200style_tailpack)\n  int tp_f, tp_g, tp_j0, tp_tw, tp_swm;\n};",
    )
    old = "const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;"
    new = (
        "const bool tl = tile >= p.tp_f;   // packed tail tile\n"
        "    const int i0 = tl ? (tile - p.tp_f) * p.tp_g : (tile / p.tiles_j) * BI, j0 = tl ? p.tp_j0 : (tile % p.tiles_j) * BJ;\n"
        "    const int bjt = tl ? p.tp_tw : BJ;"
    )
    body = sub(body, old, new, 3)
    body = sub(body, "tma_load_3d(sA + kc * G::CHUNK_BYTES, &p.tm_z, barA_full, kc * G::CHUNK_CH, j0, i0);", "tma_load_3d(sA + kc * G::CHUNK_BYTES, tl ? &p.tm_z_t : &p.tm_z, barA_full, kc * G::CHUNK_CH, j0, i0);")
    body = sub(body, "if (TMN_K1_BULK_STORE) tma_prefetch_desc(&p.tm_ab);", "if (TMN_K1_BULK_STORE) { tma_prefetch_desc(&p.tm_ab); tma_prefetch_desc(&p.tm_ab_t); tma_prefetch_desc(&p.tm_z_t); }")
    # the consumer's per-tile geometry: BJ -> bjt between the tile decode and PF(0)
    start = body.index("for (int t_local = 0; t_local < n_iter; ++t_local) {")
    stop = body.index("    PF(0);", start)
    region = body[start:stop]
    region = region.replace("/ BJ", "/ bjt").replace("% BJ", "% bjt")
    assert region.count("bjt") >= 8, region.count("bjt")
    body = body[:start] + region + body[stop:]
    body = sub(body, "const uint32_t sts_off0 = ", "uint32_t sts_off0 = ")
    body = sub(body, "const uint32_t sts_off1 = sts_off0 + 16 * 128;", "uint32_t sts_off1 = sts_off0 + 16 * 128;")
    body = sub(
        body,
        "    PF(0);\n",
        "    if (tl) {   // the packed tail tile's staging swizzle (32 / 64-byte pattern of the [tw][g][32 ch] store box)\n"
        "      sts_off0 = (uint32_t)chq * 128 + (uint32_t)(((2 * wiw + (idx & 1)) ^ (chq & (uint32_t)p.tp_swm)) * 16);\n"
        "      sts_off1 = sts_off0 + 16 * 128;\n"
        "    } else {\n"
        "      sts_off0 = (uint32_t)chq * 128 + (uint32_t)(((2 * wiw + (idx & 1)) ^ (chq & SWM)) * 16);\n"
        "      sts_off1 = sts_off0 + 16 * 128;\n"
        "    }\n"
        "    PF(0);\n",
    )
    n_store = body.count("tma_store_3d(&p.tm_ab, ")
    assert n_store >= 1
    body = body.replace("tma_store_3d(&p.tm_ab, ", "tma_store_3d(tl ? &p.tm_ab_t : &p.tm_ab, ")
    return head + body + source[end:]


def headers_k1(base):
    """``base`` (a K1 header directory: plain, wave-balanced, release) with ``patch_k1``; a source directory of its own."""
    import hashlib
    from pathlib import Path

    from . import _h100_runtime as T

    names = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")
    texts = {n: T.read_header(Path(base) / n) for n in names}
    texts["tmn_kernels.cuh"] = patch_k1(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_tailpack_" + digest)
    for n, t in texts.items():
        T.publish_header(dest / n, t)
    return dest
