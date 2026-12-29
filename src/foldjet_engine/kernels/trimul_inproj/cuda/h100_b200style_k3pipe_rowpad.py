# SPDX-License-Identifier: Apache-2.0
# Patches b200style/k3pipe.cu (Apache-2.0; built on tmn_kernels.cuh, Anthropic, uplifting-biomolecular-modeling) into the build source.
# See licenses/THIRD_PARTY_NOTICES.md.
"""The software-pipelined K3 (k3pipe.cu: the previous work item's epilogue under the next item's gate MMAs) on the any-L (ROWPAD) geometry.

The 128-multiple route runs hidden != pair (D384 / h256) through ``k3pipe``; the any-L route (``rowpad_k3``) ran the unpipelined k3.cu
(``k3_static``), ~20 % slower per token. Here k3pipe's work items are the ROWPAD items of k3.cu: item i of a CTA tile is the 64-token chunk
``(2 tile + w)`` of a pair row (x / y / tri through the 3-D maps that clip the ragged row end), optionally the tail-packed item of
``h100_b200style_tailpack`` (4 / 2 pair rows x the 16 / 32 tail tokens), optionally the wave-balanced unit schedule
(``h100_b200style_balance.patch_k3``). Same products in the same order as k3.cu (``K3OV_FOLD`` off): y is bit-identical to ``k3_static``.
"""

from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_b200style_balance as _BAL
from . import h100_wide_inference as BI


def patch(body, tail=False):
    def sub(old, new, count=1):
        nonlocal body
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)

    sub("  CUtensorMap tri, xa, wp, wg, xm, ym;\n", "  CUtensorMap tri, xa, wp, wg, xm, ym;\n" + ("  CUtensorMap tri_t, xa_t, xm_t, ym_t;   // tail-packed boxes [tw][G]\n" if tail else ""))
    sub("int L;\n#if K3OV_MUB", "int L;\n  int Np, CJ;" + (" int TF, TG;" if tail else "") + "\n#if K3OV_MUB")
    sub("#include \"tmn_kernels.cuh\"\n", "#include <type_traits>\n#include \"tmn_kernels.cuh\"\n")
    if tail:
        items = (
            "  tl = id >= p.TF;\n"
            "  if (!tl) { row = id / (p.CJ - 1); col = (id % (p.CJ - 1)) * 64; }\n"
            "  else { row = (id - p.TF) * RP_TG; col = (p.CJ - 1) * 64; }\n"
        )
        tok = "  if (tl) { const int tw = 64 / RP_TG; r = row + m / tw; c = col + m % tw; }\n"
    else:
        items = "  tl = false; row = id / p.CJ; col = (id % p.CJ) * 64;\n"
        tok = ""
    helper = (
        "// work item id -> (pair row, first token, packed tail item)\n"
        "TMN_DEVI void rp_item(const Params& p, int id, int& row, int& col, bool& tl) {\n" + items + "}\n"
        "// token m of an item -> flat pair-token index of the (mean, rstd) table, false when the token is outside the pair\n"
        "TMN_DEVI bool rp_tok(const Params& p, bool tl, int row, int col, int m, size_t& ix) {\n"
        "  int r = row, c = col + m;\n" + tok + "  ix = (size_t)r * p.L + c;\n  return r < p.M && c < p.L;\n}\n"
        "TMN_DEVI void tma_load_3dh(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {\n"
        "#if K3OV_HINT\n"
        "  asm volatile(\"cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\\n\"\n"
        "               :: \"r\"(smem_u32(dst)), \"l\"(map), \"r\"(smem_u32(bar)), \"r\"(c0), \"r\"(c1), \"r\"(c2), \"l\"(pol) : \"memory\");\n"
        "#else\n  tma_load_3d(dst, map, bar, c0, c1, c2);\n#endif\n}\n"
        "TMN_DEVI void tma_store_3dh(const CUtensorMap* map, const void* src, int c0, int c1, int c2, uint64_t pol) {\n"
        "#if K3OV_HINT\n"
        "  asm volatile(\"cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\\n\"\n"
        "               :: \"l\"(map), \"r\"(smem_u32(src)), \"r\"(c0), \"r\"(c1), \"r\"(c2), \"l\"(pol) : \"memory\");\n"
        "#else\n  tma_store_3d(map, src, c0, c1, c2);\n#endif\n}\n"
    )
    if tail:
        helper += (
            "TMN_DEVI uint64_t tp_desc(uint32_t a, int q, bool tl, int tg) {   // the MN-major tri operand: 128B-swizzled chunks, or the packed tail\n"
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
    sub("template <int TA> TMN_DEVI void mma_n(", helper + "template <int TA> TMN_DEVI void mma_n(")
    sub("tma_prefetch_desc(&p.xm); tma_prefetch_desc(&p.ym);\n", "tma_prefetch_desc(&p.xm); tma_prefetch_desc(&p.ym);\n" + ("    tma_prefetch_desc(&p.tri_t); tma_prefetch_desc(&p.xa_t); tma_prefetch_desc(&p.xm_t); tma_prefetch_desc(&p.ym_t);\n" if tail else ""))
    # ---- producer
    sub(
        "        const int tok0 = tile * MT;\n        for (int cb = 0; cb < NCB; ++cb) {\n",
        "        int i0, j0, i1, j1; bool t0, t1;\n        rp_item(p, 2 * tile, i0, j0, t0); rp_item(p, 2 * tile + 1, i1, j1, t1);\n        for (int cb = 0; cb < NCB; ++cb) {\n",
    )
    xa_pol = "cb == NCB - 1 && kc < (NCB - 1) * BN / 64 ? pf : pn"
    sub(
        f"              tma_load_2dh(a, &p.xa, full + s, kc * 64, tok0, {xa_pol});\n",
        f"              tma_load_3dh(a, {'t0 ? &p.xa_t : ' if tail else ''}&p.xa, full + s, kc * 64, j0, i0, {xa_pol});\n"
        f"              tma_load_3dh(a + 8192, {'t1 ? &p.xa_t : ' if tail else ''}&p.xa, full + s, kc * 64, j1, i1, {xa_pol});\n",
    )
    pol = "cb == NCB - 1 ? pf : pn"
    if tail:
        new = (
            f"              if (t0) tma_load_3dh(a, &p.tri_t, full + s, j0, k * 64, i0, {pol}); else tma_load_3dh(a, &p.tri, full + s, j0, i0, k * 64, {pol});\n"
            f"              if (t1) tma_load_3dh(a + 8192, &p.tri_t, full + s, j1, k * 64, i1, {pol}); else tma_load_3dh(a + 8192, &p.tri, full + s, j1, i1, k * 64, {pol});\n"
        )
    else:
        new = (
            f"              tma_load_3dh(a, &p.tri, full + s, j0, i0, k * 64, {pol});\n"
            f"              tma_load_3dh(a + 8192, &p.tri, full + s, j1, i1, k * 64, {pol});\n"
        )
    sub(f"              tma_load_2dh(a, &p.tri, full + s, tok0, k * 64, {pol});\n              tma_load_2dh(a + 8192, &p.tri, full + s, tok0 + 64, k * 64, {pol});\n", new)
    # ---- consumer
    sub("  int ptok = -1, pcb = 0;                                         // the previous item (ptok < 0: none)\n",
        "  int ptok = -1, pcb = 0, pci = 0, pcj = 0; bool ptl = false;     // the previous item (ptok < 0: none)\n")
    sub("      for (int j = 0; j < BN / 64; ++j) tma_store_2d(&p.ym, xcur + j * 8192, pcb * BN + 64 * j, ptok, pof);\n",
        f"      for (int j = 0; j < BN / 64; ++j) tma_store_3dh({'ptl ? &p.ym_t : ' if tail else ''}&p.ym, xcur + j * 8192, pcb * BN + 64 * j, pcj, pci, pof);\n")
    sub(
        "    const int tok0 = tile * MT + 64 * w;\n    float s1a = 0.f, s2a = 0.f, s1b = 0.f, s2b = 0.f, ka = 0.f, kb = 0.f;\n"
        "    const float2 xsA = ldg64f(p.xs + 2 * (size_t)(tok0 + rowA)), xsB = ldg64f(p.xs + 2 * (size_t)(tok0 + rowB));\n",
        "    const int tok0 = tile * MT + 64 * w;\n    int ci, cj; bool tl;\n    rp_item(p, 2 * tile + w, ci, cj, tl);\n    (void)tl;\n"
        "    float s1a = 0.f, s2a = 0.f, s1b = 0.f, s2b = 0.f, ka = 0.f, kb = 0.f;\n"
        "    float2 xsA = make_float2(0.f, 1.f), xsB = xsA;\n"
        "    { size_t ixa, ixb;\n      if (rp_tok(p, tl, ci, cj, rowA, ixa)) xsA = ldg64f(p.xs + 2 * ixa);\n      if (rp_tok(p, tl, ci, cj, rowB, ixb)) xsB = ldg64f(p.xs + 2 * ixb); }\n",
    )
    sub("tma_load_2dh(xcur + j * 8192, &p.xm, xbar, cb * BN + 64 * j, tok0, cb == NCB - 1 ? pof : pon);",
        f"tma_load_3dh(xcur + j * 8192, {'tl ? &p.xm_t : ' if tail else ''}&p.xm, xbar, cb * BN + 64 * j, cj, ci, cb == NCB - 1 ? pof : pon);")
    if tail:
        # the projection loop (stats reads, tri descriptors, x load) once per item kind: tl is a constant in each instance
        sub("#pragma unroll\n      for (int kc = 0; kc < KP; ++kc, ++it) {", "      auto proj = [&](auto TLC) {\n        constexpr bool tl = decltype(TLC)::value;\n#pragma unroll\n      for (int kc = 0; kc < KP; ++kc, ++it) {")
        sub("      }\n      wgmma_wait<0>(); fence_regs(acc); release(it - 1);\n      if (cb == 0) {\n        float* r = red", "      }\n      };\n      if (tl) proj(std::true_type{}); else proj(std::false_type{});\n      wgmma_wait<0>(); fence_regs(acc); release(it - 1);\n      if (cb == 0) {\n        float* r = red")
    if tail:
        sub("smem_desc(a + 2048 * q, 16, 1024, 1), smem_desc(b + 32 * q, 16, 1024, 1), kc > 0 || q > 0);\n        wgmma_commit();\n        if (kc > 0) { wgmma_wait<1>(); fence_regs(acc); release(it - 1); }\n        if (kc == 0 && elect)",
            "tp_desc(a, q, tl, RP_TG), smem_desc(b + 32 * q, 16, 1024, 1), kc > 0 || q > 0);\n        wgmma_commit();\n        if (kc > 0) { wgmma_wait<1>(); fence_regs(acc); release(it - 1); }\n        if (kc == 0 && elect)")
        sub("lds32(a + swz128(0, 4 * lane))", "tp_lds(a, 0, lane, tl, RP_TG)")
        sub("lds32(a + swz128(16 * wiw + c, 4 * lane))", "tp_lds(a, 16 * wiw + c, lane, tl, RP_TG)")
    sub("      ptok = tok0; pcb = cb;\n", "      ptok = tok0; pcb = cb; pci = ci; pcj = cj; ptl = tl;\n")
    return body


def build_source(tail=False, bal=False):
    body = (K.R / "k3pipe.cu").read_text()
    body = patch(body, tail)
    if bal:
        body = _BAL.patch_k3(body)
        # the balanced loops: the consumer's / producer's item loop header carries no tail-specific text; nothing else to adapt
    return body


@T.device_cache
def kernel(d, h, cfg, tail=False, bal=False, tg=0, extra=()):
    bn, stages = cfg
    name = "mw_b200style_k3pipe_rp" + ("_bal" if bal else "") + (("_tp%d" % tg) if tail else "")
    body = build_source(tail, bal).replace("mw_b200style_k3pipe", name)
    flags = [
        "-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo",
        f"-I{K._headers()}", f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}", f"-DHIDDEN={h}", f"-DBLOCKN={bn}", f"-DSTAGES={stages}",
        "-DGFOLD=1", "-DTMN_SIGMOID_TANH=1", "-DMW_MINB=1", "-DMW_K1_STREAM=1",
        *([f"-DRP_TG={tg}"] if tail else []),
        *extra,
    ]
    k = T.load_unit(str(T.compile_text(body, flags)), name[3:]).kernel(name)
    smem = BI._k3_smem(d, bn, stages)
    k.set_max_dynamic_smem(smem)
    return k, smem
