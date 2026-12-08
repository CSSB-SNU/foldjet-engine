// SPDX-License-Identifier: Apache-2.0
// MiniWorld one-direction K3, hidden != pair (D384 / H256): k3.cu's folded algorithm (same products, same rounding: bitwise equal
// output), software-pipelined across work items so the epilogue runs under the gate MMAs.  A work item = (128-token tile, column
// block cb of BN).  Per item i (the producer streams the KG gate chunks, then the KP projection chunks, as k3.cu):
//
//   gate G = x . Wgf (K = D, 6 chunks); after each chunk's MMA issue: NGRP / KG column groups of item i-1's epilogue
//          y = x + P sigmoid(G) from its bf16 P / G registers (pp, gp) and its x tile (TMA-loaded during item i-1's projection)
//   -> y(i-1) leaves by TMA store; gp = bf16(rsx (acc - mux ug) + vg)
//   projection P = tri . Wpf (K = H, 4 chunks); item i's x tile is fetched once y(i-1) has been read; (cb 0) LN_out statistics
//   -> pp = bf16(rs (acc - mu up) + vp)
// Live registers at the peak (gate phase): acc (BN / 2) + pp + gp (BN / 4 each) -> 192 at BN 192.  P and G are bf16-rounded by
// the reference algorithm, so the packed registers carry exactly the values k3.cu multiplies.
// K3OV_SAVE (training forward): also the LN_out statistics (mu, rs) and the bf16 P / G planes the backward reads, written from the
// registers by paired 8-byte stores (lanes q, q ^ 1 swap one word: 32 contiguous bytes per row and warp store).
// L2 eviction hints (K3OV_HINT): weights evict_last; x / tri on their last read, y / P / G evict_first -- the re-read of x / tri by the
// second column block stays in L2 (training forward: DRAM bytes 1.21 GB -> 1.01 GB, ideal 0.94 GB).
// Measurements and the rejected variants: agents/k3/NOTES.md (rfd4-proteina scratch).
#include "tmn_kernels.cuh"
#include "wgmma_n.cuh"
#include <type_traits>
using namespace tmn;
using namespace tmn::sm90;
using bf = __nv_bfloat16;
#ifndef K3OV_SAVE
#define K3OV_SAVE 0
#endif
#ifndef K3OV_REGS
#define K3OV_REGS 232
#endif
// K3_DIAG (measurement builds only): 1 no epilogue math (y = x), 2 no MMAs
#ifndef K3OV_SKIP
#define K3OV_SKIP 0   // masked-row skipping (h100_b200style_mskip): items over the row order, masked items y = x only
#endif
#ifndef K3_DIAG
#define K3_DIAG 0
#endif
// K3OV_NOY (with K3OV_SAVE): the backward's regeneration of P / G (h100_b200style.regen_pg): the same products, no y stores and no
// masked-item work (y and the LN_out statistics are not wanted; P / G are written from the same registers as the training forward's)
// K3OV_FOLD (inference builds): P / 2 and G / 2 carried (exact halving folded into the scalars / fold vectors), y = x + tanh(G / 2) (P / 2) + P / 2
#ifndef K3OV_FOLD
#define K3OV_FOLD 0
#endif
#if K3OV_FOLD && K3OV_SAVE
#error "K3OV_FOLD: inference builds only (the saved P / G are unhalved)"
#endif
// K3OV_GATE (the fused gate backward, h100_b200style_k3gate): the training forward's products recomputed (as K3OV_NOY) and the gate
// backward applied in the epilogue instead of the residual: the x tile slot carries dy in and dP = dy sigmoid(G) rs out (TMA, map ym),
// dG = dy sigmoid(G) P (1 - sigmoid(G)) leaves by paired stores into dg (row stride ldg), the per-token sums s1 = sum dy s u,
// s2 = sum dy s (P - v) over the D channels (quad shuffles, both column blocks) are written per token. No column sums (c0 / c1: see
// h100_b200style_k3gate). Masked items (K3OV_SKIP): dP = dG = 0, s1 = s2 = 0.
#ifndef K3OV_GATE
#define K3OV_GATE 0
#endif
#if K3OV_GATE && (K3OV_SAVE || K3OV_NOY || K3OV_FOLD)
#error "K3OV_GATE: its own build (no saves, no y)"
#endif
// K3OV_MUB (training forward): the LN_out mean also as two bf16 rows hi / lo (mub[t], mub[M + t]) -- the extra rows of the contraction
// output the fused gate backward's dwp GEMM reads (h100_b200style_k3gate)
#ifndef K3OV_MUB
#define K3OV_MUB 0
#endif
#ifndef K3OV_NOY
#define K3OV_NOY 0
#endif
constexpr int D = WIDTH, H = HIDDEN, BN = BLOCKN, NS = STAGES, MT = 128;
constexpr int NCB = D / BN, KG = D / 64, KP = H / 64;
constexpr int ABYTES = MT * 128, WBYTES = BN * 128, STAGE = ABYTES + WBYTES;
constexpr int XBYTES = 64 * BN * 2;                              // per warpgroup x / y tile
constexpr int NACC = BN / 2, NGRP = NACC / 4;
constexpr int GPC = (NGRP + KG - 1) / KG;                        // epilogue groups per gate chunk
static_assert(D % BN == 0 && (BN == 128 || BN == 192), "column block");
struct Params {
  CUtensorMap tri, xa, wp, wg, xm, ym;
  const float* uv; const float* xs; int M; int tiles;
  const bf* ds; bf* pv; bf* gv; float* mu; float* rs; int L;
#if K3OV_MUB
  bf* mub;                                          // [2][M] bf16 (hi, lo) of the LN_out mean, nullable
#endif
#if K3OV_GATE
  bf* dg; int ldg; float* gs1; float* gs2;         // dG [M][ldg] (dcat's last D columns), per-token s1 / s2
#endif
#if K3OV_SKIP
  const int* plan; int tpg; const bf* xg; bf* yg;   // h100_b200style_mskip.plan, tiles per pair row, x / y [M][D]
#endif
};
template <int V> using ic = std::integral_constant<int, V>;

TMN_DEVI uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0,[%1];" : "=r"(v) : "r"(a)); return v; }
template <int TA> TMN_DEVI void mma_n(float (&d)[NACC], uint64_t a, uint64_t b, int acc) {
  if constexpr ((K3_DIAG & 2) != 0) return;
  if constexpr (BN == 128) mw_mma128<TA>(d, a, b, acc);
  else mw_mma192<TA>(d, a, b, acc);
}
// K3OV_HINT: L2 eviction priorities: weights evict_last, an operand's last read and every output evict_first
#ifndef K3OV_HINT
#define K3OV_HINT 1
#endif
TMN_DEVI uint64_t pol_first() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q)); return q; }
TMN_DEVI uint64_t pol_last() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(q)); return q; }
TMN_DEVI uint64_t pol_normal() { uint64_t q; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(q)); return q; }
TMN_DEVI void tma_load_2dh(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, uint64_t pol) {
#if K3OV_HINT
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
#else
  tma_load_2d(dst, map, bar, c0, c1);
#endif
}
TMN_DEVI void stg64u(void* q, uint32_t a, uint32_t b, uint64_t pol) {
#if K3OV_HINT
  asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;" :: "l"(q), "r"(a), "r"(b), "l"(pol) : "memory");
#else
  asm volatile("st.global.v2.b32 [%0], {%1,%2};" :: "l"(q), "r"(a), "r"(b) : "memory");
#endif
}
TMN_DEVI void tma_store_2d(const CUtensorMap* map, const void* src, int c0, int c1, uint64_t pol) {
#if K3OV_HINT
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;\n"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(384, 1) mw_b200style_k3pipe(__grid_constant__ const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* ring = sm;
  uint8_t* xbuf = sm + NS * STAGE;                               // [2 wg][BN/64 chunks][64 tok][128 B]
  float* su = reinterpret_cast<float*>(xbuf + 2 * XBYTES);       // [4][D]
  const float* sv = su + D; const float* sug = su + 2 * D; const float* svg = su + 3 * D;
  float* red = su + 4 * D;                                       // [2 wg][4 grp][64 tok][2]  partial sums
  float* sk = red + 2 * 4 * 64 * 2;                              // [2 wg][64 tok] shift
  float* smu = sk + 2 * 64;                                      // [2 wg][64 tok] -rs*mu
  float* srs = smu + 2 * 64;                                     // [2 wg][64 tok] rs
  uint64_t* full = reinterpret_cast<uint64_t*>(srs + 2 * 64);
  uint64_t* empty = full + NS;
  uint64_t* xfull = empty + NS;                                  // [2 wg]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
#if K3OV_FOLD   // the additive fold vectors v (P) and vg (G) halved: pp / gp carry P / 2 and G / 2 exactly
  for (int i = tid; i < 4 * D; i += 384) su[i] = ((i / D) & 1) ? 0.5f * p.uv[i] : p.uv[i];
#else
  for (int i = tid; i < 4 * D; i += 384) su[i] = p.uv[i];
#endif
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
    mbar_init(xfull, 1); mbar_init(xfull + 1, 1);
    fence_barrier_init();
    tma_prefetch_desc(&p.tri); tma_prefetch_desc(&p.xa); tma_prefetch_desc(&p.wp); tma_prefetch_desc(&p.wg);
    tma_prefetch_desc(&p.xm); tma_prefetch_desc(&p.ym);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<(K3OV_REGS > 232 ? 24 : 40)>();
    if (warp == 0 && lane == 0) {
      const uint64_t pl = pol_last(), pf = pol_first(), pn = pol_normal();
      uint32_t it = 0;
#if K3OV_SKIP
      const int live = min(p.tiles, __ldg(p.plan) * p.tpg);
      for (int k = blockIdx.x; k < live; k += gridDim.x) {
        const int tile = __ldg(p.plan + 2 + k / p.tpg) * p.tpg + k % p.tpg;
#else
      for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
#endif
        const int tok0 = tile * MT;
        for (int cb = 0; cb < NCB; ++cb) {
          for (int kc = 0; kc < KG + KP; ++kc, ++it) {
            const int s = it % NS; const uint32_t u = it / NS;
            if (u > 0) mbar_wait(empty + s, (u - 1) & 1);
            mbar_arrive_expect_tx(full + s, STAGE);
            uint8_t* a = ring + s * STAGE;
            if (kc < KG) {
              tma_load_2dh(a + ABYTES, &p.wg, full + s, kc * 64, cb * BN, pl);
              // x columns kc: last read by the last block's gate, unless they are that block's residual
              tma_load_2dh(a, &p.xa, full + s, kc * 64, tok0, cb == NCB - 1 && kc < (NCB - 1) * BN / 64 ? pf : pn);
            } else {
              const int k = kc - KG;
              tma_load_2dh(a + ABYTES, &p.wp, full + s, k * 64, cb * BN, pl);
              tma_load_2dh(a, &p.tri, full + s, tok0, k * 64, cb == NCB - 1 ? pf : pn);
              tma_load_2dh(a + 8192, &p.tri, full + s, tok0 + 64, k * 64, cb == NCB - 1 ? pf : pn);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<K3OV_REGS>();
  const uint64_t pof = pol_first(), pon = pol_normal();
  const int w = wg - 1, wiw = warp & 3;
  const int rowA = 16 * wiw + (lane >> 2), rowB = rowA + 8;       // WG-relative accumulator rows
  const int q2 = 2 * (lane & 3);
  const bool elect = wiw == 0 && lane == 0;
  const uint32_t ring_u = smem_u32(ring), xb_u = smem_u32(xbuf) + w * XBYTES;
  uint8_t* const xcur = xbuf + w * XBYTES;
  uint64_t* const xbar = xfull + w;
  uint32_t it = 0, xph = 0;
  float acc[NACC];
  uint32_t pp[NACC / 2], gp[NACC / 2];                            // bf16 P and G (accumulator layout) of the item in the epilogue
  int ptok = -1, pcb = 0;                                         // the previous item (ptok < 0: none)
  float gs1A = 0.f, gs2A = 0.f, gs1B = 0.f, gs2B = 0.f;           // K3OV_GATE: s1 / s2 partials of rows A / B (both column blocks)
  (void)gs1A; (void)gs2A; (void)gs1B; (void)gs2B;
  auto release = [&](uint32_t i) { fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(empty + (i % NS)); };
  // the previous item's epilogue, groups [G0, G1): y = x + P sigmoid(G) in place over its x tile
  auto epi = [&](auto g0c, auto g1c) {
    constexpr int G0 = decltype(g0c)::value, G1 = decltype(g1c)::value < NGRP ? decltype(g1c)::value : NGRP;
#if K3OV_GATE
    // gate backward: dy in the x slot -> dP (in place), dG (paired stores), s1 / s2 partials of rows A / B
    {
      static_assert(G0 % 2 == 0 && G1 % 2 == 0, "pairs of groups");
      const float rsA = srs[w * 64 + rowA], rsB = srs[w * 64 + rowB];
      const bool odd = lane & 1;
      auto st2 = [&](bf* base, int g, uint32_t va, uint32_t vb) {
        const uint32_t r = __shfl_xor_sync(0xffffffffu, odd ? va : vb, 1);
        stg64u(base + 8 * g + (odd ? 6 : 0), odd ? r : va, odd ? vb : r, pof);
      };
      bf* const dgA = p.dg + (size_t)(ptok + rowA) * p.ldg + pcb * BN + q2;
      bf* const dgB = p.dg + (size_t)(ptok + rowB) * p.ldg + pcb * BN + q2;
#pragma unroll
      for (int g = G0; g < G1; g += 2) {
        uint32_t dgw[2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int gg = g + e, cc = 8 * gg + q2, c = pcb * BN + cc;
          const uint32_t ad = xb_u + (cc / 64) * 8192 + swz128(rowA, (cc % 64) * 2), bd = xb_u + (cc / 64) * 8192 + swz128(rowB, (cc % 64) * 2);
          const float2 uu = *reinterpret_cast<const float2*>(su + c), vv = *reinterpret_cast<const float2*>(sv + c);
          const uint32_t ya = lds32(ad), yb = lds32(bd);
          const float pa0 = bf16lo(pp[2 * gg]), pa1 = bf16hi(pp[2 * gg]), pb0 = bf16lo(pp[2 * gg + 1]), pb1 = bf16hi(pp[2 * gg + 1]);
          const float sa0 = math::sigmoid(bf16lo(gp[2 * gg])), sa1 = math::sigmoid(bf16hi(gp[2 * gg]));
          const float sb0 = math::sigmoid(bf16lo(gp[2 * gg + 1])), sb1 = math::sigmoid(bf16hi(gp[2 * gg + 1]));
          const float va0 = bf16lo(ya) * sa0, va1 = bf16hi(ya) * sa1, vb0 = bf16lo(yb) * sb0, vb1 = bf16hi(yb) * sb1;   // dpv
          sts32(ad, pack_bf16(va0 * rsA, va1 * rsA));
          sts32(bd, pack_bf16(vb0 * rsB, vb1 * rsB));
          dgw[e][0] = pack_bf16(va0 * pa0 * (1.f - sa0), va1 * pa1 * (1.f - sa1));
          dgw[e][1] = pack_bf16(vb0 * pb0 * (1.f - sb0), vb1 * pb1 * (1.f - sb1));
          gs1A = fmaf(va1, uu.y, fmaf(va0, uu.x, gs1A)); gs2A = fmaf(va1, pa1 - vv.y, fmaf(va0, pa0 - vv.x, gs2A));
          gs1B = fmaf(vb1, uu.y, fmaf(vb0, uu.x, gs1B)); gs2B = fmaf(vb1, pb1 - vv.y, fmaf(vb0, pb0 - vv.x, gs2B));
        }
        st2(dgA, g, dgw[0][0], dgw[1][0]);
        st2(dgB, g, dgw[0][1], dgw[1][1]);
      }
    }
#else
#pragma unroll
    for (int g = G0; g < G1; ++g) {
      const int cc = 8 * g + q2;
      const uint32_t ad = xb_u + (cc / 64) * 8192 + swz128(rowA, (cc % 64) * 2), bd = xb_u + (cc / 64) * 8192 + swz128(rowB, (cc % 64) * 2);
      if constexpr ((K3_DIAG & 1) == 0) {
        const uint32_t xa = lds32(ad), xb = lds32(bd);
#if K3OV_FOLD
        const float ya0 = bf16lo(xa) + __fmaf_rn(math::tanh_approx(bf16lo(gp[2 * g])), bf16lo(pp[2 * g]), bf16lo(pp[2 * g]));
        const float ya1 = bf16hi(xa) + __fmaf_rn(math::tanh_approx(bf16hi(gp[2 * g])), bf16hi(pp[2 * g]), bf16hi(pp[2 * g]));
        const float yb0 = bf16lo(xb) + __fmaf_rn(math::tanh_approx(bf16lo(gp[2 * g + 1])), bf16lo(pp[2 * g + 1]), bf16lo(pp[2 * g + 1]));
        const float yb1 = bf16hi(xb) + __fmaf_rn(math::tanh_approx(bf16hi(gp[2 * g + 1])), bf16hi(pp[2 * g + 1]), bf16hi(pp[2 * g + 1]));
#else
        const float ya0 = bf16lo(xa) + bf16lo(pp[2 * g]) * math::sigmoid(bf16lo(gp[2 * g]));
        const float ya1 = bf16hi(xa) + bf16hi(pp[2 * g]) * math::sigmoid(bf16hi(gp[2 * g]));
        const float yb0 = bf16lo(xb) + bf16lo(pp[2 * g + 1]) * math::sigmoid(bf16lo(gp[2 * g + 1]));
        const float yb1 = bf16hi(xb) + bf16hi(pp[2 * g + 1]) * math::sigmoid(bf16hi(gp[2 * g + 1]));
#endif
        sts32(ad, pack_bf16(ya0, ya1));
        sts32(bd, pack_bf16(yb0, yb1));
      }
    }
#endif   // K3OV_GATE
#if K3OV_SAVE
    // the saved bf16 P and G (training): paired stores, lanes q, q ^ 1 swap one word so each writes 8 contiguous bytes
    if (p.pv) {
      const bool odd = lane & 1;
      auto st2 = [&](bf* base, int g, uint32_t va, uint32_t vb) {
        const uint32_t r = __shfl_xor_sync(0xffffffffu, odd ? va : vb, 1);
        stg64u(base + 8 * g + (odd ? 6 : 0), odd ? r : va, odd ? vb : r, pof);
      };
      const size_t oA = (size_t)(ptok + rowA) * D + pcb * BN + q2, oB = (size_t)(ptok + rowB) * D + pcb * BN + q2;
      static_assert(G0 % 2 == 0 && G1 % 2 == 0, "pairs of groups");
#pragma unroll
      for (int g = G0; g < G1; g += 2) {
        st2(p.pv + oA, g, pp[2 * g], pp[2 * g + 2]); st2(p.pv + oB, g, pp[2 * g + 1], pp[2 * g + 3]);
        st2(p.gv + oA, g, gp[2 * g], gp[2 * g + 2]); st2(p.gv + oB, g, gp[2 * g + 1], gp[2 * g + 3]);
      }
    }
#endif
  };
  auto epi_store = [&]() {
    fence_proxy_async();
    named_bar_sync(1 + w, 128);
    if (!K3OV_NOY && elect) {
#pragma unroll
      for (int j = 0; j < BN / 64; ++j) tma_store_2d(&p.ym, xcur + j * 8192, pcb * BN + 64 * j, ptok, pof);
      tma_store_commit();
    }
#if K3OV_GATE
    if (pcb == NCB - 1) {   // the token's last column block: s1 / s2 complete over the quad's columns
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        gs1A += __shfl_xor_sync(0xffffffffu, gs1A, o); gs2A += __shfl_xor_sync(0xffffffffu, gs2A, o);
        gs1B += __shfl_xor_sync(0xffffffffu, gs1B, o); gs2B += __shfl_xor_sync(0xffffffffu, gs2B, o);
      }
      if ((lane & 3) == 0) {
        p.gs1[ptok + rowA] = gs1A; p.gs2[ptok + rowA] = gs2A; p.gs1[ptok + rowB] = gs1B; p.gs2[ptok + rowB] = gs2B;
      }
      gs1A = 0.f; gs2A = 0.f; gs1B = 0.f; gs2B = 0.f;
    }
#endif
  };

#if K3OV_SKIP
  const int live = min(p.tiles, __ldg(p.plan) * p.tpg);
  for (int k = blockIdx.x; k < live; k += gridDim.x) {
    const int tile = __ldg(p.plan + 2 + k / p.tpg) * p.tpg + k % p.tpg;
#else
  for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
#endif
    const int tok0 = tile * MT + 64 * w;
    float s1a = 0.f, s2a = 0.f, s1b = 0.f, s2b = 0.f, ka = 0.f, kb = 0.f;
    const float2 xsA = ldg64f(p.xs + 2 * (size_t)(tok0 + rowA)), xsB = ldg64f(p.xs + 2 * (size_t)(tok0 + rowB));
    for (int cb = 0; cb < NCB; ++cb) {
      const bool prev = ptok >= 0;
      // ---- gate: G = x . Wgf^T (K = D), with the previous item's epilogue between the chunks
      auto gchunk = [&](auto kcc) {
        constexpr int kc = decltype(kcc)::value;
        const int s = it % NS;
        mbar_wait(full + s, (it / NS) & 1);
        const uint32_t a = ring_u + s * STAGE + 8192 * w, b = ring_u + s * STAGE + ABYTES;
        fence_regs(acc); wgmma_fence();
#pragma unroll
        for (int q = 0; q < 4; ++q) mma_n<0>(acc, smem_desc(a + 32 * q, 16, 1024, 1), smem_desc(b + 32 * q, 16, 1024, 1), kc > 0 || q > 0);
        wgmma_commit();
        if constexpr (kc > 0) { wgmma_wait<1>(); fence_regs(acc); release(it - 1); }
        if (prev) {
          if constexpr (kc == 0) { mbar_wait(xbar, xph); }
          epi(ic<GPC * kc>{}, ic<GPC * (kc + 1)>{});
        }
        ++it;
      };
      gchunk(ic<0>{}); gchunk(ic<1>{}); gchunk(ic<2>{}); gchunk(ic<3>{}); gchunk(ic<4>{}); gchunk(ic<5>{});
      static_assert(KG == 6, "gate chunks");
      wgmma_wait<0>(); fence_regs(acc); release(it - 1);
      if (prev) { xph ^= 1; epi_store(); }
      {   // gp = bf16(rsx (x . Wgf - mux ug) + vg)
#if K3OV_FOLD   // halved G (exact)
        const float xrA = 0.5f * xsA.y, xnA = 0.5f * (-xsA.y * xsA.x), xrB = 0.5f * xsB.y, xnB = 0.5f * (-xsB.y * xsB.x);
#else
        const float xrA = xsA.y, xnA = -xsA.y * xsA.x, xrB = xsB.y, xnB = -xsB.y * xsB.x;
#endif
#pragma unroll
        for (int g = 0; g < NGRP; ++g) {
          const int c = cb * BN + 8 * g + q2;
          const float2 uu = *reinterpret_cast<const float2*>(sug + c), vv = *reinterpret_cast<const float2*>(svg + c);
          gp[2 * g] = pack_bf16(fmaf(xrA, acc[4 * g], fmaf(xnA, uu.x, vv.x)), fmaf(xrA, acc[4 * g + 1], fmaf(xnA, uu.y, vv.y)));
          gp[2 * g + 1] = pack_bf16(fmaf(xrB, acc[4 * g + 2], fmaf(xnB, uu.x, vv.x)), fmaf(xrB, acc[4 * g + 3], fmaf(xnB, uu.y, vv.y)));
        }
      }
      // ---- projection: raw tri (MN-major) . Wpf^T (K = H); this item's x tile is fetched once y(i-1) has left the buffer
#pragma unroll
      for (int kc = 0; kc < KP; ++kc, ++it) {
        const int s = it % NS;
        mbar_wait(full + s, (it / NS) & 1);
        const uint32_t a = ring_u + s * STAGE + 8192 * w, b = ring_u + s * STAGE + ABYTES;
        fence_regs(acc); fence_regs(gp); wgmma_fence();
#pragma unroll
        for (int q = 0; q < 4; ++q) mma_n<1>(acc, smem_desc(a + 2048 * q, 16, 1024, 1), smem_desc(b + 32 * q, 16, 1024, 1), kc > 0 || q > 0);
        wgmma_commit();
        if (kc > 0) { wgmma_wait<1>(); fence_regs(acc); release(it - 1); }
        if (kc == 0 && elect) {
          tma_store_wait_read<0>();
          mbar_arrive_expect_tx(xbar, XBYTES);
#pragma unroll
          for (int j = 0; j < BN / 64; ++j) tma_load_2dh(xcur + j * 8192, &p.xm, xbar, cb * BN + 64 * j, tok0, cb == NCB - 1 ? pof : pon);
        }
        if (cb == 0) {                                   // warp wiw: channels 16 wiw .. +15 of the chunk, tokens 2 lane, 2 lane + 1
          if (kc == 0) { const uint32_t v0 = lds32(a + swz128(0, 4 * lane)); ka = bf16lo(v0); kb = bf16hi(v0); }
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            const uint32_t v = lds32(a + swz128(16 * wiw + c, 4 * lane));
            const float da = bf16lo(v) - ka, db = bf16hi(v) - kb;
            s1a += da; s2a = fmaf(da, da, s2a); s1b += db; s2b = fmaf(db, db, s2b);
          }
        }
      }
      wgmma_wait<0>(); fence_regs(acc); release(it - 1);
      if (cb == 0) {
        float* r = red + ((w * 4 + wiw) * 64) * 2;
        r[4 * lane + 0] = s1a; r[4 * lane + 1] = s2a; r[4 * lane + 2] = s1b; r[4 * lane + 3] = s2b;
        if (wiw == 0) { sk[w * 64 + 2 * lane] = ka; sk[w * 64 + 2 * lane + 1] = kb; }
        named_bar_sync(1 + w, 128);
        if (tid - 128 * wg < 64) {
          const int t = tid - 128 * wg;
          float S1 = 0.f, S2 = 0.f;
#pragma unroll
          for (int g = 0; g < 4; ++g) { S1 += red[((w * 4 + g) * 64 + t) * 2]; S2 += red[((w * 4 + g) * 64 + t) * 2 + 1]; }
          const float m1 = S1 * (1.f / H), var = fmaxf(S2 * (1.f / H) - m1 * m1, 0.f);
          const float rs = rsqrtf(var + 1e-5f), mu = sk[w * 64 + t] + m1;
          srs[w * 64 + t] = rs; smu[w * 64 + t] = -rs * mu;
#if K3OV_SAVE
          if (p.mu) { p.mu[tok0 + t] = mu; p.rs[tok0 + t] = rs; }
#if K3OV_MUB
          if (p.mub) { const bf hi = __float2bfloat16_rn(mu); p.mub[tok0 + t] = hi; p.mub[(size_t)p.M + tok0 + t] = __float2bfloat16_rn(mu - __bfloat162float(hi)); }
#endif
#endif
        }
        named_bar_sync(1 + w, 128);
      }
      {   // pp = bf16(LN_out-folded P)
#if K3OV_FOLD   // halved P (exact): rs / 2, -rs mu / 2, v / 2 (smem)
        const float rsA = 0.5f * srs[w * 64 + rowA], nmA = 0.5f * smu[w * 64 + rowA], rsB = 0.5f * srs[w * 64 + rowB], nmB = 0.5f * smu[w * 64 + rowB];
#else
        const float rsA = srs[w * 64 + rowA], nmA = smu[w * 64 + rowA], rsB = srs[w * 64 + rowB], nmB = smu[w * 64 + rowB];
#endif
#pragma unroll
        for (int g = 0; g < NGRP; ++g) {
          const int c = cb * BN + 8 * g + q2;
          const float2 uu = *reinterpret_cast<const float2*>(su + c), vv = *reinterpret_cast<const float2*>(sv + c);
          pp[2 * g] = pack_bf16(fmaf(rsA, acc[4 * g + 0], fmaf(nmA, uu.x, vv.x)), fmaf(rsA, acc[4 * g + 1], fmaf(nmA, uu.y, vv.y)));
          pp[2 * g + 1] = pack_bf16(fmaf(rsB, acc[4 * g + 2], fmaf(nmB, uu.x, vv.x)), fmaf(rsB, acc[4 * g + 3], fmaf(nmB, uu.y, vv.y)));
        }
      }
      ptok = tok0; pcb = cb;
    }
  }
  if (ptok >= 0) {                                       // the last item's epilogue
    mbar_wait(xbar, xph); xph ^= 1;
    epi(ic<0>{}, ic<NGRP>{});
    epi_store();
  }
#if K3OV_SKIP
  // the masked items of this CTA (after every live one): y = x for this warpgroup's 64 tokens (48 KB contiguous); the training form also
  // writes the LN_out statistics k3 computes for t = 0 (mu 0, rs rsqrt(eps)), which the LN_out backward reads; P / G are not written
  // (the gate backward skips masked rows)
  for (int k = blockIdx.x; k < p.tiles; k += gridDim.x) {
    if (k < live || K3OV_NOY) continue;
    const int tile = __ldg(p.plan + 2 + k / p.tpg) * p.tpg + k % p.tpg;
    const int tok0 = tile * MT + 64 * w, t128 = tid - 128 * wg;
#if K3OV_GATE   // masked rows: dP = 0 (yg = dP), dG = 0, s1 = s2 = 0
    {
      uint4* dst = reinterpret_cast<uint4*>(p.yg + (size_t)tok0 * D);
      constexpr int NV = 64 * D / 8;
#pragma unroll 4
      for (int v = t128; v < NV; v += 128) __stcs(dst + v, make_uint4(0u, 0u, 0u, 0u));
#pragma unroll 4
      for (int v = t128; v < NV; v += 128) {
        const int t = v / (D / 8), c = v % (D / 8);
        __stcs(reinterpret_cast<uint4*>(p.dg + (size_t)(tok0 + t) * p.ldg) + c, make_uint4(0u, 0u, 0u, 0u));
      }
      if (t128 < 64) { p.gs1[tok0 + t128] = 0.f; p.gs2[tok0 + t128] = 0.f; }
      continue;
    }
#endif
#if K3OV_MUB
    if (p.mub && t128 < 64) { p.mub[tok0 + t128] = __float2bfloat16_rn(0.f); p.mub[(size_t)p.M + tok0 + t128] = __float2bfloat16_rn(0.f); }
#endif
    const uint4* src = reinterpret_cast<const uint4*>(p.xg + (size_t)tok0 * D);
    uint4* dst = reinterpret_cast<uint4*>(p.yg + (size_t)tok0 * D);
    constexpr int NV = 64 * D / 8 / 128, U = 8;              // 16-byte vectors per thread
    static_assert(NV % U == 0, "copy unroll");
#pragma unroll 1
    for (int v0 = 0; v0 < NV; v0 += U) {
      uint4 r[U];
#pragma unroll
      for (int u = 0; u < U; ++u) r[u] = __ldcs(src + (v0 + u) * 128 + t128);
#pragma unroll
      for (int u = 0; u < U; ++u) __stcs(dst + (v0 + u) * 128 + t128, r[u]);
    }
#if K3OV_SAVE
    if (p.mu && t128 < 64) {
      float v = 0.f; asm volatile("" : "+f"(v));              // the run-time rsqrt (no constant folding): rs bitwise as the live path
      p.mu[tok0 + t128] = 0.f; p.rs[tok0 + t128] = rsqrtf(v + 1e-5f);
    }
#endif
  }
#endif
  if (elect) tma_store_wait_all();
}
