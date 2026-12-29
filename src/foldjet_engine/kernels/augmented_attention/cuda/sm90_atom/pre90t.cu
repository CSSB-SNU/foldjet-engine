// pre90t.cu — pre90 (AdaLN 1, q | gate, the K / V AdaLN, k | v; bf16) with the atoms as the wgmma N and the weights stationary.
//
// pre90 streams the 128 KB of [Wq; Wg; Wk; Wv] through every 64-row CTA (two CTAs an SM). Here one CTA per SM loads them once (TMA, ahead
// of the PDL wait) and keeps them for all its tiles of NA atoms (tiles b, b + grid, ...); four warpgroups run the four projections side by
// side as out^T = W^T-tile x^T (row90t.cuh), so the tile height is free: the caller picks NA for about one CTA per SM.
//
//   all 16 warps   NA / 16 rows each: x1 = LN(x) s1 + bi1 and xkv (par 0 of x1, 1 of x, 2: x1 itself) -> two x^T tiles
//   warpgroup m    m = q, gate, k, v: its product, then its NA rows out (over the x tiles, dead by then)
//
// Same roundings as pre90; only the order of the sums differs. The layout (four warpgroups, one per projection, weights resident) follows
// colabfold-cuda's atomQkv90LnK (af3/src/atomffn90ln.cuh @ 147b299c2480468cd6f58784368d408c1cdc2853, Beerware, Sergey Ovchinnikov and
// contributors); the kernel is written for this engine's packs, options and roundings.
// SPDX-License-Identifier: Apache-2.0
#include "rms90.cuh"
#include "row90t.cuh"
using namespace r90;
#ifndef KQLN
#define KQLN 0
#endif

namespace {
constexpr int WB = 4 * 32768;
constexpr int FSTR = 132;                                  // KQLN: fp32 row stride of the raw q / k tiles
template <int NA> struct LayP {
  static constexpr int XS = NA * 128;
  static constexpr int OQ = 0, OK = KQLN ? NA * FSTR * 4 : 4 * XS, OG = KQLN ? 2 * OK : 2 * XS, OV = KQLN ? OG + 2 * XS : 6 * XS;
  static constexpr int ACT = KQLN ? OV + 2 * XS : 8 * XS;
  static constexpr int O_BAR = WB + ((ACT + 15) & ~15), SMEM = O_BAR + 16;
  static_assert(NA % 16 == 0 && SMEM <= 232448, "pre90t tile");
};
DEVI void allbar() { asm volatile("bar.sync 0, 512;" ::: "memory"); }

template <int NA, bool PF>                                // PF: the next tile's rows are read during this tile's products
DEVI void body(const CUtensorMap* mw, const T* __restrict__ x, const T* __restrict__ mod, const T* __restrict__ mkv, const float* __restrict__ bq,
               const float* __restrict__ bs, T* __restrict__ q, T* __restrict__ sg, T* __restrict__ k, T* __restrict__ v, T* __restrict__ x1s,
               T* __restrict__ xkvs, int M, int nmod, float eps, int save, int par, int early, const float* __restrict__ kq, float kq_eps,
               T* __restrict__ qkr) {
  using Y = LayP<NA>;
  constexpr int XS = Y::XS, RP = NA / 16, RW = NA / 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), full = base + Y::O_BAR;
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  uint8_t* act = sm + WB;
  const uint32_t ua = base + WB;
  const int ntile = (M + NA - 1) / NA;
  auto weights = [&]() {
    if (tid) return;
    mb_expect(full, WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mw, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mw, full, 64, 0, m);
    }
  };
  if (tid == 0) { mb_init(full, 1); mb_fence_init(); if (early) weights(); }
  pdl_wait();
  pdl_trigger();
  if (!early) weights();
  T* __restrict__ dst = wg == 0 ? q : wg == 1 ? sg : wg == 2 ? k : v;
  const uint32_t uo = ua + (wg == 0 ? Y::OQ : wg == 1 ? Y::OG : wg == 2 ? Y::OK : Y::OV);
  uint2 vx[RP], v1[RP], v2[RP], v3[RP], v4[RP];            // a tile's input rows
  auto load = [&](int b) {
    const int row0 = min(b * NA, M - NA) + wall * RP, m0 = row0 % nmod;
#pragma unroll
    for (int r = 0; r < RP; ++r) vx[r] = ldg2(reinterpret_cast<const uint2*>(x + (size_t)row0 * 128) + 32 * r + lane);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const int mr = m0 + r >= nmod ? m0 + r - nmod : m0 + r;
      const uint2* p = reinterpret_cast<const uint2*>(mod + (size_t)mr * 768);
      v1[r] = ldg2(p + lane);
      v2[r] = ldg2(p + 32 + lane);
    }
    if (par != 2) {
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const int mr = m0 + r >= nmod ? m0 + r - nmod : m0 + r;
        const uint2* p = reinterpret_cast<const uint2*>(mkv + (size_t)mr * 256);
        v3[r] = ldg2(p + lane);
        v4[r] = ldg2(p + 32 + lane);
      }
    }
  };
  if (PF) load(blockIdx.x);
  for (int b = blockIdx.x; b < ntile; b += gridDim.x) {
    const int t0 = min(b * NA, M - NA);                    // the last tile ends at row M (rows done twice: the same bytes)
    {
      const int row0 = t0 + wall * RP;
      if (!PF) load(b);
      float4 y[RP];
      float mean[RP], rs[RP];
#pragma unroll
      for (int r = 0; r < RP; ++r) y[r] = up4(vx[r]);
      rows_stats(y, eps, mean, rs, RMS);
      uint2 p1[RP];
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const float4 s = up4(v1[r]), h = up4(v2[r]);
        const float m = mean[r], g = rs[r];
        p1[r] = make_uint2(pk((y[r].x - m) * g * s.x + h.x, (y[r].y - m) * g * s.y + h.y), pk((y[r].z - m) * g * s.z + h.z, (y[r].w - m) * g * s.w + h.w));
        stx<NA>(act, wall * RP + r, lane, p1[r]);
        if (save) reinterpret_cast<uint2*>(x1s + (size_t)(row0 + r) * 128)[lane] = p1[r];
      }
      if (par != 2) {
        const float4 sb = reinterpret_cast<const float4*>(bs)[lane];
        if (par == 0) {
#pragma unroll
          for (int r = 0; r < RP; ++r) y[r] = up4(p1[r]);
          rows_stats(y, eps, mean, rs, RMS);
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          const float4 s = up4(v3[r]), h = up4(v4[r]);
          const float m = mean[r], g = rs[r];
          const uint2 p = make_uint2(pk((y[r].x - m) * g * cond_act(s.x + sb.x) + h.x, (y[r].y - m) * g * cond_act(s.y + sb.y) + h.y),
                                     pk((y[r].z - m) * g * cond_act(s.z + sb.z) + h.z, (y[r].w - m) * g * cond_act(s.w + sb.w) + h.w));
          stx<NA>(act + 2 * XS, wall * RP + r, lane, p);
          if (save) reinterpret_cast<uint2*>(xkvs + (size_t)(row0 + r) * 128)[lane] = p;
        }
      }
    }
    proxy_fence();
    allbar();
    if (b == (int)blockIdx.x) mb_wait(full, 0);
    if (PF && b + (int)gridDim.x < ntile) load(b + gridDim.x);
    float d0[NA / 2], d1[NA / 2];
    {
      const uint32_t w = base + wg * 32768, ux = ua + (wg >= 2 && par != 2 ? 2 * XS : 0);
      fenceF(d0); fenceF(d1);
      wg_fence();
      gemm_t<NA, 2, false>(d0, w, 16384, ux);
      gemm_t<NA, 2, false>(d1, w + 8192, 16384, ux);
      wg_commit();
      wg_wait();
      fenceF(d0); fenceF(d1);
    }
    // rows g, g + 8 of the warp's 16 channels of a half: their memory column (lane order, row90.cuh pcol)
    const int g = lane >> 2, t = lane & 3;
    auto mcol = [&](int half, int hi) { const int L = 16 * warp + g + 8 * hi; return 64 * half + pcol(L >> 3, (L & 7) >> 1) + (L & 1); };
    if (wg == 0) {
      const float b00 = bq[mcol(0, 0)], b01 = bq[mcol(0, 1)], b10 = bq[mcol(1, 0)], b11 = bq[mcol(1, 1)];
#pragma unroll
      for (int i = 0; i < NA / 8; ++i) {
        d0[4 * i] += b00; d0[4 * i + 1] += b00; d0[4 * i + 2] += b01; d0[4 * i + 3] += b01;
        d1[4 * i] += b10; d1[4 * i + 1] += b10; d1[4 * i + 2] += b11; d1[4 * i + 3] += b11;
      }
    } else if (wg == 1) {
#pragma unroll
      for (int i = 0; i < NA / 2; ++i) { d0[i] = sigm(d0[i]); d1[i] = sigm(d1[i]); }
    }
    allbar();                                              // the x tiles are dead: the outputs go over them
    const bool raw = KQLN && !(wg & 1);
    float* sf = reinterpret_cast<float*>(act + (wg == 0 ? Y::OQ : Y::OK));
    if (raw) {
      const int c00 = mcol(0, 0), c01 = mcol(0, 1), c10 = mcol(1, 0), c11 = mcol(1, 1);
#pragma unroll
      for (int i = 0; i < NA / 8; ++i)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float* p = sf + (8 * i + 2 * t + e) * FSTR;
          p[c00] = d0[4 * i + e]; p[c01] = d0[4 * i + 2 + e]; p[c10] = d1[4 * i + e]; p[c11] = d1[4 * i + 2 + e];
        }
    } else {
#if QKV_F16   // opt-in (FOLDJET_CF_ATOM_APPROX): q, k, v as f16 for lattn90_cfa.cu; the gate stays bf16
      if (wg != 1) {
        put_fh<NA>(uo, d0, warp, lane);
        put_fh<NA>(uo + XS, d1, warp, lane);
      } else
#endif
      {
        put_f<NA>(uo, d0, warp, lane);
        put_f<NA>(uo + XS, d1, warp, lane);
      }
    }
    wgbar(wg);
    const int row1 = t0 + warp * RW;
    if (raw) {
      const float4 ww = reinterpret_cast<const float4*>(kq + (wg == 2 ? 256 : 0))[lane], bb = reinterpret_cast<const float4*>(kq + (wg == 2 ? 384 : 128))[lane];
      constexpr int H = NA / 8;                            // half the rows at a time (registers)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float4 y[H];
        float mean[H], rs[H];
#pragma unroll
        for (int r = 0; r < H; ++r) y[r] = reinterpret_cast<const float4*>(sf + (warp * RW + hh * H + r) * FSTR)[lane];
        rows_stats(y, kq_eps, mean, rs, false);
#pragma unroll
        for (int r = 0; r < H; ++r) {
          const int row = row1 + hh * H + r;
          const float m = mean[r], s = rs[r];
#if QKV_F16
          reinterpret_cast<uint2*>(dst + (size_t)row * 128)[lane] =
              make_uint2(pkh((y[r].x - m) * s * ww.x + bb.x, (y[r].y - m) * s * ww.y + bb.y), pkh((y[r].z - m) * s * ww.z + bb.z, (y[r].w - m) * s * ww.w + bb.w));
#else
          reinterpret_cast<uint2*>(dst + (size_t)row * 128)[lane] =
              make_uint2(pk((y[r].x - m) * s * ww.x + bb.x, (y[r].y - m) * s * ww.y + bb.y), pk((y[r].z - m) * s * ww.z + bb.z, (y[r].w - m) * s * ww.w + bb.w));
#endif
          if (save) reinterpret_cast<uint2*>(qkr + (size_t)row * 256 + (wg == 2 ? 128 : 0))[lane] = make_uint2(pk(y[r].x, y[r].y), pk(y[r].z, y[r].w));
        }
      }
    } else {
      const uint8_t* so = act + (uo - ua);
#pragma unroll
      for (int r = 0; r < RW; ++r)
        reinterpret_cast<uint2*>(dst + (size_t)(row1 + r) * 128)[lane] = ldx<NA>(so, warp * RW + r, lane);
    }
    allbar();
  }
}
}  // namespace

#define PRE90T(NAME, NA, PF)                                                                                                                      \
  extern "C" __global__ __launch_bounds__(512, 1) void pre90t_##NAME(                                                                     \
      const __grid_constant__ CUtensorMap mw, const T* __restrict__ x, const T* __restrict__ mod, const T* __restrict__ mkv,              \
      const float* __restrict__ bq, const float* __restrict__ bs, T* __restrict__ q, T* __restrict__ sg, T* __restrict__ k,               \
      T* __restrict__ v, T* __restrict__ x1s, T* __restrict__ xkvs, int M, int nmod, float eps, int save, int par, int early,             \
      const float* __restrict__ kq, float kq_eps, T* __restrict__ qkr) {                                                                  \
    body<NA, PF>(&mw, x, mod, mkv, bq, bs, q, sg, k, v, x1s, xkvs, M, nmod, eps, save, par, early, kq, kq_eps, qkr);                          \
  }
PRE90T(16, 16, false)
PRE90T(32, 32, false)
PRE90T(48, 48, false)
PRE90T(64, 64, false)
PRE90T(64p, 64, true)
#if !KQLN
PRE90T(80, 80, false)
#endif
