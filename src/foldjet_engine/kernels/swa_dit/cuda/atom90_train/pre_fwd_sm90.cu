// pre_fwd_sm90.cu — Endgame H100 (sm_90a) forward pre-attention AdaLN + QKV projection kernel (pre90t_v2).
//
// Upgrades over sm90_atom/pre90t.cu (which had 20.6% barrier stall, 16.6% mio_throttle, 44.6% DRAM SOL):
//   1. Keeps contiguous 64/80-row DRAM bursts (avoids cross-sample TLB/page thrashing; mod/mkv already hit L2!).
//   2. Moves allbar() BEFORE the per-WG bq/sigm epilogue (right after wg_wait()), eliminating WG 0/2/3 stalling
//      on WG 1's 64/80 sigm() SFU ops.
//   3. Overlaps next tile's (x, mod, mkv) prefetch directly with WGMMA execution (between wg_commit() & wg_wait()!).
//   4. Zero register spills (0B stack/spill).
// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include "rms90.cuh"
#include "row90t.cuh"

using namespace r90;

namespace {

constexpr float F8_ACT_SC = 4.f;
DEVI uint32_t f4_to_e4x4(float4 v, float sc) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y * sc), "f"(v.x * sc));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w * sc), "f"(v.z * sc));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

constexpr int PRE_WB = 4 * 32768;
DEVI void allbar() { asm volatile("bar.sync 0, 512;" ::: "memory"); }

template <int NA>
struct LayPreV2 {
  static constexpr int XS = NA * 128;
  static constexpr int OQ = 0, OG = 2 * XS, OK = 4 * XS, OV = 6 * XS;
  static constexpr int ACT = 8 * XS;
  static constexpr int O_BAR = PRE_WB + ((ACT + 15) & ~15);
  static constexpr int SMEM = O_BAR + 16;
  static_assert(NA % 16 == 0 && SMEM <= 232448, "pre90t_v2 tile");
};

template <int NA, bool PF, bool FP8_SAVE = false>
DEVI void pre_body_v2(const CUtensorMap* mw, const T* __restrict__ x, const T* __restrict__ mod,
                      const T* __restrict__ mkv, const float* __restrict__ bq, const float* __restrict__ bs,
                      T* __restrict__ q, T* __restrict__ sg, T* __restrict__ k, T* __restrict__ v,
                      void* __restrict__ x1s, void* __restrict__ xkvs, int M, int nmod, float eps,
                      int save, int par, int early) {
  using Y = LayPreV2<NA>;
  constexpr int XS = Y::XS, RP = NA / 16, RW = NA / 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), full = base + Y::O_BAR;
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  uint8_t* act = sm + PRE_WB;
  const uint32_t ua = base + PRE_WB;
  const int ntile = (M + NA - 1) / NA;

  auto weights = [&]() {
    if (tid) return;
    mb_expect(full, PRE_WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mw, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mw, full, 64, 0, m);
    }
  };
  if (tid == 0) {
    mb_init(full, 1);
    mb_fence_init();
    if (early) weights();
  }
  pdl_wait();
  pdl_trigger();
  if (!early) weights();

  T* __restrict__ dst = wg == 0 ? q : wg == 1 ? sg : wg == 2 ? k : v;
  const uint32_t uo = ua + (wg == 0 ? Y::OQ : wg == 1 ? Y::OG : wg == 2 ? Y::OK : Y::OV);

  uint2 vx[RP], v1[RP], v2[RP], v3[RP], v4[RP];
  auto load = [&](int b) {
    const int row0 = min(b * NA, M - NA) + wall * RP, m0 = row0 % nmod;
#pragma unroll
    for (int r = 0; r < RP; ++r) vx[r] = ldg2(reinterpret_cast<const uint2*>(x + (size_t)row0 * 128) + 32 * r + lane);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const int mr = m0 + r >= nmod ? m0 + r - nmod : m0 + r;
      const uint2* pm = reinterpret_cast<const uint2*>(mod + (size_t)mr * 768);
      v1[r] = ldg2(pm + lane);
      v2[r] = ldg2(pm + 32 + lane);
    }
    if (par != 2) {
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const int mr = m0 + r >= nmod ? m0 + r - nmod : m0 + r;
        const uint2* pk_m = reinterpret_cast<const uint2*>(mkv + (size_t)mr * 256);
        v3[r] = ldg2(pk_m + lane);
        v4[r] = ldg2(pk_m + 32 + lane);
      }
    }
  };

  if (PF && (int)blockIdx.x < ntile) load(blockIdx.x);

  for (int b = blockIdx.x; b < ntile; b += gridDim.x) {
    const int t0 = min(b * NA, M - NA);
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
        p1[r] = make_uint2(
            pk((y[r].x - m) * g * s.x + h.x, (y[r].y - m) * g * s.y + h.y),
            pk((y[r].z - m) * g * s.z + h.z, (y[r].w - m) * g * s.w + h.w));
        stx<NA>(act, wall * RP + r, lane, p1[r]);
        if (save) {
          if constexpr (FP8_SAVE) {
            reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(x1s) + (size_t)(row0 + r) * 128)[lane] =
                f4_to_e4x4(up4(p1[r]), F8_ACT_SC);
          } else {
            reinterpret_cast<uint2*>(reinterpret_cast<T*>(x1s) + (size_t)(row0 + r) * 128)[lane] = p1[r];
          }
        }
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
          const uint2 p = make_uint2(
              pk((y[r].x - m) * g * cond_act(s.x + sb.x) + h.x, (y[r].y - m) * g * cond_act(s.y + sb.y) + h.y),
              pk((y[r].z - m) * g * cond_act(s.z + sb.z) + h.z, (y[r].w - m) * g * cond_act(s.w + sb.w) + h.w));
          stx<NA>(act + 2 * XS, wall * RP + r, lane, p);
          if (save) {
            if constexpr (FP8_SAVE) {
              reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(xkvs) + (size_t)(row0 + r) * 128)[lane] =
                  f4_to_e4x4(up4(p), F8_ACT_SC);
            } else {
              reinterpret_cast<uint2*>(reinterpret_cast<T*>(xkvs) + (size_t)(row0 + r) * 128)[lane] = p;
            }
          }
        }
      }
    }

    proxy_fence();
    allbar();
    if (b == (int)blockIdx.x) mb_wait(full, 0);

    float d0[NA / 2], d1[NA / 2];
    {
      const uint32_t w = base + wg * 32768, ux = ua + (wg >= 2 && par != 2 ? 2 * XS : 0);
      fenceF(d0);
      fenceF(d1);
      wg_fence();
      gemm_t<NA, 2, false>(d0, w, 16384, ux);
      gemm_t<NA, 2, false>(d1, w + 8192, 16384, ux);
      wg_commit();
      // Overlap next tile's HBM loads directly with WGMMA execution!
      if (PF && b + (int)gridDim.x < ntile) load(b + gridDim.x);
      wg_wait();
      fenceF(d0);
      fenceF(d1);
    }

    // Zero-skew barrier right after wg_wait() (x1/xkv are dead; WG 0/2/3 no longer wait for WG 1's sigm!)
    allbar();

    const int g = lane >> 2;
    auto mcol = [&](int half, int hi) {
      const int L = 16 * warp + g + 8 * hi;
      return 64 * half + pcol(L >> 3, (L & 7) >> 1) + (L & 1);
    };
    if (wg == 0) {
      const float b00 = bq[mcol(0, 0)], b01 = bq[mcol(0, 1)], b10 = bq[mcol(1, 0)], b11 = bq[mcol(1, 1)];
#pragma unroll
      for (int i = 0; i < NA / 8; ++i) {
        d0[4 * i] += b00; d0[4 * i + 1] += b00; d0[4 * i + 2] += b01; d0[4 * i + 3] += b01;
        d1[4 * i] += b10; d1[4 * i + 1] += b10; d1[4 * i + 2] += b11; d1[4 * i + 3] += b11;
      }
    } else if (wg == 1) {
#pragma unroll
      for (int i = 0; i < NA / 2; ++i) {
        d0[i] = sigm(d0[i]);
        d1[i] = sigm(d1[i]);
      }
    }

    put_f<NA>(uo, d0, warp, lane);
    put_f<NA>(uo + XS, d1, warp, lane);
    wgbar(wg);

    const int row1 = t0 + warp * RW;
    const uint8_t* so = act + (uo - ua);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      reinterpret_cast<uint2*>(dst + (size_t)(row1 + r) * 128)[lane] = ldx<NA>(so, warp * RW + r, lane);
    }
    allbar();
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(512, 1) void pre90t_v2_64p(
    const __grid_constant__ CUtensorMap mw, const T* __restrict__ x, const T* __restrict__ mod,
    const T* __restrict__ mkv, const float* __restrict__ bq, const float* __restrict__ bs,
    T* __restrict__ q, T* __restrict__ sg, T* __restrict__ k, T* __restrict__ v,
    T* __restrict__ x1s, T* __restrict__ xkvs, int M, int nmod, float eps, int save, int par, int early) {
  pre_body_v2<64, true, false>(&mw, x, mod, mkv, bq, bs, q, sg, k, v, x1s, xkvs, M, nmod, eps, save, par, early);
}

extern "C" __global__ __launch_bounds__(512, 1) void pre90t_v2_64p_f8io(
    const __grid_constant__ CUtensorMap mw, const T* __restrict__ x, const T* __restrict__ mod,
    const T* __restrict__ mkv, const float* __restrict__ bq, const float* __restrict__ bs,
    T* __restrict__ q, T* __restrict__ sg, T* __restrict__ k, T* __restrict__ v,
    uint8_t* __restrict__ x1s, uint8_t* __restrict__ xkvs, int M, int nmod, float eps, int save, int par, int early) {
  pre_body_v2<64, true, true>(&mw, x, mod, mkv, bq, bs, q, sg, k, v, x1s, xkvs, M, nmod, eps, save, par, early);
}
