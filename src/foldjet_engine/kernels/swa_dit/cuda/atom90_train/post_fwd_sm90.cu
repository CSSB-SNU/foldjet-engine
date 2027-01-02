// post_fwd_sm90.cu — Endgame H100 (sm_90a) forward post-attention + SwiGLU FFN kernel (post90t_v2).
//
// Upgrades over sm90_atom/post90t.cu (which had 26.1% stall_long_scoreboard, 44% DRAM SOL):
//   - Prefetches next tile's (a, sg, o) into registers during the FFN WGMMA loop (when LSU is idle and
//     ~70 registers per thread are free under setmaxnreg 240!), hiding the HBM load latency completely.
// SPDX-License-Identifier: Apache-2.0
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

constexpr int NCH4 = 4;
constexpr int STG = 32768 + 16384;  // [Wa; Wb] (or Wo) | Wd
constexpr int O_WD = 32768;
constexpr int LIMIT = 232448;

template <int NA> struct LayV2 {
  static constexpr int XS = NA * 128;
  static constexpr int ACT = 5 * XS;
  static constexpr int FIT = (LIMIT - 64 - 2 * ACT) / STG;
  static constexpr int NMAX = NA > 40 ? 2 : 4, NST = FIT > NMAX ? NMAX : FIT;
  static constexpr int O_ACT = NST * STG, O_BAR = O_ACT + 2 * ACT, SMEM = O_BAR + 16 * NST;
  static_assert(NST >= 2 && NA % 8 == 0 && SMEM <= LIMIT, "post90t_v2 tile");
};

template <int NA, bool FP8_X2 = false>
DEVI void body_v2(const CUtensorMap* mo, const CUtensorMap* mab, const CUtensorMap* md,
                  const T* __restrict__ a, const T* __restrict__ o, const T* __restrict__ sg,
                  const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us,
                  T* __restrict__ a2s, void* __restrict__ x2s, T* __restrict__ ts,
                  int M, int nmod, float eps, int save) {
  using Y = LayV2<NA>;
  constexpr int NST = Y::NST, XS = Y::XS, RW = NA / 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), full = base + Y::O_BAR, empty = full + 8 * NST;
  const int tid = threadIdx.x, lane = tid & 31, warp = (tid >> 5) & 3;
  const int ntile = (M + 2 * NA - 1) / (2 * NA);
  const int role = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { mb_init(full + 8 * s, 1); mb_init(empty + 8 * s, 2); }
    mb_fence_init();
  }
  __syncthreads();
  if (role == 0) {
    reg_dec();
    if (tid == 0) {
      int n = 0;
      for (int b = blockIdx.x; b < ntile; b += gridDim.x)
        for (int j = -1; j < NCH4; ++j, ++n) {
          const int s = n % NST;
          const uint32_t st = base + s * STG, bar = full + 8 * s;
          if (n >= NST) mb_wait(empty + 8 * s, (n / NST - 1) & 1);
          mb_expect(bar, j < 0 ? 32768 : STG);
          const CUtensorMap* m = j < 0 ? mo : mab;
          const int z = j < 0 ? 0 : j;
          tma3d(st, m, bar, 0, 0, z);
          tma3d(st + 16384, m, bar, 64, 0, z);
          if (j < 0) continue;
          tma3d(st + O_WD, md, bar, 0, 0, j);
        }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;" ::: "memory");
  const int wg = role - 1;
  uint8_t* act = sm + Y::O_ACT + wg * Y::ACT;
  uint8_t *sX = act, *sA = act + 2 * XS;
  const uint32_t uX = su(sX), uA = su(sA), uH = uA + 2 * XS;
  int n = 0;
  pdl_wait();

  // Prefetch buffers for next tile's (a, sg, o)
  uint2 va_pf[RW], vg_pf[RW], vo_pf[RW];
  auto prefetch_a = [&](int b_idx) {
    const int r0 = min((b_idx * 2 + wg) * NA, M - NA) + warp * RW;
#pragma unroll
    for (int r = 0; r < RW; ++r) va_pf[r] = reinterpret_cast<const uint2*>(a + (size_t)r0 * 128)[r * 32 + lane];
  };
  auto prefetch_g = [&](int b_idx) {
    const int r0 = min((b_idx * 2 + wg) * NA, M - NA) + warp * RW;
#pragma unroll
    for (int r = 0; r < RW; ++r) vg_pf[r] = reinterpret_cast<const uint2*>(sg + (size_t)r0 * 128)[r * 32 + lane];
  };
  auto prefetch_o = [&](int b_idx) {
    const int r0 = min((b_idx * 2 + wg) * NA, M - NA) + warp * RW;
#pragma unroll
    for (int r = 0; r < RW; ++r) vo_pf[r] = ldg2(reinterpret_cast<const uint2*>(o + (size_t)r0 * 128) + r * 32 + lane);
  };

  if ((int)blockIdx.x < ntile) {
    prefetch_a(blockIdx.x);
    prefetch_g(blockIdx.x);
    prefetch_o(blockIdx.x);
  }

  for (int b = blockIdx.x; b < ntile; b += gridDim.x) {
    const int row0 = min((b * 2 + wg) * NA, M - NA) + warp * RW, m0 = row0 % nmod;
    auto rm = [&](int col, int r) {
      return (reinterpret_cast<const uint2*>(mod) + (size_t)(m0 + r >= nmod ? m0 - nmod : m0) * 192)[r * 192 + col / 4 + lane];
    };
    auto wr = [&](T* p, int r, uint2 v) { reinterpret_cast<uint2*>(p + (size_t)row0 * 128)[r * 32 + lane] = v; };
    uint2 va[RW], vs[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      va[r] = va_pf[r];
      const float4 x = up4(vo_pf[r]);
      const float4 y = up4(vg_pf[r]);
      stx<NA>(sX, warp * RW + r, lane, make_uint2(pk(x.x * y.x, x.y * y.y), pk(x.z * y.z, x.w * y.w)));
    }
    {  // u^T = Wo gated^T
      proxy_fence();
      wgbar(wg);
      const int s = n % NST;
      mb_wait(full + 8 * s, (n / NST) & 1);
      const uint32_t w = base + s * STG;
      float u0[NA / 2], u1[NA / 2];
      fenceF(u0); fenceF(u1);
      wg_fence();
      gemm_t<NA, 2, false>(u0, w, 16384, uX);
      gemm_t<NA, 2, false>(u1, w + 8192, 16384, uX);
      wg_commit();
      // Overlap mod_so/mod_s2/mod_b2 loads with Wo WGMMA execution!
      uint2 vc[RW], vb[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) vs[r] = rm(256, r);
#pragma unroll
      for (int r = 0; r < RW; ++r) vc[r] = rm(384, r);
#pragma unroll
      for (int r = 0; r < RW; ++r) vb[r] = rm(512, r);
      wg_wait();
      fenceF(u0); fenceF(u1);
      if ((tid & 127) == 0) mb_arrive(empty + 8 * s);
      ++n;
      put_f<NA>(uA, u0, warp, lane);
      put_f<NA>(uA + XS, u1, warp, lane);
      // a2 = a + so u;  x2 = LN(a2) s2 + bi2
      wgbar(wg);
      constexpr int G = RW <= 8 ? RW : RW % 5 == 0 ? 5 : 8;
#pragma unroll
      for (int r0 = 0; r0 < RW; r0 += G) {
        float4 y[G];
        float mean[G], rs[G];
#pragma unroll
        for (int i = 0; i < G; ++i) {
          const int r = r0 + i;
          const uint2 pu = ldx<NA>(sA, warp * RW + r, lane);
          const float4 u = up4(pu), so = up4(vs[r]), x = up4(va[r]);
          float4 v = make_float4(so.x * u.x, so.y * u.y, so.z * u.z, so.w * u.w);
          v = up4(make_uint2(pk(v.x, v.y), pk(v.z, v.w)));
          const uint2 p2 = make_uint2(pk(x.x + v.x, x.y + v.y), pk(x.z + v.z, x.w + v.w));
          stx<NA>(sA, warp * RW + r, lane, p2);
          if (save) { wr(us, r, pu); wr(a2s, r, p2); }
          y[i] = up4(p2);
        }
        rows_stats(y, eps, mean, rs, false);
#pragma unroll
        for (int i = 0; i < G; ++i) {
          const int r = r0 + i;
          const float q = rs[i], m = mean[i];
          const float4 sc = up4(vc[r]);
          const float4 sh = up4(vb[r]);
          const uint2 p2 = make_uint2(pk((y[i].x - m) * q * sc.x + sh.x, (y[i].y - m) * q * sc.y + sh.y),
                                      pk((y[i].z - m) * q * sc.z + sh.z, (y[i].w - m) * q * sc.w + sh.w));
          stx<NA>(sX, warp * RW + r, lane, p2);
          if (save) {
            if constexpr (FP8_X2) {
              reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(x2s) + (size_t)row0 * 128)[r * 32 + lane] =
                  f4_to_e4x4(up4(p2), F8_ACT_SC);
            } else {
              wr(reinterpret_cast<T*>(x2s), r, p2);
            }
          }
        }
      }
    }
    proxy_fence();
    wgbar(wg);
    float t0[NA / 2], t1[NA / 2];
    fenceF(t0); fenceF(t1);
    int prev = -1;
#pragma unroll 1
    for (int j = 0; j < NCH4; ++j, ++n) {
      const int s = n % NST;
      mb_wait(full + 8 * s, (n / NST) & 1);
      const uint32_t w = base + s * STG;
      float ga[NA / 2], vb[NA / 2];
      fenceF(ga);
      wg_fence();
      gemm_t<NA, 2, false>(ga, w, 16384, uX);
      wg_commit();
      fenceF(vb);
      wg_fence();
      gemm_t<NA, 2, false>(vb, w + 8192, 16384, uX);
      wg_commit();
      // Stagger next tile's (a, sg, o) + current mod_st HBM prefetch across the 4 FFN chunks while LSU is idle!
      const bool has_next = (b + (int)gridDim.x < ntile);
      if (j == 0 && has_next) prefetch_a(b + gridDim.x);
      else if (j == 1 && has_next) prefetch_g(b + gridDim.x);
      else if (j == 2 && has_next) prefetch_o(b + gridDim.x);
      else if (j == 3) {
#pragma unroll
        for (int r = 0; r < RW; ++r) vs[r] = rm(640, r);
      }
      wg_waitn<1>();
      fenceF(ga); fenceF(t0); fenceF(t1);
      if (prev >= 0 && (tid & 127) == 0) mb_arrive(empty + 8 * prev);
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {
        const float2 v = up(pk(ga[2 * i], ga[2 * i + 1]));
        ga[2 * i] = silu(v.x);
        ga[2 * i + 1] = silu(v.y);
      }
      wg_wait();
      fenceF(vb);
      uint32_t h[NA / 4];
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {
        const float2 y = up(pk(vb[2 * i], vb[2 * i + 1]));
        const float2 x = up(pk(ga[2 * i], ga[2 * i + 1]));
        h[i] = pk(x.x * y.x, x.y * y.y);
      }
      put_t<NA>(uH, h, warp, lane);
      proxy_fence();
      wgbar(wg);
      wg_fence();
      if (j == 0) {
        gemm_t<NA, 1, false>(t0, w + O_WD, 0, uH);
        gemm_t<NA, 1, false>(t1, w + O_WD + 8192, 0, uH);
      } else {
        gemm_t<NA, 1, true>(t0, w + O_WD, 0, uH);
        gemm_t<NA, 1, true>(t1, w + O_WD + 8192, 0, uH);
      }
      wg_commit();
      prev = s;
    }
    {  // out = a2 + st t (vs = rm(640) and next tile's a/sg/o were already prefetched in j=0..3!)
      wg_wait();
      fenceF(t0); fenceF(t1);
      if ((tid & 127) == 0) mb_arrive(empty + 8 * prev);
      put_f<NA>(uX, t0, warp, lane);
      put_f<NA>(uX + XS, t1, warp, lane);
      wgbar(wg);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const uint2 pt = ldx<NA>(sX, warp * RW + r, lane);
        const float4 t = up4(pt), st = up4(vs[r]), x = up4(ldx<NA>(sA, warp * RW + r, lane));
        float4 v = make_float4(st.x * t.x, st.y * t.y, st.z * t.z, st.w * t.w);
        v = up4(make_uint2(pk(v.x, v.y), pk(v.z, v.w)));
        wr(out, r, make_uint2(pk(x.x + v.x, x.y + v.y), pk(x.z + v.z, x.w + v.w)));
        if (save) wr(ts, r, pt);
      }
      wgbar(wg);
    }
  }
  pdl_trigger();
}
}  // namespace

extern "C" __global__ __launch_bounds__(384, 1) void post90t_v2_32(
    const __grid_constant__ CUtensorMap mo, const __grid_constant__ CUtensorMap mab,
    const __grid_constant__ CUtensorMap md, const T* __restrict__ a, const T* __restrict__ o,
    const T* __restrict__ sg, const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us,
    T* __restrict__ a2s, T* __restrict__ x2s, T* __restrict__ ts, int M, int nmod, float eps, int save) {
  body_v2<32>(&mo, &mab, &md, a, o, sg, mod, out, us, a2s, x2s, ts, M, nmod, eps, save);
}

extern "C" __global__ __launch_bounds__(384, 1) void post90t_v2_40(
    const __grid_constant__ CUtensorMap mo, const __grid_constant__ CUtensorMap mab,
    const __grid_constant__ CUtensorMap md, const T* __restrict__ a, const T* __restrict__ o,
    const T* __restrict__ sg, const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us,
    T* __restrict__ a2s, T* __restrict__ x2s, T* __restrict__ ts, int M, int nmod, float eps, int save) {
  body_v2<40, false>(&mo, &mab, &md, a, o, sg, mod, out, us, a2s, x2s, ts, M, nmod, eps, save);
}

extern "C" __global__ __launch_bounds__(384, 1) void post90t_v2_32_f8io(
    const __grid_constant__ CUtensorMap mo, const __grid_constant__ CUtensorMap mab,
    const __grid_constant__ CUtensorMap md, const T* __restrict__ a, const T* __restrict__ o,
    const T* __restrict__ sg, const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us,
    T* __restrict__ a2s, uint8_t* __restrict__ x2s, T* __restrict__ ts, int M, int nmod, float eps, int save) {
  body_v2<32, true>(&mo, &mab, &md, a, o, sg, mod, out, us, a2s, x2s, ts, M, nmod, eps, save);
}

extern "C" __global__ __launch_bounds__(384, 1) void post90t_v2_40_f8io(
    const __grid_constant__ CUtensorMap mo, const __grid_constant__ CUtensorMap mab,
    const __grid_constant__ CUtensorMap md, const T* __restrict__ a, const T* __restrict__ o,
    const T* __restrict__ sg, const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us,
    T* __restrict__ a2s, uint8_t* __restrict__ x2s, T* __restrict__ ts, int M, int nmod, float eps, int save) {
  body_v2<40, true>(&mo, &mab, &md, a, o, sg, mod, out, us, a2s, x2s, ts, M, nmod, eps, save);
}
