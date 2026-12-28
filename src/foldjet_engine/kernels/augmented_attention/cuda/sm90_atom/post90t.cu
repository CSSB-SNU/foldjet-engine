// post90t.cu — post90 (gated out-projection, residual, AdaLN 2, SwiGLU, squeeze, residual; bf16) with the atoms as the wgmma N.
//
// post90 tiles the atoms by 64 (its wgmma M), one warpgroup and one pass over the 224 KB of weights per 64 rows: two CTAs an SM, so
// 20480 rows are 320 CTAs = two waves, and the weight traffic and the per-CTA latency chain are most of the kernel. Here every product
// is transposed (out^T = W^T-tile x^T): the weights are the A operand (64 output channels from the TMA stages), the atoms the B operand
// at N = NA (K-major [atom][channel] tiles), so the tile height is free, and TWO consumer warpgroups of NA atoms each read the same
// weight stage: 2 NA rows a pass over the weights. NA is chosen by the caller so that the rows are about one CTA per SM
// (``sm90_atom.post_t_na``); a CTA is persistent (tiles b, b + grid, ...).
//
//   producer warpgroup   one thread: the weight ring (Wo | per hidden chunk j [Wa_j; Wb_j] (Wu_j) Wd_j) by TMA, issued ahead of the consumers' PDL wait
//   consumer warpgroup   prologue rows (4 columns a lane) -> x^T tiles; the MMAs; stmatrix .trans back to [atom][channel]
//
// Same roundings as post90 (every stored or MMA-fed value is rounded to bf16 at the same place); only the order of the sums differs.
// The idea (atoms as N, SS operands, the alternating gate / value groups behind the previous squeeze) is colabfold-cuda's
// af3/src/atomffn90t.cuh @ 147b299c2480468cd6f58784368d408c1cdc2853 (Beerware, Sergey Ovchinnikov and contributors); the kernel is written
// for this engine's weight packs, options and roundings.
// SPDX-License-Identifier: Apache-2.0
#include "row90t.cuh"
using namespace r90;
#ifndef UP
#define UP 0
#endif
#ifndef NOOUT
#define NOOUT 0
#endif
#ifndef PARS
#define PARS 0
#endif
#ifndef SWA                                                // ESMFold2's SWA block (kernels/swa_dit): sg is the raw gate, sigmoid here; the
#define SWA 0                                              // table is [.. | gate | shift | 1 + scale | gate] in fp32; fewer
#endif                                                     // roundings: none on the gate products, nor on a, b before silu(a) b
#ifndef RMS
#define RMS 0
#endif

namespace {
constexpr int NCH4 = 4;                                    // hidden chunks of 64
constexpr int STG = 32768 + (UP ? 16384 : 0) + 16384;      // [Wa; Wb] (or Wo) | Wu | Wd
constexpr int O_WD = 32768 + (UP ? 16384 : 0);
#if UP
constexpr int O_WU = 32768;
#endif
constexpr int LIMIT = 232448;
#ifndef CREG
#define CREG "240"
#endif

#if SWA
typedef float4 MV;                                         // four table values
DEVI float4 mv4(float4 v) { return v; }
DEVI uint2 mv2(float4 v) { return make_uint2(pk(v.x, v.y), pk(v.z, v.w)); }
#else
typedef uint2 MV;
DEVI float4 mv4(uint2 v) { return up4(v); }
DEVI uint2 mv2(uint2 v) { return v; }
#endif
constexpr int C_SC = SWA ? 512 : 384, C_SH = SWA ? 384 : 512;   // the AdaLN 2 scale / shift columns of the table

template <int NA> struct Lay {
  static constexpr int XS = NA * 128;                      // a 64-channel k-block [NA][64] bf16
  static constexpr int ACT = 5 * XS;                       // x (2) | a2 (2) | h (1)
  static constexpr int FIT = (LIMIT - 64 - 2 * ACT) / STG;
  static constexpr int NMAX = NA > 40 ? 2 : 4, NST = FIT > NMAX ? NMAX : FIT;
  static constexpr int O_ACT = NST * STG, O_BAR = O_ACT + 2 * ACT, SMEM = O_BAR + 16 * NST;
  static_assert(NST >= 2 && NA % 8 == 0 && SMEM <= LIMIT, "post90t tile");
};

template <int NA>
DEVI void body(const CUtensorMap* mo, const CUtensorMap* mab, const CUtensorMap* mu, const CUtensorMap* md, const T* __restrict__ a,
               const T* __restrict__ o, const T* __restrict__ sg, const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us,
               T* __restrict__ a2s, T* __restrict__ x2s, T* __restrict__ ts, int M, int nmod, float eps, int save) {
  using Y = Lay<NA>;
  constexpr int NST = Y::NST, XS = Y::XS, RW = NA / 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), full = base + Y::O_BAR, empty = full + 8 * NST;
  const int tid = threadIdx.x, lane = tid & 31, warp = (tid >> 5) & 3;
  const int ntile = (M + 2 * NA - 1) / (2 * NA);
  const int role = __shfl_sync(~0u, tid >> 7, 0);          // warp-uniform: ptxas budgets each side by its setmaxnreg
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
        for (int j = NOOUT ? 0 : -1; j < NCH4; ++j, ++n) {
          const int s = n % NST;
          const uint32_t st = base + s * STG, bar = full + 8 * s;
          if (n >= NST) mb_wait(empty + 8 * s, (n / NST - 1) & 1);
          mb_expect(bar, j < 0 ? 32768 : STG);
          const CUtensorMap* m = j < 0 ? mo : mab;
          const int z = j < 0 ? 0 : j;
          tma3d(st, m, bar, 0, 0, z);
          tma3d(st + 16384, m, bar, 64, 0, z);
          if (j < 0) continue;
#if UP
          tma3d(st + O_WU, mu, bar, 0, 0, j);
          tma3d(st + O_WU + 8192, mu, bar, 64, 0, j);
#endif
          tma3d(st + O_WD, md, bar, 0, 0, j);
        }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " CREG ";" ::: "memory");
  const int wg = role - 1;
  STAMP(us, 24);
  uint8_t* act = sm + Y::O_ACT + wg * Y::ACT;
  uint8_t *sX = act, *sA = act + 2 * XS;
  const uint32_t uX = su(sX), uA = su(sA), uH = uA + 2 * XS;
  int n = 0;
  pdl_wait();                                              // no trigger: the block's last kernel, what follows is not ours
  for (int b = blockIdx.x; b < ntile; b += gridDim.x) {
    // the last tile is moved up to end at row M: rows done twice give the same bytes, and no access needs a bound
    const int row0 = min((b * 2 + wg) * NA, M - NA) + warp * RW, m0 = row0 % nmod;
    auto rd = [&](const T* p, int r) { return reinterpret_cast<const uint2*>(p + (size_t)row0 * 128)[r * 32 + lane]; };
    auto rm = [&](int col, int r) {                       // a modulation row (modulo nmod)
      return (reinterpret_cast<const MV*>(mod) + (size_t)(m0 + r >= nmod ? m0 - nmod : m0) * 192)[r * 192 + col / 4 + lane];
    };
    auto wr = [&](T* p, int r, uint2 v) { reinterpret_cast<uint2*>(p + (size_t)row0 * 128)[r * 32 + lane] = v; };
    uint2 va[RW], vs[RW], vg[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) va[r] = rd(a, r);
#if !NOOUT
#pragma unroll
    for (int r = 0; r < RW; ++r) vg[r] = rd(sg, r);
#endif
#pragma unroll
    for (int r = 0; r < RW; ++r) vs[r] = mv2(rm(256, r));
    STAMP(us, 0);
    {
      uint2 vo[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) vo[r] = ldg2(reinterpret_cast<const uint2*>(o + (size_t)row0 * 128) + r * 32 + lane);
#if NOOUT   // u = o
#pragma unroll
      for (int r = 0; r < RW; ++r) stx<NA>(sA, warp * RW + r, lane, vo[r]);
#else       // gated = o * sg
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const float4 x = up4(vo[r]);
        float4 y = up4(vg[r]);
        if (SWA) y = make_float4(sigm(y.x), sigm(y.y), sigm(y.z), sigm(y.w));
        stx<NA>(sX, warp * RW + r, lane, make_uint2(pk(x.x * y.x, x.y * y.y), pk(x.z * y.z, x.w * y.w)));
      }
#endif
    }
#if !NOOUT
    {  // u^T = Wo gated^T
      proxy_fence();
      wgbar(wg);
      STAMP(us, (n < 10 ? n : 9) + 1);
      const int s = n % NST;
      mb_wait(full + 8 * s, (n / NST) & 1);
      STAMP(us, (n < 10 ? n : 9) + 11);
      const uint32_t w = base + s * STG;
      float u0[NA / 2], u1[NA / 2];
      fenceF(u0); fenceF(u1);
      wg_fence();
      gemm_t<NA, 2, false>(u0, w, 16384, uX);
      gemm_t<NA, 2, false>(u1, w + 8192, 16384, uX);
      wg_commit();
      wg_wait();
      fenceF(u0); fenceF(u1);
      if ((tid & 127) == 0) mb_arrive(empty + 8 * s);
      ++n;
      put_f<NA>(uA, u0, warp, lane);
      put_f<NA>(uA + XS, u1, warp, lane);
    }
#endif
    {  // a2 = a + so u;  x2 = LN(a2) s2 + bi2 (PARS: LN(a))
      MV vc[RW], vb[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) vc[r] = rm(C_SC, r);
#pragma unroll
      for (int r = 0; r < RW; ++r) vb[r] = rm(C_SH, r);
#if !NOOUT
      wgbar(wg);
#endif
      constexpr int G = RW <= 8 ? RW : RW % 5 == 0 ? 5 : RW % 6 == 0 ? 6 : RW % 7 == 0 ? 7 : 8;   // rows normalised side by side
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
          if (!SWA) v = up4(make_uint2(pk(v.x, v.y), pk(v.z, v.w)));
          const uint2 p2 = make_uint2(pk(x.x + v.x, x.y + v.y), pk(x.z + v.z, x.w + v.w));
          stx<NA>(sA, warp * RW + r, lane, p2);
          if (save) { wr(us, r, pu); wr(a2s, r, p2); }
          y[i] = PARS ? x : up4(p2);                       // the LayerNorm's input
        }
        rows_stats(y, eps, mean, rs, RMS);
#pragma unroll
        for (int i = 0; i < G; ++i) {
          const int r = r0 + i;
          const float q = rs[i], m = mean[i];
          float4 sc = mv4(vc[r]);
          const float4 sh = mv4(vb[r]);
          if (SWA) sc = make_float4(1.f + sc.x, 1.f + sc.y, 1.f + sc.z, 1.f + sc.w);
          const uint2 p2 = make_uint2(pk((y[i].x - m) * q * sc.x + sh.x, (y[i].y - m) * q * sc.y + sh.y),
                                      pk((y[i].z - m) * q * sc.z + sh.z, (y[i].w - m) * q * sc.w + sh.w));
          stx<NA>(sX, warp * RW + r, lane, p2);
          if (save) wr(x2s, r, p2);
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
      STAMP(us, (n < 10 ? n : 9) + 1);
      const int s = n % NST;
      mb_wait(full + 8 * s, (n / NST) & 1);
      STAMP(us, (n < 10 ? n : 9) + 11);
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
#if UP
      float uu[NA / 2];
      fenceF(uu);
      wg_fence();
      gemm_t<NA, 2, false>(uu, w + O_WU, 8192, uX);
      wg_commit();
#endif
      wg_waitn<1 + UP>();                                  // the previous squeeze and the gate product
      fenceF(ga); fenceF(t0); fenceF(t1);
      if (prev >= 0 && (tid & 127) == 0) mb_arrive(empty + 8 * prev);
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {                   // silu(a), behind the value product
        const float2 v = SWA ? make_float2(ga[2 * i], ga[2 * i + 1]) : up(pk(ga[2 * i], ga[2 * i + 1]));
        ga[2 * i] = silu(v.x);
        ga[2 * i + 1] = silu(v.y);
      }
      wg_wait();
      fenceF(vb);
#if UP
      fenceF(uu);
#endif
      uint32_t h[NA / 4];
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {
        const float2 y = SWA ? make_float2(vb[2 * i], vb[2 * i + 1]) : up(pk(vb[2 * i], vb[2 * i + 1]));
#if UP
        const float2 z = up(pk(uu[2 * i], uu[2 * i + 1]));
        h[i] = pk(ga[2 * i] * y.x * z.x, ga[2 * i + 1] * y.y * z.y);
#else
        const float2 x = SWA ? make_float2(ga[2 * i], ga[2 * i + 1]) : up(pk(ga[2 * i], ga[2 * i + 1]));
        h[i] = pk(x.x * y.x, x.y * y.y);
#endif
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
    {  // out = a2 + st t
#pragma unroll
      for (int r = 0; r < RW; ++r) vs[r] = mv2(rm(640, r));
      wg_wait();
      fenceF(t0); fenceF(t1);
      if ((tid & 127) == 0) mb_arrive(empty + 8 * prev);
      STAMP(us, 22);
      put_f<NA>(uX, t0, warp, lane);
      put_f<NA>(uX + XS, t1, warp, lane);
      wgbar(wg);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const uint2 pt = ldx<NA>(sX, warp * RW + r, lane);
        const float4 t = up4(pt), st = up4(vs[r]), x = up4(ldx<NA>(sA, warp * RW + r, lane));
        float4 v = make_float4(st.x * t.x, st.y * t.y, st.z * t.z, st.w * t.w);
        if (!SWA) v = up4(make_uint2(pk(v.x, v.y), pk(v.z, v.w)));
        wr(out, r, make_uint2(pk(x.x + v.x, x.y + v.y), pk(x.z + v.z, x.w + v.w)));
        if (save) wr(ts, r, pt);
      }
      wgbar(wg);                                           // the next tile writes sX
      STAMP(us, 23);
    }
  }
}
}  // namespace

#define POST90T(NA)                                                                                                                       \
  extern "C" __global__ __launch_bounds__(384, 1) void post90t_##NA(                                                                      \
      const __grid_constant__ CUtensorMap mo, const __grid_constant__ CUtensorMap mab, const __grid_constant__ CUtensorMap mu,            \
      const __grid_constant__ CUtensorMap md, const T* __restrict__ a, const T* __restrict__ o, const T* __restrict__ sg,                 \
      const T* __restrict__ mod, T* __restrict__ out, T* __restrict__ us, T* __restrict__ a2s, T* __restrict__ x2s, T* __restrict__ ts,   \
      int M, int nmod, float eps, int save) {                                                                                             \
    body<NA>(&mo, &mab, &mu, &md, a, o, sg, mod, out, us, a2s, x2s, ts, M, nmod, eps, save);                                              \
  }
#ifdef NAT
POST90T(NAT)
#else
POST90T(16)
POST90T(24)
POST90T(32)
POST90T(40)
POST90T(48)
#endif
