// tr_bwd90t.cu — tr_bwd90 (backward of the transition's output gate and SwiGLU; bf16) with the atoms as the wgmma N and the 192 KB of
// weights resident: one persistent CTA per SM, one warpgroup per hidden chunk of 64 (a, b, dh: K = 128 each). Same formulas and roundings
// as tr_bwd90 (the header there); the order of the sums differs, and with a shared conditioning the four samples' gate gradients are
// added before they are rounded, not after.
// SPDX-License-Identifier: Apache-2.0
#include "bwd90t.cuh"
using namespace r90;
#ifndef PFN
#define PFN 1                                              // the next tile's rows are read during this tile's stores
#endif

namespace {
constexpr int WAB = 4 * 32768, WB = WAB + 4 * 16384;

template <int NA, bool SH>
DEVI void body(const CUtensorMap* mab, const CUtensorMap* md, const T* __restrict__ dy, const T* __restrict__ tsv,
               const T* __restrict__ mod, const T* __restrict__ x2, T* __restrict__ dt_out, T* __restrict__ dmod,
               T* __restrict__ hh, T* __restrict__ dab, float* __restrict__ colpart, int M, int nmod, int natoms) {
  constexpr int XS = NA * 128, RP = NA / 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), ua = base + WB, full = ua + 4 * XS;
  static_assert(WB + 4 * XS + 16 <= 232448, "tr_bwd90t tile");
  uint8_t* act = sm + WB;                                  // x2 (2 blocks) | dt (2); then h, da, db in turn (4)
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  const int ntile = (M + NA - 1) / NA, b0 = Rows<NA, SH>::begin(blockIdx.x);
  pdl_wait();                                              // first: the kernel before may be pack90, which writes these weights
  if (tid == 0) {
    mb_init(full, 1);
    mb_fence_init();
    mb_expect(full, WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mab, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mab, full, 64, 0, m);
      tma3d(base + WAB + m * 16384, md, full, 0, 0, m);
      tma3d(base + WAB + m * 16384 + 8192, md, full, 64, 0, m);
    }
  }
  float4 cs = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc;                                              // shared: the group sum
  Rows<NA, SH> R;
  uint2 vy[RP], vt[RP], vs[RP], vx[RP];
  auto load = [&](int b) {
    R.set(b, wall, M, nmod, natoms);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      vx[r] = rd4(x2, R.row(r), 128, 0, lane);
      vy[r] = rd4(dy, R.row(r), 128, 0, lane);
      vt[r] = rd4(tsv, R.row(r), 128, 0, lane);
      const auto mr = R.mrow + r;
      vs[r] = SH && r ? vs[0] : rd4(mod, mr < (decltype(mr))nmod ? mr : mr - nmod, 768, 640, lane);
    }
  };
  if (PFN) load(b0);
  for (int b = b0, bn; b < ntile; b = bn) {
    bn = Rows<NA, SH>::next(b, gridDim.x);
    if (!PFN) load(b);
    {
      float4 g[RP];
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const float4 y = up4(vy[r]), s = up4(vs[r]), v = y * s;
        const uint2 p = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
        stx<NA>(act, wall * RP + r, lane, vx[r]);
        stx<NA>(act + 2 * XS, wall * RP + r, lane, p);
        *reinterpret_cast<uint2*>(dt_out + (R.row(r) * 128 + 4 * lane)) = p;
        g[r] = y * up4(vt[r]) * dsig(s);
      }
      put_mod(dmod, R, g, acc, 768, 640, lane, &cs);
    }
    proxy_fence();
    allbar();
    if (b == b0) mb_wait(full, 0);
    uint32_t h[NA / 4], da[NA / 4], db[NA / 4];
    {
      const uint32_t w = base + wg * 32768;
      float d1[NA / 2], d2[NA / 2], d[NA / 2];
      initF(d1, b); initF(d2, b); initF(d, b);
      wg_fence();
      gemm_t<NA, 2, false>(d1, w, 16384, ua);
      gemm_t<NA, 2, false>(d2, w + 8192, 16384, ua);
      gemm_t<NA, 2, false>(d, base + WAB + wg * 16384, 8192, ua + 2 * XS);
      wg_commit();
      wg_wait();
      fenceF(d1); fenceF(d2); fenceF(d);
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {
        const float2 a = up(pk(d1[2 * i], d1[2 * i + 1])), v = up(pk(d2[2 * i], d2[2 * i + 1])), e = up(pk(d[2 * i], d[2 * i + 1]));
        const float s0 = sigm(a.x), s1 = sigm(a.y);
        const float2 sl = up(pk(a.x * s0, a.y * s1));
        h[i] = pk(sl.x * v.x, sl.y * v.y);
        da[i] = pk(e.x * v.x * s0 * (1.f + a.x * (1.f - s0)), e.y * v.y * s1 * (1.f + a.y * (1.f - s1)));
        db[i] = pk(e.x * sl.x, e.y * sl.y);
      }
    }
    const Rows<NA, SH> Q = R;
    if (PFN && bn < ntile) load(bn);
#pragma unroll
    for (int k = 0; k < 3; ++k) {                          // through shared memory to rows: h, da, db
      allbar();
      put_t<NA>(ua + wg * XS, k == 0 ? h : k == 1 ? da : db, warp, lane);
      allbar();
      T* dst = k == 0 ? hh : dab;
      const int ld = k == 0 ? 256 : 512, col = k == 2 ? 256 : 0;
#pragma unroll
      for (int r = 0; r < RP; ++r)
#pragma unroll
        for (int c = 0; c < 2; ++c)
          *reinterpret_cast<uint2*>(dst + (Q.row(r) * ld + col + 128 * c + 4 * lane)) = ldx<NA>(act + 2 * c * XS, wall * RP + r, lane);
    }
    allbar();                                              // the next tile writes over the operands
  }
  put_cols(reinterpret_cast<float*>(act), cs, colpart + (size_t)blockIdx.x * 128, tid);
}
}  // namespace

#define TR_BWD90T(NAME, NA, SH)                                                                                                           \
  extern "C" __global__ __launch_bounds__(512, 1) void tr_bwd90t_##NAME(                                                                  \
      const __grid_constant__ CUtensorMap mab, const __grid_constant__ CUtensorMap md, const T* __restrict__ dy,                          \
      const T* __restrict__ t, const T* __restrict__ mod, const T* __restrict__ x2, T* __restrict__ dt, T* __restrict__ dmod,             \
      T* __restrict__ hh, T* __restrict__ dab, float* __restrict__ colpart, int M, int nmod, int natoms) {                                \
    body<NA, SH>(&mab, &md, dy, t, mod, x2, dt, dmod, hh, dab, colpart, M, nmod, natoms);                                                 \
  }
TR_BWD90T(16, 16, false)
TR_BWD90T(32, 32, false)
TR_BWD90T(32g, 32, true)
