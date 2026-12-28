// post_bwd90t.cu — post_bwd90 (backward of AdaLN 2, the residual and the gated out-projection; bf16) with the atoms as the wgmma N and the
// 160 KB of weights resident: one persistent CTA per SM. dx2 = [da | db] [Wa; Wb] on four warpgroups (64-channel half) x (K half of 256),
// d gated = du Wo on two. Same formulas and roundings as post_bwd90 (the header there); the order of the sums differs, and with a shared
// conditioning the four samples' gradients are added before they are rounded, not after.
// SPDX-License-Identifier: Apache-2.0
#include "bwd90t.cuh"
using namespace r90;
#ifndef PFN
#define PFN 1                                              // the next tile's operand rows are read ahead (per-sample tiles)
#endif
#ifndef IDENT
#define IDENT 0
#endif
#ifndef NOOUT
#define NOOUT 0
#endif
#ifndef PARS
#define PARS 0
#endif

namespace {
constexpr int WAB = 4 * 32768, WB = WAB + (NOOUT ? 0 : 32768);

template <int NA, bool SH>
DEVI void body(const CUtensorMap* mw, const CUtensorMap* mo, const T* __restrict__ dab, const T* __restrict__ dy, const T* __restrict__ a2,
               const T* __restrict__ mod, const T* __restrict__ u, const T* __restrict__ sg,
               const T* __restrict__ o, T* __restrict__ da2_out, T* __restrict__ du_out,
               T* __restrict__ gated_out, T* __restrict__ do_out, T* __restrict__ dp, T* __restrict__ dmod,
               float* __restrict__ dd, float* __restrict__ colpart, int M, int nmod, int N, float eps, int natoms) {
  constexpr int XS = NA * 128, RP = NA / 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), ua = base + WB, full = ua + 8 * XS;
  static_assert(WB + 8 * XS + 16 + (SH ? 3 * 8192 : 0) <= 232448, "post_bwd90t tile");
  uint8_t* act = sm + WB;
  float* sf = reinterpret_cast<float*>(act);               // over the dead operands: dx2 fp32, its bf16 tile behind it
  uint8_t* sX = act + 6 * XS;
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  const int ntile = (M + NA - 1) / NA, b0 = Rows<NA, SH>::begin(blockIdx.x);
  pdl_wait();                                              // first: the weights may come from a kernel right before (pack90)
  if (tid == 0) {
    mb_init(full, 1);
    mb_fence_init();
    mb_expect(full, WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mw, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mw, full, 64, 0, m);
    }
#if !NOOUT
    tma3d(base + WAB, mo, full, 0, 0, 0);
    tma3d(base + WAB + 16384, mo, full, 64, 0, 0);
#endif
  }
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 co = zero, c2 = zero;                             // the column sums of d sopre, d s2pre
  float4* grp = reinterpret_cast<float4*>(act + 8 * XS + 16) + tid;   // shared: the group sums, three [16][128] fp32
  Rows<NA, SH> R;
  uint2 v[4 * RP];                                         // the operand rows of a tile
  auto load = [&](int b) {
    Rows<NA, SH> Q;
    Q.set(b, wall, M, nmod, natoms);
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k) v[4 * r + k] = rd4(dab, Q.row(r), 512, 128 * k, lane);
  };
  if (PFN && !SH) load(b0);
  for (int b = b0, bn; b < ntile; b = bn) {
    bn = Rows<NA, SH>::next(b, gridDim.x);
    if (!PFN || SH) load(b);
    R.set(b, wall, M, nmod, natoms);
    auto rm = [&](int r, int col) {
      const auto mr = R.mrow + r;
      return rd4(mod, mr < (decltype(mr))nmod ? mr : mr - nmod, 768, col, lane);
    };
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k) stx<NA>(act + 2 * k * XS, wall * RP + r, lane, v[4 * r + k]);
    uint2 ra[RP], ry[RP], ru[RP], s2[RP], so[RP];          // read during the products
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      ra[r] = rd4(a2, R.row(r), 128, 0, lane);
      ry[r] = rd4(dy, R.row(r), 128, 0, lane);
      ru[r] = rd4(u, R.row(r), 128, 0, lane);
      s2[r] = SH && r ? s2[0] : rm(r, 384);
      so[r] = SH && r ? so[0] : rm(r, 256);
    }
    proxy_fence();
    allbar();
    if (b == b0) mb_wait(full, 0);
    {
      float d[NA / 2];
      initF(d, b);
      wg_fence();
      gemm_t<NA, 4, false>(d, base + (wg >> 1) * 65536 + (wg & 1) * 8192, 16384, ua + (wg >> 1) * 4 * XS);
      wg_commit();
      wg_wait();
      fenceF(d);
      allbar();
      if (wg < 2) put_f32<NA, false>(sf, d, wg & 1, warp, lane);
      allbar();
      if (wg >= 2) put_f32<NA, true>(sf, d, wg & 1, warp, lane);
    }
    allbar();
    float4 y[RP], c[RP], g[RP], l[RP], s[RP];
    float rs[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) { y[r] = up4(ra[r]); s[r] = up4(s2[r]); }
#pragma unroll
    for (int r = 0; r < RP; ++r) c[r] = rnd4(*reinterpret_cast<const float4*>(sf + (wall * RP + r) * FSTR + 4 * lane));
    rows_norm(y, eps, rs);
    put_mod_s(dmod, R, c, grp, 768, 512, lane);              // d bi2
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      g[r] = c[r] * y[r];
      if (!IDENT) g[r] = g[r] * dsig(s[r]);
      l[r] = c[r] * s[r];
    }
    put_mod_s(dmod, R, g, grp + 512, 768, 384, lane, &c2);        // d s2pre
    rows_ln_bwd(l, y, rs);
#pragma unroll
    for (int r = 0; r < RP; ++r) c[r] = up4(ry[r]);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const float4 v = rnd4(c[r] + l[r]);
      wr4(da2_out, R.row(r), 128, 0, lane, v);
      if (!PARS) c[r] = v;                                 // PARS: the LayerNorm took the block input, a2 = a + so u carries dy only
    }
#pragma unroll
    for (int r = 0; r < RP; ++r) { s[r] = up4(so[r]); y[r] = up4(ru[r]); }
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      g[r] = c[r] * y[r] * dsig(s[r]);
      const float4 v = c[r] * s[r];
      const uint2 p = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
      *reinterpret_cast<uint2*>(du_out + (R.row(r) * 128 + 4 * lane)) = p;
      stx<NA>(sX, wall * RP + r, lane, p);
    }
    put_mod_s(dmod, R, g, grp + 1024, 768, 256, lane, &co);        // d sopre
    if (PFN && !SH && bn < ntile) load(bn);
#pragma unroll
    for (int r = 0; r < RP; ++r) y[r] = up4(rd4(o, R.row(r), 128, 0, lane));
#if NOOUT
#pragma unroll
    for (int r = 0; r < RP; ++r) c[r] = up4(ldx<NA>(sX, wall * RP + r, lane));
#else
#pragma unroll
    for (int r = 0; r < RP; ++r) s[r] = up4(rd4(sg, R.row(r), 128, 0, lane));
    proxy_fence();
    allbar();
    if (wg < 2) {                                          // d gated = du Wo
      float d[NA / 2];
      initF(d, b);
      wg_fence();
      gemm_t<NA, 2, false>(d, base + WAB + wg * 8192, 16384, ua + 6 * XS);
      wg_commit();
      wg_wait();
      fenceF(d);
      put_f<NA>(ua + wg * XS, d, warp, lane);
    }
    allbar();
#pragma unroll
    for (int r = 0; r < RP; ++r) c[r] = up4(ldx<NA>(act, wall * RP + r, lane));
#endif
    float h[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) {
#if NOOUT   // u = o: do = du, no gate, "gated" = o
      const float4 v = c[r], e = zero, q = y[r];
#else
      const float4 v = rnd4(c[r] * s[r]), e = c[r] * y[r] * dsig(s[r]), q = y[r] * s[r];
#endif
      wr4(do_out, R.row(r), 128, 0, lane, v);
      wr4(dp, R.row(r), 512, 0, lane, e);
      wr4(gated_out, R.row(r), 128, 0, lane, q);
      h[r] = hsum(v * y[r]);
    }
#pragma unroll
    for (int k = 1; k < 8; k <<= 1)
#pragma unroll
      for (int r = 0; r < RP; ++r) h[r] += __shfl_xor_sync(~0u, h[r], k);
    if ((lane & 7) == 0) {
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const auto row = R.row(r);
        dd[((row / N) * 4 + (lane >> 3)) * N + row % N] = h[r];
      }
    }
    allbar();                                              // the next tile writes over the operands
  }
  float* red = reinterpret_cast<float*>(act);
  float* out = colpart + (size_t)blockIdx.x * 256;
  put_cols(red, co, out, tid);
  put_cols(red, c2, out + 128, tid);
}
}  // namespace

#define POST_BWD90T(NAME, NA, SH)                                                                                                         \
  extern "C" __global__ __launch_bounds__(512, 1) void post_bwd90t_##NAME(                                                                \
      const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mo, const T* __restrict__ dab, const T* __restrict__ dy, \
      const T* __restrict__ a2, const T* __restrict__ mod, const T* __restrict__ u, const T* __restrict__ sg, const T* __restrict__ o,    \
      T* __restrict__ da2, T* __restrict__ du, T* __restrict__ gated, T* __restrict__ do_, T* __restrict__ dp, T* __restrict__ dmod,      \
      float* __restrict__ dd, float* __restrict__ colpart, int M, int nmod, int N, float eps, int natoms) {                               \
    body<NA, SH>(&mw, &mo, dab, dy, a2, mod, u, sg, o, da2, du, gated, do_, dp, dmod, dd, colpart, M, nmod, N, eps, natoms);              \
  }
POST_BWD90T(16, 16, false)
POST_BWD90T(32, 32, false)
POST_BWD90T(32g, 32, true)
