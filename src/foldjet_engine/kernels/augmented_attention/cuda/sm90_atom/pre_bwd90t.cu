// pre_bwd90t.cu — pre_bwd90 (backward of the q | gate and k | v projections and of the two AdaLNs; bf16) with the atoms as the wgmma N and
// the 128 KB of weights resident: one persistent CTA per SM, four warpgroups (d xkv, d x1) x (64-channel half), K = 256 each.
// Same formulas and roundings as pre_bwd90 (the header there); the order of the sums differs, and with a shared conditioning the four
// samples' gradients are added before they are rounded, not after.
// SPDX-License-Identifier: Apache-2.0
#include "bwd90t.cuh"
using namespace r90;
#ifndef PFN
#define PFN 0                                              // 1: the next tile's operand rows are read ahead (measured slower: registers)
#endif
#ifndef IDENT
#define IDENT 0
#endif

namespace {
constexpr int WB = 4 * 32768;

template <int NA, bool SH>
DEVI void body(const CUtensorMap* mw, const T* __restrict__ dp, const T* __restrict__ x1, const T* __restrict__ x,
               const T* __restrict__ mod, const T* __restrict__ mkv, const T* __restrict__ da2, const float* __restrict__ bs,
               T* __restrict__ dmod, T* __restrict__ dmkv, T* __restrict__ dx,
               float* __restrict__ colpart, int M, int nmod, float eps, int natoms, int kvm) {
  constexpr int XS = NA * 128, RP = NA / 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), ua = base + WB, full = ua + 8 * XS;
  uint8_t* act = sm + WB;
  float* sf = reinterpret_cast<float*>(act + 2 * XS);      // over the dead products' operands: d xkv bf16 | d x1 fp32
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
  }
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 c1 = zero, ck = zero, cq = zero;                  // the column sums of d s1pre, d pre (K / V), dq
  const float4 sb = reinterpret_cast<const float4*>(bs)[lane];
  float4 m0, m1, m2, m3;                                   // shared: the group sums
  Rows<NA, SH> R;
  uint2 v[4 * RP];                                         // the operand rows of a tile
  auto load = [&](int b) {
    Rows<NA, SH> Q;
    Q.set(b, wall, M, nmod, natoms);
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k) v[4 * r + k] = rd4(dp, Q.row(r), 512, 128 * k, lane);
  };
  if (PFN) load(b0);
  for (int b = b0, bn; b < ntile; b = bn) {
    bn = Rows<NA, SH>::next(b, gridDim.x);
    if (!PFN) load(b);
    R.set(b, wall, M, nmod, natoms);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
#pragma unroll
      for (int k = 0; k < 4; ++k) stx<NA>(act + 2 * k * XS, wall * RP + r, lane, v[4 * r + k]);
      cq = cq + up4(v[4 * r + 1]) * R.w(r);
    }
    uint2 rx[RP], r1[RP], ra[RP], sk[RP], s1[RP];          // read during the products
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const auto a = R.mrow + r, mr = a < (decltype(a))nmod ? a : a - nmod;
      rx[r] = rd4(x, R.row(r), 128, 0, lane);
      ra[r] = rd4(da2, R.row(r), 128, 0, lane);
      if (kvm == 0) r1[r] = rd4(x1, R.row(r), 128, 0, lane);
      s1[r] = SH && r ? s1[0] : rd4(mod, mr, 768, 0, lane);
      if (kvm != 2) sk[r] = SH && r ? sk[0] : rd4(mkv, mr, 256, 0, lane);
    }
    proxy_fence();
    allbar();
    if (b == b0) mb_wait(full, 0);
    float d[NA / 2];
    initF(d, b);
    wg_fence();
    gemm_t<NA, 4, false>(d, base + (wg < 2 ? 65536 : 0) + (wg & 1) * 8192, 16384, ua + (wg < 2 ? 4 * XS : 0));
    wg_commit();
    wg_wait();
    fenceF(d);
    allbar();
    if (kvm == 2) {                                        // one AdaLN: d x1 is the sum of the four products
      if (wg < 2) put_f32<NA, false>(sf, d, wg & 1, warp, lane);
      allbar();
      if (wg >= 2) put_f32<NA, true>(sf, d, wg & 1, warp, lane);
    } else if (wg < 2) {
      put_f<NA>(ua + (wg & 1) * XS, d, warp, lane);
    } else {
      put_f32<NA, false>(sf, d, wg & 1, warp, lane);
    }
    allbar();
    float4 y[RP], l[RP], g[RP], s[RP];
    float rs[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) l[r] = zero;
    if (kvm != 2) {                                        // the K / V AdaLN
#pragma unroll
      for (int r = 0; r < RP; ++r) y[r] = up4(kvm == 1 ? rx[r] : r1[r]);
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        if (SH && r) { s[r] = s[0]; continue; }
        const float4 a = up4(sk[r]) + sb;
        s[r] = make_float4(sigm(a.x), sigm(a.y), sigm(a.z), sigm(a.w));
      }
      rows_norm(y, eps, rs);
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const float4 c = up4(ldx<NA>(act, wall * RP + r, lane));
        g[r] = c;
        l[r] = c * s[r];
      }
      put_mod(dmkv, R, g, m0, 256, 128, lane);
#pragma unroll
      for (int r = 0; r < RP; ++r) g[r] = g[r] * y[r] * dsig(s[r]);
      put_mod(dmkv, R, g, m1, 256, 0, lane, &ck);
      rows_ln_bwd(l, y, rs);
    }
    float4 c[RP];                                          // d x1
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const float4 a = *reinterpret_cast<const float4*>(sf + (wall * RP + r) * FSTR + 4 * lane);
      c[r] = rnd4(kvm == 0 ? a + l[r] : a);
    }
#pragma unroll
    for (int r = 0; r < RP; ++r) y[r] = up4(rx[r]);
#pragma unroll
    for (int r = 0; r < RP; ++r) s[r] = up4(s1[r]);
    if (PFN && bn < ntile) load(bn);
    put_mod(dmod, R, c, m2, 768, 128, lane);
    rows_norm(y, eps, rs);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      g[r] = c[r] * y[r];
      if (!IDENT) g[r] = g[r] * dsig(s[r]);
      c[r] = c[r] * s[r];
    }
    put_mod(dmod, R, g, m3, 768, 0, lane, &c1);
    rows_ln_bwd(c, y, rs);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      float4 o = up4(ra[r]) + c[r];
      if (kvm == 1) o = o + l[r];
      wr4(dx, R.row(r), 128, 0, lane, o);
    }
    allbar();                                              // the next tile writes over the operands
  }
  float* red = reinterpret_cast<float*>(act);
  float* out = colpart + (size_t)blockIdx.x * 384;
  put_cols(red, c1, out, tid);
  put_cols(red, ck, out + 128, tid);
  put_cols(red, cq, out + 256, tid);
}
}  // namespace

#define PRE_BWD90T(NAME, NA, SH)                                                                                                          \
  extern "C" __global__ __launch_bounds__(512, 1) void pre_bwd90t_##NAME(                                                                 \
      const __grid_constant__ CUtensorMap mw, const T* __restrict__ dp, const T* __restrict__ x1, const T* __restrict__ x,                \
      const T* __restrict__ mod, const T* __restrict__ mkv, const T* __restrict__ da2, const float* __restrict__ bs,                      \
      T* __restrict__ dmod, T* __restrict__ dmkv, T* __restrict__ dx, float* __restrict__ colpart, int M, int nmod, float eps,            \
      int natoms, int kvm) {                                                                                                              \
    body<NA, SH>(&mw, dp, x1, x, mod, mkv, da2, bs, dmod, dmkv, dx, colpart, M, nmod, eps, natoms, kvm);                                  \
  }
PRE_BWD90T(16, 16, false)
PRE_BWD90T(32, 32, false)
PRE_BWD90T(32g, 32, true)
