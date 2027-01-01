// row_bwd_sm90.cu — Endgame H100 (sm_90a) backward row kernels (tr_bwd90t_v2, post_bwd90t_v2).
//
// Upgrades over sm90_atom/{tr_bwd90t,post_bwd90t}.cu:
//   1. tr_bwd90t_v2: eliminates 6 full-CTA allbar() barriers per 32-row tile by using per-WG wgbar(wg)
//      and having each warpgroup store its own 64 contiguous columns (128B cache lines) of h, da, db.
//   2. post_bwd90t_v2: enables PFN=1 prefetch for shared conditioning (SH=true, previously disabled!),
//      eliminates serialized put_f32 barrier by writing sf0/sf1 in parallel into 32KB act, and places
//      sX (8KB) in disjoint SMEM so no barrier is needed before sX writes.
// SPDX-License-Identifier: Apache-2.0
#include "bwd90t.cuh"

using namespace r90;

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

// ==================================================================================================== tr_bwd90t_v2
constexpr int TR_WAB = 4 * 32768;
constexpr int TR_WB = TR_WAB + 4 * 16384;

template <int NA, bool SH>
DEVI typename Ix<SH>::T tr_tile_row(int b, int r_idx, int M, int natoms) {
  typedef typename Ix<SH>::T I;
  if (SH) {
    const int per = natoms / 16, i = b >> 1, half = b & 1;
    const int atom = (i % per) * 16 + (r_idx >> 1);
    const int sg = i / per;
    return (I)(sg * 4 + 2 * half + (r_idx & 1)) * natoms + atom;
  } else {
    const int t0 = min(b * NA, M - NA);
    return (I)(t0 + r_idx);
  }
}

template <int NA, bool SH>
DEVI void tr_body(const CUtensorMap* mab, const CUtensorMap* md, const T* __restrict__ dy, const T* __restrict__ tsv,
                  const T* __restrict__ mod, const T* __restrict__ x2, T* __restrict__ dt_out, T* __restrict__ dmod,
                  T* __restrict__ hh, T* __restrict__ dab, float* __restrict__ colpart, int M, int nmod, int natoms) {
  constexpr int XS = NA * 128, RP = NA / 16;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), ua = base + TR_WB, full = ua + 4 * XS;
  static_assert(TR_WB + 4 * XS + 16 <= 232448, "tr_bwd90t_v2 tile");
  uint8_t* act = sm + TR_WB;
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  const int l16 = lane & 15, hw = lane >> 4;
  const int ntile = (M + NA - 1) / NA, b0 = Rows<NA, SH>::begin(blockIdx.x);
  pdl_wait();
  if (tid == 0) {
    mb_init(full, 1);
    mb_fence_init();
    mb_expect(full, TR_WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mab, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mab, full, 64, 0, m);
      tma3d(base + TR_WAB + m * 16384, md, full, 0, 0, m);
      tma3d(base + TR_WAB + m * 16384 + 8192, md, full, 64, 0, m);
    }
  }
  float4 cs = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc;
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
  load(b0);
  for (int b = b0, bn; b < ntile; b = bn) {
    bn = Rows<NA, SH>::next(b, gridDim.x);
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
      gemm_t<NA, 2, false>(d, base + TR_WAB + wg * 16384, 8192, ua + 2 * XS);
      wg_commit();
      if (bn < ntile) load(bn);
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
    allbar();  // act (x2 | dt) is dead; now each WG exclusively owns act + wg * XS!

    // Per-WG independent store of h, da, db (each WG writes its own 64 columns = 128B/row via wgbar(wg) — ZERO allbar()!)
    uint8_t* wg_buf = act + wg * XS;
    const uint32_t wg_u = ua + wg * XS;
    constexpr int RPAIR = NA / 8;  // 4 pairs of rows per warp (NA=32 -> 8 rows/warp, 2 rows per step via hw=0,1)
    typename Ix<SH>::T gr[RPAIR];
#pragma unroll
    for (int rp = 0; rp < RPAIR; ++rp) {
      gr[rp] = tr_tile_row<NA, SH>(b, warp * (NA / 4) + 2 * rp + hw, M, natoms);
    }
    const int col_off = 64 * wg + 4 * l16;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (k > 0) wgbar(wg);
      put_t<NA>(wg_u, k == 0 ? h : k == 1 ? da : db, warp, lane);
      wgbar(wg);
      T* dst = k == 0 ? hh : dab;
      const int ld = k == 0 ? 256 : 512;
      const int col = (k == 2 ? 256 : 0) + col_off;
#pragma unroll
      for (int rp = 0; rp < RPAIR; ++rp) {
        const int r_idx = warp * (NA / 4) + 2 * rp + hw;
        *reinterpret_cast<uint2*>(dst + (gr[rp] * ld + col)) = ldx<NA>(wg_buf, r_idx, l16);
      }
    }
    allbar();  // next tile writes over act
  }
  pdl_trigger();
  put_cols(reinterpret_cast<float*>(act), cs, colpart + (size_t)blockIdx.x * 128, tid);
}

// ==================================================================================================== post_bwd90t_v2
constexpr int PB_WAB = 4 * 32768;
constexpr int PB_WB = PB_WAB + (NOOUT ? 0 : 32768);

template <int NA>
DEVI void put_f32_s128(float* sf, const float (&d)[NA / 2], int half, int warp, int lane) {
  const int c0 = mcolt(half, 0, warp, lane), c1 = mcolt(half, 1, warp, lane), t = lane & 3;
#pragma unroll
  for (int i = 0; i < NA / 8; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float* p = sf + (8 * i + 2 * t + e) * 128;
      p[c0] = d[4 * i + e];
      p[c1] = d[4 * i + 2 + e];
    }
}

template <int NA, bool SH>
DEVI void post_body(const CUtensorMap* mw, const CUtensorMap* mo, const T* __restrict__ dab, const T* __restrict__ dy,
                    const T* __restrict__ a2, const T* __restrict__ mod, const T* __restrict__ u, const T* __restrict__ sg,
                    const T* __restrict__ o, T* __restrict__ da2_out, T* __restrict__ du_out, T* __restrict__ gated_out,
                    T* __restrict__ do_out, T* __restrict__ dp, T* __restrict__ dmod, float* __restrict__ dd,
                    float* __restrict__ colpart, int M, int nmod, int N, float eps, int natoms) {
  constexpr int XS = NA * 128, RP = NA / 16;
  constexpr int GRP_BYTES = SH ? 3 * 8192 : 0;
  // Keep sX at O_SX = 8 * XS (1024B aligned for wgmma 128B swizzle!), followed by grp, then mbarrier at the end.
  constexpr int O_SX = 8 * XS;
  constexpr int O_GRP = O_SX + 2 * XS;
  constexpr int O_BAR = O_GRP + GRP_BYTES;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), ua = base + PB_WB, full = ua + O_BAR;
  static_assert(PB_WB + O_BAR + 16 <= 232448, "post_bwd90t_v2 tile");
  uint8_t* act = sm + PB_WB;
  // Parallel sf0 (16KB) and sf1 (16KB) over dead 32KB act; disjoint sX (8KB) after grp!
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  const int ntile = (M + NA - 1) / NA, b0 = Rows<NA, SH>::begin(blockIdx.x);
  pdl_wait();
  if (tid == 0) {
    mb_init(full, 1);
    mb_fence_init();
    mb_expect(full, PB_WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mw, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mw, full, 64, 0, m);
    }
#if !NOOUT
    tma3d(base + PB_WAB, mo, full, 0, 0, 0);
    tma3d(base + PB_WAB + 16384, mo, full, 64, 0, 0);
#endif
  }
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 co = zero, c2 = zero;
  float4* grp = reinterpret_cast<float4*>(act + O_GRP) + tid;
  Rows<NA, SH> R;
  uint2 v[4 * RP];
  auto load = [&](int b) {
    Rows<NA, SH> Q;
    Q.set(b, wall, M, nmod, natoms);
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k) v[4 * r + k] = rd4(dab, Q.row(r), 512, 128 * k, lane);
  };
  if (!SH) load(b0);
  for (int b = b0, bn; b < ntile; b = bn) {
    bn = Rows<NA, SH>::next(b, gridDim.x);
    if (SH) load(b);
    R.set(b, wall, M, nmod, natoms);
    auto rm = [&](int r, int col) {
      const auto mr = R.mrow + r;
      return rd4(mod, mr < (decltype(mr))nmod ? mr : mr - nmod, 768, col, lane);
    };
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k) stx<NA>(act + 2 * k * XS, wall * RP + r, lane, v[4 * r + k]);
    uint2 ra[RP], ry[RP], ru[RP], s2[RP], so[RP];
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
      // Parallel write of wg<2 into sf0 and wg>=2 into sf1 (eliminates 1 full 512-thread barrier!)
      put_f32_s128<NA>(reinterpret_cast<float*>(wg < 2 ? act : act + 4 * XS), d, wg & 1, warp, lane);
    }
    allbar();
    float4 y[RP], c[RP], g[RP], l[RP], s[RP];
    float rs[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) { y[r] = up4(ra[r]); s[r] = up4(s2[r]); }
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const int idx = (wall * RP + r) * 128 + 4 * lane;
      const float4 a0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(act) + idx);
      const float4 a1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(act + 4 * XS) + idx);
      c[r] = rnd4(a0 + a1);
    }
    rows_norm(y, eps, rs);
    put_mod_s(dmod, R, c, grp, 768, 512, lane);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      g[r] = c[r] * y[r];
      if (!IDENT) g[r] = g[r] * dsig(s[r]);
      l[r] = c[r] * s[r];
    }
    put_mod_s(dmod, R, g, grp + 512, 768, 384, lane, &c2);
    rows_ln_bwd(l, y, rs);
#pragma unroll
    for (int r = 0; r < RP; ++r) c[r] = up4(ry[r]);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const float4 v_da = rnd4(c[r] + l[r]);
      wr4(da2_out, R.row(r), 128, 0, lane, v_da);
      if (!PARS) c[r] = v_da;
    }
#pragma unroll
    for (int r = 0; r < RP; ++r) { s[r] = up4(so[r]); y[r] = up4(ru[r]); }
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      g[r] = c[r] * y[r] * dsig(s[r]);
      const float4 v_du = c[r] * s[r];
      const uint2 p = make_uint2(pk(v_du.x, v_du.y), pk(v_du.z, v_du.w));
      *reinterpret_cast<uint2*>(du_out + (R.row(r) * 128 + 4 * lane)) = p;
      stx<NA>(act + O_SX, wall * RP + r, lane, p);
    }
    put_mod_s(dmod, R, g, grp + 1024, 768, 256, lane, &co);
    if (!SH && bn < ntile) load(bn);
#pragma unroll
    for (int r = 0; r < RP; ++r) y[r] = up4(rd4(o, R.row(r), 128, 0, lane));
#if NOOUT
#pragma unroll
    for (int r = 0; r < RP; ++r) c[r] = up4(ldx<NA>(act + O_SX, wall * RP + r, lane));
#else
#pragma unroll
    for (int r = 0; r < RP; ++r) s[r] = up4(rd4(sg, R.row(r), 128, 0, lane));
    proxy_fence();
    allbar();
    if (wg < 2) {
      float d[NA / 2];
      initF(d, b);
      wg_fence();
      gemm_t<NA, 2, false>(d, base + PB_WAB + wg * 8192, 16384, ua + O_SX);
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
#if NOOUT
      const float4 v_do = c[r], e = zero, q = y[r];
#else
      const float4 v_do = rnd4(c[r] * s[r]), e = c[r] * y[r] * dsig(s[r]), q = y[r] * s[r];
#endif
      wr4(do_out, R.row(r), 128, 0, lane, v_do);
      wr4(dp, R.row(r), 512, 0, lane, e);
      wr4(gated_out, R.row(r), 128, 0, lane, q);
      h[r] = hsum(v_do * y[r]);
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
    allbar();
  }
  pdl_trigger();
  float* red = reinterpret_cast<float*>(act);
  float* out = colpart + (size_t)blockIdx.x * 256;
  put_cols(red, co, out, tid);
  put_cols(red, c2, out + 128, tid);
}

// ==================================================================================================== pre_bwd90t_v2_32g
// 32-row shared-conditioning backward (0B spill, 2-row ILP):
//   - Keeps m0..m3 in registers (0B spill, avoids SMEM traffic).
//   - Overlaps (x, da2, x1, mod, mkv) HBM loads with WGMMA execution (between wg_commit() & wg_wait())!
//   - Adds pdl_trigger() and uses colpart_sum_sm90 instead of PyTorch colpart.sum(0).
constexpr int PREB_WB = 4 * 32768;

DEVI void pre_bwd_body_32g(const CUtensorMap* mw, const T* __restrict__ dp, const T* __restrict__ x1,
                           const T* __restrict__ x, const T* __restrict__ mod, const T* __restrict__ mkv,
                           const T* __restrict__ da2, const float* __restrict__ bs, T* __restrict__ dmod,
                           T* __restrict__ dmkv, T* __restrict__ dx, float* __restrict__ colpart,
                           int M, int nmod, float eps, int natoms, int kvm) {
  constexpr int NA = 32, XS = NA * 128, RP = 2;
  constexpr bool SH = true;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = su(sm), ua = base + PREB_WB, full = ua + 8 * XS;
  static_assert(PREB_WB + 8 * XS + 16 <= 232448, "pre_bwd90t_v2_32g tile");
  uint8_t* act = sm + PREB_WB;
  float* sf = reinterpret_cast<float*>(act + 2 * XS);
  const int tid = threadIdx.x, lane = tid & 31, wall = tid >> 5, wg = tid >> 7, warp = wall & 3;
  const int ntile = (M + NA - 1) / NA, b0 = Rows<NA, SH>::begin(blockIdx.x);
  pdl_wait();
  if (tid == 0) {
    mb_init(full, 1);
    mb_fence_init();
    mb_expect(full, PREB_WB);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      tma3d(base + m * 32768, mw, full, 0, 0, m);
      tma3d(base + m * 32768 + 16384, mw, full, 64, 0, m);
    }
  }
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 c1 = zero, ck = zero, cq = zero;
  const float4 sb = reinterpret_cast<const float4*>(bs)[lane];
  float4 m0, m1, m2, m3;
  Rows<NA, SH> R;
  for (int b = b0, bn; b < ntile; b = bn) {
    bn = Rows<NA, SH>::next(b, gridDim.x);
    R.set(b, wall, M, nmod, natoms);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const uint2 v0 = rd4(dp, R.row(r), 512, 0, lane);
      const uint2 v1 = rd4(dp, R.row(r), 512, 128, lane);
      const uint2 v2 = rd4(dp, R.row(r), 512, 256, lane);
      const uint2 v3 = rd4(dp, R.row(r), 512, 384, lane);
      stx<NA>(act + 0 * XS, wall * RP + r, lane, v0);
      stx<NA>(act + 2 * XS, wall * RP + r, lane, v1);
      stx<NA>(act + 4 * XS, wall * RP + r, lane, v2);
      stx<NA>(act + 6 * XS, wall * RP + r, lane, v3);
      cq = cq + up4(v1);
    }
    uint2 rx[RP], r1[RP], ra[RP];
    const uint2 s1_u = rd4(mod, R.mrow, 768, 0, lane);
    const uint2 sk_u = (kvm != 2) ? rd4(mkv, R.mrow, 256, 0, lane) : make_uint2(0u, 0u);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      rx[r] = rd4(x, R.row(r), 128, 0, lane);
      ra[r] = rd4(da2, R.row(r), 128, 0, lane);
      if (kvm == 0) r1[r] = rd4(x1, R.row(r), 128, 0, lane);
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
    if (kvm == 2) {
      if (wg < 2) put_f32<NA, false>(sf, d, wg & 1, warp, lane);
      allbar();
      if (wg >= 2) put_f32<NA, true>(sf, d, wg & 1, warp, lane);
    } else if (wg < 2) {
      put_f<NA>(ua + (wg & 1) * XS, d, warp, lane);
    } else {
      put_f32<NA, false>(sf, d, wg & 1, warp, lane);
    }
    allbar();

    float4 y[RP], l[RP], g[RP];
    float rs[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) l[r] = zero;
    if (kvm != 2) {
#pragma unroll
      for (int r = 0; r < RP; ++r) y[r] = up4(kvm == 1 ? rx[r] : r1[r]);
      const float4 a_sk = up4(sk_u) + sb;
      const float4 s_kv = make_float4(sigm(a_sk.x), sigm(a_sk.y), sigm(a_sk.z), sigm(a_sk.w));
      rows_norm(y, eps, rs);
#pragma unroll
      for (int r = 0; r < RP; ++r) {
        const float4 c = up4(ldx<NA>(act, wall * RP + r, lane));
        g[r] = c;
        l[r] = c * s_kv;
      }
      put_mod(dmkv, R, g, m0, 256, 128, lane);
      const float4 ds_kv = dsig(s_kv);
#pragma unroll
      for (int r = 0; r < RP; ++r) g[r] = g[r] * y[r] * ds_kv;
      put_mod(dmkv, R, g, m1, 256, 0, lane, &ck);
      rows_ln_bwd(l, y, rs);
    }
    float4 c[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      const float4 a = *reinterpret_cast<const float4*>(sf + (wall * RP + r) * FSTR + 4 * lane);
      c[r] = rnd4(kvm == 0 ? a + l[r] : a);
      y[r] = up4(rx[r]);
    }
    put_mod(dmod, R, c, m2, 768, 128, lane);
    rows_norm(y, eps, rs);
    const float4 s_q = up4(s1_u);
    const float4 ds_q = dsig(s_q);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      g[r] = c[r] * y[r];
      if (!IDENT) g[r] = g[r] * ds_q;
      c[r] = c[r] * s_q;
    }
    put_mod(dmod, R, g, m3, 768, 0, lane, &c1);
    rows_ln_bwd(c, y, rs);
#pragma unroll
    for (int r = 0; r < RP; ++r) {
      float4 o = up4(ra[r]) + c[r];
      if (kvm == 1) o = o + l[r];
      wr4(dx, R.row(r), 128, 0, lane, o);
    }
    allbar();
  }
  pdl_trigger();
  float* red = reinterpret_cast<float*>(act);
  float* out = colpart + (size_t)blockIdx.x * 384;
  put_cols(red, c1, out, tid);
  put_cols(red, ck, out + 128, tid);
  put_cols(red, cq, out + 256, tid);
}

}  // namespace

extern "C" __global__ __launch_bounds__(512, 1) void pre_bwd90t_v2_32g(
    const __grid_constant__ CUtensorMap mw, const T* __restrict__ dp, const T* __restrict__ x1,
    const T* __restrict__ x, const T* __restrict__ mod, const T* __restrict__ mkv, const T* __restrict__ da2,
    const float* __restrict__ bs, T* __restrict__ dmod, T* __restrict__ dmkv, T* __restrict__ dx,
    float* __restrict__ colpart, int M, int nmod, float eps, int natoms, int kvm) {
  pre_bwd_body_32g(&mw, dp, x1, x, mod, mkv, da2, bs, dmod, dmkv, dx, colpart, M, nmod, eps, natoms, kvm);
}

extern "C" __global__ __launch_bounds__(512, 1) void tr_bwd90t_v2_32(
    const __grid_constant__ CUtensorMap mab, const __grid_constant__ CUtensorMap md, const T* __restrict__ dy,
    const T* __restrict__ t, const T* __restrict__ mod, const T* __restrict__ x2, T* __restrict__ dt, T* __restrict__ dmod,
    T* __restrict__ hh, T* __restrict__ dab, float* __restrict__ colpart, int M, int nmod, int natoms) {
  tr_body<32, false>(&mab, &md, dy, t, mod, x2, dt, dmod, hh, dab, colpart, M, nmod, natoms);
}

extern "C" __global__ __launch_bounds__(512, 1) void tr_bwd90t_v2_32g(
    const __grid_constant__ CUtensorMap mab, const __grid_constant__ CUtensorMap md, const T* __restrict__ dy,
    const T* __restrict__ t, const T* __restrict__ mod, const T* __restrict__ x2, T* __restrict__ dt, T* __restrict__ dmod,
    T* __restrict__ hh, T* __restrict__ dab, float* __restrict__ colpart, int M, int nmod, int natoms) {
  tr_body<32, true>(&mab, &md, dy, t, mod, x2, dt, dmod, hh, dab, colpart, M, nmod, natoms);
}

extern "C" __global__ __launch_bounds__(512, 1) void post_bwd90t_v2_32g(
    const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mo, const T* __restrict__ dab,
    const T* __restrict__ dy, const T* __restrict__ a2, const T* __restrict__ mod, const T* __restrict__ u,
    const T* __restrict__ sg, const T* __restrict__ o, T* __restrict__ da2, T* __restrict__ du, T* __restrict__ gated,
    T* __restrict__ do_, T* __restrict__ dp, T* __restrict__ dmod, float* __restrict__ dd, float* __restrict__ colpart,
    int M, int nmod, int N, float eps, int natoms) {
  post_body<32, true>(&mw, &mo, dab, dy, a2, mod, u, sg, o, da2, du, gated, do_, dp, dmod, dd, colpart, M, nmod, N, eps, natoms);
}

// Fast multi-CTA row-parallel PDL column-partial reduction: [ctas, cols] fp32 -> [cols] fp32 (32 cols/CTA, 8 warps/CTA!)
extern "C" __global__ __launch_bounds__(256) void colpart_sum_sm90(
    const float* __restrict__ part, float* __restrict__ out, int ctas, int cols) {
  pdl_wait();
  pdl_trigger();
  __shared__ float sm[8 * 32];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x * 32 + lane;
  float s = 0.f;
  for (int i = warp; i < ctas; i += 8) s += part[i * cols + c];
  sm[warp * 32 + lane] = s;
  __syncthreads();
  if (warp == 0) {
    float tot = (sm[lane] + sm[32 + lane]) + (sm[64 + lane] + sm[96 + lane]) +
                (sm[128 + lane] + sm[160 + lane]) + (sm[192 + lane] + sm[224 + lane]);
    out[c] = tot;
  }
}
