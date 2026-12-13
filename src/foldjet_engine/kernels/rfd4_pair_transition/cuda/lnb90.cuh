// lnb90.cuh -- the PairTransition's input-gradient GEMM with the LayerNorm backward in its epilogue (sm_90a, D = 384, HID = 768):
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic-derived sm_90a Transition kernels and tmn_ptx.cuh (modified); see licenses/THIRD_PARTY_NOTICES.md.
//
//   q   = dps W'            dps = rstd * dpre [M][HID] (row-scaled by the drelu epilogue), W' = bf16(W1 o gamma) [HID][D]
//                           (handed over as W'^T [D][HID], K-major), so q = rstd * (dxn o gamma) = rstd * dxhat
//   dz  = q - mean(q) - xhat mean(q xhat) + m dy                xhat = x rstd - c1 (the forward's statistics), m the row mask
//   db2 = sum_rows m dy                                          (per-CTA partials, fixed order: deterministic)
//
// (the LayerNorm backward rstd (dxhat - mean dxhat - xhat mean(dxhat xhat)) with the rstd folded into dps.)  dxn never reaches memory.
// A CTA owns full 384-wide rows: 128-row tiles, two consumer warpgroups of 64 rows x 384 columns (two m64n192 accumulators each),
// a 4-stage TMA ring of (dps slab [128][32], W'^T slab [384][32]) in the 64-byte swizzle.  The tile's x is TMA-loaded into a resident
// [128][384] buffer during its mainloop (one barrier per warpgroup); dz is written over it in place, chunk by chunk (64 columns), and
// TMA-stored from there.  The epilogue runs after the mainloop (the producer keeps filling the ring for the next tile meanwhile):
// pass 1 the row sums of q and q xhat (x from shared memory), pass 2 per chunk dz (dy from global, L2-prefetched at the tile's start,
// one chunk ahead in registers), db2 from the chunk's m dy by a reduce-scatter over the warp's row lanes into 12 column accumulators.
#pragma once

namespace lnb90 {
using namespace tmn;

constexpr int D = 384, HID = 768, BM = 128, BK = 32, KB = HID / BK;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = D * BK * 2, STAGE = A_BYTES + B_BYTES;     // 8 KB + 24 KB
constexpr int NSTAGE = 4;
constexpr int CHUNK = 64 * 64 * 2;                                  // one [64 rows][64 cols] bf16 block of x / dz (128-byte swizzle)
constexpr int F_X = NSTAGE * STAGE, F_BAR = F_X + 2 * 6 * CHUNK, SMEM_BYTES = F_BAR + 256;
static_assert(SMEM_BYTES <= 231424, "shared memory budget");

__device__ __forceinline__ uint32_t swz(uint32_t row, uint32_t col_byte) {
  return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u));
}
__device__ __forceinline__ uint64_t d64(uint32_t addr) { return smem_desc(addr, 16, 512, 2); }   // K-major, 64-byte swizzle

#define LNB_Q(g, i) ((g) < 24 ? aL[4 * (g) + (i)] : aH[4 * ((g) - 24) + (i)])

// mA: dps [M][HID] box {32, 128} (64B swizzle); mB: W'^T [D][HID] box {32, 192} (64B swizzle); mX: x [M][D] box {64, 64} (load and
// the dz store, 128B swizzle: mO the dz map); mY: dy [M][D] box {64, 128} (L2 prefetch only).  part [gridDim][D]: db2 partials.
// VAR probe bits: 1 skip the LayerNorm math (dz = q + m dy), 2 no dy L2 prefetch.
template <int VAR>
__global__ void __launch_bounds__(384, 1)
lnb_kernel(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mO,
           const __grid_constant__ CUtensorMap mX, const __grid_constant__ CUtensorMap mY, const __nv_bfloat16* __restrict__ x,
           const __nv_bfloat16* __restrict__ dy, const float* __restrict__ rowmask, const float* __restrict__ rstd,
           const float* __restrict__ c1, float* __restrict__ part, int M, const int* __restrict__ live, const int* __restrict__ dead,
           uint8_t* __restrict__ zt, int zrow) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* xfull = empty + NSTAGE;                         // [cw]: this warpgroup's x rows of the tile have landed
  uint64_t* xfree = xfull + 2;                              // [cw]: its dz stores of the previous tile have read the buffer
  int MT = (M + BM - 1) / BM;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    for (int i = 0; i < 2; ++i) { mbar_init(xfull + i, 1); mbar_init(xfree + i, 1); }
    fence_barrier_init();
  }
  __syncthreads();
  tr90::pdl_trigger();
  tr90::pdl_wait();
  if (live) MT = __ldg(live);                              // the live 128-row blocks only
  if (wg == 0) {                                            // ------------------------------------------------ producers
    setmaxnreg_dec<24>();
    if (tid == 0) {                                         // the (dps, W'^T) ring
      uint32_t it = 0;
      for (int t = blockIdx.x; t < MT; t += gridDim.x) {
        const int m0 = pblk(live, t) * BM;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = (int)(it % NSTAGE);
          if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
          uint8_t* st = sm + s * STAGE;
          mbar_arrive_expect_tx(full + s, STAGE);
          tma_load_2d(st, &mA, full + s, kb * BK, m0);
          tma_load_2d(st + A_BYTES, &mB, full + s, kb * BK, 0);
          tma_load_2d(st + A_BYTES + 192 * BK * 2, &mB, full + s, kb * BK, 192);
        }
        for (int d = 0; d < 3; ++d, ++it) {                 // the tile's dy through the ring: 3 stages of 4 [64][64] chunks
          const int s = (int)(it % NSTAGE);
          if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
          uint8_t* st = sm + s * STAGE;
          mbar_arrive_expect_tx(full + s, STAGE);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int ccw = d < 2 ? d : b >> 1, cc = d < 2 ? b : 4 + (b & 1);   // stage d: cw d chunks 0..3; stage 2: chunks 4, 5 of both
            tma_load_2d(st + b * CHUNK, &mY, full + s, 64 * cc, m0 + 64 * ccw);
          }
        }
      }
    } else if (tid == 32) {                                 // x tiles
      uint32_t tl = 0;
      for (int t = blockIdx.x; t < MT; t += gridDim.x, ++tl) {
        const int m0 = pblk(live, t) * BM;
        for (int cw = 0; cw < 2; ++cw) {
          if (tl > 0) mbar_wait(xfree + cw, (tl - 1) & 1u);
          mbar_arrive_expect_tx(xfull + cw, 6 * CHUNK);
#pragma unroll
          for (int c = 0; c < 6; ++c) tma_load_2d(sm + F_X + (cw * 6 + c) * CHUNK, &mX, xfull + cw, 64 * c, m0 + 64 * cw);
        }
      }
    } else if (dead != nullptr && warp == 2) {          // idle producer warp 2: zero the skipped blocks of the output
      zero_dead_rows(dead, M, zt, zrow, sm + SMEM_BYTES, lane);
    }
    return;
  }
  setmaxnreg_inc<240>();                                    // ------------------------------------------------ consumers
  const int cw = wg - 1;
  const int rl = 16 * warp + (lane >> 2), c0 = 2 * (lane & 3);
  const uint32_t xb = su + F_X + cw * 6 * CHUNK;
  float csum[6][2];
#pragma unroll
  for (int c = 0; c < 6; ++c) { csum[c][0] = 0.f; csum[c][1] = 0.f; }
  uint32_t it = 0, tl = 0;
  for (int t = blockIdx.x; t < MT; t += gridDim.x, ++tl) {
    const int m0 = pblk(live, t) * BM, rlo = m0 + 64 * cw + rl, rhi = rlo + 8;
    const bool vlo = rlo < M, vhi = rhi < M;
    float rsl = 0.f, rsh = 0.f, ccl = 0.f, cch = 0.f, mkl = 0.f, mkh = 0.f;     // loaded near the end of the mainloop
    float aL[96], aH[96];
#pragma unroll
    for (int e = 0; e < 96; ++e) { aL[e] = 0.f; aH[e] = 0.f; }
    int prev = -1;
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = (int)(it % NSTAGE);
      mbar_wait(full + s, (it / NSTAGE) & 1u);
      const uint32_t a0 = su + s * STAGE + cw * (64 * BK * 2), b0 = su + s * STAGE + A_BYTES;
      fence_regs(aL); fence_regs(aH); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < BK / 16; ++ks) {
        tr90::mma<__nv_bfloat16, 192>(aL, d64(a0 + ks * 32), d64(b0 + ks * 32));
        tr90::mma<__nv_bfloat16, 192>(aH, d64(a0 + ks * 32), d64(b0 + 192 * BK * 2 + ks * 32));
      }
      wgmma_commit();
      if (kb == KB - 3) {
        if (vlo) { rsl = rstd[rlo]; ccl = c1[rlo]; mkl = rowmask[rlo]; }
        if (vhi) { rsh = rstd[rhi]; cch = c1[rhi]; mkh = rowmask[rhi]; }
      }
      if (kb == 2 && tl > 0 && wtid == 0) {                // the previous tile's dz stores have read the x buffer -> next x
        tma_store_wait_read<0>();
        mbar_arrive(xfree + cw);
      }
      if (prev >= 0) {
        wgmma_wait<1>(); fence_regs(aL); fence_regs(aH);
        if (wtid == 0) mbar_arrive(empty + prev);
      }
      prev = s;
    }
    wgmma_wait<0>(); fence_regs(aL); fence_regs(aH);
    if (wtid == 0) mbar_arrive(empty + prev);
    // ------------------------------------------------------------------------------------------- epilogue
    if (VAR & 4) {                                          // probe: the mainloop alone (the dy stages still pass through)
      for (int d = 0; d < 3; ++d) mbar_wait(full + (int)((it + d) % NSTAGE), ((it + d) / NSTAGE) & 1u);
      if (wtid == 0) for (int d = 0; d < 3; ++d) mbar_arrive(empty + (int)((it + d) % NSTAGE));
      it += 3;
      continue;
    }
    mbar_wait(xfull + cw, tl & 1u);
    // fragment addressing of ldmatrix / stmatrix x4 over a [64][64] chunk: pair p = column groups 2 p, 2 p + 1; register q of the
    // x4 = group 2 p + (q >> 1), row half q & 1 (the accumulator layout)
    const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
    // pass 1: row sums of q and q x (raw x): mean(q xhat) = rs mean(q x) - cc mean(q)
    float sql = 0.f, sqh = 0.f, sxl = 0.f, sxh = 0.f;
#pragma unroll
    for (int p = 0; p < 24; ++p) {
      uint32_t xr[4];
      ldsm_x4(xr, xb + (p >> 2) * CHUNK + swz((uint32_t)mrow, (uint32_t)(16 * (2 * (p & 3) + (mi >> 1)))));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int g = 2 * p + (q >> 1), rb = q & 1;
        const float a0 = LNB_Q(g, 2 * rb), a1 = LNB_Q(g, 2 * rb + 1);
        if (rb) { sqh += a0 + a1; sxh = __fmaf_rn(a0, bf16lo(xr[q]), __fmaf_rn(a1, bf16hi(xr[q]), sxh)); }
        else    { sql += a0 + a1; sxl = __fmaf_rn(a0, bf16lo(xr[q]), __fmaf_rn(a1, bf16hi(xr[q]), sxl)); }
      }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
      sql += __shfl_xor_sync(0xffffffffu, sql, o); sqh += __shfl_xor_sync(0xffffffffu, sqh, o);
      sxl += __shfl_xor_sync(0xffffffffu, sxl, o); sxh += __shfl_xor_sync(0xffffffffu, sxh, o);
    }
    // dz = q - xhat sa - sb + m dy = q - x (rs sa) + (cc sa - sb) + m dy,  sa = mean(q xhat), sb = mean(q)
    float Al, Ah, Bl, Bh;
    {
      const float mql = sql * (1.f / D), mqh = sqh * (1.f / D);
      const float sal = __fmaf_rn(rsl, sxl * (1.f / D), -ccl * mql), sah = __fmaf_rn(rsh, sxh * (1.f / D), -cch * mqh);
      Al = rsl * sal; Ah = rsh * sah; Bl = __fmaf_rn(ccl, sal, -mql); Bh = __fmaf_rn(cch, sah, -mqh);
    }
    // pass 2: dz in place of x, db2, per 64-column chunk.  dy ring stages: dit + cw = this warpgroup's chunks 0..3, dit + 2 = chunks
    // 4, 5 of both (slots 2 cw, 2 cw + 1)
    const uint32_t dit = it;
    mbar_wait(full + (int)((dit + cw) % NSTAGE), ((dit + cw) / NSTAGE) & 1u);
#pragma unroll
    for (int cb = 0; cb < 6; ++cb) {
      if (cb == 4) mbar_wait(full + (int)((dit + 2) % NSTAGE), ((dit + 2) / NSTAGE) & 1u);
      const uint32_t cbuf = xb + cb * CHUNK;
      const uint32_t ybuf = cb < 4 ? su + (uint32_t)((dit + cw) % NSTAGE) * STAGE + cb * CHUNK
                                   : su + (uint32_t)((dit + 2) % NSTAGE) * STAGE + (2 * cw + cb - 4) * CHUNK;
      float v[16];
#pragma unroll
      for (int pp = 0; pp < 4; ++pp) {
        const uint32_t off = swz((uint32_t)mrow, (uint32_t)(16 * (2 * pp + (mi >> 1))));
        uint32_t xr[4], yr[4], o[4];
        ldsm_x4(xr, cbuf + off);
        ldsm_x4(yr, ybuf + off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int gi = 2 * pp + (q >> 1), g = 8 * cb + gi, rb = q & 1;
          const float a0 = LNB_Q(g, 2 * rb), a1 = LNB_Q(g, 2 * rb + 1);
          const float A = rb ? Ah : Al, B = rb ? Bh : Bl, mk = rb ? mkh : mkl;
          const float y0 = bf16lo(yr[q]) * mk, y1 = bf16hi(yr[q]) * mk;
          float o0, o1;
          if (VAR & 1) { o0 = a0 + y0; o1 = a1 + y1; }
          else { o0 = __fmaf_rn(-A, bf16lo(xr[q]), a0 + B) + y0; o1 = __fmaf_rn(-A, bf16hi(xr[q]), a1 + B) + y1; }
          o[q] = pack_bf16(o0, o1);
          if (rb) { v[2 * gi] += y0; v[2 * gi + 1] += y1; } else { v[2 * gi] = y0; v[2 * gi + 1] = y1; }
        }
        stsm_x4(cbuf + off, o[0], o[1], o[2], o[3]);       // in place: the same lanes / addresses as the ldmatrix
      }
      {                                                     // db2: reduce-scatter of the 16 column values over the 8 row lanes
        float w8[8], w4[4];
        const bool b16 = lane & 16, b8 = lane & 8, b4 = lane & 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float send = b16 ? v[i] : v[8 + i], keep = b16 ? v[8 + i] : v[i];
          w8[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float send = b8 ? w8[i] : w8[4 + i], keep = b8 ? w8[4 + i] : w8[i];
          w4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float send = b4 ? w4[i] : w4[2 + i], keep = b4 ? w4[2 + i] : w4[i];
          csum[cb][i] += keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }
      }
      fence_proxy_async();
      named_bar_sync(1 + cw, 128);
      if (wtid == 0) {
        tr90::tma_store_2d(&mO, cbuf, 64 * cb, m0 + 64 * cw); tma_store_commit();
        if (cb == 3) {                                      // stages dit, dit + 1 (this warpgroup's part read; the other's untouched)
          mbar_arrive(empty + (int)(dit % NSTAGE)); mbar_arrive(empty + (int)((dit + 1) % NSTAGE));
        }
        if (cb == 5) mbar_arrive(empty + (int)((dit + 2) % NSTAGE));
      }
    }
    it += 3;
  }
  // db2 partial of this CTA: lane holds columns 64 c + 8 gi + c0 + e, gi = 4 b16 + 2 b8 + b4
  if (wtid == 0) tma_store_wait_all();
  float* red = reinterpret_cast<float*>(sm);                // ring stage 0..: all loads consumed
  named_bar_sync(3, 256);
  {
    const int gi = 4 * ((lane >> 4) & 1) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1);
#pragma unroll
    for (int c = 0; c < 6; ++c)
#pragma unroll
      for (int e = 0; e < 2; ++e) red[(cw * 4 + warp) * D + 64 * c + 8 * gi + c0 + e] = csum[c][e];
  }
  named_bar_sync(3, 256);
  for (int ct = cw * 128 + wtid; ct < D; ct += 256) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w * D + ct];
    part[(size_t)blockIdx.x * D + ct] = s;
  }
}
#undef LNB_Q

}  // namespace lnb90
