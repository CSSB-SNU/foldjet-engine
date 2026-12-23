// lnf90.cuh -- r = m * relu(LN(x) W1^T + b1) with the LayerNorm FOLDED into the GEMM (RFD4-Proteina PairTransition, D = 384, eval).
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic-derived sm_90a Transition kernels and tmn_ptx.cuh (modified); see licenses/THIRD_PARTY_NOTICES.md.
//
//   LN(x)_k = (x_k - mean) rs g_k + beta_k   =>   LN(x) W1_j^T + b1_j = rs (x . W'_j) - (rs mean) u_j + v_j
//   with W' = bf16(W1 o g) [H][D] (gamma folded into the weight), u_j = sum_k W'_jk (fp32, of the rounded W' so that the mean
//   cancels consistently), v_j = W1_j . beta + b1_j (fp32).
// So the GEMM runs on the RAW x tile and the LayerNorm is only its row statistics, applied in the epilogue: no normalise pass over
// shared memory, no xn anywhere.  Structure (from lnr90.cuh / the wide Transition's ln_swiglu_gemm): a CTA owns 128-row blocks, keeps
// the block's x tile resident in shared memory (6 slabs of 64 columns, each with its own full / free barrier), streams W' slabs, and
// runs the 6 N tiles of the block one after the other in ONE continuous software pipeline over all of its blocks:
//   * tile g's epilogue runs a quarter per slab under tile g + 1's MMAs (two accumulator sets per consumer warpgroup);
//   * the row statistics of a block are computed under its first tile's MMAs, a 64-column slab at a time (Chan's pairwise merge of
//     per-slab mean / M2: two-pass within a slab, stable);
//   * x slab q of the next block is loaded (by a second producer thread) as soon as the block's last tile has read slab q, and the
//     next block's first tile waits only for the slabs it reaches -- the tensor pipe does not drain between blocks.
// The row mask m (0 / 1) is applied to r (masked rows 0).
#pragma once

namespace lnf90 {
using namespace tmn;

constexpr int KD = 384, NQ = KD / 64, TBM = 128, TBN = 128;
constexpr int F_A = 0, F_AB = TBM * KD * 2;                            // resident raw x: NQ slabs x [128 rows][128 B]
constexpr int F_BS = TBN * 128;                                        // W' slab [128 n][64 k]
constexpr int F_STGW = 64 * TBN * 2;                                   // per consumer warpgroup: r tile [64 rows][128 cols]
constexpr int NSTAGE = (231424 - 1024 - F_AB - 2 * F_STGW - 256) / F_BS;
constexpr int F_B = F_AB, F_STG = F_B + NSTAGE * F_BS, F_BAR = F_STG + 2 * F_STGW;
constexpr int SMEM_BYTES = F_BAR + 256;
static_assert(NSTAGE >= 4 && SMEM_BYTES <= 231424, "shared memory budget");
static_assert(NQ == 6, "the epilogue / statistics schedule assumes 6 slabs");

__device__ __forceinline__ uint32_t swz(uint32_t row, uint32_t col_byte) {
  return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u));
}
__device__ __forceinline__ void tstore(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}

struct Rows { float mlo, mhi, rlo, rhi, clo, chi; };           // the fragment's two rows: mask, rstd, rstd * mean

struct Ctx {
  uint32_t su; uint64_t* full; uint64_t* empty; uint64_t* a_full; uint64_t* a_free; int cw, wtid, warp, lane; uint32_t it;
  const float4* uv;                                             // [H / 2] (u_c, v_c, u_c+1, v_c+1)
  float smean, sm2;                                             // running statistics of row 16 warp + lane / 2 (this lane's half)
  // training (SAVE): xn of the block is written from the resident raw x under its second tile, with this lane's row statistics
  const float* gamma; const float* beta; __nv_bfloat16* xn; int M, xrow; float xrs, xmean;
  int var;                                                      // probes: bit 0 no statistics, bit 2 no epilogue
};

// epilogue quarter GP (0..3) of a [64 rows][128 cols] tile at columns n0: groups 4 GP .. 4 GP + 3 (two stmatrix x4)
template <int GP> __device__ __forceinline__ void epi_chunk(const float (&acc)[64], uint32_t stg, int n0, const Rows& w, const Ctx& c) {
  const int mi = c.lane >> 3, mrow = 16 * c.warp + 8 * (mi & 1) + (c.lane & 7), c0 = 2 * (c.lane & 3);
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
    const int p = 2 * GP + pp;
    uint32_t hp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int g = 2 * p + (q >> 1), rb = q & 1, ia = 4 * g + 2 * rb;
      const float4 t = __ldg(c.uv + ((n0 + 8 * g + c0) >> 1));
      const float rs = rb ? w.rhi : w.rlo, cc = rb ? w.chi : w.clo, mr = rb ? w.mhi : w.mlo;
      hp[q] = pack_bf16(fmaxf(__fmaf_rn(rs, acc[ia], __fmaf_rn(-cc, t.x, t.y)), 0.f) * mr,
                        fmaxf(__fmaf_rn(rs, acc[ia + 1], __fmaf_rn(-cc, t.z, t.w)), 0.f) * mr);
    }
    const int col = 8 * (2 * p + (mi >> 1));
    stsm_x4(stg + (col >> 6) * 8192 + swz((uint32_t)mrow, (uint32_t)((col & 63) * 2)), hp[0], hp[1], hp[2], hp[3]);
  }
}

// statistics of x slab q for the warp's 16 rows: lane -> row 16 warp + lane / 2, columns 32 (lane & 1) .. + 31 of the slab
__device__ __forceinline__ void stat_slab(int q, Ctx& c) {
  const uint32_t row = (uint32_t)(64 * c.cw + 16 * c.warp + (c.lane >> 1));
  float s = 0.f, vals[32];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v4 = lds128(c.su + F_A + q * 16384 + swz(row, (uint32_t)((4 * (c.lane & 1) + i) * 16)));
    const uint32_t w4[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) { vals[8 * i + 2 * e] = bf16lo(w4[e]); vals[8 * i + 2 * e + 1] = bf16hi(w4[e]); }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) s = __fadd_rn(s, vals[i]);
  const float mh = __fmul_rn(s, 1.f / 32);
  float m2 = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) { const float d = __fsub_rn(vals[i], mh); m2 = __fmaf_rn(d, d, m2); }
  // the partner half (lane ^ 1): two sets of 32 -> one of 64 (symmetric: both lanes get the same bits)
  const float mo = __shfl_xor_sync(0xffffffffu, mh, 1), m2o = __shfl_xor_sync(0xffffffffu, m2, 1);
  const float dm = __fsub_rn(mh, mo);
  const float mq = __fmul_rn(__fadd_rn(mh, mo), 0.5f), m2q = __fmaf_rn(__fmul_rn(dm, dm), 16.f, __fadd_rn(m2, m2o));
  if (q == 0) { c.smean = mq; c.sm2 = m2q; return; }
  // merge into the running (64 q columns, smean, sm2): Chan et al.
  const float na = 64.f * q, f = 64.f / (na + 64.f), d = __fsub_rn(mq, c.smean);
  c.smean = __fmaf_rn(d, f, c.smean);
  c.sm2 = __fadd_rn(__fadd_rn(c.sm2, m2q), __fmul_rn(__fmul_rn(d, d), na * f));
}
// the block's statistics -> this thread's two fragment rows (16 warp + lane / 4 and + 8)
__device__ __forceinline__ void stat_rows(Rows& w, float eps, const Ctx& c) {
  const float rs = rsqrtf(__fmaf_rn(c.sm2, 1.f / KD, eps)), cc = __fmul_rn(c.smean, rs);
  const int src = 2 * (c.lane >> 2);
  w.rlo = __shfl_sync(0xffffffffu, rs, src); w.rhi = __shfl_sync(0xffffffffu, rs, src + 16);
  w.clo = __shfl_sync(0xffffffffu, cc, src); w.chi = __shfl_sync(0xffffffffu, cc, src + 16);
}

// training: the block's statistics for this lane's row (16 warp + lane / 2 of the warpgroup) -> xn writes; rstd / c1 stored
__device__ __forceinline__ void stat_finish(int row0, float eps, float* __restrict__ rstd, float* __restrict__ c1, Ctx& c) {
  c.xrow = row0 + 64 * c.cw + 16 * c.warp + (c.lane >> 1);
  c.xrs = rsqrtf(__fmaf_rn(c.sm2, 1.f / KD, eps));
  c.xmean = c.smean;
  if ((c.lane & 1) == 0 && c.xrow < c.M) { rstd[c.xrow] = c.xrs; c1[c.xrow] = __fmul_rn(c.smean, c.xrs); }
}
// training: xn columns 64 q + 32 (lane & 1) .. + 31 of this lane's row, from the resident raw x (same arithmetic as lnr90's LN)
__device__ __forceinline__ void xn_slab(int q, const Ctx& c) {
  if (c.xrow >= c.M) return;
  const uint32_t row = (uint32_t)(64 * c.cw + 16 * c.warp + (c.lane >> 1));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int gi = 4 * (c.lane & 1) + i, col = 64 * q + 8 * gi;
    const uint4 v4 = lds128(c.su + F_A + q * 16384 + swz(row, (uint32_t)(gi * 16)));
    const float4 ga = __ldg(reinterpret_cast<const float4*>(c.gamma + col)), gb = __ldg(reinterpret_cast<const float4*>(c.gamma + col + 4));
    const float4 ba = __ldg(reinterpret_cast<const float4*>(c.beta + col)), bb = __ldg(reinterpret_cast<const float4*>(c.beta + col + 4));
    const float gg[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w}, bt[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
    const uint32_t w4[4] = {v4.x, v4.y, v4.z, v4.w};
    uint4 o; uint32_t* op = &o.x;
#pragma unroll
    for (int e = 0; e < 4; ++e)
      op[e] = pack_bf16(__fmaf_rn(__fmul_rn(__fsub_rn(bf16lo(w4[e]), c.xmean), c.xrs), gg[2 * e], bt[2 * e]),
                        __fmaf_rn(__fmul_rn(__fsub_rn(bf16hi(w4[e]), c.xmean), c.xrs), gg[2 * e + 1], bt[2 * e + 1]));
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(c.xn + (size_t)c.xrow * KD + col), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
  }
}

__device__ __forceinline__ void epi_begin(const Ctx& c) {        // the previous tile's store has read the staging buffer
  if (c.wtid == 0) tma_store_wait_read<0>();
  named_bar_sync(1 + c.cw, 128);
}
__device__ __forceinline__ void epi_end(const CUtensorMap* mR, uint32_t stg, int col, int row, const Ctx& c) {
  if (c.var & 4) return;
  fence_proxy_async();
  named_bar_sync(1 + c.cw, 128);
  if (c.wtid == 0 && !(c.var & 32)) { tstore(mR, stg, col, row); tstore(mR, stg + 8192, col + 64, row); tma_store_commit(); }   // bit 5: probe, no store
}

// one N tile (all NQ slabs) into A.  EPI: the previous tile's epilogue (P, columns pn0, rows pw) quarters at slabs 1..4.
// FIRST: the block's first tile -- wait for each x slab, and compute the block's row statistics slab by slab.
// LAST: the block's last tile -- each slab's MMAs retiring frees that x slab for the next block.
template <bool EPI>
__device__ __forceinline__ void mainloop(float (&A)[64], const float (&P)[64], uint32_t pstg, int pn0, const Rows& pw, bool first, bool xsave, bool last,
                                         uint32_t bpar, Ctx& c) {
#pragma unroll
  for (int e = 0; e < 64; ++e) A[e] = 0.f;
  int prev = 0;
#pragma unroll
  for (int kb = 0; kb < NQ; ++kb, ++c.it) {
    const int s = (int)(c.it % NSTAGE);
    if (first) mbar_wait(c.a_full + kb, bpar);
    mbar_wait(c.full + s, (c.it / NSTAGE) & 1u);
    const uint32_t a0 = c.su + F_A + kb * 16384 + c.cw * 8192, b0 = c.su + F_B + s * F_BS;
    fence_regs(A); wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) tr90::mma<__nv_bfloat16, 128>(A, smem_desc(a0 + ks * 32, 16, 1024, 1), smem_desc(b0 + ks * 32, 16, 1024, 1));
    wgmma_commit();
    if (EPI && !(c.var & 4)) {
      const int k0 = (c.var & 64) ? 2 : 1;                 // probe bit 6: the quarters at slabs 2..5 (more time for the previous store)
      if (kb == k0) { epi_begin(c); epi_chunk<0>(P, pstg, pn0, pw, c); }
      if (kb == k0 + 1) epi_chunk<1>(P, pstg, pn0, pw, c);
      if (kb == k0 + 2) epi_chunk<2>(P, pstg, pn0, pw, c);
      if (kb == k0 + 3) epi_chunk<3>(P, pstg, pn0, pw, c);
    }
    if (first && !(c.var & 1)) stat_slab(kb, c);
    if (xsave) xn_slab(kb, c);
    if (c.var & 2) {                                        // probe bit 1: one slab of MMAs left in flight, the previous slab released
      if (kb > 0) {
        wgmma_wait<1>(); fence_regs(A);
        if (c.wtid == 0) {
          mbar_arrive(c.empty + prev);
          if (last) { fence_proxy_async(); mbar_arrive(c.a_free + kb - 1); }
        }
      }
      prev = s;
    } else {
      wgmma_wait<0>(); fence_regs(A);
      if (c.wtid == 0) {
        mbar_arrive(c.empty + s);
        if (last) { fence_proxy_async(); mbar_arrive(c.a_free + kb); }   // the statistics reads (generic proxy) before the TMA refill
      }
    }
  }
  if (c.var & 2) {
    wgmma_wait<0>(); fence_regs(A);
    if (c.wtid == 0) {
      mbar_arrive(c.empty + prev);
      if (last) { fence_proxy_async(); mbar_arrive(c.a_free + NQ - 1); }
    }
  }
}
// mX: x [M][KD] box {64, 64}; mB: W' [H][KD] box {64, 128}; mR: r [M][H] box {64, 64}.  H = 768 (6 N tiles).
// u, v: fp32 [H] (see the top).  VAR bit 3: each CTA walks the N tiles from its own start (spreads the W' reads over L2).
template <bool SAVE, int VAR>   // SAVE (training): also xn [M][KD] bf16, rstd, c1 = rstd * mean [M] fp32
__global__ void __launch_bounds__(384, 1)
lnf_kernel(const __grid_constant__ CUtensorMap mX, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mR,
           const float4* __restrict__ uv, const float* __restrict__ rowmask, int M, int H, float eps,
           const float* __restrict__ gamma, const float* __restrict__ beta, __nv_bfloat16* __restrict__ xn, float* __restrict__ rstd,
           float* __restrict__ c1, const int* __restrict__ live, const int* __restrict__ dead, uint8_t* __restrict__ zt, int zrow) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* a_full = empty + NSTAGE;                        // [NQ]: x slab q of the current block has landed
  uint64_t* a_free = a_full + NQ;                           // [NQ]: both warpgroups' last-tile MMAs on x slab q have retired
  const int NT = H / TBN;
  int MB = (M + TBM - 1) / TBM;
  const int rot = (VAR & 8) ? (int)(blockIdx.x % NT) : 0;
  auto col = [&](int n) { int k = n + rot; return (k >= NT ? k - NT : k) * TBN; };
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    for (int q = 0; q < NQ; ++q) { mbar_init(a_full + q, 1); mbar_init(a_free + q, 2); }
    fence_barrier_init();
  }
  __syncthreads();
  tr90::pdl_trigger();
  tr90::pdl_wait();
  if (live) MB = __ldg(live);                              // logical blocks: the live 128-row blocks only
  if (wg == 0) {                                          // ------------------------------------------------ producers
    setmaxnreg_dec<40>();
    if (tid == 0) {                                       // W' slabs
      uint32_t it = 0;
      for (int mb = blockIdx.x; mb < MB; mb += gridDim.x)
        for (int n = 0; n < NT; ++n)
          for (int kb = 0; kb < NQ; ++kb, ++it) {
            const int s = (int)(it % NSTAGE);
            if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
            mbar_arrive_expect_tx(full + s, F_BS);
            tma_load_2d(sm + F_B + s * F_BS, &mB, full + s, kb * 64, col(n));
          }
    } else if (tid == 32) {                               // x slabs of each block, each as soon as the previous block has freed it
      uint32_t bl = 0;
      for (int mb = blockIdx.x; mb < MB; mb += gridDim.x, ++bl) {
        for (int q = 0; q < NQ; ++q) {
          if (bl > 0) mbar_wait(a_free + q, (bl - 1) & 1u);
          mbar_arrive_expect_tx(a_full + q, 16384);
          for (int h = 0; h < 2; ++h) tma_load_2d(sm + F_A + q * 16384 + h * 8192, &mX, a_full + q, 64 * q, pblk(live, mb) * TBM + 64 * h);
        }
        if (mb + (int)gridDim.x < MB) {                   // the next block's x towards L2 now: its loads later hit
          const int nm = pblk(live, mb + (int)gridDim.x) * TBM;
          for (int q = 0; q < NQ; ++q)
            for (int h = 0; h < 2; ++h)
              asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"(&mX), "r"(64 * q), "r"(nm + 64 * h) : "memory");
        }
      }
    } else if (dead != nullptr && warp == 2) {          // idle producer warp 2: zero the skipped blocks of the output
      zero_dead_rows(dead, M, zt, zrow, sm + SMEM_BYTES, lane);
    }
    return;
  }
  setmaxnreg_inc<232>();                                  // ------------------------------------------------ consumers
  const int cw = wg - 1;
  Ctx c{su, full, empty, a_full, a_free, cw, wtid, warp, lane, 0u, uv, 0.f, 0.f, gamma, beta, xn, M, 0, 0.f, 0.f, VAR};
  auto TRT = [&](int tile) {                                 // VAR bit 4 (eval probe): end time of each mainloop -> rstd as [grid][96] u64
    if constexpr ((VAR & 16) != 0 && !SAVE) {
      if (cw == 0 && wtid == 0 && tile < 96) {
        uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        reinterpret_cast<uint64_t*>(rstd)[(size_t)blockIdx.x * 96 + tile] = t;
      }
    }
  };
  const uint32_t stg = su + F_STG + cw * F_STGW;
  auto load_mask = [&](int mb, Rows& w) {
    const int r0 = pblk(live, mb) * TBM + 64 * cw + 16 * warp + (lane >> 2);
    w.mlo = r0 < M ? rowmask[r0] : 0.f;
    w.mhi = r0 + 8 < M ? rowmask[r0 + 8] : 0.f;
  };
  // the tile sequence of this CTA: (block b, N tile n), g = 6 b + n; tile g's epilogue runs under tile g + 1
  const int nblk = blockIdx.x < MB ? (MB - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
  const int ntile = nblk * NT;
  Rows cur, nxt;
  float AX[64], AY[64];
  if (ntile > 0) {
    load_mask(blockIdx.x, nxt);
    mainloop<false>(AX, AY, 0u, 0, nxt, true, false, NT == 1, 0u, c);
    TRT(0);
    stat_rows(nxt, eps, c);
    if (SAVE) stat_finish(pblk(live, blockIdx.x) * TBM, eps, rstd, c1, c);
    cur = nxt;
  }
  int g = 0;
  for (; g + 1 < ntile; g += 2) {
    // ---- tile g + 1 -> Y, epilogue of tile g (X)
    {
      const int b1i = (g + 1) / NT, n1 = (g + 1) - b1i * NT;
      const bool fst = n1 == 0;
      if (fst) load_mask(blockIdx.x + b1i * gridDim.x, nxt);
      mainloop<true>(AY, AX, stg, col(g % NT), cur, fst, SAVE && !(VAR & 128) && n1 == 1, n1 == NT - 1, (uint32_t)b1i & 1u, c);
      TRT(g + 1);
      epi_end(&mR, stg, col(g % NT), pblk(live, blockIdx.x + (g / NT) * gridDim.x) * TBM + 64 * cw, c);
      if (fst) { stat_rows(nxt, eps, c); cur = nxt; if (SAVE) stat_finish(pblk(live, blockIdx.x + b1i * gridDim.x) * TBM, eps, rstd, c1, c); }
    }
    if (g + 2 >= ntile) {                                 // tile g + 1 was the last: its epilogue alone
      epi_begin(c);
      epi_chunk<0>(AY, stg, col((g + 1) % NT), cur, c); epi_chunk<1>(AY, stg, col((g + 1) % NT), cur, c);
      epi_chunk<2>(AY, stg, col((g + 1) % NT), cur, c); epi_chunk<3>(AY, stg, col((g + 1) % NT), cur, c);
      epi_end(&mR, stg, col((g + 1) % NT), pblk(live, blockIdx.x + ((g + 1) / NT) * gridDim.x) * TBM + 64 * cw, c);
      g += 2;
      break;
    }
    // ---- tile g + 2 -> X, epilogue of tile g + 1 (Y)
    {
      const int b2i = (g + 2) / NT, n2 = (g + 2) - b2i * NT;
      const bool fst = n2 == 0;
      if (fst) load_mask(blockIdx.x + b2i * gridDim.x, nxt);
      mainloop<true>(AX, AY, stg, col((g + 1) % NT), cur, fst, SAVE && !(VAR & 128) && n2 == 1, n2 == NT - 1, (uint32_t)b2i & 1u, c);
      TRT(g + 2);
      epi_end(&mR, stg, col((g + 1) % NT), pblk(live, blockIdx.x + ((g + 1) / NT) * gridDim.x) * TBM + 64 * cw, c);
      if (fst) { stat_rows(nxt, eps, c); cur = nxt; if (SAVE) stat_finish(pblk(live, blockIdx.x + b2i * gridDim.x) * TBM, eps, rstd, c1, c); }
    }
  }
  if (g == ntile - 1) {                                   // an odd tile count: the last tile (in X) has not had its epilogue
    epi_begin(c);
    epi_chunk<0>(AX, stg, col(g % NT), cur, c); epi_chunk<1>(AX, stg, col(g % NT), cur, c);
    epi_chunk<2>(AX, stg, col(g % NT), cur, c); epi_chunk<3>(AX, stg, col(g % NT), cur, c);
    epi_end(&mR, stg, col(g % NT), pblk(live, blockIdx.x + (g / NT) * gridDim.x) * TBM + 64 * cw, c);
  }
  if (wtid == 0) tma_store_wait_all();
}

}  // namespace lnf90
