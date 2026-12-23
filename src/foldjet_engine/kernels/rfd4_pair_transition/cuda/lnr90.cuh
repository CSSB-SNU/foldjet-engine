// lnr90.cuh -- r = m * relu(LN(x) W1^T + b1) with the LayerNorm INSIDE the GEMM (RFD4-Proteina PairTransition, D = 384).
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic-derived sm_90a Transition kernels and tmn_ptx.cuh (modified); see licenses/THIRD_PARTY_NOTICES.md.
//
// Adapted from the engine's wide Transition `kernels/transition/cuda/wide/kernels/ln_swiglu_gemm.cu` (lnsg): a CTA owns a 128-row
// block, TMA-loads the raw x rows, normalises them in place in shared memory (two-pass fp32 LN, each consumer warpgroup its own 64
// rows), keeps that xn tile RESIDENT and runs every 128-column N tile of the block against it, streaming only the W1 slabs.
// Differences from lnsg: a plain 128-column output tile (ReLU + bias + row mask instead of the a|b SwiGLU pairing), a 16 KB staging
// buffer per tile, and the next block's x is loaded slab by slab as soon as the last N tile's MMAs have read that slab
// (a_free[q] per 64-column slab) instead of after the whole block, so the x load overlaps the last tile and its epilogue.
// Software-pipelined epilogue (lnsg SWP): tile n's epilogue runs, a quarter per slab, under tile n+1's MMAs (two accumulator sets).
// The row mask m (0 / 1) is applied to r: masked rows store r = 0, which the backward relies on (dW2 = dy^T r, (r > 0) gate).
#pragma once

namespace lnr90 {
using namespace tmn;

constexpr int KD = 384, NQ = KD / 64, TBM = 128, TBN = 128;
constexpr int F_A = 0, F_AB = TBM * KD * 2;                            // resident x / xn: NQ slabs x [128 rows][128 B]
constexpr int F_BS = TBN * 128;                                        // W1 slab [128 n][64 k]
constexpr int F_STGW = 64 * TBN * 2;                                   // per consumer warpgroup and buffer: r tile [64 rows][128 cols]
constexpr int NSTG = 1;                                                // staging buffers per consumer warpgroup (1: a deeper W1 ring)
constexpr int NSTAGE = (231424 - 1024 - F_AB - 2 * NSTG * F_STGW - 256) / F_BS;
constexpr int F_B = F_AB, F_STG = F_B + NSTAGE * F_BS, F_BAR = F_STG + 2 * NSTG * F_STGW;
constexpr int SMEM_BYTES = F_BAR + 256;
static_assert(NSTAGE >= 3 && SMEM_BYTES <= 231424, "shared memory budget");
static_assert(NQ >= 5, "the epilogue is spread over slabs 1 .. 4");

__device__ __forceinline__ uint32_t swz(uint32_t row, uint32_t col_byte) {
  return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u));
}
__device__ __forceinline__ void stg128u(void* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void tstore(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}

struct Ctx {
  uint32_t su; uint64_t* full; uint64_t* empty; uint64_t* a_free; int cw, wtid, warp, lane; uint32_t it;
  const float* bias; float mlo, mhi;
};

// epilogue quarter GP (0..3) of a [64 rows][128 cols] tile: column groups 4 GP .. 4 GP + 3 (two stmatrix x4)
template <int GP> __device__ __forceinline__ void epi_chunk(const float (&acc)[64], uint32_t stg, int n0, const Ctx& c) {
  const int mi = c.lane >> 3, mrow = 16 * c.warp + 8 * (mi & 1) + (c.lane & 7), c0 = 2 * (c.lane & 3);
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
    const int p = 2 * GP + pp;
    uint32_t hp[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int g = 2 * p + (q >> 1), rb = q & 1, ia = 4 * g + 2 * rb;
      const float2 b = __ldg(reinterpret_cast<const float2*>(c.bias + n0 + 8 * g + c0));
      const float mr = rb ? c.mhi : c.mlo;
      hp[q] = pack_bf16(fmaxf(acc[ia] + b.x, 0.f) * mr, fmaxf(acc[ia + 1] + b.y, 0.f) * mr);
    }
    const int col = 8 * (2 * p + (mi >> 1));
    stsm_x4(stg + (col >> 6) * 8192 + swz((uint32_t)mrow, (uint32_t)((col & 63) * 2)), hp[0], hp[1], hp[2], hp[3]);
  }
}
__device__ __forceinline__ void epi_all(const float (&acc)[64], uint32_t stg, int n0, const Ctx& c) {
  epi_chunk<0>(acc, stg, n0, c); epi_chunk<1>(acc, stg, n0, c); epi_chunk<2>(acc, stg, n0, c); epi_chunk<3>(acc, stg, n0, c);
}
__device__ __forceinline__ void epi_begin(const Ctx& c) {   // the store that last used this staging buffer has read it
  if (c.wtid == 0) tma_store_wait_read<NSTG - 1>();
  named_bar_sync(1 + c.cw, 128);
}
// all NQ slabs of one N tile into A; when EPI, the previous tile's (P, columns pn0) epilogue quarters run between the slabs.
// LAST: this is the block's last N tile -- each slab's MMAs retiring frees that slab of the resident x tile for the next block.
template <bool EPI, bool W1> __device__ __forceinline__ void mainloop(float (&A)[64], const float (&P)[64], uint32_t pstg, int pn0, bool last, Ctx& c) {
#pragma unroll
  for (int e = 0; e < 64; ++e) A[e] = 0.f;
  int prev = -1;
#pragma unroll
  for (int kb = 0; kb < NQ; ++kb, ++c.it) {
    const int s = (int)(c.it % NSTAGE);
    mbar_wait(c.full + s, (c.it / NSTAGE) & 1u);
    const uint32_t a0 = c.su + F_A + kb * 16384 + c.cw * 8192, b0 = c.su + F_B + s * F_BS;
    fence_regs(A); wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) tr90::mma<__nv_bfloat16, 128>(A, smem_desc(a0 + ks * 32, 16, 1024, 1), smem_desc(b0 + ks * 32, 16, 1024, 1));
    wgmma_commit();
    if constexpr (EPI) {
      if (kb == 1) { epi_begin(c); epi_chunk<0>(P, pstg, pn0, c); }   // slab 1: the previous store has had slab 0 to read the buffer
      if (kb == 2) epi_chunk<1>(P, pstg, pn0, c);
      if (kb == 3) epi_chunk<2>(P, pstg, pn0, c);
      if (kb == 4) epi_chunk<3>(P, pstg, pn0, c);
    }
    if constexpr (W1) {                                     // keep one slab's MMAs in flight; release the previous slab
      if (prev >= 0) {
        wgmma_wait<1>(); fence_regs(A);
        if (c.wtid == 0) { mbar_arrive(c.empty + prev); if (last) mbar_arrive(c.a_free + kb - 1); }
      }
      prev = s;
    } else {
      wgmma_wait<0>(); fence_regs(A);
      if (c.wtid == 0) {
        mbar_arrive(c.empty + s);
        if (last) mbar_arrive(c.a_free + kb);
      }
    }
  }
  if constexpr (W1) {
    wgmma_wait<0>(); fence_regs(A);
    if (c.wtid == 0) { mbar_arrive(c.empty + prev); if (last) mbar_arrive(c.a_free + NQ - 1); }
  }
}
__device__ __forceinline__ void epi_end(const CUtensorMap* mR, uint32_t stg, int col, int row, const Ctx& c) {
  fence_proxy_async();
  named_bar_sync(1 + c.cw, 128);
  if (c.wtid == 0) { tstore(mR, stg, col, row); tstore(mR, stg + 8192, col + 64, row); tma_store_commit(); }
}

// mX: x [M][KD] box {64, 64}; mB: W1 [H][KD] box {64, 128}; mR: r [M][H] box {64, 64}.  H % 256 == 0 (pairs of N tiles).
// VAR bit 0: skip the LayerNorm (timing probe only), bit 1: one slab of MMAs in flight (wait<1>), bit 2: no L2 prefetch of the next
// block's x.  mXn: xn [M][KD] box {64, 64} (SAVE: the normalised resident tile is TMA-stored from shared memory, asynchronously).
template <bool SAVE, int VAR>
__global__ void __launch_bounds__(384, 1)
lnr_kernel(const __grid_constant__ CUtensorMap mX, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mR,
           const __grid_constant__ CUtensorMap mXn, const float* __restrict__ gamma, const float* __restrict__ beta, const float* __restrict__ b1,
           const float* __restrict__ rowmask, float* __restrict__ rstd, float* __restrict__ c1, int M, int H, float eps) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* a_full = empty + NSTAGE;                        // the block's raw x has landed
  uint64_t* a_free = a_full + 1;                            // [NQ]: both warpgroups' last-tile MMAs on slab q have retired
  const int NT = H / TBN, MB = (M + TBM - 1) / TBM;
  const int rot = (VAR & 8) ? (int)(blockIdx.x % NT) : 0;  // bit 3: each CTA walks the N tiles from its own start (spreads the W1 reads)
  auto col = [&](int n) { int k = n + rot; return (k >= NT ? k - NT : k) * TBN; };
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    mbar_init(a_full, 1);
    for (int q = 0; q < NQ; ++q) mbar_init(a_free + q, 2);
    fence_barrier_init();
  }
  __syncthreads();
  tr90::pdl_trigger();
  tr90::pdl_wait();
  if (wg == 0) {                                          // ------------------------------------------------ producer
    setmaxnreg_dec<40>();
    if (tid != 0) return;
    uint32_t it = 0, bl = 0;
    for (int mb = blockIdx.x; mb < MB; mb += gridDim.x, ++bl) {
      mbar_arrive_expect_tx(a_full, F_AB);
      for (int q = 0; q < NQ; ++q) {
        if (bl > 0) mbar_wait(a_free + q, (bl - 1) & 1u);
        for (int h = 0; h < 2; ++h) tma_load_2d(sm + F_A + q * 16384 + h * 8192, &mX, a_full, 64 * q, mb * TBM + 64 * h);
      }
      if (!(VAR & 4) && mb + (int)gridDim.x < MB) {         // the next block's x towards L2 now, so its load later is an L2 hit
        const int nm = (mb + (int)gridDim.x) * TBM;
        for (int q = 0; q < NQ; ++q)
          for (int h = 0; h < 2; ++h)
            asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"(&mX), "r"(64 * q), "r"(nm + 64 * h) : "memory");
      }
      for (int n = 0; n < NT; ++n)
        for (int kb = 0; kb < NQ; ++kb, ++it) {
          const int s = (int)(it % NSTAGE);
          if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
          mbar_arrive_expect_tx(full + s, F_BS);
          tma_load_2d(sm + F_B + s * F_BS, &mB, full + s, kb * 64, col(n));
        }
    }
    return;
  }
  setmaxnreg_inc<232>();                                  // ------------------------------------------------ consumers
  const int cw = wg - 1;
  Ctx c{su, full, empty, a_free, cw, wtid, warp, lane, 0u, b1, 0.f, 0.f};
  uint32_t bl = 0, stc = 0;
  // VAR bit 4 (timing probe, SAVE = false only): globaltimer stamps of warpgroup 0 into rstd as [grid][16 blocks][10] (u64)
  auto TR = [&](int e) {
    if constexpr ((VAR & 16) != 0 && !SAVE) {
      if (cw == 0 && wtid == 0 && bl < 16) {
        uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        reinterpret_cast<uint64_t*>(rstd)[((size_t)blockIdx.x * 16 + bl) * 10 + (e + 1)] = t;
      }
    }
  };
  for (int mb = blockIdx.x; mb < MB; mb += gridDim.x, ++bl) {
    const int m0 = mb * TBM;
    {
      const int r0 = m0 + 64 * cw + 16 * warp + (lane >> 2);
      c.mlo = r0 < M ? rowmask[r0] : 0.f;
      c.mhi = r0 + 8 < M ? rowmask[r0 + 8] : 0.f;
    }
    TR(-1);
    mbar_wait(a_full, bl & 1u);
    TR(0);
    // ---------------------------------------------------------------- LayerNorm of this warpgroup's 64 rows, in place
    // lane owns the 16-byte granules lane, lane + 32 of a row (KD / 8 = 48 granules); warp w rows 16 w .. 16 w + 15, RU rows at a time.
    // Explicit _rn arithmetic: the result does not depend on how the compiler contracts each instantiation (SAVE / not).
    constexpr int G = KD / 8, GPL = (G + 31) / 32, RU = 8;
#pragma unroll 1
    for (int rr = 0; rr < ((VAR & 1) ? 0 : 16); rr += RU) {
      uint4 v[RU][GPL]; float s4[RU];
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        const int r = 64 * cw + 16 * warp + rr + u;
        float s = 0.f;
#pragma unroll
        for (int m = 0; m < GPL; ++m) {
          const int g = lane + 32 * m;
          if (g < G) {
            v[u][m] = lds128(su + F_A + (g >> 3) * 16384 + swz((uint32_t)r, (uint32_t)((g & 7) * 16)));
            s = __fadd_rn(s, __fadd_rn(__fadd_rn(__fadd_rn(bf16lo(v[u][m].x), bf16hi(v[u][m].x)), __fadd_rn(bf16lo(v[u][m].y), bf16hi(v[u][m].y))),
                                       __fadd_rn(__fadd_rn(bf16lo(v[u][m].z), bf16hi(v[u][m].z)), __fadd_rn(bf16lo(v[u][m].w), bf16hi(v[u][m].w)))));
          }
        }
        s4[u] = s;
      }
#pragma unroll
      for (int k = 16; k; k >>= 1) {
#pragma unroll
        for (int u = 0; u < RU; ++u) s4[u] = __fadd_rn(s4[u], __shfl_xor_sync(0xffffffffu, s4[u], k));
      }
      float mean4[RU];
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        mean4[u] = __fmul_rn(s4[u], 1.f / KD);
        float a = 0.f;
#pragma unroll
        for (int m = 0; m < GPL; ++m) {
          if (lane + 32 * m < G) {
            const uint32_t w4[4] = {v[u][m].x, v[u][m].y, v[u][m].z, v[u][m].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              float d = __fsub_rn(bf16lo(w4[e]), mean4[u]); a = __fmaf_rn(d, d, a);
              d = __fsub_rn(bf16hi(w4[e]), mean4[u]); a = __fmaf_rn(d, d, a);
            }
          }
        }
        s4[u] = a;
      }
#pragma unroll
      for (int k = 16; k; k >>= 1) {
#pragma unroll
        for (int u = 0; u < RU; ++u) s4[u] = __fadd_rn(s4[u], __shfl_xor_sync(0xffffffffu, s4[u], k));
      }
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        const int r = 64 * cw + 16 * warp + rr + u;
        const float mean = mean4[u], rs = rsqrtf(__fmaf_rn(s4[u], 1.f / KD, eps));
#pragma unroll
        for (int m = 0; m < GPL; ++m) {
          const int g = lane + 32 * m;
          if (g < G) {
            const float4 ga = __ldg(reinterpret_cast<const float4*>(gamma + 8 * g)), gb = __ldg(reinterpret_cast<const float4*>(gamma + 8 * g + 4));
            const float4 ba = __ldg(reinterpret_cast<const float4*>(beta + 8 * g)), bb = __ldg(reinterpret_cast<const float4*>(beta + 8 * g + 4));
            const float gg[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w}, bt[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
            const uint32_t w4[4] = {v[u][m].x, v[u][m].y, v[u][m].z, v[u][m].w};
            uint4 o; uint32_t* op = &o.x;
#pragma unroll
            for (int e = 0; e < 4; ++e)
              op[e] = pack_bf16(__fmaf_rn(__fmul_rn(__fsub_rn(bf16lo(w4[e]), mean), rs), gg[2 * e], bt[2 * e]),
                                __fmaf_rn(__fmul_rn(__fsub_rn(bf16hi(w4[e]), mean), rs), gg[2 * e + 1], bt[2 * e + 1]));
            const uint32_t ad = su + F_A + (g >> 3) * 16384 + swz((uint32_t)r, (uint32_t)((g & 7) * 16));
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(ad), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
          }
        }
        if (SAVE && lane == 0 && m0 + r < M) { rstd[m0 + r] = rs; c1[m0 + r] = __fmul_rn(mean, rs); }
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    TR(1);
    if (SAVE && wtid == 0) {                                // xn of this warpgroup's 64 rows: bulk stores straight from the resident tile
      for (int q = 0; q < NQ; ++q) tstore(&mXn, su + F_A + q * 16384 + cw * 8192, 64 * q, m0 + 64 * cw);
      tma_store_commit();
    }
    // ---------------------------------------------------------------- every N tile of the block against the resident xn
    float AX[64], AY[64];
    mainloop<false, (VAR & 2) != 0>(AX, AY, 0u, 0, NT == 1, c);             // tile 0 -> X
    TR(2);
    for (int n = 0; n < NT; n += 2) {                       // NT even
      const uint32_t sx = su + F_STG + (cw * NSTG + (int)(stc % NSTG)) * F_STGW;
      mainloop<true, (VAR & 2) != 0>(AY, AX, sx, col(n), n + 1 == NT - 1, c);   // tile n + 1 -> Y, epilogue of tile n (X) under it
      epi_end(&mR, sx, col(n), m0 + 64 * cw, c); ++stc;
      TR(3 + n);
      const uint32_t sy = su + F_STG + (cw * NSTG + (int)(stc % NSTG)) * F_STGW;
      if (n + 2 < NT) mainloop<true, (VAR & 2) != 0>(AX, AY, sy, col(n + 1), n + 2 == NT - 1, c);
      else { epi_begin(c); epi_all(AY, sy, col(n + 1), c); }
      epi_end(&mR, sy, col(n + 1), m0 + 64 * cw, c); ++stc;
      TR(4 + n);
    }
  }
  if (wtid == 0) tma_store_wait_all();
}

}  // namespace lnr90
