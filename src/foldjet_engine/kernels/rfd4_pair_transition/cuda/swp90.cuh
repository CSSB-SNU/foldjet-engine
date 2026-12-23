// swp90.cuh -- the PairTransition's second-GEMM-shaped kernels with a software-pipelined epilogue (sm_90a):
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic-derived sm_90a Transition kernels and tmn_ptx.cuh (modified); see licenses/THIRD_PARTY_NOTICES.md.
//   RES     out  = m * (x + A B^T + bias)          A = r [M][HID], B = W2 [D][HID], x [M][D] (the residual), m fp32 [M]
//   DRELU   dpre = (A B^T) * (r > 0)               A = dy [M][D], B = W2^T [HID][D], r [M][HID]; + per-CTA column sums (db1)
// The pt90 GEMM (the generic tr90 skeleton) runs a tile's epilogue after its mainloop on the same two consumer warpgroups, which leaves
// the tensor cores idle for the epilogue -- a quarter to a third of a tile at K = 384 / 768.  Here, as in the wide Transition's
// ln_swiglu_gemm (SWP), each consumer warpgroup holds two accumulator sets and runs tile j's epilogue a quarter at a time between the
// slabs of tile j + 1's mainloop.  The X tile of the epilogue (x, or r) is TMA-loaded into one of two staging buffers per warpgroup and
// the output is written over it in place (ldmatrix / stmatrix in the fragment layout, as squeeze_gemm), then TMA-stored.  Buffer reuse:
// tile J's mainloop releases buffer J & 1 (stored at the end of mainloop J - 1) once that store has read it; the producer issues X(J)
// after tile J's slabs, so it lands during mainloop J, before tile J's epilogue (under mainloop J + 1).
#pragma once

namespace swp90 {
using namespace tmn;

enum { RES = 0, DRELU = 1, RELU = 2 };   // RELU: r = m * relu(A B^T + bias), no X tile (A = xn, B = W1)
constexpr int BM = 128, BN = 128, A_BYTES = BM * 128, B_BYTES = BN * 128, STAGE = A_BYTES + B_BYTES, STGW = 64 * BN * 2;
constexpr int NSTAGE = (231424 - 1024 - 4 * STGW - 256) / STAGE;
constexpr int F_STG = NSTAGE * STAGE, F_BAR = F_STG + 4 * STGW, SMEM_BYTES = F_BAR + 256;
static_assert(NSTAGE >= 3 && SMEM_BYTES <= 231424, "shared memory budget");

__device__ __forceinline__ uint32_t swz(uint32_t row, uint32_t col_byte) {
  return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u));
}
__device__ __forceinline__ void tstore(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}

template <int MODE> struct Ctx {
  uint32_t su; uint64_t* full; uint64_t* empty; uint64_t* xfull; uint64_t* xfree; int cw, wtid, warp, lane, M, NT; uint32_t it;
  const float* bias; const float* rowmask;
  float csum[MODE == DRELU ? BN / 4 : 1];
};

// epilogue quarter GP (0..3) of tile (m0, n0) over its staged X tile (in place): column pairs 2 GP, 2 GP + 1 (one ldmatrix /
// stmatrix x4 each; pair p = column groups 2 p, 2 p + 1)
template <int MODE, int GP>
__device__ __forceinline__ void epi_chunk(const float (&acc)[64], uint32_t stg, int m0, int n0, float mlo, float mhi, Ctx<MODE>& c) {
  const int mi = c.lane >> 3, mrow = 16 * c.warp + 8 * (mi & 1) + (c.lane & 7), c0 = 2 * (c.lane & 3);
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
    const int p = 2 * GP + pp, col = 8 * (2 * p + (mi >> 1));
    const uint32_t ad = stg + (col >> 6) * 8192 + swz((uint32_t)mrow, (uint32_t)((col & 63) * 2));
    uint32_t xr[4], o[4];
    if constexpr (MODE != RELU) ldsm_x4(xr, ad);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int g = 2 * p + (q >> 1), rb = q & 1, ia = 4 * g + 2 * rb;
      if constexpr (MODE == RES) {
        const float2 b = __ldg(reinterpret_cast<const float2*>(c.bias + n0 + 8 * g + c0));
        const float mr = rb ? mhi : mlo;
        o[q] = pack_bf16(mr * (bf16lo(xr[q]) + acc[ia] + b.x), mr * (bf16hi(xr[q]) + acc[ia + 1] + b.y));
      } else if constexpr (MODE == RELU) {
        const float2 b = __ldg(reinterpret_cast<const float2*>(c.bias + n0 + 8 * g + c0));
        const float mr = rb ? mhi : mlo;
        o[q] = pack_bf16(fmaxf(acc[ia] + b.x, 0.f) * mr, fmaxf(acc[ia + 1] + b.y, 0.f) * mr);
      } else {
        const float v0 = bf16lo(xr[q]) > 0.f ? acc[ia] : 0.f, v1 = bf16hi(xr[q]) > 0.f ? acc[ia + 1] : 0.f;
        c.csum[2 * g] += v0; c.csum[2 * g + 1] += v1;
        const float sr = rb ? mhi : mlo;                     // DRELU row scale (rstd; 1 without one: bitwise the plain dpre)
        o[q] = pack_bf16(v0 * sr, v1 * sr);
      }
    }
    stsm_x4(ad, o[0], o[1], o[2], o[3]);
  }
}

template <int MODE>
__device__ __forceinline__ void epi_wait(uint32_t j, Ctx<MODE>& c) {
  if constexpr (MODE == RELU) {                             // the store that used buffer j & 1 two tiles ago has read it
    if (c.wtid == 0) tma_store_wait_read<1>();
    named_bar_sync(1 + c.cw, 128);
  } else {
    mbar_wait(c.xfull + c.cw * 2 + (j & 1), (j >> 1) & 1u);
  }
}
template <int MODE, int KB, bool EPI>
__device__ __forceinline__ void mainloop(float (&A)[64], const float (&P)[64], uint32_t pstg, int pm0, int pn0, float mlo, float mhi,
                                         bool release, uint32_t rel_buf, uint32_t pj, Ctx<MODE>& c) {
#pragma unroll
  for (int e = 0; e < 64; ++e) A[e] = 0.f;
  int prev = -1;
#pragma unroll
  for (int kb = 0; kb < KB; ++kb, ++c.it) {
    const int s = (int)(c.it % NSTAGE);
    mbar_wait(c.full + s, (c.it / NSTAGE) & 1u);
    const uint32_t a0 = c.su + s * STAGE + c.cw * 8192, b0 = c.su + s * STAGE + A_BYTES;
    fence_regs(A); wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) tr90::mma<__nv_bfloat16, 128>(A, smem_desc(a0 + ks * 32, 16, 1024, 1), smem_desc(b0 + ks * 32, 16, 1024, 1));
    wgmma_commit();
    if constexpr (EPI) {
      if (kb == 0) { epi_wait<MODE>(pj, c); epi_chunk<MODE, 0>(P, pstg, pm0, pn0, mlo, mhi, c); }
      if (kb == KB / 4) epi_chunk<MODE, 1>(P, pstg, pm0, pn0, mlo, mhi, c);
      if (kb == KB / 2) epi_chunk<MODE, 2>(P, pstg, pm0, pn0, mlo, mhi, c);
      if (kb == 3 * KB / 4) epi_chunk<MODE, 3>(P, pstg, pm0, pn0, mlo, mhi, c);
    }
    if (MODE != RELU && kb == 1 && release && c.wtid == 0) {                 // the store issued at the end of the previous mainloop has read its buffer
      tma_store_wait_read<0>();
      mbar_arrive(c.xfree + c.cw * 2 + rel_buf);
    }
    if (prev >= 0) {
      wgmma_wait<1>(); fence_regs(A);
      if (c.wtid == 0) mbar_arrive(c.empty + prev);
    }
    prev = s;
  }
  wgmma_wait<0>(); fence_regs(A);
  if (c.wtid == 0) mbar_arrive(c.empty + prev);
}

template <int MODE>
__device__ __forceinline__ void epi_store(const CUtensorMap* mO, uint32_t stg, int m0, int n0, Ctx<MODE>& c) {
  fence_proxy_async();
  named_bar_sync(1 + c.cw, 128);
  if (c.wtid == 0) { tstore(mO, stg, n0, m0 + 64 * c.cw); tstore(mO, stg + 8192, n0 + 64, m0 + 64 * c.cw); tma_store_commit(); }
}
template <int MODE>
__device__ __forceinline__ void row_mask(int m0, Ctx<MODE>& c, float& mlo, float& mhi) {
  if constexpr (MODE != DRELU) {
    const int r = m0 + 64 * c.cw + 16 * c.warp + (c.lane >> 2);
    mlo = r < c.M ? c.rowmask[r] : 0.f;
    mhi = r + 8 < c.M ? c.rowmask[r + 8] : 0.f;
  } else if (c.rowmask != nullptr) {                        // DRELU: the row scale (rstd): dps = rstd * dpre
    const int r = m0 + 64 * c.cw + 16 * c.warp + (c.lane >> 2);
    mlo = r < c.M ? c.rowmask[r] : 0.f;
    mhi = r + 8 < c.M ? c.rowmask[r + 8] : 0.f;
  } else { mlo = mhi = 1.f; }
}

// mA: A [M][K] box {64, 128}; mB: B [N][K] box {64, 128}; mX / mO: [M][N] box {64, 64}.  K = 64 KB, N % 128 == 0.
// DRELU: the grid keeps one N tile per CTA (gridDim % NT == 0, or one tile per CTA); colpart [gridDim][BN].
template <int MODE, int KB>
__global__ void __launch_bounds__(384, 1)
swp_kernel(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mX,
           const __grid_constant__ CUtensorMap mO, int M, int N, const float* __restrict__ bias, const float* __restrict__ rowmask,
           float* __restrict__ colpart, const int* __restrict__ live, const int* __restrict__ dead, uint8_t* __restrict__ zt, int zrow) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* xfull = empty + NSTAGE;                         // [cw * 2 + buffer]
  uint64_t* xfree = xfull + 4;
  const int NT = N / BN, mtiles = (M + BM - 1) / BM;
  const int first = (int)blockIdx.x, step = (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    for (int i = 0; i < 4; ++i) { mbar_init(xfull + i, 1); mbar_init(xfree + i, 1); }
    fence_barrier_init();
  }
  __syncthreads();
  tr90::pdl_trigger();
  tr90::pdl_wait();
  const int last = (live ? __ldg(live) : mtiles) * NT;       // the live 128-row blocks only (masked tiles skipped)
  if (wg == 0) {                                            // ------------------------------------------------ producer
    setmaxnreg_dec<40>();
    if (tid != 0) {                                         // idle producer warp 1: zero the skipped blocks of the output
      if (dead != nullptr && warp == 1) zero_dead_rows(dead, M, zt, zrow, sm + SMEM_BYTES, lane);
      return;
    }
    uint32_t it = 0, tl = 0;
    for (int t = first; t < last; t += step, ++tl) {
      const int m0 = pblk(live, t / NT) * BM, n0 = (t % NT) * BN;
      for (int kb = 0; kb < KB; ++kb, ++it) {
        const int s = (int)(it % NSTAGE);
        if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
        uint8_t* st = sm + s * STAGE;
        mbar_arrive_expect_tx(full + s, STAGE);
        tma_load_2d(st, &mA, full + s, kb * 64, m0);
        tma_load_2d(st + A_BYTES, &mB, full + s, kb * 64, n0);
      }
      for (int cc = 0; cc < (MODE == RELU ? 0 : 2); ++cc) {  // X(tile tl) -> buffer tl & 1 of each consumer warpgroup
        const int idx = cc * 2 + (int)(tl & 1);
        if (tl >= 2) mbar_wait(xfree + idx, ((tl >> 1) - 1) & 1u);
        uint8_t* xs = sm + F_STG + idx * STGW;
        mbar_arrive_expect_tx(xfull + idx, STGW);
        tma_load_2d(xs, &mX, xfull + idx, n0, m0 + 64 * cc);
        tma_load_2d(xs + 8192, &mX, xfull + idx, n0 + 64, m0 + 64 * cc);
      }
    }
    return;
  }
  setmaxnreg_inc<232>();                                    // ------------------------------------------------ consumers
  const int cw = wg - 1;
  Ctx<MODE> c;
  c.su = su; c.full = full; c.empty = empty; c.xfull = xfull; c.xfree = xfree; c.cw = cw; c.wtid = wtid; c.warp = warp; c.lane = lane;
  c.M = M; c.NT = NT; c.it = 0; c.bias = bias; c.rowmask = rowmask;
#pragma unroll
  for (int e = 0; e < (MODE == DRELU ? BN / 4 : 1); ++e) c.csum[e] = 0.f;
  auto buf = [&](uint32_t j) { return su + F_STG + (cw * 2 + (j & 1)) * STGW; };
  float AX[64], AY[64];
  int t = first;
  uint32_t j = 0;
  if (t < last) {
    float mlo, mhi, nlo = 0.f, nhi = 0.f;                   // row values of the tile whose epilogue is next, loaded a mainloop ahead
    row_mask(pblk(live, t / NT) * BM, c, mlo, mhi);
    mainloop<MODE, KB, false>(AX, AY, 0u, 0, 0, 1.f, 1.f, false, 0u, 0u, c);
    while (true) {
      int m0 = pblk(live, t / NT) * BM, n0 = (t % NT) * BN;
      int t2 = t + step;
      if (t2 < last) {
        row_mask(pblk(live, t2 / NT) * BM, c, nlo, nhi);
        mainloop<MODE, KB, true>(AY, AX, buf(j), m0, n0, mlo, mhi, j + 1 >= 2, (j + 1) & 1, j, c);    // tile j + 1 -> Y, epilogue j (X)
        epi_store(&mO, buf(j), m0, n0, c);
      } else {
        epi_wait(j, c);
        epi_chunk<MODE, 0>(AX, buf(j), m0, n0, mlo, mhi, c); epi_chunk<MODE, 1>(AX, buf(j), m0, n0, mlo, mhi, c);
        epi_chunk<MODE, 2>(AX, buf(j), m0, n0, mlo, mhi, c); epi_chunk<MODE, 3>(AX, buf(j), m0, n0, mlo, mhi, c);
        epi_store(&mO, buf(j), m0, n0, c);
        break;
      }
      t = t2; ++j; mlo = nlo; mhi = nhi;
      m0 = pblk(live, t / NT) * BM; n0 = (t % NT) * BN;
      t2 = t + step;
      if (t2 < last) {
        row_mask(pblk(live, t2 / NT) * BM, c, nlo, nhi);
        mainloop<MODE, KB, true>(AX, AY, buf(j), m0, n0, mlo, mhi, j + 1 >= 2, (j + 1) & 1, j, c);    // tile j + 1 -> X, epilogue j (Y)
        epi_store(&mO, buf(j), m0, n0, c);
      } else {
        epi_wait(j, c);
        epi_chunk<MODE, 0>(AY, buf(j), m0, n0, mlo, mhi, c); epi_chunk<MODE, 1>(AY, buf(j), m0, n0, mlo, mhi, c);
        epi_chunk<MODE, 2>(AY, buf(j), m0, n0, mlo, mhi, c); epi_chunk<MODE, 3>(AY, buf(j), m0, n0, mlo, mhi, c);
        epi_store(&mO, buf(j), m0, n0, c);
        break;
      }
      t = t2; ++j; mlo = nlo; mhi = nhi;
    }
  }
  if constexpr (MODE == DRELU) {                            // db1 partial of this CTA ([BN] columns of its fixed N tile)
    const int c0 = 2 * (lane & 3);
#pragma unroll
    for (int e = 0; e < BN / 4; ++e) {
      float v = c.csum[e];
      v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 16);
      c.csum[e] = v;
    }
    float* red = reinterpret_cast<float*>(sm);              // pipeline stage 0: free once both consumer warpgroups are past their mainloops
    named_bar_sync(3, 256);
    if (lane < 4) {
#pragma unroll
      for (int g = 0; g < BN / 8; ++g) {
        red[(cw * 4 + warp) * BN + 8 * g + c0] = c.csum[2 * g];
        red[(cw * 4 + warp) * BN + 8 * g + c0 + 1] = c.csum[2 * g + 1];
      }
    }
    named_bar_sync(3, 256);
    for (int ct = cw * 128 + wtid; ct < BN; ct += 256) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += red[w * BN + ct];
      colpart[(size_t)blockIdx.x * BN + ct] = s;
    }
  }
  if (wtid == 0) tma_store_wait_all();
}

}  // namespace swp90
