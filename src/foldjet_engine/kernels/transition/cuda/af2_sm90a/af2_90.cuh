// af2_90.cuh -- AlphaFold 2 / AlphaFold-Multimer pair transition on sm_90a, bf16:
//
//     h = relu(LN(x) W1^T + b1)            [M, HID]
//     y = h W2^T + b2 + x                  [M, D]
//
// which is NOT the engine's SwiGLU Transition: one expand projection, a plain ReLU, and a bias on each linear layer.
//
//   forward    tr90::ln_fwd         x -> xn (bf16), rstd, c1              (warp per row; shared with the generic Transition)
//              af2<A_RELU>          h = relu(xn W1^T + b1)                 B = W1 [HID][D] as an nn.Linear weight
//              af2<A_RES>           y = h W2^T + b2 + x                    B = W2 [D][HID], residual tile staged by TMA
//   backward   af2<A_GATE>          dpre = (dy W2) * (h > 0)               B = W2 read as stored (MN-major), h staged by TMA
//              af2<A_DXN>           dxn = dpre W1                          B = W1 read as stored (MN-major)
//              tr90::ln_bwd         dxn, x, stats -> dx (+ dy residual), per-CTA dgamma / dbeta partials
//              (dW1 = dpre^T xn, dW2 = dy^T h are cuBLAS GEMMs and db1 / db2 column sums, both issued by the caller)
//
// The ReLU mask is read back off the saved h: h = 0 exactly wherever the pre-activation was <= 0 and keeps its sign otherwise, so no
// separate mask is saved and the expand's output is the only [M, HID] tensor the step writes.
//
// GEMM structure, as tr90's: persistent grid, one producer warpgroup (TMA, 128B-swizzled K-major slabs through an NSTAGE mbarrier ring)
// and two consumer warpgroups of 64 rows each (wgmma SS).  Outputs are bf16, staged through shared memory and stored by TMA.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tr90.cuh"

namespace tr90 {
namespace af2 {

//: A_RELU / A_DXN write the accumulator (the first with bias + ReLU); A_RES and A_GATE combine it with a second [M, N] input tile
//: (the residual x, the saved h) that TMA stages into the same buffer the output is stored from.
enum AMode { A_RELU = 0, A_RES = 1, A_GATE = 2, A_DXN = 3 };

template <int BN, int MODE>
struct Af2Cfg {
  static constexpr bool SECOND = MODE == A_RES || MODE == A_GATE;   // a second input tile, staged by TMA into the output buffer
  static constexpr int NW = BN;                                     // output columns per tile
  static constexpr int STG = 64 * NW * 2;                           // staging bytes per consumer warpgroup (bf16 output)
  static constexpr int A_BYTES = BM * 128, B_BYTES = BN * 128, STAGE = A_BYTES + B_BYTES;
  static constexpr int NS0 = (SMEM_LIMIT - 1024 - 2 * STG - 256) / STAGE;
  static constexpr int NSTAGE = NS0 > 6 ? 6 : NS0;
  static constexpr int F_STG = NSTAGE * STAGE, F_BAR = F_STG + 2 * STG;
  static constexpr int SMEM = F_BAR + (2 * NSTAGE + 2) * 8 + 64;
  static_assert(SMEM <= 231424, "shared memory budget");
  static_assert(NSTAGE >= 2, "the operand ring needs two stages");
};

// out = A B^T (+ epilogue).  A [M][K] row-major; B [N][K] (nn.Linear layout, BT = false) or [K][N] (the weight read as stored, an
// MN-major wgmma operand, BT = true -- no transposed copy).  BIAS is fp32 [N] (A_RELU / A_RES only).
template <int BN, int MODE, bool BT>
__global__ void __launch_bounds__(384, 1)
af2_gemm_kernel(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB,
                const __grid_constant__ CUtensorMap mX, const __grid_constant__ CUtensorMap mO, int M, int N, int K,
                const float* __restrict__ BIAS) {
  using T = __nv_bfloat16;
  using C = Af2Cfg<BN, MODE>;
  constexpr int BK = Tt<T>::BK, NSTAGE = C::NSTAGE, NACC = BN / 2, NW = C::NW;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* xfull = empty + NSTAGE;
  const int NT = N / NW, mtiles = (M + BM - 1) / BM, KB = K / BK;
  const int first = (int)blockIdx.x, step = (int)gridDim.x, last = mtiles * NT;   // tile range of this CTA: strided (round robin)
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    mbar_init(xfull, 1); mbar_init(xfull + 1, 1);
    fence_barrier_init();
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();                                                        // everything below reads the predecessor's output
  if (wg == 0) {                                                     // ---------------------------------------- producer
    setmaxnreg_dec<40>();
    if (tid != 0) return;
    uint32_t it = 0;
    for (int t = first; t < last; t += step) {
      const int m0 = (t / NT) * BM, n0 = (t % NT) * NW;
      for (int kb = 0; kb < KB; ++kb, ++it) {
        const int s = (int)(it % NSTAGE);
        if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
        uint8_t* st = sm + s * C::STAGE;
        mbar_arrive_expect_tx(full + s, C::STAGE);
        tma_load_2d(st, &mA, full + s, kb * BK, m0);
        if (BT) {
          for (int q = 0; q < BN / 64; ++q) tma_load_2d(st + C::A_BYTES + q * 8192, &mB, full + s, n0 + 64 * q, kb * BK);
        } else {
          tma_load_2d(st + C::A_BYTES, &mB, full + s, kb * BK, n0);
        }
      }
    }
    return;
  }
  setmaxnreg_inc<232>();                                             // ---------------------------------------- consumers
  const int cw = wg - 1;
  const uint32_t stg = su + C::F_STG + cw * C::STG;
  uint32_t it = 0, tl = 0;
  for (int t = first; t < last; t += step, ++tl) {
    const int m0 = (t / NT) * BM, n0 = (t % NT) * NW;
    if (C::SECOND && wtid == 0) {                                    // the residual / saved-h tile -> staging, during the mainloop
      if (tl > 0) tma_store_wait_read<0>();
      mbar_arrive_expect_tx(xfull + cw, C::STG);
      for (int q = 0; q < NW / 64; ++q)
        tma_load_2d(sm + C::F_STG + cw * C::STG + q * 8192, &mX, xfull + cw, n0 + 64 * q, m0 + 64 * cw);
    }
    float acc[NACC];
#pragma unroll
    for (int e = 0; e < NACC; ++e) acc[e] = 0.f;
    int prev = -1;
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = (int)(it % NSTAGE);
      mbar_wait(full + s, (it / NSTAGE) & 1u);
      const uint32_t a0 = su + s * C::STAGE + cw * 8192, b0 = su + s * C::STAGE + C::A_BYTES;
      fence_regs(acc); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        if (BT) mmaT<BN>(acc, dsc(a0 + ks * 32), smem_desc(b0 + ks * 2048, 8192, 1024, 1));   // MN-major B: LBO = 64-column
                                                                                              // chunk, SBO = 8 K rows
        else mma<T, BN>(acc, dsc(a0 + ks * 32), dsc(b0 + ks * 32));
      }
      wgmma_commit();
      if (prev >= 0) {
        wgmma_wait<1>(); fence_regs(acc);
        if (wtid == 0) mbar_arrive(empty + prev);
      }
      prev = s;
    }
    wgmma_wait<0>(); fence_regs(acc);
    if (wtid == 0) mbar_arrive(empty + prev);
    // ------------------------------------------------------------------------------------------------ epilogue
    const int rl = 16 * warp + (lane >> 2), c0 = 2 * (lane & 3);
    if (C::SECOND) {
      mbar_wait(xfull + cw, tl & 1u);
#pragma unroll
      for (int g = 0; g < BN / 8; ++g)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint32_t ad = stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63);
          const uint32_t xr = lds32_(ad);
          const float v0 = acc[4 * g + 2 * hf], v1 = acc[4 * g + 2 * hf + 1];
          if (MODE == A_RES) {                                       // y = acc + b2 + x, one rounding
            const float2 b2 = *reinterpret_cast<const float2*>(BIAS + n0 + 8 * g + c0);
            sts32(ad, pack_bf16(bf16lo(xr) + b2.x + v0, bf16hi(xr) + b2.y + v1));
          } else {                                                   // A_GATE: dpre = dh where the pre-activation was positive
            sts32(ad, pack_bf16(bf16lo(xr) > 0.f ? v0 : 0.f, bf16hi(xr) > 0.f ? v1 : 0.f));
          }
        }
    } else {
      if (wtid == 0 && tl > 0) tma_store_wait_read<0>();
      named_bar_sync(1 + cw, 128);
#pragma unroll
      for (int g = 0; g < BN / 8; ++g)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float v0 = acc[4 * g + 2 * hf], v1 = acc[4 * g + 2 * hf + 1];
          if (MODE == A_RELU) {
            const float2 b1 = *reinterpret_cast<const float2*>(BIAS + n0 + 8 * g + c0);
            v0 = fmaxf(v0 + b1.x, 0.f); v1 = fmaxf(v1 + b1.y, 0.f);
          }
          sts32(stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63), pack_bf16(v0, v1));
        }
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (wtid == 0) {
      for (int q = 0; q < NW / 64; ++q) tma_store_2d(&mO, stg + q * 8192, n0 + 64 * q, m0 + 64 * cw);
      tma_store_commit();
    }
  }
  if (wtid == 0) tma_store_wait_all();
}

// Column sums of a bf16 [M][N] tensor, per-CTA partials [G][N] (fixed order inside a CTA: a replay is bit-identical).  One warp per
// 32 columns; `reduce_cols_kernel` (tr90) sums the partials.  db1 = colsum(dpre), db2 = colsum(dy).
__global__ void __launch_bounds__(256)
colsum_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ part, int M, int N) {
  pdl_trigger();
  const int c = blockIdx.y * 32 + (threadIdx.x & 31), grp = threadIdx.x >> 5;        // 8 row groups x 32 columns
  float s = 0.f;
  if (c < N) {
    for (int r = blockIdx.x * 8 + grp; r < M; r += gridDim.x * 8) s += Tt<__nv_bfloat16>::to_f(src[(size_t)r * N + c]);
  }
  __shared__ float red[8][32];
  red[grp][threadIdx.x & 31] = s;
  __syncthreads();
  if (grp == 0 && c < N) {
    float o = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) o += red[w][threadIdx.x & 31];
    part[(size_t)blockIdx.x * N + c] = o;
  }
}

// Sums the `colsum_kernel` partials [G][N] in a fixed order -> out [N].
__global__ void __launch_bounds__(256)
colsum_reduce_kernel(const float* __restrict__ part, float* __restrict__ out, int G, int N) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= N) return;
  float s = 0.f;
  for (int r = 0; r < G; ++r) s += part[(size_t)r * N + c];
  out[c] = s;
}

}  // namespace af2
}  // namespace tr90
