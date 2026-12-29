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
//                                   db1 = colsum(dpre) in the same epilogue, as per-CTA partials (COLSUM)
//              af2<A_DXN>           dxn = dpre W1                          B = W1 read as stored (MN-major)
//              tr90::ln_bwd         dxn, x, stats -> dx (+ dy residual), per-CTA dgamma / dbeta partials
//              (dW1 = dpre^T xn, dW2 = dy^T h are cuBLAS GEMMs and db2 = colsum(dy) a column sum, issued by the caller)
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

//: A_RELU / A_BIAS / A_DXN write the accumulator (the first two with a bias, A_RELU also with the ReLU); A_RES and A_GATE combine it
//: with a second [M, N] input tile (the residual x, the saved h) that TMA stages into the same buffer the output is stored from.
//:
//: A_BIAS is A_RES without the residual: y = acc + b2, the transition's UPDATE on its own.  The pair stream of an AlphaFold 2 trunk is
//: a residual stream, so writing x + update back as bf16 resolves the update only to ulp(|x|); a caller that keeps the stream in fp32
//: and adds there wants the update, rounded once to its own magnitude.  Same epilogue, same single rounding, no residual tile -- so
//: the mode does not stage one either, and A_RES itself is untouched.
enum AMode { A_RELU = 0, A_RES = 1, A_GATE = 2, A_DXN = 3, A_BIAS = 4 };

template <int BN, int MODE, bool COLSUM = false>
struct Af2Cfg {
  static constexpr bool SECOND = MODE == A_RES || MODE == A_GATE;   // a second input tile, staged by TMA into the output buffer
  static constexpr int NW = BN;                                     // output columns per tile
  static constexpr int STG = 64 * NW * 2;                           // staging bytes per consumer warpgroup (bf16 output)
  //: COLSUM (A_GATE): the epilogue also sums its tile's columns.  [4 warps][NW] fp32 per consumer warpgroup is the scratch the four
  //: warps' partials meet in; it comes out of the operand ring's budget, so at BN 128 the ring loses one of its six stages.
  static constexpr int CSB = COLSUM ? 4 * NW * 4 : 0;
  static constexpr int A_BYTES = BM * 128, B_BYTES = BN * 128, STAGE = A_BYTES + B_BYTES;
  static constexpr int NS0 = (SMEM_LIMIT - 1024 - 2 * STG - 2 * CSB - 256) / STAGE;
  static constexpr int NSTAGE = NS0 > 6 ? 6 : NS0;
  static constexpr int F_STG = NSTAGE * STAGE, F_BAR = F_STG + 2 * STG;
  static constexpr int F_CS = F_BAR + (2 * NSTAGE + 2) * 8 + 64;    // 16-byte aligned: F_BAR is a multiple of 8192
  static constexpr int SMEM = F_CS + 2 * CSB;
  static_assert(SMEM <= 231424, "shared memory budget");
  static_assert(NSTAGE >= 2, "the operand ring needs two stages");
  static_assert(!COLSUM || MODE == A_GATE, "the column sum rides the A_GATE epilogue");
};

// out = A B^T (+ epilogue).  A [M][K] row-major; B [N][K] (nn.Linear layout, BT = false) or [K][N] (the weight read as stored, an
// MN-major wgmma operand, BT = true -- no transposed copy).  BIAS is fp32 [N] (A_RELU / A_RES only); PART is the [2 * gridDim.x][N]
// fp32 column-sum partials (COLSUM only, nullptr otherwise).
template <int BN, int MODE, bool BT, bool COLSUM = false>
__global__ void __launch_bounds__(384, 1)
af2_gemm_kernel(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB,
                const __grid_constant__ CUtensorMap mX, const __grid_constant__ CUtensorMap mO, int M, int N, int K,
                const float* __restrict__ BIAS, float* __restrict__ PART) {
  using T = __nv_bfloat16;
  using C = Af2Cfg<BN, MODE, COLSUM>;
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
  if constexpr (COLSUM) {                                            // this CTA's two partial rows start at zero: no memset launch,
    for (int i = tid; i < 2 * N; i += 384) PART[(size_t)2 * blockIdx.x * N + i] = 0.f;   // no atomics, and the accumulating thread
    __syncthreads();                                                 // of a column is the same one in every tile of this CTA
  }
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
    float* const cs = reinterpret_cast<float*>(sm + (COLSUM ? C::F_CS + cw * C::CSB : 0));   // [4 warps][NW], COLSUM only
    if (C::SECOND) {
      mbar_wait(xfull + cw, tl & 1u);
#pragma unroll
      for (int g = 0; g < BN / 8; ++g) {
        float s0 = 0.f, s1 = 0.f;                                    // this thread's two columns, over the two rows it holds
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint32_t ad = stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63);
          const uint32_t xr = lds32_(ad);
          const float v0 = acc[4 * g + 2 * hf], v1 = acc[4 * g + 2 * hf + 1];
          if (MODE == A_RES) {                                       // y = acc + b2 + x, one rounding
            const float2 b2 = *reinterpret_cast<const float2*>(BIAS + n0 + 8 * g + c0);
            sts32(ad, pack_bf16(bf16lo(xr) + b2.x + v0, bf16hi(xr) + b2.y + v1));
          } else {                                                   // A_GATE: dpre = dh where the pre-activation was positive
            const float d0 = bf16lo(xr) > 0.f ? v0 : 0.f, d1 = bf16hi(xr) > 0.f ? v1 : 0.f;
            sts32(ad, pack_bf16(d0, d1));
            s0 += d0; s1 += d1;                                      // the fp32 value, before the bf16 rounding of dpre
          }
        }
        if constexpr (COLSUM) {
          // The 8 lanes of a column (lane >> 2) meet in a butterfly over lanes 4 / 8 / 16, then the 4 warps meet in `cs`: one
          // reduction tree, the same every run.
#pragma unroll
          for (int x = 4; x <= 16; x <<= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, x);
            s1 += __shfl_xor_sync(0xffffffffu, s1, x);
          }
          if (lane < 4) { cs[warp * NW + 8 * g + c0] = s0; cs[warp * NW + 8 * g + c0 + 1] = s1; }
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
          if (MODE == A_RELU || MODE == A_BIAS) {
            const float2 b = *reinterpret_cast<const float2*>(BIAS + n0 + 8 * g + c0);
            v0 += b.x; v1 += b.y;
            if (MODE == A_RELU) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }
          }
          sts32(stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63), pack_bf16(v0, v1));
        }
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);                                     // also publishes `cs`
    if (wtid == 0) {
      for (int q = 0; q < NW / 64; ++q) tma_store_2d(&mO, stg + q * 8192, n0 + 64 * q, m0 + 64 * cw);
      tma_store_commit();
    }
    if constexpr (COLSUM) {                                          // the four warps' partials, in warp order, into this CTA's row
      float* const dst = PART + (size_t)(2 * blockIdx.x + cw) * N + n0;
      for (int c = wtid; c < NW; c += 128) {
        float s = cs[c];
#pragma unroll
        for (int w = 1; w < 4; ++w) s += cs[w * NW + c];
        dst[c] += s;
      }
      named_bar_sync(1 + cw, 128);                                   // the next tile's epilogue overwrites `cs`
    }
  }
  if (wtid == 0) tma_store_wait_all();
}

// LayerNorm backward WITHOUT the residual: `tr90::ln_bwd_kernel` with the `+ dy` term and its operand dropped, for a forward that
// returned the update alone (A_BIAS).  dx is then d(update)/dx, and the caller -- which holds the residual stream itself -- adds the
// cotangent on its own side.  tr90.cuh is included, never edited, so the residual form keeps running tr90's own kernel, untouched and
// bit-identical; this is a separate `__global__` serving only the opt-in path.  Everything else (the statistics, the fixed-order
// per-block dgamma / dbeta partials, the 8-warp block reduction) is as there.
template <typename T, int PER>
__global__ void __launch_bounds__(256)
ln_bwd_update_kernel(const T* __restrict__ dxn, const T* __restrict__ x, const float* __restrict__ rstd,
                     const float* __restrict__ c1, const float* __restrict__ gamma, T* __restrict__ dx, float* __restrict__ pdg,
                     float* __restrict__ pdb, int M, int D) {
  __shared__ float red[8][PER * 32];
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float g[PER], dg[PER], db[PER];
#pragma unroll
  for (int i = 0; i < PER / 2; ++i) {
    const float2 p = *reinterpret_cast<const float2*>(gamma + 2 * (lane + 32 * i));
    g[2 * i] = p.x; g[2 * i + 1] = p.y;
  }
#pragma unroll
  for (int i = 0; i < PER; ++i) { dg[i] = 0.f; db[i] = 0.f; }
  for (int row = blockIdx.x * 8 + warp; row < M; row += gridDim.x * 8) {
    const float rs = rstd[row], cc = c1[row];
    float xh[PER], wd[PER], dn[PER];
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int i = 0; i < PER / 2; ++i) {
      const int c = 2 * (lane + 32 * i);
      const float2 d2 = Tt<T>::ld2(dxn + (size_t)row * D + c);
      const float2 x2 = Tt<T>::ld2(x + (size_t)row * D + c);
      dn[2 * i] = d2.x; dn[2 * i + 1] = d2.y;
      xh[2 * i] = x2.x * rs - cc; xh[2 * i + 1] = x2.y * rs - cc;
      wd[2 * i] = g[2 * i] * d2.x; wd[2 * i + 1] = g[2 * i + 1] * d2.y;
      sa += wd[2 * i] * xh[2 * i] + wd[2 * i + 1] * xh[2 * i + 1];
      sb += wd[2 * i] + wd[2 * i + 1];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) { sa += __shfl_xor_sync(0xffffffffu, sa, o); sb += __shfl_xor_sync(0xffffffffu, sb, o); }
    sa /= D; sb /= D;
#pragma unroll
    for (int i = 0; i < PER / 2; ++i) {
      const int c = 2 * (lane + 32 * i);
      Tt<T>::st2(dx + (size_t)row * D + c, (wd[2 * i] - xh[2 * i] * sa - sb) * rs,
                 (wd[2 * i + 1] - xh[2 * i + 1] * sa - sb) * rs);
      dg[2 * i] += dn[2 * i] * xh[2 * i]; dg[2 * i + 1] += dn[2 * i + 1] * xh[2 * i + 1];
      db[2 * i] += dn[2 * i]; db[2 * i + 1] += dn[2 * i + 1];
    }
  }
  // block reduction of the 8 warps (fixed order: deterministic)
#pragma unroll
  for (int i = 0; i < PER / 2; ++i) *reinterpret_cast<float2*>(&red[warp][2 * (lane + 32 * i)]) = make_float2(dg[2 * i], dg[2 * i + 1]);
  __syncthreads();
  for (int c = threadIdx.x; c < D; c += 256) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w][c];
    pdg[(size_t)blockIdx.x * D + c] = s;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < PER / 2; ++i) *reinterpret_cast<float2*>(&red[warp][2 * (lane + 32 * i)]) = make_float2(db[2 * i], db[2 * i + 1]);
  __syncthreads();
  for (int c = threadIdx.x; c < D; c += 256) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w][c];
    pdb[(size_t)blockIdx.x * D + c] = s;
  }
}

// Column sums of a bf16 [M][N] tensor (N a multiple of 8, at most 2048), per-CTA partials [G][N] (fixed order inside a CTA: a replay
// is bit-identical); `reduce_cols_kernel` (tr90) sums the partials.  db2 = colsum(dy) -- db1 rides the A_GATE epilogue instead.
//
// A thread owns 8 consecutive columns and reads them as one 16-byte load, so the CTA's `slots` rows are 16 B per thread per step
// rather than the 2 B of a column-per-thread pass; the whole launch is latency bound, which is why the caller spends CTAs on it.
__global__ void __launch_bounds__(256)
colsum_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ part, int M, int N) {
  pdl_trigger();
  __shared__ float red[2048];                                                       // slots * N = 8 * blockDim.x floats at most
  const int per = N / 8, slots = 256 / per;                                         // threads per row, rows per CTA step
  const int col = (int)(threadIdx.x % (unsigned)per) * 8, slot = (int)(threadIdx.x / (unsigned)per);
  float s[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) s[k] = 0.f;
  if (slot < slots) {
    for (int r = blockIdx.x * slots + slot; r < M; r += gridDim.x * slots) {
      const float4 v = *reinterpret_cast<const float4*>(src + (size_t)r * N + col);
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int k = 0; k < 8; ++k) s[k] += Tt<__nv_bfloat16>::to_f(e[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) red[slot * N + col + k] = s[k];
  }
  __syncthreads();
  if (slot == 0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float o = red[col + k];
      for (int w = 1; w < slots; ++w) o += red[w * N + col + k];
      part[(size_t)blockIdx.x * N + col + k] = o;
    }
  }
}

// Sums per-CTA column partials [G][N] in a fixed order -> out [N]: the `colsum_kernel` partials of db2, and the A_GATE epilogue's of
// db1.  Open: a column per thread walks all G rows, so at G 264 / N 512 this is 264 dependent loads on 512 threads and measures
// 23.5 us -- `tr90::reduce_cols_kernel`'s 32 row groups x 32 columns (group g sums rows g, g + 32, ...; the groups summed 0 .. 31,
// so still a fixed order) would be ceil(G / 32) each, with the launch at <<<(N + 31) / 32, 1024>>>.  It sits on the
// parameter-gradient stream, whose branch is no longer the critical path, so it does not show in the step.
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
