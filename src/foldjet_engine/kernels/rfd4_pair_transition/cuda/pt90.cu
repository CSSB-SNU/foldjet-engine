// RFD4-Proteina's PairTransition (openfold PairTransition, n = 2) on sm_90a, the two GEMMs with their epilogues:
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic-derived sm_90a Transition kernels and tmn_ptx.cuh (modified); see licenses/THIRD_PARTY_NOTICES.md.
//
//   relu_bias   r   = relu(xn W1^T + b1)                       xn [M, D] (the LayerNorm output), W1 [HID, D], b1 fp32 [HID]
//   res_mask    out = m * (x + r W2^T + b2)                     W2 [D, HID], b2 fp32 [D], x [M, D] the residual, m fp32 [M] row mask
//
// (upstream: z = mask * (z + mask * (linear_2(relu(linear_1(LN(z)))))) with the pair mask in {0, 1}: the same as res_mask.)
// The GEMM is the generic sm_90a Transition skeleton (generic_sm90a/tr90.cuh gemm_kernel: persistent grid, one TMA producer warpgroup,
// two wgmma consumer warpgroups of 64 rows, 128-row x BN tiles, bf16 outputs staged in shared memory and stored by TMA), with these two
// epilogues in place of its SwiGLU / residual ones. bf16 activations and weights, fp32 accumulation and epilogue arithmetic.
//
// v2 additions (see agents/pt/NOTES.md): the row mask on r (masked rows 0), db1 column sums in the drelu epilogue, ln_bwd_mask (LN
// backward + m dy + db2 partials, 8-byte loads), swp90.cuh (res_mask / drelu with a software-pipelined epilogue), lnf90.cuh (LN folded
// into GEMM1, inference) + lnf_prep, lnr90.cuh (LN in place in a resident tile: measured slower, kept for reference).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <map>
#include <mutex>
#include <stdexcept>

#include "tr90.cuh"

using namespace tr90;

// masked-tile skipping: live = [count, block 0, block 1, ...] (the 128-row blocks with any unmasked row, ascending), or nullptr = all
__device__ __forceinline__ int pblk(const int* live, int b) { return live ? __ldg(live + 1 + b) : b; }
// the zeroing of the skipped blocks folded into the persistent kernels (no zero_dead launches): one idle producer warp per CTA zero-fills
// a ZBUF-byte shared buffer past the kernel's own shared memory, then its 32 lanes stream it over the dead 128-row blocks (dead = [count,
// blocks...]; a block is 128 consecutive rows = one contiguous range of out) with TMA bulk copies, ZBUF bytes each, chunks dealt
// round-robin over the CTAs -- concurrently with the GEMM, after the PDL wait (the next kernel's griddepcontrol.wait sees the stores)
constexpr int ZBUF = 2048;
__device__ __forceinline__ void zero_dead_rows(const int* __restrict__ dead, int M, uint8_t* __restrict__ out, int rowbytes,
                                               uint8_t* zbuf, int lane) {
  for (int i = lane; i < ZBUF / 16; i += 32) reinterpret_cast<uint4*>(zbuf)[i] = make_uint4(0u, 0u, 0u, 0u);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the generic zero stores -> visible to the async (TMA) proxy
  __syncwarp();
  const long long blk = 128LL * rowbytes, lim = (long long)M * rowbytes;
  const int per = (int)((blk + ZBUF - 1) / ZBUF), units = __ldg(dead) * per;
  const uint32_t src = static_cast<uint32_t>(__cvta_generic_to_shared(zbuf));
  for (int u = (int)blockIdx.x + (int)gridDim.x * lane; u < units; u += (int)gridDim.x * 32) {   // every lane issues its own copies
    const int b = u / per, c = u - b * per;
    const long long o = (long long)__ldg(dead + 1 + b) * blk + (long long)c * ZBUF;
    const long long n = min((long long)ZBUF, min(blk - (long long)c * ZBUF, lim - o));
    if (n > 0)
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(out + o), "r"(src), "r"((int)n) : "memory");
  }
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the buffer stays valid until every copy has read it
}

namespace pt90 {

enum PtMode { PT_RELU_BIAS = 0, PT_RES_MASK = 1, PT_DRELU = 2 };   // PT_DRELU: dpre = (dT W2) * (r > 0), r staged like the residual

template <int BN, int MODE>
__global__ void __launch_bounds__(384, 1)
pt_gemm_kernel(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mX,
               const __grid_constant__ CUtensorMap mO, int M, int N, int K, const float* __restrict__ bias,
               const float* __restrict__ rowmask, float* __restrict__ colpart) {
  using C = GemmCfg<BN, 2, MODE == PT_RELU_BIAS ? MODE_OUT : MODE_RES>;
  constexpr int BK = Tt<__nv_bfloat16>::BK, NSTAGE = C::NSTAGE, NACC = BN / 2, NW = C::NW;
  static_assert(C::STAGED && NW == BN, "bf16 staged outputs");
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* xfull = empty + NSTAGE;
  const int NT = N / NW, mtiles = (M + BM - 1) / BM, KB = K / BK;
  const int first = (int)blockIdx.x, step = (int)gridDim.x, last = mtiles * NT;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    mbar_init(xfull, 1); mbar_init(xfull + 1, 1);
    fence_barrier_init();
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();
  if (wg == 0) {                                                       // producer: A / B slabs by TMA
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
        tma_load_2d(st + C::A_BYTES, &mB, full + s, kb * BK, n0);
      }
    }
    return;
  }
  setmaxnreg_inc<232>();                                               // consumers
  const int cw = wg - 1;
  const uint32_t stg = su + C::F_STG + cw * C::STG;
  uint32_t it = 0, tl = 0;
  // PT_DRELU: this thread's column sums of dpre (db1), columns n0 + 8 g + c0 + {0, 1}; the launch keeps n0 fixed per CTA
  constexpr int NCS = MODE == PT_DRELU ? BN / 4 : 1;
  float csum[NCS];
#pragma unroll
  for (int e = 0; e < NCS; ++e) csum[e] = 0.f;
  for (int t = first; t < last; t += step, ++tl) {
    const int m0 = (t / NT) * BM, n0 = (t % NT) * NW;
    if (MODE != PT_RELU_BIAS && wtid == 0) {                           // residual (or r) tile -> this warpgroup's staging, during the mainloop
      if (tl > 0) tma_store_wait_read<0>();
      mbar_arrive_expect_tx(xfull + cw, C::STG);
      for (int q = 0; q < NW / 64; ++q) tma_load_2d(sm + C::F_STG + cw * C::STG + q * 8192, &mX, xfull + cw, n0 + 64 * q, m0 + 64 * cw);
    }
    float mrow[2];                                                     // the row mask, loaded before the mainloop (its latency hidden)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int r = m0 + 64 * cw + 16 * warp + (lane >> 2) + 8 * hf;
      mrow[hf] = rowmask == nullptr ? 1.f : (r < M ? rowmask[r] : 0.f);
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
      for (int ks = 0; ks < 4; ++ks) mma<__nv_bfloat16, BN>(acc, dsc(a0 + ks * 32), dsc(b0 + ks * 32));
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
    if (MODE == PT_RES_MASK) {
      mbar_wait(xfull + cw, tl & 1u);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int r = m0 + 64 * cw + rl + 8 * hf;
        const float mr = mrow[hf];
#pragma unroll
        for (int g = 0; g < BN / 8; ++g) {
          const int c = n0 + 8 * g + c0;
          const uint32_t ad = stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63);
          const uint32_t xr = lds32_(ad);
          sts32(ad, pack_bf16(mr * (bf16lo(xr) + acc[4 * g + 2 * hf] + bias[c]), mr * (bf16hi(xr) + acc[4 * g + 2 * hf + 1] + bias[c + 1])));
        }
      }
    } else if (MODE == PT_DRELU) {
      mbar_wait(xfull + cw, tl & 1u);
#pragma unroll
      for (int g = 0; g < BN / 8; ++g)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint32_t ad = stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63);
          const uint32_t rr = lds32_(ad);
          const float v0 = bf16lo(rr) > 0.f ? acc[4 * g + 2 * hf] : 0.f, v1 = bf16hi(rr) > 0.f ? acc[4 * g + 2 * hf + 1] : 0.f;
          if constexpr (MODE == PT_DRELU) { csum[2 * g] += v0; csum[2 * g + 1] += v1; }
          sts32(ad, pack_bf16(v0, v1));
        }
    } else {
      if (wtid == 0 && tl > 0) tma_store_wait_read<0>();
      named_bar_sync(1 + cw, 128);
#pragma unroll
      for (int g = 0; g < BN / 8; ++g) {
        const int c = n0 + 8 * g + c0;
        const float b0_ = bias[c], b1_ = bias[c + 1];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
          sts32(stg_addr(stg, g >> 3, rl + 8 * hf, (8 * g + c0) & 63),
                pack_bf16(fmaxf(acc[4 * g + 2 * hf] + b0_, 0.f) * mrow[hf], fmaxf(acc[4 * g + 2 * hf + 1] + b1_, 0.f) * mrow[hf]));
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (wtid == 0) {
      for (int q = 0; q < NW / 64; ++q) tma_store_2d(&mO, stg + q * 8192, n0 + 64 * q, m0 + 64 * cw);
      tma_store_commit();
    }
  }
  if constexpr (MODE == PT_DRELU) {                                    // db1 partial of this CTA: [BN] columns of its (fixed) N tile
    const int c0 = 2 * (lane & 3);
#pragma unroll
    for (int e = 0; e < NCS; ++e) {
      float v = csum[e];
      v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 16);
      csum[e] = v;
    }
    float* red = reinterpret_cast<float*>(sm);                         // pipeline stage 0: every load has been consumed once both
    named_bar_sync(3, 256);                                            // consumer warpgroups are past their last mainloop
    if (lane < 4) {
#pragma unroll
      for (int g = 0; g < BN / 8; ++g) {
        red[(cw * 4 + warp) * BN + 8 * g + c0] = csum[2 * g];
        red[(cw * 4 + warp) * BN + 8 * g + c0 + 1] = csum[2 * g + 1];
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

// LayerNorm backward + masked residual from the saved statistics (tr90::ln_bwd_kernel plus the row mask and db2):
//   xhat = x rstd - c1, wdy = gamma dxn, dx = rstd (wdy - mean(wdy) - xhat mean(wdy xhat)) + m dy;
//   partials per CTA (fixed order, deterministic): part[0] dgamma += dxn xhat, part[1] dbeta += dxn, part[2] db2 += m dy.
// Lane owns columns 4 (lane + 32 i) .. + 3, i < NV (D = 128 NV): 8-byte loads.
template <int NV>
__global__ void __launch_bounds__(256)
ln_bwd_mask_kernel(const __nv_bfloat16* __restrict__ dxn, const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ dy,
                   const float* __restrict__ mask, const float* __restrict__ rstd, const float* __restrict__ c1, const float* __restrict__ gamma,
                   __nv_bfloat16* __restrict__ dx, float* __restrict__ part, int M) {
  constexpr int D = 128 * NV, PER = 4 * NV;
  __shared__ float red[8][D];
  tr90::pdl_trigger();
  tr90::pdl_wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float g[PER], dg[PER], db[PER], dq[PER];
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const float4 p = *reinterpret_cast<const float4*>(gamma + 4 * (lane + 32 * i));
    g[4 * i] = p.x; g[4 * i + 1] = p.y; g[4 * i + 2] = p.z; g[4 * i + 3] = p.w;
  }
#pragma unroll
  for (int i = 0; i < PER; ++i) { dg[i] = 0.f; db[i] = 0.f; dq[i] = 0.f; }
  for (int row = blockIdx.x * 8 + warp; row < M; row += gridDim.x * 8) {
    const float rs = rstd[row], cc = c1[row], mr = mask[row];
    uint2 dv[NV], xv[NV], yv[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      const size_t o = (size_t)row * D + 4 * (lane + 32 * i);
      dv[i] = *reinterpret_cast<const uint2*>(dxn + o);
      xv[i] = *reinterpret_cast<const uint2*>(x + o);
      yv[i] = *reinterpret_cast<const uint2*>(dy + o);
    }
    float xh[PER], wd[PER], dn[PER];
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      const float d4[4] = {bf16lo(dv[i].x), bf16hi(dv[i].x), bf16lo(dv[i].y), bf16hi(dv[i].y)};
      const float x4[4] = {bf16lo(xv[i].x), bf16hi(xv[i].x), bf16lo(xv[i].y), bf16hi(xv[i].y)};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int k = 4 * i + e;
        dn[k] = d4[e]; xh[k] = x4[e] * rs - cc; wd[k] = g[k] * d4[e];
        sa += wd[k] * xh[k]; sb += wd[k];
      }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) { sa += __shfl_xor_sync(0xffffffffu, sa, o); sb += __shfl_xor_sync(0xffffffffu, sb, o); }
    sa *= (1.f / D); sb *= (1.f / D);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      const float y4[4] = {bf16lo(yv[i].x) * mr, bf16hi(yv[i].x) * mr, bf16lo(yv[i].y) * mr, bf16hi(yv[i].y) * mr};
      float o4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int k = 4 * i + e;
        o4[e] = (wd[k] - xh[k] * sa - sb) * rs + y4[e];
        dg[k] += dn[k] * xh[k]; db[k] += dn[k]; dq[k] += y4[e];
      }
      *reinterpret_cast<uint2*>(dx + (size_t)row * D + 4 * (lane + 32 * i)) = make_uint2(pack_bf16(o4[0], o4[1]), pack_bf16(o4[2], o4[3]));
    }
  }
  // block reduction of the 8 warps (fixed order: deterministic), three column vectors in turn
  auto put = [&](const float (&src)[PER], int which) {
    if (which) __syncthreads();
#pragma unroll
    for (int i = 0; i < NV; ++i)
      *reinterpret_cast<float4*>(&red[warp][4 * (lane + 32 * i)]) = make_float4(src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]);
    __syncthreads();
    for (int c = threadIdx.x; c < D; c += 256) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += red[w][c];
      part[((size_t)which * gridDim.x + blockIdx.x) * D + c] = s;
    }
  };
  put(dg, 0); put(db, 1); put(dq, 2);
}


// lnf's weight prep, one launch (block j = hidden unit j, 128 threads): wp[j] = bf16(W1[j] o gamma), uv[j] = (u_j = sum_k wp[j][k],
// v_j = W1[j] . beta + b1_j).  W1 in its stored dtype (fp32 master or bf16).
template <typename TW>
__global__ void __launch_bounds__(128) lnf_prep_kernel(const TW* __restrict__ w1, const float* __restrict__ gamma, const float* __restrict__ beta,
                                                       const float* __restrict__ b1, __nv_bfloat16* __restrict__ wp, float* __restrict__ uv, int D,
                                                       __nv_bfloat16* __restrict__ wpt, int H, const TW* __restrict__ w2,
                                                       __nv_bfloat16* __restrict__ w2b, __nv_bfloat16* __restrict__ w2t) {
  __shared__ float red[2][4];
  const int j = blockIdx.x, t = threadIdx.x;
  float su = 0.f, sv = 0.f;
  for (int k = t; k < D; k += 128) {
    const float w = (float)w1[(size_t)j * D + k];
    const __nv_bfloat16 q = __float2bfloat16_rn(w * gamma[k]);
    wp[(size_t)j * D + k] = q;
    if (wpt != nullptr) wpt[(size_t)k * H + j] = q;          // W'^T [D][H]: the K-major B operand of lnb
    if (w2 != nullptr) {                                     // W2 [D][H] -> bf16 copy and W2^T [H][D] (the drelu B operand)
      const __nv_bfloat16 w2v = __float2bfloat16_rn((float)w2[(size_t)k * H + j]);
      w2b[(size_t)k * H + j] = w2v;
      w2t[(size_t)j * D + k] = w2v;
    }
    su += __bfloat162float(q);
    sv = fmaf(w, beta[k], sv);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) { su += __shfl_xor_sync(0xffffffffu, su, o); sv += __shfl_xor_sync(0xffffffffu, sv, o); }
  if ((t & 31) == 0) { red[0][t >> 5] = su; red[1][t >> 5] = sv; }
  __syncthreads();
  if (t == 0) {
    uv[2 * j] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
    uv[2 * j + 1] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]) + b1[j];
  }
}
// ---- v3 weight-gradient finalisation (training): from Gx = dps^T x (cuBLAS fp32) and the per-CTA partials of db1 / db2:
//   db1 = sum of the drelu partials, G = Gx - rowmean(Gx) (= dpre^T xhat), dW1 = G o gamma + db1 beta^T          (fin_rows, block / row h)
//   dgamma = sum_h W1 o G, dbeta = sum_h db1 W1, db2 = sum of the lnb partials                                     (fin_cols, 32 columns / block)
// Fixed summation orders: deterministic.
__global__ void __launch_bounds__(128) fin_rows_kernel(const float* __restrict__ gx, const float* __restrict__ p1, int np1, int nt,
                                                       const float* __restrict__ gamma, const float* __restrict__ beta, float* __restrict__ dw1,
                                                       float* __restrict__ db1, float* __restrict__ gmean, int D, float* __restrict__ odb1, int add) {
  __shared__ float red[4];
  __shared__ float sh[2];
  const int h = blockIdx.x, t = threadIdx.x;
  if (t == 0) {
    float s = 0.f;
    const int bn = 128, nrow = np1 / nt;
    for (int i = 0; i < nrow; ++i) s += p1[((size_t)i * nt + h / bn) * bn + (h % bn)];
    sh[0] = s;
  }
  float s = 0.f;
  for (int k = t; k < D; k += 128) s += gx[(size_t)h * D + k];
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((t & 31) == 0) red[t >> 5] = s;
  __syncthreads();
  const float mean = ((red[0] + red[1]) + (red[2] + red[3])) / (float)D, d1 = sh[0];
  for (int k = t; k < D; k += 128) {
    const float v = __fmaf_rn(gx[(size_t)h * D + k] - mean, gamma[k], d1 * beta[k]);
    dw1[(size_t)h * D + k] = (add & 1) ? dw1[(size_t)h * D + k] + v : v;
  }
  if (t == 0) {
    gmean[h] = mean; db1[h] = d1;
    if (odb1 != nullptr) odb1[h] = (add & 2) ? odb1[h] + d1 : d1;
  }
}
template <typename TW>
__global__ void __launch_bounds__(256) fin_cols_kernel(const float* __restrict__ gx, const float* __restrict__ gmean, const float* __restrict__ db1,
                                                       const TW* __restrict__ w1, const float* __restrict__ p2, int np2, int H, int D,
                                                       float* __restrict__ dgamma, float* __restrict__ dbeta, float* __restrict__ db2, int add) {
  __shared__ float red[3][8][33];
  const int cx = threadIdx.x & 31, hg = threadIdx.x >> 5, k = blockIdx.x * 32 + cx;
  float sg = 0.f, sbt = 0.f, s2 = 0.f;
  if (k < D) {
    for (int h = hg; h < H; h += 8) {
      const float w = (float)w1[(size_t)h * D + k];
      sg = __fmaf_rn(w, gx[(size_t)h * D + k] - gmean[h], sg);
      sbt = __fmaf_rn(db1[h], w, sbt);
    }
    for (int i = hg; i < np2; i += 8) s2 += p2[(size_t)i * D + k];
  }
  red[0][hg][cx] = sg; red[1][hg][cx] = sbt; red[2][hg][cx] = s2;
  __syncthreads();
  if (hg < 3 && k < D) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[hg][w][cx];
    float* o = hg == 0 ? dgamma : hg == 1 ? dbeta : db2;
    o[k] = ((add >> (2 + hg)) & 1) ? o[k] + s : s;
  }
}
// ---- masked-tile skipping.  live_kernel: warp per 128-row block -> flag; the last CTA to finish (atomic ticket; the lists' order is
// fixed by the scan, not by the ticket) scans the flags into live [count, blocks...] (any nonzero mask row, ascending) and dead [count,
// blocks...], and resets the ticket.  Device-side only (CUDA-graph safe), deterministic.
__device__ unsigned g_live_ticket = 0u;                      // module global (zero at load), reset by the last CTA of every launch
__global__ void __launch_bounds__(256) live_kernel(const float* __restrict__ m, int M, int* __restrict__ flag, unsigned* __restrict__ ticket,
                                                   int* __restrict__ live, int* __restrict__ dead) {
  if (ticket == nullptr) ticket = &g_live_ticket;
  __shared__ int cnt[256];
  __shared__ bool last;
  const int t = threadIdx.x, lane = t & 31, MT = (M + 127) / 128;
  const int b = blockIdx.x * 8 + (t >> 5);
  if (b < MT) {
    const int r0 = b * 128 + 4 * lane;
    bool a = false;
    if (r0 + 3 < M && (M & 3) == 0) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(m + r0));
      a = (v.x != 0.f) | (v.y != 0.f) | (v.z != 0.f) | (v.w != 0.f);
    } else {
      for (int r = r0; r < min(M, r0 + 4); ++r) a |= m[r] != 0.f;
    }
    a = __any_sync(0xffffffffu, a);
    if (lane == 0) flag[b] = a ? 1 : 0;
  }
  __threadfence();
  __syncthreads();
  if (t == 0) last = atomicAdd(ticket, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int per = (MT + 255) / 256, b0 = t * per, b1 = min(MT, b0 + per);
  int c = 0;
  for (int i = b0; i < b1; ++i) c += __ldcg(flag + i);
  cnt[t] = c;
  __syncthreads();
  int pre = 0;
  for (int i = 0; i < t; ++i) pre += cnt[i];
  int pl = pre, pd = b0 - pre;
  for (int i = b0; i < b1; ++i) {
    if (__ldcg(flag + i)) live[1 + pl++] = i; else dead[1 + pd++] = i;
  }
  if (t == 255) { live[0] = pre + c; dead[0] = MT - (pre + c); *ticket = 0u; }
}
// zero the rows of the dead blocks of up to two bf16 [M][cols] tensors (row bytes % 16 == 0): CTA (d, s) = rows 16 s.. of dead block d
__global__ void __launch_bounds__(256) zero_dead_kernel(const int* __restrict__ dead, int M, uint4* __restrict__ a, int a16, uint4* __restrict__ b, int b16) {
  tr90::pdl_wait();
  if ((int)blockIdx.x >= __ldg(dead)) return;
  const long long r0 = (long long)__ldg(dead + 1 + blockIdx.x) * 128 + 16 * blockIdx.y;     // blockIdx.y: 16-row slice
  const int rows = (int)max(0LL, min((long long)16, (long long)M - r0));
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int i = threadIdx.x; i < rows * a16; i += 256) a[r0 * a16 + i] = z;
  if (b != nullptr)
    for (int i = threadIdx.x; i < rows * b16; i += 256) b[r0 * b16 + i] = z;
}
}  // namespace pt90

#include "lnr90.cuh"
#include "swp90.cuh"
#include "lnf90.cuh"
#include "lnb90.cuh"
#include "wres90.cuh"
static_assert(swp90::SMEM_BYTES + ZBUF <= 232448 && lnf90::SMEM_BYTES + ZBUF <= 232448 && lnb90::SMEM_BYTES + ZBUF <= 232448,
              "the zero buffer past the kernels' shared memory: within the 227 KB opt-in");

namespace {

using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    if (e != cudaSuccess || p == nullptr) throw std::runtime_error("cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}

void expect(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("rfd4 pair transition sm90a: ") + what);
}

// 2-D row-major bf16 [rows][cols], box = [64 columns (128 B)][box_rows], 128 B swizzle; cached on (pointer, shape, box, stride).
CUtensorMap slab_map(const torch::Tensor& t, int box_rows, int box_cols = 64) {   // box_cols 32: 64-byte swizzle
  using Key = std::array<uint64_t, 6>;
  static std::map<Key, CUtensorMap> cache;
  static std::mutex lock;
  const uint64_t rows = t.size(0), cols = t.size(1);
  const Key key{reinterpret_cast<uint64_t>(t.data_ptr()), rows, cols, (uint64_t)box_rows, (uint64_t)t.stride(0), (uint64_t)box_cols};
  std::lock_guard<std::mutex> guard(lock);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {(cuuint64_t)t.stride(0) * 2};
  const cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  const cuuint32_t elem[2] = {1, 1};
  if (cudaSetDevice(t.get_device()) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed before cuTensorMapEncodeTiled");
  CUresult r = encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         box_cols == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed");
  return cache.emplace(key, map).first->second;
}

int sm_count() {
  int dev = 0, n = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n;
}

template <typename K, typename... Args>
void launch(K kernel, int grid, int smem, Args... args) {
  static std::map<const void*, bool> opted;
  if (!opted[reinterpret_cast<const void*>(kernel)]) {
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) throw std::runtime_error(std::string("smem opt-in: ") + cudaGetErrorString(e));
    opted[reinterpret_cast<const void*>(kernel)] = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
  if (e != cudaSuccess) throw std::runtime_error(std::string("pair transition GEMM launch: ") + cudaGetErrorString(e));
}

void check2(const torch::Tensor& t, int64_t cols, const char* what) {
  expect(t.is_cuda() && t.dim() == 2 && t.size(1) == cols && t.is_contiguous() && t.scalar_type() == torch::kBFloat16, what);
}

// One GEMM launch of mode MODE at tile width BN (128 / 192 / 256 output columns per tile; N % BN == 0).  PT_DRELU: the grid is a
// multiple of the N-tile count (or one tile per CTA), so every CTA keeps one N tile and writes one db1 partial row.
template <int BN, int MODE>
int run_bn(const torch::Tensor& A, const torch::Tensor& Bm, const torch::Tensor& X, torch::Tensor& O, int64_t M, int64_t N, int64_t K,
           const float* bias, const float* mask, float* colpart) {
  using C = GemmCfg<BN, 2, MODE == pt90::PT_RELU_BIAS ? MODE_OUT : MODE_RES>;
  const int64_t nt = N / BN, tiles = ((M + BM - 1) / BM) * nt;
  int grid = (int)std::min<int64_t>(tiles, sm_count());
  if (MODE == pt90::PT_DRELU && tiles > grid) grid = (int)((sm_count() / nt) * nt);
  launch(pt90::pt_gemm_kernel<BN, MODE>, grid, C::SMEM, slab_map(A, BM), slab_map(Bm, BN), slab_map(X, 64), slab_map(O, 64), (int)M,
         (int)N, (int)K, bias, mask, colpart);
  return grid;
}

template <int MODE>
int run(int64_t bn, const torch::Tensor& A, const torch::Tensor& Bm, const torch::Tensor& X, torch::Tensor& O, int64_t M, int64_t N,
        int64_t K, const float* bias, const float* mask, float* colpart = nullptr) {
  expect(N % bn == 0, "the output width must be a multiple of the tile width");
  switch (bn) {
    case 128: return run_bn<128, MODE>(A, Bm, X, O, M, N, K, bias, mask, colpart);
    case 192: return run_bn<192, MODE>(A, Bm, X, O, M, N, K, bias, mask, colpart);
    case 256: return run_bn<256, MODE>(A, Bm, X, O, M, N, K, bias, mask, colpart);
    default: expect(false, "tile width 128 / 192 / 256");
  }
  return 0;
}

int drelu_grid(int64_t M, int64_t N, int64_t bn) {
  const int64_t nt = N / bn, tiles = ((M + BM - 1) / BM) * nt;
  return tiles <= sm_count() ? (int)tiles : (int)((sm_count() / nt) * nt);
}

void check_f32(const torch::Tensor& t, int64_t n, const char* what) {
  expect(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.is_contiguous() && t.numel() == n, what);
}

}  // namespace

// r = m * relu(xn W1^T + b1)   (m: fp32 [M] row mask, or empty for none)
torch::Tensor relu_bias(torch::Tensor xn, torch::Tensor w1, torch::Tensor b1, torch::Tensor m, int64_t bn) {
  const int64_t M = xn.size(0), D = xn.size(1), HID = w1.size(0);
  check2(xn, D, "xn: contiguous bf16 [M, D]"); check2(w1, D, "w1: contiguous bf16 [HID, D]");
  expect(D % 64 == 0 && HID % 64 == 0, "D, HID multiples of 64");
  check_f32(b1, HID, "b1: fp32 [HID]");
  if (m.numel()) check_f32(m, M, "m: fp32 [M]");
  auto r = torch::empty({M, HID}, xn.options());
  if (M > 0) run<pt90::PT_RELU_BIAS>(bn, xn, w1, r, r, M, HID, D, b1.data_ptr<float>(), m.numel() ? m.data_ptr<float>() : nullptr);
  return r;
}

template <bool SAVE, int VAR>
void lnr_launch(int grid, const CUtensorMap& mx, const CUtensorMap& mb, const CUtensorMap& mr, const torch::Tensor& gamma, const torch::Tensor& beta,
                const torch::Tensor& b1, const torch::Tensor& m, torch::Tensor& xn, torch::Tensor& rstd, torch::Tensor& c1, int64_t M, int64_t HID,
                double eps) {
  const CUtensorMap mxn = SAVE ? slab_map(xn, 64) : mx;
  launch(lnr90::lnr_kernel<SAVE, VAR>, grid, lnr90::SMEM_BYTES, mx, mb, mr, mxn, (const float*)gamma.data_ptr<float>(),
         (const float*)beta.data_ptr<float>(), (const float*)b1.data_ptr<float>(), (const float*)m.data_ptr<float>(),
         rstd.data_ptr<float>(), SAVE ? c1.data_ptr<float>() : nullptr, (int)M, (int)HID, (float)eps);   // rstd: the trace buffer of VAR bit 4
}

// (r, xn, rstd, c1): r = m * relu(LN(x) W1^T + b1) with the LayerNorm inside the GEMM (D = 384); xn / rstd / c1 only when save.
// var: kernel variant (lnr90.cuh VAR), 0 = default.
std::vector<torch::Tensor> lnr(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, torch::Tensor w1, torch::Tensor b1, torch::Tensor m,
                               double eps, bool save, int64_t var) {
  const int64_t M = x.size(0), D = x.size(1), HID = w1.size(0);
  check2(x, D, "x: contiguous bf16 [M, D]"); check2(w1, D, "w1: contiguous bf16 [HID, D]");
  expect(D == lnr90::KD && HID % 256 == 0, "lnr: D 384, HID a multiple of 256");
  check_f32(gamma, D, "gamma: fp32 [D]"); check_f32(beta, D, "beta: fp32 [D]"); check_f32(b1, HID, "b1: fp32 [HID]"); check_f32(m, M, "m: fp32 [M]");
  auto r = torch::empty({M, HID}, x.options());
  auto f32 = x.options().dtype(torch::kFloat32);
  auto xn = save ? torch::empty_like(x) : torch::empty({1, D}, x.options());
  auto rstd = torch::zeros({save ? M : ((var & 16) ? (int64_t)sm_count() * 16 * 20 : 1)}, f32), c1 = torch::empty({save ? M : 1}, f32);   // var bit 4: trace buffer
  if (M > 0) {
    const int64_t blocks = (M + lnr90::TBM - 1) / lnr90::TBM;
    const int grid = (int)std::min<int64_t>(blocks, sm_count());
    auto mx = slab_map(x, 64), mb = slab_map(w1, lnr90::TBN), mr = slab_map(r, 64);
#define LNR_CASE(V) case V: if (save) lnr_launch<true, V>(grid, mx, mb, mr, gamma, beta, b1, m, xn, rstd, c1, M, HID, eps); \
                            else lnr_launch<false, V>(grid, mx, mb, mr, gamma, beta, b1, m, xn, rstd, c1, M, HID, eps); break;
    switch (var) { LNR_CASE(0) LNR_CASE(1) LNR_CASE(8) LNR_CASE(9) LNR_CASE(24) LNR_CASE(25) default: expect(false, "lnr variant 0, 1, 8, 9, 24, 25"); }
#undef LNR_CASE
  }
  return {r, xn, rstd, c1};
}


// out = m * (x + r W2^T + b2)
torch::Tensor res_mask(torch::Tensor r, torch::Tensor w2, torch::Tensor b2, torch::Tensor x, torch::Tensor m, int64_t bn) {
  const int64_t M = r.size(0), HID = r.size(1), D = w2.size(0);
  check2(r, HID, "r: contiguous bf16 [M, HID]"); check2(w2, HID, "w2: contiguous bf16 [D, HID]"); check2(x, D, "x: contiguous bf16 [M, D]");
  expect(x.size(0) == M && HID % 64 == 0, "HID a multiple of 64");
  check_f32(b2, D, "b2: fp32 [D]"); check_f32(m, M, "m: fp32 [M]");
  auto out = torch::empty_like(x);
  if (M > 0) run<pt90::PT_RES_MASK>(bn, r, w2, x, out, M, D, HID, b2.data_ptr<float>(), m.data_ptr<float>());
  return out;
}

// (dpre, part): dpre = (dT W2) * (r > 0), the ReLU backward in the epilogue of dr's GEMM (dr never reaches memory); w2t = W2^T [HID, D]
// (K-major).  part [ceil(grid / NT) NT][bn] fp32: per-CTA column sums of dpre (db1 = part.view(-1, NT, bn).sum(0).flatten()).
std::vector<torch::Tensor> drelu(torch::Tensor dT, torch::Tensor w2t, torch::Tensor r, int64_t bn) {
  const int64_t M = dT.size(0), D = dT.size(1), HID = w2t.size(0);
  check2(dT, D, "dT: contiguous bf16 [M, D]"); check2(w2t, D, "w2t: contiguous bf16 [HID, D]"); check2(r, HID, "r: contiguous bf16 [M, HID]");
  expect(r.size(0) == M && D % 64 == 0 && HID % bn == 0, "D a multiple of 64");
  auto dpre = torch::empty_like(r);
  const int64_t nt = HID / bn;
  const int grid = M > 0 ? drelu_grid(M, HID, bn) : 0;
  auto part = torch::zeros({std::max<int64_t>(1, (grid + nt - 1) / nt) * nt, bn}, dT.options().dtype(torch::kFloat32));
  if (M > 0) run<pt90::PT_DRELU>(bn, dT, w2t, r, dpre, M, HID, D, nullptr, nullptr, part.data_ptr<float>());
  return {dpre, part};
}

// (dx, part): the LayerNorm backward with the masked residual m dy added to dx; part [3][grid][D] fp32 per-CTA partials of
// dgamma, dbeta and db2 = sum m dy (sum over dim 1).
std::vector<torch::Tensor> ln_bwd_mask(torch::Tensor dxn, torch::Tensor x, torch::Tensor dy, torch::Tensor m, torch::Tensor rstd,
                                       torch::Tensor c1, torch::Tensor gamma, int64_t ctas_per_sm) {
  const int64_t M = x.size(0), D = x.size(1);
  check2(x, D, "x"); check2(dy, D, "dy"); check2(dxn, D, "dxn");
  expect(dxn.size(0) == M && dy.size(0) == M && D % 128 == 0 && D <= 1024, "ln_bwd_mask: D a multiple of 128, <= 1024");
  check_f32(m, M, "m"); check_f32(rstd, M, "rstd"); check_f32(c1, M, "c1"); check_f32(gamma, D, "gamma");
  auto dx = torch::empty_like(x);
  const int grid = (int)std::max<int64_t>(1, std::min<int64_t>(ctas_per_sm * (int64_t)sm_count(), (M + 7) / 8));
  auto part = torch::empty({3, grid, D}, x.options().dtype(torch::kFloat32));
  if (M > 0) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t e = cudaSuccess;
#define LNB_CASE(NV) case NV: e = cudaLaunchKernelEx(&cfg, pt90::ln_bwd_mask_kernel<NV>, (const __nv_bfloat16*)dxn.data_ptr(), \
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)dy.data_ptr(), (const float*)m.data_ptr<float>(), \
        (const float*)rstd.data_ptr<float>(), (const float*)c1.data_ptr<float>(), (const float*)gamma.data_ptr<float>(), \
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), part.data_ptr<float>(), (int)M); break;
    switch (D / 128) { LNB_CASE(1) LNB_CASE(2) LNB_CASE(3) LNB_CASE(4) LNB_CASE(5) LNB_CASE(6) LNB_CASE(7) LNB_CASE(8) default: break; }
#undef LNB_CASE
    if (e != cudaSuccess) throw std::runtime_error(std::string("ln_bwd_mask launch: ") + cudaGetErrorString(e));
  }
  return {dx, part};
}

// The software-pipelined-epilogue variants (swp90.cuh), tile 128 x 128.
// live: empty, or int32 [count, blocks...] from live_blocks (the masked 128-row blocks are skipped: their rows are left unwritten)
static const int* live_ptr(const torch::Tensor& live) {
  if (!live.numel()) return nullptr;
  expect(live.is_cuda() && live.scalar_type() == torch::kInt32 && live.is_contiguous(), "live: int32 [MT + 1]");
  return live.data_ptr<int>();
}
// dead: empty, or int32 [count, blocks...] from live_blocks: the kernel also writes 0 to those blocks' rows of its output (idle producer warps)
static const int* dead_ptr(const torch::Tensor& dead, int64_t M, int64_t cols) {
  if (!dead.numel()) return nullptr;
  expect(dead.is_cuda() && dead.scalar_type() == torch::kInt32 && dead.is_contiguous(), "dead: int32 [MT + 1]");
  expect((M + 127) / 128 * ((256 * cols + ZBUF - 1) / ZBUF) < (int64_t(1) << 31), "dead zeroing: chunk count < 2^31");
  return dead.data_ptr<int>();
}
#define ZDEAD(t, cols) dead_ptr(dead, M, cols), reinterpret_cast<uint8_t*>(t.data_ptr()), (int)((cols) * 2)
torch::Tensor res_mask_swp(torch::Tensor r, torch::Tensor w2, torch::Tensor b2, torch::Tensor x, torch::Tensor m, torch::Tensor live, torch::Tensor dead) {
  const int64_t M = r.size(0), HID = r.size(1), D = w2.size(0);
  check2(r, HID, "r: contiguous bf16 [M, HID]"); check2(w2, HID, "w2: contiguous bf16 [D, HID]"); check2(x, D, "x: contiguous bf16 [M, D]");
  expect(x.size(0) == M && HID == 768 && D % 128 == 0, "res_mask_swp: HID 768, D a multiple of 128");
  check_f32(b2, D, "b2: fp32 [D]"); check_f32(m, M, "m: fp32 [M]");
  auto out = torch::empty_like(x);
  if (M > 0) {
    const int64_t tiles = ((M + 127) / 128) * (D / 128);
    const int grid = (int)std::min<int64_t>(tiles, sm_count());
    launch(swp90::swp_kernel<swp90::RES, 12>, grid, swp90::SMEM_BYTES + ZBUF, slab_map(r, 128), slab_map(w2, 128), slab_map(x, 64), slab_map(out, 64),
           (int)M, (int)D, (const float*)b2.data_ptr<float>(), (const float*)m.data_ptr<float>(), (float*)nullptr, live_ptr(live), ZDEAD(out, D));
  }
  return out;
}

// rs: empty, or fp32 [M] row scale (rstd): dpre is written as rs * dpre (db1 stays the unscaled column sums)
std::vector<torch::Tensor> drelu_swp(torch::Tensor dy, torch::Tensor w2t, torch::Tensor r, torch::Tensor rs, torch::Tensor live, torch::Tensor dead) {
  const int64_t M = dy.size(0), D = dy.size(1), HID = w2t.size(0);
  check2(dy, D, "dy: contiguous bf16 [M, D]"); check2(w2t, D, "w2t: contiguous bf16 [HID, D]"); check2(r, HID, "r: contiguous bf16 [M, HID]");
  expect(r.size(0) == M && D == 384 && HID % 128 == 0, "drelu_swp: D 384");
  if (rs.numel()) check_f32(rs, M, "rs: fp32 [M]");
  auto dpre = torch::empty_like(r);
  const int64_t nt = HID / 128;
  const int grid = M > 0 ? drelu_grid(M, HID, 128) : 0;
  auto part = torch::zeros({std::max<int64_t>(1, (grid + nt - 1) / nt) * nt, 128}, dy.options().dtype(torch::kFloat32));
  if (M > 0)
    launch(swp90::swp_kernel<swp90::DRELU, 6>, grid, swp90::SMEM_BYTES + ZBUF, slab_map(dy, 128), slab_map(w2t, 128), slab_map(r, 64), slab_map(dpre, 64),
           (int)M, (int)HID, (const float*)nullptr, rs.numel() ? (const float*)rs.data_ptr<float>() : (const float*)nullptr, part.data_ptr<float>(), live_ptr(live), ZDEAD(dpre, HID));
  return {dpre, part};
}

torch::Tensor relu_swp(torch::Tensor xn, torch::Tensor w1, torch::Tensor b1, torch::Tensor m) {
  const int64_t M = xn.size(0), D = xn.size(1), HID = w1.size(0);
  check2(xn, D, "xn: contiguous bf16 [M, D]"); check2(w1, D, "w1: contiguous bf16 [HID, D]");
  expect(D == 384 && HID % 128 == 0, "relu_swp: D 384");
  check_f32(b1, HID, "b1: fp32 [HID]"); check_f32(m, M, "m: fp32 [M]");
  auto r = torch::empty({M, HID}, xn.options());
  if (M > 0) {
    const int64_t tiles = ((M + 127) / 128) * (HID / 128);
    const int grid = (int)std::min<int64_t>(tiles, sm_count());
    auto mo = slab_map(r, 64);
    launch(swp90::swp_kernel<swp90::RELU, 6>, grid, swp90::SMEM_BYTES + ZBUF, slab_map(xn, 128), slab_map(w1, 128), mo, mo, (int)M, (int)HID,
           (const float*)b1.data_ptr<float>(), (const float*)m.data_ptr<float>(), (float*)nullptr, (const int*)nullptr, (const int*)nullptr, (uint8_t*)nullptr, 0);
  }
  return r;
}

// (r, xn, rstd, c1): r = m * relu(LN(x) W1^T + b1) with the LayerNorm folded into the GEMM (lnf90.cuh): wp = bf16(W1 o gamma) [H, D],
// u = row sums of wp (fp32), v = W1 beta + b1 (fp32).  save (training): also xn = LN(x) (bf16), rstd, c1 = rstd * mean.
// var: probe bits of lnf90.cuh (0 = default; 8 = rotated N order).
std::vector<torch::Tensor> lnf(torch::Tensor x, torch::Tensor wp, torch::Tensor uv, torch::Tensor m, double eps, bool save,
                               torch::Tensor gamma, torch::Tensor beta, int64_t var, torch::Tensor live, torch::Tensor dead) {
  const int64_t M = x.size(0), D = x.size(1), HID = wp.size(0);
  check2(x, D, "x: contiguous bf16 [M, D]"); check2(wp, D, "wp: contiguous bf16 [HID, D]");
  expect(D == lnf90::KD && HID == 768, "lnf: D 384, HID 768");
  check_f32(uv, 2 * HID, "uv: fp32 [HID / 2][4] = (u_c, v_c, u_c+1, v_c+1)"); check_f32(m, M, "m: fp32 [M]");
  check_f32(gamma, D, "gamma: fp32 [D]"); check_f32(beta, D, "beta: fp32 [D]");
  auto r = torch::empty({M, HID}, x.options());
  auto f32 = x.options().dtype(torch::kFloat32);
  auto xn = (save && !(var & 128)) ? torch::empty_like(x) : torch::empty({1, D}, x.options());
  auto rstd = torch::zeros({save ? M : ((var & 16) ? (int64_t)sm_count() * 96 * 2 : 1)}, f32), c1 = torch::empty({save ? M : 1}, f32);
  if (M > 0) {
    const int64_t blocks = (M + lnf90::TBM - 1) / lnf90::TBM;
    const int grid = (int)std::min<int64_t>(blocks, sm_count());
    auto mx = slab_map(x, 64), mb = slab_map(wp, lnf90::TBN), mr = slab_map(r, 64);
#define LNF_CASE(S, V) case V: launch(lnf90::lnf_kernel<S, V>, grid, lnf90::SMEM_BYTES + ZBUF, mx, mb, mr, reinterpret_cast<const float4*>(uv.data_ptr<float>()), \
      (const float*)m.data_ptr<float>(), (int)M, (int)HID, (float)eps, (const float*)gamma.data_ptr<float>(), \
      (const float*)beta.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(xn.data_ptr()), rstd.data_ptr<float>(), c1.data_ptr<float>(), live_ptr(live), ZDEAD(r, HID)); break;
    if (save) {
      switch (var) { LNF_CASE(true, 8) LNF_CASE(true, 10) LNF_CASE(true, 136) default: expect(false, "lnf (save) variant 8 / 10 / 136"); }
    } else {
      switch (var) { LNF_CASE(false, 8) LNF_CASE(false, 40) LNF_CASE(false, 72) LNF_CASE(false, 74) LNF_CASE(false, 11) LNF_CASE(false, 14) LNF_CASE(false, 26)
                     default: expect(false, "lnf variant 8 / 40 / 72 / 74 / 11 / 14 / 26"); }
    }
#undef LNF_CASE
  }
  return {r, xn, rstd, c1};
}

// (wp, uv) for lnf: wp = bf16(W1 o gamma) [H, D], uv [H][2] = (rowsum(wp), W1 beta + b1) fp32 -- one launch.
std::vector<torch::Tensor> lnf_prep(torch::Tensor w1, torch::Tensor gamma, torch::Tensor beta, torch::Tensor b1, bool transposed, torch::Tensor w2) {
  const int64_t H = w1.size(0), D = w1.size(1);
  expect(w1.is_cuda() && w1.dim() == 2 && w1.is_contiguous(), "w1: contiguous [H, D]");
  check_f32(gamma, D, "gamma: fp32 [D]"); check_f32(beta, D, "beta: fp32 [D]"); check_f32(b1, H, "b1: fp32 [H]");
  auto wp = torch::empty({H, D}, w1.options().dtype(torch::kBFloat16));
  auto uv = torch::empty({H * 2}, w1.options().dtype(torch::kFloat32));
  auto wpt = transposed ? torch::empty({D, H}, w1.options().dtype(torch::kBFloat16)) : torch::empty({1}, w1.options().dtype(torch::kBFloat16));
  __nv_bfloat16* wtp = transposed ? reinterpret_cast<__nv_bfloat16*>(wpt.data_ptr()) : nullptr;
  const bool has2 = w2.numel() > 0;
  if (has2) expect(w2.is_contiguous() && w2.scalar_type() == w1.scalar_type() && w2.size(0) == D && w2.size(1) == H, "w2: contiguous [D, H], w1's dtype");
  auto w2b = has2 ? torch::empty({D, H}, w1.options().dtype(torch::kBFloat16)) : torch::empty({1}, w1.options().dtype(torch::kBFloat16));
  auto w2t = has2 ? torch::empty({H, D}, w1.options().dtype(torch::kBFloat16)) : torch::empty({1}, w1.options().dtype(torch::kBFloat16));
  __nv_bfloat16* w2bp = has2 ? reinterpret_cast<__nv_bfloat16*>(w2b.data_ptr()) : nullptr;
  __nv_bfloat16* w2tp = has2 ? reinterpret_cast<__nv_bfloat16*>(w2t.data_ptr()) : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
  if (w1.scalar_type() == torch::kFloat32)
    pt90::lnf_prep_kernel<float><<<(int)H, 128, 0, st>>>(w1.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), b1.data_ptr<float>(),
                                                         reinterpret_cast<__nv_bfloat16*>(wp.data_ptr()), uv.data_ptr<float>(), (int)D, wtp, (int)H,
                                                         has2 ? w2.data_ptr<float>() : nullptr, w2bp, w2tp);
  else if (w1.scalar_type() == torch::kBFloat16)
    pt90::lnf_prep_kernel<__nv_bfloat16><<<(int)H, 128, 0, st>>>(reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()), gamma.data_ptr<float>(),
                                                                 beta.data_ptr<float>(), b1.data_ptr<float>(),
                                                                 reinterpret_cast<__nv_bfloat16*>(wp.data_ptr()), uv.data_ptr<float>(), (int)D, wtp, (int)H,
                                                                 has2 ? reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr()) : nullptr, w2bp, w2tp);
  else expect(false, "w1: fp32 or bf16");
  return {wp, uv, wpt, w2b, w2t};
}

// (dz, part): dz = LayerNorm backward of q = dps W' (lnb90.cuh) + m dy; part [grid][D] fp32 db2 = sum m dy partials (sum dim 0).
// dps = rstd * dpre [M, HID] bf16, wpt = W'^T [D, HID] bf16, x / dy [M, D] bf16, m / rstd / c1 fp32 [M].
std::vector<torch::Tensor> lnb(torch::Tensor dps, torch::Tensor wpt, torch::Tensor x, torch::Tensor dy, torch::Tensor m, torch::Tensor rstd,
                               torch::Tensor c1, int64_t var, torch::Tensor live, torch::Tensor dead) {
  const int64_t M = x.size(0), D = x.size(1), HID = dps.size(1);
  check2(x, D, "x: contiguous bf16 [M, D]"); check2(dy, D, "dy: contiguous bf16 [M, D]"); check2(dps, HID, "dps: contiguous bf16 [M, HID]");
  check2(wpt, HID, "wpt: contiguous bf16 [D, HID]");
  expect(D == lnb90::D && HID == lnb90::HID && wpt.size(0) == D && dps.size(0) == M && dy.size(0) == M, "lnb: D 384, HID 768");
  check_f32(m, M, "m: fp32 [M]"); check_f32(rstd, M, "rstd: fp32 [M]"); check_f32(c1, M, "c1: fp32 [M]");
  auto dz = torch::empty_like(x);
  const int64_t tiles = (M + lnb90::BM - 1) / lnb90::BM;
  const int grid = (int)std::max<int64_t>(1, std::min<int64_t>(tiles, sm_count()));
  auto part = torch::empty({grid, D}, x.options().dtype(torch::kFloat32));
  if (M > 0) {
    auto mA = slab_map(dps, 128, 32), mB = slab_map(wpt, 192, 32), mO = slab_map(dz, 64), mX = slab_map(x, 64), mY = slab_map(dy, 64);
#define LNB_CASE(V) case V: launch(lnb90::lnb_kernel<V>, grid, lnb90::SMEM_BYTES + ZBUF, mA, mB, mO, mX, mY, (const __nv_bfloat16*)x.data_ptr(), \
      (const __nv_bfloat16*)dy.data_ptr(), (const float*)m.data_ptr<float>(), (const float*)rstd.data_ptr<float>(), \
      (const float*)c1.data_ptr<float>(), part.data_ptr<float>(), (int)M, live_ptr(live), ZDEAD(dz, D)); break;
    switch (var) { LNB_CASE(0) LNB_CASE(1) LNB_CASE(2) LNB_CASE(3) LNB_CASE(6) default: expect(false, "lnb variant 0 / 1 / 2 / 3 / 6"); }
#undef LNB_CASE
  }
  return {dz, part};
}

// out = m * (x + r W2^T + b2) with full-width 128 x 384 tiles (wres90.cuh), D 384 / HID 768
torch::Tensor res_wide(torch::Tensor r, torch::Tensor w2, torch::Tensor b2, torch::Tensor x, torch::Tensor m) {
  const int64_t M = r.size(0), HID = r.size(1), D = w2.size(0);
  check2(r, HID, "r: contiguous bf16 [M, HID]"); check2(w2, HID, "w2: contiguous bf16 [D, HID]"); check2(x, D, "x: contiguous bf16 [M, D]");
  expect(x.size(0) == M && HID == wres90::HID && D == wres90::D, "res_wide: D 384, HID 768");
  check_f32(b2, D, "b2: fp32 [D]"); check_f32(m, M, "m: fp32 [M]");
  auto out = torch::empty_like(x);
  if (M > 0) {
    const int grid = (int)std::min<int64_t>((M + 127) / 128, sm_count());
    launch(wres90::wres_kernel<0>, grid, wres90::SMEM_BYTES, slab_map(r, 128, 32), slab_map(w2, 192, 32), slab_map(x, 64), slab_map(out, 64),
           (const float*)b2.data_ptr<float>(), (const float*)m.data_ptr<float>(), (int)M);
  }
  return out;
}

// v3 weight gradients: (dW1, db1, dgamma, dbeta, db2) fp32 from gx = dps^T x [H, D], p1 = drelu db1 partials [np1][128] (nt = H / 128
// tiles per row), p2 = lnb db2 partials [np2][D], gamma / beta fp32 [D], w1 [H, D] (fp32 or bf16).
// outs: (dW1, db1, dgamma, dbeta, db2) tensors to write (or, with the add bit i, add) into, numel 0: a new tensor; returned in their
// place: an empty placeholder.
std::vector<torch::Tensor> fin(torch::Tensor gx, torch::Tensor p1, torch::Tensor p2, torch::Tensor gamma, torch::Tensor beta, torch::Tensor w1,
                               std::vector<torch::Tensor> outs, int64_t add) {
  const int64_t H = gx.size(0), D = gx.size(1);
  expect(gx.is_cuda() && gx.scalar_type() == torch::kFloat32 && gx.is_contiguous() && H % 128 == 0, "gx: fp32 [H, D], H % 128 == 0");
  expect(p1.scalar_type() == torch::kFloat32 && p1.is_contiguous() && p1.dim() == 2 && p1.size(1) == 128 && p1.size(0) % (H / 128) == 0, "p1");
  expect(p2.scalar_type() == torch::kFloat32 && p2.is_contiguous() && p2.dim() == 2 && p2.size(1) == D, "p2");
  check_f32(gamma, D, "gamma"); check_f32(beta, D, "beta");
  expect(w1.is_contiguous() && w1.size(0) == H && w1.size(1) == D, "w1 [H, D]");
  auto f32 = gx.options();
  expect(outs.size() == 5, "fin: five output slots");
  const int64_t sizes[5] = {H * D, H, D, D, D};
  bool into[5];
  std::vector<torch::Tensor> res(5);
  for (int i = 0; i < 5; ++i) {
    into[i] = outs[i].numel() > 0;
    if (into[i]) {
      expect(outs[i].is_cuda() && outs[i].scalar_type() == torch::kFloat32 && outs[i].is_contiguous() && outs[i].numel() == sizes[i], "fin out");
      res[i] = gx.new_empty({0});
    } else {
      res[i] = i == 0 ? torch::empty({H, D}, f32) : torch::empty({sizes[i]}, f32);
      add &= ~(int64_t(1) << i);
    }
  }
  auto pick = [&](int i) { return into[i] ? outs[i] : res[i]; };
  auto dw1 = pick(0), db1 = torch::empty({H}, f32), gmean = torch::empty({H}, f32);
  auto dgamma = pick(2), dbeta = pick(3), db2 = pick(4);
  float* odb1 = pick(1).data_ptr<float>();
  auto st = at::cuda::getCurrentCUDAStream();
  pt90::fin_rows_kernel<<<(int)H, 128, 0, st>>>(gx.data_ptr<float>(), p1.data_ptr<float>(), (int)p1.size(0), (int)(H / 128),
                                                gamma.data_ptr<float>(), beta.data_ptr<float>(), dw1.data_ptr<float>(), db1.data_ptr<float>(),
                                                gmean.data_ptr<float>(), (int)D, odb1, (int)add);
  const int gc = (int)((D + 31) / 32);
  if (w1.scalar_type() == torch::kFloat32)
    pt90::fin_cols_kernel<float><<<gc, 256, 0, st>>>(gx.data_ptr<float>(), gmean.data_ptr<float>(), db1.data_ptr<float>(), w1.data_ptr<float>(),
                                                     p2.data_ptr<float>(), (int)p2.size(0), (int)H, (int)D, dgamma.data_ptr<float>(),
                                                     dbeta.data_ptr<float>(), db2.data_ptr<float>(), (int)add);
  else if (w1.scalar_type() == torch::kBFloat16)
    pt90::fin_cols_kernel<__nv_bfloat16><<<gc, 256, 0, st>>>(gx.data_ptr<float>(), gmean.data_ptr<float>(), db1.data_ptr<float>(),
                                                             reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr()), p2.data_ptr<float>(),
                                                             (int)p2.size(0), (int)H, (int)D, dgamma.data_ptr<float>(), dbeta.data_ptr<float>(),
                                                             db2.data_ptr<float>(), (int)add);
  else expect(false, "w1: fp32 or bf16");
  return res;
}

// (live, dead) int32 [MT + 1] each: the 128-row blocks of the row mask m (fp32 [M]) with any unmasked row / with none
std::vector<torch::Tensor> live_blocks(torch::Tensor m) {
  const int64_t M = m.numel();
  check_f32(m, M, "m: fp32 [M]");
  const int64_t MT = (M + 127) / 128;
  auto opt = m.options().dtype(torch::kInt32);
  auto live = torch::empty({MT + 1}, opt), dead = torch::empty({MT + 1}, opt);
  auto flag = torch::empty({std::max<int64_t>(MT, 1)}, opt);
  if (MT > 0)
    pt90::live_kernel<<<(int)((MT + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(m.data_ptr<float>(), (int)M, flag.data_ptr<int>(),
        (unsigned*)nullptr, live.data_ptr<int>(), dead.data_ptr<int>());
  else { live.zero_(); dead.zero_(); }
  return {live, dead};
}
// zero (in place) the dead blocks' rows of a and b (bf16 [M][*], b may be empty)
void zero_dead(torch::Tensor dead, torch::Tensor a, torch::Tensor b) {
  const int64_t M = a.size(0);
  expect(dead.scalar_type() == torch::kInt32 && dead.is_contiguous(), "dead: int32");
  expect(a.is_contiguous() && (a.size(1) * a.element_size()) % 16 == 0, "a: contiguous, row bytes % 16");
  const bool hb = b.numel() > 0;
  if (hb) expect(b.is_contiguous() && b.size(0) == M && (b.size(1) * b.element_size()) % 16 == 0, "b: contiguous [M][*], row bytes % 16");
  if (M == 0) return;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)std::max<int64_t>(1, dead.numel() - 1), 8, 1);   // one CTA per possible dead block
  cfg.blockDim = dim3(256, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, pt90::zero_dead_kernel, (const int*)dead.data_ptr<int>(), (int)M, reinterpret_cast<uint4*>(a.data_ptr()),
                                     (int)(a.size(1) * a.element_size() / 16), hb ? reinterpret_cast<uint4*>(b.data_ptr()) : (uint4*)nullptr,
                                     hb ? (int)(b.size(1) * b.element_size() / 16) : 0);
  if (e != cudaSuccess) throw std::runtime_error(std::string("zero_dead launch: ") + cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("drelu", &drelu, "(dpre, db1 partials): dpre = (dT W2) * (r > 0)");
  mod.def("relu_bias", &relu_bias, "r = m * relu(xn W1^T + b1)");
  mod.def("lnr", &lnr, "(r, xn, rstd, c1): r = m * relu(LN(x) W1^T + b1), LayerNorm in the GEMM");
  mod.def("res_mask", &res_mask, "out = m * (x + r W2^T + b2)");
  mod.def("ln_bwd_mask", &ln_bwd_mask, "(dx, partials [3][grid][D]): LayerNorm backward + m dy");
  mod.def("res_mask_swp", &res_mask_swp, "out = m * (x + r W2^T + b2), software-pipelined epilogue");
  mod.def("drelu_swp", &drelu_swp, "(dpre, db1 partials), software-pipelined epilogue");
  mod.def("relu_swp", &relu_swp, "r = m * relu(xn W1^T + b1), software-pipelined epilogue");
  mod.def("lnf", &lnf, "(r, xn, rstd, c1): r = m * relu(LN(x) W1^T + b1), LayerNorm folded into the GEMM");
  mod.def("lnb", &lnb, "(dz, db2 partials): LayerNorm backward fused into the dxn GEMM");
  mod.def("res_wide", &res_wide, "out = m * (x + r W2^T + b2), 128 x 384 tiles");
  mod.def("fin", &fin, "(dW1, db1, dgamma, dbeta, db2) of the v3 backward");
  mod.def("live_blocks", &live_blocks, "(live, dead) 128-row block lists of a row mask");
  mod.def("zero_dead", &zero_dead, "zero the dead blocks' rows of a, b in place");
  mod.def("lnf_prep", &lnf_prep, "(wp, uv) weight prep of lnf");
}
