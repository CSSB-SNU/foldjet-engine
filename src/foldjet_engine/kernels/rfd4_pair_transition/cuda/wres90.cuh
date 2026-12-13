// wres90.cuh -- out = m * (x + r W2^T + b2) with full-width tiles (sm_90a, D = 384, HID = 768): the lnb90 GEMM skeleton (128-row x
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic-derived sm_90a Transition kernels and tmn_ptx.cuh (modified); see licenses/THIRD_PARTY_NOTICES.md.
// 384-column tiles, two consumer warpgroups of 64 x 384 = two m64n192 accumulators, 4-stage 64B-swizzle ring of (r slab [128][32],
// W2 slab [384][32])) with the residual tile x TMA-loaded into a resident buffer during the mainloop and out written over it in place.
// Each r tile is read once from L2 (the 128 x 128 swp tiles read it 3 times) and W2 once per 128 rows.
#pragma once

namespace wres90 {
using namespace tmn;

constexpr int D = 384, HID = 768, BM = 128, BK = 32, KB = HID / BK;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = D * BK * 2, STAGE = A_BYTES + B_BYTES;
constexpr int NSTAGE = 4;
constexpr int CHUNK = 64 * 64 * 2;
constexpr int F_X = NSTAGE * STAGE, F_B2 = F_X + 2 * 6 * CHUNK, F_BAR = F_B2 + D * 4, SMEM_BYTES = F_BAR + 256;
static_assert(SMEM_BYTES <= 231424, "shared memory budget");

__device__ __forceinline__ uint32_t swz(uint32_t row, uint32_t col_byte) {
  return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u));
}
__device__ __forceinline__ uint64_t d64(uint32_t addr) { return smem_desc(addr, 16, 512, 2); }

#define WRES_Q(g, i) ((g) < 24 ? aL[4 * (g) + (i)] : aH[4 * ((g) - 24) + (i)])

// mA: r [M][HID] box {32, 128}; mB: W2 [D][HID] box {32, 192}; mX: x [M][D] box {64, 64}; mO: out [M][D] box {64, 64}.
template <int VAR>
__global__ void __launch_bounds__(384, 1)
wres_kernel(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mX,
            const __grid_constant__ CUtensorMap mO, const float* __restrict__ b2, const float* __restrict__ rowmask, int M) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* xfull = empty + NSTAGE;
  uint64_t* xfree = xfull + 2;
  float* sb2 = reinterpret_cast<float*>(sm + F_B2);
  const int MT = (M + BM - 1) / BM;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    for (int i = 0; i < 2; ++i) { mbar_init(xfull + i, 1); mbar_init(xfree + i, 1); }
    fence_barrier_init();
  }
  __syncthreads();
  tr90::pdl_trigger();
  tr90::pdl_wait();
  for (int c = tid; c < D; c += 384) sb2[c] = b2[c];
  __syncthreads();
  if (wg == 0) {                                            // ------------------------------------------------ producers
    setmaxnreg_dec<24>();
    if (tid == 0) {
      uint32_t it = 0;
      for (int t = blockIdx.x; t < MT; t += gridDim.x) {
        const int m0 = t * BM;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = (int)(it % NSTAGE);
          if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
          uint8_t* st = sm + s * STAGE;
          mbar_arrive_expect_tx(full + s, STAGE);
          tma_load_2d(st, &mA, full + s, kb * BK, m0);
          tma_load_2d(st + A_BYTES, &mB, full + s, kb * BK, 0);
          tma_load_2d(st + A_BYTES + 192 * BK * 2, &mB, full + s, kb * BK, 192);
        }
      }
    } else if (tid == 32) {
      uint32_t tl = 0;
      for (int t = blockIdx.x; t < MT; t += gridDim.x, ++tl) {
        const int m0 = t * BM;
        for (int cw = 0; cw < 2; ++cw) {
          if (tl > 0) mbar_wait(xfree + cw, (tl - 1) & 1u);
          mbar_arrive_expect_tx(xfull + cw, 6 * CHUNK);
#pragma unroll
          for (int c = 0; c < 6; ++c) tma_load_2d(sm + F_X + (cw * 6 + c) * CHUNK, &mX, xfull + cw, 64 * c, m0 + 64 * cw);
        }
      }
    }
    return;
  }
  setmaxnreg_inc<240>();                                    // ------------------------------------------------ consumers
  const int cw = wg - 1;
  const int rl = 16 * warp + (lane >> 2), c0 = 2 * (lane & 3);
  const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
  const uint32_t xb = su + F_X + cw * 6 * CHUNK;
  uint32_t it = 0, tl = 0;
  for (int t = blockIdx.x; t < MT; t += gridDim.x, ++tl) {
    const int m0 = t * BM, rlo = m0 + 64 * cw + rl, rhi = rlo + 8;
    float mkl = 0.f, mkh = 0.f;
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
        mkl = rlo < M ? rowmask[rlo] : 0.f;
        mkh = rhi < M ? rowmask[rhi] : 0.f;
      }
      if (kb == 2 && tl > 0 && wtid == 0) {                // the previous tile's out stores have read the x buffer -> next x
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
    mbar_wait(xfull + cw, tl & 1u);
#pragma unroll
    for (int cb = 0; cb < 6; ++cb) {
      const uint32_t cbuf = xb + cb * CHUNK;
#pragma unroll
      for (int pp = 0; pp < 4; ++pp) {
        const uint32_t off = swz((uint32_t)mrow, (uint32_t)(16 * (2 * pp + (mi >> 1))));
        uint32_t xr[4], o[4];
        ldsm_x4(xr, cbuf + off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int gi = 2 * pp + (q >> 1), g = 8 * cb + gi, rb = q & 1;
          const float2 b = *reinterpret_cast<const float2*>(sb2 + 8 * g + c0);
          const float mr = rb ? mkh : mkl;
          o[q] = pack_bf16(mr * (bf16lo(xr[q]) + WRES_Q(g, 2 * rb) + b.x), mr * (bf16hi(xr[q]) + WRES_Q(g, 2 * rb + 1) + b.y));
        }
        stsm_x4(cbuf + off, o[0], o[1], o[2], o[3]);
      }
      fence_proxy_async();
      named_bar_sync(1 + cw, 128);
      if (wtid == 0) { tr90::tma_store_2d(&mO, cbuf, 64 * cb, m0 + 64 * cw); tma_store_commit(); }
    }
  }
  if (wtid == 0) tma_store_wait_all();
}
#undef WRES_Q

}  // namespace wres90
