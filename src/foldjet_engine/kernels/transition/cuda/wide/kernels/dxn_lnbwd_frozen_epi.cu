// dxn_lnbwd_frozen_epi.cu -- dxn_lnbwd_frozen.cu with DEDICATED EPILOGUE WARPGROUPS (FA3-style): two consumer warpgroups run only the d_xn mainloop
// (64 rows x 128 columns each, m64n128), dump their fp32 accumulators to shared memory in fragment order and go straight on to the next tile's
// mainloop; two epilogue warpgroups (EPW; the same thread -> row mapping as the consumers, warpgroup e takes the row 16 w + 8 e + lane / 4 of every
// warp's 16, all 256 columns) read the accumulators back, do the LayerNorm backward (row sums need only a quad shuffle) + residual, stage dx
// in their own accumulator chunks and write it with coalesced 16-byte st.global. 5 warpgroups = 640 threads, 1 CTA / SM. The row sums are accumulated half by half in the shipped order (consumer-0
// columns, consumer-1 columns, added), so dx is bit-identical to dxn_lnbwd_frozen.cu.  Handshake: accfull (256 arrivals, consumers) / accfree (256, epilogue).
// SPDX-License-Identifier: Apache-2.0
#include "tmn_kernels.cuh"
using namespace tmn; using namespace tmn::sm90;
#include "wgmma_n.cuh"

#ifndef DW
#define DW 256
#endif
static_assert(DW == 256, "epilogue-WG variant is written for D = 256");
#ifndef TBK
#define TBK 64
#endif
#ifndef NSTAGE
#define NSTAGE 3
#endif
#ifndef WIDE_N
#define WIDE_N 4
#endif
#ifndef ABL_EPINONE
#define ABL_EPINONE 0
#endif
#ifndef ABL_EP
#define ABL_EP 0                                           // TIMING ONLY: 1 no x / dy global loads, 2 no dx read-back / store, 3 no pass 2
#endif
#ifndef ABL_NODUMP
#define ABL_NODUMP 0
#endif
constexpr int D = DW, K2 = 2 * WIDE_N * DW, NW = DW / 2, ROWB = 64, NG = NW / 8, NGT = D / 8;
constexpr int RB = TBK * 2, SBO = 8 * RB;
constexpr int F_A = 0, F_B = ROWB * RB, F_STAGE = F_B + D * RB;
constexpr int F_GAM = NSTAGE * F_STAGE;
constexpr int F_ACC = F_GAM + 4 * D;                       // [row half 2][32 groups][128 threads] float2
constexpr int F_BAR = F_ACC + (ABL_NODUMP ? 0 : 2 * NGT * 128 * 8);
constexpr int SMEM_BYTES = F_BAR + 128;
static_assert(SMEM_BYTES <= 231424, "shared memory budget");

TMN_DEVI uint64_t dsc_(uint32_t addr) { return smem_desc(addr, 16, SBO, 1); }

extern "C" __global__ void __launch_bounds__(640, 1)
dxn_lnbwd(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mX, const __grid_constant__ CUtensorMap mDX,
          const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ dy, __nv_bfloat16* __restrict__ dx,
          const float* __restrict__ gamma, const float* __restrict__ rstd, const float* __restrict__ c1,
          int M) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* accfull = empty + NSTAGE;
  uint64_t* accfree = accfull + 1;
  float* gs = reinterpret_cast<float*>(sm + F_GAM);
  float2* accb = reinterpret_cast<float2*>(sm + F_ACC);
  const int tiles = M / ROWB;
  constexpr int KB = K2 / TBK;
  for (int i = tid; i < D; i += 640) gs[i] = gamma[i];
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    mbar_init(accfull, 256); mbar_init(accfree, 256);
    fence_barrier_init();
  }
  __syncthreads();
  if (wg == 0) {                                          // ------------------------------------------------ producer
    setmaxnreg_dec<40>();
    if (tid == 0) {
      uint32_t it = 0;
      for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        const int m0 = t * ROWB;
        for (int kb = 0; kb < KB; ++kb, ++it) {
          const int s = (int)(it % NSTAGE);
          if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
          uint8_t* st = sm + s * F_STAGE;
          mbar_arrive_expect_tx(full + s, F_STAGE);
          tma_load_2d(st + F_A, &mA, full + s, kb * TBK, m0);
          for (int b = 0; b < 2; ++b) tma_load_2d(st + F_B + b * NW * RB, &mB, full + s, kb * TBK, b * NW);
        }
      }
    }
  } else if (wg <= 2) {                                   // ------------------------------------------------ mainloop consumers
    const int cw = wg - 1;
    const uint32_t aoff = (uint32_t)F_A, boff = (uint32_t)(F_B + cw * NW * RB);
    uint32_t it = 0, tl = 0;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x, ++tl) {
      float acc[NW / 2];
#pragma unroll
      for (int e = 0; e < NW / 2; ++e) acc[e] = 0.f;
      for (int kb = 0; kb < KB; ++kb, ++it) {
        const int s = (int)(it % NSTAGE);
        mbar_wait(full + s, (it / NSTAGE) & 1u);
        const uint32_t st = su + s * F_STAGE;
        fence_regs(acc); wgmma_fence();
#pragma unroll
        for (int ks = 0; ks < TBK / 16; ++ks) mma_n128(acc, dsc_(st + aoff + ks * 32), dsc_(st + boff + ks * 32));
        wgmma_commit();
        wgmma_wait<0>(); fence_regs(acc); if (wtid == 0) mbar_arrive(empty + s);
      }
#if ABL_NODUMP                                           // TIMING ONLY: mainloop alone (smem of the epilogue given to stages), accumulators consumed by a guarded store
      { float sacc = 0.f;
#pragma unroll
        for (int e = 0; e < NW / 2; ++e) sacc += acc[e];
        if (sacc == 1234.5f) dx[0] = __float2bfloat16(0.f); }
      mbar_arrive(accfull);
      continue;
#endif
      if (tl > 0) mbar_wait(accfree, (tl - 1) & 1u);      // the epilogue WGs have read the previous tile's accumulators
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        accb[(0 * NGT + cw * NG + g) * 128 + wtid] = make_float2(acc[4 * g], acc[4 * g + 1]);
        accb[(1 * NGT + cw * NG + g) * 128 + wtid] = make_float2(acc[4 * g + 2], acc[4 * g + 3]);
      }
      mbar_arrive(accfull);
    }
  } else {                                                // ------------------------------------------------ epilogue warpgroups
    // Warp-private: this warp's row-half-eh accumulators are 32 chunks (one per column group G) of 256 B at stride 1024 B; once the warp has read
    // chunk G (pass 2, after pass 1 has finished with all of them) the same chunk stages the group's dx: [row i of the warp's 8][16 B], 16 B slots
    // rotated by (i + G) so that both the 4-byte writes and the 16-byte read-back are bank-conflict free. The staged rows go out as 512-byte
    // coalesced st.global.v4 rows. No cross-warp synchronisation, no TMA store.
    const int eh = wg - 3, q = lane & 3, i8 = lane >> 2, lr = 16 * warp + 8 * eh + i8;
    const float2* myacc = accb + eh * NGT * 128 + wtid;
    uint8_t* chunk0 = sm + F_ACC + eh * NGT * 1024 + warp * 256;       // chunk G at chunk0 + G * 1024
    uint32_t tl = 0;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x, ++tl) {
      const int r = t * ROWB + lr;
      uint32_t xr[NGT], dq[2][8];
#pragma unroll
      for (int G = 0; G < NGT; ++G) xr[G] = (ABL_EP == 1 ? (uint32_t)G * 0x3c003c00u : ldg32(x + (size_t)r * D + 8 * G + 2 * q));
#pragma unroll
      for (int j = 0; j < 8; ++j) dq[0][j] = (ABL_EP == 1 ? 0x3c003c00u : ldg32(dy + (size_t)r * D + 8 * j + 2 * q));
      const float rs = rstd[r], cc = c1[r];
      mbar_wait(accfull, tl & 1u);
#if ABL_EPINONE
      mbar_arrive(accfree); continue;                    // TIMING ONLY: mainloop + accumulator dump, no epilogue
#endif
      // ---------------------------------------------------------------- pass 1: row sums (half by half, shipped order)
      float ta = 0.f, tb = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float ca = 0.f, cb = 0.f;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
          const int G = h * NG + g;
          const float2 a = myacc[G * 128];
          const float av[2] = {a.x, a.y};
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float gm = gs[8 * G + 2 * q + e];
            const float xh = (e ? bf16hi(xr[G]) : bf16lo(xr[G])) * rs - cc;
            const float w = gm * av[e];
            ca = fmaf(xh, w, ca); cb += w;
          }
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) { ca += __shfl_xor_sync(0xffffffffu, ca, o); cb += __shfl_xor_sync(0xffffffffu, cb, o); }
        if (h == 0) { ta = ca; tb = cb; } else { ta += ca; tb += cb; }
      }
      constexpr float inv = 1.f / D;
      const float ca = ta * inv, cb = tb * inv;
      __syncwarp();
#if ABL_EP == 3
      mbar_arrive(accfree); if (ca == 1234.5f) dx[0] = __float2bfloat16(0.f); continue;
#endif
      // ---------------------------------------------------------------- pass 2: dx = (w - x_hat ca - cb) rstd + dy, staged in the warp's chunks
#pragma unroll
      for (int G = 0; G < NGT; ++G) {
        if ((G & 7) == 0 && G + 8 < NGT) {
#pragma unroll
          for (int j = 0; j < 8; ++j) dq[((G >> 3) + 1) & 1][j] = (ABL_EP == 1 ? 0x3c003c00u : ldg32(dy + (size_t)r * D + 8 * (G + 8 + j) + 2 * q));
        }
        const float2 a = myacc[G * 128];
        const float av[2] = {a.x, a.y};
        const uint32_t dv = dq[(G >> 3) & 1][G & 7];
        float o[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float gm = gs[8 * G + 2 * q + e];
          const float xh = (e ? bf16hi(xr[G]) : bf16lo(xr[G])) * rs - cc;
          o[e] = fmaf(gm * av[e] - fmaf(xh, ca, cb), rs, e ? bf16hi(dv) : bf16lo(dv));
        }
        __syncwarp();                                     // every lane has read chunk G
        *reinterpret_cast<uint32_t*>(chunk0 + G * 1024 + ((i8 + G) & 7) * 16 + 4 * q) = pack_bf16(o[0], o[1]);
      }
      __syncwarp();
      // ---------------------------------------------------------------- read-back: 8 rows x 512 B, lane l = column segment l (16 B)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint4 v = *reinterpret_cast<const uint4*>(chunk0 + lane * 1024 + ((i + lane) & 7) * 16);
        if (ABL_EP != 2 || v.x == 0x12345u) 
        *reinterpret_cast<uint4*>(dx + (size_t)(t * ROWB + 16 * warp + 8 * eh + i) * D + 8 * lane) = v;
      }
      mbar_arrive(accfree);                               // this thread has read its accumulators and its staged rows
    }
  }
}
