// dxn_lnbwd_frozen_epi.cu -- dxn_lnbwd_frozen.cu with a DEDICATED EPILOGUE WARPGROUP (FA3-style): the two consumer warpgroups run only the d_xn mainloop
// (64 rows x 128 columns each, m64n128), dump their fp32 accumulators to shared memory in fragment order ([G][thread] float4, bank-conflict free) and go
// straight on to the next tile's mainloop; a third warpgroup (the epilogue WG, same thread -> row mapping as the consumers) reads both halves back, does the
// LayerNorm backward (row sums need only a quad shuffle: it owns all 256 columns of its rows) + residual, stages dx with stmatrix and TMA-stores it.
// 4 warpgroups = 512 threads, 1 CTA / SM. The per-row sums are accumulated half by half in the shipped order (consumer-0 columns, consumer-1 columns,
// added), so dx is bit-identical to dxn_lnbwd_frozen.cu.  Handshake: accfull (256 arrivals, consumers) / accfree (128 arrivals, epilogue WG).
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
#ifndef DYPRE
#define DYPRE 0
#endif
#ifndef EPI_REGS
#define EPI_REGS 216
#endif
#ifndef CON_REGS
#define CON_REGS 120
#endif
constexpr int D = DW, K2 = 2 * WIDE_N * DW, NW = DW / 2, ROWB = 64, NG = NW / 8, NGT = D / 8;
constexpr int RB = TBK * 2, SBO = 8 * RB;
constexpr int F_A = 0, F_B = ROWB * RB, F_STAGE = F_B + D * RB;
constexpr int F_GAM = NSTAGE * F_STAGE;
constexpr int F_ACC = F_GAM + 4 * D;                       // [32 groups][128 threads] float4
constexpr int F_DXS = F_ACC + NGT * 128 * 16;              // dx staging [4 boxes][64 rows][64 cols] bf16
constexpr int F_BAR = F_DXS + 64 * D * 2;
constexpr int SMEM_BYTES = F_BAR + 128;
static_assert(SMEM_BYTES <= 231424, "shared memory budget");

TMN_DEVI void tma_store_2d(const CUtensorMap* map, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
TMN_DEVI uint64_t dsc_(uint32_t addr) { return smem_desc(addr, 16, SBO, 1); }

extern "C" __global__ void __launch_bounds__(512, 1)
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
  float4* accb = reinterpret_cast<float4*>(sm + F_ACC);
  const int tiles = M / ROWB;
  constexpr int KB = K2 / TBK;
  for (int i = tid; i < D; i += 512) gs[i] = gamma[i];
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    mbar_init(accfull, 256); mbar_init(accfree, 128);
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
    setmaxnreg_dec<CON_REGS>();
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
      if (tl > 0) mbar_wait(accfree, (tl - 1) & 1u);      // the epilogue WG has read the previous tile's accumulators
#pragma unroll
      for (int g = 0; g < NG; ++g) accb[(cw * NG + g) * 128 + wtid] = make_float4(acc[4 * g], acc[4 * g + 1], acc[4 * g + 2], acc[4 * g + 3]);
      mbar_arrive(accfull);
    }
  } else {                                                // ------------------------------------------------ epilogue warpgroup
    setmaxnreg_inc<EPI_REGS>();
    const int q = lane & 3, lr = 16 * warp + (lane >> 2);
    const int smi = lane >> 3, smrow = 16 * warp + 8 * (smi & 1) + (lane & 7);
    uint8_t* dxs = sm + F_DXS;
    uint32_t tl = 0;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x, ++tl) {
      const int r0 = t * ROWB + lr, r1 = r0 + 8;
      uint32_t xr0[NGT], xr1[NGT];
#pragma unroll
      for (int G = 0; G < NGT; ++G) {
        const int c = 8 * G + 2 * q;
        xr0[G] = ldg32(x + (size_t)r0 * D + c); xr1[G] = ldg32(x + (size_t)r1 * D + c);
      }
#if DYPRE
      uint32_t dr0[NGT], dr1[NGT];
#pragma unroll
      for (int G = 0; G < NGT; ++G) {
        const int c = 8 * G + 2 * q;
        dr0[G] = ldg32(dy + (size_t)r0 * D + c); dr1[G] = ldg32(dy + (size_t)r1 * D + c);
      }
#endif
      const float rs0 = rstd[r0], rs1 = rstd[r1], cc0 = c1[r0], cc1 = c1[r1];
      mbar_wait(accfull, tl & 1u);
#if ABL_EPINONE
      mbar_arrive(accfree); continue;                    // TIMING ONLY: mainloop + accumulator dump, no epilogue
#endif
      // ---------------------------------------------------------------- pass 1: row sums (half by half, shipped order)
      float ta0 = 0.f, tb0 = 0.f, ta1 = 0.f, tb1 = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float ca0 = 0.f, cb0 = 0.f, ca1 = 0.f, cb1 = 0.f;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
          const int G = h * NG + g;
          const float4 a = accb[G * 128 + wtid];
          const float av0[2] = {a.x, a.y}, av1[2] = {a.z, a.w};
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float gm = gs[8 * G + 2 * q + e];
            const float xh0 = (e ? bf16hi(xr0[G]) : bf16lo(xr0[G])) * rs0 - cc0, xh1 = (e ? bf16hi(xr1[G]) : bf16lo(xr1[G])) * rs1 - cc1;
            const float w0 = gm * av0[e], w1 = gm * av1[e];
            ca0 = fmaf(xh0, w0, ca0); cb0 += w0; ca1 = fmaf(xh1, w1, ca1); cb1 += w1;
          }
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          ca0 += __shfl_xor_sync(0xffffffffu, ca0, o); cb0 += __shfl_xor_sync(0xffffffffu, cb0, o);
          ca1 += __shfl_xor_sync(0xffffffffu, ca1, o); cb1 += __shfl_xor_sync(0xffffffffu, cb1, o);
        }
        if (h == 0) { ta0 = ca0; tb0 = cb0; ta1 = ca1; tb1 = cb1; }
        else { ta0 += ca0; tb0 += cb0; ta1 += ca1; tb1 += cb1; }
      }
      constexpr float inv = 1.f / D;
      const float ca0 = ta0 * inv, cb0 = tb0 * inv, ca1 = ta1 * inv, cb1 = tb1 * inv;
      // ---------------------------------------------------------------- pass 2: dx = (w - x_hat ca - cb) rstd + dy
      if (wtid == 0) tma_store_wait_read<0>();            // the previous tile's dx store has read the staging tile
      named_bar_sync(1, 128);
      uint32_t pend0 = 0, pend1 = 0;
#if DYPRE
#define DY0(G, j) dr0[G]
#define DY1(G, j) dr1[G]
#else
#define DY0(G, j) d0[j]
#define DY1(G, j) d1[j]
#endif
#pragma unroll
      for (int G0 = 0; G0 < NGT; G0 += 8) {
#if !DYPRE
        uint32_t d0[8], d1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = 8 * (G0 + j) + 2 * q;
          d0[j] = ldg32(dy + (size_t)r0 * D + c); d1[j] = ldg32(dy + (size_t)r1 * D + c);
        }
#endif
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int G = G0 + j;
          const float4 a = accb[G * 128 + wtid];
          const float av0[2] = {a.x, a.y}, av1[2] = {a.z, a.w};
          float o0[2], o1[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float gm = gs[8 * G + 2 * q + e];
            const float xh0 = (e ? bf16hi(xr0[G]) : bf16lo(xr0[G])) * rs0 - cc0, xh1 = (e ? bf16hi(xr1[G]) : bf16lo(xr1[G])) * rs1 - cc1;
            o0[e] = fmaf(gm * av0[e] - fmaf(xh0, ca0, cb0), rs0, e ? bf16hi(DY0(G, j)) : bf16lo(DY0(G, j)));
            o1[e] = fmaf(gm * av1[e] - fmaf(xh1, ca1, cb1), rs1, e ? bf16hi(DY1(G, j)) : bf16lo(DY1(G, j)));
          }
          if ((j & 1) == 0) { pend0 = pack_bf16(o0[0], o0[1]); pend1 = pack_bf16(o1[0], o1[1]); }
          else {
            const int col = 8 * (2 * (G >> 1) + (smi >> 1));
            stsm_x4(smem_u32(dxs) + (col >> 6) * 8192 + swz128((uint32_t)smrow, (uint32_t)((col & 63) * 2)),
                    pend0, pend1, pack_bf16(o0[0], o0[1]), pack_bf16(o1[0], o1[1]));
          }
        }
      }
      mbar_arrive(accfree);                               // every accumulator of this tile has been read
      fence_proxy_async();
      named_bar_sync(1, 128);
      if (wtid == 0) {
        for (int cb = 0; cb < D / 64; ++cb) tma_store_2d(&mDX, dxs + cb * 8192, 64 * cb, t * ROWB);
        tma_store_commit();
      }
    }
    if (wtid == 0) tma_store_wait_all();
  }
}
