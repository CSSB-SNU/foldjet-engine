// PairformerBlock TRAINING Boundary D kernel for H100 (sm_90a), d_pair 128, bf16:
// Fuses the ending-node TriangleAttention TAIL (using saved g2) with the pair TRANSITION forward (n=4, H=512):
//
//   z   = bf16( y1 + (sigmoid(g2) o o2) Wo2^T )                  = tri_tail_sm90<false, true>, tr=1 (o2/g2 transposed)
//   xn  = bf16( LN(z) )                                          (saved for Transition backward, with rstd_tr, c1_tr)
//   out = bf16( z + Ws ( bf16( silu(xn Wa^T) o (xn Wb^T) ) ) )   = transition_fwd_fused (n=4, d=128)
//
// Eliminates the full 151 MB (L=768) HBM read of z between Ending TriAttn Tail and Pair Transition, and overlaps
// Ending Tail HBM reads with Transition WGMMA compute in a 3-warpgroup (1 PWG + 2 CWG, 0-spill) KDA async pipeline.
// Serves BOTH BF16/H16 and FP8 (FJE_TRIATTN_FP8=1) Full PairformerBlock training!
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
#include "_pdl.cuh"
using namespace sm90;

namespace td_tr {
constexpr int C = 128, HT = 16384, AB_B = 32768;
constexpr int NCH = 8, NCW = 2, NSLOT = 2, NTHR = (NCW + 1) * 128;

constexpr int F_AB = 0;                                // 2 * 32,768 = 65,536 (Transition [Wa_j; Wb_j] ring)
constexpr int F_WS = F_AB + NSLOT * AB_B;              // 65,536 + 32,768 = 98,304 (Transition Ws^T_j ring)
constexpr int F_WO = F_WS + NSLOT * HT;                // 98,304 + 32,768 = 131,072 (Ending Wo2 resident)
constexpr int F_Y1 = F_WO + AB_B;                      // 131,072 + 32,768 = 163,840 (y1 -> z -> out)
constexpr int F_O2 = F_Y1 + NCW * HT;                  // 163,840 + 32,768 = 196,608 (o2 -> xn_tr)
constexpr int F_G2 = F_O2 + NCW * HT;                  // 196,608 + 32,768 = 229,376 (g2)
constexpr int F_LN = F_G2 + NCW * HT;                  // 229,376 + 1,024 = 230,400 (tgw, tgb)
constexpr int F_BAR = F_LN + 2 * C * 4;                // 230,400
constexpr int B_WO_FULL = F_BAR;
constexpr int B_Y_FULL = B_WO_FULL + 8;
constexpr int B_Y_EMPTY = B_Y_FULL + 8 * NCW;
constexpr int B_OG_FULL = B_Y_EMPTY + 8 * NCW;
constexpr int B_OG_EMPTY = B_OG_FULL + 8 * NCW;
constexpr int B_AB_FULL = B_OG_EMPTY + 8 * NCW;
constexpr int B_AB_EMPTY = B_AB_FULL + 8 * NSLOT;
constexpr int B_WS_FULL = B_AB_EMPTY + 8 * NSLOT;
constexpr int B_WS_EMPTY = B_WS_FULL + 8 * NSLOT;
constexpr int NBAR = 1 + 4 * NCW + 4 * NSLOT;          // 17
constexpr int SMEM = F_BAR + NBAR * 8;                 // 230,536 <= 232,448
static_assert(SMEM <= 232448, "tail_transition_train shared memory budget");
static_assert(F_Y1 % 1024 == 0 && F_O2 % 1024 == 0 && F_G2 % 1024 == 0 && F_WO % 1024 == 0, "128B-swizzled tiles");

template <class... M>
__device__ __forceinline__ void pfTmaps(const M*... m) {
  const void* const ms[] = {static_cast<const void*>(m)...};
#pragma unroll
  for (const void* x : ms) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory");
  }
}

__device__ __forceinline__ float sigmoid_t(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float bflo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ float2 ldsF2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}

__device__ __forceinline__ void wait_sleep(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWS_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WS_%=;\n}\n"
               :: "r"(bar), "r"(ph), "r"(1000000) : "memory");
}

__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ uint64_t l2_evict_last() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void load_2d_h(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}

__device__ __forceinline__ void load_4d_h(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

__device__ __forceinline__ void store_2d_h(const void* map, uint32_t src, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
}

__device__ __forceinline__ void l2pf4d(const void* map, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];\n"
               :: "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}

__device__ __forceinline__ void stg_cs(float* p, float v) {
  asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float4 ln_frag_128_smem_exact(uint32_t (&af)[8][4], uint32_t sg, uint32_t sb, int t4, float eps) {
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    s0 += (bflo(af[kb][0]) + bfhi(af[kb][0])) + (bflo(af[kb][2]) + bfhi(af[kb][2]));
    s1 += (bflo(af[kb][1]) + bfhi(af[kb][1])) + (bflo(af[kb][3]) + bfhi(af[kb][3]));
  }
  const float mu0 = quad_sum(s0) * (1.f / 128.f);
  const float mu1 = quad_sum(s1) * (1.f / 128.f);
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float d;
    d = bflo(af[kb][0]) - mu0; v0 += d * d; d = bfhi(af[kb][0]) - mu0; v0 += d * d;
    d = bflo(af[kb][2]) - mu0; v0 += d * d; d = bfhi(af[kb][2]) - mu0; v0 += d * d;
    d = bflo(af[kb][1]) - mu1; v1 += d * d; d = bfhi(af[kb][1]) - mu1; v1 += d * d;
    d = bflo(af[kb][3]) - mu1; v1 += d * d; d = bfhi(af[kb][3]) - mu1; v1 += d * d;
  }
  const float r0 = rsqrtf(quad_sum(v0) * (1.f / 128.f) + eps);
  const float r1 = rsqrtf(quad_sum(v1) * (1.f / 128.f) + eps);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int k = 16 * kb + 8 * hf + 2 * t4;
      const float2 gm = ldsF2(sg + 4 * k);
      const float2 bt = ldsF2(sb + 4 * k);
      const uint32_t a = af[kb][2 * hf], c = af[kb][2 * hf + 1];
      af[kb][2 * hf] = pack2(fmaf((bflo(a) - mu0) * r0, gm.x, bt.x), fmaf((bfhi(a) - mu0) * r0, gm.y, bt.y));
      af[kb][2 * hf + 1] = pack2(fmaf((bflo(c) - mu1) * r1, gm.x, bt.x), fmaf((bfhi(c) - mu1) * r1, gm.y, bt.y));
    }
  }
  return make_float4(mu0, r0, mu1, r1);
}
}  // namespace td_tr

__global__ void __launch_bounds__(td_tr::NTHR, 1) tail_transition_train_sm90(
    const __grid_constant__ CUtensorMap my1,      // y1 [M][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mo2,      // o2 4D (c, j, i, b), box (64, 64, 1, 1) (transposed frame)
    const __grid_constant__ CUtensorMap mg2,      // g2 4D (c, j, i, b), box (64, 64, 1, 1) (transposed frame)
    const __grid_constant__ CUtensorMap mwo,      // Wo2 [128][128] bf16, box (64, 128)
    const __grid_constant__ CUtensorMap mwa,      // Wa [512][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mwb,      // Wb [512][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mwst,     // Ws^T [512][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mz,       // saved z [M][128] bf16, box (64, 64) (store)
    const __grid_constant__ CUtensorMap mxn_tr,   // saved xn_tr [M][128] bf16, box (64, 64) (store)
    const __grid_constant__ CUtensorMap mout,     // out [M][128] bf16, box (64, 64) (store)
    const float* __restrict__ tgw, const float* __restrict__ tgb,
    float* __restrict__ rstd_tr,                  // [M] fp32
    float* __restrict__ c1_tr,                    // [M] fp32 (= mean_tr * rstd_tr)
    int L, int tiles, float eps_tr) {
  using namespace td_tr;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (tid == 0 && (su & 1023u) != 0) __trap();

  const int passes = (tiles + NCW - 1) / NCW;
  const int first = (int)blockIdx.x, stride = (int)gridDim.x;
  const int nIter = first < passes ? (passes - first + stride - 1) / stride : 0;

  if (tid < C) {
    float* lns = reinterpret_cast<float*>(sm + F_LN);
    lns[tid] = tgw[tid];
    lns[C + tid] = tgb[tid];
  }

  if (tid == 0) {
    pfTmaps(&my1, &mo2, &mg2, &mwo, &mwa, &mwb, &mwst, &mz, &mxn_tr, &mout);
    bar_init(reinterpret_cast<uint64_t*>(sm + B_WO_FULL), 1);
    for (int c = 0; c < NCW; ++c) {
      bar_init(reinterpret_cast<uint64_t*>(sm + B_Y_FULL + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_Y_EMPTY + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_OG_FULL + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_OG_EMPTY + 8 * c), 1);
    }
    for (int s = 0; s < NSLOT; ++s) {
      bar_init(reinterpret_cast<uint64_t*>(sm + B_AB_FULL + 8 * s), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_AB_EMPTY + 8 * s), NCW);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_WS_FULL + 8 * s), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_WS_EMPTY + 8 * s), NCW);
    }
    bar_init_fence();
    // Wo2 is ready before Ending TriAttn Core -> load before PDL wait!
    const uint64_t pol_w = l2_evict_last();
    expect_tx(su + B_WO_FULL, AB_B);
    load_2d_h(&mwo, su + F_WO, su + B_WO_FULL, 0, 0, pol_w);
    load_2d_h(&mwo, su + F_WO + 16384, su + B_WO_FULL, 64, 0, pol_w);
  }
  __syncthreads();

  auto tileOf = [&](int it, int cw) { return min(NCW * (first + it * stride) + cw, tiles - 1); };

  if (wg == 0) {
    reg_dealloc<40>();
    if (warp == 0 && lane == 0) {
      // y1 was produced before Ending TriAttn Core -> no PDL wait needed!
      const uint64_t pol_s = l2_evict_first();
      for (int it = 0; it < nIter; ++it) {
        for (int cw = 0; cw < NCW; ++cw) {
          if (it > 0) wait_sleep(su + B_Y_EMPTY + 8 * cw, (uint32_t)((it - 1) & 1));
          const int t = tileOf(it, cw);
          expect_tx(su + B_Y_FULL + 8 * cw, HT);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            load_2d_h(&my1, su + F_Y1 + cw * HT + kh * 8192, su + B_Y_FULL + 8 * cw, kh * 64, t * 64, pol_s);
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      // o2 is produced by Ending TriAttn Core -> PDL wait here!
      fjepdl::wait();
      const uint64_t pol_s = l2_evict_first();
      for (int it = 0; it < nIter; ++it) {
        for (int cw = 0; cw < NCW; ++cw) {
          if (it > 0) wait_sleep(su + B_OG_EMPTY + 8 * cw, (uint32_t)((it - 1) & 1));
          const int t = tileOf(it, cw);
          int i, j0, b;
          pair_coord(t * 64, L, i, j0, b);
          expect_tx(su + B_OG_FULL + 8 * cw, 2 * HT);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            load_4d_h(&mo2, su + F_O2 + cw * HT + kh * 8192, su + B_OG_FULL + 8 * cw, kh * 64, j0, i, b, pol_s);
            load_4d_h(&mg2, su + F_G2 + cw * HT + kh * 8192, su + B_OG_FULL + 8 * cw, kh * 64, j0, i, b, pol_s);
          }
          if (it + 1 < nIter) {
            int in_, jn, bn;
            pair_coord(tileOf(it + 1, cw) * 64, L, in_, jn, bn);
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
              l2pf4d(&mo2, kh * 64, jn, in_, bn);
              l2pf4d(&mg2, kh * 64, jn, in_, bn);
            }
          }
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint64_t pol_w = l2_evict_last();
      const uint32_t total = (uint32_t)nIter * NCH;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w & 1u);
        const uint32_t u = w >> 1;
        if (u > 0) wait_sleep(su + B_AB_EMPTY + 8 * s, (u - 1) & 1);
        const int j = (int)(w & 7u);
        const uint32_t dst = su + F_AB + s * AB_B;
        expect_tx(su + B_AB_FULL + 8 * s, AB_B);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          load_2d_h(&mwa, dst + c * 16384, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
          load_2d_h(&mwb, dst + c * 16384 + 8192, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
        }
      }
    } else if (warp == 3 && lane == 0) {
      const uint64_t pol_w = l2_evict_last();
      const uint32_t total = (uint32_t)nIter * NCH;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w & 1u);
        const uint32_t u = w >> 1;
        if (u > 0) wait_sleep(su + B_WS_EMPTY + 8 * s, (u - 1) & 1);
        const int j = (int)(w & 7u);
        const uint32_t dst = su + F_WS + s * HT;
        expect_tx(su + B_WS_FULL + 8 * s, HT);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          load_2d_h(&mwst, dst + c * 8192, su + B_WS_FULL + 8 * s, c * 64, j * 64, pol_w);
        }
      }
    }
    __syncwarp();
    return;
  }

  // ------------------------------------------------------------------------------- consumer warpgroups
  reg_alloc<232>();
  const uint64_t pol_st = l2_evict_first();
  const int cw = wg - 1, wtid = tid & 127, w4 = wtid >> 5, t4 = lane & 3;
  const uint32_t uY = su + F_Y1 + cw * HT;
  const uint32_t uO = su + F_O2 + cw * HT;
  const uint32_t uG = su + F_G2 + cw * HT;
  const int lrow = 16 * w4 + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;

  auto at = [&](uint32_t base, int kb) __attribute__((always_inline)) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };

  const uint64_t dWo = desc_k128(su + F_WO);
  const uint64_t dAB = desc_k128(su + F_AB);
  const uint64_t dW2 = gdesc(su + F_WS, 8192, 1024, 1);

  wait(su + B_WO_FULL, 0);

  for (int it = 0; it < nIter; ++it) {
    const int tIdx = NCW * (first + it * stride) + cw;
    const bool valid = tIdx < tiles;
    const int t = valid ? tIdx : tiles - 1;
    const uint32_t it_ph = (uint32_t)(it & 1);

    // =========================================================================
    // STAGE 1: Ending TriAttn Tail: z = bf16(y1 + (sigmoid(g2) o o2) @ Wo2^T)
    // =========================================================================
    float accP[64];
    float accG[64];
    {
      uint32_t ua[8][4];
      wait(su + B_OG_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t ga[4], oa[4];
        ldsm_x4(at(uG, kb), ga);
        ldsm_x4(at(uO, kb), oa);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 gv = bf2f(ga[e]);
          const float2 ov = bf2f(oa[e]);
          ua[kb][e] = pack2(td_tr::sigmoid_t(gv.x) * ov.x, td_tr::sigmoid_t(gv.y) * ov.y);
        }
      }
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, ua[ks], desc_off(dWo, (uint32_t)((ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();
      // Wait for y1 while Wo2 WGMMA is in flight!
      wait(su + B_Y_FULL + 8 * cw, it_ph);
      wg_wait<0>();
      fence_regs(accP);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) fence_regs(ua[ks]);
    }

    // z = bf16(y1 + accP), stage z over uY and issue TMA store to mz (uY keeps z for final residual!)
    uint32_t af[8][4];
#pragma unroll
    for (int gb = 0; gb < 8; gb += 4) {
      uint32_t xr[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ldsm_x4(at(uY, gb + u), xr[u]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kb = gb + u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 4 * (2 * kb + (e >> 1)) + 2 * (e & 1);
          af[kb][e] = pack2(fmaf(accP[ai], 1.f, bflo(xr[u][e])), fmaf(accP[ai + 1], 1.f, bfhi(xr[u][e])));
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) stsm_x4(at(uY, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
    }
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&mz, uY + kh * 8192, kh * 64, t * 64, pol_st);
      bulk_commit();
    }

    // =========================================================================
    // STAGE 2: Pair Transition Forward (KDA async pipeline, 0 bar.sync 5/6)
    // =========================================================================
    {
      const float4 st_tr = td_tr::ln_frag_128_smem_exact(af, su + F_LN, su + F_LN + 512, t4, eps_tr);
      if (t4 == 0 && valid) {
        const int rA = t * 64 + 16 * w4 + (lane >> 2);
        const int rB = rA + 8;
        stg_cs(rstd_tr + rA, st_tr.y);
        stg_cs(c1_tr + rA, st_tr.x * st_tr.y);
        stg_cs(rstd_tr + rB, st_tr.w);
        stg_cs(c1_tr + rB, st_tr.z * st_tr.w);
      }
    }

    uint32_t fh[4][4];
    auto issueExpand = [&](int j) __attribute__((always_inline)) {
      const int s = j & 1;
      wait(su + B_AB_FULL + 8 * s, (uint32_t)((j >> 1) & 1));
      fence_regs(accP);
      fence_regs(accG);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accG, af[ks], desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();
    };

    issueExpand(0);

    // Stage xn_tr into uO and issue TMA store WHILE expand(0) is in flight!
    // (named_sync above already synced all 128 threads after ldsm_x4 on uO!)
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) stsm_x4(at(uO, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&mxn_tr, uO + kh * 8192, kh * 64, t * 64, pol_st);
      bulk_commit();
    }

#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      const int s = j & 1;
      if (j > 0) {
        wg_wait<1>();
        fence_regs(accP);
        if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((j - 1) & 1));
      }
      wg_wait<0>();
      fence_regs(accG);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * s);

      if (j == 1 && wtid == 0) {
        bulk_wait_read<0>();
        arrive(su + B_OG_EMPTY + 8 * cw);
      }

#pragma unroll
      for (int g = 0; g < 8; ++g) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int e = 4 * g + 2 * r;
          fh[g >> 1][2 * (g & 1) + r] = pack2(
              accG[e] * td_tr::sigmoid_t(accG[e]) * accG[e + 32],
              accG[e + 1] * td_tr::sigmoid_t(accG[e + 1]) * accG[e + 33]);
        }
      }

      wait(su + B_WS_FULL + 8 * s, (uint32_t)((j >> 1) & 1));
      fence_regs(accP);
      wg_fence();
      const uint64_t bd = desc_off(dW2, (uint32_t)(s * HT));
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_rs_n128<1>(accP, fh[ks], desc_off(bd, (uint32_t)(ks * 2048)), (j > 0 || ks > 0) ? 1u : 0u);
      }
      wg_commit();

      if (j + 1 < NCH) {
        issueExpand(j + 1);
      }
    }
    wg_wait<0>();
    fence_regs(accP);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) fence_regs(fh[ks]);
    if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((NCH - 1) & 1));

    // out = bf16(z + accP) in place over z in uY, one TMA store
#pragma unroll
    for (int gb = 0; gb < 8; gb += 4) {
      uint32_t xr[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ldsm_x4(at(uY, gb + u), xr[u]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int gp = gb + u;
        const int g0 = 2 * gp, g1 = 2 * gp + 1;
        xr[u][0] = pack2(bflo(xr[u][0]) + accP[4 * g0 + 0], bfhi(xr[u][0]) + accP[4 * g0 + 1]);
        xr[u][1] = pack2(bflo(xr[u][1]) + accP[4 * g0 + 2], bfhi(xr[u][1]) + accP[4 * g0 + 3]);
        xr[u][2] = pack2(bflo(xr[u][2]) + accP[4 * g1 + 0], bfhi(xr[u][2]) + accP[4 * g1 + 1]);
        xr[u][3] = pack2(bflo(xr[u][3]) + accP[4 * g1 + 2], bfhi(xr[u][3]) + accP[4 * g1 + 3]);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) stsm_x4(at(uY, gb + u), xr[u][0], xr[u][1], xr[u][2], xr[u][3]);
    }
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&mout, uY + kh * 8192, kh * 64, t * 64, pol_st);
      bulk_commit();
    }
    if (wtid == 0) {
      bulk_wait_read<0>();
      arrive(su + B_Y_EMPTY + 8 * cw);
    }
  }
  if (wtid == 0) bulk_wait<0>();
}

// ------------------------------------------------------------------------------------------------------------ host
namespace {
template <int R>
CUtensorMap make_map_p(const void* base, const uint64_t (&dims)[R], const uint64_t (&strides_el)[R - 1],
                       const uint32_t (&box)[R], CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p, const char* what) {
  alignas(64) CUtensorMap m{};
  uint64_t gstride[R > 1 ? R - 1 : 1];
  for (int i = 0; i < R - 1; ++i) gstride[i] = strides_el[i] * 2ull;
  uint32_t estride[R];
  for (int i = 0; i < R; ++i) estride[i] = 1;
  uint64_t gdim[R];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) { gdim[i] = dims[i]; bdim[i] = box[i]; }
  static thread_local bool ctx_ok = false;
  if (!ctx_ok) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaSetDevice(dev)); ctx_ok = true; }
  CUresult r = tma_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base), gdim, gstride, bdim, estride,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(", what, ") failed: ", (int)r);
  return m;
}
CUtensorMap map2_w(const void* p, uint64_t cols, uint64_t rows, uint32_t box_cols, uint32_t box_rows, const char* what) {
  return make_map_p<2>(p, {cols, rows}, {cols}, {box_cols, box_rows}, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B, what);
}
CUtensorMap map2_s(const void* p, uint64_t cols, uint64_t rows, uint32_t box_cols, uint32_t box_rows, const char* what) {
  return make_map_p<2>(p, {cols, rows}, {cols}, {box_cols, box_rows}, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, what);
}
CUtensorMap map4_t(const void* p, uint64_t L, uint64_t B, const char* what) {
  return make_map_p<4>(p, {128, L, L, B}, {L * 128, 128, L * L * 128}, {64, 64, 1, 1},
                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, what);
}
}  // namespace

std::vector<torch::Tensor> tail_transition_train(
    torch::Tensor y1, torch::Tensor o2, torch::Tensor g2, torch::Tensor wo2,
    torch::Tensor wa, torch::Tensor wb, torch::Tensor wst,
    torch::Tensor tgw, torch::Tensor tgb,
    int64_t L, double eps_tr, bool pdl) {
  TORCH_CHECK(y1.is_cuda() && y1.scalar_type() == at::kBFloat16 && y1.is_contiguous() && y1.dim() == 4 && y1.size(3) == 128,
              "y1: contiguous bf16 [B, L, L, 128]");
  const int64_t B = y1.size(0);
  TORCH_CHECK(y1.size(1) == L && y1.size(2) == L && L % 64 == 0, "y1: square L multiple of 64");
  const int64_t M = B * L * L;
  TORCH_CHECK(M % 64 == 0 && M < (1ll << 31), "M must be a multiple of 64 and fit in int32");
  TORCH_CHECK(o2.is_cuda() && o2.scalar_type() == at::kBFloat16 && o2.is_contiguous() && o2.numel() == y1.numel(), "o2: contiguous bf16 like y1");
  TORCH_CHECK(g2.is_cuda() && g2.scalar_type() == at::kBFloat16 && g2.is_contiguous() && g2.numel() == y1.numel(), "g2: contiguous bf16 like y1");
  TORCH_CHECK(wo2.is_cuda() && wo2.scalar_type() == at::kBFloat16 && wo2.is_contiguous() && wo2.numel() == 128 * 128, "wo2 [128, 128] bf16");
  TORCH_CHECK(wa.is_cuda() && wa.scalar_type() == at::kBFloat16 && wa.is_contiguous() && wa.sizes() == at::IntArrayRef({512, 128}), "wa [512, 128] bf16");
  TORCH_CHECK(wb.is_cuda() && wb.scalar_type() == at::kBFloat16 && wb.is_contiguous() && wb.sizes() == at::IntArrayRef({512, 128}), "wb [512, 128] bf16");
  TORCH_CHECK(wst.is_cuda() && wst.scalar_type() == at::kBFloat16 && wst.is_contiguous() && wst.sizes() == at::IntArrayRef({512, 128}), "wst [512, 128] bf16");
  TORCH_CHECK(tgw.is_cuda() && tgw.scalar_type() == at::kFloat && tgw.is_contiguous() && tgw.numel() == 128, "tgw fp32 [128]");
  TORCH_CHECK(tgb.is_cuda() && tgb.scalar_type() == at::kFloat && tgb.is_contiguous() && tgb.numel() == 128, "tgb fp32 [128]");

  auto out = torch::empty_like(y1);
  auto z = torch::empty({M, 128}, y1.options());
  auto xn_tr = torch::empty({M, 128}, y1.options());
  auto rstd_tr = torch::empty({M}, y1.options().dtype(at::kFloat));
  auto c1_tr = torch::empty({M}, y1.options().dtype(at::kFloat));

  const int tiles = (int)(M / 64);
  const int passes = (tiles + td_tr::NCW - 1) / td_tr::NCW;
  const int grid = std::min(passes, num_sms((int)y1.get_device()));

  const CUtensorMap my1 = map2_s(y1.data_ptr(), 128, (uint64_t)M, 64, 64, "y1");
  const CUtensorMap mo2 = map4_t(o2.data_ptr(), (uint64_t)L, (uint64_t)B, "o2");
  const CUtensorMap mg2 = map4_t(g2.data_ptr(), (uint64_t)L, (uint64_t)B, "g2");
  const CUtensorMap mwo = map2_w(wo2.data_ptr(), 128, 128, 64, 128, "wo2");
  const CUtensorMap mwa = map2_w(wa.data_ptr(), 128, 512, 64, 64, "wa");
  const CUtensorMap mwb = map2_w(wb.data_ptr(), 128, 512, 64, 64, "wb");
  const CUtensorMap mwst = map2_w(wst.data_ptr(), 128, 512, 64, 64, "wst");
  const CUtensorMap mz = map2_s(z.data_ptr(), 128, (uint64_t)M, 64, 64, "z");
  const CUtensorMap mxn_tr = map2_s(xn_tr.data_ptr(), 128, (uint64_t)M, 64, 64, "xn_tr");
  const CUtensorMap mout = map2_s(out.data_ptr(), 128, (uint64_t)M, 64, 64, "out");

  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(tail_transition_train_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, td_tr::SMEM));
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(fjepdl::launch(pdl, tail_transition_train_sm90, dim3(grid), dim3(td_tr::NTHR), td_tr::SMEM, st,
      my1, mo2, mg2, mwo, mwa, mwb, mwst, mz, mxn_tr, mout,
      tgw.data_ptr<float>(), tgb.data_ptr<float>(),
      rstd_tr.data_ptr<float>(), c1_tr.data_ptr<float>(),
      (int)L, tiles, (float)eps_tr));
  C10_CUDA_CHECK(cudaGetLastError());

  return {out, z, xn_tr, rstd_tr, c1_tr};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tail_transition_train", &tail_transition_train,
        "sm90 PairformerBlock training Boundary D (KDA 0-spill): Ending TriAttn tail + Pair Transition forward, bf16, d_pair 128",
        py::arg("y1"), py::arg("o2"), py::arg("g2"), py::arg("wo2"),
        py::arg("wa"), py::arg("wb"), py::arg("wst"),
        py::arg("tgw"), py::arg("tgb"),
        py::arg("L"), py::arg("eps_tr"), py::arg("pdl") = true);
}
