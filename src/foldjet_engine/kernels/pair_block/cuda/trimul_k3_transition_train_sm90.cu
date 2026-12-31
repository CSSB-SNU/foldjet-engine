// PairformerBlock training boundary kernel for H100 (sm_90a), d_pair 128, bf16:
// Bidirectional TriangleMultiplication output projection + residual (save_k3) fused with Pair Transition forward (n=4, H=512).
//
// Architecture v2 (sm_90a, 0-spill):
//   - 3 warpgroups (384 threads): WG 0 = 4-warp async TMA producer (X, TRI, AB/Wo ring, Ws^T ring); WG 1..2 = 2 consumers (64 rows each)
//   - Dynamic register reallocation: reg_dealloc<40> (producer) / reg_alloc<232> (consumers) -> 0B stack frame, 0B spill stores/loads
//   - Resident Wg (32 KB) + SMEM-staged LayerNorm params (gi, bi, tgw, tgb, 2 KB)
//   - L2::evict_first on streaming reads (x, tri) and write-only TMA outputs (xn_tm, y, xn_tr, out); L2::evict_last on weights; st.global.cs on fp32 stats
//   - Overlapped LN_in(x) under Wo (16 WGMMAs), overlapped xn_tm TMA store under Wg, overlapped xn_tr TMA store under expand(0)
//   - Early TRI prefetch at j == 1, strict warpgroup turns (bar.sync 5/6, 256) in Transition, single-thread (wtid == 0) empty-barrier arrivals
//
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
using namespace sm90;

namespace tmtr {
constexpr int HT = 16384, AB_B = 32768, TRI_B = 32768;
constexpr int NCH = 8, NCW = 2, NSLOT = 2, NTHR = (NCW + 1) * 128;
constexpr int AB_PER_TILE = 2 + NCH;  // 2 x 32KB for Wo + 8 x 32KB for [Wa_j; Wb_j] = 10

// Shared memory layout (231,560 B <= 232,448 B):
//   [0 .. 65536)      : 2-slot AB/Wo ring (2 x 32 KB)
//   [65536 .. 98304)  : 2-slot Ws^T ring (2 x 16 KB)
//   [98304 .. 131072) : Resident Wg (32 KB)
//   [131072 .. 163840): X buffers (2 x 16 KB, reused for y and out)
//   [163840 .. 229376): TRI buffers (2 x 32 KB; once fx is in regs, +0 stages xn_tm and +16384 stages xn_tr)
//   [229376 .. 231424): LN params gi, bi, tgw, tgb (4 x 128 x 4 B = 2048 B)
//   [231424 .. 231560): 17 mbarriers (136 B)
constexpr int F_AB = 0;
constexpr int F_WS = F_AB + NSLOT * AB_B;
constexpr int F_WG = F_WS + NSLOT * HT;
constexpr int F_X = F_WG + AB_B;
constexpr int F_TRI = F_X + NCW * HT;
constexpr int F_LN = F_TRI + NCW * TRI_B;
constexpr int F_BAR = F_LN + 4 * 128 * 4;
constexpr int B_WG_FULL = F_BAR;
constexpr int B_P_FULL = B_WG_FULL + 8;
constexpr int B_P_EMPTY = B_P_FULL + 8 * NCW;
constexpr int B_TRI_FULL = B_P_EMPTY + 8 * NCW;
constexpr int B_TRI_EMPTY = B_TRI_FULL + 8 * NCW;
constexpr int B_AB_FULL = B_TRI_EMPTY + 8 * NCW;
constexpr int B_AB_EMPTY = B_AB_FULL + 8 * NSLOT;
constexpr int B_WS_FULL = B_AB_EMPTY + 8 * NSLOT;
constexpr int B_WS_EMPTY = B_WS_FULL + 8 * NSLOT;
constexpr int NBAR = 1 + 4 * NCW + 4 * NSLOT;  // 17
constexpr int SMEM = F_BAR + NBAR * 8;
static_assert(SMEM <= 232448, "trimul_k3_transition_train shared memory budget");
static_assert(F_X % 1024 == 0 && F_TRI % 1024 == 0 && F_WG % 1024 == 0, "128B-swizzled tiles");

__device__ __forceinline__ float sigmoid_t(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

template <int N>
__device__ __forceinline__ void initF(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) d[i] = 0.f;
}

__device__ __forceinline__ float bflo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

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

__device__ __forceinline__ void load_3d_h(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}

__device__ __forceinline__ void store_2d_h(const void* map, uint32_t src, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
}

__device__ __forceinline__ void stg_cs(float* p, float v) {
  asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

// Fragment LayerNorm over K = 256 channels (KS = 16), gamma/beta via L1 __ldg.
__device__ __forceinline__ float4 ln_frag_256(uint32_t (&af)[16][4], const float* __restrict__ gm_p,
                                              const float* __restrict__ bt_p, int t4, float eps) {
  constexpr float invC = 1.f / 256.f;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 16; ++kb) {
    s0 += (bflo(af[kb][0]) + bfhi(af[kb][0])) + (bflo(af[kb][2]) + bfhi(af[kb][2]));
    s1 += (bflo(af[kb][1]) + bfhi(af[kb][1])) + (bflo(af[kb][3]) + bfhi(af[kb][3]));
  }
  const float mu0 = quad_sum(s0) * invC;
  const float mu1 = quad_sum(s1) * invC;
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 16; ++kb) {
    float d;
    d = bflo(af[kb][0]) - mu0; v0 += d * d; d = bfhi(af[kb][0]) - mu0; v0 += d * d;
    d = bflo(af[kb][2]) - mu0; v0 += d * d; d = bfhi(af[kb][2]) - mu0; v0 += d * d;
    d = bflo(af[kb][1]) - mu1; v1 += d * d; d = bfhi(af[kb][1]) - mu1; v1 += d * d;
    d = bflo(af[kb][3]) - mu1; v1 += d * d; d = bfhi(af[kb][3]) - mu1; v1 += d * d;
  }
  const float r0 = rsqrtf(quad_sum(v0) * invC + eps);
  const float r1 = rsqrtf(quad_sum(v1) * invC + eps);
  const float c0 = -mu0 * r0, c1 = -mu1 * r1;
#pragma unroll
  for (int kb = 0; kb < 16; ++kb) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int k = 16 * kb + 8 * hf + 2 * t4;
      const float2 gm = __ldg(reinterpret_cast<const float2*>(gm_p + k));
      const float2 bt = __ldg(reinterpret_cast<const float2*>(bt_p + k));
      const uint32_t a = af[kb][2 * hf], c = af[kb][2 * hf + 1];
      af[kb][2 * hf] = pack2(fmaf(fmaf(bflo(a), r0, c0), gm.x, bt.x), fmaf(fmaf(bfhi(a), r0, c0), gm.y, bt.y));
      af[kb][2 * hf + 1] = pack2(fmaf(fmaf(bflo(c), r1, c1), gm.x, bt.x), fmaf(fmaf(bfhi(c), r1, c1), gm.y, bt.y));
    }
  }
  return make_float4(mu0, r0, mu1, r1);
}

// Fragment LayerNorm over K = 128 channels (KS = 8), gamma/beta from SMEM (zero global loads).
__device__ __forceinline__ float4 ln_frag_128_smem(uint32_t (&af)[8][4], uint32_t sg, uint32_t sb, int t4, float eps) {
  constexpr float invC = 1.f / 128.f;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    s0 += (bflo(af[kb][0]) + bfhi(af[kb][0])) + (bflo(af[kb][2]) + bfhi(af[kb][2]));
    s1 += (bflo(af[kb][1]) + bfhi(af[kb][1])) + (bflo(af[kb][3]) + bfhi(af[kb][3]));
  }
  const float mu0 = quad_sum(s0) * invC;
  const float mu1 = quad_sum(s1) * invC;
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float d;
    d = bflo(af[kb][0]) - mu0; v0 += d * d; d = bfhi(af[kb][0]) - mu0; v0 += d * d;
    d = bflo(af[kb][2]) - mu0; v0 += d * d; d = bfhi(af[kb][2]) - mu0; v0 += d * d;
    d = bflo(af[kb][1]) - mu1; v1 += d * d; d = bfhi(af[kb][1]) - mu1; v1 += d * d;
    d = bflo(af[kb][3]) - mu1; v1 += d * d; d = bfhi(af[kb][3]) - mu1; v1 += d * d;
  }
  const float r0 = rsqrtf(quad_sum(v0) * invC + eps);
  const float r1 = rsqrtf(quad_sum(v1) * invC + eps);
  const float c0 = -mu0 * r0, c1 = -mu1 * r1;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int k = 16 * kb + 8 * hf + 2 * t4;
      const float2 gm = lds64f(sg + 4 * k);
      const float2 bt = lds64f(sb + 4 * k);
      const uint32_t a = af[kb][2 * hf], c = af[kb][2 * hf + 1];
      af[kb][2 * hf] = pack2(fmaf(fmaf(bflo(a), r0, c0), gm.x, bt.x), fmaf(fmaf(bfhi(a), r0, c0), gm.y, bt.y));
      af[kb][2 * hf + 1] = pack2(fmaf(fmaf(bflo(c), r1, c1), gm.x, bt.x), fmaf(fmaf(bfhi(c), r1, c1), gm.y, bt.y));
    }
  }
  return make_float4(mu0, r0, mu1, r1);
}
}  // namespace tmtr

__global__ void __launch_bounds__(tmtr::NTHR, 1) trimul_k3_transition_train_sm90(
    const __grid_constant__ CUtensorMap mx,       // x [M][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mtri,     // tri [256][B*L][L] bf16, 3D dims (L, B*L, 256), box (64, 1, 64)
    const __grid_constant__ CUtensorMap mwo,      // Wo [128][256] bf16, box (64, 128)
    const __grid_constant__ CUtensorMap mwg,      // Wg [128][128] bf16, box (64, 128)
    const __grid_constant__ CUtensorMap mwa,      // Wa [512][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mwb,      // Wb [512][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mwst,     // Ws^T [512][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mxn_tm,   // xn_tm [M][128] bf16, box (64, 64) (store)
    const __grid_constant__ CUtensorMap my,       // y [M][128] bf16, box (64, 64) (store)
    const __grid_constant__ CUtensorMap mxn_tr,   // xn_tr [M][128] bf16, box (64, 64) (store)
    const __grid_constant__ CUtensorMap mout,     // out [M][128] bf16, box (64, 64) (store)
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo,
    const float* __restrict__ tgw, const float* __restrict__ tgb,
    float* __restrict__ ro_tm,                    // [2*M] fp32: [0..M) = rstd_out, [M..2M) = mean_out
    float* __restrict__ rstd_tr,                  // [M] fp32
    float* __restrict__ c1_tr,                    // [M] fp32 (= mean_tr * rstd_tr)
    int L, int M, int tiles, float eps_tm, float eps_tr) {
  using namespace tmtr;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (tid == 0 && (su & 1023u) != 0) __trap();

  const int passes = (tiles + NCW - 1) / NCW;
  const int first = (int)blockIdx.x, stride = (int)gridDim.x;
  const int nIter = first < passes ? (passes - first + stride - 1) / stride : 0;

  // Stage gi, bi, tgw, tgb into SMEM once per CTA (2 KB total)
  {
    float* lns = reinterpret_cast<float*>(sm + F_LN);
    if (tid < 128) {
      lns[tid] = gi[tid];
      lns[128 + tid] = bi[tid];
    } else if (tid < 256) {
      const int k = tid - 128;
      lns[256 + k] = tgw[k];
      lns[384 + k] = tgb[k];
    }
  }

  if (tid == 0) {
    prefetch_map(&mx); prefetch_map(&mtri); prefetch_map(&mwo); prefetch_map(&mwg);
    prefetch_map(&mwa); prefetch_map(&mwb); prefetch_map(&mwst);
    prefetch_map(&mxn_tm); prefetch_map(&my); prefetch_map(&mxn_tr); prefetch_map(&mout);
    bar_init(reinterpret_cast<uint64_t*>(sm + B_WG_FULL), 1);
    for (int c = 0; c < NCW; ++c) {
      bar_init(reinterpret_cast<uint64_t*>(sm + B_P_FULL + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_P_EMPTY + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_TRI_FULL + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_TRI_EMPTY + 8 * c), 1);
    }
    for (int s = 0; s < NSLOT; ++s) {
      bar_init(reinterpret_cast<uint64_t*>(sm + B_AB_FULL + 8 * s), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_AB_EMPTY + 8 * s), NCW);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_WS_FULL + 8 * s), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + B_WS_EMPTY + 8 * s), NCW);
    }
    bar_init_fence();
    const uint64_t pol_w = l2_evict_last();
    expect_tx(su + B_WG_FULL, AB_B);
    load_2d_h(&mwg, su + F_WG, su + B_WG_FULL, 0, 0, pol_w);
    load_2d_h(&mwg, su + F_WG + 16384, su + B_WG_FULL, 64, 0, pol_w);
  }
  __syncthreads();

  auto tileOf = [&](int it, int cw) { return min(NCW * (first + it * stride) + cw, tiles - 1); };
  const int tiles_per_row = L >> 6;

  if (wg == 0) {
    reg_dealloc<40>();
    if (warp == 0 && lane == 0) {
      const uint64_t pol_s = l2_evict_first();
      for (int it = 0; it < nIter; ++it) {
        for (int cw = 0; cw < NCW; ++cw) {
          if (it > 0) wait_sleep(su + B_P_EMPTY + 8 * cw, (uint32_t)((it - 1) & 1));
          const int t = tileOf(it, cw);
          expect_tx(su + B_P_FULL + 8 * cw, HT);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            load_2d_h(&mx, su + F_X + cw * HT + kh * 8192, su + B_P_FULL + 8 * cw, kh * 64, t * 64, pol_s);
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
      const uint64_t pol_s = l2_evict_first();
      for (int it = 0; it < nIter; ++it) {
        for (int cw = 0; cw < NCW; ++cw) {
          if (it > 0) wait_sleep(su + B_TRI_EMPTY + 8 * cw, (uint32_t)((it - 1) & 1));
          const int t = tileOf(it, cw);
          const int iw = t / tiles_per_row;
          const int jw = (t - iw * tiles_per_row) << 6;
          expect_tx(su + B_TRI_FULL + 8 * cw, TRI_B);
#pragma unroll
          for (int kx = 0; kx < 4; ++kx) {
            load_3d_h(&mtri, su + F_TRI + cw * TRI_B + kx * 8192, su + B_TRI_FULL + 8 * cw, jw, iw, kx * 64, pol_s);
          }
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint64_t pol_w = l2_evict_last();
      uint32_t w = 0;
      for (int it = 0; it < nIter; ++it) {
        for (int q = 0; q < AB_PER_TILE; ++q, ++w) {
          const int s = (int)(w & 1u);
          const uint32_t u = w >> 1;
          if (u > 0) wait_sleep(su + B_AB_EMPTY + 8 * s, (u - 1) & 1);
          const uint32_t dst = su + F_AB + s * AB_B;
          expect_tx(su + B_AB_FULL + 8 * s, AB_B);
          if (q < 2) {
            load_2d_h(&mwo, dst, su + B_AB_FULL + 8 * s, q * 128, 0, pol_w);
            load_2d_h(&mwo, dst + 16384, su + B_AB_FULL + 8 * s, q * 128 + 64, 0, pol_w);
          } else {
            const int j = q - 2;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              load_2d_h(&mwa, dst + c * 16384, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
              load_2d_h(&mwb, dst + c * 16384 + 8192, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
            }
          }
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
  const int mat = lane >> 3, r8 = lane & 7;
  const uint32_t uX = su + F_X + cw * HT;
  const uint32_t uTri = su + F_TRI + cw * TRI_B;
  const int lrow = 16 * w4 + r8 + 8 * (mat & 1), lcol8 = lane >> 4;
  const int tokc = 16 * w4 + ((mat & 1) ? 8 : 0);

  auto at = [&](uint32_t base, int kb) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };

  auto turn_take = [&](bool first_turn) {
    if (cw == 1) named_sync(5, 256);
    else if (!first_turn) named_sync(6, 256);
  };
  auto turn_pass = [&](bool last_turn) {
    if (cw == 0) named_arrive(5, 256);
    else if (!last_turn) named_arrive(6, 256);
  };

  wait(su + B_WG_FULL, 0);

  for (int it = 0; it < nIter; ++it) {
    const int tIdx = NCW * (first + it * stride) + cw;
    const bool valid = tIdx < tiles;
    const int t = valid ? tIdx : tiles - 1;
    const uint32_t it_ph = (uint32_t)(it & 1);
    auto abPh = [&](int q) -> uint32_t { return it_ph ^ (uint32_t)((q >> 1) & 1); };

    // =========================================================================
    // STAGE 1A: LN_out(tri) + Wo GEMM (16 WGMMAs) WITH LN_in(x) OVERLAPPED UNDER Wo!
    // =========================================================================
    float accP[64];
    uint32_t fz[8][4];
    {
      uint32_t fx[16][4];
      wait(su + B_TRI_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int krow = 16 * ks + r8 + ((mat & 2) ? 8 : 0);
        const uint32_t addr = uTri + (uint32_t)krow * 128u + (((uint32_t)(tokc * 2)) ^ (((uint32_t)krow & 7u) << 4));
        ldsm_x4_t(addr, fx[ks]);
      }
      const float4 st_out = tmtr::ln_frag_256(fx, go, bo, t4, eps_tm);
      if (t4 == 0 && valid) {
        const int rA = t * 64 + 16 * w4 + (lane >> 2);
        const int rB = rA + 8;
        stg_cs(ro_tm + rA, st_out.y);
        stg_cs(ro_tm + rB, st_out.w);
        stg_cs(ro_tm + M + rA, st_out.x);
        stg_cs(ro_tm + M + rB, st_out.z);
      }

      const uint64_t dAB = desc_k128(su + F_AB);
      tmtr::initF(accP);
      wait(su + B_AB_FULL + 0, abPh(0));
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, fx[ks], desc_off(dAB, (uint32_t)((ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();

      wait(su + B_AB_FULL + 8, abPh(1));
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, fx[8 + ks], desc_off(dAB, (uint32_t)(AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), 1u);
      }
      wg_commit();

      // Overlap LN_in(x) under Wo (16 WGMMAs in flight!)
      wait(su + B_P_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(uX, kb), fz[kb]);
      (void)tmtr::ln_frag_128_smem(fz, su + F_LN, su + F_LN + 512, t4, eps_tm);

      wg_wait<1>();
      if (wtid == 0) arrive(su + B_AB_EMPTY + 0);

      wg_wait<0>();
      fence_regs(accP);
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) fence_regs(fx[ks]);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8);
    }  // fx[16][4] is dead

    // =========================================================================
    // STAGE 1B: Wg GEMM (8 WGMMAs, resident F_WG) + overlapped xn_tm TMA store
    // =========================================================================
    float accG[64];
    {
      const uint64_t dWg = desc_k128(su + F_WG);
      tmtr::initF(accG);
      fence_regs(accG);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accG, fz[ks], desc_off(dWg, (uint32_t)((ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();

      // Overlap staging + TMA store of xn_tm into uTri + 0 while Wg GEMM is in flight
      // (wg_wait<0>() above already synced all 128 threads after ldsm_x4_t on uTri!)
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) stsm_x4(at(uTri, kb), fz[kb][0], fz[kb][1], fz[kb][2], fz[kb][3]);
      fence_proxy_async();
      named_sync(1 + cw, 128);
      if (wtid == 0 && valid) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) store_2d_h(&mxn_tm, uTri + kh * 8192, kh * 64, t * 64, pol_st);
        bulk_commit();
      }

      wg_wait<0>();
      fence_regs(accG);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) fence_regs(fz[ks]);
    }  // fz[8][4] is dead

    // K3 Epilogue: y = bf16(fmaf(accP * sigmoid(accG), 1.0f, x))
    uint32_t af[8][4];
#pragma unroll
    for (int gb = 0; gb < 8; gb += 4) {
      uint32_t xr[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ldsm_x4(at(uX, gb + u), xr[u]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kb = gb + u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 4 * (2 * kb + (e >> 1)) + 2 * (e & 1);
          const float s0 = tmtr::sigmoid_t(accG[ai]), s1 = tmtr::sigmoid_t(accG[ai + 1]);
          af[kb][e] = pack2(fmaf(accP[ai], s0, bflo(xr[u][e])), fmaf(accP[ai + 1], s1, bfhi(xr[u][e])));
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
    }
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&my, uX + kh * 8192, kh * 64, t * 64, pol_st);
      bulk_commit();
    }

    // =========================================================================
    // STAGE 2: Pair Transition with strict warpgroup Tensor Core turns
    // Overlap xn_tr staging + TMA store UNDER expand(0)!
    // =========================================================================
    {
      const float4 st_tr = tmtr::ln_frag_128_smem(af, su + F_LN + 1024, su + F_LN + 1536, t4, eps_tr);
      if (t4 == 0 && valid) {
        const int rA = t * 64 + 16 * w4 + (lane >> 2);
        const int rB = rA + 8;
        stg_cs(rstd_tr + rA, st_tr.y);
        stg_cs(c1_tr + rA, st_tr.x * st_tr.y);
        stg_cs(rstd_tr + rB, st_tr.w);
        stg_cs(c1_tr + rB, st_tr.z * st_tr.w);
      }
    }

    const uint64_t dAB = desc_k128(su + F_AB);
    const uint64_t dW2 = gdesc(su + F_WS, 8192, 1024, 1);
    tmtr::initF(accP);
    uint32_t fh[4][4];
    auto issueExpand = [&](int j, bool first_turn) {
      const int q = 2 + j;
      const int s = q & 1;
      wait(su + B_AB_FULL + 8 * s, abPh(q));
      fence_regs(accP);
      tmtr::initF(accG);
      fence_regs(accG);
      if (first_turn) turn_take(true);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accG, af[ks], desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
        if (ks == 6) turn_pass(false);
      }
      wg_commit();
    };

    issueExpand(0, true);

    // Stage xn_tr into uTri + 16384 and issue TMA store WHILE expand(0) is in flight!
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) stsm_x4(at(uTri + 16384, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&mxn_tr, uTri + 16384 + kh * 8192, kh * 64, t * 64, pol_st);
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
        arrive(su + B_TRI_EMPTY + 8 * cw);
      }

#pragma unroll
      for (int g = 0; g < 8; ++g) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int e = 4 * g + 2 * r;
          fh[g >> 1][2 * (g & 1) + r] = pack2(
              accG[e] * tmtr::sigmoid_t(accG[e]) * accG[e + 32],
              accG[e + 1] * tmtr::sigmoid_t(accG[e + 1]) * accG[e + 33]);
        }
      }

      wait(su + B_WS_FULL + 8 * s, (uint32_t)((j >> 1) & 1));
      if (j + 1 < NCH) wait(su + B_AB_FULL + 8 * ((j + 1) & 1), abPh(2 + j + 1));
      turn_take(false);
      fence_regs(accP);
      wg_fence();
      const uint64_t bd = desc_off(dW2, (uint32_t)(s * HT));
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_rs_n128<1>(accP, fh[ks], desc_off(bd, (uint32_t)(ks * 2048)), (j > 0 || ks > 0) ? 1u : 0u);
      }
      wg_commit();

      if (j + 1 < NCH) {
        issueExpand(j + 1, false);
      } else {
        turn_pass(true);
      }
    }
    wg_wait<0>();
    fence_regs(accP);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) fence_regs(fh[ks]);
    if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((NCH - 1) & 1));

    // out = bf16(y + accP) in place over y in uX, one TMA store
#pragma unroll
    for (int gb = 0; gb < 8; gb += 4) {
      uint32_t xr[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ldsm_x4(at(uX, gb + u), xr[u]);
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
      for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), xr[u][0], xr[u][1], xr[u][2], xr[u][3]);
    }
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&mout, uX + kh * 8192, kh * 64, t * 64, pol_st);
      bulk_commit();
    }
    if (wtid == 0) {
      bulk_wait_read<0>();
      arrive(su + B_P_EMPTY + 8 * cw);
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
}  // namespace

std::vector<torch::Tensor> trimul_k3_transition_train(
    torch::Tensor x, torch::Tensor tri,
    torch::Tensor wg, torch::Tensor wo,
    torch::Tensor gi, torch::Tensor bi,
    torch::Tensor go, torch::Tensor bo,
    torch::Tensor wa, torch::Tensor wb, torch::Tensor wst,
    torch::Tensor tgw, torch::Tensor tgb,
    double eps_tm, double eps_tr) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 4 && x.size(3) == 128,
              "x: contiguous bf16 [B, L, L, 128]");
  const int64_t B = x.size(0), L = x.size(1);
  TORCH_CHECK(x.size(2) == L && L % 64 == 0, "x: square L multiple of 64");
  const int64_t rows = B * L;
  const int64_t M = rows * L;
  TORCH_CHECK(M % 64 == 0 && M < (1ll << 31), "M must be a multiple of 64 and fit in int32");
  TORCH_CHECK(tri.is_cuda() && tri.scalar_type() == at::kBFloat16 && tri.is_contiguous() &&
                  tri.dim() == 3 && tri.size(0) == 256 && tri.size(1) == rows && tri.size(2) == L,
              "tri: contiguous bf16 [256, B*L, L]");
  TORCH_CHECK(wo.is_cuda() && wo.scalar_type() == at::kBFloat16 && wo.is_contiguous() && wo.sizes() == at::IntArrayRef({128, 256}),
              "wo: contiguous bf16 [128, 256]");
  TORCH_CHECK(wg.is_cuda() && wg.scalar_type() == at::kBFloat16 && wg.is_contiguous() && wg.sizes() == at::IntArrayRef({128, 128}),
              "wg: contiguous bf16 [128, 128]");
  TORCH_CHECK(wa.is_cuda() && wa.scalar_type() == at::kBFloat16 && wa.is_contiguous() && wa.sizes() == at::IntArrayRef({512, 128}),
              "wa: contiguous bf16 [512, 128]");
  TORCH_CHECK(wb.is_cuda() && wb.scalar_type() == at::kBFloat16 && wb.is_contiguous() && wb.sizes() == at::IntArrayRef({512, 128}),
              "wb: contiguous bf16 [512, 128]");
  TORCH_CHECK(wst.is_cuda() && wst.scalar_type() == at::kBFloat16 && wst.is_contiguous() && wst.sizes() == at::IntArrayRef({512, 128}),
              "wst: contiguous bf16 [512, 128]");

  auto out = torch::empty_like(x);
  auto y = torch::empty({M, 128}, x.options());
  auto xn_tm = torch::empty_like(x);
  auto ro_tm = torch::empty({2 * M}, x.options().dtype(at::kFloat));
  auto xn_tr = torch::empty({M, 128}, x.options());
  auto rstd_tr = torch::empty({M}, x.options().dtype(at::kFloat));
  auto c1_tr = torch::empty({M}, x.options().dtype(at::kFloat));

  const int tiles = (int)(M / 64);
  const int passes = (tiles + tmtr::NCW - 1) / tmtr::NCW;
  const int dev = x.get_device();
  const int grid = std::min(passes, num_sms(dev));

  const CUtensorMap mx = map2_s(x.data_ptr(), 128, (uint64_t)M, 64, 64, "x");
  const CUtensorMap mtri = make_map_p<3>(tri.data_ptr(), {(uint64_t)L, (uint64_t)rows, 256}, {(uint64_t)L, (uint64_t)M},
                                         {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "tri");
  const CUtensorMap mwo = map2_w(wo.data_ptr(), 256, 128, 64, 128, "wo");
  const CUtensorMap mwg = map2_w(wg.data_ptr(), 128, 128, 64, 128, "wg");
  const CUtensorMap mwa = map2_w(wa.data_ptr(), 128, 512, 64, 64, "wa");
  const CUtensorMap mwb = map2_w(wb.data_ptr(), 128, 512, 64, 64, "wb");
  const CUtensorMap mwst = map2_w(wst.data_ptr(), 128, 512, 64, 64, "wst");
  const CUtensorMap mxn_tm = map2_s(xn_tm.data_ptr(), 128, (uint64_t)M, 64, 64, "xn_tm");
  const CUtensorMap my = map2_s(y.data_ptr(), 128, (uint64_t)M, 64, 64, "y");
  const CUtensorMap mxn_tr = map2_s(xn_tr.data_ptr(), 128, (uint64_t)M, 64, 64, "xn_tr");
  const CUtensorMap mout = map2_s(out.data_ptr(), 128, (uint64_t)M, 64, 64, "out");

  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(trimul_k3_transition_train_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, tmtr::SMEM));
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto f = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  trimul_k3_transition_train_sm90<<<grid, tmtr::NTHR, tmtr::SMEM, st>>>(
      mx, mtri, mwo, mwg, mwa, mwb, mwst, mxn_tm, my, mxn_tr, mout,
      f(gi), f(bi), f(go), f(bo), f(tgw), f(tgb),
      ro_tm.data_ptr<float>(), rstd_tr.data_ptr<float>(), c1_tr.data_ptr<float>(),
      (int)L, (int)M, tiles, (float)eps_tm, (float)eps_tr);
  C10_CUDA_CHECK(cudaGetLastError());

  return {out, y, xn_tm, ro_tm, xn_tr, rstd_tr, c1_tr};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("trimul_k3_transition_train", &trimul_k3_transition_train,
        "sm90 MiniWorld training boundary: Bidirectional TriMul K3 + Pair Transition forward, bf16, d_pair 128",
        py::arg("x"), py::arg("tri"), py::arg("wg"), py::arg("wo"),
        py::arg("gi"), py::arg("bi"), py::arg("go"), py::arg("bo"),
        py::arg("wa"), py::arg("wb"), py::arg("wst"),
        py::arg("tgw"), py::arg("tgb"),
        py::arg("eps_tm"), py::arg("eps_tr"));
}
