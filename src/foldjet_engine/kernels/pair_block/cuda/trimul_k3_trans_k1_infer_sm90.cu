// Inference-first Inter-Block Fusion kernels for H100 (sm_90a), d_pair=128, bf16 (MiniWorld bidirectional TriMul + Transition):
//   - Design C (`trimul_k3_trans_infer`): 2-way `TriMul Out K3_i + Transition_i` inference (0 backward saves, early TRI prefetch).
//   - Design A (`trimul_k3_trans_k1_infer_v1`): 3-way 1-tile (128-token) `K3_i + Transition_i + TriMul In K1_{i+1}` inference.
//   - Design B (`trimul_k3_trans_k1_infer_v2`): 3-way 2-tile (256-token SMEM-batched K1) `K3_i + Transition_i + K1_{i+1}` inference:
//       streams Wg through AB ring to free 32 KB SMEM (`F_XN0`) holding pass-0 `xn2`, then runs Stage 3 `K1_{i+1}` streaming each
//       32 KB weight block ONCE across ALL 256 tokens (SS WGMMA for pass-0 + RS WGMMA for pass-1, cutting K1 L2 weight traffic 2x
//       and overlapping every K1 epilogue + TMA store under Tensor Core WGMMAs).
//
// All three kernels: 384 threads (1 PWG + 2 CWG), reg_dealloc<40> / reg_alloc<232>, 0B stack / 0B spill, pfTmaps,
// L2::evict_first on streaming I/O, L2::evict_last on weights, pure shared-ptr arithmetic.
//
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
using namespace sm90;

namespace tmtr_inf {
constexpr int HT = 16384, AB_B = 32768, TRI_B = 32768;
constexpr int NCH = 8, NCW = 2, NSLOT = 2, NTHR = (NCW + 1) * 128;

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

__device__ __forceinline__ void store_3d_h(const void* map, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}

__device__ __forceinline__ void stsm_x4_t(uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void ln_frag_256(uint32_t (&af)[16][4], const float* __restrict__ gm_p,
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
}

__device__ __forceinline__ void ln_frag_256_fast(uint32_t (&af)[16][4], const float* __restrict__ gm_p,
                                                 const float* __restrict__ bt_p, int t4, float eps) {
  constexpr float invC = 1.f / 256.f;
  float s0a = 0.f, s0b = 0.f, s1a = 0.f, s1b = 0.f;
  float v0a = 0.f, v0b = 0.f, v1a = 0.f, v1b = 0.f;
#pragma unroll
  for (int kb = 0; kb < 16; ++kb) {
    const float a0 = bflo(af[kb][0]), a1 = bfhi(af[kb][0]);
    const float a2 = bflo(af[kb][2]), a3 = bfhi(af[kb][2]);
    const float b0 = bflo(af[kb][1]), b1 = bfhi(af[kb][1]);
    const float b2 = bflo(af[kb][3]), b3 = bfhi(af[kb][3]);
    s0a += a0 + a1; s0b += a2 + a3;
    s1a += b0 + b1; s1b += b2 + b3;
    v0a = fmaf(a0, a0, v0a); v0b = fmaf(a1, a1, v0b);
    v0a = fmaf(a2, a2, v0a); v0b = fmaf(a3, a3, v0b);
    v1a = fmaf(b0, b0, v1a); v1b = fmaf(b1, b1, v1b);
    v1a = fmaf(b2, b2, v1a); v1b = fmaf(b3, b3, v1b);
  }
  const float mu0 = quad_sum(s0a + s0b) * invC;
  const float mu1 = quad_sum(s1a + s1b) * invC;
  const float r0 = rsqrtf(fmaxf(fmaf(-mu0, mu0, quad_sum(v0a + v0b) * invC), 0.f) + eps);
  const float r1 = rsqrtf(fmaxf(fmaf(-mu1, mu1, quad_sum(v1a + v1b) * invC), 0.f) + eps);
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
}

__device__ __forceinline__ void ln_frag_128_smem(uint32_t (&af)[8][4], uint32_t sg, uint32_t sb, int t4, float eps) {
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
}

__device__ __forceinline__ void ln_frag_128_smem_fast(uint32_t (&af)[8][4], uint32_t sg, uint32_t sb, int t4, float eps) {
  constexpr float invC = 1.f / 128.f;
  float s0a = 0.f, s0b = 0.f, s1a = 0.f, s1b = 0.f;
  float v0a = 0.f, v0b = 0.f, v1a = 0.f, v1b = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float a0 = bflo(af[kb][0]), a1 = bfhi(af[kb][0]);
    const float a2 = bflo(af[kb][2]), a3 = bfhi(af[kb][2]);
    const float b0 = bflo(af[kb][1]), b1 = bfhi(af[kb][1]);
    const float b2 = bflo(af[kb][3]), b3 = bfhi(af[kb][3]);
    s0a += a0 + a1; s0b += a2 + a3;
    s1a += b0 + b1; s1b += b2 + b3;
    v0a = fmaf(a0, a0, v0a); v0b = fmaf(a1, a1, v0b);
    v0a = fmaf(a2, a2, v0a); v0b = fmaf(a3, a3, v0b);
    v1a = fmaf(b0, b0, v1a); v1b = fmaf(b1, b1, v1b);
    v1a = fmaf(b2, b2, v1a); v1b = fmaf(b3, b3, v1b);
  }
  const float mu0 = quad_sum(s0a + s0b) * invC;
  const float mu1 = quad_sum(s1a + s1b) * invC;
  const float r0 = rsqrtf(fmaxf(fmaf(-mu0, mu0, quad_sum(v0a + v0b) * invC), 0.f) + eps);
  const float r1 = rsqrtf(fmaxf(fmaf(-mu1, mu1, quad_sum(v1a + v1b) * invC), 0.f) + eps);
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
}

__device__ __forceinline__ void ln_frag_128_ldg(uint32_t (&af)[8][4], const float* __restrict__ gm_p,
                                                const float* __restrict__ bt_p, int t4, float eps) {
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
      const float2 gm = __ldg(reinterpret_cast<const float2*>(gm_p + k));
      const float2 bt = __ldg(reinterpret_cast<const float2*>(bt_p + k));
      const uint32_t a = af[kb][2 * hf], c = af[kb][2 * hf + 1];
      af[kb][2 * hf] = pack2(fmaf(fmaf(bflo(a), r0, c0), gm.x, bt.x), fmaf(fmaf(bfhi(a), r0, c0), gm.y, bt.y));
      af[kb][2 * hf + 1] = pack2(fmaf(fmaf(bflo(c), r1, c1), gm.x, bt.x), fmaf(fmaf(bfhi(c), r1, c1), gm.y, bt.y));
    }
  }
}

__device__ __forceinline__ void load_mask_pair(const void* __restrict__ mask, int mask_mode,
                                               int iw, int jA, int jB, int L, float& mA, float& mB) {
  if (mask_mode == 0) {
    mA = 1.f;
    mB = 1.f;
  } else if (mask_mode == 1) {
    const uint8_t* tk = reinterpret_cast<const uint8_t*>(mask);
    const int b_base = iw - (iw % L);
    const uint8_t mi = __ldg(tk + iw);
    mA = (float)(mi & __ldg(tk + b_base + jA));
    mB = (float)(mi & __ldg(tk + b_base + jB));
  } else if (mask_mode == 2) {
    const float* mk = reinterpret_cast<const float*>(mask);
    const size_t row_off = (size_t)iw * L;
    mA = __ldg(mk + row_off + jA);
    mB = __ldg(mk + row_off + jB);
  } else if (mask_mode == 3) {
    const __nv_bfloat16* mk = reinterpret_cast<const __nv_bfloat16*>(mask);
    const size_t row_off = (size_t)iw * L;
    mA = __bfloat162float(__ldg(mk + row_off + jA));
    mB = __bfloat162float(__ldg(mk + row_off + jB));
  } else {
    const uint8_t* mk = reinterpret_cast<const uint8_t*>(mask);
    const size_t row_off = (size_t)iw * L;
    mA = (float)__ldg(mk + row_off + jA);
    mB = (float)__ldg(mk + row_off + jB);
  }
}

// Stage 3 K1 epilogue helper: gate + mask + pack + transpose stsm_x4_t into sbuf (8 KB, 64 ch x 64 tok)
__device__ __forceinline__ void k1_epilogue_store(const float (&acc)[64], float mA, float mB,
                                                  uint32_t sbuf, uint32_t sts0, uint32_t sts1) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t pk[4][2];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int gq = 4 * h + q;
      const float vA0 = sigmoid_t(acc[4 * gq + 0]) * acc[4 * (gq + 8) + 0] * mA;
      const float vA1 = sigmoid_t(acc[4 * gq + 1]) * acc[4 * (gq + 8) + 1] * mA;
      const float vB0 = sigmoid_t(acc[4 * gq + 2]) * acc[4 * (gq + 8) + 2] * mB;
      const float vB1 = sigmoid_t(acc[4 * gq + 3]) * acc[4 * (gq + 8) + 3] * mB;
      pk[q][0] = pack2(vA0, vA1);
      pk[q][1] = pack2(vB0, vB1);
    }
    stsm_x4_t(sbuf + (uint32_t)h * 4096u + sts0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
    stsm_x4_t(sbuf + (uint32_t)h * 4096u + sts1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
  }
}

// =================================================================================================
// SMEM Layouts
// =================================================================================================
// Layout for Design C (2-way) & Design A (3-way 1-tile): resident Wg (32 KB)
constexpr int F_AB = 0;
constexpr int F_WS = F_AB + NSLOT * AB_B;              // 64 KB
constexpr int F_WG = F_WS + NSLOT * HT;                // 96 KB
constexpr int F_X = F_WG + AB_B;                       // 128 KB
constexpr int F_TRI = F_X + NCW * HT;                  // 160 KB
constexpr int F_LN = F_TRI + NCW * TRI_B;              // 224 KB (4 x 512 B = 2 KB: gi, bi, tgw, tgb)
constexpr int F_BAR = F_LN + 4 * 128 * 4;              // 226 KB
constexpr int B_WG_FULL = F_BAR;
constexpr int B_P_FULL = B_WG_FULL + 8;
constexpr int B_P_EMPTY = B_P_FULL + 8 * NCW;
constexpr int B_TRI_FULL = B_P_EMPTY + 8 * NCW;
constexpr int B_TRI_EMPTY = B_TRI_FULL + 8 * NCW;
constexpr int B_AB_FULL = B_TRI_EMPTY + 8 * NCW;
constexpr int B_AB_EMPTY = B_AB_FULL + 8 * NSLOT;
constexpr int B_WS_FULL = B_AB_EMPTY + 8 * NSLOT;
constexpr int B_WS_EMPTY = B_WS_FULL + 8 * NSLOT;
constexpr int NBAR = 1 + 4 * NCW + 4 * NSLOT;          // 17
constexpr int SMEM_RES = F_BAR + NBAR * 8;
static_assert(SMEM_RES <= 232448, "SMEM_RES exceeds sm_90 limit");
static_assert(F_X % 1024 == 0 && F_TRI % 1024 == 0 && F_WG % 1024 == 0, "128B-swizzled tiles");

// Layout for Design B (3-way 2-tile 256-token K1): Wg streamed via F_AB, F_XN0 (32 KB) holds pass-0 xn2
constexpr int F_XN0 = F_WG;  // Exact same 32 KB slot as F_WG! (2 x 16 KB, 1024B aligned)
constexpr int SMEM_2TILE = SMEM_RES;
}  // namespace tmtr_inf

// =================================================================================================
// DESIGN C: 2-Way Inference Kernel (K3_i + Transition_i, zero backward saves, early TRI release)
// =================================================================================================
__global__ void __launch_bounds__(tmtr_inf::NTHR, 1) trimul_k3_trans_infer_sm90_kernel(
    const __grid_constant__ CUtensorMap mx,
    const __grid_constant__ CUtensorMap mtri,
    const __grid_constant__ CUtensorMap mwo,
    const __grid_constant__ CUtensorMap mwg,
    const __grid_constant__ CUtensorMap mwa,
    const __grid_constant__ CUtensorMap mwb,
    const __grid_constant__ CUtensorMap mwst,
    const __grid_constant__ CUtensorMap mout,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo,
    const float* __restrict__ tgw, const float* __restrict__ tgb,
    int L, int tiles, float eps_tm, float eps_tr) {
  using namespace tmtr_inf;
  constexpr int AB_PER_TILE = 2 + NCH;  // 10
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);

  const int passes = (tiles + NCW - 1) / NCW;
  const int first = (int)blockIdx.x, stride = (int)gridDim.x;
  const int nIter = first < passes ? (passes - first + stride - 1) / stride : 0;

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
    pfTmaps(&mx, &mtri, &mwo, &mwg, &mwa, &mwb, &mwst, &mout);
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

  reg_alloc<232>();
  const uint64_t pol_st = l2_evict_first();
  const int cw = wg - 1, wtid = tid & 127, w4 = wtid >> 5, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7;
  const uint32_t uX = su + F_X + cw * HT;
  const uint32_t uTri = su + F_TRI + cw * TRI_B;
  const int lrow = 16 * w4 + r8 + 8 * (mat & 1), lcol8 = lane >> 4;
  const int tokc = 16 * w4 + ((mat & 1) ? 8 : 0);

  auto at = [&](uint32_t base, int kb) __attribute__((always_inline)) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };

  wait(su + B_WG_FULL, 0);
  uint32_t w_ab = 0;

  for (int it = 0; it < nIter; ++it) {
    const int tIdx = NCW * (first + it * stride) + cw;
    const bool valid = tIdx < tiles;
    const int t = valid ? tIdx : tiles - 1;
    const uint32_t it_ph = (uint32_t)(it & 1);

    float accP[64];
    float accG[64];
    {
      uint32_t fx[16][4];
      uint32_t fz[8][4];
      wait(su + B_TRI_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int krow = 16 * ks + r8 + ((mat & 2) ? 8 : 0);
        const uint32_t addr = uTri + (uint32_t)krow * 128u + (((uint32_t)(tokc * 2)) ^ (((uint32_t)krow & 7u) << 4));
        ldsm_x4_t(addr, fx[ks]);
      }
      // Inference: release uTri immediately after ldsm_x4_t so next TRI prefetches under Stage 1/2!
      fence_proxy_async();
      named_sync(1 + cw, 128);
      if (wtid == 0) arrive(su + B_TRI_EMPTY + 8 * cw);

      ln_frag_256_fast(fx, go, bo, t4, eps_tm);

      const uint64_t dAB = desc_k128(su + F_AB);
      wait(su + B_AB_FULL + 8 * (w_ab & 1u), (w_ab >> 1) & 1u);
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, fx[ks], desc_off(dAB, (uint32_t)((w_ab & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();

      const uint32_t w1 = w_ab + 1u;
      wait(su + B_AB_FULL + 8 * (w1 & 1u), (w1 >> 1) & 1u);
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, fx[8 + ks], desc_off(dAB, (uint32_t)((w1 & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), 1u);
      }
      wg_commit();

      // Overlap LN_in(x) under [Wo0, Wo1]
      wait(su + B_P_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(uX, kb), fz[kb]);
      ln_frag_128_smem_fast(fz, su + F_LN, su + F_LN + 512, t4, eps_tm);

      wg_wait<1>();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) fence_regs(fx[ks]);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w_ab & 1u));

      const uint64_t dWg = desc_k128(su + F_WG);
      fence_regs(accG);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accG, fz[ks], desc_off(dWg, (uint32_t)((ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();

      wg_wait<1>();
      fence_regs(accP);
#pragma unroll
      for (int ks = 8; ks < 16; ++ks) fence_regs(fx[ks]);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w1 & 1u));

      wg_wait<0>();
      fence_regs(accG);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) fence_regs(fz[ks]);
      w_ab += 2u;
    }

    // K3 Epilogue: y = bf16(x + P * sigmoid(G)) -> keep in af[8][4] AND uX (NO HBM store!)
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
          const float s0 = sigmoid_t(accG[ai]), s1 = sigmoid_t(accG[ai + 1]);
          af[kb][e] = pack2(fmaf(accP[ai], s0, bflo(xr[u][e])), fmaf(accP[ai + 1], s1, bfhi(xr[u][e])));
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
    }

    // Stage 2: Transition (zero HBM saves for xn_tr / stats)
    ln_frag_128_smem_fast(af, su + F_LN + 1024, su + F_LN + 1536, t4, eps_tr);

    const uint64_t dAB = desc_k128(su + F_AB);
    const uint64_t dW2 = gdesc(su + F_WS, 8192, 1024, 1);
    uint32_t fh[4][4];
    auto issueExpand = [&](uint32_t widx) __attribute__((always_inline)) {
      const uint32_t s = widx & 1u;
      wait(su + B_AB_FULL + 8 * s, (widx >> 1) & 1u);
      fence_regs(accP);
      fence_regs(accG);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accG, af[ks], desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();
    };

    issueExpand(w_ab);

#pragma unroll
    for (int j = 0; j < NCH; ++j) {
      const uint32_t wcur = w_ab + (uint32_t)j;
      const int s = j & 1;
      if (j > 0) {
        wg_wait<1>();
        fence_regs(accP);
        if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((j - 1) & 1));
      }
      wg_wait<0>();
      fence_regs(accG);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (wcur & 1u));

#pragma unroll
      for (int g = 0; g < 8; ++g) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int e = 4 * g + 2 * r;
          fh[g >> 1][2 * (g & 1) + r] = pack2(
              accG[e] * sigmoid_t(accG[e]) * accG[e + 32],
              accG[e + 1] * sigmoid_t(accG[e + 1]) * accG[e + 33]);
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

      if (j + 1 < NCH) issueExpand(wcur + 1u);
    }
    w_ab += NCH;
    wg_wait<0>();
    fence_regs(accP);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) fence_regs(fh[ks]);
    if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((NCH - 1) & 1));

    // out = bf16(y + accP) in place over uX -> single TMA store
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
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (wtid == 0) bulk_wait<0>();
}

// =================================================================================================
// DESIGN A: 3-Way 1-Tile (128-token) Inference Kernel (K3_i + Transition_i + K1_{i+1})
// =================================================================================================
__global__ void __launch_bounds__(tmtr_inf::NTHR, 1) trimul_k3_trans_k1_infer_v1_sm90_kernel(
    const __grid_constant__ CUtensorMap mx,
    const __grid_constant__ CUtensorMap mtri,
    const __grid_constant__ CUtensorMap mwo,
    const __grid_constant__ CUtensorMap mwg,
    const __grid_constant__ CUtensorMap mwa,
    const __grid_constant__ CUtensorMap mwb,
    const __grid_constant__ CUtensorMap mwst,
    const __grid_constant__ CUtensorMap mwl2,
    const __grid_constant__ CUtensorMap mwlg2,
    const __grid_constant__ CUtensorMap mwr2,
    const __grid_constant__ CUtensorMap mwrg2,
    const __grid_constant__ CUtensorMap mout,
    const __grid_constant__ CUtensorMap mab,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo,
    const float* __restrict__ tgw, const float* __restrict__ tgb,
    const float* __restrict__ gi2, const float* __restrict__ bi2,
    const void* __restrict__ mask, int mask_mode,
    int L, int tiles, float eps_tm, float eps_tr, float eps_tm2) {
  using namespace tmtr_inf;
  constexpr int AB_PER_TILE = 2 + NCH + 8;  // 2 (Wo) + 8 (Trans) + 8 (K1) = 18
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);

  const int passes = (tiles + NCW - 1) / NCW;
  const int first = (int)blockIdx.x, stride = (int)gridDim.x;
  const int nIter = first < passes ? (passes - first + stride - 1) / stride : 0;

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
    pfTmaps(&mx, &mtri, &mwo, &mwg, &mwa, &mwb, &mwst, &mwl2, &mwlg2, &mwr2, &mwrg2, &mout, &mab);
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
          } else if (q < 2 + NCH) {
            const int j = q - 2;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              load_2d_h(&mwa, dst + c * 16384, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
              load_2d_h(&mwb, dst + c * 16384 + 8192, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
            }
          } else {
            const int b = q - (2 + NCH);
            const int row = (b & 3) * 64;
            const void* mg = (b < 4) ? static_cast<const void*>(&mwlg2) : static_cast<const void*>(&mwrg2);
            const void* mp = (b < 4) ? static_cast<const void*>(&mwl2) : static_cast<const void*>(&mwr2);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              load_2d_h(mg, dst + c * 16384, su + B_AB_FULL + 8 * s, c * 64, row, pol_w);
              load_2d_h(mp, dst + c * 16384 + 8192, su + B_AB_FULL + 8 * s, c * 64, row, pol_w);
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

  reg_alloc<232>();
  const uint64_t pol_st = l2_evict_first();
  const int cw = wg - 1, wtid = tid & 127, w4 = wtid >> 5, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7;
  const uint32_t uX = su + F_X + cw * HT;
  const uint32_t uTri = su + F_TRI + cw * TRI_B;
  const int lrow = 16 * w4 + r8 + 8 * (mat & 1), lcol8 = lane >> 4;
  const int tokc = 16 * w4 + ((mat & 1) ? 8 : 0);
  const int rowA = 16 * w4 + (lane >> 2), rowB = rowA + 8;
  const int chq = 8 * (mat >> 1) + r8;
  const uint32_t sts0 = (uint32_t)chq * 128u + (uint32_t)(((2 * w4 + (mat & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts1 = sts0 + 16u * 128u;

  auto at = [&](uint32_t base, int kb) __attribute__((always_inline)) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };

  wait(su + B_WG_FULL, 0);
  uint32_t w_ab = 0;

  for (int it = 0; it < nIter; ++it) {
    const int tIdx = NCW * (first + it * stride) + cw;
    const bool valid = tIdx < tiles;
    const int t = valid ? tIdx : tiles - 1;
    const uint32_t it_ph = (uint32_t)(it & 1);
    const int iw = t / tiles_per_row;
    const int jw = (t - iw * tiles_per_row) << 6;

    // ----------------------------------------------------------------- Stage 1: K3_i
    float accP[64];
    float accG[64];
    {
      uint32_t fx[16][4];
      uint32_t fz[8][4];
      wait(su + B_TRI_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int krow = 16 * ks + r8 + ((mat & 2) ? 8 : 0);
        const uint32_t addr = uTri + (uint32_t)krow * 128u + (((uint32_t)(tokc * 2)) ^ (((uint32_t)krow & 7u) << 4));
        ldsm_x4_t(addr, fx[ks]);
      }
      // Keep uTri (32 KB = 4 x 8 KB) free for Stage 3 4-deep ab TMA store ring!
      named_sync(1 + cw, 128);

      ln_frag_256(fx, go, bo, t4, eps_tm);

      const uint64_t dAB = desc_k128(su + F_AB);
      wait(su + B_AB_FULL + 8 * (w_ab & 1u), (w_ab >> 1) & 1u);
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, fx[ks], desc_off(dAB, (uint32_t)((w_ab & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();

      const uint32_t w1 = w_ab + 1u;
      wait(su + B_AB_FULL + 8 * (w1 & 1u), (w1 >> 1) & 1u);
      fence_regs(accP);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accP, fx[8 + ks], desc_off(dAB, (uint32_t)((w1 & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), 1u);
      }
      wg_commit();

      wait(su + B_P_FULL + 8 * cw, it_ph);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(uX, kb), fz[kb]);
      ln_frag_128_smem(fz, su + F_LN, su + F_LN + 512, t4, eps_tm);

      wg_wait<1>();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) fence_regs(fx[ks]);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w_ab & 1u));

      const uint64_t dWg = desc_k128(su + F_WG);
      fence_regs(accG);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(accG, fz[ks], desc_off(dWg, (uint32_t)((ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();

      wg_wait<1>();
      fence_regs(accP);
#pragma unroll
      for (int ks = 8; ks < 16; ++ks) fence_regs(fx[ks]);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w1 & 1u));

      wg_wait<0>();
      fence_regs(accG);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) fence_regs(fz[ks]);
      w_ab += 2u;
    }

    // K3 Epilogue: y = bf16(x + P * sigmoid(G)) -> af[8][4] + uX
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
          const float s0 = sigmoid_t(accG[ai]), s1 = sigmoid_t(accG[ai + 1]);
          af[kb][e] = pack2(fmaf(accP[ai], s0, bflo(xr[u][e])), fmaf(accP[ai + 1], s1, bfhi(xr[u][e])));
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
    }

    // ----------------------------------------------------------------- Stage 2: Transition_i
    ln_frag_128_smem(af, su + F_LN + 1024, su + F_LN + 1536, t4, eps_tr);

    const uint64_t dAB = desc_k128(su + F_AB);
    const uint64_t dW2 = gdesc(su + F_WS, 8192, 1024, 1);
    {
      uint32_t fh[4][4];
      auto issueExpand = [&](uint32_t widx) __attribute__((always_inline)) {
        const uint32_t s = widx & 1u;
        wait(su + B_AB_FULL + 8 * s, (widx >> 1) & 1u);
        fence_regs(accP);
        fence_regs(accG);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          mma_rs_n128<0>(accG, af[ks], desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
        }
        wg_commit();
      };

      issueExpand(w_ab);

#pragma unroll
      for (int j = 0; j < NCH; ++j) {
        const uint32_t wcur = w_ab + (uint32_t)j;
        const int s = j & 1;
        if (j > 0) {
          wg_wait<1>();
          fence_regs(accP);
          if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((j - 1) & 1));
        }
        wg_wait<0>();
        fence_regs(accG);
        if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (wcur & 1u));

#pragma unroll
        for (int g = 0; g < 8; ++g) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int e = 4 * g + 2 * r;
            fh[g >> 1][2 * (g & 1) + r] = pack2(
                accG[e] * sigmoid_t(accG[e]) * accG[e + 32],
                accG[e + 1] * sigmoid_t(accG[e + 1]) * accG[e + 33]);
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

        if (j + 1 < NCH) issueExpand(wcur + 1u);
      }
      w_ab += NCH;
      wg_wait<0>();
      fence_regs(accP);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) fence_regs(fh[ks]);
      if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((NCH - 1) & 1));
    }

    // out = bf16(y + accP) -> keep in af[8][4] AND store to uX -> TMA store mout
#pragma unroll
    for (int gb = 0; gb < 8; gb += 4) {
      uint32_t xr[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ldsm_x4(at(uX, gb + u), xr[u]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int gp = gb + u;
        const int g0 = 2 * gp, g1 = 2 * gp + 1;
        af[gp][0] = pack2(bflo(xr[u][0]) + accP[4 * g0 + 0], bfhi(xr[u][0]) + accP[4 * g0 + 1]);
        af[gp][1] = pack2(bflo(xr[u][1]) + accP[4 * g0 + 2], bfhi(xr[u][1]) + accP[4 * g0 + 3]);
        af[gp][2] = pack2(bflo(xr[u][2]) + accP[4 * g1 + 0], bfhi(xr[u][2]) + accP[4 * g1 + 1]);
        af[gp][3] = pack2(bflo(xr[u][3]) + accP[4 * g1 + 2], bfhi(xr[u][3]) + accP[4 * g1 + 3]);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
    }
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d_h(&mout, uX + kh * 8192, kh * 64, t * 64, pol_st);
      bulk_commit();
    }

    // ----------------------------------------------------------------- Stage 3: TriMul In K1_{i+1}
    ln_frag_128_ldg(af, gi2, bi2, t4, eps_tm2);
    float mA = 1.f, mB = 1.f;
    if (mask_mode != 0) load_mask_pair(mask, mask_mode, iw, jw + rowA, jw + rowB, L, mA, mB);

    // Double-buffered WGMMA (accP / accG) + double-buffered 8KB ab staging in uX[0..1]
    auto issueK1 = [&](float (&dst)[64], uint32_t widx) __attribute__((always_inline)) {
      const uint32_t s = widx & 1u;
      wait(su + B_AB_FULL + 8 * s, (widx >> 1) & 1u);
      fence_regs(dst);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        mma_rs_n128<0>(dst, af[ks], desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      }
      wg_commit();
    };

    issueK1(accP, w_ab);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint32_t wcur = w_ab + (uint32_t)b;
      if (b + 1 < 8) {
        if (b & 1) issueK1(accP, wcur + 1u);
        else issueK1(accG, wcur + 1u);
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      if (b & 1) fence_regs(accG);
      else fence_regs(accP);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (wcur & 1u));

      if (b >= 4) {
        if (wtid == 0) bulk_wait_read<3>();
        named_sync(1 + cw, 128);
      }
      const uint32_t sbuf = uTri + (uint32_t)(b & 3) * 8192u;
      if (b & 1) k1_epilogue_store(accG, mA, mB, sbuf, sts0, sts1);
      else k1_epilogue_store(accP, mA, mB, sbuf, sts0, sts1);
      fence_proxy_async();
      named_sync(1 + cw, 128);
      if (wtid == 0 && valid) {
        store_3d_h(&mab, sbuf, jw, iw, 64 * b, pol_st);
        bulk_commit();
      }
    }
    w_ab += 8u;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) fence_regs(af[ks]);

    if (wtid == 0) {
      bulk_wait_read<0>();
      arrive(su + B_TRI_EMPTY + 8 * cw);
      arrive(su + B_P_EMPTY + 8 * cw);
    }
  }
  if (wtid == 0) bulk_wait<0>();
}

// =================================================================================================
// DESIGN B: 3-Way 2-Tile (256-token SMEM-batched K1) Inference Kernel
//   - Streams Wg through F_AB -> frees 32 KB SMEM (`F_XN0`) to save pass-0 `xn2` (`256 x 128` across 2 CWs).
//   - Runs Stage 1 + Stage 2 for pass p=0 (saving `xn2_0` to `F_XN0`) and pass p=1 (keeping `xn2_1` in registers `af`).
//   - Runs Stage 3 `K1_{i+1}` streaming each 32 KB weight block ONCE across ALL 256 tokens:
//       * `accP` via `mma_ss_n128<0, 0>` from `F_XN0` (pass 0)
//       * `accG` via `mma_rs_n128<0>` from `af` (pass 1)
//       * Every K1 epilogue + `stsm_x4_t` + TMA 3D store is overlapped under Tensor Core WGMMAs!
// =================================================================================================
__global__ void __launch_bounds__(tmtr_inf::NTHR, 1) trimul_k3_trans_k1_infer_v2_sm90_kernel(
    const __grid_constant__ CUtensorMap mx,
    const __grid_constant__ CUtensorMap mtri,
    const __grid_constant__ CUtensorMap mwo,
    const __grid_constant__ CUtensorMap mwg,
    const __grid_constant__ CUtensorMap mwa,
    const __grid_constant__ CUtensorMap mwb,
    const __grid_constant__ CUtensorMap mwst,
    const __grid_constant__ CUtensorMap mwl2,
    const __grid_constant__ CUtensorMap mwlg2,
    const __grid_constant__ CUtensorMap mwr2,
    const __grid_constant__ CUtensorMap mwrg2,
    const __grid_constant__ CUtensorMap mout,
    const __grid_constant__ CUtensorMap mab,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo,
    const float* __restrict__ tgw, const float* __restrict__ tgb,
    const float* __restrict__ gi2, const float* __restrict__ bi2,
    const void* __restrict__ mask, int mask_mode,
    int L, int tiles, float eps_tm, float eps_tr, float eps_tm2) {
  using namespace tmtr_inf;
  constexpr int AB_PER_PASS = 3 + NCH;              // Wo0, Wo1, Wg, Trans[0..7] = 11
  constexpr int AB_PER_SUPER = 2 * AB_PER_PASS + 8; // 11 + 11 + 8 = 30
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);

  const int passes = (tiles + NCW - 1) / NCW;
  const int spasses = (passes + 1) / 2;
  const int first = (int)blockIdx.x, stride = (int)gridDim.x;
  const int nSuper = first < spasses ? (spasses - first + stride - 1) / stride : 0;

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
    pfTmaps(&mx, &mtri, &mwo, &mwg, &mwa, &mwb, &mwst, &mwl2, &mwlg2, &mwr2, &mwrg2, &mout, &mab);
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
  }
  __syncthreads();

  auto tileOf = [&](int sit, int p, int cw) {
    const int pass_idx = 2 * (first + sit * stride) + p;
    return min(NCW * pass_idx + cw, tiles - 1);
  };
  const int tiles_per_row = L >> 6;

  if (wg == 0) {
    reg_dealloc<40>();
    if (warp == 0 && lane == 0) {
      const uint64_t pol_s = l2_evict_first();
      int it = 0;
      for (int sit = 0; sit < nSuper; ++sit) {
        for (int p = 0; p < 2; ++p, ++it) {
          for (int cw = 0; cw < NCW; ++cw) {
            if (it > 0) wait_sleep(su + B_P_EMPTY + 8 * cw, (uint32_t)((it - 1) & 1));
            const int t = tileOf(sit, p, cw);
            expect_tx(su + B_P_FULL + 8 * cw, HT);
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
              load_2d_h(&mx, su + F_X + cw * HT + kh * 8192, su + B_P_FULL + 8 * cw, kh * 64, t * 64, pol_s);
            }
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      const uint64_t pol_s = l2_evict_first();
      int it = 0;
      for (int sit = 0; sit < nSuper; ++sit) {
        for (int p = 0; p < 2; ++p, ++it) {
          for (int cw = 0; cw < NCW; ++cw) {
            if (it > 0) wait_sleep(su + B_TRI_EMPTY + 8 * cw, (uint32_t)((it - 1) & 1));
            const int t = tileOf(sit, p, cw);
            const int iw = t / tiles_per_row;
            const int jw = (t - iw * tiles_per_row) << 6;
            expect_tx(su + B_TRI_FULL + 8 * cw, TRI_B);
#pragma unroll
            for (int kx = 0; kx < 4; ++kx) {
              load_3d_h(&mtri, su + F_TRI + cw * TRI_B + kx * 8192, su + B_TRI_FULL + 8 * cw, jw, iw, kx * 64, pol_s);
            }
          }
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint64_t pol_w = l2_evict_last();
      uint32_t w = 0;
      for (int sit = 0; sit < nSuper; ++sit) {
        for (int q = 0; q < AB_PER_SUPER; ++q, ++w) {
          const int s = (int)(w & 1u);
          const uint32_t u = w >> 1;
          if (u > 0) wait_sleep(su + B_AB_EMPTY + 8 * s, (u - 1) & 1);
          const uint32_t dst = su + F_AB + s * AB_B;
          expect_tx(su + B_AB_FULL + 8 * s, AB_B);
          if (q < 2 * AB_PER_PASS) {
            const int qp = q < AB_PER_PASS ? q : (q - AB_PER_PASS);
            if (qp < 2) {
              load_2d_h(&mwo, dst, su + B_AB_FULL + 8 * s, qp * 128, 0, pol_w);
              load_2d_h(&mwo, dst + 16384, su + B_AB_FULL + 8 * s, qp * 128 + 64, 0, pol_w);
            } else if (qp == 2) {
              load_2d_h(&mwg, dst, su + B_AB_FULL + 8 * s, 0, 0, pol_w);
              load_2d_h(&mwg, dst + 16384, su + B_AB_FULL + 8 * s, 64, 0, pol_w);
            } else {
              const int j = qp - 3;
#pragma unroll
              for (int c = 0; c < 2; ++c) {
                load_2d_h(&mwa, dst + c * 16384, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
                load_2d_h(&mwb, dst + c * 16384 + 8192, su + B_AB_FULL + 8 * s, c * 64, j * 64, pol_w);
              }
            }
          } else {
            const int b = q - 2 * AB_PER_PASS;
            const int row = (b & 3) * 64;
            const void* mg = (b < 4) ? static_cast<const void*>(&mwlg2) : static_cast<const void*>(&mwrg2);
            const void* mp = (b < 4) ? static_cast<const void*>(&mwl2) : static_cast<const void*>(&mwr2);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              load_2d_h(mg, dst + c * 16384, su + B_AB_FULL + 8 * s, c * 64, row, pol_w);
              load_2d_h(mp, dst + c * 16384 + 8192, su + B_AB_FULL + 8 * s, c * 64, row, pol_w);
            }
          }
        }
      }
    } else if (warp == 3 && lane == 0) {
      const uint64_t pol_w = l2_evict_last();
      const uint32_t total = (uint32_t)nSuper * 2u * NCH;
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

  reg_alloc<232>();
  const uint64_t pol_st = l2_evict_first();
  const int cw = wg - 1, wtid = tid & 127, w4 = wtid >> 5, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7;
  const uint32_t uX = su + F_X + cw * HT;
  const uint32_t uTri = su + F_TRI + cw * TRI_B;
  const uint32_t uXn0 = su + F_XN0 + cw * HT;
  const int lrow = 16 * w4 + r8 + 8 * (mat & 1), lcol8 = lane >> 4;
  const int tokc = 16 * w4 + ((mat & 1) ? 8 : 0);
  const int rowA = 16 * w4 + (lane >> 2), rowB = rowA + 8;
  const int chq = 8 * (mat >> 1) + r8;
  const uint32_t sts0 = (uint32_t)chq * 128u + (uint32_t)(((2 * w4 + (mat & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts1 = sts0 + 16u * 128u;

  auto at = [&](uint32_t base, int kb) __attribute__((always_inline)) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };

  uint32_t w_ab = 0;

  for (int sit = 0; sit < nSuper; ++sit) {
    const int pass0 = 2 * (first + sit * stride);

#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      const int tIdx = NCW * (pass0 + p) + cw;
      const bool valid = tIdx < tiles;
      const int t = valid ? tIdx : tiles - 1;
      const uint32_t it_ph = (uint32_t)p;

      float accP[64];
      float accG[64];

      // Stage 1: K3_i (Wg streamed via F_AB)
      {
        uint32_t fx[16][4];
        uint32_t fz[8][4];
        wait(su + B_TRI_FULL + 8 * cw, it_ph);
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
          const int krow = 16 * ks + r8 + ((mat & 2) ? 8 : 0);
          const uint32_t addr = uTri + (uint32_t)krow * 128u + (((uint32_t)(tokc * 2)) ^ (((uint32_t)krow & 7u) << 4));
          ldsm_x4_t(addr, fx[ks]);
        }
        if (p == 0) {
          fence_proxy_async();
          named_sync(1 + cw, 128);
          if (wtid == 0) arrive(su + B_TRI_EMPTY + 8 * cw);
        } else {
          named_sync(1 + cw, 128);
        }

        ln_frag_256(fx, go, bo, t4, eps_tm);

        const uint64_t dAB = desc_k128(su + F_AB);
        const uint32_t w0 = w_ab;
        const uint32_t w1 = w_ab + 1u;
        const uint32_t w2 = w_ab + 2u;

        wait(su + B_AB_FULL + 8 * (w0 & 1u), (w0 >> 1) & 1u);
        fence_regs(accP);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          mma_rs_n128<0>(accP, fx[ks], desc_off(dAB, (uint32_t)((w0 & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
        }
        wg_commit();

        wait(su + B_AB_FULL + 8 * (w1 & 1u), (w1 >> 1) & 1u);
        fence_regs(accP);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          mma_rs_n128<0>(accP, fx[8 + ks], desc_off(dAB, (uint32_t)((w1 & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), 1u);
        }
        wg_commit();

        // Retire Wo0 FIRST: frees fx[0..7] (32 regs -> 0B spill!) AND releases slot (w0&1) so Wg TMA overlaps LN_in(x)!
        wg_wait<1>();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) fence_regs(fx[ks]);
        if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w0 & 1u));

        // Overlap LN_in(x) under BOTH Wo1 WGMMA AND Wg TMA load!
        wait(su + B_P_FULL + 8 * cw, it_ph);
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(uX, kb), fz[kb]);
        ln_frag_128_smem(fz, su + F_LN, su + F_LN + 512, t4, eps_tm);

        wait(su + B_AB_FULL + 8 * (w2 & 1u), (w2 >> 1) & 1u);
        fence_regs(accG);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          mma_rs_n128<0>(accG, fz[ks], desc_off(dAB, (uint32_t)((w2 & 1u) * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
        }
        wg_commit();

        wg_wait<1>();
        fence_regs(accP);
#pragma unroll
        for (int ks = 8; ks < 16; ++ks) fence_regs(fx[ks]);
        if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w1 & 1u));

        wg_wait<0>();
        fence_regs(accG);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) fence_regs(fz[ks]);
        if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (w2 & 1u));
        w_ab += 3u;
      }

      // K3 Epilogue: y = bf16(x + P * sigmoid(G)) -> af + uX (scoped inside p loop!)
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
            const float s0 = sigmoid_t(accG[ai]), s1 = sigmoid_t(accG[ai + 1]);
            af[kb][e] = pack2(fmaf(accP[ai], s0, bflo(xr[u][e])), fmaf(accP[ai + 1], s1, bfhi(xr[u][e])));
          }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
      }

      // Stage 2: Transition_i
      ln_frag_128_smem(af, su + F_LN + 1024, su + F_LN + 1536, t4, eps_tr);

      const uint64_t dAB = desc_k128(su + F_AB);
      const uint64_t dW2 = gdesc(su + F_WS, 8192, 1024, 1);
      {
        uint32_t fh[4][4];
        auto issueExpand = [&](uint32_t widx) __attribute__((always_inline)) {
          const uint32_t s = widx & 1u;
          wait(su + B_AB_FULL + 8 * s, (widx >> 1) & 1u);
          fence_regs(accP);
          fence_regs(accG);
          wg_fence();
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            mma_rs_n128<0>(accG, af[ks], desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
          }
          wg_commit();
        };

        issueExpand(w_ab);

#pragma unroll
        for (int j = 0; j < NCH; ++j) {
          const uint32_t wcur = w_ab + (uint32_t)j;
          const int s = j & 1;
          if (j > 0) {
            wg_wait<1>();
            fence_regs(accP);
            if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((j - 1) & 1));
          }
          wg_wait<0>();
          fence_regs(accG);
          if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * (wcur & 1u));

#pragma unroll
          for (int g = 0; g < 8; ++g) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int e = 4 * g + 2 * r;
              fh[g >> 1][2 * (g & 1) + r] = pack2(
                  accG[e] * sigmoid_t(accG[e]) * accG[e + 32],
                  accG[e + 1] * sigmoid_t(accG[e + 1]) * accG[e + 33]);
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

          if (j + 1 < NCH) issueExpand(wcur + 1u);
        }
        w_ab += NCH;
        wg_wait<0>();
        fence_regs(accP);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) fence_regs(fh[ks]);
        if (wtid == 0) arrive(su + B_WS_EMPTY + 8 * ((NCH - 1) & 1));
      }

      // out = bf16(y + accP) -> af + uX -> TMA store mout
#pragma unroll
      for (int gb = 0; gb < 8; gb += 4) {
        uint32_t xr[4][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) ldsm_x4(at(uX, gb + u), xr[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int gp = gb + u;
          const int g0 = 2 * gp, g1 = 2 * gp + 1;
          af[gp][0] = pack2(bflo(xr[u][0]) + accP[4 * g0 + 0], bfhi(xr[u][0]) + accP[4 * g0 + 1]);
          af[gp][1] = pack2(bflo(xr[u][1]) + accP[4 * g0 + 2], bfhi(xr[u][1]) + accP[4 * g0 + 3]);
          af[gp][2] = pack2(bflo(xr[u][2]) + accP[4 * g1 + 0], bfhi(xr[u][2]) + accP[4 * g1 + 1]);
          af[gp][3] = pack2(bflo(xr[u][3]) + accP[4 * g1 + 2], bfhi(xr[u][3]) + accP[4 * g1 + 3]);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) stsm_x4(at(uX, gb + u), af[gb + u][0], af[gb + u][1], af[gb + u][2], af[gb + u][3]);
      }
      fence_proxy_async();
      named_sync(1 + cw, 128);
      if (wtid == 0 && valid) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) store_2d_h(&mout, uX + kh * 8192, kh * 64, t * 64, pol_st);
        bulk_commit();
      }

      // Compute xn2 = LN_128(out, gi2, bi2) in registers, then stage into uXn0 (p=0) or uX (p=1)
      ln_frag_128_ldg(af, gi2, bi2, t4, eps_tm2);
      if (p == 0) {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) stsm_x4(at(uXn0, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
        fence_proxy_async();
        named_sync(1 + cw, 128);
        if (wtid == 0) {
          bulk_wait_read<0>();
          arrive(su + B_P_EMPTY + 8 * cw);
        }
      } else {
        if (wtid == 0) bulk_wait_read<0>();  // wait for pass-1 mout TMA store to finish reading uX
        named_sync(1 + cw, 128);
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) stsm_x4(at(uX, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
        fence_proxy_async();
        named_sync(1 + cw, 128);
      }
    }

    // =========================================================================
    // STAGE 3: 256-Token SMEM-Batched K1_{i+1} (SS from uXn0 + SS from uX, 4-slot uTri ring!)
    // =========================================================================
    float mA0 = 1.f, mB0 = 1.f, mA1 = 1.f, mB1 = 1.f;
    if (mask_mode != 0) {
      const int t0m = min(NCW * pass0 + cw, tiles - 1);
      const int iw0m = t0m / tiles_per_row, jw0m = (t0m - iw0m * tiles_per_row) << 6;
      load_mask_pair(mask, mask_mode, iw0m, jw0m + rowA, jw0m + rowB, L, mA0, mB0);
      const int t1m = min(NCW * (pass0 + 1) + cw, tiles - 1);
      const int iw1m = t1m / tiles_per_row, jw1m = (t1m - iw1m * tiles_per_row) << 6;
      load_mask_pair(mask, mask_mode, iw1m, jw1m + rowA, jw1m + rowB, L, mA1, mB1);
    }

    float accP[64];
    float accG[64];

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      const uint32_t wcur = w_ab + (uint32_t)b;
      const uint32_t s = wcur & 1u;
      const uint32_t sbuf0 = uTri + (uint32_t)((2 * b) & 3) * 8192u;
      const uint32_t sbuf1 = uTri + (uint32_t)((2 * b + 1) & 3) * 8192u;

      wait(su + B_AB_FULL + 8 * s, (wcur >> 1) & 1u);
      {
        const uint64_t dAB = desc_k128(su + F_AB);
        const uint64_t dXn0 = desc_k128(uXn0);
        const uint64_t dXn1 = desc_k128(uX);
        fence_regs(accP);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          mma_ss_n128<0, 0>(
              accP,
              desc_off(dXn0, (uint32_t)((ks >> 2) * 8192 + (ks & 3) * 32)),
              desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)),
              ks > 0 ? 1u : 0u);
        }
        wg_commit();

        fence_regs(accG);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          mma_ss_n128<0, 0>(
              accG,
              desc_off(dXn1, (uint32_t)((ks >> 2) * 8192 + (ks & 3) * 32)),
              desc_off(dAB, (uint32_t)(s * AB_B + (ks >> 2) * 16384 + (ks & 3) * 32)),
              ks > 0 ? 1u : 0u);
        }
        wg_commit();
      }

      // Retire p=0 (accP) while p=1 (accG) is still running on Tensor Cores!
      wg_wait<1>();
      fence_regs(accP);
      if (b >= 2) {
        if (wtid == 0) bulk_wait_read<3>();
        named_sync(1 + cw, 128);
      }
      k1_epilogue_store(accP, mA0, mB0, sbuf0, sts0, sts1);
      fence_proxy_async();
      named_sync(1 + cw, 128);
      if (wtid == 0) {
        const int tIdx0 = NCW * pass0 + cw;
        if (tIdx0 < tiles) {
          const int iw0 = tIdx0 / tiles_per_row, jw0 = (tIdx0 - iw0 * tiles_per_row) << 6;
          store_3d_h(&mab, sbuf0, jw0, iw0, 64 * b, pol_st);
          bulk_commit();
        }
      }

      // Retire p=1 (accG) and release AB slot BEFORE p=1 epilogue so producer loads b+1 under p=1 epilogue!
      wg_wait<0>();
      fence_regs(accG);
      if (wtid == 0) arrive(su + B_AB_EMPTY + 8 * s);

      if (b >= 2) {
        if (wtid == 0) bulk_wait_read<3>();
        named_sync(1 + cw, 128);
      }
      k1_epilogue_store(accG, mA1, mB1, sbuf1, sts0, sts1);
      fence_proxy_async();
      named_sync(1 + cw, 128);
      if (wtid == 0) {
        const int tIdx1 = NCW * (pass0 + 1) + cw;
        if (tIdx1 < tiles) {
          const int iw1 = tIdx1 / tiles_per_row, jw1 = (tIdx1 - iw1 * tiles_per_row) << 6;
          store_3d_h(&mab, sbuf1, jw1, iw1, 64 * b, pol_st);
          bulk_commit();
        }
      }
    }
    w_ab += 8u;

    if (wtid == 0) {
      bulk_wait_read<0>();
      arrive(su + B_TRI_EMPTY + 8 * cw);
      arrive(su + B_P_EMPTY + 8 * cw);
    }
  }
  if (wtid == 0) bulk_wait<0>();
}

// =================================================================================================
// Host Launchers
// =================================================================================================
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

void check_common(const torch::Tensor& x, const torch::Tensor& tri,
                  const torch::Tensor& wg, const torch::Tensor& wo,
                  const torch::Tensor& wa, const torch::Tensor& wb, const torch::Tensor& wst,
                  int64_t& rows, int64_t& L, int64_t& M) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 4 && x.size(3) == 128,
              "x: contiguous bf16 [B, L, L, 128]");
  const int64_t B = x.size(0);
  L = x.size(1);
  TORCH_CHECK(x.size(2) == L && L % 64 == 0, "x: square L multiple of 64");
  rows = B * L;
  M = rows * L;
  TORCH_CHECK(M % 64 == 0 && M < (1ll << 31), "M must be a multiple of 64 and fit in int32");
  TORCH_CHECK(tri.is_cuda() && tri.scalar_type() == at::kBFloat16 && tri.is_contiguous() &&
                  tri.dim() == 3 && tri.size(0) == 256 && tri.size(1) == rows && tri.size(2) == L,
              "tri: contiguous bf16 [256, B*L, L]");
  TORCH_CHECK(wo.is_cuda() && wo.scalar_type() == at::kBFloat16 && wo.is_contiguous() && wo.sizes() == at::IntArrayRef({128, 256}), "wo");
  TORCH_CHECK(wg.is_cuda() && wg.scalar_type() == at::kBFloat16 && wg.is_contiguous() && wg.sizes() == at::IntArrayRef({128, 128}), "wg");
  TORCH_CHECK(wa.is_cuda() && wa.scalar_type() == at::kBFloat16 && wa.is_contiguous() && wa.sizes() == at::IntArrayRef({512, 128}), "wa");
  TORCH_CHECK(wb.is_cuda() && wb.scalar_type() == at::kBFloat16 && wb.is_contiguous() && wb.sizes() == at::IntArrayRef({512, 128}), "wb");
  TORCH_CHECK(wst.is_cuda() && wst.scalar_type() == at::kBFloat16 && wst.is_contiguous() && wst.sizes() == at::IntArrayRef({512, 128}), "wst");
}

void parse_mask(const c10::optional<torch::Tensor>& mask_opt, int64_t rows, int64_t L,
                torch::Tensor& mask_keep, const void*& mask_ptr, int& mask_mode) {
  mask_ptr = nullptr;
  mask_mode = 0;
  if (!mask_opt.has_value() || !mask_opt.value().defined()) return;
  torch::Tensor m = mask_opt.value();
  TORCH_CHECK(m.is_cuda(), "mask must be on CUDA");
  if (m.dim() == 1) {
    TORCH_CHECK(m.size(0) == rows, "1D token mask must have length B*L");
    if (m.scalar_type() != at::kBool && m.scalar_type() != at::kByte) m = m.to(at::kByte);
    mask_keep = m.contiguous();
    mask_ptr = mask_keep.data_ptr();
    mask_mode = 1;
  } else {
    m = m.reshape({rows, L});
    if (m.scalar_type() == at::kFloat) mask_mode = 2;
    else if (m.scalar_type() == at::kBFloat16) mask_mode = 3;
    else if (m.scalar_type() == at::kBool || m.scalar_type() == at::kByte) mask_mode = 4;
    else { m = m.to(at::kFloat); mask_mode = 2; }
    mask_keep = m.contiguous();
    mask_ptr = mask_keep.data_ptr();
  }
}
}  // namespace

torch::Tensor trimul_k3_trans_infer(
    torch::Tensor x, torch::Tensor tri,
    torch::Tensor wg, torch::Tensor wo,
    torch::Tensor gi, torch::Tensor bi,
    torch::Tensor go, torch::Tensor bo,
    torch::Tensor wa, torch::Tensor wb, torch::Tensor wst,
    torch::Tensor tgw, torch::Tensor tgb,
    double eps_tm, double eps_tr) {
  int64_t rows = 0, L = 0, M = 0;
  check_common(x, tri, wg, wo, wa, wb, wst, rows, L, M);
  auto out = torch::empty_like(x);
  const int tiles = (int)(M / 64);
  const int passes = (tiles + tmtr_inf::NCW - 1) / tmtr_inf::NCW;
  const int grid = std::min(passes, num_sms(x.get_device()));

  const CUtensorMap mx = map2_s(x.data_ptr(), 128, (uint64_t)M, 64, 64, "x");
  const CUtensorMap mtri = make_map_p<3>(tri.data_ptr(), {(uint64_t)L, (uint64_t)rows, 256}, {(uint64_t)L, (uint64_t)M},
                                         {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "tri");
  const CUtensorMap mwo = map2_w(wo.data_ptr(), 256, 128, 64, 128, "wo");
  const CUtensorMap mwg = map2_w(wg.data_ptr(), 128, 128, 64, 128, "wg");
  const CUtensorMap mwa = map2_w(wa.data_ptr(), 128, 512, 64, 64, "wa");
  const CUtensorMap mwb = map2_w(wb.data_ptr(), 128, 512, 64, 64, "wb");
  const CUtensorMap mwst = map2_w(wst.data_ptr(), 128, 512, 64, 64, "wst");
  const CUtensorMap mout = map2_s(out.data_ptr(), 128, (uint64_t)M, 64, 64, "out");

  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(trimul_k3_trans_infer_sm90_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, tmtr_inf::SMEM_RES));
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto f = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  trimul_k3_trans_infer_sm90_kernel<<<grid, tmtr_inf::NTHR, tmtr_inf::SMEM_RES, st>>>(
      mx, mtri, mwo, mwg, mwa, mwb, mwst, mout,
      f(gi), f(bi), f(go), f(bo), f(tgw), f(tgb),
      (int)L, tiles, (float)eps_tm, (float)eps_tr);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

std::vector<torch::Tensor> trimul_k3_trans_k1_infer_dispatch(
    torch::Tensor x, torch::Tensor tri,
    torch::Tensor wg, torch::Tensor wo,
    torch::Tensor gi, torch::Tensor bi,
    torch::Tensor go, torch::Tensor bo,
    torch::Tensor wa, torch::Tensor wb, torch::Tensor wst,
    torch::Tensor tgw, torch::Tensor tgb,
    torch::Tensor wl2, torch::Tensor wlg2, torch::Tensor wr2, torch::Tensor wrg2,
    torch::Tensor gi2, torch::Tensor bi2,
    c10::optional<torch::Tensor> mask_opt,
    double eps_tm, double eps_tr, double eps_tm2,
    int variant) {
  int64_t rows = 0, L = 0, M = 0;
  check_common(x, tri, wg, wo, wa, wb, wst, rows, L, M);
  for (const auto* w : {&wl2, &wlg2, &wr2, &wrg2}) {
    TORCH_CHECK(w->is_cuda() && w->scalar_type() == at::kBFloat16 && w->is_contiguous() && w->sizes() == at::IntArrayRef({256, 128}),
                "wl2/wlg2/wr2/wrg2: contiguous bf16 [256, 128]");
  }
  torch::Tensor mask_keep;
  const void* mask_ptr = nullptr;
  int mask_mode = 0;
  parse_mask(mask_opt, rows, L, mask_keep, mask_ptr, mask_mode);

  auto out = torch::empty_like(x);
  auto ab = x.new_empty({512, rows, L});

  const int tiles = (int)(M / 64);
  const int passes = (tiles + tmtr_inf::NCW - 1) / tmtr_inf::NCW;
  const int sms = num_sms(x.get_device());

  const CUtensorMap mx = map2_s(x.data_ptr(), 128, (uint64_t)M, 64, 64, "x");
  const CUtensorMap mtri = make_map_p<3>(tri.data_ptr(), {(uint64_t)L, (uint64_t)rows, 256}, {(uint64_t)L, (uint64_t)M},
                                         {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "tri");
  const CUtensorMap mwo = map2_w(wo.data_ptr(), 256, 128, 64, 128, "wo");
  const CUtensorMap mwg = map2_w(wg.data_ptr(), 128, 128, 64, 128, "wg");
  const CUtensorMap mwa = map2_w(wa.data_ptr(), 128, 512, 64, 64, "wa");
  const CUtensorMap mwb = map2_w(wb.data_ptr(), 128, 512, 64, 64, "wb");
  const CUtensorMap mwst = map2_w(wst.data_ptr(), 128, 512, 64, 64, "wst");
  const CUtensorMap mwl2 = map2_w(wl2.data_ptr(), 128, 256, 64, 64, "wl2");
  const CUtensorMap mwlg2 = map2_w(wlg2.data_ptr(), 128, 256, 64, 64, "wlg2");
  const CUtensorMap mwr2 = map2_w(wr2.data_ptr(), 128, 256, 64, 64, "wr2");
  const CUtensorMap mwrg2 = map2_w(wrg2.data_ptr(), 128, 256, 64, 64, "wrg2");
  const CUtensorMap mout = map2_s(out.data_ptr(), 128, (uint64_t)M, 64, 64, "out");
  const CUtensorMap mab = make_map_p<3>(ab.data_ptr(), {(uint64_t)L, (uint64_t)rows, 512}, {(uint64_t)L, (uint64_t)M},
                                        {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "ab");

  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto f = [](const torch::Tensor& t) { return t.data_ptr<float>(); };

  if (variant == 1) {
    static bool attr1 = false;
    if (!attr1) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(trimul_k3_trans_k1_infer_v1_sm90_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, tmtr_inf::SMEM_RES));
      attr1 = true;
    }
    const int grid = std::min(passes, sms);
    trimul_k3_trans_k1_infer_v1_sm90_kernel<<<grid, tmtr_inf::NTHR, tmtr_inf::SMEM_RES, st>>>(
        mx, mtri, mwo, mwg, mwa, mwb, mwst, mwl2, mwlg2, mwr2, mwrg2, mout, mab,
        f(gi), f(bi), f(go), f(bo), f(tgw), f(tgb), f(gi2), f(bi2),
        mask_ptr, mask_mode, (int)L, tiles, (float)eps_tm, (float)eps_tr, (float)eps_tm2);
  } else {
    static bool attr2 = false;
    if (!attr2) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(trimul_k3_trans_k1_infer_v2_sm90_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, tmtr_inf::SMEM_2TILE));
      attr2 = true;
    }
    const int spasses = (passes + 1) / 2;
    const int grid = std::min(spasses, sms);
    trimul_k3_trans_k1_infer_v2_sm90_kernel<<<grid, tmtr_inf::NTHR, tmtr_inf::SMEM_2TILE, st>>>(
        mx, mtri, mwo, mwg, mwa, mwb, mwst, mwl2, mwlg2, mwr2, mwrg2, mout, mab,
        f(gi), f(bi), f(go), f(bo), f(tgw), f(tgb), f(gi2), f(bi2),
        mask_ptr, mask_mode, (int)L, tiles, (float)eps_tm, (float)eps_tr, (float)eps_tm2);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return {out, ab};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("trimul_k3_trans_infer", &trimul_k3_trans_infer,
        "Design C: 2-way inference fusion (TriMul Out K3_i + Transition_i), bf16, d_pair=128");
  m.def("trimul_k3_trans_k1_infer", &trimul_k3_trans_k1_infer_dispatch,
        "Design A (variant=1, 128-tok) & Design B (variant=2, 256-tok SMEM-batched K1): 3-way inference fusion (K3_i + Transition_i + K1_{i+1})");
}
