// transition_bwd_unified_sm90a.cu — Breakthrough A: Zero-Redundant-Recompute Unified H100 (sm_90a)
// Transition Backward (D = 128, H = 512, pure BF16).
// SPDX-License-Identifier: Apache-2.0
//
// Architecture:
//   128 persistent CTAs = UNIFIED_REPL (16) replicas x 8 hidden slices (HS = 64).
//   Each CTA keeps its slice's Ws_s (16 KB) and [Wa_s; Wb_s] (32 KB) 100% resident in SMEM.
//   For each 64-row tile assigned to its replica:
//     - WG0 / WG1 (alternating tiles) compute dh = dy @ Ws_s, [a|b] = xn @ [Wa_s; Wb_s]^T,
//       SwiGLU backward (h, dA, dB) EXACTLY ONCE -> store (h, dA, dB) to SMEM for WG2,
//       AND immediately compute dxn_s = [dA | dB] @ [Wa_s; Wb_s] using the resident [Wa_s; Wb_s]
//       and issue Hopper TMA cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile
//       from a dedicated full SMEM staging tile per WG.
//     - WG2 (192 resident FP32 accumulators) accumulates dWa_s, dWb_s, dWs_s^T from (h, dA, dB)
//       and (dy, xn) concurrently with WG0/WG1's dxn_s GEMM and TMA reduce.
//   Epilogue:
//     - ln_bwd_only_k: high-occupancy, read-only-dxn LayerNorm backward + residual (no RFO stall).
//     - cudaMemsetAsync resets dxn_buf at 3.2 TB/s HBM3 SOL.
//     - reduce_partials_unified_k: reduces 16 dW replicas -> (dWa, dWb, dWs) and dgbw -> (dgamma, dbeta).
//
// DXN_MODE:
//   1: TMA cp.reduce.async.bulk.tensor.2d FP32 (32 KB staging/WG, V_NIN=2) — exact FP32 accumulation
//   4: TMA cp.reduce.async.bulk.tensor.2d BF16 (16 KB staging/WG, V_NIN=3, stsm_x4) — 2x lower L2/HBM traffic

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tmn_kernels.cuh"
#include "transition_wgmma.cuh"

using namespace tmn;
using namespace tmn::sm90;

#ifndef UNIFIED_REPL
#define UNIFIED_REPL 16
#endif
#ifndef DXN_MODE
#define DXN_MODE 1
#endif
#ifndef SIGMOID_TANH
#define SIGMOID_TANH 1
#endif

namespace unified_bwd {

constexpr int D_ = 128;
constexpr int H_ = 512;
constexpr int HS = 64;
constexpr int NSL = H_ / HS;                  // 8 hidden slices
constexpr int REPL = UNIFIED_REPL;            // 16 replicas
constexpr int NCTA = NSL * REPL;              // 128 unified CTAs
constexpr int WGR = 64;                       // 64 rows per tile

// ---- Shared memory layout (H100 max dynamic SMEM = 232,448 B)
constexpr int W_WS = 0;                       // 16 KB: Ws_s [128, 64] bf16
constexpr int W_WAB = 16384;                  // 32 KB: [Wa_s; Wb_s] packed as 2 x 16 KB col blocks
constexpr int V_IN = 49152;
constexpr int V_INB = 32768;                  // per 64-row tile: dy 16 KB (+0), xn 16 KB (+16384)
constexpr int V_XN = 16384;
#if DXN_MODE == 1
constexpr int V_NIN = 2;                      // 2 x 32 KB = 64 KB -> leaves 64 KB (32 KB/WG) for FP32 staging
constexpr int V_DXN_B = 32768;
#elif DXN_MODE == 4
constexpr int V_NIN = 3;                      // 3 x 32 KB = 96 KB -> leaves 32 KB (16 KB/WG) for BF16 staging
constexpr int V_DXN_B = 16384;
#else
constexpr int V_NIN = 4;
constexpr int V_DXN_B = 0;
#endif
constexpr int V_HDB = V_IN + V_NIN * V_INB;
constexpr int V_HB = 24576;                   // h, dA, dB: 3 x [64, 64] bf16 = 24 KB per WG
constexpr int V_DXN = V_HDB + 2 * V_HB;
constexpr int V_BAR = V_DXN + 2 * V_DXN_B;
constexpr int SMEM_BYTES = 232448;
static_assert(V_BAR + 128 <= SMEM_BYTES, "shared memory budget exceeded");

// ---- Register budgets after setmaxnreg (launched with 384 threads = 3 WGs x 168 regs)
constexpr int GREG = 136;
constexpr int AREG = 232;
static_assert(2 * GREG + AREG <= 504, "register budget exceeded");

TMN_DEVI float warp_sum(float x) {
#pragma unroll
  for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(0xffffffffu, x, k);
  return x;
}

#if SIGMOID_TANH
TMN_DEVI float sigmoid_kit(float a) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a));
  return fmaf(0.5f, t, 0.5f);
}
#else
TMN_DEVI float sigmoid_kit(float a) {
  return rcpf(__fadd_rn(1.f, ex2f(__fmul_rn(-1.4426950408889634f, a))));
}
#endif

TMN_DEVI uint64_t dsc_(uint32_t addr, uint32_t lbo, uint32_t sbo) { return smem_desc(addr, lbo, sbo, 1); }
TMN_DEVI uint64_t dk64(uint32_t base, int ks) { return dsc_(base + (ks >> 2) * 8192 + (ks & 3) * 32, 16, 1024); }
TMN_DEVI uint64_t dk128(uint32_t base, int ks) { return dsc_(base + (ks >> 2) * 16384 + (ks & 3) * 32, 16, 1024); }
TMN_DEVI uint64_t dmn(uint32_t base, int ks, uint32_t lbo) { return dsc_(base + ks * 2048, lbo, 1024); }

TMN_DEVI void mbar_arrive_rlx(uint64_t* bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.relaxed.cluster.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(bar)) : "memory");
}
TMN_DEVI void mbar_expect_rlx(uint64_t* bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

TMN_DEVI void mma128_rs(float (&d)[64], const uint32_t (&a)[4], uint32_t desc_lo, uint32_t desc_hi, uint32_t off16, int accumulate) {
  asm volatile(
      "{\n .reg .pred p;\n .reg .b32 lo;\n .reg .b64 dsc;\n"
      " setp.ne.b32 p, %71, 0;\n add.u32 lo, %68, %70;\n mov.b64 dsc, {lo, %69};\n"
      " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, dsc, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(desc_lo), "r"(desc_hi), "r"(off16), "r"(accumulate));
}

template <class... M>
TMN_DEVI void pfTmaps(const M*... m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const void* const ms[] = {static_cast<const void*>(m)...};
#pragma unroll
  for (const void* x : ms) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory");
  }
#endif
}

TMN_DEVI void tma_load_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      " cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}

TMN_DEVI void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

TMN_DEVI void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

TMN_DEVI void tma_reduce_add_2d(const CUtensorMap* map, const void* src, int c0, int c1) {
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}

struct UnifiedBars {
  uint64_t w_full;
  uint64_t in_full[V_NIN];
  uint64_t hdb_full[2];
  uint64_t hdb_free[2];
};

struct UnifiedPar {
  const CUtensorMap *dy, *xn, *ws, *wa, *wb;
  const CUtensorMap* dxn_map;
  void* dxn_buf;
  float* partw;
  int M, tiles64;
};

TMN_DEVI void issue_in(const UnifiedPar& p, uint8_t* sm, UnifiedBars* b, int repl, int i, int part) {
  const int buf = i % V_NIN;
  const int row = (repl + i * REPL) * WGR;
  uint8_t* d = sm + V_IN + buf * V_INB;
  mbar_expect_rlx(&b->in_full[buf], 8192);
  tma_load_2d(d + part * 8192, part < 2 ? p.dy : p.xn, &b->in_full[buf], (part & 1) * 64, row);
}

TMN_DEVI void unified_gate_dx_wg(const UnifiedPar& p, uint8_t* sm, UnifiedBars* b,
                                 int n_local, int repl, int wg, int wtid, int warp, int lane) {
  const uint32_t su = smem_u32(sm);
  const uint64_t wab_bd = dsc_(su + W_WAB, 16384, 1024);
  const uint32_t wab_lo = (uint32_t)wab_bd, wab_hi = (uint32_t)(wab_bd >> 32);
  const int r0 = 16 * warp + (lane >> 2);

  mbar_wait(&b->w_full, 0);

  for (int i = wg; i < n_local; i += 2) {
    const int buf = i % V_NIN;
    const uint32_t inu = su + V_IN + buf * V_INB;
    const uint32_t hdbu = su + V_HDB + wg * V_HB;
    mbar_wait(&b->in_full[buf], (i / V_NIN) & 1);

    // ---- Stage 1: dh = dy @ Ws_s (m64n64) and [a|b] = xn @ [Wa_s; Wb_s]^T (m64n128)
    float acc[32], AB[64];
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
#pragma unroll
    for (int e = 0; e < 64; ++e) AB[e] = 0.f;
    fence_regs(acc);
    fence_regs(AB);
    wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) mma64<0, 1>(acc, dk64(inu, ks), dmn(su + W_WS, ks, 16), ks > 0);
    wgmma_commit();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) mma128<0, 0>(AB, dk64(inu + V_XN, ks), dk128(su + W_WAB, ks), ks > 0);
    wgmma_commit();

    wgmma_wait<1>();
    fence_regs(acc);
    uint32_t dhp[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) dhp[e] = pack_bf16(acc[2 * e], acc[2 * e + 1]);

    wgmma_wait<0>();
    fence_regs(AB);

    if (i >= 2) mbar_wait(&b->hdb_free[wg], ((i >> 1) - 1) & 1);

    // ---- Stage 2: SwiGLU backward -> store (h, dA, dB) to SMEM AND capture fab[8][4]
    uint32_t fab[8][4];
    {
      const int m = lane >> 3, row_s = 16 * warp + 8 * (m & 1) + (lane & 7);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t hp[4], dap[4], dbp[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int e = 4 * j + q;
          const float a0 = AB[4 * (e >> 1) + 2 * (e & 1)], a1 = AB[4 * (e >> 1) + 2 * (e & 1) + 1];
          const float b0 = AB[4 * ((e >> 1) + 8) + 2 * (e & 1)], b1 = AB[4 * ((e >> 1) + 8) + 2 * (e & 1) + 1];
          const float g0 = bf16lo(dhp[e]), g1 = bf16hi(dhp[e]);
          const float s0 = sigmoid_kit(a0), s1 = sigmoid_kit(a1), l0 = a0 * s0, l1 = a1 * s1;
          hp[q] = pack_bf16(l0 * b0, l1 * b1);
          dap[q] = pack_bf16((g0 * b0) * (s0 + l0 * (1.f - s0)), (g1 * b1) * (s1 + l1 * (1.f - s1)));
          dbp[q] = pack_bf16(g0 * l0, g1 * l1);
          fab[j][q] = dap[q];
          fab[j + 4][q] = dbp[q];
        }
        const uint32_t off = swz128((uint32_t)row_s, (uint32_t)((2 * j + (m >> 1)) * 16));
        stsm_x4(hdbu + off, hp[0], hp[1], hp[2], hp[3]);
        stsm_x4(hdbu + 8192 + off, dap[0], dap[1], dap[2], dap[3]);
        stsm_x4(hdbu + 16384 + off, dbp[0], dbp[1], dbp[2], dbp[3]);
      }
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(&b->hdb_full[wg]);

    // ---- Stage 3: dxn_s[64, 128] = [dA_s | dB_s] @ [Wa_s; Wb_s] using resident W_WAB
    float dxn[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) dxn[e] = 0.f;
    fence_regs(dxn);
    wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      mma128_rs(dxn, fab[ks], wab_lo, wab_hi, (uint32_t)(ks * 2048) >> 4, ks > 0);
    }
    wgmma_commit();
    // Hide previous tile's TMA read-wait behind dxn WGMMA!
    if (i >= 2) {
      if (wtid == 0) tma_store_wait_read<0>();
      named_bar_sync(2 + wg, 128);
    }
    wgmma_wait<0>();
    fence_regs(dxn);

    // ---- Stage 4: TMA reduce-add dxn_s into global dxn_buf[row : row+64, 0:128]
    const int grow = (repl + i * REPL) * WGR;
#if DXN_MODE == 1
    // FP32 TMA reduce: 4 x [64, 32] 128B-swizzled boxes = 32 KB
    const uint32_t dxnu = su + V_DXN + wg * V_DXN_B;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t box_base = dxnu + q * 8192;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int gi = q * 4 + g;
        const int c_in_box = 8 * g + 2 * (lane & 3);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t rr = (uint32_t)(r0 + 8 * h);
          const uint32_t off = swz128(rr, (uint32_t)(c_in_box * 4));
          sts64f(box_base + off, dxn[4 * gi + 2 * h], dxn[4 * gi + 2 * h + 1]);
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(2 + wg, 128);
    if (wtid == 0) {
      uint8_t* sbase = sm + V_DXN + wg * V_DXN_B;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        tma_reduce_add_2d(p.dxn_map, sbase + q * 8192, q * 32, grow);
      }
      tma_store_commit();
    }
#elif DXN_MODE == 4
    // BF16 TMA reduce: 2 x [64, 64] 128B-swizzled boxes = 16 KB, stored via stsm_x4!
    const uint32_t dxnu = su + V_DXN + wg * V_DXN_B;
    const int m = lane >> 3, row_s = 16 * warp + 8 * (m & 1) + (lane & 7);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int e = 4 * j + q, k = 4 * (e >> 1) + 2 * (e & 1);
        v[q] = pack_bf16(dxn[k], dxn[k + 1]);
      }
      stsm_x4(dxnu + (j >> 2) * 8192 + swz128((uint32_t)row_s, (uint32_t)((2 * (j & 3) + (m >> 1)) * 16)),
              v[0], v[1], v[2], v[3]);
    }
    fence_proxy_async();
    named_bar_sync(2 + wg, 128);
    if (wtid == 0) {
      uint8_t* sbase = sm + V_DXN + wg * V_DXN_B;
      tma_reduce_add_2d(p.dxn_map, sbase, 0, grow);
      tma_reduce_add_2d(p.dxn_map, sbase + 8192, 64, grow);
      tma_store_commit();
    }
#endif
  }
  if (wtid == 0) tma_store_wait_all();
}

TMN_DEVI void unified_grad_wg(const UnifiedPar& p, uint8_t* sm, UnifiedBars* b,
                              int n_local, int cta, int wtid, int warp, int lane) {
  const uint32_t su = smem_u32(sm);
  const int slice = cta % NSL;
  const int repl = cta / NSL;

  if (wtid == 0) {
    mbar_expect_rlx(&b->w_full, 49152);
    tma_load_2d_el(sm + W_WS, p.ws, &b->w_full, slice * HS, 0);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      tma_load_2d_el(sm + W_WAB + c * 16384, p.wa, &b->w_full, c * 64, slice * HS);
      tma_load_2d_el(sm + W_WAB + c * 16384 + 8192, p.wb, &b->w_full, c * 64, slice * HS);
    }
  }
  if (lane == 0) {
    for (int i = 0; i < V_NIN && i < n_local; ++i) issue_in(p, sm, b, repl, i, warp);
  }

  float dA[64], dB[64], dS[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) { dA[e] = 0.f; dB[e] = 0.f; dS[e] = 0.f; }

  for (int i = 0; i < n_local; ++i) {
    const uint32_t inu = su + V_IN + (i % V_NIN) * V_INB;
    const uint32_t hdbu = su + V_HDB + (i & 1) * V_HB;
    mbar_wait(&b->hdb_full[i & 1], (i >> 1) & 1);
    fence_regs(dA);
    fence_regs(dB);
    fence_regs(dS);
    wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma128<1, 1>(dA, dmn(hdbu + 8192, ks, 16), dmn(inu + V_XN, ks, 8192), 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma128<1, 1>(dB, dmn(hdbu + 16384, ks, 16), dmn(inu + V_XN, ks, 8192), 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma128<1, 1>(dS, dmn(hdbu, ks, 16), dmn(inu, ks, 8192), 1);
    wgmma_commit();
    if constexpr (V_NIN > 2) {
      if (lane == 0 && i > 0 && i - 1 + V_NIN < n_local) {
        issue_in(p, sm, b, repl, i - 1 + V_NIN, warp);
      }
    }
    wgmma_wait<0>();
    if (wtid == 0) mbar_arrive_rlx(&b->hdb_free[i & 1]);
    if constexpr (V_NIN == 2) {
      if (lane == 0 && i + 2 < n_local) {
        issue_in(p, sm, b, repl, i + 2, warp);
      }
    }
  }
  wgmma_wait<0>();
  fence_regs(dA);
  fence_regs(dB);
  fence_regs(dS);

  float* base = p.partw + (size_t)cta * 3 * HS * D_;
  const int r0 = 16 * warp + (lane >> 2);
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const int c = 8 * g + 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float* q = base + (r0 + 8 * h) * D_ + c;
      stg64f(q, dA[4 * g + 2 * h], dA[4 * g + 2 * h + 1]);
      stg64f(q + HS * D_, dB[4 * g + 2 * h], dB[4 * g + 2 * h + 1]);
      stg64f(q + 2 * HS * D_, dS[4 * g + 2 * h], dS[4 * g + 2 * h + 1]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(384, 1)
transition_bwd_unified_sm90a_kernel(
    const __grid_constant__ CUtensorMap mdy,
    const __grid_constant__ CUtensorMap mxn,
    const __grid_constant__ CUtensorMap mws,
    const __grid_constant__ CUtensorMap mwa,
    const __grid_constant__ CUtensorMap mwb,
    const __grid_constant__ CUtensorMap mdxn,
    void* __restrict__ dxn_buf,
    float* __restrict__ partw,
    int M, int tiles64) {
  const UnifiedPar p{&mdy, &mxn, &mws, &mwa, &mwb, &mdxn, dxn_buf, partw, M, tiles64};
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int cta = blockIdx.x;
  const int repl = cta / NSL;
  const int n_local = tiles64 > repl ? (tiles64 - repl + REPL - 1) / REPL : 0;

  UnifiedBars* b = reinterpret_cast<UnifiedBars*>(sm + V_BAR);
  if (tid == 0) {
    pfTmaps(&mdy, &mxn, &mws, &mwa, &mwb, &mdxn);
    mbar_init(&b->w_full, 1);
    for (int k = 0; k < V_NIN; ++k) mbar_init(&b->in_full[k], 4);
    for (int k = 0; k < 2; ++k) {
      mbar_init(&b->hdb_full[k], 4);
      mbar_init(&b->hdb_free[k], 1);
    }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg < 2) {
    setmaxnreg_dec<GREG>();
    unified_gate_dx_wg(p, sm, b, n_local, repl, wg, wtid, warp, lane);
    return;
  }
  setmaxnreg_inc<AREG>();
  unified_grad_wg(p, sm, b, n_local, cta, wtid, warp, lane);
}

// ============================================================================
// Kernel 2A: High-occupancy Read-Only-DXN LayerNorm Backward + Residual
// Separate cudaMemsetAsync resets dxn_buf at 3.2 TB/s without RFO stalls!
// ============================================================================
template <bool BF16_DXN>
__global__ void __launch_bounds__(128, 8)
ln_bwd_only_k(const void* __restrict__ dxn_buf,
              const __nv_bfloat16* __restrict__ x,
              const __nv_bfloat16* __restrict__ dy,
              const float* __restrict__ rstd,
              const float* __restrict__ c1,
              const float* __restrict__ gamma,
              __nv_bfloat16* __restrict__ dx,
              float* __restrict__ dgbw,
              int M) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int gw = blockIdx.x * 4 + warp;
  const int nw = gridDim.x * 4;
  const int c = 4 * lane;

  const float4 gm = __ldg(reinterpret_cast<const float4*>(gamma + c));
  const float g0 = gm.x, g1 = gm.y, g2 = gm.z, g3 = gm.w;

  float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
  float db0 = 0.f, db1 = 0.f, db2 = 0.f, db3 = 0.f;

  for (int row = gw; row < M; row += nw) {
    const size_t ro = (size_t)row * D_ + c;
    const float R = __ldg(rstd + row);
    const float off1 = __ldg(c1 + row);
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + ro));
    const uint2 dyv = __ldg(reinterpret_cast<const uint2*>(dy + ro));

    uint32_t dn0, dn1;
    if constexpr (BF16_DXN) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(dxn_buf) + ro));
      dn0 = v.x; dn1 = v.y;
    } else {
      const float4 v = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dxn_buf) + ro));
      dn0 = pack_bf16(v.x, v.y); dn1 = pack_bf16(v.z, v.w);
    }

    const float n0 = bf16lo(dn0), n1 = bf16hi(dn0), n2 = bf16lo(dn1), n3 = bf16hi(dn1);
    const float xh0 = fmaf(bf16lo(xv.x), R, -off1);
    const float xh1 = fmaf(bf16hi(xv.x), R, -off1);
    const float xh2 = fmaf(bf16lo(xv.y), R, -off1);
    const float xh3 = fmaf(bf16hi(xv.y), R, -off1);
    const float w0 = g0 * n0, w1 = g1 * n1, w2 = g2 * n2, w3 = g3 * n3;
    float ca = (xh0 * w0 + xh1 * w1) + (xh2 * w2 + xh3 * w3);
    float cbt = (w0 + w1) + (w2 + w3);
    dg0 += n0 * xh0; dg1 += n1 * xh1; dg2 += n2 * xh2; dg3 += n3 * xh3;
    db0 += n0; db1 += n1; db2 += n2; db3 += n3;
    ca = warp_sum(ca) * (1.f / D_);
    cbt = warp_sum(cbt) * (1.f / D_);
    const uint32_t o0 = pack_bf16((w0 - (xh0 * ca + cbt)) * R, (w1 - (xh1 * ca + cbt)) * R);
    const uint32_t o1 = pack_bf16((w2 - (xh2 * ca + cbt)) * R, (w3 - (xh3 * ca + cbt)) * R);
    uint2 o;
    o.x = pack_bf16(bf16lo(o0) + bf16lo(dyv.x), bf16hi(o0) + bf16hi(dyv.x));
    o.y = pack_bf16(bf16lo(o1) + bf16lo(dyv.y), bf16hi(o1) + bf16hi(dyv.y));
    *reinterpret_cast<uint2*>(dx + ro) = o;
  }

  // Reduce 4 warps per CTA in shared memory -> 1 row per CTA (cuts reduce_partials from 75 us -> 12 us)
  __shared__ float sg[4][128];
  __shared__ float sb[4][128];
  sg[warp][c + 0] = dg0; sg[warp][c + 1] = dg1; sg[warp][c + 2] = dg2; sg[warp][c + 3] = dg3;
  sb[warp][c + 0] = db0; sb[warp][c + 1] = db1; sb[warp][c + 2] = db2; sb[warp][c + 3] = db3;
  __syncthreads();
  pdl_trigger();
  if (warp == 0) {
    float* out_row = dgbw + (size_t)blockIdx.x * 256 + c;
    *reinterpret_cast<float4*>(out_row) = make_float4(
        (sg[0][c + 0] + sg[1][c + 0]) + (sg[2][c + 0] + sg[3][c + 0]),
        (sg[0][c + 1] + sg[1][c + 1]) + (sg[2][c + 1] + sg[3][c + 1]),
        (sg[0][c + 2] + sg[1][c + 2]) + (sg[2][c + 2] + sg[3][c + 2]),
        (sg[0][c + 3] + sg[1][c + 3]) + (sg[2][c + 3] + sg[3][c + 3]));
    *reinterpret_cast<float4*>(out_row + 128) = make_float4(
        (sb[0][c + 0] + sb[1][c + 0]) + (sb[2][c + 0] + sb[3][c + 0]),
        (sb[0][c + 1] + sb[1][c + 1]) + (sb[2][c + 1] + sb[3][c + 1]),
        (sb[0][c + 2] + sb[1][c + 2]) + (sb[2][c + 2] + sb[3][c + 2]),
        (sb[0][c + 3] + sb[1][c + 3]) + (sb[2][c + 3] + sb[3][c + 3]));
  }
}

// ============================================================================
// Kernel 2B: Reduce partw (REPL replicas -> dWa, dWb, dWs) + dgbw -> dgamma, dbeta
// ============================================================================
template <typename T> __device__ T dw_val(float v) { return v; }
template <> __device__ __nv_bfloat16 dw_val(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__global__ void reduce_partials_unified_k(const float* __restrict__ ws,
                                          T* __restrict__ dWa,
                                          T* __restrict__ dWb,
                                          T* __restrict__ dWs,
                                          const float* __restrict__ dgbw,
                                          int affine_rows,
                                          float* __restrict__ dgam,
                                          float* __restrict__ dbeta) {
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  constexpr int B_WS = 2 * NSL * HS * D_ / 256;
  constexpr int B_AFF = 3 * NSL * HS * D_ / 256;
  if (blockIdx.x >= B_AFF) {
    pdl_wait();
    const int c = (blockIdx.x - B_AFF) * 32 + (tid & 31);
    const int part = tid >> 5;
    float g = 0.f, b = 0.f;
    for (int r = part; r < affine_rows; r += 8) {
      g += dgbw[(size_t)r * 256 + c];
      b += dgbw[(size_t)r * 256 + 128 + c];
    }
    __shared__ float scratch[512];
    scratch[tid] = g;
    scratch[256 + tid] = b;
    __syncthreads();
    if (tid < 32) {
      float gs = 0.f, bs = 0.f;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        gs += scratch[p * 32 + tid];
        bs += scratch[256 + p * 32 + tid];
      }
      dgam[c] = gs;
      dbeta[c] = bs;
    }
    return;
  }
  if (blockIdx.x >= B_WS) {
    const int tile = blockIdx.x - B_WS;
    const int h0 = (tile / (D_ / 16)) * 16;
    const int d0 = (tile % (D_ / 16)) * 16;
    const int h = h0 + tid / 16, d = d0 + tid % 16;
    const int slice = h / 64, hs = h % 64;
    float v = 0.f;
    for (int r = 0; r < REPL; ++r) v += ws[((size_t)(r * NSL + slice) * 3 + 2) * HS * D_ + hs * D_ + d];
    __shared__ float transpose[16][17];
    transpose[tid / 16][tid % 16] = v;
    __syncthreads();
    dWs[(size_t)(d0 + tid / 16) * H_ + h0 + tid % 16] = dw_val<T>(transpose[tid % 16][tid / 16]);
    return;
  }
  const int which = idx / (NSL * HS * D_);
  const int rem = idx % (NSL * HS * D_);
  const int slice = rem / (HS * D_);
  const int hs = (rem / D_) % HS;
  const int d = rem % D_;
  float v = 0.f;
  for (int r = 0; r < REPL; ++r) v += ws[((size_t)(r * NSL + slice) * 3 + which) * HS * D_ + hs * D_ + d];
  const T o = dw_val<T>(v);
  if (which == 0) dWa[(slice * HS + hs) * D_ + d] = o;
  else dWb[(slice * HS + hs) * D_ + d] = o;
}

// ============================================================================
// Host TMA descriptor cache & persistent zeroed dxn_buf workspace
// ============================================================================
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                 const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    if (e != cudaSuccess || p == nullptr)
      throw std::runtime_error("cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}

using Key = std::array<uint64_t, 7>;

const CUtensorMap& tile_map(const torch::Tensor& t, CUtensorMapDataType dt, uint32_t elem_bytes,
                            uint32_t d_inner, uint32_t d_outer,
                            uint32_t box_inner, uint32_t box_outer,
                            CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  static std::map<Key, CUtensorMap> cache;
  static std::mutex lock;
  const Key key{reinterpret_cast<uint64_t>(t.data_ptr()), (uint64_t)dt, d_inner, d_outer, box_inner, box_outer, (uint64_t)l2p};
  std::lock_guard<std::mutex> guard(lock);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  CUtensorMap map{};
  const cuuint64_t dims[2] = {d_inner, d_outer};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(d_inner) * elem_bytes};
  const cuuint32_t box[2] = {box_inner, box_outer};
  const cuuint32_t elem[2] = {1, 1};
  if (cudaSetDevice(t.get_device()) != cudaSuccess)
    throw std::runtime_error("cudaSetDevice failed before cuTensorMapEncodeTiled");
  CUresult r = encoder()(&map, dt, 2, t.data_ptr(), dims, strides, box, elem,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                         l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed");
  return cache.emplace(key, map).first->second;
}

template <typename... KA, typename... A>
inline void pdl_launch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, A&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}

torch::Tensor get_zeroed_dxn_buf(const torch::Tensor& ref, int64_t M) {
  static std::map<int, torch::Tensor> bufs;
  static std::mutex lock;
  std::lock_guard<std::mutex> guard(lock);
  const int dev = ref.get_device();
  auto dtype = (DXN_MODE == 4) ? torch::kBFloat16 : torch::kFloat32;
  auto it = bufs.find(dev);
  if (it == bufs.end() || it->second.size(0) < M) {
    bufs[dev] = torch::zeros({M, D_}, ref.options().dtype(dtype));
  }
  return bufs[dev].narrow(0, 0, M);
}

void expect(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("transition unified bwd sm90a: ") + what);
}

}  // namespace unified_bwd

std::vector<torch::Tensor> transition_bwd_unified_sm90a(
    torch::Tensor dy, torch::Tensor x, torch::Tensor xn,
    torch::Tensor rstd, torch::Tensor c1, torch::Tensor gamma,
    torch::Tensor wa, torch::Tensor wb, torch::Tensor ws,
    bool fp32_dw) {
  using namespace unified_bwd;
  c10::cuda::CUDAGuard guard(x.device());
  expect(cudaSetDevice(x.get_device()) == cudaSuccess, "CUDA context initialization failed");

  const int64_t M = x.size(0), D = x.size(1), H = wa.size(0);
  expect(dy.is_cuda() && dy.is_contiguous() && dy.scalar_type() == torch::kBFloat16, "dy must be contiguous cuda bf16");
  expect(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous cuda bf16");
  expect(xn.is_cuda() && xn.is_contiguous() && xn.scalar_type() == torch::kBFloat16, "xn must be contiguous cuda bf16");
  expect(D == D_ && H == H_, "built for D=128, H=512 only");
  expect(M % WGR == 0, "M must be a multiple of 64");
  expect(gamma.scalar_type() == torch::kFloat32 && rstd.scalar_type() == torch::kFloat32 && c1.scalar_type() == torch::kFloat32,
         "gamma/rstd/c1 must be fp32");
  expect(wa.is_contiguous() && wb.is_contiguous() && ws.is_contiguous(), "weights must be contiguous");
  expect(ws.size(0) == D_ && ws.size(1) == H_, "ws must be [128, 512]");

  auto f32 = x.options().dtype(torch::kFloat32);
  auto dx = torch::empty_like(x);
  auto dgam = torch::empty({D_}, f32);
  auto dbeta = torch::empty({D_}, f32);
  auto partw = torch::empty({NCTA * 3 * HS * D_}, f32);
  auto dWa = torch::empty(wa.sizes(), fp32_dw ? f32 : wa.options());
  auto dWb = torch::empty(wb.sizes(), fp32_dw ? f32 : wb.options());
  auto dWs = torch::empty(ws.sizes(), fp32_dw ? f32 : ws.options());

  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device()));
  const int ln_grid = sms * 8;
  const int affine_rows = ln_grid;
  auto dgbw = torch::empty({affine_rows * 256}, f32);
  auto dxn_buf = get_zeroed_dxn_buf(x, M);

  auto stream = at::cuda::getCurrentCUDAStream();

  static const bool ready = [] {
    cudaError_t e = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(transition_bwd_unified_sm90a_kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("transition_bwd_unified_sm90a smem opt-in: ") + cudaGetErrorString(e));
    return true;
  }();
  (void)ready;

  const auto& mdy = tile_map(dy, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, M, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  const auto& mxn = tile_map(xn, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, M, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  const auto& mws = tile_map(ws, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, H_, D_, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const auto& mwa = tile_map(wa, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, H_, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const auto& mwb = tile_map(wb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, H_, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
#if DXN_MODE == 4
  const auto& mdxn = tile_map(dxn_buf, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, M, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
#else
  const auto& mdxn = tile_map(dxn_buf, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, D_, M, 32, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
#endif

  transition_bwd_unified_sm90a_kernel<<<NCTA, 384, SMEM_BYTES, stream>>>(
      mdy, mxn, mws, mwa, mwb, mdxn,
      dxn_buf.data_ptr(), partw.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(M / WGR));

  ln_bwd_only_k<(DXN_MODE == 4)><<<ln_grid, 128, 0, stream>>>(
      dxn_buf.data_ptr(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
      rstd.data_ptr<float>(), c1.data_ptr<float>(), gamma.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
      dgbw.data_ptr<float>(), static_cast<int>(M));

  const int work = 3 * NSL * HS * D_ + 4 * 256;
  if (fp32_dw) {
    pdl_launch(
        reduce_partials_unified_k<float>, dim3((work + 255) / 256), dim3(256), 0, stream,
        static_cast<const float*>(partw.data_ptr<float>()),
        dWa.data_ptr<float>(), dWb.data_ptr<float>(), dWs.data_ptr<float>(),
        static_cast<const float*>(dgbw.data_ptr<float>()), affine_rows,
        dgam.data_ptr<float>(), dbeta.data_ptr<float>());
  } else {
    pdl_launch(
        reduce_partials_unified_k<__nv_bfloat16>, dim3((work + 255) / 256), dim3(256), 0, stream,
        static_cast<const float*>(partw.data_ptr<float>()),
        reinterpret_cast<__nv_bfloat16*>(dWa.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dWb.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dWs.data_ptr()),
        static_cast<const float*>(dgbw.data_ptr<float>()), affine_rows,
        dgam.data_ptr<float>(), dbeta.data_ptr<float>());
  }

  // Reset dxn_buf at 3.2 TB/s HBM3 SOL for next call (CUDA-graph safe!)
  C10_CUDA_CHECK(cudaMemsetAsync(dxn_buf.data_ptr(), 0, dxn_buf.numel() * dxn_buf.element_size(), stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {dx, dgam, dbeta, dWa, dWb, dWs};
}

std::vector<torch::Tensor> transition_bwd_unified_dxn_only(
    torch::Tensor dy, torch::Tensor x, torch::Tensor xn,
    torch::Tensor wa, torch::Tensor wb, torch::Tensor ws, bool fp32_dw) {
  using namespace unified_bwd;
  c10::cuda::CUDAGuard guard(x.device());
  expect(cudaSetDevice(x.get_device()) == cudaSuccess, "CUDA context initialization failed");
  const int64_t M = x.size(0), D = x.size(1), H = wa.size(0);
  expect(dy.is_cuda() && dy.is_contiguous() && dy.scalar_type() == torch::kBFloat16, "dy must be contiguous cuda bf16");
  expect(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous cuda bf16");
  expect(xn.is_cuda() && xn.is_contiguous() && xn.scalar_type() == torch::kBFloat16, "xn must be contiguous cuda bf16");
  expect(D == D_ && H == H_, "built for D=128, H=512 only");
  expect(M % WGR == 0, "M must be a multiple of 64");
  expect(wa.is_contiguous() && wb.is_contiguous() && ws.is_contiguous(), "weights must be contiguous");
  expect(ws.size(0) == D_ && ws.size(1) == H_, "ws must be [128, 512]");

  auto f32 = x.options().dtype(torch::kFloat32);
  auto partw = torch::empty({NCTA * 3 * HS * D_}, f32);
  auto dWa = torch::empty(wa.sizes(), fp32_dw ? f32 : wa.options());
  auto dWb = torch::empty(wb.sizes(), fp32_dw ? f32 : wb.options());
  auto dWs = torch::empty(ws.sizes(), fp32_dw ? f32 : ws.options());
  auto dxn_buf = get_zeroed_dxn_buf(x, M);
  auto stream = at::cuda::getCurrentCUDAStream();

  static const bool ready = [] {
    cudaError_t e = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(transition_bwd_unified_sm90a_kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("transition_bwd_unified_sm90a smem opt-in: ") + cudaGetErrorString(e));
    return true;
  }();
  (void)ready;

  const auto& mdy = tile_map(dy, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, M, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  const auto& mxn = tile_map(xn, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, M, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  const auto& mws = tile_map(ws, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, H_, D_, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const auto& mwa = tile_map(wa, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, H_, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const auto& mwb = tile_map(wb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, H_, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
#if DXN_MODE == 4
  const auto& mdxn = tile_map(dxn_buf, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, D_, M, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
#else
  const auto& mdxn = tile_map(dxn_buf, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, D_, M, 32, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
#endif

  transition_bwd_unified_sm90a_kernel<<<NCTA, 384, SMEM_BYTES, stream>>>(
      mdy, mxn, mws, mwa, mwb, mdxn,
      dxn_buf.data_ptr(), partw.data_ptr<float>(),
      static_cast<int>(M), static_cast<int>(M / WGR));

  const int work = 3 * NSL * HS * D_;
  if (fp32_dw) {
    reduce_partials_unified_k<float><<<(work + 255) / 256, 256, 0, stream>>>(
        partw.data_ptr<float>(),
        dWa.data_ptr<float>(), dWb.data_ptr<float>(), dWs.data_ptr<float>(),
        nullptr, 0, nullptr, nullptr);
  } else {
    reduce_partials_unified_k<__nv_bfloat16><<<(work + 255) / 256, 256, 0, stream>>>(
        partw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dWa.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dWb.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dWs.data_ptr()),
        nullptr, 0, nullptr, nullptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {dxn_buf, dWa, dWb, dWs};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("transition_bwd_unified_sm90a", &transition_bwd_unified_sm90a,
        "Zero-redundant-recompute unified sm_90a Transition backward (D=128, H=512, pure BF16)");
  m.def("transition_bwd_unified_dxn_only", &transition_bwd_unified_dxn_only,
        "Unified sm_90a Transition backward returning dxn_buf + dW (for fused LN_bwd + TriMul B1)");
}
