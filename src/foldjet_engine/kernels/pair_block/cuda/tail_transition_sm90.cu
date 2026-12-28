// PairformerBlock boundary kernel for H100 (sm_90a), d_pair 128, bf16: the ending-node TriangleAttention TAIL fused with the pair
// TRANSITION that follows it.
//
//   y   = bf16( x + (sigmoid(LN(x) Wg^T) o O) Wo^T )         = tri_tail_sm90<true> (kernels/triangle_attention/.../triattn_mod_sm90.cu)
//   out = bf16( y + W2 ( bf16( silu(a) b ) ),  [a | b] = LN(y) [Wa; Wb]^T )   = transition_fwd_fused (kernels/transition/cuda/
//                                                         transition_fused_fwd_sm90a_kernel.cu, LNFRAG inference build)
//
// y never reaches HBM (the unfused pair writes it and reads it back: 2 x R x 128 x 2 bytes).  Row-local, so the two stages run on the same
// 64 rows in registers: the tail's accumulator, packed to bf16, IS the transition's A fragment (the FlashAttention-3 relabelling).
//
// Provenance and credits.  The device code here is OUR OWN: the statements of the two engine kernels above (tail: the front's LayerNorm
// statements, the gate chain, u = sigmoid(g) o O, the Wo chain, x + acc in one rounding; transition: the fragment LayerNorm, the [a | b]
// chain, h = bf16(a sigmoid(a) b), the W2 accumulation, x + acc) in the schedule of our cf-side fusion af3/src/fje/fuse_pair_d3.cuh
// (tailTrans3oK<1, 2, false>, bf16, "byte-identical" to the unfused pair).  The SCHEDULE (one producer warpgroup, consumer warpgroups
// of 64 rows sharing one ring of weight slots, the transition's hidden units in chunks of 32 with the look-ahead of the next chunk's
// [a | b] chain under this chunk's SwiGLU, the pair tile released before the transition) follows sokrypton/colabfold-cuda
// @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/gout90.cuh goutTrans3F16K (Beerware, Sergey Ovchinnikov; see
// licenses/colabfold-cuda-LICENSE.txt and docs/credits-colabfold-cuda.md).  No cf device text is copied; its f16 accumulation /
// f16 SwiGLU / folded-affine forms are NOT used (the numerics are the engine's bf16 ones).
// SPDX-License-Identifier: Apache-2.0   (derived from the Apache-2.0 transition kernel)
#include <torch/extension.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
using namespace sm90;

namespace pb {
constexpr int C = 128, HT = 16384, NCH = 8, PER = 3, NCW = 2, NSLOT = 6, NTHR = (NCW + 1) * 128;
constexpr int F_WG = 0, F_WO = 32768, F_RING = 65536, F_P = F_RING + NSLOT * HT, F_O = F_P + NCW * HT, F_LN = F_O + NCW * HT,
              F_BAR = F_LN + 4 * C * 4;
constexpr int NBAR = 1 + 4 * NCW + 2 * NSLOT, SMEM = F_BAR + NBAR * 8;
static_assert(SMEM <= 232448, "tail_transition shared memory");
static_assert(F_P % 1024 == 0 && F_O % 1024 == 0, "128B-swizzled tiles");
constexpr int WPT = NCH * PER;                                   // weight slots a tile
static_assert(WPT % (2 * NSLOT) == 0, "constant slots / parities a tile");

__device__ __forceinline__ float sigmoid_t(float x) {            // tri_tail_sm90: 0.5 + 0.5 tanh(x / 2), one MUFU op
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ float ex2a(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sigmoid_kit(float a) {          // the transition's: rcp.approx.ftz(1 + ex2.approx.ftz(-a log2 e))
  return rcpa(__fadd_rn(1.f, ex2a(__fmul_rn(-1.4426950408889634f, a))));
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
__device__ __forceinline__ void l2pf4d(const void* map, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];\n" :: "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
// the transition's fragment LayerNorm (transition_fused_fwd_sm90a_kernel.cu, LNFRAG): gamma / beta from shared memory (sg / sb)
__device__ __forceinline__ void ln_transition(uint32_t (&af)[8][4], uint32_t sg, uint32_t sb, int t4, float eps) {
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    s0 += (bflo(af[kb][0]) + bfhi(af[kb][0])) + (bflo(af[kb][2]) + bfhi(af[kb][2]));
    s1 += (bflo(af[kb][1]) + bfhi(af[kb][1])) + (bflo(af[kb][3]) + bfhi(af[kb][3]));
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float mu0 = s0 * (1.f / 128), mu1 = s1 * (1.f / 128);
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float d;
    d = bflo(af[kb][0]) - mu0; v0 += d * d; d = bfhi(af[kb][0]) - mu0; v0 += d * d;
    d = bflo(af[kb][2]) - mu0; v0 += d * d; d = bfhi(af[kb][2]) - mu0; v0 += d * d;
    d = bflo(af[kb][1]) - mu1; v1 += d * d; d = bfhi(af[kb][1]) - mu1; v1 += d * d;
    d = bflo(af[kb][3]) - mu1; v1 += d * d; d = bfhi(af[kb][3]) - mu1; v1 += d * d;
  }
  v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
  const float r0 = rsqrtf(v0 * (1.f / 128) + eps), r1 = rsqrtf(v1 * (1.f / 128) + eps);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int k = 16 * kb + 8 * hf + 2 * t4;
      const float2 gm = ldsF2(sg + 4 * k), bt = ldsF2(sb + 4 * k);
      const uint32_t a = af[kb][2 * hf], c = af[kb][2 * hf + 1];
      af[kb][2 * hf] = pack2(fmaf((bflo(a) - mu0) * r0, gm.x, bt.x), fmaf((bfhi(a) - mu0) * r0, gm.y, bt.y));
      af[kb][2 * hf + 1] = pack2(fmaf((bflo(c) - mu1) * r1, gm.x, bt.x), fmaf((bfhi(c) - mu1) * r1, gm.y, bt.y));
    }
  }
}
}  // namespace pb

// Tiles: 64 rows of the pair as stored ([B, L, L] flattened, row = (b, i, j), j fastest), one per consumer warpgroup.  O (the
// ending node's core output) is read through a 4-D map in the transposed frame: row (b, i, j) of the pair is row (b, j, i) of O.
template <bool SPLIT>
__global__ void __launch_bounds__(pb::NTHR, 1) tail_transition_sm90(
    const __grid_constant__ CUtensorMap mx,     // pair x [R][128] bf16, box (64, 64), 128B swizzle (load)
    const __grid_constant__ CUtensorMap mo,     // O, 4-D (c, j, i, b) box (64, 64, 1, 1)
    const __grid_constant__ CUtensorMap mout,   // out [R][128] bf16, box (64, 64) (store)
    const __grid_constant__ CUtensorMap mwo, const __grid_constant__ CUtensorMap mwg,   // [128][128], box (64, 128)
    const __grid_constant__ CUtensorMap mwa, const __grid_constant__ CUtensorMap mwb,   // [512][128], box (64, 32)
    const __grid_constant__ CUtensorMap mwst,   // Ws^T [512][128], box (64, 64)
    const float* __restrict__ lnw, const float* __restrict__ lnb, const float* __restrict__ tgw, const float* __restrict__ tgb,
    int L, int tiles, float eps_tail, float eps_tr) {
  using namespace pb;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (tid == 0 && (su & 1023u) != 0) __trap();
  const uint32_t bars = su + F_BAR;
  const uint32_t wt_full = bars;
  const uint32_t p_full = bars + 8, p_empty = p_full + 8 * NCW, o_full = p_empty + 8 * NCW, o_empty = o_full + 8 * NCW;
  const uint32_t w_full = o_empty + 8 * NCW, w_empty = w_full + 8 * NSLOT;
  const int passes = (tiles + NCW - 1) / NCW, first = (int)blockIdx.x, stride = (int)gridDim.x;
  const int nIter = first < passes ? (passes - first + stride - 1) / stride : 0;
  if (tid == 0) {
    prefetch_map(&mx); prefetch_map(&mo); prefetch_map(&mout); prefetch_map(&mwo); prefetch_map(&mwg);
    prefetch_map(&mwa); prefetch_map(&mwb); prefetch_map(&mwst);
    bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR), 1);
    for (int c = 0; c < NCW; ++c) {
      bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 + 8 * c), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 + 8 * (NCW + c)), 4);
      bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 + 8 * (2 * NCW + c)), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 + 8 * (3 * NCW + c)), 1);
    }
    for (int s = 0; s < NSLOT; ++s) {
      bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 + 8 * (4 * NCW + s)), 1);
      bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 + 8 * (4 * NCW + NSLOT + s)), 4 * NCW);
    }
    bar_init_fence();
  }
  if (tid < C) {
    float* f = reinterpret_cast<float*>(sm + F_LN);
    f[tid] = lnw[tid]; f[C + tid] = lnb[tid]; f[2 * C + tid] = tgw[tid]; f[3 * C + tid] = tgb[tid];
  }
  if (tid == 0) {
    expect_tx(wt_full, 65536);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      load_2d(&mwg, su + F_WG + kh * 16384, wt_full, kh * 64, 0);
      load_2d(&mwo, su + F_WO + kh * 16384, wt_full, kh * 64, 0);
    }
  }
  __syncthreads();
  auto tileOf = [&](int it, int cw) { return min(NCW * (first + it * stride) + cw, tiles - 1); };

  if (wg == 0) {
    // ------------------------------------------------------------------------------- producer warpgroup (waits suspend)
    reg_dealloc<40>();
    if (warp == 0 && lane == 0) {                              // the pair tiles
      for (int it = 0; it < nIter; ++it)
        for (int cw = 0; cw < NCW; ++cw) {
          if (it > 0) wait_sleep(p_empty + 8 * cw, (uint32_t)((it - 1) & 1));
          const int t = tileOf(it, cw);
          expect_tx(p_full + 8 * cw, HT);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) load_2d(&mx, su + F_P + cw * HT + kh * 8192, p_full + 8 * cw, kh * 64, t * 64);
        }
    } else if (warp == 1 && lane == 0) {                       // O, transposed frame
      for (int it = 0; it < nIter; ++it)
        for (int cw = 0; cw < NCW; ++cw) {
          if (it > 0) wait_sleep(o_empty + 8 * cw, (uint32_t)((it - 1) & 1));
          const int t = tileOf(it, cw);
          int i, j0, b;
          pair_coord(t * 64, L, i, j0, b);
          expect_tx(o_full + 8 * cw, HT);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) load_4d(&mo, su + F_O + cw * HT + kh * 8192, o_full + 8 * cw, kh * 64, j0, i, b);
          if (it + 1 < nIter) {
            int in_, jn, bn;
            pair_coord(tileOf(it + 1, cw) * 64, L, in_, jn, bn);
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) l2pf4d(&mo, kh * 64, jn, in_, bn);
          }
        }
    } else if (warp == 2 && lane == 0) {                       // the transition's weight ring
      const uint32_t total = (uint32_t)nIter * WPT;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w % NSLOT);
        const uint32_t u = w / NSLOT;
        if (u > 0) wait_sleep(w_empty + 8 * s, (u - 1) & 1);
        const int q = (int)(w % WPT), j = q / PER, part = q - j * PER;
        const uint32_t dst = su + F_RING + s * HT;
        expect_tx(w_full + 8 * s, HT);
        if (part < 2) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            load_2d(&mwa, dst + c * 8192, w_full + 8 * s, c * 64, 64 * j + 32 * part);
            load_2d(&mwb, dst + c * 8192 + 4096, w_full + 8 * s, c * 64, 64 * j + 32 * part);
          }
        } else {
#pragma unroll
          for (int c = 0; c < 2; ++c) load_2d(&mwst, dst + c * 8192, w_full + 8 * s, c * 64, 64 * j);
        }
      }
    }
    __syncwarp();
    return;
  }

  // --------------------------------------------------------------------------------------------- consumers
  reg_alloc<232>();
  const int cw = wg - 1, wtid = tid & 127, w4 = wtid >> 5, t4 = lane & 3, g8 = lane >> 2;
  (void)g8;
  const uint32_t uP = su + F_P + cw * HT, uO = su + F_O + cw * HT;
  const uint32_t sLn = su + F_LN;
  const int lrow = 16 * w4 + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  auto at = [&](uint32_t base, int kb) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };
  const uint64_t dWg = desc_k128(su + F_WG), dWo = desc_k128(su + F_WO);
  const uint64_t dAB = gdesc(su + F_RING, 16, 1024, 1), dW2 = gdesc(su + F_RING, 8192, 1024, 1);
  auto kOff = [](int kb) { return (uint32_t)((kb >> 2) * C * 128 + (kb & 3) * 32); };   // k block kb of a [2][128 rows][64] K-major tile
  wait(wt_full, 0);
  for (int it = 0; it < nIter; ++it) {
    const int tIdx = NCW * (first + it * stride) + cw;
    const bool valid = tIdx < tiles;
    const int t = valid ? tIdx : tiles - 1;
    // ----------------------------------------------------------------------------------------------------- tail
    wait(p_full + 8 * cw, (uint32_t)(it & 1));
    uint32_t ua[8][4];
    {
      // the tail's LayerNorm, statement for statement tri_tail_sm90<true>
      uint32_t xa[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(uP, kb), xa[kb]);
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
        s0 += (a.x + a.y) + (b.x + b.y); s1 += (c.x + c.y) + (d.x + d.y);
      }
      const float mu0 = quad_sum(s0) * (1.f / C), mu1 = quad_sum(s1) * (1.f / C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
        v0 += (a.x - mu0) * (a.x - mu0) + (a.y - mu0) * (a.y - mu0) + (b.x - mu0) * (b.x - mu0) + (b.y - mu0) * (b.y - mu0);
        v1 += (c.x - mu1) * (c.x - mu1) + (c.y - mu1) * (c.y - mu1) + (d.x - mu1) * (d.x - mu1) + (d.y - mu1) * (d.y - mu1);
      }
      const float r0 = rsqrtf(quad_sum(v0) * (1.f / C) + eps_tail), r1 = rsqrtf(quad_sum(v1) * (1.f / C) + eps_tail);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = 16 * kb + 8 * hf + 2 * t4;
          const float2 gm = ldsF2(sLn + 4 * k), bt = ldsF2(sLn + 512 + 4 * k);
          const float2 a = bf2f(xa[kb][2 * hf]), c = bf2f(xa[kb][2 * hf + 1]);
          ua[kb][2 * hf] = pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y));
          ua[kb][2 * hf + 1] = pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y));
        }
      }
    }
    float acc[64];
    uint32_t uu[8][4];                                         // sigmoid(g) o O: the Wo GEMM's A operand
    wg_fence();
    if constexpr (SPLIT) {
      float g0[32], g1[32];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n64<0>(g0, ua[kb], desc_off(dWg, kOff(kb)), kb ? 1u : 0u);
      wg_commit();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n64<0>(g1, ua[kb], desc_off(dWg, kOff(kb) + 64 * 128), kb ? 1u : 0u);
      wg_commit();
      wg_wait<1>();
      fence_regs(g0);
      wait(o_full + 8 * cw, (uint32_t)(it & 1));
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t oa[4];
        ldsm_x4(at(uO, kb), oa);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 8 * kb + 4 * (e >> 1) + 2 * (e & 1);
          const float2 b = bf2f(oa[e]);
          uu[kb][e] = pack2(pb::sigmoid_t(g0[ai]) * b.x, pb::sigmoid_t(g0[ai + 1]) * b.y);
        }
      }
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) mma_rs_n128<0>(acc, uu[kb], desc_off(dWo, kOff(kb)), kb ? 1u : 0u);
      wg_commit();
      wg_wait<1>();
      fence_regs(g1);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) fence_regs(ua[kb]);
#pragma unroll
      for (int kb = 4; kb < 8; ++kb) {
        uint32_t oa[4];
        ldsm_x4(at(uO, kb), oa);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 8 * (kb - 4) + 4 * (e >> 1) + 2 * (e & 1);
          const float2 b = bf2f(oa[e]);
          uu[kb][e] = pack2(pb::sigmoid_t(g1[ai]) * b.x, pb::sigmoid_t(g1[ai + 1]) * b.y);
        }
      }
      wg_fence();
#pragma unroll
      for (int kb = 4; kb < 8; ++kb) mma_rs_n128<0>(acc, uu[kb], desc_off(dWo, kOff(kb)), 1u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) fence_regs(uu[kb]);
    } else {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n128<0>(acc, ua[kb], desc_off(dWg, kOff(kb)), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      wait(o_full + 8 * cw, (uint32_t)(it & 1));
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t oa[4];
        ldsm_x4(at(uO, kb), oa);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 8 * kb + 4 * (e >> 1) + 2 * (e & 1);
          const float2 b = bf2f(oa[e]);
          uu[kb][e] = pack2(pb::sigmoid_t(acc[ai]) * b.x, pb::sigmoid_t(acc[ai + 1]) * b.y);
        }
      }
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n128<0>(acc, uu[kb], desc_off(dWo, kOff(kb)), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) fence_regs(uu[kb]);
    }
    // y = bf16(x + update) (x read again from P): the transition's A fragment, and kept over O (this warp's own rows) as the residual
    uint32_t af[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t xr[4];
      ldsm_x4(at(uP, kb), xr);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int ai = 4 * (2 * kb + (e >> 1)) + 2 * (e & 1);
        af[kb][e] = pack2(fmaf(acc[ai], 1.f, bflo(xr[e])), fmaf(acc[ai + 1], 1.f, bfhi(xr[e])));
      }
      stsm_x4(at(uO, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
    }
    __syncwarp();
    if (lane == 0) arrive(p_empty + 8 * cw);
    // ------------------------------------------------------------------------------------------------- transition
    pb::ln_transition(af, sLn + 1024, sLn + 1536, t4, eps_tr);
    float ab[2][32];                                           // the [a | b] accumulators of 32 hidden units
    uint32_t fh[2][2][4];
    auto fenceFh = [&](int b) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(fh[b][kk][r])::"memory");
    };
    auto issueAB = [&](int st) {                               // st: a constant after unrolling
      const int k = PER * (st >> 1) + (st & 1), s = k % NSLOT;
      wait(w_full + 8 * s, (uint32_t)((k / NSLOT) & 1));
      fence_regs(acc);
      fence_regs(ab[st & 1]);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
        mma_rs_n64<0>(ab[st & 1], af[ks], desc_off(dAB, (uint32_t)(s * HT + (ks >> 2) * 8192 + (ks & 3) * 32)), ks > 0 ? 1u : 0u);
      wg_commit();
    };
    auto swiMul = [&](int b) {
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int e0 = 4 * g, kk = g >> 1, o2 = (g & 1) ? 2 : 0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float a0 = ab[b][e0 + 2 * r], a1 = ab[b][e0 + 2 * r + 1];
          const float b0 = ab[b][e0 + 16 + 2 * r], b1 = ab[b][e0 + 16 + 2 * r + 1];
          fh[b][kk][o2 + r] = pack2(a0 * pb::sigmoid_kit(a0) * b0, a1 * pb::sigmoid_kit(a1) * b1);
        }
      }
    };
    auto issueW2 = [&](int sW, int s, int b, int sd0) {          // sd0: scale_d of the tile's FIRST W2 wgmma (0 = overwrite D)
      fence_regs(acc);
      wg_fence();
      const uint64_t bd = desc_off(dW2, (uint32_t)(sW * HT));
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) mma_rs_n128<1>(acc, fh[b][kk], desc_off(bd, (uint32_t)((2 * s + kk) * 2048)), kk == 0 ? (uint32_t)sd0 : 1u);
      wg_commit();
    };
    issueAB(0);
#pragma unroll
    for (int st = 0; st < 2 * NCH; ++st) {
      const int j = st >> 1, s = st & 1, b = st & 1;
      const int kW = PER * j + 2, sW = kW % NSLOT;
      if (st + 1 < 2 * NCH) issueAB(st + 1);
      if (st == 0 || st + 1 == 2 * NCH) wg_wait<1>(); else wg_wait<2>();
      fence_regs(ab[b]);
      fence_regs(acc);
      if (st >= 2) fenceFh(b);
      __syncwarp();
      if (lane == 0) {
        arrive(w_empty + 8 * ((PER * j + s) % NSLOT));                                             // AB(st)'s slot
        if (st >= 3 && (st & 1)) arrive(w_empty + 8 * ((PER * ((st - 3) >> 1) + 2) % NSLOT));      // W2 of chunk (st - 3) / 2
      }
      swiMul(b);
      if (s == 0) wait(w_full + 8 * sW, (uint32_t)((kW / NSLOT) & 1));
      issueW2(sW, s, b, st == 0 ? 0 : 1);
    }
    wg_wait<0>();
    fence_regs(acc);
    fenceFh(0); fenceFh(1);
    __syncwarp();
    if (lane == 0) arrive(w_empty + 8 * ((PER * (NCH - 1) + 2) % NSLOT));
    // out = bf16(y + acc) over y in O, one TMA store
#pragma unroll
    for (int gp = 0; gp < 8; ++gp) {
      const uint32_t ad = at(uO, gp);
      uint32_t xr[4];
      ldsm_x4(ad, xr);
      const int g0 = 2 * gp, g1 = 2 * gp + 1;
      stsm_x4(ad, pack2(bflo(xr[0]) + acc[4 * g0 + 0], bfhi(xr[0]) + acc[4 * g0 + 1]),
                  pack2(bflo(xr[1]) + acc[4 * g0 + 2], bfhi(xr[1]) + acc[4 * g0 + 3]),
                  pack2(bflo(xr[2]) + acc[4 * g1 + 0], bfhi(xr[2]) + acc[4 * g1 + 1]),
                  pack2(bflo(xr[3]) + acc[4 * g1 + 2], bfhi(xr[3]) + acc[4 * g1 + 3]));
    }
    fence_proxy_async();
    named_sync(1 + cw, 128);
    if (wtid == 0 && valid) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d(&mout, uO + kh * 8192, kh * 64, t * 64);
      bulk_commit();
    }
    if (wtid == 0) {
      bulk_wait_read<0>();
      arrive(o_empty + 8 * cw);
    }
  }
  if (wtid == 0) bulk_wait<0>();
}

// ------------------------------------------------------------------------------------------------------------ host
namespace {
CUtensorMap map2(const void* p, int64_t rows, uint32_t box_rows, const char* what) {
  return make_map<2>(p, {128, (uint64_t)rows}, {128}, {64, box_rows}, CU_TENSOR_MAP_SWIZZLE_128B, what);
}
template <bool SPLIT>
void launch(const CUtensorMap& mx, const CUtensorMap& mo, const CUtensorMap& mout, const CUtensorMap& mwo, const CUtensorMap& mwg,
            const CUtensorMap& mwa, const CUtensorMap& mwb, const CUtensorMap& mwst, const float* lnw, const float* lnb, const float* tgw,
            const float* tgb, int L, int tiles, float eps_tail, float eps_tr, int grid, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(tail_transition_sm90<SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, pb::SMEM));
    attr = true;
  }
  tail_transition_sm90<SPLIT><<<grid, pb::NTHR, pb::SMEM, st>>>(mx, mo, mout, mwo, mwg, mwa, mwb, mwst, lnw, lnb, tgw, tgb, L, tiles,
                                                                  eps_tail, eps_tr);
  C10_CUDA_CHECK(cudaGetLastError());
}
}  // namespace

// x: the pair [B, L, L, 128] bf16 (the ending node's input, contiguous); o: the core output [B*L*L, 128] bf16 in the transposed frame;
// wg / wo [128, 128] bf16; wa / wb / wst [512, 128] bf16 (wst = Ws^T); lnw / lnb / tgw / tgb fp32 [128].  Returns the new pair.
torch::Tensor tail_transition(torch::Tensor x, torch::Tensor o, torch::Tensor wg, torch::Tensor wo, torch::Tensor lnw, torch::Tensor lnb,
                              torch::Tensor wa, torch::Tensor wb, torch::Tensor wst, torch::Tensor tgw, torch::Tensor tgb, int64_t L,
                              double eps_tail, double eps_tr, int64_t split) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(-1) == 128, "x: contiguous bf16 [..., 128]");
  TORCH_CHECK(o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.numel() == x.numel(), "o: contiguous bf16 like x");
  TORCH_CHECK(L % 64 == 0 && x.numel() % ((int64_t)L * L * 128) == 0, "L must be a multiple of 64 and x [B, L, L, 128]");
  const int64_t R = x.numel() / 128, B = R / ((int64_t)L * L);
  TORCH_CHECK(R % 64 == 0 && R < (1ll << 31), "rows");
  auto out = torch::empty_like(x);
  const int tiles = (int)(R / 64), passes = (tiles + pb::NCW - 1) / pb::NCW;
  const int dev = x.get_device();
  const int grid = std::min(passes, num_sms(dev));
  const CUtensorMap mx = map2(x.data_ptr(), R, 64, "x"), mout = map2(out.data_ptr(), R, 64, "out");
  const CUtensorMap mo = make_map<4>(o.data_ptr(), {128, (uint64_t)L, (uint64_t)L, (uint64_t)B}, {(uint64_t)L * 128, 128, (uint64_t)L * L * 128},
                                     {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "o");
  const CUtensorMap mwo = map2(wo.data_ptr(), 128, 128, "wo"), mwg = map2(wg.data_ptr(), 128, 128, "wg");
  const CUtensorMap mwa = map2(wa.data_ptr(), 512, 32, "wa"), mwb = map2(wb.data_ptr(), 512, 32, "wb"), mwst = map2(wst.data_ptr(), 512, 64, "wst");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto f = [](const torch::Tensor& t) { return t.data_ptr<float>(); };
  if (split) launch<true>(mx, mo, mout, mwo, mwg, mwa, mwb, mwst, f(lnw), f(lnb), f(tgw), f(tgb), (int)L, tiles, (float)eps_tail, (float)eps_tr, grid, st);
  else launch<false>(mx, mo, mout, mwo, mwg, mwa, mwb, mwst, f(lnw), f(lnb), f(tgw), f(tgb), (int)L, tiles, (float)eps_tail, (float)eps_tr, grid, st);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tail_transition", &tail_transition,
        "sm90 PairformerBlock boundary: ending-node TriangleAttention tail + pair Transition, bf16, d_pair 128", py::arg("x"), py::arg("o"),
        py::arg("wg"), py::arg("wo"), py::arg("lnw"), py::arg("lnb"), py::arg("wa"), py::arg("wb"), py::arg("wst"), py::arg("tgw"),
        py::arg("tgb"), py::arg("L"), py::arg("eps_tail"), py::arg("eps_tr"), py::arg("split") = 0);
}
