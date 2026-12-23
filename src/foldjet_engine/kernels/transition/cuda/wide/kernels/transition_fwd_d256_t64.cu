// transition_fwd_d256_t64.cu -- the D = 256 Transition inference forward, native 64-row design (len64).  SPDX-License-Identifier: Apache-2.0
//
// Every tile is 64 rows, one CTA = one warpgroup (thread 0 issues the TMA loads) (its own TMA issue by thread 0), two CTAs per SM, each persistent over tiles
// cta, cta + grid, ...; there is no 128-row tile anywhere, so a row count that is any multiple of 64 runs the same uniform kernel and
// the waves are 64-row granular (an SM that has only one tile left runs it alone, with the whole tensor core).  Per 16-unit hidden chunk:
//   [a|b] = xn [Wa_j; Wb_j]^T      m64n32 SS over K = 256 (16 k-steps)
//   h_j   = bf16(silu(a) b)        in the m64k16 A-fragment layout
//   acc  += h_j Ws^T_j             m64n256 RS over K = 16
// The 64 x 256 fp32 accumulator stays in registers over the whole hidden dimension (128 registers), the weights stream through a
// three-slot ring of 24 KB chunks (shared memory 104 KB per CTA), the tile buffer holds x, then xn in place; the residual is read
// from global memory in the epilogue (no second tile load).  Inference only (no xn / rstd / c1 saves).
#include "tmn_kernels.cuh"
using namespace tmn; using namespace tmn::sm90;
#include "wgmma256rs.cuh"

#ifndef WIDE_N
#define WIDE_N 4
#endif
#ifndef T64_SLOTS
#define T64_SLOTS 3
#endif
constexpr int D_ = 256, H_ = WIDE_N * 256, HS = 16, NCH = H_ / HS, ROWS64 = 64, NSLOT = T64_SLOTS;
constexpr int F_SLOT = 24576, F_ABW = 16384;               // slot: [Wa_j; Wb_j] 4 K-quarters x [32 n][128 B] at +0, Ws^T_j 4 N-quarters x [16][128 B] at +16 KB
constexpr int F_XB = NSLOT * F_SLOT;                       // the tile buffer: 4 K-quarters x [64 rows][128 B]
constexpr int F_BAR = F_XB + 32768;
constexpr int SMEM_BYTES = F_BAR + 256;
static_assert(SMEM_BYTES <= 113 * 1024, "two CTAs per SM");

TMN_DEVI float sigmoid_(float a) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a)); return fmaf(0.5f, t, 0.5f); }
TMN_DEVI uint64_t dsc_(uint32_t addr, uint32_t lbo, uint32_t sbo) { return smem_desc(addr, lbo, sbo, 1); }
TMN_DEVI void mma32(float (&d)[16], uint64_t a, uint64_t b, int accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(a), "l"(b), "r"(accumulate));
}

extern "C" __global__ void __launch_bounds__(128, 2)
transition_fwd_t64(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mwa,
                   const __grid_constant__ CUtensorMap mwb, const __grid_constant__ CUtensorMap mwst,
                   const float* __restrict__ gamma, const float* __restrict__ beta, const __nv_bfloat16* __restrict__ xg,
                   __nv_bfloat16* __restrict__ out, int tiles, float eps) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wtid = tid, warp = wtid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, grid = gridDim.x;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + F_BAR);
  uint64_t* w_full = bars;
  uint64_t* x_load = bars + NSLOT;      // x(i) has landed
  const int n_local = (tiles > cta) ? (tiles - cta + grid - 1) / grid : 0;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(w_full + s, 1); }
    mbar_init(x_load, 1);
    fence_barrier_init();
  }
  __syncthreads();
  auto load_x = [&](int i) {
    const int row = (cta + i * grid) * ROWS64;
    mbar_arrive_expect_tx(x_load, 32768);
    for (int q = 0; q < 4; ++q) tma_load_2d(sm + F_XB + q * 8192, &mx, x_load, 64 * q, row);
  };
  const uint32_t total = (uint32_t)n_local * NCH;          // weight chunks of this CTA, streamed as one sequence over its tiles
  auto load_w = [&](uint32_t seq) {                       // chunk seq % NCH into slot seq % NSLOT (the slot's previous use has retired)
    const int s = (int)(seq % NSLOT), j = (int)(seq % NCH);
    uint8_t* b = sm + s * F_SLOT;
    mbar_arrive_expect_tx(w_full + s, F_SLOT);
    for (int q = 0; q < 4; ++q) {
      tma_load_2d(b + q * 4096, &mwa, w_full + s, 64 * q, j * HS);              // rows 0..15 of the quarter: Wa_j
      tma_load_2d(b + q * 4096 + 2048, &mwb, w_full + s, 64 * q, j * HS);       // rows 16..31: Wb_j
      tma_load_2d(b + F_ABW + q * 2048, &mwst, w_full + s, 64 * q, j * HS);     // Ws^T_j, N-quarter q
    }
  };
  if (tid == 0 && n_local > 0) {
    load_x(0);
    for (uint32_t s = 0; s < NSLOT && s < total; ++s) load_w(s);
  }
  const uint32_t xb = su + F_XB;
  const int q_ = lane >> 3, gr_ = lane & 7;
  uint32_t wseq = 0;
  for (int i = 0; i < n_local; ++i) {
    const int trow = (cta + i * grid) * ROWS64;
    mbar_wait(x_load, i & 1);
    {                                                     // LayerNorm of the 64 rows, in place
      float g8[8], b8[8];
      { const float4* gp = reinterpret_cast<const float4*>(gamma + 8 * lane); const float4* bp = reinterpret_cast<const float4*>(beta + 8 * lane);
        const float4 g0 = __ldg(gp), g1 = __ldg(gp + 1), b0 = __ldg(bp), b1 = __ldg(bp + 1);
        g8[0] = g0.x; g8[1] = g0.y; g8[2] = g0.z; g8[3] = g0.w; g8[4] = g1.x; g8[5] = g1.y; g8[6] = g1.z; g8[7] = g1.w;
        b8[0] = b0.x; b8[1] = b0.y; b8[2] = b0.z; b8[3] = b0.w; b8[4] = b1.x; b8[5] = b1.y; b8[6] = b1.z; b8[7] = b1.w; }
#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        uint4 v[8]; uint32_t ad[8]; float s8[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int r = 16 * warp + 8 * half + u;
          ad[u] = xb + q_ * 8192 + swz128((uint32_t)r, (uint32_t)(gr_ * 16));
          v[u] = lds128(ad[u]);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u)
          s8[u] = ((bf16lo(v[u].x) + bf16hi(v[u].x)) + (bf16lo(v[u].y) + bf16hi(v[u].y))) +
                  ((bf16lo(v[u].z) + bf16hi(v[u].z)) + (bf16lo(v[u].w) + bf16hi(v[u].w)));
#pragma unroll
        for (int k = 16; k; k >>= 1) {
#pragma unroll
          for (int u = 0; u < 8; ++u) s8[u] += __shfl_xor_sync(0xffffffffu, s8[u], k);
        }
        float mean8[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          mean8[u] = s8[u] * (1.f / D_);
          const uint32_t w4[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
          float a = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) { float d = bf16lo(w4[e]) - mean8[u]; a += d * d; d = bf16hi(w4[e]) - mean8[u]; a += d * d; }
          s8[u] = a;
        }
#pragma unroll
        for (int k = 16; k; k >>= 1) {
#pragma unroll
          for (int u = 0; u < 8; ++u) s8[u] += __shfl_xor_sync(0xffffffffu, s8[u], k);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const float mean = mean8[u], rs = rsqrtf(s8[u] * (1.f / D_) + eps);
          const uint32_t w4[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
          uint4 o;
          uint32_t* op = &o.x;
#pragma unroll
          for (int e = 0; e < 4; ++e)
            op[e] = pack_bf16((bf16lo(w4[e]) - mean) * rs * g8[2 * e] + b8[2 * e], (bf16hi(w4[e]) - mean) * rs * g8[2 * e + 1] + b8[2 * e + 1]);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(ad[u]), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(1, 128);
    float acc[128];
#pragma unroll
    for (int e = 0; e < 128; ++e) acc[e] = 0.f;
#pragma unroll 1
    for (int j = 0; j < NCH; ++j, ++wseq) {
      const int s = (int)(wseq % NSLOT);
      const uint32_t slot = su + s * F_SLOT;
      mbar_wait(w_full + s, (wseq / NSLOT) & 1u);
      float AB[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) AB[e] = 0.f;
      fence_regs(AB); fence_regs(acc); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 16; ++ks)
        mma32(AB, dsc_(xb + (ks >> 2) * 8192 + (ks & 3) * 32, 16, 1024), dsc_(slot + (ks >> 2) * 4096 + (ks & 3) * 32, 16, 1024), ks > 0);
      wgmma_commit();
      wgmma_wait<1>(); fence_regs(acc);                   // retires the previous chunk's squeeze: its slot may be refilled
      if (j > 0 && wtid == 0 && wseq - 1 + NSLOT < total) load_w(wseq - 1 + NSLOT);
      wgmma_wait<0>(); fence_regs(AB);
      if (j == NCH - 1 && wtid == 0 && i + 1 < n_local) load_x(i + 1);   // the tile buffer is free: the next tile's x lands while the last squeeze and the epilogue run
      uint32_t fh[4];                                     // h = bf16(silu(a) b): C groups 0, 1 hold a (cols 0..15), 2, 3 hold b
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const int e0 = 4 * g, o = g ? 2 : 0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float a0 = AB[e0 + 2 * r], a1 = AB[e0 + 2 * r + 1];
          const float b0 = AB[e0 + 8 + 2 * r], b1 = AB[e0 + 8 + 2 * r + 1];
          fh[o + r] = pack_bf16(a0 * sigmoid_(a0) * b0, a1 * sigmoid_(a1) * b1);
        }
      }
      fence_regs(acc); wgmma_fence();
      {
        const uint64_t bd = dsc_(slot + F_ABW, 2048, 1024);          // Ws^T_j [K = 16][N = 256]: N-atoms of 64 at +2 KB
        mma256_rs(acc, fh, (uint32_t)bd, (uint32_t)(bd >> 32), 0);
      }
      wgmma_commit();
    }
    wgmma_wait<0>(); fence_regs(acc);
    if (wtid == 0 && wseq - 1 + NSLOT < total) load_w(wseq - 1 + NSLOT);
    // ---------------------------------------------------------------- out = bf16(x + acc), x from global memory
#pragma unroll
    for (int pe = 0; pe < 64; ++pe) {
      const int row = 16 * warp + (lane >> 2) + 8 * (pe & 1), col = 8 * (pe >> 1) + 2 * (lane & 3);
      const size_t idx = (size_t)(trow + row) * D_ + col;
      const uint32_t xr = *reinterpret_cast<const uint32_t*>(xg + idx);
      *reinterpret_cast<uint32_t*>(out + idx) = pack_bf16(bf16lo(xr) + acc[2 * pe], bf16hi(xr) + acc[2 * pe + 1]);
    }
  }
}
