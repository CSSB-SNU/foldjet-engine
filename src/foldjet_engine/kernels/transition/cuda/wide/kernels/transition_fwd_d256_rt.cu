// transition_fwd_d256_rt.cu -- the D = 256 Transition forward on 96-row tiles (TRANSPOSED products).  SPDX-License-Identifier: Apache-2.0
//
// The 128-row kernels (transition_fwd_d256.cu, transition_fwd_f32xs.cu) put the rows on the M side of the wgmma, which fixes a tile at 64 rows per
// warpgroup: 192^2 rows are 2.18 waves of 128-row tiles on 132 SMs and take 3.  Here the weights are the A operand (M = hidden units / output
// channels) and the rows are the N side, so a warpgroup owns 48 rows and a tile is 96: 192^2 rows are 384 tiles, 2.91 waves.  The row count is a
// whole number of tiles.
//
// One persistent CTA per SM: a producer warpgroup and two consumer warpgroups of 48 rows each.  Per 64-unit hidden chunk j
//   a^T = Wa_j xn^T,  b^T = Wb_j xn^T     SS m64n48k16 over K = 256
//   h   = silu(a) b                       on the fragments, stored row-major [48][64] by stmatrix.trans
//   acc += Ws_j h^T                       SS 4 x m64n48k16 over K = 64; acc = out^T [256][48] in registers over the whole hidden dimension
// The weights stream as 32 KB items (Wa_j, Wb_j, Ws[:, j]) through a ring of five slots; Ws is read as stored ([D][H], K-major).
//
// F32 = false: bf16 x / weights / out, bit-identical to transition_fwd_d256.cu; x comes by TMA, the residual is read from global memory and
// transposed to the accumulator layout in registers.  F32 = true: fp32 x / out, fp16 weight forms and device scales as transition_fwd_f32xs.cu.
// Inference only (nothing is saved for a backward).
#pragma once
#include "tmn_kernels.cuh"
using namespace tmn; using namespace tmn::sm90;

namespace rt {

TMN_DEVI float sigmoid_bf(float a) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a)); return fmaf(0.5f, t, 0.5f); }
TMN_DEVI float sigmoid_f32(float a) { return rcpf(__fadd_rn(1.f, ex2f(__fmul_rn(-1.4426950408889634f, a)))); }
TMN_DEVI uint32_t pack_h(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TMN_DEVI uint32_t movmat_t(uint32_t v) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(v)); return r;
}

template <bool F16> struct Mma48;
#define RT_REGS "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;\n"
#define RT_D4(b) "+f"(d[b]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3])
#define RT_OUT RT_D4(0), RT_D4(4), RT_D4(8), RT_D4(12), RT_D4(16), RT_D4(20)
template <> struct Mma48<false> { static TMN_DEVI void go(float (&d)[24], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 " RT_REGS : RT_OUT : "l"(a), "l"(b)); } };
template <> struct Mma48<true> { static TMN_DEVI void go(float (&d)[24], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 " RT_REGS : RT_OUT : "l"(a), "l"(b)); } };
#undef RT_REGS
#undef RT_D4
#undef RT_OUT

struct Cfg {
  static constexpr int RW = 48, R = 2 * RW, QS = R * 128;      // rows of a warpgroup / a tile; bytes of one 64-column quarter of the tile
  static constexpr int SLOT = 32768, F_X = 0, XB = 4 * QS;
  static constexpr int F_H = XB, HB = RW * 128;                // h of one warpgroup: [48 rows][64 units]
  static constexpr int F_W = F_H + 2 * HB, NSLOT = 5;
  static constexpr int F_BAR = F_W + NSLOT * SLOT;
  static constexpr int SMEM = F_BAR + 256;
  static_assert(SMEM + 1024 <= 231424, "shared memory budget");
};

template <bool F32, int NH>
__global__ void __launch_bounds__(384, 1)
transition_fwd_rt(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mwa, const __grid_constant__ CUtensorMap mwb,
                  const __grid_constant__ CUtensorMap mws, const void* __restrict__ xg, void* __restrict__ outg,
                  const float* __restrict__ gamma, const float* __restrict__ beta, const float* __restrict__ sc,
                  int tiles, float eps) {
  using C = Cfg;
  constexpr int D = 256, NCH = NH * 256 / 64, NSLOT = C::NSLOT, RW = C::RW, NF = RW / 2, NG = RW / 8;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, ncta = gridDim.x;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + C::F_BAR);
  uint64_t* w_full = bars; uint64_t* w_free = bars + NSLOT;
  uint64_t* x_load = bars + 2 * NSLOT;     // bf16: x(i) has landed
  uint64_t* xn_free = x_load + 1;          // both warpgroups' last expand of the tile has retired: the tile buffer may take x(i + 1)
  const int n_local = (tiles > cta) ? (tiles - cta + ncta - 1) / ncta : 0;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(w_full + s, 1); mbar_init(w_free + s, 2); }
    mbar_init(x_load, 1); mbar_init(xn_free, 2);
    fence_barrier_init();
  }
  __syncthreads();
  if (wg == 0) {                                          // ------------------------------------------------ producer
    setmaxnreg_dec<40>();
    if (tid != 0 || n_local == 0) return;
    auto load_x = [&](int i) {
      const int row = (cta + i * ncta) * C::R;
      mbar_arrive_expect_tx(x_load, C::XB);
      for (int q = 0; q < 4; ++q) tma_load_2d(sm + C::F_X + q * C::QS, &mx, x_load, 64 * q, row);
    };
    auto load_w = [&](uint32_t seq) {                     // item seq: chunk (seq / 3) % NCH, operand seq % 3
      const int s = (int)(seq % NSLOT), k = (int)(seq % 3), j = (int)((seq / 3) % NCH);
      if (seq >= NSLOT) mbar_wait(w_free + s, ((seq / NSLOT) - 1) & 1u);
      uint8_t* b = sm + C::F_W + s * C::SLOT;
      mbar_arrive_expect_tx(w_full + s, C::SLOT);
      if (k < 2) {
        for (int q = 0; q < 4; ++q) tma_load_2d(b + q * 8192, k ? &mwb : &mwa, w_full + s, 64 * q, 64 * j);
      } else {
        tma_load_2d(b, &mws, w_full + s, 64 * j, 0);
      }
    };
    if constexpr (!F32) load_x(0);
    for (int i = 0; i < n_local; ++i) {
      for (int t = 0; t < 3 * NCH; ++t) load_w((uint32_t)(i * 3 * NCH + t));
      if constexpr (!F32) {
        if (i + 1 < n_local) { mbar_wait(xn_free, i & 1); load_x(i + 1); }
      }
    }
    return;
  }
  setmaxnreg_inc<232>();                                  // ------------------------------------------------ consumers
  const int cw = wg - 1;
  const uint32_t xw = su + C::F_X + cw * C::HB;           // this warpgroup's rows of a tile quarter
  const uint32_t hb = su + C::F_H + cw * C::HB;
  const int mi = lane >> 3, q_ = lane >> 3, gr_ = lane & 7;
  float s_inx = 1.f, s_ab = 1.f, s_inh = 1.f, s_out = 1.f;
  if constexpr (F32) { s_inx = __ldg(sc); s_ab = __ldg(sc + 1); s_inh = __ldg(sc + 2); s_out = __ldg(sc + 3); }
  float g8[8], b8[8];
  { const float4* gp = reinterpret_cast<const float4*>(gamma + 8 * lane); const float4* bp = reinterpret_cast<const float4*>(beta + 8 * lane);
    const float4 g0 = __ldg(gp), g1 = __ldg(gp + 1), b0 = __ldg(bp), b1 = __ldg(bp + 1);
    g8[0] = g0.x; g8[1] = g0.y; g8[2] = g0.z; g8[3] = g0.w; g8[4] = g1.x; g8[5] = g1.y; g8[6] = g1.z; g8[7] = g1.w;
    b8[0] = b0.x; b8[1] = b0.y; b8[2] = b0.z; b8[3] = b0.w; b8[4] = b1.x; b8[5] = b1.y; b8[6] = b1.z; b8[7] = b1.w; }
  uint32_t seq = 0;
  auto slot_of = [&](uint32_t s_) {                       // wait for item s_ and return its shared address
    const int s = (int)(s_ % NSLOT);
    mbar_wait(w_full + s, (s_ / NSLOT) & 1u);
    return su + C::F_W + s * C::SLOT;
  };
  auto release = [&](uint32_t s_) {
    if (wtid == 0) mbar_arrive(w_free + (int)(s_ % NSLOT));
  };
  for (int i = 0; i < n_local; ++i) {
    const int trow = (cta + i * ncta) * C::R + cw * RW;   // first row of this warpgroup
    if constexpr (!F32) mbar_wait(x_load, i & 1);
    // ---------------------------------------------------------------- LayerNorm of the warpgroup's rows -> xn in shared memory
    {
      constexpr int U = RW / 8;                           // rows of a warp per pass (two passes)
#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        uint32_t ad[U]; float s8[U], mean8[U];
        const int r0 = (RW / 4) * warp + U * half;
#pragma unroll
        for (int u = 0; u < U; ++u) ad[u] = xw + q_ * C::QS + swz128((uint32_t)(r0 + u), (uint32_t)(gr_ * 16));
        if constexpr (!F32) {
          uint4 v[U];
#pragma unroll
          for (int u = 0; u < U; ++u) {
            v[u] = lds128(ad[u]);
            s8[u] = ((bf16lo(v[u].x) + bf16hi(v[u].x)) + (bf16lo(v[u].y) + bf16hi(v[u].y))) +
                    ((bf16lo(v[u].z) + bf16hi(v[u].z)) + (bf16lo(v[u].w) + bf16hi(v[u].w)));
          }
#pragma unroll
          for (int k = 16; k; k >>= 1) {
#pragma unroll
            for (int u = 0; u < U; ++u) s8[u] += __shfl_xor_sync(0xffffffffu, s8[u], k);
          }
#pragma unroll
          for (int u = 0; u < U; ++u) {
            mean8[u] = s8[u] * (1.f / D);
            const uint32_t w4[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) { float d = bf16lo(w4[e]) - mean8[u]; a += d * d; d = bf16hi(w4[e]) - mean8[u]; a += d * d; }
            s8[u] = a;
          }
#pragma unroll
          for (int k = 16; k; k >>= 1) {
#pragma unroll
            for (int u = 0; u < U; ++u) s8[u] += __shfl_xor_sync(0xffffffffu, s8[u], k);
          }
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const float mean = mean8[u], rs = rsqrtf(s8[u] * (1.f / D) + eps);
            const uint32_t w4[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
            uint4 o; uint32_t* op = &o.x;
#pragma unroll
            for (int e = 0; e < 4; ++e)
              op[e] = pack_bf16((bf16lo(w4[e]) - mean) * rs * g8[2 * e] + b8[2 * e], (bf16hi(w4[e]) - mean) * rs * g8[2 * e + 1] + b8[2 * e + 1]);
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(ad[u]), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
          }
        } else {
          float v[U][8];
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xg) + (size_t)(trow + r0 + u) * D + 8 * lane);
            const float4 t0 = __ldg(p), t1 = __ldg(p + 1);
            v[u][0] = t0.x; v[u][1] = t0.y; v[u][2] = t0.z; v[u][3] = t0.w; v[u][4] = t1.x; v[u][5] = t1.y; v[u][6] = t1.z; v[u][7] = t1.w;
          }
#pragma unroll
          for (int u = 0; u < U; ++u)
            s8[u] = ((v[u][0] + v[u][1]) + (v[u][2] + v[u][3])) + ((v[u][4] + v[u][5]) + (v[u][6] + v[u][7]));
#pragma unroll
          for (int k = 16; k; k >>= 1) {
#pragma unroll
            for (int u = 0; u < U; ++u) s8[u] += __shfl_xor_sync(0xffffffffu, s8[u], k);
          }
#pragma unroll
          for (int u = 0; u < U; ++u) {
            mean8[u] = s8[u] * (1.f / D);
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) { const float d = v[u][e] - mean8[u]; a += d * d; }
            s8[u] = a;
          }
#pragma unroll
          for (int k = 16; k; k >>= 1) {
#pragma unroll
            for (int u = 0; u < U; ++u) s8[u] += __shfl_xor_sync(0xffffffffu, s8[u], k);
          }
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const float mean = mean8[u], rs = rsqrtf(s8[u] * (1.f / D) + eps);
            uint4 o; uint32_t* op = &o.x;
#pragma unroll
            for (int e = 0; e < 4; ++e)
              op[e] = pack_h(((v[u][2 * e] - mean) * rs * g8[2 * e] + b8[2 * e]) * s_inx, ((v[u][2 * e + 1] - mean) * rs * g8[2 * e + 1] + b8[2 * e + 1]) * s_inx);
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(ad[u]), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    // ---------------------------------------------------------------- the hidden chunks
    float acc[4][NF];
#pragma unroll
    for (int mb = 0; mb < 4; ++mb)
#pragma unroll
      for (int e = 0; e < NF; ++e) acc[mb][e] = 0.f;
#pragma unroll 1
    for (int j = 0; j < NCH; ++j, seq += 3) {
      float A[NF], B[NF];
#pragma unroll
      for (int e = 0; e < NF; ++e) { A[e] = 0.f; B[e] = 0.f; }
      const uint32_t wa_s = slot_of(seq);
      fence_regs(A); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 16; ++ks)
        Mma48<F32>::go(A, smem_desc(wa_s + (ks >> 2) * 8192 + (ks & 3) * 32, 16, 1024, 1), smem_desc(xw + (ks >> 2) * C::QS + (ks & 3) * 32, 16, 1024, 1));
      wgmma_commit();
      const uint32_t wb_s = slot_of(seq + 1);
      fence_regs(B); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 16; ++ks)
        Mma48<F32>::go(B, smem_desc(wb_s + (ks >> 2) * 8192 + (ks & 3) * 32, 16, 1024, 1), smem_desc(xw + (ks >> 2) * C::QS + (ks & 3) * 32, 16, 1024, 1));
      wgmma_commit();
      wgmma_wait<2>();                                    // the previous chunk's squeeze has retired: its weights and h are free
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) fence_regs(acc[mb]);
      if (j > 0) release(seq - 1);
      wgmma_wait<1>(); fence_regs(A);
      release(seq);
      wgmma_wait<0>(); fence_regs(B);
      release(seq + 1);
      if (j == NCH - 1 && wtid == 0) mbar_arrive(xn_free);
      named_bar_sync(1 + cw, 128);                        // every warp is past its squeeze reads of h(j - 1)
      uint32_t hp[2 * NG];
#pragma unroll
      for (int e = 0; e < 2 * NG; ++e) {
        float a0 = A[2 * e], a1 = A[2 * e + 1], b0 = B[2 * e], b1 = B[2 * e + 1];
        if constexpr (F32) {
          a0 *= s_ab; a1 *= s_ab; b0 *= s_ab; b1 *= s_ab;
          hp[e] = pack_h(a0 * sigmoid_f32(a0) * b0 * s_inh, a1 * sigmoid_f32(a1) * b1 * s_inh);
        } else {
          hp[e] = pack_bf16(a0 * sigmoid_bf(a0) * b0, a1 * sigmoid_bf(a1) * b1);
        }
      }
      // hp[2 g + R'] is the 8 x 8 block (units 16 warp + 8 R', rows 8 g): stored transposed, [row][unit]
#pragma unroll
      for (int g = 0; g < NG; g += 2) {
        const int row = 8 * (g + (mi >> 1)) + (lane & 7);
        stsm_x4_t(hb + swz128((uint32_t)row, (uint32_t)((16 * warp + 8 * (mi & 1)) * 2)), hp[2 * g], hp[2 * g + 1], hp[2 * g + 2], hp[2 * g + 3]);
      }
      fence_proxy_async();
      named_bar_sync(1 + cw, 128);
      const uint32_t ws_s = slot_of(seq + 2);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) fence_regs(acc[mb]);
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int mb = 0; mb < 4; ++mb)
          Mma48<F32>::go(acc[mb], smem_desc(ws_s + mb * 8192 + ks * 32, 16, 1024, 1), smem_desc(hb + ks * 32, 16, 1024, 1));
      wgmma_commit();
    }
    wgmma_wait<0>();
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) fence_regs(acc[mb]);
    release(seq - 1);
    // ---------------------------------------------------------------- out = x + acc^T
    if constexpr (!F32) {
      const __nv_bfloat16* xr_ = reinterpret_cast<const __nv_bfloat16*>(xg);
      __nv_bfloat16* or_ = reinterpret_cast<__nv_bfloat16*>(outg);
      const size_t base = (size_t)(trow + (lane >> 2)) * D + 16 * warp + 2 * (lane & 3);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        uint32_t xv[2 * NG];
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
          for (int h = 0; h < 2; ++h) xv[2 * g + h] = ldg32(xr_ + base + (size_t)(8 * g) * D + 64 * mb + 8 * h);
#pragma unroll
        for (int e = 0; e < 2 * NG; ++e) {
          const uint32_t xt = movmat_t(xv[e]);
          xv[e] = movmat_t(pack_bf16(bf16lo(xt) + acc[mb][2 * e], bf16hi(xt) + acc[mb][2 * e + 1]));
        }
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
          for (int h = 0; h < 2; ++h) stg32(or_ + base + (size_t)(8 * g) * D + 64 * mb + 8 * h, xv[2 * g + h]);
      }
    } else {
      const float* xf = reinterpret_cast<const float*>(xg);
      float* of = reinterpret_cast<float*>(outg);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb)
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int c = 64 * mb + 16 * warp + 8 * (t >> 1) + (lane >> 2), r = trow + 8 * g + 2 * (lane & 3) + (t & 1);
            const size_t idx = (size_t)r * D + c;
            of[idx] = __ldg(xf + idx) + acc[mb][4 * g + t] * s_out;
          }
    }
  }
}

}  // namespace rt
