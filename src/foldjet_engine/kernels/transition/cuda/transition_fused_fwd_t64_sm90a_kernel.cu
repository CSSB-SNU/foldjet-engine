// transition_fused_fwd_t64_sm90a_kernel.cu -- the D = 128 inference forward with a NATIVE 64-row tile (len64).
// SPDX-License-Identifier: Apache-2.0
//
// Every tile of this kernel is 64 rows, at every row count that is a multiple of 64 (no 128-row main part, no tail piece). A CTA owns one
// 64-row tile at a time; the two consumer warpgroups split the HIDDEN chunks of that tile (warpgroup w runs chunks w, w + 2, ...) and the two
// partial y accumulators are summed through shared memory (fp32, fixed order: warpgroup 0's partial first for every element it finalises is
// not needed -- each element is finalised by exactly one warpgroup as own + other). The weight ring is a four-slot stream that runs on across
// tiles: slot s & 3 holds global chunk s = tile * NCH + j, a slot is refilled by the warpgroup that retired it (slots {w, w + 2} belong to
// warpgroup w), so the next tile's first chunks are in flight while this tile is reduced and stored. The x tile is double buffered and the
// output is stored in place by TMA. Wave quantisation is that of a 64-row tile: ceil(rows / 64 / CTAs) rounds.
#define transition_fused_fwd_launch transition_fused_fwd_launch_main
#define transition_fused_fwd_rows transition_fused_fwd_rows_main
#include "transition_fused_fwd_sm90a_kernel.cu"
#undef transition_fused_fwd_launch
#undef transition_fused_fwd_rows

static_assert(FWD_SAVE == 0 && LNFRAG == 1 && SPLIT2 == 0 && (NCH % 4) == 0 && NCH <= 8, "t64 build: inference forward, fragment LayerNorm");
constexpr int T_SLOT = 49152, T_X = 4 * T_SLOT, T_XB = 16384, T_BAR = T_X + 2 * T_XB;
static_assert(T_BAR + 128 <= SMEM_BYTES, "shared memory budget");

extern "C" __global__ void __launch_bounds__(256, 1)
transition_fwd_fused_t64(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mwa,
                         const __grid_constant__ CUtensorMap mwb, const __grid_constant__ CUtensorMap mwst,
                         const __grid_constant__ CUtensorMap mout, const float* __restrict__ gamma,
                         const float* __restrict__ beta, int tiles, float eps) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const int n_local = (tiles > cta) ? (tiles - cta + NCTA - 1) / NCTA : 0;
  if (n_local == 0) return;
  const uint32_t wmax = (uint32_t)n_local * NCH;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + T_BAR);        // w_full[4], x_full[2], x_free[2]
  auto issue_w = [&](uint32_t seq) {                                 // global chunk seq -> slot seq & 3
    const int s = (int)(seq & 3), j = (int)(seq % NCH);
    uint8_t* b = sm + s * T_SLOT;
    mbar_arrive_expect_tx(bars + s, 49152);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      tma_load_2d(b + c * 16384, &mwa, bars + s, c * 64, j * HS);
      tma_load_2d(b + c * 16384 + 8192, &mwb, bars + s, c * 64, j * HS);
      tma_load_2d(b + F_WST + c * 8192, &mwst, bars + s, c * 64, j * HS);
    }
  };
  auto issue_x = [&](int i) {
    const int buf = i & 1, row = (cta + i * NCTA) * 64;
    mbar_arrive_expect_tx(bars + 4 + buf, 16384);
#pragma unroll
    for (int c = 0; c < 2; ++c) tma_load_2d(sm + T_X + buf * T_XB + c * 8192, &mx, bars + 4 + buf, c * 64, row);
  };
  if (tid == 0) {
    tma_prefetch_desc(&mx); tma_prefetch_desc(&mwa); tma_prefetch_desc(&mwb); tma_prefetch_desc(&mwst); tma_prefetch_desc(&mout);
    for (int k = 0; k < 4; ++k) mbar_init(bars + k, 1);
    mbar_init(bars + 4, 1); mbar_init(bars + 5, 1); mbar_init(bars + 6, 2); mbar_init(bars + 7, 2);
    fence_barrier_init();
  }
  __syncthreads();
  if (tid == 0) {
    issue_x(0);
    for (uint32_t k = 0; k < 4; ++k) issue_w(k);                     // order 0, 1, 2, 3: the first two feed both warpgroups
  }
  for (int i = 0; i < n_local; ++i) {
    const int buf = i & 1;
    const uint32_t xs = su + T_X + buf * T_XB;
    const int row0 = (cta + i * NCTA) * 64;
    if (tid == 0 && i + 1 < n_local) {                               // prefetch the next x tile into the other buffer
      if (i >= 1) mbar_wait(bars + 6 + ((i + 1) & 1), (uint32_t)(((i - 1) >> 1) & 1));   // tile i - 1's store has read it
      issue_x(i + 1);
    }
    mbar_wait(bars + 4 + buf, (i >> 1) & 1);
    uint32_t af[8][4];
    {
      const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int col = 8 * (2 * ks + (mi >> 1));
        ldsm_x4(af[ks], xs + (col >> 6) * 8192 + swz128((uint32_t)mrow, (uint32_t)((col & 63) * 2)));
      }
    }
    {
      const int q = lane & 3;
      float s2[2], mean2[2], v2[2], rs2[2];
#pragma unroll
      for (int R = 0; R < 2; ++R) {
        float s_ = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) s_ += (bf16lo(af[ks][R]) + bf16hi(af[ks][R])) + (bf16lo(af[ks][R + 2]) + bf16hi(af[ks][R + 2]));
        s2[R] = s_;
      }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1)
#pragma unroll
        for (int R = 0; R < 2; ++R) s2[R] += __shfl_xor_sync(0xffffffffu, s2[R], o);
#pragma unroll
      for (int R = 0; R < 2; ++R) {
        mean2[R] = s2[R] * (1.f / D_);
        float q_ = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          float d;
          d = bf16lo(af[ks][R]) - mean2[R]; q_ += d * d;
          d = bf16hi(af[ks][R]) - mean2[R]; q_ += d * d;
          d = bf16lo(af[ks][R + 2]) - mean2[R]; q_ += d * d;
          d = bf16hi(af[ks][R + 2]) - mean2[R]; q_ += d * d;
        }
        v2[R] = q_;
      }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1)
#pragma unroll
        for (int R = 0; R < 2; ++R) v2[R] += __shfl_xor_sync(0xffffffffu, v2[R], o);
#pragma unroll
      for (int R = 0; R < 2; ++R) rs2[R] = rsqrtf(v2[R] * (1.f / D_) + eps);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        float gq[4], bq[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 gg = *reinterpret_cast<const float2*>(gamma + 16 * ks + 8 * h + 2 * q);
          const float2 bb = *reinterpret_cast<const float2*>(beta + 16 * ks + 8 * h + 2 * q);
          gq[2 * h] = gg.x; gq[2 * h + 1] = gg.y; bq[2 * h] = bb.x; bq[2 * h + 1] = bb.y;
        }
#pragma unroll
        for (int R = 0; R < 2; ++R) {
          const uint32_t u0 = af[ks][R], u1 = af[ks][R + 2];
          af[ks][R] = pack_bf16((bf16lo(u0) - mean2[R]) * rs2[R] * gq[0] + bq[0], (bf16hi(u0) - mean2[R]) * rs2[R] * gq[1] + bq[1]);
          af[ks][R + 2] = pack_bf16((bf16lo(u1) - mean2[R]) * rs2[R] * gq[2] + bq[2], (bf16hi(u1) - mean2[R]) * rs2[R] * gq[3] + bq[3]);
        }
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
#pragma unroll
    for (int jj = 0; jj < NCH / 2; ++jj) {
      const int j = wg + 2 * jj;
      const uint32_t seq = (uint32_t)i * NCH + (uint32_t)j;
      const uint32_t slot = su + (seq & 3) * T_SLOT;
      mbar_wait(bars + (seq & 3), (seq >> 2) & 1);
      float AB[64];
#pragma unroll
      for (int e = 0; e < 64; ++e) AB[e] = 0.f;
      fence_regs(AB); fence_regs(acc); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint64_t bdk = dk128(slot, ks);
        mma128_rs_k(AB, af[ks], (uint32_t)bdk, (uint32_t)(bdk >> 32), 0u, ks > 0);
      }
      wgmma_commit();
      wgmma_wait<0>(); fence_regs(AB); fence_regs(acc);
      if (jj > 0 && wtid == 0 && seq - 2 + 4 < wmax) issue_w(seq - 2 + 4);   // the previous chunk's slot (this warpgroup's) has retired
      uint32_t fh[4][4];
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int e0 = 4 * g, ks = g >> 1, o = (g & 1) ? 2 : 0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float a0 = AB[e0 + 2 * r], a1 = AB[e0 + 2 * r + 1];
          const float b0 = AB[e0 + 32 + 2 * r], b1 = AB[e0 + 32 + 2 * r + 1];
          fh[ks][o + r] = pack_bf16(a0 * sigmoid_kit(a0) * b0, a1 * sigmoid_kit(a1) * b1);
        }
      }
      fence_regs(acc); wgmma_fence();
      {
        const uint64_t bd = dsc_(slot + F_WST, 8192, 1024);
        const uint32_t blo = (uint32_t)bd, bhi = (uint32_t)(bd >> 32);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) mma128_rs(acc, fh[ks], blo, bhi, (uint32_t)(ks * 2048) >> 4, 1);
      }
      wgmma_commit();
    }
    wgmma_wait<0>(); fence_regs(acc);
    // ---- reduce: warpgroup w keeps columns 64 w ..; the partial of the other half is staged in this warpgroup's LAST chunk's slot (2 + w), whose
    // refill (the next tile's chunk 2 + w) waits until the other warpgroup has read it.
    {
      const uint32_t st = su + (uint32_t)(2 + wg) * T_SLOT;
#pragma unroll
      for (int e4 = 0; e4 < 8; ++e4) {
        const int e = 32 * (1 - wg) + 4 * e4;
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(st + (uint32_t)(e4 * 128 + wtid) * 16u),
                     "f"(acc[e]), "f"(acc[e + 1]), "f"(acc[e + 2]), "f"(acc[e + 3]) : "memory");
      }
    }
    named_bar_sync(3, 256);
    {
      const uint32_t ld = su + (uint32_t)(2 + (1 - wg)) * T_SLOT;
#pragma unroll
      for (int e4 = 0; e4 < 8; ++e4) {
        float4 v;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "r"(ld + (uint32_t)(e4 * 128 + wtid) * 16u) : "memory");
        const int e = 32 * wg + 4 * e4;
        acc[e] += v.x; acc[e + 1] += v.y; acc[e + 2] += v.z; acc[e + 3] += v.w;
      }
    }
    named_bar_sync(3, 256);                                        // both partials read: the staging slots may be refilled
    if (wtid == 0) {
      const uint32_t last = (uint32_t)i * NCH + (uint32_t)(NCH - 2 + wg);
      if (last + 4 < wmax) issue_w(last + 4);
    }
    {
      const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
#pragma unroll
      for (int gq = 0; gq < 4; ++gq) {
        const int gp = 4 * wg + gq;
        const int col = 8 * (2 * gp + (mi >> 1));
        const uint32_t ad = xs + (col >> 6) * 8192 + swz128((uint32_t)mrow, (uint32_t)((col & 63) * 2));
        uint32_t xr[4];
        ldsm_x4(xr, ad);
        const int g0 = 2 * gp, g1 = 2 * gp + 1;
        stsm_x4(ad, pack_bf16(bf16lo(xr[0]) + acc[4 * g0 + 0], bf16hi(xr[0]) + acc[4 * g0 + 1]),
                    pack_bf16(bf16lo(xr[1]) + acc[4 * g0 + 2], bf16hi(xr[1]) + acc[4 * g0 + 3]),
                    pack_bf16(bf16lo(xr[2]) + acc[4 * g1 + 0], bf16hi(xr[2]) + acc[4 * g1 + 1]),
                    pack_bf16(bf16lo(xr[3]) + acc[4 * g1 + 2], bf16hi(xr[3]) + acc[4 * g1 + 3]));
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (wtid == 0) {
      tma_store_2d(&mout, sm + T_X + buf * T_XB + wg * 8192, wg * 64, row0);
      tma_store_commit();
      tma_store_wait_all();
      mbar_arrive(bars + 6 + buf);
    }
  }
}

int transition_fused_fwd_rows() { return 64; }

void transition_fused_fwd_launch(
    const CUtensorMap& mx, const CUtensorMap& mwa, const CUtensorMap& mwb,
    const CUtensorMap& mwst, const CUtensorMap& mout,
    const float* gamma, const float* beta, __nv_bfloat16* xn, __nv_bfloat16* out,
    float* rstd, float* c1, int M, int tiles, float eps, const __nv_bfloat16* xin, cudaStream_t stream) {
  static const bool ready = [] {
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(transition_fwd_fused_t64),
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("transition_fwd_fused_t64 smem opt-in: ") + cudaGetErrorString(e));
    return true;
  }();
  (void)ready;
  transition_fwd_fused_t64<<<(tiles < NCTA ? tiles : NCTA), 256, SMEM_BYTES, stream>>>(mx, mwa, mwb, mwst, mout, gamma, beta, tiles, eps);
}
