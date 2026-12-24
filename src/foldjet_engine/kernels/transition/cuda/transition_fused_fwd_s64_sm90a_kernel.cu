// transition_fused_fwd_s64_sm90a_kernel.cu -- the D = 128, n = 4 inference forward with NATIVE 64-row units and a STREAMED per-warpgroup weight ring (len64).
// SPDX-License-Identifier: Apache-2.0
// Every consumer warpgroup streams its own 64-row units and its own two-slot ring over the eight hidden chunks (no sharing with the other warpgroup, no
// cluster). Measurement kernel: the weight traffic per row is twice that of the 128-row kernel.
#define transition_fused_fwd_launch transition_fused_fwd_launch_main
#define transition_fused_fwd_rows transition_fused_fwd_rows_main
#include "transition_fused_fwd_sm90a_kernel.cu"
#undef transition_fused_fwd_launch
#undef transition_fused_fwd_rows

static_assert(FWD_SAVE == 0 && LNFRAG == 1 && SPLIT2 == 0 && NCH == 8 && MW_N == 4, "s64 build: n = 4 inference forward, fragment LayerNorm");
#ifndef S64_ROTATE
#define S64_ROTATE 0   // warpgroup 1 walks the hidden chunks starting this many chunks later (spreads the L2 slices read at one time)
#endif
constexpr int R_SLOT = 49152, R_X = 4 * R_SLOT, R_XB = 16384, R_BAR = R_X + 2 * R_XB;
constexpr int R_GB = R_BAR + 128;                                  // gamma[128], beta[128] staged once per CTA
static_assert(R_GB + 1024 <= SMEM_BYTES, "shared memory budget");

extern "C" __global__ void __launch_bounds__(256, 1)
transition_fwd_fused_s64(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mwa,
                         const __grid_constant__ CUtensorMap mwb, const __grid_constant__ CUtensorMap mwst,
                         const __grid_constant__ CUtensorMap mout, const float* __restrict__ gamma,
                         const float* __restrict__ beta, int units, float eps) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const int first = 2 * cta + wg, stride = 2 * NCTA;
  const int n_local = (units > first) ? (units - first + stride - 1) / stride : 0;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + R_BAR);        // w_full[4], x_full[2]
  const uint32_t xs = su + R_X + wg * R_XB;
  if (tid == 0) {
    tma_prefetch_desc(&mx); tma_prefetch_desc(&mwa); tma_prefetch_desc(&mwb); tma_prefetch_desc(&mwst); tma_prefetch_desc(&mout);
    for (int k = 0; k < 6; ++k) mbar_init(bars + k, 1);
    fence_barrier_init();
  }
  float* gbs = reinterpret_cast<float*>(sm + R_GB);
  gbs[tid] = (tid < 128) ? gamma[tid] : beta[tid - 128];
  __syncthreads();
  if (wtid == 0 && n_local > 0) {                                    // x first: the LayerNorm waits on x, not on the weights
    mbar_arrive_expect_tx(bars + 4 + wg, 16384);
#pragma unroll
    for (int c = 0; c < 2; ++c) tma_load_2d(sm + R_X + wg * R_XB + c * 8192, &mx, bars + 4 + wg, c * 64, first * 64);
  }
  auto load_chunk = [&](int s, int j) {                              // this warpgroup's ring slot s <- hidden chunk j (called by wtid 0)
    uint8_t* b = sm + (wg * 2 + s) * R_SLOT;
    uint64_t* bar = bars + wg * 2 + s;
    mbar_arrive_expect_tx(bar, 49152);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      tma_load_2d(b + c * 16384, &mwa, bar, c * 64, j * HS);
      tma_load_2d(b + c * 16384 + 8192, &mwb, bar, c * 64, j * HS);
      tma_load_2d(b + F_WST + c * 8192, &mwst, bar, c * 64, j * HS);
    }
  };
  const int total = n_local * 8;
  if (wtid == 0 && total > 0) {
    load_chunk(0, (wg * S64_ROTATE) & 7);
    if (total > 1) load_chunk(1, (1 + wg * S64_ROTATE) & 7);
  }
  for (int i = 0; i < n_local; ++i) {
    const int row0 = (first + i * stride) * 64;
    if (wtid == 0 && i + 1 < n_local) {                              // pull the next unit's x into L2 now: its TMA load then hits L2, not DRAM
#pragma unroll
      for (int c = 0; c < 2; ++c)
        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\n" :: "l"(&mx), "r"(c * 64), "r"((first + (i + 1) * stride) * 64) : "memory");
    }
    mbar_wait(bars + 4 + wg, i & 1);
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
          const float2 gg = *reinterpret_cast<const float2*>(gbs + 16 * ks + 8 * h + 2 * q);
          const float2 bb = *reinterpret_cast<const float2*>(gbs + 128 + 16 * ks + 8 * h + 2 * q);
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
    for (int jr = 0; jr < 8; ++jr) {
      const uint32_t slot = su + (uint32_t)(wg * 2 + (jr & 1)) * R_SLOT;
      mbar_wait(bars + wg * 2 + (jr & 1), (jr >> 1) & 1);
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
      {                                                              // every wgmma of the previous chunk has retired: its slot is free for chunk c + 1
        const int cg = i * 8 + jr;
        named_bar_sync(3 + wg, 128);
        if (wtid == 0 && cg >= 1 && cg + 1 < total) load_chunk((jr + 1) & 1, (cg + 1 + wg * S64_ROTATE) & 7);
      }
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
    {
      const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
#pragma unroll
      for (int gp = 0; gp < 8; ++gp) {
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
#pragma unroll
      for (int c = 0; c < 2; ++c) tma_store_2d(&mout, sm + R_X + wg * R_XB + c * 8192, c * 64, row0);
      tma_store_commit();
      if (i + 1 < n_local) {                                         // the store has read the buffer: the next unit's x may land in it
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        mbar_arrive_expect_tx(bars + 4 + wg, 16384);
#pragma unroll
        for (int c = 0; c < 2; ++c) tma_load_2d(sm + R_X + wg * R_XB + c * 8192, &mx, bars + 4 + wg, c * 64, (first + (i + 1) * stride) * 64);
      } else {
        tma_store_wait_all();
      }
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
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(transition_fwd_fused_s64),
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("transition_fwd_fused_s64 smem opt-in: ") + cudaGetErrorString(e));
    return true;
  }();
  (void)ready;
  const int ctas = (tiles + 1) / 2;
  transition_fwd_fused_s64<<<(ctas < NCTA ? ctas : NCTA), 256, SMEM_BYTES, stream>>>(mx, mwa, mwb, mwst, mout, gamma, beta, tiles, eps);
}
