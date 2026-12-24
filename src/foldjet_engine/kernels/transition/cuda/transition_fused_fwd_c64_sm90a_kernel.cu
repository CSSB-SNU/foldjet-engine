// transition_fused_fwd_c64_sm90a_kernel.cu -- the D = 128, n = 4 inference forward with NATIVE 64-row units, a cluster of two CTAs (len64).
// SPDX-License-Identifier: Apache-2.0
//
// n = 4 has 8 hidden chunks (393 KB of weights), too many to keep resident in one CTA. A cluster of two CTAs splits the hidden dimension: CTA r
// keeps chunks 4 r .. 4 r + 3 resident (196608 B, fetched once), so there is no weight stream at all. The two CTAs run the SAME 64-row units (unit =
// (2 cluster + wg) + i * 2 clusters for warpgroup wg), each computing the partial y of its four chunks; CTA r finalises the columns 64 r .. 64 r + 63
// and receives the other CTA's partial for them through distributed shared memory (fp32, 16 KB, into the x buffer of that warpgroup, which is free
// once the LayerNorm has read x). The residual x of the finalised columns is kept in registers. Handshake per warpgroup: peer_free (my x buffer has
// been read), stage_full (the partial has landed), both remote mbarrier arrivals with release/acquire cluster semantics. The output half is staged in
// the same buffer and stored by TMA; the next x is prefetched into L2 and loaded when the store has read the buffer.
#define transition_fused_fwd_launch transition_fused_fwd_launch_main
#define transition_fused_fwd_rows transition_fused_fwd_rows_main
#include "transition_fused_fwd_sm90a_kernel.cu"
#undef transition_fused_fwd_launch
#undef transition_fused_fwd_rows

static_assert(FWD_SAVE == 0 && LNFRAG == 1 && SPLIT2 == 0 && NCH == 8 && MW_N == 4, "c64 build: n = 4 inference forward, fragment LayerNorm");
constexpr int R_SLOT = 49152, R_X = 4 * R_SLOT, R_XB = 16384, R_BAR = R_X + 2 * R_XB;
constexpr int R_GB = R_BAR + 128;
static_assert(R_GB + 1024 <= SMEM_BYTES, "shared memory budget");

TMN_DEVI uint32_t c64_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
TMN_DEVI void c64_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
TMN_DEVI uint32_t c64_mapa(uint32_t addr, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r; }
TMN_DEVI void c64_remote_arrive(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(remote_bar) : "memory");
}
TMN_DEVI void c64_wait(uint64_t* bar, uint32_t phase) {                 // acquire at cluster scope: the peer's st.shared::cluster are visible
  const uint32_t a = smem_u32(bar);
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(phase) : "memory");
  }
}

extern "C" __global__ void __launch_bounds__(256, 1)
transition_fwd_fused_c64(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mwa,
                         const __grid_constant__ CUtensorMap mwb, const __grid_constant__ CUtensorMap mwst,
                         const __grid_constant__ CUtensorMap mout, const float* __restrict__ gamma,
                         const float* __restrict__ beta, int units, float eps) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const uint32_t rk = c64_rank();
  const int cl = blockIdx.x >> 1, ncl = NCTA / 2;
  const int first = 2 * cl + wg, stride = 2 * ncl;
  const int n_local = (units > first) ? (units - first + stride - 1) / stride : 0;
  // barriers: w_full[4] 0..3, x_full[2] 4..5, peer_free[2] 6..7, stage_full[2] 8..9
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + R_BAR);
  const uint32_t xs = su + R_X + wg * R_XB;
  if (tid == 0) {
    tma_prefetch_desc(&mx); tma_prefetch_desc(&mwa); tma_prefetch_desc(&mwb); tma_prefetch_desc(&mwst); tma_prefetch_desc(&mout);
    for (int k = 0; k < 8; ++k) mbar_init(bars + k, 1);
    mbar_init(bars + 8, 128); mbar_init(bars + 9, 128);
    fence_barrier_init();
  }
  float* gbs = reinterpret_cast<float*>(sm + R_GB);
  gbs[tid] = (tid < 128) ? gamma[tid] : beta[tid - 128];
  __syncthreads();
  c64_sync();                                                          // the peer's barriers exist before any remote arrival
  if (wtid == 0 && n_local > 0) {
    mbar_arrive_expect_tx(bars + 4 + wg, 16384);
#pragma unroll
    for (int c = 0; c < 2; ++c) tma_load_2d(sm + R_X + wg * R_XB + c * 8192, &mx, bars + 4 + wg, c * 64, first * 64);
  }
  if (tid == 0) {
    for (int jl = 0; jl < 4; ++jl) {
      const int j = 4 * (int)rk + jl;
      uint8_t* b = sm + jl * R_SLOT;
      mbar_arrive_expect_tx(bars + jl, 49152);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        tma_load_2d(b + c * 16384, &mwa, bars + jl, c * 64, j * HS);
        tma_load_2d(b + c * 16384 + 8192, &mwb, bars + jl, c * 64, j * HS);
        tma_load_2d(b + F_WST + c * 8192, &mwst, bars + jl, c * 64, j * HS);
      }
    }
  }
  const uint32_t peer = rk ^ 1u;
  for (int i = 0; i < n_local; ++i) {
    const int row0 = (first + i * stride) * 64;
    if (wtid == 0 && i + 1 < n_local) {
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
    uint32_t xraw[4][4];                                                // residual x of the columns this CTA finalises
#pragma unroll
    for (int gp = 0; gp < 4; ++gp)
#pragma unroll
      for (int k = 0; k < 4; ++k) xraw[gp][k] = rk ? af[4 + gp][k] : af[gp][k];
    named_bar_sync(1 + wg, 128);                                        // every thread has read x: this buffer is free for the peer's partial
    if (wtid == 0) c64_remote_arrive(c64_mapa(smem_u32(bars + 6 + wg), peer));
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
    for (int j = 0; j < 4; ++j) {
      const uint32_t slot = su + (uint32_t)j * R_SLOT;
      if (i == 0) mbar_wait(bars + j, 0);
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
    // ---- send the partial of the peer's columns into the peer's x buffer of this warpgroup, receive ours
    c64_wait(bars + 6 + wg, i & 1);                                      // the peer has read x(i): its buffer may take the partial
    {
      const uint32_t dst = c64_mapa(xs, peer);
#pragma unroll
      for (int e4 = 0; e4 < 8; ++e4) {
        const float v0 = rk ? acc[4 * e4] : acc[32 + 4 * e4], v1 = rk ? acc[4 * e4 + 1] : acc[32 + 4 * e4 + 1];
        const float v2 = rk ? acc[4 * e4 + 2] : acc[32 + 4 * e4 + 2], v3 = rk ? acc[4 * e4 + 3] : acc[32 + 4 * e4 + 3];
        asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dst + (uint32_t)(e4 * 128 + wtid) * 16u), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
      }
      c64_remote_arrive(c64_mapa(smem_u32(bars + 8 + wg), peer));
    }
    c64_wait(bars + 8 + wg, i & 1);                                      // the peer's partial of my columns has landed
    float mine[32];
#pragma unroll
    for (int e4 = 0; e4 < 8; ++e4) {
      float4 v;
      asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                   : "r"(xs + (uint32_t)(e4 * 128 + wtid) * 16u) : "memory");
      mine[4 * e4] = (rk ? acc[32 + 4 * e4] : acc[4 * e4]) + v.x;
      mine[4 * e4 + 1] = (rk ? acc[32 + 4 * e4 + 1] : acc[4 * e4 + 1]) + v.y;
      mine[4 * e4 + 2] = (rk ? acc[32 + 4 * e4 + 2] : acc[4 * e4 + 2]) + v.z;
      mine[4 * e4 + 3] = (rk ? acc[32 + 4 * e4 + 3] : acc[4 * e4 + 3]) + v.w;
    }
    named_bar_sync(1 + wg, 128);                                         // the partial has been read by every thread: the buffer takes the output
    {
      const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
#pragma unroll
      for (int gp = 0; gp < 4; ++gp) {
        const int col = 8 * (2 * gp + (mi >> 1));
        const uint32_t ad = xs + swz128((uint32_t)mrow, (uint32_t)((col & 63) * 2));
        const int g0 = 2 * gp, g1 = 2 * gp + 1;
        stsm_x4(ad, pack_bf16(bf16lo(xraw[gp][0]) + mine[4 * g0 + 0], bf16hi(xraw[gp][0]) + mine[4 * g0 + 1]),
                    pack_bf16(bf16lo(xraw[gp][1]) + mine[4 * g0 + 2], bf16hi(xraw[gp][1]) + mine[4 * g0 + 3]),
                    pack_bf16(bf16lo(xraw[gp][2]) + mine[4 * g1 + 0], bf16hi(xraw[gp][2]) + mine[4 * g1 + 1]),
                    pack_bf16(bf16lo(xraw[gp][3]) + mine[4 * g1 + 2], bf16hi(xraw[gp][3]) + mine[4 * g1 + 3]));
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (wtid == 0) {
      tma_store_2d(&mout, sm + R_X + wg * R_XB, 64 * (int)rk, row0);
      tma_store_commit();
      if (i + 1 < n_local) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        mbar_arrive_expect_tx(bars + 4 + wg, 16384);
#pragma unroll
        for (int c = 0; c < 2; ++c) tma_load_2d(sm + R_X + wg * R_XB + c * 8192, &mx, bars + 4 + wg, c * 64, (first + (i + 1) * stride) * 64);
      } else {
        tma_store_wait_all();
      }
    }
  }
  c64_sync();                                                          // no CTA leaves while the peer may still write into / arrive on it
}

int transition_fused_fwd_rows() { return 64; }

void transition_fused_fwd_launch(
    const CUtensorMap& mx, const CUtensorMap& mwa, const CUtensorMap& mwb,
    const CUtensorMap& mwst, const CUtensorMap& mout,
    const float* gamma, const float* beta, __nv_bfloat16* xn, __nv_bfloat16* out,
    float* rstd, float* c1, int M, int tiles, float eps, const __nv_bfloat16* xin, cudaStream_t stream) {
  static const bool ready = [] {
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(transition_fwd_fused_c64),
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("transition_fwd_fused_c64 smem opt-in: ") + cudaGetErrorString(e));
    return true;
  }();
  (void)ready;
  int cl = (tiles + 1) / 2;
  if (cl > NCTA / 2) cl = NCTA / 2;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)(2 * cl), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, transition_fwd_fused_c64, mx, mwa, mwb, mwst, mout, gamma, beta, tiles, eps);
  if (e != cudaSuccess) throw std::runtime_error(std::string("transition_fwd_fused_c64 launch: ") + cudaGetErrorString(e));
}
