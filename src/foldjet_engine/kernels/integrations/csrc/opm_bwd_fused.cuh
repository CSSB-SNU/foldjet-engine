// opm_bwd_fused.cuh -- Zero-O fused Hopper (sm_90a) WGMMA+TMA dWo kernel for OuterProductMean (CM=64, CH=32, CZ=128).
//
// Paired with opm16FusedK (Zero-O Forward) and opm_dgrad (which produces dO, prescaled dzp = bf16(dz/norm), and dbo):
//   opm_bwd_dwo_prescaled recomputes O_tile = A_tile @ B_tile^T in SMEM/registers (m64n128k16) and accumulates
//   dWo [128, 1024] = dzp^T @ O (m64n128k16_mn, kept in registers across all tiles) with ZERO O saved in Forward,
//   ZERO norm reads, ZERO sDZ in-place scaling, ZERO dbo/sBO overhead, and 0B register spills!
// Included by opm_epilogue.cu when MINIWORLD_OPM_FUSED && CZ == 128 && CM_MSA == 64.
namespace {
namespace bwd_fused {

__device__ __forceinline__ uint32_t su(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(su(dst)), "l"(m), "r"(x), "r"(y), "r"(su(b)) : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(su(dst)), "l"(m), "r"(x), "r"(y), "r"(z), "r"(su(b)) : "memory");
}
__device__ __forceinline__ void tma4(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z, int w) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
               :: "r"(su(dst)), "l"(m), "r"(x), "r"(y), "r"(z), "r"(w), "r"(su(b)) : "memory");
}
__device__ __forceinline__ uint64_t desc_o64(const void* p) {
  const uint32_t a = su(p);
  return uint64_t((a >> 4) & 0x3fffu) | (uint64_t(128 * 64 / 16) << 16) | (uint64_t(32) << 32) | (uint64_t(2) << 62);
}
__device__ __forceinline__ void decodeTile(int tile, int tilesI, int tilesJ, int& ti, int& tj) {
  constexpr int G_SWZ = 8;
  const int tilesPerBand = G_SWZ * tilesJ;
  const int band = tile / tilesPerBand;
  const int rem = tile - band * tilesPerBand;
  const int firstI = band * G_SWZ;
  const int bandI = min(G_SWZ, tilesI - firstI);
  tj = rem / bandI;
  ti = firstI + (rem - tj * bandI);
}

namespace dwo {
constexpr int GROUPS = 4;               // 4 groups of (8 c x 32 e = 256 cols of dWo)
constexpr int SPLITS = 32;              // 32 splits -> 4 * 32 = 128 CTAs (1 wave on H100)
constexpr int NST_LR = 2;
constexpr int NST_DZ = 2;
constexpr int A_B = 2 * 64 * 64 * 2;    // 16 KiB: 2 ch x [16 i][4 c][64 s]
constexpr int B_B = 256 * 64 * 2;       // 32 KiB: [8 j * 32 e][64 s]
constexpr int LR_B = A_B + B_B;         // 48 KiB
constexpr int DZ_B = 128 * 128 * 2;     // 32 KiB: [2 z-halves][128 pairs][64 z] (already scaled by 1/norm!)
constexpr int O_B = 128 * 128 * 2;      // 32 KiB: [4 c][128 pairs][32 e] (64B swizzle)
constexpr int LR_O = 0;
constexpr int DZ_O = LR_O + NST_LR * LR_B;    // 96 KiB
constexpr int O_O = DZ_O + NST_DZ * DZ_B;     // 160 KiB (2 slabs: ch=0 in sO0, ch=1 in sO1 -> +64 KiB = 224 KiB!)
constexpr int BAR_O = O_O + 2 * O_B;          // 224 KiB
constexpr int SMEM = BAR_O + 128;             // 224.125 KiB <= 227 KiB!
static_assert(SMEM <= 227 * 1024, "opm_bwd_dwo_prescaled SMEM");

struct Params {
  CUtensorMap mA;   // A2 bf16 [N][32][S]: dims {S, 32, N}, box {64, 4, 16}, 128B swizzle
  CUtensorMap mB;   // BT bf16 [N*32][S]:  dims {S, N*32},  box {64, 128},   128B swizzle
  CUtensorMap mDZ;  // dzp bf16 [N][N][128]: dims {64, N, N, 2}, box {64, 8, 16, 2}, 128B swizzle
  float* part;      // [SPLITS, 128, 1024]
  int N, S, tilesI, tilesJ, ntiles;
};

__global__ void __launch_bounds__(384) opm_bwd_dwo_prescaled_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + LR_O;
  uint8_t* sDZ = sm + DZ_O;
  uint8_t* sO = sm + O_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST_LR;
  uint64_t *dzFull = lrEmpty + NST_LR, *dzEmpty = dzFull + NST_DZ;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int grp = (int)blockIdx.x;
  const int sp = (int)blockIdx.y;
  const int t0 = (p.ntiles * sp) / SPLITS;
  const int t1 = (p.ntiles * (sp + 1)) / SPLITS;
  const int nStepsS = p.S >> 6;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST_LR; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < NST_DZ; ++s) { barInit(dzFull + s, 1); barInit(dzEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int lrStep = 0, dzStep = 0;
      for (int t = t0; t < t1; ++t) {
        int ti, tj;
        decodeTile(t, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 16, j0 = tj * 8;
        {
          const int sl = dzStep % NST_DZ;
          const uint32_t ph = ((dzStep / NST_DZ) & 1) ^ 1;
          if (dzStep >= NST_DZ) barWait(dzEmpty + sl, ph);
          barExpect(dzFull + sl, DZ_B);
          tma4(sDZ + sl * DZ_B, &p.mDZ, dzFull + sl, 0, j0, i0, 0);
          ++dzStep;
        }
        for (int ks = 0; ks < nStepsS; ++ks) {
          const int sl = lrStep % NST_LR;
          const uint32_t ph = ((lrStep / NST_LR) & 1) ^ 1;
          if (lrStep >= NST_LR) barWait(lrEmpty + sl, ph);
          uint8_t* dst = sLR + sl * LR_B;
          barExpect(lrFull + sl, LR_B);
          tma3(dst,               &p.mA, lrFull + sl, ks * 64, grp * 8,     i0);
          tma3(dst + 8192,        &p.mA, lrFull + sl, ks * 64, grp * 8 + 4, i0);
          tma2(dst + A_B,         &p.mB, lrFull + sl, ks * 64, j0 * 32);
          tma2(dst + A_B + 16384, &p.mB, lrFull + sl, ks * 64, (j0 + 4) * 32);
          ++lrStep;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wg - 1;
  const int w4 = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);

  float accW0[64], accW1[64];
#pragma unroll
  for (int k = 0; k < 64; ++k) { accW0[k] = 0.f; accW1[k] = 0.f; }

  auto store_sO = [&](uint8_t* dstO, const float (&accO)[64]) {
    const int r0 = 16 * w4 + g;
    const int r1 = r0 + 8;
    const int cl = r0 & 3;
    const int il0 = r0 >> 2, il1 = r1 >> 2;
    const int sw0 = ((il0 * 8 + cw * 4) >> 1) & 3;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int j_in_wg = nt >> 2;
      const int e_blk = nt & 3;
      const int p0 = il0 * 8 + cw * 4 + j_in_wg;
      const int p1 = il1 * 8 + cw * 4 + j_in_wg;
      const int sw = (sw0 + (j_in_wg >> 1)) & 3;
      uint8_t* base = dstO + cl * 8192 + ((e_blk ^ sw) << 4) + tig * 4;
      *reinterpret_cast<__nv_bfloat162*>(base + p0 * 64) = __float22bfloat162_rn(make_float2(accO[nt * 4 + 0], accO[nt * 4 + 1]));
      *reinterpret_cast<__nv_bfloat162*>(base + p1 * 64) = __float22bfloat162_rn(make_float2(accO[nt * 4 + 2], accO[nt * 4 + 3]));
    }
  };

  uint8_t* sO0 = sO;
  uint8_t* sO1 = sO + O_B;
  int lrStep = 0, dzStep = 0;
  for (int t = t0; t < t1; ++t) {
    // 1. Compute ch=0 O_sub (overlapped with previous tile's ch=1 dWo if t > t0!)
    float accO[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) accO[k] = 0.f;
    const int lrStep0 = lrStep;
    for (int ks = 0; ks < nStepsS; ++ks) {
      const int sl = (lrStep0 + ks) % NST_LR;
      const uint32_t ph = ((lrStep0 + ks) / NST_LR) & 1;
      barWait(lrFull + sl, ph);
      const uint8_t* sA0 = sLR + sl * LR_B;
      const uint8_t* sB = sA0 + A_B + cw * 16384;
      wg::fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wg::mma_m64n128k16(wg::desc(sA0 + kk * 32), wg::desc(sB + kk * 32), accO, (ks | kk) != 0);
      }
      wg::commit();
      if (ks + 1 < nStepsS) wg::wait();
    }

    // 2. Wait for prescaled sDZ + finish ch=0 O_sub; write sO0 (independent of prev tile's sO1!)
    const int dz_sl = dzStep % NST_DZ;
    const uint32_t dz_ph = (dzStep / NST_DZ) & 1;
    barWait(dzFull + dz_sl, dz_ph);
    ++dzStep;
    const __nv_bfloat16* dzTile = reinterpret_cast<const __nv_bfloat16*>(sDZ + dz_sl * DZ_B);

    wg::wait();
    if (t > t0 && wlead) barArrive(dzEmpty + ((dzStep - 2) % NST_DZ));
    store_sO(sO0, accO);
    wg::proxy_fence();
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    // 3. Issue ch=0 dWo WGMMA (reads sO0)
    wg::fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      wg::mma_m64n128k16_mn(wg::desc_mn(dzTile + wg::off_mn(cw, ks * 16, 0, 128), 1), desc_o64(sO0 + ks * 16 * 64), accW0, ((t - t0) | ks) != 0);
    }
    wg::commit();

    // 4. OVERLAPPED with ch=0 dWo WGMMA: compute ch=1 O_sub!
#pragma unroll
    for (int k = 0; k < 64; ++k) accO[k] = 0.f;
    for (int ks = 0; ks < nStepsS; ++ks) {
      const int sl = (lrStep0 + ks) % NST_LR;
      const uint8_t* sA1 = sLR + sl * LR_B + 8192;
      const uint8_t* sB = sLR + sl * LR_B + A_B + cw * 16384;
      wg::fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wg::mma_m64n128k16(wg::desc(sA1 + kk * 32), wg::desc(sB + kk * 32), accO, (ks | kk) != 0);
      }
      wg::commit();
      if (ks + 1 < nStepsS) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wlead) barArrive(lrEmpty + sl);
      }
    }
    wg::wait();
    if (wlead) barArrive(lrEmpty + ((lrStep0 + nStepsS - 1) % NST_LR));
    lrStep += nStepsS;

    // 5. Write sO1 (independent of sO0!) and issue ch=1 dWo WGMMA (left in flight across tile boundary!)
    store_sO(sO1, accO);
    wg::proxy_fence();
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    wg::fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      wg::mma_m64n128k16_mn(wg::desc_mn(dzTile + wg::off_mn(cw, ks * 16, 0, 128), 1), desc_o64(sO1 + ks * 16 * 64), accW1, ((t - t0) | ks) != 0);
    }
    wg::commit();
  }
  wg::wait();
  if (t1 > t0 && wlead) barArrive(dzEmpty + ((dzStep - 1) % NST_DZ));

  // Epilogue: store dWo partial [SPLITS, 128, 1024]
  float* o0 = p.part + (size_t)sp * 128 * 1024 + (size_t)(cw * 64 + w4 * 16 + g) * 1024 + grp * 256 + tig * 2;
  float* o8 = o0 + (size_t)8 * 1024;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    *reinterpret_cast<float2*>(o0 + nt * 8) = make_float2(accW0[nt * 4 + 0], accW0[nt * 4 + 1]);
    *reinterpret_cast<float2*>(o8 + nt * 8) = make_float2(accW0[nt * 4 + 2], accW0[nt * 4 + 3]);
    *reinterpret_cast<float2*>(o0 + 128 + nt * 8) = make_float2(accW1[nt * 4 + 0], accW1[nt * 4 + 1]);
    *reinterpret_cast<float2*>(o8 + 128 + nt * 8) = make_float2(accW1[nt * 4 + 2], accW1[nt * 4 + 3]);
  }
}
}  // namespace dwo
}  // namespace bwd_fused
}  // namespace

// dWo [128, 1024] fp32 from prescaled dzp [N, N, 128] bf16, a2 [N*32, S] bf16, bt [N*32, S] bf16 (Zero O in HBM!)
torch::Tensor opm_bwd_dwo_prescaled(torch::Tensor dzp, torch::Tensor a2, torch::Tensor bt, int64_t N, int64_t S) {
  using namespace bwd_fused;
  TORCH_CHECK(CZ == 128 && CM_MSA == 64, "opm_bwd_dwo_prescaled is built for CM=64, CZ=128");
  TORCH_CHECK(dzp.is_cuda() && dzp.scalar_type() == torch::kBFloat16 && dzp.is_contiguous() && dzp.numel() == N * N * 128, "dzp: bf16 [N, N, 128]");
  TORCH_CHECK(a2.scalar_type() == torch::kBFloat16 && a2.is_contiguous() && a2.sizes() == torch::IntArrayRef({N * 32, S}), "a2: bf16 [N*32, S]");
  TORCH_CHECK(bt.scalar_type() == torch::kBFloat16 && bt.is_contiguous() && bt.sizes() == torch::IntArrayRef({N * 32, S}), "bt: bf16 [N*32, S]");
  TORCH_CHECK(N % 16 == 0 && S % 64 == 0 && S >= 64, "opm_bwd_dwo_prescaled: N % 16, S % 64");

  C10_CUDA_CHECK(cudaSetDevice(dzp.device().index()));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto fo = dzp.options().dtype(torch::kFloat32);

  auto enc2 = [&](CUtensorMap* map, void* ptr, uint64_t d0, uint64_t d1, uint64_t s1, uint32_t b0, uint32_t b1) {
    uint64_t dims[2] = {d0, d1}, strides[1] = {s1};
    uint32_t box[2] = {b0, b1}, es[2] = {1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_dwo_prescaled TMA2 encode: ", (int)rc);
  };
  auto enc3 = [&](CUtensorMap* map, void* ptr, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t s1, uint64_t s2, uint32_t b0, uint32_t b1, uint32_t b2) {
    uint64_t dims[3] = {d0, d1, d2}, strides[2] = {s1, s2};
    uint32_t box[3] = {b0, b1, b2}, es[3] = {1, 1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_dwo_prescaled TMA3 encode: ", (int)rc);
  };
  auto enc4 = [&](CUtensorMap* map, void* ptr, std::array<uint64_t, 4> dims, std::array<uint64_t, 3> strides, std::array<uint32_t, 4> box) {
    uint32_t es[4] = {1, 1, 1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, ptr, dims.data(), strides.data(), box.data(), es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_dwo_prescaled TMA4 encode: ", (int)rc);
  };

  auto part = torch::empty({(long)dwo::SPLITS, 128L, 1024L}, fo);
  dwo::Params dp{};
  enc3(&dp.mA, a2.data_ptr(), S, 32, N, (uint64_t)S * 2, (uint64_t)S * 64, 64, 4, 16);
  enc2(&dp.mB, bt.data_ptr(), S, N * 32, (uint64_t)S * 2, 64, 128);
  enc4(&dp.mDZ, dzp.data_ptr(), {64, (uint64_t)N, (uint64_t)N, 2}, {256, (uint64_t)N * 256, 128}, {64, 8, 16, 2});
  dp.part = part.data_ptr<float>();
  dp.N = (int)N;
  dp.S = (int)S;
  dp.tilesI = (int)(N / 16);
  dp.tilesJ = (int)(N / 8);
  dp.ntiles = dp.tilesI * dp.tilesJ;
  static bool dwo_attr = false;
  if (!dwo_attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(dwo::opm_bwd_dwo_prescaled_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dwo::SMEM));
    dwo_attr = true;
  }
  dwo::opm_bwd_dwo_prescaled_kernel<<<dim3(dwo::GROUPS, dwo::SPLITS), 384, dwo::SMEM, stream>>>(dp);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return reduce_partials(part);
}
