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
constexpr int SPLITS = 33;              // 33 splits -> 4 * 33 = 132 CTAs (1 full wave on H100!)
constexpr int NST_LR = 2;
constexpr int NST_DZ = 2;
constexpr int A_B = 2 * 64 * 64 * 2;    // 16 KiB: 2 ch x [4 c][16 i][64 s]
constexpr int B_B = 256 * 64 * 2;       // 32 KiB: [8 j * 32 e][64 s]
constexpr int LR_B = A_B + B_B;         // 48 KiB
constexpr int DZ_B = 128 * 128 * 2;     // 32 KiB: [2 z-halves][8 j][16 i][64 z] (already scaled by 1/norm!)
constexpr int O_B = 2 * 128 * 64 * 2;   // 32 KiB: [2 col_blks][128 pairs][64 cols] (128B swizzle, 0 bank conflicts!)
constexpr int LR_O = 0;
constexpr int DZ_O = LR_O + NST_LR * LR_B;    // 96 KiB
constexpr int O_O = DZ_O + NST_DZ * DZ_B;     // 160 KiB (2 slabs: ch=0 in sO0, ch=1 in sO1 -> +64 KiB = 224 KiB!)
constexpr int BAR_O = O_O + 2 * O_B;          // 224 KiB
constexpr int SMEM = BAR_O + 128;             // 224.125 KiB <= 227 KiB!
static_assert(SMEM <= 227 * 1024, "opm_bwd_dwo_prescaled SMEM");

struct Params {
  CUtensorMap mA;   // A2 bf16 [N][32][S] seen as dims {S, N, 32}, box {64, 16, 4}, 128B swizzle -> [4 c][16 i][64 s]
  CUtensorMap mB;   // BT bf16 [N*32][S]:  dims {S, N*32},  box {64, 128},   128B swizzle
  CUtensorMap mDZ;  // dzp bf16 [N][N][128] seen as dims {64, N_i, N_j, 2}, box {64, 16, 8, 2}, 128B swizzle -> [2 z][8 j][16 i][64 z]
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
          tma4(sDZ + sl * DZ_B, &p.mDZ, dzFull + sl, 0, i0, j0, 0);
          ++dzStep;
        }
        for (int ks = 0; ks < nStepsS; ++ks) {
          const int sl = lrStep % NST_LR;
          const uint32_t ph = ((lrStep / NST_LR) & 1) ^ 1;
          if (lrStep >= NST_LR) barWait(lrEmpty + sl, ph);
          uint8_t* dst = sLR + sl * LR_B;
          barExpect(lrFull + sl, LR_B);
          tma3(dst,               &p.mA, lrFull + sl, ks * 64, i0, grp * 8);
          tma3(dst + 8192,        &p.mA, lrFull + sl, ks * 64, i0, grp * 8 + 4);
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
  const int st_r = lane & 7, st_mq = lane >> 3;
  const int col_blk = w4 >> 1;
  const int e_hi = (w4 & 1) * 4;
  const uint32_t st_sw_off = (uint32_t)(st_r * 128 + (((e_hi + st_mq) ^ st_r) << 4));

  float accW0[64], accW1[64];
#pragma unroll
  for (int k = 0; k < 64; ++k) { accW0[k] = 0.f; accW1[k] = 0.f; }

  auto store_sO = [&](uint8_t* dstO, const float (&accO)[64]) {
    const uint32_t base_u = su(dstO + col_blk * 16384) + (uint32_t)(cw * 4 * 16 * 128) + st_sw_off;
#pragma unroll
    for (int j_in_wg = 0; j_in_wg < 4; ++j_in_wg) {
      uint32_t lo[4], hi[4];
#pragma unroll
      for (int e_blk = 0; e_blk < 4; ++e_blk) {
        const int nt = j_in_wg * 4 + e_blk;
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(accO[nt * 4 + 0], accO[nt * 4 + 1]);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(accO[nt * 4 + 2], accO[nt * 4 + 3]);
        lo[e_blk] = *reinterpret_cast<const uint32_t*>(&h0);
        hi[e_blk] = *reinterpret_cast<const uint32_t*>(&h1);
      }
      const uint32_t a0 = base_u + (uint32_t)(j_in_wg * 16 * 128);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(a0), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(a0 + 1024u), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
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

    // 3. Issue ch=0 dWo WGMMA (reads sO0, 128B swizzle MN-major)
    wg::fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      wg::mma_m64n128k16_mn(wg::desc_mn(dzTile + wg::off_mn(cw, ks * 16, 0, 128), 1), wg::desc_mn(sO0 + ks * 16 * 128, 1024), accW0, ((t - t0) | ks) != 0);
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
      wg::mma_m64n128k16_mn(wg::desc_mn(dzTile + wg::off_mn(cw, ks * 16, 0, 128), 1), wg::desc_mn(sO1 + ks * 16 * 128, 1024), accW1, ((t - t0) | ks) != 0);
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
  enc3(&dp.mA, a2.data_ptr(), S, N, 32, (uint64_t)S * 64, (uint64_t)S * 2, 64, 16, 4);
  enc2(&dp.mB, bt.data_ptr(), S, N * 32, (uint64_t)S * 2, 64, 128);
  enc4(&dp.mDZ, dzp.data_ptr(), {64, (uint64_t)N, (uint64_t)N, 2}, {(uint64_t)N * 256, 256, 128}, {64, 16, 8, 2});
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

// =================================================================================================
// Zero-dO, Zero-dzp Fused OPM Backward (CM=64, CH=32, CZ=128, S in {64, 128}):
//   1) opm_bwd_dside_kernel<false, NS>: dA [S, N*32] + dbo [128] directly from (dz, norm, wot, bt)
//   2) opm_bwd_dside_kernel<true,  NS>: dB [S, N*32] directly from (dz, norm, wot_ec, a2)
//   3) opm_bwd_dwo_direct_kernel:       dWo [128, 1024] directly from (dz, norm, a2, bt)
// Eliminates dO (1.21 GB at L=768), dzp (151 MB), opm_dgrad, and both cuBLAS dA/dB GEMMs!
// =================================================================================================
namespace {
namespace bwd_zero_do {

using bwd_fused::su;
using bwd_fused::barInit;
using bwd_fused::barArrive;
using bwd_fused::barExpect;
using bwd_fused::barWait;
using bwd_fused::tma2;
using bwd_fused::tma3;
using bwd_fused::tma4;
using bwd_fused::decodeTile;

__device__ __forceinline__ uint64_t desc128(uint32_t addr) {
  return ((uint64_t)((addr >> 4) & 0x3fffu)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

template <int SD>
__device__ __forceinline__ void mmaN256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "l"(da), "l"(db), "n"(SD));
}

// m64n64k16 with A K-major (transA=0) and B MN-major (transB=1)
__device__ __forceinline__ void mmaN64_tn(float (&d)[32], uint64_t da, uint64_t db, int accumulate) {
  asm volatile(
    "{\n"
    ".reg .pred p;\n"
    "setp.ne.b32 p, %32, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %33, %34, p, 1, 1, 0, 1;\n"
    "}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(accumulate), "l"(da), "l"(db));
}

// Pack wot [32 c, 32 e, 128 z] -> wot_ec [32 e, 32 c, 128 z] (256 KB, < 1 us)
__global__ void pack_wot_ec_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst) {
  const int row = (int)blockIdx.x;  // 0..1023 = e * 32 + c
  const int e = row >> 5, c = row & 31;
  const int tid = (int)threadIdx.x;  // 0..15 (16 uint4s = 128 bf16)
  dst[(size_t)row * 16 + tid] = src[(size_t)(c * 32 + e) * 16 + tid];
}

// Vectorized HBM3-SOL prescale dz [N*N, 128] / norm [N*N] -> dzp [N*N, 128] + deterministic dbo_part [gridDim.x, 128]
template <bool AFTER>
__global__ void __launch_bounds__(256, 4) opm_prescale_dz_dbo_kernel(
    const __nv_bfloat16* __restrict__ dz, const float* __restrict__ norm,
    __nv_bfloat16* __restrict__ dzp, float* __restrict__ dbo_part, int64_t npairs) {
  const int tid = threadIdx.x;
  const int pair_in_blk = tid >> 4;   // 0..15 (16 pairs per CTA per step)
  const int z8 = tid & 15;            // 0..15 (16 uint4s = 128 bf16 per pair)
  float bo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int64_t stride = (int64_t)gridDim.x * 16;
  int64_t p = (int64_t)blockIdx.x * 16 + pair_in_blk;
  for (; p + stride < npairs; p += 2 * stride) {
    const int64_t p0 = p, p1 = p + stride;
    const float inv0 = 1.0f / __ldg(norm + p0);
    const float inv1 = 1.0f / __ldg(norm + p1);
    uint4 v0 = *reinterpret_cast<const uint4*>(dz + p0 * 128 + z8 * 8);
    uint4 v1 = *reinterpret_cast<const uint4*>(dz + p1 * 128 + z8 * 8);
    __nv_bfloat162* h0 = reinterpret_cast<__nv_bfloat162*>(&v0);
    __nv_bfloat162* h1 = reinterpret_cast<__nv_bfloat162*>(&v1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 f0 = __bfloat1622float2(h0[q]);
      float2 f1 = __bfloat1622float2(h1[q]);
      if constexpr (!AFTER) { bo[q * 2] += f0.x + f1.x; bo[q * 2 + 1] += f0.y + f1.y; }
      f0.x *= inv0; f0.y *= inv0;
      f1.x *= inv1; f1.y *= inv1;
      if constexpr (AFTER)  { bo[q * 2] += f0.x + f1.x; bo[q * 2 + 1] += f0.y + f1.y; }
      h0[q] = __float22bfloat162_rn(f0);
      h1[q] = __float22bfloat162_rn(f1);
    }
    *reinterpret_cast<uint4*>(dzp + p0 * 128 + z8 * 8) = v0;
    *reinterpret_cast<uint4*>(dzp + p1 * 128 + z8 * 8) = v1;
  }
  for (; p < npairs; p += stride) {
    const float inv = 1.0f / __ldg(norm + p);
    uint4 v = *reinterpret_cast<const uint4*>(dz + p * 128 + z8 * 8);
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 f = __bfloat1622float2(h[q]);
      if constexpr (!AFTER) { bo[q * 2] += f.x; bo[q * 2 + 1] += f.y; }
      f.x *= inv; f.y *= inv;
      if constexpr (AFTER)  { bo[q * 2] += f.x; bo[q * 2 + 1] += f.y; }
      h[q] = __float22bfloat162_rn(f);
    }
    *reinterpret_cast<uint4*>(dzp + p * 128 + z8 * 8) = v;
  }

  __shared__ float sbo[16 * 128];
  *reinterpret_cast<float4*>(sbo + pair_in_blk * 128 + z8 * 8 + 0) = make_float4(bo[0], bo[1], bo[2], bo[3]);
  *reinterpret_cast<float4*>(sbo + pair_in_blk * 128 + z8 * 8 + 4) = make_float4(bo[4], bo[5], bo[6], bo[7]);
  __syncthreads();
  if (tid < 128) {
    float sum = 0.f;
#pragma unroll
    for (int r = 0; r < 16; ++r) sum += sbo[r * 128 + tid];
    dbo_part[(size_t)blockIdx.x * 128 + tid] = sum;
  }
}

// Reduce split-K fp32 partials [splits, rows, cols] -> bf16 [rows, cols]
__global__ void reduce_side_bf16_kernel(const float* __restrict__ part, __nv_bfloat16* __restrict__ out, int splits, int64_t nelem) {
  const int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 >= nelem) return;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < splits; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(part + (int64_t)s * nelem + idx);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  __nv_bfloat162 h0 = __floats2bfloat162_rn(acc.x, acc.y);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(acc.z, acc.w);
  uint2 res;
  res.x = *reinterpret_cast<const uint32_t*>(&h0);
  res.y = *reinterpret_cast<const uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(out + idx) = res;
}

namespace dside {
constexpr int GROUPS = 4;               // 4 groups of 8 out_ch x 32 in_ch = 256 cols of Wo
constexpr int NST_DZ = 2;
constexpr int NST_R = 2;
constexpr int W_B = 2 * 256 * 64 * 2;   // 64 KiB: [2 z-blk][256 (8 out_ch x 32 in_ch)][64 z]
constexpr int DZ_WG_B = 2 * 64 * 64 * 2;// 16 KiB/WG: [2 z-blk][8 k_tok][8 out_tok][64 z] (already prescaled dzp!)
constexpr int DZ_B = 2 * DZ_WG_B;       // 32 KiB/stage
constexpr int R_B = 256 * 64 * 2;       // 32 KiB/stage: [8 k_tok x 32 in_ch][64 s]
constexpr int DO_WG_B = 2 * 64 * 64 * 2;// 16 KiB/WG: [2 k_blks][64 (8 out_ch x 8 out_tok)][64 (2 k_tok x 32 in_ch)]
constexpr int W_O = 0;
constexpr int DZ_O = W_O + W_B;                 // 64 KiB
constexpr int R_O = DZ_O + NST_DZ * DZ_B;       // 128 KiB
constexpr int DO_O = R_O + NST_R * R_B;         // 192 KiB
constexpr int BAR_O = DO_O + 2 * DO_WG_B;       // 224 KiB
constexpr int SMEM = BAR_O + 128;               // 224.125 KiB <= 227 KiB!
static_assert(SMEM <= 227 * 1024, "opm_bwd_dside SMEM");

struct Params {
  CUtensorMap mW;    // wot / wot_ec [1024, 128]: dims {64, 1024, 2}, box {64, 128, 1}, 128B swizzle
  CUtensorMap mDZ;   // dzp [N, N, 128]: dA={64, N_i, N_j, 2}, dB={64, N_j, N_i, 2}, box {64, 8, 8, 2}, 128B swizzle
  CUtensorMap mR;    // bt / a2 [N*32, S]: dims {S, N*32}, box {64, 128}, 128B swizzle
  __nv_bfloat16* out_bf16; // [S, N*32] when splits_k == 1
  float* out_part;         // [splits_k, S, N*32] when splits_k > 1
  int N, S, tilesOut, tilesIn, splitsK;
};

struct DualParams {
  Params side[2];
};

// Unified Zero-dO dual-side (dA + dB) kernel on prescaled dzp:
// 1 launch for both sides eliminates tail wave quantization (L=384: 384 half-CTAs = 2.91 waves vs 2x 0.73 waves)
// and eliminates split-K reduction at L=768 (384 full-CTAs = 2.91 waves, 0 reduce kernels, 0 part_side HBM!).
template <int NS_STEPS>
__global__ void __launch_bounds__(384) opm_bwd_dside_dual_kernel(const __grid_constant__ DualParams dp) {
  const Params& p = dp.side[blockIdx.z];
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm + W_O;
  uint8_t* sDZ = sm + DZ_O;
  uint8_t* sR = sm + R_O;
  uint8_t* sDO = sm + DO_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* wBar = bars;
  uint64_t *dzFull = bars + 1, *dzEmpty = dzFull + NST_DZ;
  uint64_t *rFull = dzEmpty + NST_DZ, *rEmpty = rFull + NST_R;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int to = (int)blockIdx.x / GROUPS;
  const int grp = (int)blockIdx.x - to * GROUPS;
  const int sp = (int)blockIdx.y;
  const int out0 = to * 16;
  const int tk0 = (p.tilesIn * sp) / p.splitsK;
  const int tk1 = (p.tilesIn * (sp + 1)) / p.splitsK;

  if (tid == 0) {
    barInit(wBar, 1);
#pragma unroll
    for (int s = 0; s < NST_DZ; ++s) { barInit(dzFull + s, 1); barInit(dzEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < NST_R; ++s) { barInit(rFull + s, 1); barInit(rEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      barExpect(wBar, W_B);
      tma3(sW,         &p.mW, wBar, 0, grp * 256,       0);
      tma3(sW + 16384, &p.mW, wBar, 0, grp * 256 + 128, 0);
      tma3(sW + 32768, &p.mW, wBar, 0, grp * 256,       1);
      tma3(sW + 49152, &p.mW, wBar, 0, grp * 256 + 128, 1);

      int dzStep = 0, rStep = 0;
      for (int tk = tk0; tk < tk1; ++tk) {
        const int k0 = tk * 8;
        {
          const int sl = dzStep % NST_DZ;
          const uint32_t ph = ((dzStep / NST_DZ) & 1) ^ 1;
          if (dzStep >= NST_DZ) barWait(dzEmpty + sl, ph);
          uint8_t* dst = sDZ + sl * DZ_B;
          barExpect(dzFull + sl, DZ_B);
          tma4(dst,         &p.mDZ, dzFull + sl, 0, out0,     k0, 0);
          tma4(dst + 16384, &p.mDZ, dzFull + sl, 0, out0 + 8, k0, 0);
          ++dzStep;
        }
#pragma unroll
        for (int ks = 0; ks < NS_STEPS; ++ks) {
          const int sl = rStep % NST_R;
          const uint32_t ph = ((rStep / NST_R) & 1) ^ 1;
          if (rStep >= NST_R) barWait(rEmpty + sl, ph);
          uint8_t* dst = sR + sl * R_B;
          barExpect(rFull + sl, R_B);
          tma2(dst,         &p.mR, rFull + sl, ks * 64, k0 * 32);
          tma2(dst + 16384, &p.mR, rFull + sl, ks * 64, (k0 + 4) * 32);
          ++rStep;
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
  const int st_r = lane & 7, st_mq = lane >> 3;
  uint8_t* myDO = sDO + cw * DO_WG_B;
  const uint32_t myDO_u = su(myDO);
  const uint32_t sW_u = su(sW);
  const int myOut0 = out0 + cw * 8;

  float accSide[NS_STEPS][32];
#pragma unroll
  for (int ks = 0; ks < NS_STEPS; ++ks)
#pragma unroll
    for (int k = 0; k < 32; ++k) accSide[ks][k] = 0.f;

  barWait(wBar, 0);

  int dzStep = 0, rStep = 0;
  for (int tk = tk0; tk < tk1; ++tk) {
    const int dz_sl = dzStep % NST_DZ;
    const uint32_t dz_ph = (dzStep / NST_DZ) & 1;
    barWait(dzFull + dz_sl, dz_ph);
    ++dzStep;

    // 1. WGMMA 1: dO_wg [64 pairs, 256] = dzp_wg @ sW (overlaps with previous tile's kh=1 mmaN64_tn!)
    float accO[128];
#pragma unroll
    for (int k = 0; k < 128; ++k) accO[k] = 0.f;
    const uint32_t dzWG_u = su(sDZ + dz_sl * DZ_B + cw * DZ_WG_B);
    wg::fence();
    mmaN256<0>(accO, desc128(dzWG_u + 0u),  desc128(sW_u + 0u));
    mmaN256<1>(accO, desc128(dzWG_u + 32u), desc128(sW_u + 32u));
    mmaN256<1>(accO, desc128(dzWG_u + 64u), desc128(sW_u + 64u));
    mmaN256<1>(accO, desc128(dzWG_u + 96u), desc128(sW_u + 96u));
    mmaN256<1>(accO, desc128(dzWG_u + 8192u + 0u),  desc128(sW_u + 32768u + 0u));
    mmaN256<1>(accO, desc128(dzWG_u + 8192u + 32u), desc128(sW_u + 32768u + 32u));
    mmaN256<1>(accO, desc128(dzWG_u + 8192u + 64u), desc128(sW_u + 32768u + 64u));
    mmaN256<1>(accO, desc128(dzWG_u + 8192u + 96u), desc128(sW_u + 32768u + 96u));
    wg::commit();

    // Release previous tile's sR once previous kh=1 mmaN64_tn finishes (while this tile's mmaN256 is in flight!)
    if (tk > tk0) {
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (wlead) {
#pragma unroll
        for (int ks = 0; ks < NS_STEPS; ++ks) barArrive(rEmpty + ((rStep - NS_STEPS + ks) % NST_R));
      }
    }
    wg::wait();
    if (wlead) barArrive(dzEmpty + dz_sl);

    // Pack accO[128] -> pk[64] (bf162)
    uint32_t pk[64];
#pragma unroll
    for (int oc = 0; oc < 8; ++oc) {
#pragma unroll
      for (int ib = 0; ib < 4; ++ib) {
        const int cb = oc * 4 + ib;
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(accO[cb * 4 + 0], accO[cb * 4 + 1]);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(accO[cb * 4 + 2], accO[cb * 4 + 3]);
        pk[oc * 8 + ib]     = *reinterpret_cast<const uint32_t*>(&h0);
        pk[oc * 8 + 4 + ib] = *reinterpret_cast<const uint32_t*>(&h1);
      }
    }

    // 2. WGMMA 2 in 2 halves (kh=0: k_l=0..3, kh=1: k_l=4..7): dSide += myDO @ sR
    const int rStep0 = rStep;
    rStep += NS_STEPS;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      if (kh > 0) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (w4 >= kh * 2 && w4 < kh * 2 + 2) {
        const uint32_t slab_u = myDO_u + (uint32_t)((w4 & 1) * 8192);
        const uint32_t aLo = slab_u + (uint32_t)(st_r * 128 + ((st_mq ^ st_r) << 4));
        const uint32_t aHi = slab_u + (uint32_t)(st_r * 128 + (((st_mq + 4) ^ st_r) << 4));
#pragma unroll
        for (int oc = 0; oc < 8; ++oc) {
          const uint32_t* lo = pk + oc * 8;
          const uint32_t* hi = pk + oc * 8 + 4;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(aLo + (uint32_t)(oc * 1024)), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(aHi + (uint32_t)(oc * 1024)), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
        }
      }
      wg::proxy_fence();
      asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

#pragma unroll
      for (int ks = 0; ks < NS_STEPS; ++ks) {
        const int r_sl = (rStep0 + ks) % NST_R;
        if (kh == 0) {
          const uint32_t r_ph = ((rStep0 + ks) / NST_R) & 1;
          barWait(rFull + r_sl, r_ph);
        }
        const uint8_t* rTile = sR + r_sl * R_B + kh * 128 * 128;
        const int acc_init = ((tk - tk0) | kh) != 0;
        wg::fence();
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const uint32_t do_kb = myDO_u + (uint32_t)(kb * 8192);
          const uint8_t* r_kb = rTile + kb * 64 * 128;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mmaN64_tn(accSide[ks], desc128(do_kb + (uint32_t)(kk * 32)), wg::desc_mn(r_kb + kk * 16 * 128, 1), (acc_init | kb | kk) != 0);
          }
        }
        wg::commit();
        if (kh == 0 || ks + 1 < NS_STEPS) wg::wait();
      }
    }
    // kh == 1 last ks is left in flight across the tile boundary to overlap with tk+1's mmaN256!
  }
  wg::wait();
  if (tk1 > tk0 && wlead) {
#pragma unroll
    for (int ks = 0; ks < NS_STEPS; ++ks) barArrive(rEmpty + ((rStep - NS_STEPS + ks) % NST_R));
  }

  // Epilogue: store dSide [S, N*32] (or fp32 partial [splitsK, S, N*32])
  const int out_tok = myOut0 + g;
  const int oc0 = grp * 8 + w4 * 2;
  const int oc1 = oc0 + 1;
  const int64_t col0 = (int64_t)out_tok * 32 + oc0;
  const int64_t col1 = (int64_t)out_tok * 32 + oc1;
  const int64_t rowStride = (int64_t)p.N * 32;
  if (p.splitsK == 1) {
#pragma unroll
    for (int ks = 0; ks < NS_STEPS; ++ks) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int s0 = ks * 64 + nt * 8 + tig * 2;
        *reinterpret_cast<__nv_bfloat162*>(p.out_bf16 + (int64_t)(s0 + 0) * rowStride + col0) =
            __floats2bfloat162_rn(accSide[ks][nt * 4 + 0], accSide[ks][nt * 4 + 2]);
        *reinterpret_cast<__nv_bfloat162*>(p.out_bf16 + (int64_t)(s0 + 1) * rowStride + col0) =
            __floats2bfloat162_rn(accSide[ks][nt * 4 + 1], accSide[ks][nt * 4 + 3]);
      }
    }
  } else {
    float* partBase = p.out_part + (int64_t)sp * p.S * rowStride;
#pragma unroll
    for (int ks = 0; ks < NS_STEPS; ++ks) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int s0 = ks * 64 + nt * 8 + tig * 2;
        *reinterpret_cast<float2*>(partBase + (int64_t)(s0 + 0) * rowStride + col0) =
            make_float2(accSide[ks][nt * 4 + 0], accSide[ks][nt * 4 + 2]);
        *reinterpret_cast<float2*>(partBase + (int64_t)(s0 + 1) * rowStride + col0) =
            make_float2(accSide[ks][nt * 4 + 1], accSide[ks][nt * 4 + 3]);
      }
    }
  }
}
}  // namespace dside
}  // namespace bwd_zero_do
}  // namespace

// Zero-dO fused OPM dual-side dA/dB from pre-scaled dzp [N, N, 128] bf16: returns {dA [S, N*32] bf16, dB [S, N*32] bf16}
std::vector<torch::Tensor> opm_bwd_dside_prescaled(
    torch::Tensor dzp, torch::Tensor wot, torch::Tensor a2, torch::Tensor bt,
    int64_t N, int64_t S) {
  using namespace bwd_zero_do;
  TORCH_CHECK(CZ == 128 && CM_MSA == 64, "opm_bwd_fused_zero_do_prescaled is built for CM=64, CZ=128");
  TORCH_CHECK(dzp.is_cuda() && dzp.scalar_type() == torch::kBFloat16 && dzp.is_contiguous() && dzp.numel() == N * N * 128, "dzp: bf16 [N, N, 128]");
  TORCH_CHECK(wot.scalar_type() == torch::kBFloat16 && wot.is_contiguous() && wot.numel() == 1024 * 128, "wot: bf16 [1024, 128]");
  TORCH_CHECK(a2.scalar_type() == torch::kBFloat16 && a2.is_contiguous() && a2.sizes() == torch::IntArrayRef({N * 32, S}), "a2: bf16 [N*32, S]");
  TORCH_CHECK(bt.scalar_type() == torch::kBFloat16 && bt.is_contiguous() && bt.sizes() == torch::IntArrayRef({N * 32, S}), "bt: bf16 [N*32, S]");
  TORCH_CHECK(N % 16 == 0 && (S == 64 || S == 128), "opm_bwd_fused_zero_do_prescaled: N % 16, S in {64, 128}");

  C10_CUDA_CHECK(cudaSetDevice(dzp.device().index()));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto bf_opt = dzp.options();
  auto fp_opt = dzp.options().dtype(torch::kFloat32);

  auto enc2 = [&](CUtensorMap* map, void* ptr, uint64_t d0, uint64_t d1, uint64_t s1, uint32_t b0, uint32_t b1) {
    uint64_t dims[2] = {d0, d1}, strides[1] = {s1};
    uint32_t box[2] = {b0, b1}, es[2] = {1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_fused_zero_do TMA2 encode: ", (int)rc);
  };
  auto enc3 = [&](CUtensorMap* map, void* ptr, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t s1, uint64_t s2, uint32_t b0, uint32_t b1, uint32_t b2) {
    uint64_t dims[3] = {d0, d1, d2}, strides[2] = {s1, s2};
    uint32_t box[3] = {b0, b1, b2}, es[3] = {1, 1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_fused_zero_do TMA3 encode: ", (int)rc);
  };
  auto enc4 = [&](CUtensorMap* map, void* ptr, std::array<uint64_t, 4> dims, std::array<uint64_t, 3> strides, std::array<uint32_t, 4> box) {
    uint32_t es[4] = {1, 1, 1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, ptr, dims.data(), strides.data(), box.data(), es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_fused_zero_do TMA4 encode: ", (int)rc);
  };

  const int tilesOut = (int)(N / 16);
  const int tilesIn = (int)(N / 8);
  const int base_ctas = tilesOut * dside::GROUPS;
  const int splitsK = (base_ctas * 2 < 264 && tilesIn >= 32) ? 2 : 1;

  auto dA = torch::empty({S, N * 32}, bf_opt);
  auto dB = torch::empty({S, N * 32}, bf_opt);
  auto wot_ec = torch::empty({1024L, 128L}, bf_opt);
  pack_wot_ec_kernel<<<1024, 16, 0, stream>>>(
      reinterpret_cast<const uint4*>(wot.data_ptr()), reinterpret_cast<uint4*>(wot_ec.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  torch::Tensor part_A, part_B;
  if (splitsK > 1) {
    part_A = torch::empty({(long)splitsK, S, N * 32}, fp_opt);
    part_B = torch::empty({(long)splitsK, S, N * 32}, fp_opt);
  }

  static bool dside_attr = false;
  if (!dside_attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(dside::opm_bwd_dside_dual_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, dside::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dside::opm_bwd_dside_dual_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, dside::SMEM));
    dside_attr = true;
  }

  // 1 & 2. Fused dual-side dA + dB in a single wave-balanced kernel launch
  {
    dside::DualParams dp{};
    enc3(&dp.side[0].mW, wot.data_ptr(), 64, 1024, 2, 256, 128, 64, 128, 1);
    enc4(&dp.side[0].mDZ, dzp.data_ptr(), {64, (uint64_t)N, (uint64_t)N, 2}, {(uint64_t)N * 256, 256, 128}, {64, 8, 8, 2});
    enc2(&dp.side[0].mR, bt.data_ptr(), S, N * 32, (uint64_t)S * 2, 64, 128);
    dp.side[0].out_bf16 = reinterpret_cast<__nv_bfloat16*>(dA.data_ptr<at::BFloat16>());
    dp.side[0].out_part = splitsK > 1 ? part_A.data_ptr<float>() : nullptr;
    dp.side[0].N = (int)N; dp.side[0].S = (int)S; dp.side[0].tilesOut = tilesOut; dp.side[0].tilesIn = tilesIn; dp.side[0].splitsK = splitsK;

    enc3(&dp.side[1].mW, wot_ec.data_ptr(), 64, 1024, 2, 256, 128, 64, 128, 1);
    enc4(&dp.side[1].mDZ, dzp.data_ptr(), {64, (uint64_t)N, (uint64_t)N, 2}, {256, (uint64_t)N * 256, 128}, {64, 8, 8, 2});
    enc2(&dp.side[1].mR, a2.data_ptr(), S, N * 32, (uint64_t)S * 2, 64, 128);
    dp.side[1].out_bf16 = reinterpret_cast<__nv_bfloat16*>(dB.data_ptr<at::BFloat16>());
    dp.side[1].out_part = splitsK > 1 ? part_B.data_ptr<float>() : nullptr;
    dp.side[1].N = (int)N; dp.side[1].S = (int)S; dp.side[1].tilesOut = tilesOut; dp.side[1].tilesIn = tilesIn; dp.side[1].splitsK = splitsK;

    if (S == 64) {
      dside::opm_bwd_dside_dual_kernel<1><<<dim3(base_ctas, splitsK, 2), 384, dside::SMEM, stream>>>(dp);
    } else {
      dside::opm_bwd_dside_dual_kernel<2><<<dim3(base_ctas, splitsK, 2), 384, dside::SMEM, stream>>>(dp);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splitsK > 1) {
      const int64_t nelem = S * N * 32;
      const int blocks = (int)((nelem / 4 + 255) / 256);
      reduce_side_bf16_kernel<<<blocks, 256, 0, stream>>>(
          part_A.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dA.data_ptr<at::BFloat16>()), splitsK, nelem);
      reduce_side_bf16_kernel<<<blocks, 256, 0, stream>>>(
          part_B.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dB.data_ptr<at::BFloat16>()), splitsK, nelem);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  return {dA, dB};
}

// Zero-dO fused OPM backward from pre-scaled dzp [N, N, 128] bf16: returns {dA [S, N*32] bf16, dB [S, N*32] bf16, dWo [128, 1024] fp32}
std::vector<torch::Tensor> opm_bwd_fused_zero_do_prescaled(
    torch::Tensor dzp, torch::Tensor wot, torch::Tensor a2, torch::Tensor bt,
    int64_t N, int64_t S) {
  auto side = opm_bwd_dside_prescaled(dzp, wot, a2, bt, N, S);
  auto dWo = opm_bwd_dwo_prescaled(dzp, a2, bt, N, S);
  return {side[0], side[1], dWo};
}

// Zero-dO fused OPM backward: returns {dA [S, N*32] bf16, dB [S, N*32] bf16, dWo [128, 1024] fp32, dbo [128] fp32}
std::vector<torch::Tensor> opm_bwd_fused_zero_do(
    torch::Tensor dz, torch::Tensor norm, torch::Tensor wot, torch::Tensor a2, torch::Tensor bt,
    int64_t N, int64_t S, int64_t after) {
  using namespace bwd_zero_do;
  TORCH_CHECK(CZ == 128 && CM_MSA == 64, "opm_bwd_fused_zero_do is built for CM=64, CZ=128");
  TORCH_CHECK(dz.is_cuda() && dz.scalar_type() == torch::kBFloat16 && dz.is_contiguous() && dz.numel() == N * N * 128, "dz: bf16 [N, N, 128]");
  TORCH_CHECK(norm.scalar_type() == torch::kFloat32 && norm.is_contiguous() && norm.numel() == N * N, "norm: fp32 [N, N]");
  TORCH_CHECK(N % 16 == 0 && (S == 64 || S == 128), "opm_bwd_fused_zero_do: N % 16, S in {64, 128}");

  C10_CUDA_CHECK(cudaSetDevice(dz.device().index()));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto bf_opt = dz.options();
  auto fp_opt = dz.options().dtype(torch::kFloat32);

  // 0. Prescale dz -> dzp + deterministic dbo in ONE HBM3-SOL vectorized pass
  auto dzp = torch::empty({N, N, 128L}, bf_opt);
  const int64_t npairs = N * N;
  const int prescale_grid = (int)std::min<int64_t>(528, (npairs + 15) / 16);
  auto dbo_part = torch::empty({(long)prescale_grid, 128L}, fp_opt);
  if (after) {
    opm_prescale_dz_dbo_kernel<true><<<prescale_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
        norm.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dzp.data_ptr<at::BFloat16>()),
        dbo_part.data_ptr<float>(), npairs);
  } else {
    opm_prescale_dz_dbo_kernel<false><<<prescale_grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dz.data_ptr<at::BFloat16>()),
        norm.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dzp.data_ptr<at::BFloat16>()),
        dbo_part.data_ptr<float>(), npairs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto dbo = reduce_partials(dbo_part);

  auto out = opm_bwd_fused_zero_do_prescaled(dzp, wot, a2, bt, N, S);
  return {out[0], out[1], out[2], dbo};
}
