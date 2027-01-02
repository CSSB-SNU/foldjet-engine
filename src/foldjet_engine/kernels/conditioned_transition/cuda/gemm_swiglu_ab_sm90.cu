// gemm_swiglu_ab_sm90.cu -- the token DiT TRAINING expand on H100: [a | b] = x [Wa; Wb]^T and h = silu(a) b in one sm_90a GEMM
// (bf16 operands, fp32 accumulation, one rounding of each output). a | b are saved for the backward, h feeds the squeeze GEMM. It
// replaces cuBLAS + the SwiGLU row pass, whose read of [a | b] back from HBM (4 u, u = one [M, 768] bf16 operand) was most of its time.
//
// h is made from the fp32 accumulators, so it carries one rounding (the row pass read the rounded a, b).
//
// Tile: 128 rows (two consumer warpgroups of 64) x 64 hidden units; its B operand is 64 rows of Wa and the same 64 rows of Wb (two TMA
// boxes of the plain [Wa; Wb], no repacked weight). A persistent grid walks the (M / 128) x (H / 64) tiles, units fastest: an A tile is
// read by consecutive CTAs while it is in L2, and W (4.7 MB) stays there (rows fastest re-read x from HBM for every unit tile once x
// passed the L2: 494 against 305 us at M 36864). The producer warpgroup streams 64-column slabs of A and B through a ring of NST stages.
// a, b and h have staging tiles of their own, so one epilogue writes all three and the TMA engine drains them under the next tile's
// products (one staging tile for the three in turn serialised the epilogue: gemm_swiglu_sm90.cu's note).
// Measured and dropped (all slower): 128 x 128 and 192 x 64 tiles, a two-CTA cluster that multicasts A, a second accumulator set that
// starts the next tile's products under this one's epilogue.
#include "tmn_kernels.cuh"
using namespace tmn; using namespace tmn::sm90;
#include "wgmma_n.cuh"

constexpr int TBK = 64;   // K elements of a 128-byte slab row
constexpr int NC = 2, TBM = 64 * NC, HT = 64, TBN = 2 * HT, NST = 5;
constexpr int SA = TBM * 128, SB = TBN * 128, F_ST = SA + SB;      // bytes of an A / B slab, of a stage
constexpr int BOX = 64 * 128, STGW = 3 * BOX;                      // a [64 rows][64 columns] bf16 box; per consumer warpgroup a, b, h
constexpr int OSTG = NST * F_ST, OBAR = OSTG + NC * STGW, SMEM = OBAR + 256 + 1024;
static_assert(SMEM <= 232448, "shared memory budget");

TMN_DEVI float sigm_(float a) { return rcpf(1.f + ex2f(-1.4426950408889634f * a)); }
TMN_DEVI uint64_t dsw(uint32_t addr) { return smem_desc(addr, 16, 1024, 1); }
TMN_DEVI void tma_load_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  constexpr uint64_t policy = 0x14F0000000000000ull;  // L2::evict_last: keep Wab (4.7 MB) resident in L2 across M-tiles
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(policy) : "memory");
}
TMN_DEVI void tma_store_2d(const CUtensorMap* map, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
TMN_DEVI void tma_store_2d_ef(const CUtensorMap* map, const void* src, int c0, int c1) {
  constexpr uint64_t policy = 0x12F0000000000000ull;  // L2::evict_first: saved [a | b] is not read until backward; don't pollute L2
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;"
               :: "l"(map), "r"(smem_u32(src)), "r"(c0), "r"(c1), "l"(policy) : "memory");
}

// one slab (4 k-steps of 16) of the 64-row half at a0 into d
TMN_DEVI void slab(float (&d)[HT], uint32_t a0, uint32_t b0) {
  fence_regs(d); wgmma_fence();
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) mma_n128(d, dsw(a0 + ks * 32), dsw(b0 + ks * 32));
  wgmma_commit();
}

__global__ void __launch_bounds__(384, 1)
gemm_swiglu_ab(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, const __grid_constant__ CUtensorMap mAB,
               const __grid_constant__ CUtensorMap mH, int M, int K, int H) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + OBAR);
  uint64_t* empty = full + NST;
  const int NT = H / HT, KB = K / TBK, ntiles = (M / TBM) * NT;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, NC); }
    fence_barrier_init();
  }
  __syncthreads();
  if (wg == 0) {                                                          // ---------------------------------- producer
    setmaxnreg_dec<40>();
    if (tid != 0) return;
    tma_prefetch_desc(&mA); tma_prefetch_desc(&mB);
    uint32_t it = 0;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
      const int m0 = (t / NT) * TBM, h0 = (t % NT) * HT;
      for (int kb = 0; kb < KB; ++kb, ++it) {
        const int s = (int)(it % NST);
        if (it >= NST) mbar_wait(empty + s, ((it / NST) - 1) & 1u);
        mbar_arrive_expect_tx(full + s, F_ST);
        tma_load_2d(sm + s * F_ST, &mA, full + s, kb * TBK, m0);
        tma_load_2d_el(sm + s * F_ST + SA, &mB, full + s, kb * TBK, h0);
        tma_load_2d_el(sm + s * F_ST + SA + HT * 128, &mB, full + s, kb * TBK, H + h0);
      }
    }
    return;
  }
  setmaxnreg_inc<232>();                                                  // --------------------------------- consumers
  const int cw = wg - 1;
  uint8_t* stg = sm + OSTG + cw * STGW;                                   // the a box | the b box | the h box
  const int mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
  uint32_t it = 0;                                                        // the next slab to multiply
  bool first = true;
  float acc[HT];                                                          // 64 rows x 128 columns / 128 threads
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int m0 = (t / NT) * TBM + 64 * cw, h0 = (t % NT) * HT;
#pragma unroll
    for (int e = 0; e < HT; ++e) acc[e] = 0.f;
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = (int)(it % NST);
      mbar_wait(full + s, (it / NST) & 1u);
      slab(acc, su + s * F_ST + cw * 8192, su + s * F_ST + SA);
      if (kb > 0) { wgmma_wait<1>(); fence_regs(acc); if (wtid == 0) mbar_arrive(empty + (it - 1) % NST); }
    }
    wgmma_wait<0>(); fence_regs(acc);
    if (wtid == 0) mbar_arrive(empty + (it - 1) % NST);
    // ---- accumulator group g (8 columns): a is g, b is g + 8; output columns 8 g .. 8 g + 7
    if (!first && wtid == 0) tma_store_wait_read<0>();                   // the previous tile's stores have left the staging
    first = false;
    named_bar_sync(1 + cw, 128);
#pragma unroll
    for (int gp = 0; gp < HT / 16; ++gp) {                                // 16 columns a chunk
      uint32_t wa[4], wb[4], wh[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int g = 2 * gp + (q >> 1), rb = q & 1, ia = 4 * g + 2 * rb, ib = ia + HT / 2;
        const float x0 = acc[ia], x1 = acc[ia + 1], y0 = acc[ib], y1 = acc[ib + 1];
        wa[q] = pack_bf16(x0, x1); wb[q] = pack_bf16(y0, y1);
        wh[q] = pack_bf16(x0 * sigm_(x0) * y0, x1 * sigm_(x1) * y1);
      }
      const int col = 8 * (2 * gp + (mi >> 1));
      const uint32_t p = smem_u32(stg) + swz128((uint32_t)mrow, (uint32_t)(col * 2));
      stsm_x4(p, wa[0], wa[1], wa[2], wa[3]);
      stsm_x4(p + BOX, wb[0], wb[1], wb[2], wb[3]);
      stsm_x4(p + 2 * BOX, wh[0], wh[1], wh[2], wh[3]);
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (wtid == 0) {
      tma_store_2d_ef(&mAB, stg, h0, m0);
      tma_store_2d_ef(&mAB, stg + BOX, H + h0, m0);
      tma_store_2d(&mH, stg + 2 * BOX, h0, m0);
      tma_store_commit();
    }
  }
  if (wtid == 0) tma_store_wait_all();
}

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p, "no TMA");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}
CUtensorMap map2d(const torch::Tensor& t, uint32_t bc, uint32_t br) {
  CUtensorMap map{};
  const cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)}, strides[1] = {(cuuint64_t)t.stride(0) * 2};
  const cuuint32_t box[2] = {bc, br}, elem[2] = {1, 1};
  TORCH_CHECK(encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "tensor map encode failed");
  return map;
}
void run(const torch::Tensor& x, const torch::Tensor& wab, const torch::Tensor& ab, const torch::Tensor& h, int64_t sms) {
  const int64_t M = x.size(0), K = x.size(1), H = h.size(1);
  TORCH_CHECK(M % TBM == 0 && K % TBK == 0 && H % HT == 0, "gemm_swiglu_ab: M % 128, K % 64, H % 64");
  const auto mA = map2d(x, TBK, TBM), mB = map2d(wab, TBK, HT), mAB = map2d(ab, 64, 64), mH = map2d(h, 64, 64);
  const int64_t tiles = (M / TBM) * (H / HT);
  auto kern = gemm_swiglu_ab;
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess, "smem");
  kern<<<(unsigned)std::min<int64_t>(tiles, sms), 384, SMEM, at::cuda::getCurrentCUDAStream()>>>(mA, mB, mAB, mH, (int)M, (int)K, (int)H);
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "gemm_swiglu_ab launch: ", cudaGetErrorString(err));
}
}  // namespace

// x [M, K], wab = [Wa; Wb] [2 H, K] -> ab = [a | b] [M, 2 H], h = silu(a) b [M, H]; all bf16 row-major with a unit column stride.
void gemm_swiglu_ab_host(torch::Tensor x, torch::Tensor wab, torch::Tensor ab, torch::Tensor h, int64_t sms) {
  for (const auto* t : {&x, &wab, &ab, &h})
    TORCH_CHECK(t->is_cuda() && t->dim() == 2 && t->scalar_type() == torch::kBFloat16 && t->stride(1) == 1, "gemm_swiglu_ab: bf16 rows");
  const int64_t M = x.size(0), H = h.size(1);
  TORCH_CHECK(wab.size(0) == 2 * H && wab.size(1) == x.size(1) && ab.size(0) == M && ab.size(1) == 2 * H && h.size(0) == M, "gemm_swiglu_ab: shapes");
  const at::cuda::CUDAGuard guard(x.device());
  run(x, wab, ab, h, sms);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm_swiglu_ab", &gemm_swiglu_ab_host); }
