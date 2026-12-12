// gemm_swiglu_sm80.cu -- h = bf16(silu(a) b), [a | b] = X [Wa; Wb]^T, on A100 (sm_80): the transition's expand GEMM with the SwiGLU in
// its epilogue, so the [M, 2H] pre-activation never reaches HBM (the unfused path writes it as bf16 and reads it back in a row pass).
//
// One GEMM over an INTERLEAVED weight: W8 [2H, K] holds Wa and Wb in alternating blocks of 8 rows (W8 rows 16 j .. 16 j + 7 = Wa rows
// 8 j .. 8 j + 7, W8 rows 16 j + 8 .. 16 j + 15 = Wb rows 8 j .. 8 j + 7; ``interleave8`` below / ``gemm_swiglu_sm80.pack`` build it). A
// warp's n8 accumulator tiles then come in (a, b) pairs over the same 8 output columns, held by the same thread at the same fragment slots:
// the epilogue forms silu(a) b from fp32 accumulators in registers (one rounding, at the store) and stages the [BM, BN / 2] h tile for
// 16-byte row stores.  The mainloop is the A100 TriMul's GEMM tile (``trimul_inproj/cuda/sm80/wide_gemm.cuh``: mma.sync m16n8k16, a
// cp.async ring, ldmatrix fragments).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "wide_gemm.cuh"

namespace a100 {

struct SwigluParams {
  const __nv_bfloat16* x;  // [M][K]
  const __nv_bfloat16* w;  // [2H][K], 8-row interleaved [Wa; Wb]
  __nv_bfloat16* h;        // [M][H]
  int M, K, H;
};

template <int BM, int BN, int WM, int WN, int ST>
struct SwCfg {
  using Tile = WTile<BM, BN, WM, WN, ST, false, false>;
  static constexpr int HN = BN / 2;                          // h columns of a CTA tile
  static constexpr int STAGE_BYTES = BM * (HN * 2 + 16);     // the staged h tile (rows padded by 16 bytes)
  static constexpr int SMEM = Tile::SMEM > STAGE_BYTES ? Tile::SMEM : STAGE_BYTES;
};

DEVI float silu_mul(float a, float b) { return a / (1.f + __expf(-a)) * b; }

template <int BM, int BN, int WM, int WN, int ST, int MINB>
__global__ void __launch_bounds__(32 * WM * WN, MINB) gemm_swiglu_kernel(const SwigluParams p) {
  using C = SwCfg<BM, BN, WM, WN, ST>;
  using Tile = typename C::Tile;
  constexpr int NTHR = Tile::NTHR, MT = Tile::MT, NT = 2 * Tile::NP, WTM = Tile::WTM, WTN = Tile::WTN, HN = C::HN;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const int ntn = (2 * p.H) / BN;                            // W8 column tiles; consecutive CTAs share the x tile
  const int mtile = (int)blockIdx.x / ntn, ntile = (int)blockIdx.x - mtile * ntn;
  const int t0 = mtile * BM, n0 = ntile * BN;
  Tile tile;
  const GemmOps o{p.x, (size_t)p.K, t0, p.M, p.w, (size_t)p.K, n0, 2 * p.H};
  if ((p.M - t0) >= BM) tile.run_fast(s0, p.K / Tile::BK, o); else tile.run(s0, p.K / Tile::BK, o);   // run() zero-fills the ragged rows
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WN, wn = warp % WN, g8 = lane >> 2, q = lane & 3;
  // the ring is free (run* ends past a barrier with every cp.async retired): stage the h tile there
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int j = 0; j < NT / 2; ++j)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const float* a = &tile.acc[mt][2 * j][2 * rh];
        const float* b = &tile.acc[mt][2 * j + 1][2 * rh];
        stage_word(s0, WTM * wm + 16 * mt + g8 + 8 * rh, (WTN / 4) * wn + 4 * j + q, HN, pack_bf16(silu_mul(a[0], b[0]), silu_mul(a[1], b[1])));
      }
  __syncthreads();
  tile_store16<BM, HN, NTHR>(s0, p.h + (size_t)t0 * p.H + n0 / 2, (size_t)p.H, p.M - t0);
}

// W8 = 8-row interleave of [Wa; Wb] ([2H][K] -> [2H][K])
__global__ void interleave8_kernel(const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ w8, int H, int K) {
  const int r8 = blockIdx.x;                                 // destination row
  const int blk = r8 >> 4, inb = r8 & 15;
  const int src = (inb < 8 ? 0 : H) + 8 * blk + (inb & 7);
  for (int k = threadIdx.x; k < K; k += blockDim.x) w8[(size_t)r8 * K + k] = w[(size_t)src * K + k];
}

}  // namespace a100

namespace {

template <class K>
void set_smem(K kernel, int bytes) { C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); }

template <int BM, int BN, int WM, int WN, int ST, int MINB>
void launch(const a100::SwigluParams& p) {
  using C = a100::SwCfg<BM, BN, WM, WN, ST>;
  auto kern = a100::gemm_swiglu_kernel<BM, BN, WM, WN, ST, MINB>;
  static bool set = false;
  if (!set) { set_smem(kern, C::SMEM); set = true; }
  const int grid = ((p.M + BM - 1) / BM) * ((2 * p.H) / BN);
  kern<<<grid, 32 * WM * WN, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check(const at::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              what, ": a contiguous 16-byte aligned bf16 CUDA matrix");
}

// The tile configurations (``cfg``), A100-measured (M 2560 / 5120 / 10240, K 768, H 1536: 0 fastest at every M, 1.22-1.36x over cuBLAS +
// the SwiGLU row pass, as fast as the cuBLAS GEMM alone): 0 = 128 x 128, 2 x 2 warps, 4 stages, 2 CTAs / SM; 1 = 64 x 128 (small M);
// 2 = 64 x 256, 1 x 4 warps
void gemm_swiglu(at::Tensor x, at::Tensor w8, at::Tensor h, int64_t cfg) {
  check(x, "gemm_swiglu x");
  check(w8, "gemm_swiglu w8");
  check(h, "gemm_swiglu h");
  const int M = (int)x.size(0), K = (int)x.size(1), H = (int)h.size(1);
  TORCH_CHECK(w8.size(0) == 2 * H && w8.size(1) == K && h.size(0) == M, "gemm_swiglu: x [M, K], w8 [2H, K], h [M, H]");
  TORCH_CHECK(K % 32 == 0 && H % 128 == 0, "gemm_swiglu: K a multiple of 32, H of 128");
  const at::cuda::CUDAGuard g(x.device());
  const a100::SwigluParams p{reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w8.data_ptr()),
                             reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), M, K, H};
  if (M == 0) return;
  switch (cfg) {
    case 0: launch<128, 128, 2, 2, 4, 2>(p); break;
    case 1: launch<64, 128, 2, 2, 4, 2>(p); break;
    case 2: launch<64, 256, 1, 4, 4, 2>(p); break;
    default: TORCH_CHECK(false, "gemm_swiglu: cfg 0..2");
  }
}

void interleave8(at::Tensor w, at::Tensor w8) {
  check(w, "interleave8 w");
  check(w8, "interleave8 w8");
  const int H = (int)(w.size(0) / 2), K = (int)w.size(1);
  TORCH_CHECK(w.size(0) % 16 == 0 && w8.sizes() == w.sizes(), "interleave8: w [2H, K] with H a multiple of 8, w8 like w");
  const at::cuda::CUDAGuard g(w.device());
  a100::interleave8_kernel<<<2 * H, 128, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
                                                                               reinterpret_cast<__nv_bfloat16*>(w8.data_ptr()), H, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_swiglu", &gemm_swiglu, "h = bf16(silu(a) b), [a | b] = x [Wa; Wb]^T over the 8-row interleaved weight (sm_80)");
  m.def("interleave8", &interleave8, "[Wa; Wb] -> 8-row interleave");
}
