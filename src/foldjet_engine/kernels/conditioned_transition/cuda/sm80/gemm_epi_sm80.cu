// gemm_epi_sm80.cu -- the A100 (sm_80) bf16 GEMMs of the token DiT block with their elementwise tails in the epilogue:
//
//   C[m, n] = sum_k A[m, k] B[n, k]     (A [M, K] row stride lda, B [N, K] = nn.Linear's weight), fp32 accumulators, then
//     EPI_GATERES  out = bf16(x[m, n] + sigmoid(g[m % P, n]) C)       the gated residual after the attention's to_out and after the
//                                                                     transition's squeeze (the unfused path: a cuBLAS GEMM writes C as
//                                                                     bf16, a row pass reads it back with x and g)
//     EPI_SWIGLU   out[m, j] = bf16(silu(C[m, a_j]) C[m, b_j])         the transition's expand over the 8-row interleaved [Wa; Wb]
//                                                                     (``interleave8``): a warp's n8 accumulator tiles 2 j / 2 j + 1 are
//                                                                     the a / b columns of the same 8 outputs, held by one thread, so the
//                                                                     [M, 2H] pre-activation is never stored
//     EPI_GATERES_F32X   as EPI_GATERES on an fp32 x (the atom block's residual stream, ``dit_variants`` squeeze); g may be a
//                        column slice of a wider table (row stride ldg); g is staged first and the output goes over it
//   every rounding to bf16 is the single one at the store.
//
// One CTA per output tile.  The mainloop is the A100 TriMul's GEMM tile (``trimul_inproj/cuda/sm80/wide_gemm.cuh``: mma.sync m16n8k16, a
// cp.async ring, ldmatrix fragments).  After it the ring is free: the gated residual loads its x and g tiles there with 16-byte cp.async
// (g row r % P), each thread combines its fragment words with them and writes the output word over x's, and the tile leaves as 16-byte row
// stores.  (Measured on the A100 and dropped: a stream-K schedule -- slower than this grid at every token-block shape, the two CTAs per SM
// absorb the last partial wave -- and loading x / g ahead of the mainloop into their own shared area, which costs a CTA per SM.)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "wide_gemm.cuh"

namespace a100 {

enum : int { EPI_GATERES = 2, EPI_SWIGLU = 3, EPI_GATERES_F32X = 4 };

struct EpiParams {
  const __nv_bfloat16* a;  size_t lda;      // [M][K]
  const __nv_bfloat16* b;                   // [N][K]
  __nv_bfloat16* out;      size_t ldo;      // [M][N] (EPI_SWIGLU: [M][N / 2])
  const __nv_bfloat16* x;  size_t ldx;      // [M][N] (EPI_GATERES)
  const float* xf;                          // [M][N] row stride ldx (EPI_GATERES_F32X: the fp32 residual stream)
  const __nv_bfloat16* g;  size_t ldg; int gp;   // [P][N] gate logits (row stride ldg), row period P (EPI_GATERES)
  int M, N, K;
};

// ex2 + rcp (__fdividef): the IEEE division of a build without --use_fast_math costs 10x more
DEVI float silu_mul(float a, float b) { return __fdividef(a, 1.f + __expf(-a)) * b; }
DEVI float sigmoidf_(float g) { return __fdividef(1.f, 1.f + __expf(-g)); }

template <int BM, int BN, int WM, int WN, int ST, int EPI>
struct EpiCfg {
  using Tile = WTile<BM, BN, WM, WN, ST, false, false>;
  static constexpr int ON = EPI == EPI_SWIGLU ? BN / 2 : BN;   // output columns of a tile
  static constexpr int RB = ON * 2 + 16;                       // a staged row (16 bytes of padding: distinct banks per fragment row group)
  static constexpr int STAGE_BYTES = BM * RB;
  static constexpr int RBX = ON * 4 + 16;                      // a staged fp32 x row (EPI_GATERES_F32X)
  // the gated residual: x (then the output) and g; with an fp32 x: g (then the output) and x
  static constexpr int EPI_BYTES = EPI == EPI_GATERES ? 2 * STAGE_BYTES : EPI == EPI_GATERES_F32X ? STAGE_BYTES + BM * RBX : STAGE_BYTES;
  static constexpr int SMEM = Tile::SMEM > EPI_BYTES ? Tile::SMEM : EPI_BYTES;
};

template <int BM, int BN, int WM, int WN, int ST, int MINB, int EPI>
__global__ void __launch_bounds__(32 * WM * WN, MINB) gemm_epi_kernel(const EpiParams p) {
  using C = EpiCfg<BM, BN, WM, WN, ST, EPI>;
  using Tile = typename C::Tile;
  constexpr int NTHR = Tile::NTHR, MT = Tile::MT, NT = 2 * Tile::NP, WTM = Tile::WTM, WTN = Tile::WTN, ON = C::ON, RB = C::RB;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WN, wn = warp % WN, g8 = lane >> 2, q = lane & 3;
  const int tiles_n = p.N / BN;
  const int mtile = (int)blockIdx.x / tiles_n, ntile = (int)blockIdx.x - mtile * tiles_n;   // consecutive CTAs share the A tile
  const int t0 = mtile * BM, n0 = ntile * BN;
  Tile tile;
  const GemmOps o{p.a, p.lda, t0, p.M, p.b, (size_t)p.K, n0, p.N};
  if (p.M - t0 >= BM) tile.run_fast(s0, p.K / Tile::BK, o); else tile.run(s0, p.K / Tile::BK, o);   // run() zero-fills ragged rows
  if constexpr (EPI == EPI_GATERES) {
    constexpr int GR = ON / 8;
#pragma unroll
    for (int e = 0; e < BM * GR / NTHR; ++e) {
      const int idx = tid + NTHR * e, r = idx / GR, gk = idx - r * GR;
      const bool ok = t0 + r < p.M;
      const int gr = ok ? t0 + r : 0;
      cp_async16(s0 + r * RB + gk * 16, p.x + (size_t)gr * p.ldx + n0 + 8 * gk, ok ? 16u : 0u);
      cp_async16(s0 + C::STAGE_BYTES + r * RB + gk * 16, p.g + (size_t)(gr % p.gp) * p.ldg + n0 + 8 * gk, ok ? 16u : 0u);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
  }
  if constexpr (EPI == EPI_GATERES_F32X) {   // g at the front (the output goes over it), the fp32 x behind it
    constexpr int GR = ON / 8, XR = ON / 4;
#pragma unroll
    for (int e = 0; e < BM * GR / NTHR; ++e) {
      const int idx = tid + NTHR * e, r = idx / GR, gk = idx - r * GR;
      const bool ok = t0 + r < p.M;
      cp_async16(s0 + r * RB + gk * 16, p.g + (size_t)((ok ? t0 + r : 0) % p.gp) * p.ldg + n0 + 8 * gk, ok ? 16u : 0u);
    }
#pragma unroll
    for (int e = 0; e < BM * XR / NTHR; ++e) {
      const int idx = tid + NTHR * e, r = idx / XR, xk = idx - r * XR;
      const bool ok = t0 + r < p.M;
      cp_async16(s0 + C::STAGE_BYTES + r * C::RBX + xk * 16, p.xf + (size_t)(ok ? t0 + r : 0) * p.ldx + n0 + 4 * xk, ok ? 16u : 0u);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int row = WTM * wm + 16 * mt + g8 + 8 * rh;
      if constexpr (EPI == EPI_SWIGLU) {
#pragma unroll
        for (int j = 0; j < NT / 2; ++j) {
          const float* a = &tile.acc[mt][2 * j][2 * rh];
          const float* b = &tile.acc[mt][2 * j + 1][2 * rh];
          stage_word(s0, row, (WTN / 4) * wn + 4 * j + q, ON, pack_bf16(silu_mul(a[0], b[0]), silu_mul(a[1], b[1])));
        }
      } else if constexpr (EPI == EPI_GATERES_F32X) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int col = WTN * wn + 8 * nt + 2 * q;
          const uint32_t gw = lds32(s0 + row * RB + col * 2);
          const uint32_t xa = s0 + C::STAGE_BYTES + row * C::RBX + col * 4;
          const float v0 = __uint_as_float(lds32(xa)) + sigmoidf_(bf16lo(gw)) * tile.acc[mt][nt][2 * rh];
          const float v1 = __uint_as_float(lds32(xa + 4)) + sigmoidf_(bf16hi(gw)) * tile.acc[mt][nt][2 * rh + 1];
          stage_word(s0, row, col / 2, ON, pack_bf16(v0, v1));   // over this thread's own g word
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int col = WTN * wn + 8 * nt + 2 * q;
          const uint32_t xw = lds32(s0 + row * RB + col * 2), gw = lds32(s0 + C::STAGE_BYTES + row * RB + col * 2);
          const float v0 = bf16lo(xw) + sigmoidf_(bf16lo(gw)) * tile.acc[mt][nt][2 * rh];
          const float v1 = bf16hi(xw) + sigmoidf_(bf16hi(gw)) * tile.acc[mt][nt][2 * rh + 1];
          stage_word(s0, row, col / 2, ON, pack_bf16(v0, v1));   // over this thread's own x word
        }
      }
    }
  __syncthreads();
  tile_store16<BM, ON, NTHR>(s0, p.out + (size_t)t0 * p.ldo + (EPI == EPI_SWIGLU ? n0 / 2 : n0), p.ldo, p.M - t0);
}

// W8 = 8-row interleave of [Wa; Wb] ([2H][K] -> [2H][K])
__global__ void interleave8_kernel(const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ w8, int H, int K) {
  const int r8 = blockIdx.x;
  const int blk = r8 >> 4, inb = r8 & 15;
  const int src = (inb < 8 ? 0 : H) + 8 * blk + (inb & 7);
  for (int k = threadIdx.x; k < K; k += blockDim.x) w8[(size_t)r8 * K + k] = w[(size_t)src * K + k];
}

}  // namespace a100

namespace {

template <class K>
void set_smem(K kernel, int bytes) { C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); }

const __nv_bfloat16* cbf(const at::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }

void check_mat(const at::Tensor& t, const char* what, int64_t cols) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.size(1) == cols && t.stride(1) == 1 && t.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              what, ": a bf16 CUDA [rows, ", cols, "] matrix, unit column stride, 16-byte aligned rows");
}

template <int BM, int BN, int WM, int WN, int ST, int MINB, int EPI>
void launch(const a100::EpiParams& p) {
  using C = a100::EpiCfg<BM, BN, WM, WN, ST, EPI>;
  auto kern = a100::gemm_epi_kernel<BM, BN, WM, WN, ST, MINB, EPI>;
  static bool set = false;
  if (!set) { set_smem(kern, C::SMEM); set = true; }
  const int grid = ((p.M + BM - 1) / BM) * (p.N / BN);
  kern<<<grid, 32 * WM * WN, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The tiles (``cfg``), each the fastest for some token-block GEMM on the A100 (10 configurations measured, ``gemm_epi_sm80.py``):
// 0 = 128 x 128 (2 x 2 warps, 4 stages, 2 CTAs / SM): the SwiGLU expand; 1 = 128 x 64 (3 CTAs / SM): the squeeze at M >= 4096;
// 2 = 64 x 96 (3 CTAs / SM): to_out, and the squeeze below M 4096
constexpr int64_t TILE_N[3] = {128, 64, 96};

template <int EPI>
void dispatch(const a100::EpiParams& p, int64_t cfg) {
  switch (cfg) {
    case 0: launch<128, 128, 2, 2, 4, 2, EPI>(p); break;
    case 1: launch<128, 64, 2, 2, 4, 3, EPI>(p); break;
    case 2: launch<64, 96, 2, 2, 4, 3, EPI>(p); break;
    default: TORCH_CHECK(false, "gemm_epi: cfg 0..2");
  }
}

// out = epi(a b^T): epi 2 = gated residual (x, g), 3 = SwiGLU (b 8-row interleaved, out [M, N / 2]), 4 = gated residual on an fp32 x
void gemm_epi(at::Tensor a, at::Tensor b, at::Tensor out, int64_t epi, c10::optional<at::Tensor> x, c10::optional<at::Tensor> g, int64_t cfg) {
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(cfg >= 0 && cfg < 3 && epi >= 2 && epi <= 4, "gemm_epi: cfg 0..2, epi 2 (gated residual), 3 (SwiGLU) or 4 (gated residual, fp32 x)");
  check_mat(a, "gemm_epi a", K);
  check_mat(b, "gemm_epi b", K);
  check_mat(out, "gemm_epi out", epi == 3 ? N / 2 : N);
  TORCH_CHECK(b.is_contiguous() && out.size(0) == M && K % 32 == 0 && N % TILE_N[cfg] == 0, "gemm_epi: K a multiple of 32, N of the tile width");
  a100::EpiParams p{};
  p.a = cbf(a); p.lda = a.stride(0);
  p.b = cbf(b);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.ldo = out.stride(0);
  p.M = (int)M; p.N = (int)N; p.K = (int)K;
  if (epi == 2 || epi == 4) {
    TORCH_CHECK(x.has_value() && g.has_value(), "gemm_epi: x and g for the gated residual");
    if (epi == 2) {
      check_mat(*x, "gemm_epi x", N);
    } else {
      TORCH_CHECK(x->is_cuda() && x->scalar_type() == at::kFloat && x->dim() == 2 && x->size(1) == N && x->stride(1) == 1 && x->stride(0) % 4 == 0 &&
                      reinterpret_cast<uintptr_t>(x->data_ptr()) % 16 == 0,
                  "gemm_epi x: an fp32 CUDA [M, N] matrix, unit column stride, 16-byte aligned rows");
    }
    TORCH_CHECK(x->size(0) == M && g->dim() == 2 && g->size(1) == N && g->stride(1) == 1 && g->stride(0) % 8 == 0 && g->scalar_type() == at::kBFloat16 &&
                    g->size(0) > 0 && M % g->size(0) == 0 && reinterpret_cast<uintptr_t>(g->data_ptr()) % 16 == 0,
                "gemm_epi: x [M, N], g [P, N] bf16 with P | M, unit column stride, 16-byte aligned rows");
    if (epi == 2) p.x = cbf(*x); else p.xf = x->data_ptr<float>();
    p.ldx = x->stride(0);
    p.g = cbf(*g); p.ldg = g->stride(0); p.gp = (int)g->size(0);
  } else {
    TORCH_CHECK(N % 16 == 0, "gemm_epi: SwiGLU N = 2H, H a multiple of 8");
  }
  if (M == 0) return;
  const at::cuda::CUDAGuard guard(a.device());
  if (epi == 2) dispatch<a100::EPI_GATERES>(p, cfg);
  else if (epi == 4) dispatch<a100::EPI_GATERES_F32X>(p, cfg);
  else dispatch<a100::EPI_SWIGLU>(p, cfg);
}

void interleave8(at::Tensor w, at::Tensor w8) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.size(0) % 16 == 0 && w8.sizes() == w.sizes() &&
                  w8.is_contiguous() && w8.scalar_type() == at::kBFloat16,
              "interleave8: w [2H, K] bf16 contiguous, H a multiple of 8; w8 like w");
  const int H = (int)(w.size(0) / 2), K = (int)w.size(1);
  const at::cuda::CUDAGuard guard(w.device());
  a100::interleave8_kernel<<<2 * H, 128, 0, at::cuda::getCurrentCUDAStream()>>>(cbf(w), reinterpret_cast<__nv_bfloat16*>(w8.data_ptr()), H, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_epi", &gemm_epi, "out = epi(a b^T) on the A100 GEMM tile: gated residual or SwiGLU");
  m.def("interleave8", &interleave8, "[Wa; Wb] -> 8-row interleave");
}
