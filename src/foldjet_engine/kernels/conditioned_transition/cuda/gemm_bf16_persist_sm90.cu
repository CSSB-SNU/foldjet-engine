// gemm_bf16_persist_sm90.cu -- the token DiT's q|k|v|g, out and squeeze GEMMs (bf16, f32 accumulate) on sm_90a: out = x W^T (+ bias).
//
// Glue (this file, engine code) around the colabfold-cuda device bodies of denoisegemm_bf16_cf.cuh, which holds five tile forms:
//   variant 0  ZY1W    64 x 128 tile, 1 warpgroup, grid (N/128, ceil(M/64)), 8-stage ring   -- small M (one row tile a 64 rows)
//   variant 1  ZY192   192 x 96 tile, 3 warpgroups, grid (N/96, ceil(M/192)), 6-stage ring -- one wave of 132 SMs at 1536 < M <= 3072 for N = 768
//   variant 2  WS192   192 x 192 tiles, persistent grid min(tiles, SMs), TMA warpgroup + 3 math warpgroups, 4-stage ring -- N = 3072
//   variant 3  SHORT   64 weight rows x 48 (24 up to M 264) token rows, transposed, grid (N/64, ceil(M/48)), cf #870 SHORT132 -- one wave to M 528
//   variant 4  SHORTQ  64 x 192 (96 up to M 256), 1 warpgroup, grid (ceil(M/64), N/192), cf #870 f16ShortQkv64K -- q|k|v|g at short M, K 768
// W is the weight [N, K] in its natural order (cf permutes its rows, PERM32, to get eight consecutive channels in a lane; the epilogue here
// transposes the pairs inside a lane quad instead: no weight copy).
// x [M, K] bf16 (row stride may exceed K), out [M, N] bf16 contiguous, bias [N] bf16 or none (added in f32 before the one rounding).
// K is 768 or 1536; N a multiple of the tile's N (128 / 96 / 192).
//
// PDL: `pdl` launches with the programmatic-stream-serialization attribute; the kernels' `PDL_WAIT()` (griddepcontrol.wait, defined
// in denoisegemm_bf16_cf.cuh, overridable before the include) is the one place the PDL work edits. Without the attribute it is a no-op.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "denoisegemm_bf16_cf.cuh"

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
// [rows, cols] bf16 row-major with row stride `rs` elements, box = (boxC columns, boxR rows), 128B swizzle (as cf's makeMap2D)
void map2d(CUtensorMap* m, const void* ptr, int64_t rows, int64_t cols, int64_t rs, uint32_t boxC, uint32_t boxR) {
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)(rs * 2)};
  const cuuint32_t box[2] = {boxC, boxR}, elem[2] = {1, 1};
  TORCH_CHECK(encoder()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map encode failed");
}

template <typename P>
void launch(void (*kern)(const P), dim3 grid, dim3 block, size_t smem, const P& p, bool pdl) {
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attribute");
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(err == cudaSuccess, "gemm_bf16_persist launch: ", cudaGetErrorString(err));
}

template <int KF, bool BIAS>
void run(int variant, torch::Tensor& x, torch::Tensor& w, torch::Tensor& out, const __nv_bfloat16* bias, int64_t sms, bool pdl) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  constexpr int BK = 64;
  const int64_t xs = x.stride(0);
  if (variant == 0) {
    constexpr int ST = 8, BM = 64, BN = 128, smem = ST * (BM + BN) * BK * 2 + 128;
    TORCH_CHECK(N % BN == 0, "variant 0: N % 128");
    dgbf::ZeroYP p{};
    map2d(&p.tmX, x.data_ptr(), M, K, xs, BK, BM);
    map2d(&p.tmW, w.data_ptr(), N, K, K, BK, BN);
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.bias = bias; p.M = M; p.N = N; p.K = K;
    launch(dgbf::bf16ZeroY1WgK<ST, KF, false, BIAS>, dim3(N / BN, (M + BM - 1) / BM), dim3(128), smem, p, pdl);
  } else if (variant == 1) {
    constexpr int ST = 6, BM = 192, BN = 96, smem = ST * (BM + BN) * BK * 2 + 128;
    TORCH_CHECK(N % BN == 0, "variant 1: N % 96");
    dgbf::ZeroYP p{};
    map2d(&p.tmX, x.data_ptr(), M, K, xs, BK, 96);
    map2d(&p.tmW, w.data_ptr(), N, K, K, BK, BN);
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.bias = bias; p.M = M; p.N = N; p.K = K;
    launch(dgbf::bf16ZeroY192x96K<ST, KF, BIAS>, dim3(N / BN, (M + BM - 1) / BM), dim3(384), smem, p, pdl);
  } else if (variant == 3) {
    // [cf-f4] transposed one-wave short-M form (cf #870 SHORT132): 64 weight rows x BM token rows a CTA, BM 24 up to 264 rows, else 48
    TORCH_CHECK(N % 64 == 0 && bias == nullptr, "variant 3: N % 64, no bias");
    constexpr int PRE_W = 4;
    constexpr int ST = KF == 768 ? 12 : 15, ST24 = KF == 768 ? 12 : 20;   // K 1536: as many stages as fit 227 KB (cf: 10)
    const bool b24 = M <= 264;
    const int BMv = b24 ? 24 : 48;
    dgbf::ZeroYP p{};
    map2d(&p.tmX, x.data_ptr(), M, K, xs, BK, BMv);
    map2d(&p.tmW, w.data_ptr(), N, K, K, BK, 64);
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.bias = nullptr; p.M = M; p.N = N; p.K = K;
    const dim3 grid(N / 64, (M + BMv - 1) / BMv);
    if (b24) launch(dgbf::bf16Short64xBMK<24, KF, ST24, PRE_W>, grid, dim3(128), ST24 * (64 + 24) * BK * 2 + 256, p, pdl);
    else     launch(dgbf::bf16Short64xBMK<48, KF, ST, PRE_W>, grid, dim3(128), ST * (64 + 48) * BK * 2 + 256, p, pdl);   // (+256: up to 20 mbarriers)
  } else if (variant == 4) {
    // [cf-f4] one-wave 64 x 192 (96 up to M 256) q|k|v|g form at short M (cf #870 f16ShortQkv64K), K 768 only
    TORCH_CHECK(KF == 768 && N % 192 == 0, "variant 4: K 768, N % 192");
    constexpr int ST = 6, PRE_W = 4;
    const bool b96 = M <= 256;
    const int BNv = b96 ? 96 : 192;
    dgbf::ZeroYP p{};
    map2d(&p.tmX, x.data_ptr(), M, K, xs, BK, 64);
    map2d(&p.tmW, w.data_ptr(), N, K, K, BK, 96);
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.bias = bias; p.M = M; p.N = N; p.K = K;
    const dim3 grid((M + 63) / 64, N / BNv);
    if (b96) launch(dgbf::bf16ShortQkv64K<96, ST, PRE_W, BIAS>, grid, dim3(128), ST * (64 + 96) * BK * 2 + 128, p, pdl);
    else     launch(dgbf::bf16ShortQkv64K<192, ST, PRE_W, BIAS>, grid, dim3(128), ST * (64 + 192) * BK * 2 + 128, p, pdl);
  } else {
    constexpr int ST = 4, BM = 192, BN = 192, smem = ST * (BM + BN) * BK * 2 + 128;
    TORCH_CHECK(N % BN == 0 && (K / BK) % 2 == 0, "variant 2: N % 192, K / 64 even");
    dgbf::F16N256P p{};
    map2d(&p.tmX, x.data_ptr(), M, K, xs, BK, 96);
    map2d(&p.tmW, w.data_ptr(), N, K, K, BK, 96);
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.bias = bias; p.M = M; p.N = N; p.K = K;
    p.mTiles = (M + BM - 1) / BM;
    const int total = p.mTiles * (N / BN);
    launch(dgbf::bf16Tile192_3WgWsPersistK<ST, KF, BIAS>, dim3((unsigned)std::min<int64_t>(total, sms)), dim3(512), smem, p, pdl);
  }
}
}  // namespace

void gemm_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, c10::optional<torch::Tensor> bias, int64_t variant, int64_t sms,
               bool pdl = false) {
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
              "bf16 operands");
  TORCH_CHECK(x.stride(1) == 1 && w.is_contiguous() && out.is_contiguous() && w.size(1) == x.size(1) && out.size(0) == x.size(0) &&
              out.size(1) == w.size(0), "shapes");
  TORCH_CHECK(variant >= 0 && variant <= 4, "variant");
  const int64_t K = x.size(1);
  TORCH_CHECK(K == 768 || K == 1536, "K: 768 or 1536");
  const at::cuda::CUDAGuard guard(x.device());
  const __nv_bfloat16* b = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == torch::kBFloat16 && bias->is_contiguous() && bias->numel() == out.size(1), "bias [N] bf16");
    b = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }
  const int v = (int)variant;
  if (K == 768) { if (b) run<768, true>(v, x, w, out, b, sms, pdl); else run<768, false>(v, x, w, out, b, sms, pdl); }
  else          { if (b) run<1536, true>(v, x, w, out, b, sms, pdl); else run<1536, false>(v, x, w, out, b, sms, pdl); }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_bf16", &gemm_bf16, pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("out"), pybind11::arg("bias"),
        pybind11::arg("variant"), pybind11::arg("sms"), pybind11::arg("pdl") = false);
}
