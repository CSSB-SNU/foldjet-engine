// lt_fwd_sm86.cu -- RTX A5000 / A6000 (sm_86): the OuterProductMean forward product O = A^T B (A, B [S, 32 L] bf16 row-major, fp32 accumulation,
// bf16 output) through cuBLASLt with an explicit algorithm (id 5, tile 20, stages 7, CTA swizzling 1, no split-K, no workspace).
//
// The default heuristic of at::mm picks the 256 x 128 kernel (algorithm 6, tile 24) at these shapes; an exhaustive scan of the cuBLASLt algorithm
// space on both cards (123 valid configurations at S 1024, L 128 .. 384) finds the id-5 / tile-20 kernel 3-10 % faster at L 128 / 256 on the
// A6000 and 3 % on the A5000, level with the default at L 512.  Same arithmetic (bf16 operands, fp32 accumulation, one bf16 rounding); a shape
// or a cuBLAS that does not accept the configuration runs at::mm.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <tuple>

namespace {
struct Plan {
  bool ok = false;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo;
};

Plan make_plan(int64_t M, int64_t N, int64_t K) {
  Plan p;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  // row-major C [M, N] = A^T B with A [K, M], B [K, N]; column-major: C^T = B^T-view (N x K) times A-view^T
  cublasOperation_t o1 = CUBLAS_OP_N, o2 = CUBLAS_OP_T;
  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return p;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &o1, sizeof(o1));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &o2, sizeof(o2));
  if (cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, N, K, N) != CUBLAS_STATUS_SUCCESS) return p;
  if (cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, M, K, M) != CUBLAS_STATUS_SUCCESS) return p;
  if (cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) return p;
  if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 5, &p.algo) != CUBLAS_STATUS_SUCCESS) return p;
  auto set = [&](cublasLtMatmulAlgoConfigAttributes_t at, uint32_t v) { return cublasLtMatmulAlgoConfigSetAttribute(&p.algo, at, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS; };
  if (!(set(CUBLASLT_ALGO_CONFIG_TILE_ID, 20) && set(CUBLASLT_ALGO_CONFIG_STAGES_ID, 7) && set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1) &&
        set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, 0) && set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 1) && set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0)))
    return p;
  cublasLtMatmulHeuristicResult_t hr;
  if (cublasLtMatmulAlgoCheck(handle, p.op, p.la, p.lb, p.lc, p.lc, &p.algo, &hr) != CUBLAS_STATUS_SUCCESS) return p;
  p.ok = hr.workspaceSize == 0;
  return p;
}
}  // namespace

// C = a^T b; a [K, M], b [K, N] contiguous bf16 CUDA matrices
torch::Tensor mm_fwd(torch::Tensor a, torch::Tensor b) {
  const bool plain = a.is_cuda() && b.is_cuda() && a.dim() == 2 && b.dim() == 2 && a.is_contiguous() && b.is_contiguous() && a.scalar_type() == at::kBFloat16 &&
                     b.scalar_type() == at::kBFloat16 && a.size(0) == b.size(0);
  if (!plain) return at::mm(a.t(), b);
  const int64_t K = a.size(0), M = a.size(1), N = b.size(1);
  static std::mutex mu;
  static std::map<std::tuple<int, int64_t, int64_t, int64_t>, Plan> plans;
  const at::cuda::CUDAGuard guard(a.device());
  const Plan* plan;
  {
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_tuple((int)a.get_device(), M, N, K);
    auto it = plans.find(key);
    if (it == plans.end()) it = plans.emplace(key, make_plan(M, N, K)).first;
    plan = &it->second;
  }
  if (!plan->ok) return at::mm(a.t(), b);
  auto c = at::empty({M, N}, a.options());
  const float alpha = 1.f, beta = 0.f;
  const auto status = cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), plan->op, &alpha, b.data_ptr(), plan->la, a.data_ptr(), plan->lb, &beta, c.data_ptr(), plan->lc,
                                     c.data_ptr(), plan->lc, &plan->algo, nullptr, 0, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "OPM sm_86 cuBLASLt GEMM failed: ", (int)status);
  return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("mm_fwd", &mm_fwd); }
