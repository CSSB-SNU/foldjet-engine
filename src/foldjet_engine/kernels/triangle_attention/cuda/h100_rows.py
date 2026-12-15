"""H100 row-blocked TriangleAttention inference, the ending node: the blocks of logical rows are read from and written to the sample's pair in place
(``ln_rows``: the LayerNorm of a block; ``lt_mm_rows``: the out-projection + residual as one strided-batch cublasLt GEMM into the block's rows)."""

from __future__ import annotations

import functools
from pathlib import Path

from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

_SRC = Path(__file__).parent / "h100_sources"


@functools.lru_cache(maxsize=None)
def ext():
    ensure_cuda_home()
    return load_extension(
        name="triattn_h100_rows",
        sources=[str(_SRC / "triattn_rows_sm90.cu")],
        extra_cuda_cflags=[*host_flags(), "-std=c++17", "-O3", *gencodes("90a"), "--use_fast_math", "-DNDEBUG"],
        verbose=False,
    )


# out[rows row0 .. row0 + R of the ending node] = u W^T (+ x, + bias) through cublasLt: the logical row i of the block is the strided batch element i
# (output [C x L] matrices at column stride L C, batch stride C inside the sample's pair [L L, C]); the algorithm is the heuristic's first.
_LT_ROWS_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>
#define LT_CHECK(x) do { auto st_ = (x); TORCH_CHECK(st_ == CUBLAS_STATUS_SUCCESS, "cublasLt status ", int(st_), " at " #x); } while (0)
struct RowsPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; size_t ws; };
torch::Tensor lt_mm_rows(torch::Tensor u, torch::Tensor w, torch::Tensor x, int64_t L, torch::Tensor out, c10::optional<torch::Tensor> bias, int64_t row0) {
  TORCH_CHECK(u.is_cuda() && u.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && u.dim() == 2 && w.dim() == 2 && u.stride(1) == 1 &&
              w.stride(1) == 1 && u.size(1) == w.size(1), "u [R L, K], w [C, K] bf16");
  c10::cuda::CUDAGuard guard(u.device());
  const int64_t M = u.size(0), K = u.size(1), C = w.size(0);
  TORCH_CHECK(L > 0 && M % L == 0 && row0 >= 0 && row0 + M / L <= L, "rows inside the pair");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(0) == L * L && x.size(1) == C, "x: the sample's pair [L L, C]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == L * L && out.size(1) == C, "out: the sample's pair [L L, C]");
  const bool has_b = bias.has_value();
  if (has_b) TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->is_contiguous() && bias->numel() == C, "bias bf16 [C]");
  const int64_t NB = M / L;
  static std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, int64_t, int>, RowsPlan> plans;
  const auto key = std::make_tuple((int)u.get_device(), M, K, C, u.stride(0), w.stride(0), (int)has_b + 2 * (int)(L & 0x3fffffff));
  auto lt = reinterpret_cast<cublasLtHandle_t>(at::cuda::getCurrentCUDABlasLtHandle());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto it = plans.find(key);
  if (it == plans.end()) {
    RowsPlan p;
    LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (has_b) {
      cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
      cudaDataType_t bt = CUDA_R_16BF;
      LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
      LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
      const void* bp = bias->data_ptr();
      LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)));
    }
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, K, C, w.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, L, u.stride(0)));
    LT_CHECK(cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, C, L, L * C));
    int32_t nb = (int32_t)NB;
    int64_t sa = 0, sb = L * u.stride(0), sc = C;
    LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)));
    LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)));
    LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)));
    LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)));
    LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)));
    LT_CHECK(cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)));
    cublasLtMatmulPreference_t pref;
    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t wsmax = 32u << 20;
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsmax, sizeof(wsmax)));
    cublasLtMatmulHeuristicResult_t cand;
    int n = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.la, p.lb, p.lc, p.lc, pref, 1, &cand, &n));
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(n > 0, "no cublasLt algorithm");
    p.algo = cand.algo; p.ws = cand.workspaceSize;
    it = plans.emplace(key, p).first;
  }
  const RowsPlan& p = it->second;
  if (has_b) {
    const void* bp = bias->data_ptr();
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)));
  }
  auto ws = torch::empty({(int64_t)p.ws + 16}, u.options().dtype(at::kByte));
  const float alpha = 1.f, beta = 1.f;
  const int64_t off = row0 * C * 2;
  LT_CHECK(cublasLtMatmul(lt, p.op, &alpha, w.data_ptr(), p.la, u.data_ptr(), p.lb, &beta, (const char*)x.data_ptr() + off, p.lc,
                          (char*)out.data_ptr() + off, p.lc, &p.algo, ws.data_ptr(), p.ws, stream));
  return out;
}
"""


@functools.lru_cache(maxsize=1)
def lt_ext():
    from foldjet_engine.kernels._codegraph import CUDA_HOME_STANDIN
    from foldjet_engine.kernels._nvcc import load_inline_extension as load_inline

    cuda_home = ensure_cuda_home() or CUDA_HOME_STANDIN
    return load_inline(
        name="triattn_h100_lt_rows",
        cpp_sources=_LT_ROWS_CPP,
        functions=["lt_mm_rows"],
        with_cuda=True,
        extra_include_paths=[str(Path(cuda_home) / "targets" / "x86_64-linux" / "include")],
        extra_cflags=["-O3"],
        extra_ldflags=["-lcublasLt"],
        verbose=False,
    )
