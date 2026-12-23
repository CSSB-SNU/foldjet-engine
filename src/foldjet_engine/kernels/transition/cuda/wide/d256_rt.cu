// Torch binding of kernels/transition_fwd_d256_rt.cu: the D = 256 Transition forward on 96-row tiles (bf16, and fp32 on fp16 tensor
// cores), inference only. One extension per hidden multiple WIDE_N.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "kernels/transition_fwd_d256_rt.cu"
#include "launch_util.cuh"

#ifndef WIDE_N
#define WIDE_N 4
#endif

namespace {

using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    if (e != cudaSuccess || p == nullptr) throw std::runtime_error("cuTensorMapEncodeTiled unavailable: the driver predates TMA");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}

// 2-D row-major contiguous [rows][cols] bf16 / fp16 descriptor, 128-byte swizzle, box innermost-first; cached on (pointer, shape, box, type)
const CUtensorMap& tile_map(const torch::Tensor& t, uint32_t box_inner, uint32_t box_outer) {
  using Key = std::array<uint64_t, 6>;
  static std::map<Key, CUtensorMap> cache;
  static std::mutex lock;
  const bool half = t.scalar_type() == torch::kHalf;
  const uint64_t inner = (uint64_t)t.size(1), outer = (uint64_t)t.size(0);
  const Key key{reinterpret_cast<uint64_t>(t.data_ptr()), inner, outer, box_inner, box_outer, (uint64_t)half};
  std::lock_guard<std::mutex> guard(lock);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  CUtensorMap map{};
  const cuuint64_t dims[2] = {inner, outer};
  const cuuint64_t strides[1] = {inner * 2};
  const cuuint32_t box[2] = {box_inner, box_outer};
  const cuuint32_t elem[2] = {1, 1};
  if (cudaSetDevice(t.get_device()) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed before cuTensorMapEncodeTiled");
  CUresult r = encoder()(&map, half ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box,
                         elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: result=", int(r), " inner=", inner, " outer=", outer,
              " box=", box_inner, "x", box_outer);
  return cache.emplace(key, map).first->second;
}

void expect(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("transition d256 rt sm90a: ") + what);
}
void check_2d(const torch::Tensor& t, torch::ScalarType dt, int64_t rows, int64_t cols, const char* what) {
  expect(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.dim() == 2 && t.size(0) == rows && t.size(1) == cols, what);
}

constexpr int64_t D = 256, H = WIDE_N * 256;

template <bool F32>
void launch(const torch::Tensor& x, const torch::Tensor& gamma, const torch::Tensor& beta, const torch::Tensor& wa, const torch::Tensor& wb,
            const torch::Tensor& ws, const float* sc, const torch::Tensor& out, float eps, int sms) {
  using C = rt::Cfg;
  auto fn = rt::transition_fwd_rt<F32, WIDE_N>;
  static const bool ready = (wide_smem_optin(reinterpret_cast<const void*>(fn), C::SMEM, "d256 rt fwd"), true);
  (void)ready;
  const int tiles = (int)(x.size(0) / C::R), grid = tiles < sms ? tiles : sms;
  const auto& mx = F32 ? tile_map(wa, 64, 64) : tile_map(x, 64, C::R);      // fp32: x is read with ordinary loads (the map is unused)
  fn<<<grid, 384, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(mx, tile_map(wa, 64, 64), tile_map(wb, 64, 64), tile_map(ws, 64, 256),
      x.data_ptr(), out.data_ptr(), gamma.data_ptr<float>(), beta.data_ptr<float>(), sc, tiles, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// x [M, 256] bf16 or fp32, M a whole number of 96-row tiles; gamma / beta fp32 [256]; wa, wb [H, 256] and ws [256, H] (as stored) bf16, or
// fp16 forms with the device scales `sc` for fp32 x. Returns out.
torch::Tensor fwd(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, torch::Tensor wa, torch::Tensor wb, torch::Tensor ws,
                               torch::Tensor sc, double eps, int64_t sms) {
  const int64_t M = x.size(0);
  const bool f32 = x.scalar_type() == torch::kFloat32;
  expect(M > 0 && M % rt::Cfg::R == 0, "the row count must be a whole number of 96-row tiles");
  check_2d(x, f32 ? torch::kFloat32 : torch::kBFloat16, M, D, "x must be contiguous bf16 or fp32 [M, 256]");
  const auto wt = f32 ? torch::kHalf : torch::kBFloat16;
  check_2d(wa, wt, H, D, "wa must be [H, D]");
  check_2d(wb, wt, H, D, "wb must be [H, D]");
  check_2d(ws, wt, D, H, "ws must be [D, H]");
  expect(gamma.is_cuda() && gamma.is_contiguous() && gamma.scalar_type() == torch::kFloat32 && gamma.numel() == D, "gamma must be fp32 [D]");
  expect(beta.is_cuda() && beta.is_contiguous() && beta.scalar_type() == torch::kFloat32 && beta.numel() == D, "beta must be fp32 [D]");
  const float* scp = nullptr;
  if (f32) {
    expect(sc.is_cuda() && sc.is_contiguous() && sc.scalar_type() == torch::kFloat32 && sc.numel() == 4, "sc must be fp32 [4]");
    scp = sc.data_ptr<float>();
  }
  auto out = torch::empty_like(x);
  if (f32) launch<true>(x, gamma, beta, wa, wb, ws, scp, out, (float)eps, (int)sms);
  else launch<false>(x, gamma, beta, wa, wb, ws, scp, out, (float)eps, (int)sms);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &fwd, "D 256 Transition forward on 96-row tiles", py::arg("x"), py::arg("gamma"), py::arg("beta"),
        py::arg("wa"), py::arg("wb"), py::arg("ws"), py::arg("sc"), py::arg("eps"), py::arg("sms"));
  m.attr("n") = WIDE_N;
}
