// Torch bindings of the D = 256 backward of a Transition with FROZEN weights (no parameter requires grad): the gate stage without the
// SwiGLU intermediate h (gate_noh.cu: nothing reads h when no dWs is formed) and the d_xn + LayerNorm backward without dgamma / dbeta
// (dxln_frozen.cu). Outputs bit-identical to bind.cu's ``gate`` -> ``dxln_partials`` (dab, dx); a separate extension, so the existing D = 256
// build is untouched. WIDE_D = 256, WIDE_N 2 or 4, WIDE_SMS = the device's SM count.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <map>
#include <mutex>
#include <stdexcept>

void wide_gate_noh_launch(const CUtensorMap&, const CUtensorMap&, const CUtensorMap&, const CUtensorMap&, const CUtensorMap&,
                          const CUtensorMap&, int, int, int, int, cudaStream_t);
void wide_dxln_frozen_launch(const CUtensorMap&, const CUtensorMap&, const CUtensorMap&, const CUtensorMap&, const __nv_bfloat16*, const __nv_bfloat16*,
                             __nv_bfloat16*, const float*, const float*, const float*, int, int, cudaStream_t);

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

// 2-D bf16 row-major [outer][inner] descriptor (cached on pointer, dims, stride, box, swizzle: bind.cu's ``tile_map``)
const CUtensorMap& tile_map(const torch::Tensor& t, uint32_t inner, uint32_t outer, uint64_t row_stride_elems,
                            uint32_t box_inner, uint32_t box_outer, int swizzle = 128) {
  using Key = std::array<uint64_t, 7>;
  static std::map<Key, CUtensorMap> cache;
  static std::mutex lock;
  const Key key{reinterpret_cast<uint64_t>(t.data_ptr()), inner, outer, row_stride_elems, box_inner, box_outer, (uint64_t)swizzle};
  std::lock_guard<std::mutex> guard(lock);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  CUtensorMap map{};
  const cuuint64_t dims[2] = {inner, outer};
  const cuuint64_t strides[1] = {row_stride_elems * 2};
  const cuuint32_t box[2] = {box_inner, box_outer};
  const cuuint32_t elem[2] = {1, 1};
  const CUtensorMapSwizzle sw = swizzle == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  if (cudaSetDevice(t.get_device()) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed before cuTensorMapEncodeTiled");
  CUresult r = encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, elem,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: result=", int(r), " inner=", inner, " outer=", outer, " stride=", row_stride_elems,
              " box=", box_inner, "x", box_outer, " swizzle=", swizzle, " pointer_mod_128=", reinterpret_cast<uintptr_t>(t.data_ptr()) % 128);
  return cache.emplace(key, map).first->second;
}
const CUtensorMap& rm(const torch::Tensor& t, uint32_t box_inner, uint32_t box_outer, int swizzle = 128) {
  return tile_map(t, t.size(1), t.size(0), t.size(1), box_inner, box_outer, swizzle);
}
void expect(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("transition wide sm90a frozen: ") + what);
}
void bf16_2d(const torch::Tensor& t, int64_t rows, int64_t cols, const char* what) {
  expect(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kBFloat16 && t.dim() == 2 && t.size(0) == rows && t.size(1) == cols, what);
}
void f32_1d(const torch::Tensor& t, int64_t n, const char* what) {
  expect(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kFloat32 && t.numel() == n, what);
}
__nv_bfloat16* bp(const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); }
float* fp(const torch::Tensor& t) { return t.data_ptr<float>(); }
constexpr int64_t D = WIDE_D, H = WIDE_N * WIDE_D, ROWS = 128;
constexpr int GK = 32, GSW = 64;   // gate.cu's K slab (TBK 32, 64 B swizzle)

}  // namespace

// Gate stage without h: xn, dy [M,D]; w1p = [Wa;Wb] packed in 128-row blocks [2H,D]; wst = ws^T [H,D]. Returns dab [M,2H] (dA | dB).
torch::Tensor gate_noh(torch::Tensor xn, torch::Tensor dy, torch::Tensor w1p, torch::Tensor wst) {
  const int64_t M = xn.size(0);
  bf16_2d(xn, M, D, "xn"); bf16_2d(dy, M, D, "dy must be contiguous bf16 [M, D]");
  bf16_2d(w1p, 2 * H, D, "w1p must be [2H, D]"); bf16_2d(wst, H, D, "wst must be ws^T [H, D]");
  expect(M % ROWS == 0, "row count must be a whole number of 128-row tiles");
  auto h = torch::empty({ROWS, 64}, xn.options());   // placeholder: never written
  auto dab = torch::empty({M, 2 * H}, xn.options());
  wide_gate_noh_launch(rm(xn, GK, 64, GSW), rm(dy, GK, 64, GSW), rm(w1p, GK, 128, GSW), rm(wst, GK, 128, GSW), rm(h, 64, 64), rm(dab, 64, 64),
                       (int)M, (int)D, (int)H, WIDE_SMS, at::cuda::getCurrentCUDAStream());
  return dab;
}

// d_xn + LayerNorm backward + residual, no affine gradients: dab [M,2H]; wabt = [Wa;Wb]^T [D,2H]. Returns dx.
torch::Tensor dxln(torch::Tensor dab, torch::Tensor wabt, torch::Tensor x, torch::Tensor dy, torch::Tensor gamma, torch::Tensor rstd, torch::Tensor c1) {
  const int64_t M = x.size(0);
  bf16_2d(dab, M, 2 * H, "dab"); bf16_2d(wabt, D, 2 * H, "wabt must be [D, 2H]"); bf16_2d(x, M, D, "x"); bf16_2d(dy, M, D, "dy");
  f32_1d(gamma, D, "gamma"); f32_1d(rstd, M, "rstd"); f32_1d(c1, M, "c1");
  auto dx = torch::empty_like(x);
  wide_dxln_frozen_launch(rm(dab, 64, 64), rm(wabt, 64, D / 2), rm(x, 64, 64), rm(dx, 64, 64), bp(x), bp(dy), bp(dx), fp(gamma), fp(rstd), fp(c1), (int)M,
                          WIDE_SMS, at::cuda::getCurrentCUDAStream());
  return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_noh", &gate_noh, "frozen backward gate stage: [dA|dB] without h");
  m.def("dxln", &dxln, "frozen backward tail: d_xn GEMM + LayerNorm backward + residual, dx only");
  m.attr("width") = WIDE_D;
}
