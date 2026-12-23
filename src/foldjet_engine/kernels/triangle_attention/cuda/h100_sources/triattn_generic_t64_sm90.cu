// Width-generic TriangleAttention glue at any pair length L that is a multiple of 64 (len64): the head-major bias kernel of
// triattn_generic_sm90.cu with blocks of 64 consecutive j of one (b, i) (the original: 128, which crosses the end of a row when
// L % 128 == 64).  Everything else of the generic path (the LayerNorm, the residual, the GEMMs) is per row / per element and takes any L.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace {
using bf16 = __nv_bfloat16;
constexpr int TILE = 64;
// sbias[b, h, i, j] = T(qkvb[(b, i, j), bias_col + h] / scale), -inf where mask[b, j] is false; T = bf16, or fp16 for the fp16 inference core
// (finite values clamped to its range).  A block = 64 consecutive j of one (b, i); the rows of sbias are `Sp` columns (L, or L rounded up to
// 128 with the columns past L set to -inf: the core's key tail).
template <typename T>
__global__ void __launch_bounds__(256) front_bias_k(const T* __restrict__ qkvb, const bool* __restrict__ mask, T* __restrict__ sbias,
                                                    long ld, int bias_col, int H, int L, int Sp, float inv_scale) {
  const long row0 = (long)blockIdx.x * TILE;                 // (b * L + i) * L + j0
  const long bi = row0 / L;
  const int j0 = (int)(row0 - bi * L), b = (int)(bi / L), i = (int)(bi - (long)b * L);
  for (int idx = threadIdx.x; idx < TILE * H; idx += 256) {
    const int h = idx / TILE, r = idx % TILE;
    const bool keep = mask == nullptr || mask[(long)b * L + j0 + r];
    const T in = qkvb[(row0 + r) * ld + bias_col + h];
    float f;
    if constexpr (std::is_same_v<T, __half>) f = __half2float(in); else f = __bfloat162float(in);
    const float val = keep ? f * inv_scale : -INFINITY;
    T* dst = sbias + (((long)b * H + h) * L + i) * (long)Sp;
    if constexpr (std::is_same_v<T, __half>) dst[j0 + r] = __float2half_rn(keep ? fmaxf(fminf(val, 6.0e4f), -6.0e4f) : val);
    else dst[j0 + r] = __float2bfloat16(val);
    if (j0 + r == L - 1)
      for (int p = L; p < Sp; ++p) {
        if constexpr (std::is_same_v<T, __half>) dst[p] = __float2half_rn(-INFINITY); else dst[p] = __float2bfloat16(-INFINITY);
      }
  }
}
}  // namespace

// qkvb [M, ld] (bf16 or fp16) -> sbias [B, H, L, Sp]; mask [B, L] bool or empty; L % 64 == 0; Sp = L, or L rounded up to 128 when `pad`
torch::Tensor front_bias_t64(torch::Tensor qkvb, torch::Tensor mask, int64_t B, int64_t L, int64_t H, int64_t bias_col, double scale, bool pad) {
  TORCH_CHECK(L > 0 && L % 64 == 0 && qkvb.is_cuda() && qkvb.dim() == 2 && qkvb.size(0) == B * L * L && qkvb.stride(1) == 1, "qkvb [B L L, ld], L % 64 == 0");
  const int64_t Sp = pad ? (L + 127) / 128 * 128 : L;
  auto sbias = torch::empty({B, H, L, Sp}, qkvb.options());
  torch::Tensor mk;
  const bool* mp = nullptr;
  if (mask.numel() > 0) { mk = mask.to(torch::kBool).contiguous(); TORCH_CHECK(mk.numel() == B * L, "mask [B, L]"); mp = mk.data_ptr<bool>(); }
  const unsigned grid = (unsigned)(B * L * L / TILE);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (qkvb.scalar_type() == torch::kHalf)
    front_bias_k<__half><<<grid, 256, 0, stream>>>(reinterpret_cast<const __half*>(qkvb.data_ptr()), mp, reinterpret_cast<__half*>(sbias.data_ptr()), qkvb.stride(0),
                                                   (int)bias_col, (int)H, (int)L, (int)Sp, (float)(1.0 / scale));
  else
    front_bias_k<bf16><<<grid, 256, 0, stream>>>(reinterpret_cast<const bf16*>(qkvb.data_ptr()), mp, reinterpret_cast<bf16*>(sbias.data_ptr()), qkvb.stride(0),
                                                 (int)bias_col, (int)H, (int)L, (int)Sp, (float)(1.0 / scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return sbias;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("front_bias", &front_bias_t64, "head-major scaled / masked bias of the width-generic path, any L % 64 == 0 (pad: rows of Sp columns, -inf past L)", py::arg("qkvb"),
        py::arg("mask"), py::arg("B"), py::arg("L"), py::arg("H"), py::arg("bias_col"), py::arg("scale"), py::arg("pad") = false);
}
