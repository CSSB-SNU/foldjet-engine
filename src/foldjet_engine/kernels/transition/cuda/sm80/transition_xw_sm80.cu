// transition_xw_sm80.cu -- the LayerNorm row pass of the A100 (sm_80) wide Transition chain at the extra widths D 192 / 320 / 448
// (Mol-1: c_m 192, pair 320 / 448), whose 16-byte chunk count per row (24 / 40 / 56) is not a power of two.
//   ln_fwd_xw   x [M, D] bf16, gamma / beta fp32 [D] -> xn [M, D] bf16 = bf16((x - mean) rstd gamma + beta)
// One warp per row, lane l owns chunks l, l + 32 (8 channels each); the statistics are fp32 two-pass in registers (the arithmetic of
// tw_kernels_sm80.cuh's ln_fwd_kernel, whose lane-group layout needs a power-of-two chunk count). The dual GEMM + SwiGLU and the squeeze
// with the residual are the wide extension's (transition_wide_sm80.cu, any K a multiple of 32, N a multiple of the squeeze tile's BN).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>

#include "sm80_common.cuh"

namespace {
using a100::bf16hi;
using a100::bf16lo;
using a100::pack_bf16;

template <int D>
__global__ void __launch_bounds__(256) ln_fwd_xw_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma,
                                                       const float* __restrict__ beta, __nv_bfloat16* __restrict__ xn, int M, float eps) {
  constexpr int CH = D / 8, XPL = (CH + 31) / 32;
  static_assert(D % 8 == 0 && CH > 16, "D a multiple of 8, more than 16 chunks");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int row = blockIdx.x * 8 + warp; row < M; row += gridDim.x * 8) {
    float v[XPL][8];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
      uint4 u = make_uint4(0u, 0u, 0u, 0u);
      if (c < CH) u = *reinterpret_cast<const uint4*>(x + (size_t)row * D + c * 8);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) { v[i][2 * e] = bf16lo(w[e]); v[i][2 * e + 1] = bf16hi(w[e]); s += v[i][2 * e] + v[i][2 * e + 1]; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / D);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
#pragma unroll
      for (int e = 0; e < 8; ++e) { v[i][e] -= mean; if (c < CH) q = fmaf(v[i][e], v[i][e], q); }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rstd = rsqrtf(q * (1.f / D) + eps);
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
      if (c < CH) {
        const float4 g0 = *reinterpret_cast<const float4*>(gamma + c * 8), g1 = *reinterpret_cast<const float4*>(gamma + c * 8 + 4);
        const float4 b0 = *reinterpret_cast<const float4*>(beta + c * 8), b1 = *reinterpret_cast<const float4*>(beta + c * 8 + 4);
        const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w}, bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
          o[e] = pack_bf16(fmaf(v[i][2 * e] * rstd, gg[2 * e], bb[2 * e]), fmaf(v[i][2 * e + 1] * rstd, gg[2 * e + 1], bb[2 * e + 1]));
        *reinterpret_cast<uint4*>(xn + (size_t)row * D + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }
}

int num_sms() {
  static int n = 0;
  if (n == 0) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, at::cuda::current_device());
  return n;
}
}  // namespace

torch::Tensor ln_fwd_xw(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16, "x: [M, D] bf16");
  TORCH_CHECK(gamma.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat && gamma.is_contiguous() && beta.is_contiguous(), "f32 affine");
  const int64_t M = x.size(0);
  const int D = (int)x.size(1);
  TORCH_CHECK(gamma.numel() == D && beta.numel() == D, "affine width");
  TORCH_CHECK(M <= INT32_MAX, "rows");
  auto xn = torch::empty_like(x);
  if (M == 0) return xn;
  const int blocks = (int)std::max<int64_t>(1, std::min<int64_t>((M + 7) / 8, 8 * (int64_t)num_sms()));
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(xn.data_ptr());
  switch (D) {
    case 192: ln_fwd_xw_kernel<192><<<blocks, 256, 0, st>>>(xp, gamma.data_ptr<float>(), beta.data_ptr<float>(), op, (int)M, (float)eps); break;
    case 320: ln_fwd_xw_kernel<320><<<blocks, 256, 0, st>>>(xp, gamma.data_ptr<float>(), beta.data_ptr<float>(), op, (int)M, (float)eps); break;
    case 448: ln_fwd_xw_kernel<448><<<blocks, 256, 0, st>>>(xp, gamma.data_ptr<float>(), beta.data_ptr<float>(), op, (int)M, (float)eps); break;
    default: TORCH_CHECK(false, "ln_fwd_xw: width ", D, " (192 / 320 / 448)");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return xn;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("ln_fwd_xw", &ln_fwd_xw); }
