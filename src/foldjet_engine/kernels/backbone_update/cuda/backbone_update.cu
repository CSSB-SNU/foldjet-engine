// The frame update of a structure-module layer (modules/backbone_update.py), hand-written CUDA: ONE source, built per arch by
// kernels/backbone_update/cuda/__init__.py. Inference only (no backward).
//
//   params = s @ W^T + b                        s fp32 [B, N, Cs], W [6, Cs], b [6]   (the layer's ``bb_update`` Linear)
//   quats = params[:3], shift = params[3:]
//   q = (1, quats) / sqrt(|quats|^2 + 1)        the unit quaternion of the update, quat_to_rot(q) its rotation matrix
//   R' = R quat_to_rot(q),  t' = R shift + t     the frame composed with the update
//
// The statements it replaces are the 6-column Linear (an fp32 GEMM / GEMV launch) and ~25 element-wise launches of a few microseconds each in the
// captured graph (split, square / sum / sqrt, cat, divide, the nine-entry rotation matrix, einsum, matmul); here a warp takes a token: its 1.5 KB row of
// ``s`` is read once, the six dot products are warp-reduced, and lane 0 does the quaternion algebra.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxVec = 4;  // float4 of a row a lane holds weights for (Cs <= 512)

__global__ void __launch_bounds__(kThreads) fwd_kernel(const float4* __restrict__ s, const float4* __restrict__ w, const float* __restrict__ bias, const float* __restrict__ rots,
                                                       const float* __restrict__ trans, float* __restrict__ out_rots, float* __restrict__ out_trans, int64_t tokens, int cs4) {
  const int lane = threadIdx.x & 31;
  const int64_t gwarp = (int64_t)blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int64_t nwarps = (int64_t)gridDim.x * kWarps;
  float4 wr[6][kMaxVec];
#pragma unroll
  for (int k = 0; k < 6; ++k)
#pragma unroll
    for (int u = 0; u < kMaxVec; ++u) wr[k][u] = (lane + 32 * u < cs4) ? w[(int64_t)k * cs4 + lane + 32 * u] : make_float4(0.f, 0.f, 0.f, 0.f);
  float bz[6];
#pragma unroll
  for (int k = 0; k < 6; ++k) bz[k] = bias[k];
  for (int64_t t = gwarp; t < tokens; t += nwarps) {
    float4 sv[kMaxVec];
#pragma unroll
    for (int u = 0; u < kMaxVec; ++u) sv[u] = (lane + 32 * u < cs4) ? s[t * cs4 + lane + 32 * u] : make_float4(0.f, 0.f, 0.f, 0.f);
    float p[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      float a = 0.f;
#pragma unroll
      for (int u = 0; u < kMaxVec; ++u) a += sv[u].x * wr[k][u].x + sv[u].y * wr[k][u].y + sv[u].z * wr[k][u].z + sv[u].w * wr[k][u].w;
      p[k] = a;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int k = 0; k < 6; ++k) p[k] += __shfl_xor_sync(0xffffffffu, p[k], o);
    if (lane == 0) {
      const float qb = p[0] + bz[0], qc = p[1] + bz[1], qd = p[2] + bz[2];
      const float sx = p[3] + bz[3], sy = p[4] + bz[4], sz = p[5] + bz[5];
      const float denom = sqrtf(qb * qb + qc * qc + qd * qd + 1.f);
      const float a = 1.f / denom, b = qb / denom, c = qc / denom, d = qd / denom;
      const float u[9] = {a * a + b * b - c * c - d * d, 2.f * (b * c - a * d),         2.f * (b * d + a * c),
                          2.f * (b * c + a * d),         a * a - b * b + c * c - d * d, 2.f * (c * d - a * b),
                          2.f * (b * d - a * c),         2.f * (c * d + a * b),         a * a - b * b - c * c + d * d};
      const float* R = rots + t * 9;
      float* O = out_rots + t * 9;
#pragma unroll
      for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) O[i * 3 + j] = R[i * 3] * u[j] + R[i * 3 + 1] * u[3 + j] + R[i * 3 + 2] * u[6 + j];
      const float* T = trans + t * 3;
      float* OT = out_trans + t * 3;
#pragma unroll
      for (int i = 0; i < 3; ++i) OT[i] = R[i * 3] * sx + R[i * 3 + 1] * sy + R[i * 3 + 2] * sz + T[i];
    }
  }
}

void check(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat, "backbone_update: ", what, " must be a contiguous CUDA fp32 tensor");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "backbone_update: ", what, " must be 16-byte aligned");
}
}  // namespace

// s [B, N, Cs], w [6, Cs], bias [6], rots [B, N, 3, 3], trans [B, N, 3] -> {rots', trans'}
std::vector<torch::Tensor> forward(torch::Tensor s, torch::Tensor w, torch::Tensor bias, torch::Tensor rots, torch::Tensor trans) {
  check(s, "s");
  check(w, "w");
  check(bias, "bias");
  check(rots, "rots");
  check(trans, "trans");
  TORCH_CHECK(s.dim() == 3 && s.size(2) % 4 == 0 && s.size(2) <= 128 * kMaxVec, "backbone_update: s must be [B, N, Cs] with Cs a multiple of 4, at most ", 128 * kMaxVec);
  const int64_t B = s.size(0), N = s.size(1), Cs = s.size(2);
  TORCH_CHECK(w.dim() == 2 && w.size(0) == 6 && w.size(1) == Cs && bias.numel() == 6, "backbone_update: w must be [6, Cs] and bias [6]");
  TORCH_CHECK(rots.numel() == B * N * 9 && trans.numel() == B * N * 3, "backbone_update: rots [B, N, 3, 3] / trans [B, N, 3]");
  const c10::cuda::CUDAGuard guard(s.device());
  auto out_rots = torch::empty_like(rots);
  auto out_trans = torch::empty_like(trans);
  const int64_t tokens = B * N;
  const unsigned grid = (unsigned)std::min<int64_t>((tokens + kWarps - 1) / kWarps, 1056);
  fwd_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const float4*>(s.data_ptr<float>()), reinterpret_cast<const float4*>(w.data_ptr<float>()), bias.data_ptr<float>(),
                                                                       rots.data_ptr<float>(), trans.data_ptr<float>(), out_rots.data_ptr<float>(), out_trans.data_ptr<float>(), tokens, (int)(Cs / 4));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_rots, out_trans};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
