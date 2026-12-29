// The fp32 residual stream's add (modules/stream.py), hand-written CUDA: ONE source, built per arch by kernels/stream_add/cuda/__init__.py.
//
//   forward   new  = chain + keep * update    chain fp32, update bf16 (the op's update, rounded once from its fp32 accumulator),
//                                             keep an optional per-row {0,1} mask (AlphaFold's masked pair transition), the sum in fp32;
//             cast = bf16(new)                the NEXT operation's input, produced in the same pass (no separate cast pass)
//   backward  G    = g_new + g_cast           the gradient of the chain (fp32); g_cast is the cast output's gradient (bf16, may be absent)
//             gupd = bf16(keep * G)           the gradient of the update
//
// A pure streaming pass over [R, C] (C a multiple of 8): 8 elements a thread (two 16-byte fp32 vectors, one 16-byte bf16 vector).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace {
constexpr int kThreads = 256;

__device__ __forceinline__ void unpack(uint4 v, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __bfloat1622float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 pack(const float* f) {
  uint4 v;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return v;
}

template <bool kMask, bool kCast>
__global__ void fwd_kernel(const float4* __restrict__ chain, const uint4* __restrict__ upd, const uint8_t* __restrict__ keep,
                           float4* __restrict__ out, uint4* __restrict__ cast, int64_t n8, int vec_per_row) {
  int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x;
  if (i >= n8) return;
  float u[8], c[8];
  unpack(upd[i], u);
  float4 a = chain[2 * i], b = chain[2 * i + 1];
  c[0] = a.x; c[1] = a.y; c[2] = a.z; c[3] = a.w; c[4] = b.x; c[5] = b.y; c[6] = b.z; c[7] = b.w;
  float k = 1.f;
  if (kMask) k = keep[i / vec_per_row] ? 1.f : 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) c[j] = kMask ? (k != 0.f ? c[j] + u[j] : c[j]) : c[j] + u[j];
  out[2 * i] = make_float4(c[0], c[1], c[2], c[3]);
  out[2 * i + 1] = make_float4(c[4], c[5], c[6], c[7]);
  if (kCast) cast[i] = pack(c);
}

template <bool kMask, bool kHasCast>
__global__ void bwd_kernel(const float4* __restrict__ gnew, const uint4* __restrict__ gcast, const uint8_t* __restrict__ keep,
                           float4* __restrict__ gchain, uint4* __restrict__ gupd, int64_t n8, int vec_per_row) {
  int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x;
  if (i >= n8) return;
  float g[8], t[8];
  float4 a = gnew[2 * i], b = gnew[2 * i + 1];
  g[0] = a.x; g[1] = a.y; g[2] = a.z; g[3] = a.w; g[4] = b.x; g[5] = b.y; g[6] = b.z; g[7] = b.w;
  if (kHasCast) {
    unpack(gcast[i], t);
#pragma unroll
    for (int j = 0; j < 8; ++j) g[j] += t[j];
  }
  gchain[2 * i] = make_float4(g[0], g[1], g[2], g[3]);
  gchain[2 * i + 1] = make_float4(g[4], g[5], g[6], g[7]);
  if (kMask) {
    float k = keep[i / vec_per_row] ? 1.f : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) g[j] *= k;
  }
  gupd[i] = pack(g);
}

void check(const torch::Tensor& t, at::ScalarType dt, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt, "stream_add: ", what, " must be contiguous CUDA ", dt);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "stream_add: ", what, " must be 16-byte aligned");
}
}  // namespace

// chain fp32 [R, C], upd bf16 [R, C], keep uint8 [R] (or an empty tensor) -> {new fp32, cast bf16 (empty when !want_cast)}
std::vector<torch::Tensor> forward(torch::Tensor chain, torch::Tensor upd, torch::Tensor keep, bool want_cast) {
  check(chain, at::kFloat, "chain");
  check(upd, at::kBFloat16, "update");
  TORCH_CHECK(chain.sizes() == upd.sizes() && chain.dim() >= 1 && chain.size(-1) % 8 == 0, "stream_add: shape");
  const c10::cuda::CUDAGuard guard(chain.device());
  bool mask = keep.numel() > 0;
  int64_t C = chain.size(-1), N = chain.numel();
  if (mask) TORCH_CHECK(keep.scalar_type() == at::kByte && keep.numel() * C == N, "stream_add: keep must be uint8 [rows]");
  auto out = torch::empty_like(chain);
  auto cast = want_cast ? torch::empty_like(upd) : torch::empty({0}, upd.options());
  int64_t n8 = N / 8;
  int vpr = (int)(C / 8);
  dim3 grid((unsigned)((n8 + kThreads - 1) / kThreads));
  auto st = at::cuda::getCurrentCUDAStream();
  auto* cp = reinterpret_cast<const float4*>(chain.data_ptr<float>());
  auto* up = reinterpret_cast<const uint4*>(upd.data_ptr());
  auto* kp = mask ? keep.data_ptr<uint8_t>() : nullptr;
  auto* op = reinterpret_cast<float4*>(out.data_ptr<float>());
  auto* sp = want_cast ? reinterpret_cast<uint4*>(cast.data_ptr()) : nullptr;
#define LAUNCH(M, C_) fwd_kernel<M, C_><<<grid, kThreads, 0, st>>>(cp, up, kp, op, sp, n8, vpr)
  if (mask) { if (want_cast) LAUNCH(true, true); else LAUNCH(true, false); }
  else { if (want_cast) LAUNCH(false, true); else LAUNCH(false, false); }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, cast};
}

// gnew fp32 [R, C], gcast bf16 [R, C] (or empty), keep uint8 [R] (or empty) -> {gchain fp32, gupd bf16}
std::vector<torch::Tensor> backward(torch::Tensor gnew, torch::Tensor gcast, torch::Tensor keep) {
  check(gnew, at::kFloat, "g_new");
  TORCH_CHECK(gnew.size(-1) % 8 == 0, "stream_add: shape");
  const c10::cuda::CUDAGuard guard(gnew.device());
  bool has = gcast.numel() > 0, mask = keep.numel() > 0;
  if (has) { check(gcast, at::kBFloat16, "g_cast"); TORCH_CHECK(gcast.sizes() == gnew.sizes(), "stream_add: shape"); }
  int64_t C = gnew.size(-1), N = gnew.numel();
  if (mask) TORCH_CHECK(keep.scalar_type() == at::kByte && keep.numel() * C == N, "stream_add: keep must be uint8 [rows]");
  auto gchain = torch::empty_like(gnew);
  auto gupd = torch::empty(gnew.sizes(), gnew.options().dtype(at::kBFloat16));
  int64_t n8 = N / 8;
  int vpr = (int)(C / 8);
  dim3 grid((unsigned)((n8 + kThreads - 1) / kThreads));
  auto st = at::cuda::getCurrentCUDAStream();
  auto* gp = reinterpret_cast<const float4*>(gnew.data_ptr<float>());
  auto* cp = has ? reinterpret_cast<const uint4*>(gcast.data_ptr()) : nullptr;
  auto* kp = mask ? keep.data_ptr<uint8_t>() : nullptr;
  auto* ap = reinterpret_cast<float4*>(gchain.data_ptr<float>());
  auto* bp = reinterpret_cast<uint4*>(gupd.data_ptr());
#define LAUNCH(M, H) bwd_kernel<M, H><<<grid, kThreads, 0, st>>>(gp, cp, kp, ap, bp, n8, vpr)
  if (mask) { if (has) LAUNCH(true, true); else LAUNCH(true, false); }
  else { if (has) LAUNCH(false, true); else LAUNCH(false, false); }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gchain, gupd};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward);
  m.def("backward", &backward);
}
