// Bias-only token DiT, H100: the bias gradient's row pass (dbias_rows, bias_only_dit_hoist_rows.cu) for L = 128 KC + 64, the odd
// multiples of 64. A separate extension so that the shared hoist row kernels (also built for B200) keep their sources, and keys.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <float.h>

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// The same pass for L = 128 KC + 64 (the odd multiples of 64): KC whole chunks as above and a last HALF chunk of 64 keys that lanes 0..15
// hold (4 keys each); the other 16 lanes carry zero weight (logits at -FLT_MAX, dP 0: exp = 0, they add nothing to a sum and store nothing).
template <int KC>
__global__ void __launch_bounds__(128) dbias_rows_half_kernel(const float* __restrict__ LG, const float* __restrict__ DP, float* __restrict__ OUT,
    const bool* __restrict__ MASK, long rows, int L, bool pin) {
  const int lane = threadIdx.x % 32;
  const long row = (long)blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows) return;
  const float NEG = -3.4028234663852886e38f;
  constexpr int NK = KC + 1;
  const bool on_half = lane < 16;
  float4 l[NK], d[NK];
#pragma unroll
  for (int k = 0; k < KC; ++k) {
    l[k] = *reinterpret_cast<const float4*>(LG + row * L + k * 128 + lane * 4);
    d[k] = *reinterpret_cast<const float4*>(DP + row * L + k * 128 + lane * 4);
  }
  l[KC] = make_float4(pin ? 0.f : NEG, pin ? 0.f : NEG, pin ? 0.f : NEG, pin ? 0.f : NEG);
  d[KC] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (on_half) {
    l[KC] = *reinterpret_cast<const float4*>(LG + row * L + KC * 128 + lane * 4);
    d[KC] = *reinterpret_cast<const float4*>(DP + row * L + KC * 128 + lane * 4);
  }
  if (!pin) {
    float m = NEG;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
      if (MASK && (k < KC || on_half)) {
        const int j = k * 128 + lane * 4;
        l[k].x = MASK[j] ? l[k].x : NEG; l[k].y = MASK[j + 1] ? l[k].y : NEG; l[k].z = MASK[j + 2] ? l[k].z : NEG; l[k].w = MASK[j + 3] ? l[k].w : NEG;
      }
      m = fmaxf(m, fmaxf(fmaxf(l[k].x, l[k].y), fmaxf(l[k].z, l[k].w)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float z = 0.f;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
      l[k].x = expf(l[k].x - m); l[k].y = expf(l[k].y - m); l[k].z = expf(l[k].z - m); l[k].w = expf(l[k].w - m);   // e_j
      if (k == KC && !on_half) l[k] = make_float4(0.f, 0.f, 0.f, 0.f);   // (a fully masked row: the idle lanes must not count as keys)
      z += l[k].x + l[k].y + l[k].z + l[k].w;
    }
    z = warp_sum(z);
#pragma unroll
    for (int k = 0; k < NK; ++k) { l[k].x /= z; l[k].y /= z; l[k].z /= z; l[k].w /= z; }                          // P
  }
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < NK; ++k) s += l[k].x * d[k].x + l[k].y * d[k].y + l[k].z * d[k].z + l[k].w * d[k].w;
  s = warp_sum(s);                                                                                                   // D = sum_j P dP
#pragma unroll
  for (int k = 0; k < KC; ++k)
    *reinterpret_cast<float4*>(OUT + row * L + k * 128 + lane * 4) =
        make_float4(l[k].x * (d[k].x - s), l[k].y * (d[k].y - s), l[k].z * (d[k].z - s), l[k].w * (d[k].w - s));
  if (on_half)
    *reinterpret_cast<float4*>(OUT + row * L + KC * 128 + lane * 4) =
        make_float4(l[KC].x * (d[KC].x - s), l[KC].y * (d[KC].y - s), l[KC].z * (d[KC].z - s), l[KC].w * (d[KC].w - s));
}

// lg, dp, out fp32 [H L, L] (L = 128 KC + 64, at most 960), mask bool [L] or empty; see dbias_rows
void dbias_rows_half(at::Tensor lg, at::Tensor dp, at::Tensor out, at::Tensor mask, bool pin) {
  const int64_t L = lg.dim() == 2 ? lg.size(1) : 0, rows_ = lg.size(0);
  TORCH_CHECK(L % 128 == 64 && L >= 64 && L <= 960 && lg.size(0) % L == 0, "dbias_rows_half: L = 128 KC + 64, at most 960");
  TORCH_CHECK(lg.is_cuda() && dp.is_cuda() && lg.is_contiguous() && dp.is_contiguous() && lg.scalar_type() == at::kFloat && dp.scalar_type() == at::kFloat &&
              dp.sizes() == lg.sizes() && out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kFloat && out.sizes() == lg.sizes() &&
              reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(lg.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(dp.data_ptr()) % 16 == 0,
              "dbias_rows_half: logits, dP fp32 [H L, L]");
  const bool has_mask = mask.numel() != 0;
  TORCH_CHECK(!has_mask || (mask.is_cuda() && mask.is_contiguous() && mask.scalar_type() == at::kBool && mask.numel() == L), "dbias_rows_half: mask bool [L]");
  const at::cuda::CUDAGuard g(lg.device());
  const unsigned blocks = (unsigned)((rows_ + 3) / 4);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool* mp = has_mask ? mask.data_ptr<bool>() : nullptr;
#define DBH(K) case K: dbias_rows_half_kernel<K><<<blocks, 128, 0, st>>>(lg.data_ptr<float>(), dp.data_ptr<float>(), out.data_ptr<float>(), mp, rows_, (int)L, pin); break
  switch (L / 128) { DBH(0); DBH(1); DBH(2); DBH(3); DBH(4); DBH(5); DBH(6); DBH(7); default: TORCH_CHECK(false, "dbias_rows_half: L"); }
#undef DBH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("dbias_rows_half_cuda", &dbias_rows_half); }
