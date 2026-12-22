// The attention core of AlphaFold 2's MSA COLUMN attention over a SHALLOW MSA (S = 1..4 rows: a design run has 2), forward and backward.
//   q, k, v  [N, S, H, 32] bf16 (N = batch x residues: one independent attention per column, q already scaled by 1/sqrt(32) and rounded to bf16)
//   kb       [N, S] fp32 additive key bias (1e9 (mask - 1)) or empty
//   fwd:  o[n, s, h, :] = sum_t softmax_t(q[n, s, h, :] . k[n, t, h, :] + kb[n, t]) v[n, t, h, :]            (fp32 statistics, bf16 out)
//   bwd:  dq, dk, dv from do (recomputes the probabilities: nothing is saved)
// One warp per (column, head): lane = channel (D = 32 is the warp), every S x S dot product is one 5-step butterfly. The module's own
// statements for this core are about two dozen tiny launches forward and as many backward (scale, einsum, mask add, softmax, einsum, casts
// and their gradients); this is one launch each.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {
constexpr int D = 32, H = 8, WARPS = 8;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <int S>
__device__ __forceinline__ void probs(const float (&q)[S], const float (&k)[S], const float* kb, float (&p)[S][S]) {
#pragma unroll
  for (int s = 0; s < S; ++s) {
    float l[S], m = -INFINITY;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      l[t] = warp_sum(q[s] * k[t]) + (kb ? kb[t] : 0.f);
      m = fmaxf(m, l[t]);
    }
    float z = 0.f;
#pragma unroll
    for (int t = 0; t < S; ++t) { l[t] = expf(l[t] - m); z += l[t]; }
    const float r = 1.f / z;
#pragma unroll
    for (int t = 0; t < S; ++t) p[s][t] = l[t] * r;
  }
}

template <int S>
__global__ void __launch_bounds__(WARPS * 32) col_fwd_k(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                                        const __nv_bfloat16* __restrict__ v, const float* __restrict__ kb,
                                                        __nv_bfloat16* __restrict__ o, long nh) {
  const long w = (long)blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (w >= nh) return;
  const int lane = threadIdx.x & 31, h = (int)(w % H);
  const long n = w / H;
  const long base = n * S * H * D + (long)h * D + lane;   // + s * H * D
  float qv[S], kv[S], vv[S];
#pragma unroll
  for (int s = 0; s < S; ++s) { qv[s] = ld(q + base + s * H * D); kv[s] = ld(k + base + s * H * D); vv[s] = ld(v + base + s * H * D); }
  float p[S][S];
  probs<S>(qv, kv, kb ? kb + n * S : nullptr, p);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < S; ++t) a += p[s][t] * vv[t];
    o[base + s * H * D] = __float2bfloat16_rn(a);
  }
}

template <int S>
__global__ void __launch_bounds__(WARPS * 32) col_bwd_k(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                                        const __nv_bfloat16* __restrict__ v, const float* __restrict__ kb,
                                                        const __nv_bfloat16* __restrict__ go, __nv_bfloat16* __restrict__ dq,
                                                        __nv_bfloat16* __restrict__ dk, __nv_bfloat16* __restrict__ dv, long nh) {
  const long w = (long)blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (w >= nh) return;
  const int lane = threadIdx.x & 31, h = (int)(w % H);
  const long n = w / H;
  const long base = n * S * H * D + (long)h * D + lane;
  float qv[S], kv[S], vv[S], dov[S];
#pragma unroll
  for (int s = 0; s < S; ++s) { qv[s] = ld(q + base + s * H * D); kv[s] = ld(k + base + s * H * D); vv[s] = ld(v + base + s * H * D); dov[s] = ld(go + base + s * H * D); }
  float p[S][S];
  probs<S>(qv, kv, kb ? kb + n * S : nullptr, p);
  float dvv[S], dqv[S], dkv[S];
#pragma unroll
  for (int t = 0; t < S; ++t) { dvv[t] = 0.f; dqv[t] = 0.f; dkv[t] = 0.f; }
#pragma unroll
  for (int s = 0; s < S; ++s) {
    float dp[S], dot = 0.f;
#pragma unroll
    for (int t = 0; t < S; ++t) {
      dvv[t] += p[s][t] * dov[s];
      dp[t] = warp_sum(dov[s] * vv[t]);
      dot += p[s][t] * dp[t];
    }
#pragma unroll
    for (int t = 0; t < S; ++t) {
      const float ds = p[s][t] * (dp[t] - dot);
      dqv[s] += ds * kv[t];
      dkv[t] += ds * qv[s];
    }
  }
#pragma unroll
  for (int s = 0; s < S; ++s) {
    dq[base + s * H * D] = __float2bfloat16_rn(dqv[s]);
    dk[base + s * H * D] = __float2bfloat16_rn(dkv[s]);
    dv[base + s * H * D] = __float2bfloat16_rn(dvv[s]);
  }
}

void check(const at::Tensor& t, const char* name, int64_t S) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 && t.dim() == 4 && t.size(1) == S && t.size(2) == H && t.size(3) == D,
              name, ": bf16 contiguous [N, S, 8, 32]");
}
const float* kbp(const at::Tensor& kb, int64_t n, int64_t S) {
  if (kb.numel() == 0) return nullptr;
  TORCH_CHECK(kb.is_cuda() && kb.is_contiguous() && kb.scalar_type() == at::kFloat && kb.numel() == n * S, "key bias must be fp32 [N, S]");
  return kb.data_ptr<float>();
}
}  // namespace

at::Tensor col_small_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& kb) {
  const int64_t S = q.size(1), n = q.size(0);
  TORCH_CHECK(S >= 1 && S <= 4, "col_small_fwd: 1..4 rows");
  check(q, "q", S); check(k, "k", S); check(v, "v", S);
  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor o = at::empty_like(q);
  const long nh = n * H;
  const int grid = (int)((nh + WARPS - 1) / WARPS);
  auto st = at::cuda::getCurrentCUDAStream();
  auto a = std::make_tuple((const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)k.data_ptr(), (const __nv_bfloat16*)v.data_ptr(), kbp(kb, n, S), (__nv_bfloat16*)o.data_ptr(), nh);
#define LAUNCH(SS) case SS: std::apply([&](auto... x) { col_fwd_k<SS><<<grid, WARPS * 32, 0, st>>>(x...); }, a); break;
  switch (S) { LAUNCH(1) LAUNCH(2) LAUNCH(3) LAUNCH(4) }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}

std::vector<at::Tensor> col_small_bwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& kb, const at::Tensor& go) {
  const int64_t S = q.size(1), n = q.size(0);
  TORCH_CHECK(S >= 1 && S <= 4, "col_small_bwd: 1..4 rows");
  check(q, "q", S); check(k, "k", S); check(v, "v", S); check(go, "do", S);
  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor dq = at::empty_like(q), dk = at::empty_like(q), dv = at::empty_like(q);
  const long nh = n * H;
  const int grid = (int)((nh + WARPS - 1) / WARPS);
  auto st = at::cuda::getCurrentCUDAStream();
  auto a = std::make_tuple((const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)k.data_ptr(), (const __nv_bfloat16*)v.data_ptr(), kbp(kb, n, S),
                           (const __nv_bfloat16*)go.data_ptr(), (__nv_bfloat16*)dq.data_ptr(), (__nv_bfloat16*)dk.data_ptr(), (__nv_bfloat16*)dv.data_ptr(), nh);
#define LAUNCH(SS) case SS: std::apply([&](auto... x) { col_bwd_k<SS><<<grid, WARPS * 32, 0, st>>>(x...); }, a); break;
  switch (S) { LAUNCH(1) LAUNCH(2) LAUNCH(3) LAUNCH(4) }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq, dk, dv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("col_small_fwd", &col_small_fwd);
  m.def("col_small_bwd", &col_small_bwd);
}
