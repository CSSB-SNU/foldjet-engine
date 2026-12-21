// Self-attention of ONE query per row of the ESM-IF1 decoder step, in one launch per layer:
//   writes this position's key and value into the cache (slot ``*position``), then
//   o = softmax(q . K[0..position]^T) V[0..position]  for every (row, head)
// Scores, softmax and the weighted sum are fp32 (q is already multiplied by head_dim ** -0.5); the output is rounded to the activation dtype.
// One block of 8 warps per (row, head): a warp reads a cache slot as one 128-byte line (a lane two of the 64 dims), the scores of a block are
// reduced in a fixed order, so a call is bitwise reproducible. Replaces index_copy x2, the batched q.K^T GEMM, masked_fill, softmax, the cast
// and the P.V GEMM of the unfused step, and reads only the slots up to the position.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kHeadDim = 64, kWarps = 8, kThreads = kWarps * 32, kIlp = 4;

__device__ __forceinline__ float2 load2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 load2(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }
__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__global__ void __launch_bounds__(kThreads)
decode_attn_k(const T* __restrict__ qkv, T* kc, T* vc, const long* __restrict__ position, T* __restrict__ out, int heads, int cache_len, int limit) {
  extern __shared__ float smem[];  // scores [limit], then q [64], partial outputs [kWarps * 64], reductions [kWarps]
  float* score = smem;
  float* qs = smem + limit;
  float* part = qs + kHeadDim;
  float* red = part + kWarps * kHeadDim;
  const int n = blockIdx.x / heads, h = blockIdx.x % heads, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int dim = heads * kHeadDim;
  const T* row = qkv + (long)n * 3 * dim;
  const long base = ((long)n * heads + h) * cache_len * kHeadDim;
  long pos = *position;
  if (pos >= limit) pos = limit - 1;  // callers guarantee position < limit; clamp so a bad value cannot write out of bounds
  if (tid < kHeadDim) {
    qs[tid] = to_f(row[h * kHeadDim + tid]);
    kc[base + pos * kHeadDim + tid] = row[dim + h * kHeadDim + tid];
    vc[base + pos * kHeadDim + tid] = row[2 * dim + h * kHeadDim + tid];
  }
  __syncthreads();
  const int count = (int)pos + 1;
  const float qa = qs[2 * lane], qb = qs[2 * lane + 1];
  // scores: warp w takes the slots w, w + 8, ...; four loads in flight
  float lmax = -INFINITY;
  for (int jb = w; jb < count; jb += kWarps * kIlp) {
    float2 kv[kIlp];
#pragma unroll
    for (int u = 0; u < kIlp; ++u) {
      const int j = jb + u * kWarps;
      kv[u] = j < count ? load2(kc + base + (long)j * kHeadDim + 2 * lane) : make_float2(0.f, 0.f);
    }
    float s[kIlp];
#pragma unroll
    for (int u = 0; u < kIlp; ++u) s[u] = fmaf(qa, kv[u].x, qb * kv[u].y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
      for (int u = 0; u < kIlp; ++u) s[u] += __shfl_xor_sync(0xffffffffu, s[u], o);
    }
#pragma unroll
    for (int u = 0; u < kIlp; ++u) {
      const int j = jb + u * kWarps;
      if (j < count) {
        if (lane == 0) score[j] = s[u];
        lmax = fmaxf(lmax, s[u]);
      }
    }
  }
  if (lane == 0) red[w] = lmax;
  __syncthreads();
  float m = red[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) m = fmaxf(m, red[i]);
  __syncthreads();
  float lsum = 0.f;
  for (int j = tid; j < count; j += kThreads) {
    const float e = __expf(score[j] - m);
    score[j] = e;
    lsum += e;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (lane == 0) red[w] = lsum;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) total += red[i];
  const float inv = 1.f / total;
  // weighted sum: warp w takes the slots w, w + 8, ...; a lane two dims
  float a0 = 0.f, a1 = 0.f;
  for (int jb = w; jb < count; jb += kWarps * kIlp) {
    float2 vv[kIlp];
#pragma unroll
    for (int u = 0; u < kIlp; ++u) {
      const int j = jb + u * kWarps;
      vv[u] = j < count ? load2(vc + base + (long)j * kHeadDim + 2 * lane) : make_float2(0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < kIlp; ++u) {
      const int j = jb + u * kWarps;
      const float p = j < count ? score[j] : 0.f;
      a0 = fmaf(p, vv[u].x, a0);
      a1 = fmaf(p, vv[u].y, a1);
    }
  }
  part[w * kHeadDim + 2 * lane] = a0;
  part[w * kHeadDim + 2 * lane + 1] = a1;
  __syncthreads();
  if (tid < kHeadDim) {
    float o = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) o += part[i * kHeadDim + tid];
    out[(long)n * dim + h * kHeadDim + tid] = from_f<T>(o * inv);
  }
}

}  // namespace

// qkv [N, 3 * H * 64] (q pre-scaled), kc / vc [N, H, cache_len, 64] contiguous, position: int64 scalar on the device, limit <= cache_len.
at::Tensor decode_attention(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor position, int64_t limit) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && kc.is_contiguous() && vc.is_contiguous(), "contiguous CUDA tensors");
  TORCH_CHECK(qkv.scalar_type() == kc.scalar_type() && qkv.scalar_type() == vc.scalar_type(), "qkv and the caches share a dtype");
  TORCH_CHECK(position.scalar_type() == at::kLong && position.numel() == 1, "position: int64 scalar");
  TORCH_CHECK(kc.dim() == 4 && kc.size(3) == kHeadDim && limit >= 1 && limit <= kc.size(2), "cache [N, H, L, 64], 1 <= limit <= L");
  const int n = qkv.size(0), heads = kc.size(1), cache_len = kc.size(2);
  TORCH_CHECK(qkv.size(-1) == 3 * heads * kHeadDim && kc.size(0) == n, "qkv [N, 3 * H * 64]");
  const c10::cuda::CUDAGuard guard(qkv.device());
  at::Tensor out = at::empty({n, heads * kHeadDim}, qkv.options());
  const size_t smem = (limit + kHeadDim + kWarps * kHeadDim + kWarps) * sizeof(float);
  TORCH_CHECK(smem <= 48 * 1024, "limit too large for the static shared-memory budget");
  auto stream = at::cuda::getCurrentCUDAStream();
  if (qkv.scalar_type() == at::kFloat) {
    decode_attn_k<float><<<n * heads, kThreads, smem, stream>>>(qkv.data_ptr<float>(), kc.data_ptr<float>(), vc.data_ptr<float>(), position.data_ptr<int64_t>(),
                                                               out.data_ptr<float>(), heads, cache_len, (int)limit);
  } else {
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16, "fp32 or bf16");
    using B = __nv_bfloat16;
    decode_attn_k<B><<<n * heads, kThreads, smem, stream>>>(reinterpret_cast<const B*>(qkv.data_ptr()), reinterpret_cast<B*>(kc.data_ptr()),
                                                          reinterpret_cast<B*>(vc.data_ptr()), position.data_ptr<int64_t>(), reinterpret_cast<B*>(out.data_ptr()),
                                                          heads, cache_len, (int)limit);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_attention", &decode_attention, "cache write + one-query attention over the cache", py::arg("qkv"), py::arg("kc"), py::arg("vc"),
        py::arg("position"), py::arg("limit"));
}
