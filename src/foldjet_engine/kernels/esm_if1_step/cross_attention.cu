// Cross-attention of the ESM-IF1 decoder step: the R sample rows of a backbone (one query per row and head) over the encoder's T keys / values, in one launch.
//   o[b, r, h] = softmax(q[b, r, h] . K[b, h, 0..T)^T * 64^-0.5, masked) V[b, h]
// Replaces the memory-efficient SDPA call of the step, which tiles the queries in blocks of 64 (R is 4 .. 256 here), converts the boolean key mask to an additive
// one with three extra launches (where / fill / clamp) in every layer of every step, and rounds the probabilities to the activation dtype before P.V.
// Scores, softmax and the weighted sum are fp32; the output is rounded to the activation dtype once.
// One block of 8 warps per (batch, head, 8 queries): the keys are spread over the threads (a thread takes the keys t, t + 256, ... as whole rows held in registers and
// scores them against the 8 queries from shared memory), the softmax of query i is warp i's (fixed order of lanes and shuffles), and warp i then sums P.V over the keys in
// order, a lane two dims. No atomics, no split-K: a call is bitwise reproducible (a bf16 decoder turns a run-dependent bit into other sequences).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kHeadDim = 64, kQueries = 8, kThreads = 256, kWarps = kThreads / 32;

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float2 load2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 load2(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }

// 8 consecutive values of a row as floats (one 16-byte load for bf16, two for fp32)
__device__ __forceinline__ void load8(const float* p, float* o) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void load8(const __nv_bfloat16* p, float* o) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    o[2 * i] = f.x;
    o[2 * i + 1] = f.y;
  }
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
cross_attn_k(const T* __restrict__ q, const T* __restrict__ K, const T* __restrict__ V, const bool* __restrict__ mask, T* __restrict__ out, int rows, int heads,
             int keys) {
  extern __shared__ float smem[];  // queries [kQueries * 64], scores [kQueries * keys], partial sums [kWarps * kQueries * 64], 1 / sum per query [kQueries]
  float* qs = smem;
  float* score = smem + kQueries * kHeadDim;
  float* part = score + kQueries * keys;
  float* inverse = part + kWarps * kQueries * kHeadDim;
  const int b = blockIdx.x / heads, h = blockIdx.x % heads, r0 = blockIdx.y * kQueries, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int nq = min(kQueries, rows - r0), dim = heads * kHeadDim;
  for (int i = tid; i < kQueries * kHeadDim; i += kThreads) {
    const int ql = i / kHeadDim, d = i % kHeadDim;
    qs[i] = ql < nq ? to_f(q[((long)b * rows + r0 + ql) * dim + h * kHeadDim + d]) * 0.125f : 0.f;  // head_dim ** -0.5, a power of two: exact
  }
  __syncthreads();
  const long base = ((long)b * heads + h) * keys * kHeadDim;
  const bool* keep = mask + (long)b * keys;
  // scores of the keys of this thread against every query of the block
  for (int j = tid; j < keys; j += kThreads) {
    if (!keep[j]) {
#pragma unroll
      for (int ql = 0; ql < kQueries; ++ql) score[ql * keys + j] = -INFINITY;
      continue;
    }
    float acc[kQueries];
#pragma unroll
    for (int ql = 0; ql < kQueries; ++ql) acc[ql] = 0.f;
    const T* row = K + base + (long)j * kHeadDim;
#pragma unroll
    for (int c = 0; c < kHeadDim / 8; ++c) {
      float kf[8];
      load8(row + 8 * c, kf);
#pragma unroll
      for (int ql = 0; ql < kQueries; ++ql) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[ql] = fmaf(qs[ql * kHeadDim + 8 * c + e], kf[e], acc[ql]);
      }
    }
#pragma unroll
    for (int ql = 0; ql < kQueries; ++ql) score[ql * keys + j] = acc[ql];
  }
  __syncthreads();
  // warp w: the softmax of query w, then its weighted sum of V
  if (w < nq) {
    float* s = score + w * keys;
    float m = -INFINITY;
    for (int j = lane; j < keys; j += 32) m = fmaxf(m, s[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (m == -INFINITY) m = 0.f;  // no key at all: zeros out, not NaN
    float sum = 0.f;
    for (int j = lane; j < keys; j += 32) {
      const float e = __expf(s[j] - m);
      s[j] = e;
      sum += e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) inverse[w] = sum > 0.f ? 1.f / sum : 0.f;
  }
  __syncthreads();
  // weighted sum: warp w takes the keys [w * chunk, (w + 1) * chunk) for all of the block's queries (a lane two dims, four rows of V in flight), the eight partial
  // sums of a query are added in warp order
  const int chunk = (keys + kWarps - 1) / kWarps, j0 = min(w * chunk, keys), j1 = min(j0 + chunk, keys);
  float a[kQueries][2];
#pragma unroll
  for (int ql = 0; ql < kQueries; ++ql) a[ql][0] = a[ql][1] = 0.f;
  const T* vb = V + base + 2 * lane;
  for (int j = j0; j < j1; j += 4) {
    float2 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = j + u < j1 ? load2(vb + (long)(j + u) * kHeadDim) : make_float2(0.f, 0.f);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (j + u < j1) {
#pragma unroll
        for (int ql = 0; ql < kQueries; ++ql) {
          const float p = score[ql * keys + j + u];  // the same slot for the whole warp: a broadcast
          a[ql][0] = fmaf(p, v[u].x, a[ql][0]);
          a[ql][1] = fmaf(p, v[u].y, a[ql][1]);
        }
      }
    }
  }
#pragma unroll
  for (int ql = 0; ql < kQueries; ++ql) *reinterpret_cast<float2*>(part + (w * kQueries + ql) * kHeadDim + 2 * lane) = make_float2(a[ql][0], a[ql][1]);
  __syncthreads();
  {
    const int ql = tid / 32, d = (tid % 32) * 2;  // 256 threads = 8 queries x 32 lanes x 2 dims
    if (ql < nq) {
      float o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) {
        const float2 pv = *reinterpret_cast<const float2*>(part + (i * kQueries + ql) * kHeadDim + d);
        o0 += pv.x;
        o1 += pv.y;
      }
      T* o = out + ((long)b * rows + r0 + ql) * dim + h * kHeadDim + d;
      o[0] = from_f<T>(o0 * inverse[ql]);
      o[1] = from_f<T>(o1 * inverse[ql]);
    }
  }
}

}  // namespace

// q [B * R, H * 64] (rows of one backbone together), k / v [B, H, T, 64], mask [B, T] bool (True = a real key); returns [B * R, H * 64].
at::Tensor cross_attention(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor mask, int64_t rows) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && mask.is_contiguous(), "contiguous CUDA tensors");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(), "q, k and v share a dtype");
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.dim() == 2, "mask: bool [B, T]");
  TORCH_CHECK(k.dim() == 4 && k.size(3) == kHeadDim && v.sizes() == k.sizes(), "k, v: [B, H, T, 64]");
  const int batch = k.size(0), heads = k.size(1), keys = k.size(2);
  TORCH_CHECK(q.dim() == 2 && q.size(0) == (int64_t)batch * rows && q.size(1) == heads * kHeadDim, "q: [B * R, H * 64]");
  TORCH_CHECK(mask.size(0) == batch && mask.size(1) == keys, "mask: [B, T]");
  const size_t smem = (size_t)(kQueries * kHeadDim + kQueries * keys + kWarps * kQueries * kHeadDim + kQueries) * sizeof(float);
  TORCH_CHECK(smem <= 48 * 1024, "too many keys for the static shared-memory budget");
  const c10::cuda::CUDAGuard guard(q.device());
  at::Tensor out = at::empty_like(q);
  const dim3 grid(batch * heads, (rows + kQueries - 1) / kQueries);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (q.scalar_type() == at::kFloat) {
    cross_attn_k<float><<<grid, kThreads, smem, stream>>>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), mask.data_ptr<bool>(), out.data_ptr<float>(),
                                                          (int)rows, heads, keys);
  } else {
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "fp32 or bf16");
    using B = __nv_bfloat16;
    cross_attn_k<B><<<grid, kThreads, smem, stream>>>(reinterpret_cast<const B*>(q.data_ptr()), reinterpret_cast<const B*>(k.data_ptr()),
                                                    reinterpret_cast<const B*>(v.data_ptr()), mask.data_ptr<bool>(), reinterpret_cast<B*>(out.data_ptr()), (int)rows,
                                                    heads, keys);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cross_attention", &cross_attention, "one-query-per-row cross-attention over the encoder keys", py::arg("q"), py::arg("k"), py::arg("v"), py::arg("mask"),
        py::arg("rows"));
}
