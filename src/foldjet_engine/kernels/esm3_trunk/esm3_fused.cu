// Fused row kernels of the ESM3 trunk block (EvolutionaryScale ESM3 open small; re-implemented, see licenses/THIRD_PARTY_NOTICES.md). One warp per row,
// bf16 or fp32 activations (fp32 LayerNorm parameters):
//   qk_norm_rotary : the q / k LayerNorms and the rotary embedding of the packed qkv projection [M, 3 * d] in one launch; q and k are read straight from
//                    the projection (no copy of a column block) and written as [M, H, D] each
//   add_layernorm  : z = x + alpha * y (rounded to the activation dtype, as torch.add(x, y, alpha=alpha)) and LayerNorm(z) in one launch, both returned
// LayerNorm = (x - mean) * rstd * w (+ b), mean and variance in two passes over the registers of the row, rstd = rsqrtf(var + eps), the result rounded to the
// activation dtype before the rotary: the statements of the engine's LayerNorm kernel; only the order of the fp32 row sums differs (warp shuffles).
// swiglu_fp32  : silu(gate) * up for fp32 activations (the fp32 VQ-VAE networks), the statements of the torch reference.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

template <typename T> struct Rnd;
template <> struct Rnd<__nv_bfloat16> {
  static __device__ __forceinline__ float load(const __nv_bfloat16 v) { return __bfloat162float(v); }
  static __device__ __forceinline__ __nv_bfloat16 store(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
};
template <> struct Rnd<float> {
  static __device__ __forceinline__ float load(const float v) { return v; }
  static __device__ __forceinline__ float store(float v) { return v; }
  static __device__ __forceinline__ float round(float v) { return v; }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// 8 consecutive values at p -> float[8] (16-byte aligned p)
template <typename T> __device__ __forceinline__ void load8(const T* p, float* f) {
  if constexpr (sizeof(T) == 2) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const T* b = reinterpret_cast<const T*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = Rnd<T>::load(b[i]);
  } else {
    *reinterpret_cast<float4*>(f) = *reinterpret_cast<const float4*>(p);
    *reinterpret_cast<float4*>(f + 4) = *reinterpret_cast<const float4*>(p + 4);
  }
}

template <typename T> __device__ __forceinline__ void store8(T* p, const float* f) {
  if constexpr (sizeof(T) == 2) {
    uint4 u;
    T* b = reinterpret_cast<T*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = Rnd<T>::store(f[i]);
    *reinterpret_cast<uint4*>(p) = u;
  } else {
    *reinterpret_cast<float4*>(p) = *reinterpret_cast<const float4*>(f);
    *reinterpret_cast<float4*>(p + 4) = *reinterpret_cast<const float4*>(f + 4);
  }
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// v[NV * 8] (the row; vector c of lane l = columns (l + 32 c) * 8 ..) -> LayerNorm in place, rounded to T
template <typename T, int NV>
__device__ __forceinline__ void layernorm_row(float* v, const float* __restrict__ w, const float* __restrict__ b, int lane, float inv_n, float eps) {
  float mean, rstd;
  if constexpr (sizeof(T) == 4) {
    const double inv_nd = 1.0 / double(NV * 256);
    double s = 0.0;
#pragma unroll
    for (int i = 0; i < NV * 8; ++i) s += double(v[i]);
    const double meand = warp_sum_d(s) * inv_nd;
    double q = 0.0;
#pragma unroll
    for (int i = 0; i < NV * 8; ++i) {
      const double d = double(v[i]) - meand;
      q += d * d;
    }
    mean = float(meand);
    rstd = float(1.0 / sqrt(warp_sum_d(q) * inv_nd + double(eps)));
  } else {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NV * 8; ++i) s += v[i];
    mean = warp_sum(s) * inv_n;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < NV * 8; ++i) {
      const float d = v[i] - mean;
      q += d * d;
    }
    rstd = rsqrtf(warp_sum(q) * inv_n + eps);
  }
#pragma unroll
  for (int c = 0; c < NV; ++c) {
    const int col = (lane + 32 * c) * 8;
    float wr[8], br[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    load8<float>(w + col, wr);
    if (b) load8<float>(b + col, br);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[c * 8 + i] = Rnd<T>::round((v[c * 8 + i] - mean) * rstd * wr[i] + br[i]);
  }
}

// qkv [M, 3 * d] (row stride rs) -> q, k LayerNorm'd and rotated, [M, d] each; which = 0 (q) / 1 (k) is the low bit of the warp index. D a power of two in
// [32, 256]: a rotary pair (i, i + D / 2) sits on the lanes l and l ^ (D / 16).
template <typename T, int NV>
__global__ void __launch_bounds__(256) qk_norm_rotary_k(const T* __restrict__ qkv, long rs, const float* __restrict__ wq, const float* __restrict__ wk,
                                                        const float* __restrict__ cs, const float* __restrict__ sn, T* __restrict__ qo, T* __restrict__ ko,
                                                        long M, int L, int D, float eps) {
  constexpr int d = NV * 256;
  const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const long row = warp >> 1;
  if (row >= M) return;
  const int which = (int)(warp & 1);
  const T* x = qkv + row * rs + (long)which * d;
  T* o = (which ? ko : qo) + row * d;
  float v[NV * 8];
#pragma unroll
  for (int c = 0; c < NV; ++c) load8<T>(x + (lane + 32 * c) * 8, v + c * 8);
  layernorm_row<T, NV>(v, which ? wk : wq, nullptr, lane, 1.f / float(d), eps);
  const int l = (int)(row % L);
  const int hv = D >> 4;  // vectors in half a head = the lane distance of a rotary pair
  const bool first = (lane & (hv * 2 - 1)) < hv;
#pragma unroll
  for (int c = 0; c < NV; ++c) {
    const int col = (lane + 32 * c) * 8;
    float cc[8], ss[8], r[8];
    load8<float>(cs + (long)l * D + (col % D), cc);
    load8<float>(sn + (long)l * D + (col % D), ss);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = v[c * 8 + i], p = __shfl_xor_sync(0xffffffffu, a, hv);  // the partner's (already rounded) value
      r[i] = first ? __fadd_rn(__fmul_rn(a, cc[i]), __fmul_rn(-p, ss[i])) : __fadd_rn(__fmul_rn(a, cc[i]), __fmul_rn(p, ss[i]));
    }
    store8<T>(o + col, r);
  }
}

// z = x + alpha * y, ln = LayerNorm(z): x, y, z, ln [M, d]
template <typename T, int NV>
__global__ void __launch_bounds__(256) add_layernorm_k(const T* __restrict__ x, const T* __restrict__ y, float alpha, const float* __restrict__ w,
                                                       const float* __restrict__ b, T* __restrict__ z, T* __restrict__ ln, long M, float eps) {
  constexpr int d = NV * 256;
  const long row = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= M) return;
  float v[NV * 8];
#pragma unroll
  for (int c = 0; c < NV; ++c) {
    float xa[8], ya[8];
    const long off = row * d + (lane + 32 * c) * 8;
    load8<T>(x + off, xa);
    load8<T>(y + off, ya);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[c * 8 + i] = Rnd<T>::round(__fmaf_rn(alpha, ya[i], xa[i]));
    store8<T>(z + off, v + c * 8);
  }
  layernorm_row<T, NV>(v, w, b, lane, 1.f / float(d), eps);
#pragma unroll
  for (int c = 0; c < NV; ++c) store8<T>(ln + row * d + (lane + 32 * c) * 8, v + c * 8);
}

// x [M, 2 * h] fp32 (gate | up) -> y [M, h]; four elements per thread. silu(a) = a / (1 + expf(-a)), as torch's fp32 kernel.
__global__ void swiglu_fp32_k(const float* __restrict__ x, float* __restrict__ y, long m, int h) {
  const int per_row = h >> 2;
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m * per_row) return;
  const long row = t / per_row;
  const int c = (int)(t % per_row) << 2;
  const float4 g = *reinterpret_cast<const float4*>(x + row * 2 * h + c);
  const float4 u = *reinterpret_cast<const float4*>(x + row * 2 * h + h + c);
  const float gv[4] = {g.x, g.y, g.z, g.w}, uv[4] = {u.x, u.y, u.z, u.w};
  float r[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) r[j] = __fmul_rn(__fdiv_rn(gv[j], __fadd_rn(1.0f, expf(-gv[j]))), uv[j]);
  *reinterpret_cast<float4*>(y + row * h + c) = make_float4(r[0], r[1], r[2], r[3]);
}

}  // namespace

// CALL runs with the types T and the width K (rows of K * 256) in scope
#define DISPATCH_WIDTH(DTYPE, NV, ...)                                                                                     \
  [&] {                                                                                                                      \
    TORCH_CHECK((DTYPE) == at::kBFloat16 || (DTYPE) == at::kFloat, "activations: bf16 or fp32");                             \
    if ((DTYPE) == at::kBFloat16) {                                                                                          \
      using T = __nv_bfloat16;                                                                                               \
      DISPATCH_NV(NV, __VA_ARGS__);                                                                                               \
    } else {                                                                                                                 \
      using T = float;                                                                                                       \
      DISPATCH_NV(NV, __VA_ARGS__);                                                                                               \
    }                                                                                                                        \
  }()

#define DISPATCH_NV(NV, ...)                                                                                \
  switch (NV) {                                                                                               \
    case 2: { constexpr int K = 2; __VA_ARGS__; break; }                                                             \
    case 3: { constexpr int K = 3; __VA_ARGS__; break; }                                                             \
    case 4: { constexpr int K = 4; __VA_ARGS__; break; }                                                             \
    case 5: { constexpr int K = 5; __VA_ARGS__; break; }                                                             \
    case 6: { constexpr int K = 6; __VA_ARGS__; break; }                                                             \
    case 8: { constexpr int K = 8; __VA_ARGS__; break; }                                                             \
    default: TORCH_CHECK(false, "width ", (NV) * 256, " is not one of 512 / 768 / 1024 / 1280 / 1536 / 2048"); \
  }

// qkv [B, L, 3 * d] bf16 / fp32 (last dim contiguous, rows evenly strided), wq / wk [d] fp32, cos / sin [L, D] fp32 -> (q, k) [B, L, H, D], LayerNorm'd and rotated.
std::vector<at::Tensor> qk_norm_rotary(at::Tensor qkv, at::Tensor wq, at::Tensor wk, at::Tensor cos, at::Tensor sin, int64_t heads, double eps) {
  TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 3 && qkv.stride(2) == 1 && qkv.stride(0) == qkv.size(1) * qkv.stride(1), "qkv: CUDA [B, L, 3 * d], rows evenly strided");
  const int64_t B = qkv.size(0), L = qkv.size(1), d = qkv.size(2) / 3, D = cos.size(1);
  TORCH_CHECK(qkv.size(2) == 3 * d && d % 256 == 0 && d == heads * D, "qkv [B, L, 3 * H * D], d a multiple of 256");
  TORCH_CHECK(D == 32 || D == 64 || D == 128 || D == 256, "head dimension 32 / 64 / 128 / 256");
  TORCH_CHECK(wq.scalar_type() == at::kFloat && wk.scalar_type() == at::kFloat && wq.is_contiguous() && wk.is_contiguous() && wq.numel() == d && wk.numel() == d,
              "wq, wk: contiguous fp32 [d]");
  TORCH_CHECK(cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat && cos.is_contiguous() && sin.is_contiguous() && cos.sizes() == sin.sizes() &&
                  cos.dim() == 2 && cos.size(0) == L,
              "cos, sin: contiguous fp32 [L, D]");
  TORCH_CHECK(qkv.stride(1) % 8 == 0 && (uintptr_t)qkv.data_ptr() % 16 == 0 && (uintptr_t)cos.data_ptr() % 16 == 0 && (uintptr_t)sin.data_ptr() % 16 == 0 &&
                  (uintptr_t)wq.data_ptr() % 16 == 0 && (uintptr_t)wk.data_ptr() % 16 == 0,
              "16-byte alignment of qkv rows, tables and weights");
  const c10::cuda::CUDAGuard guard(qkv.device());
  at::Tensor qo = at::empty({B, L, heads, D}, qkv.options()), ko = at::empty({B, L, heads, D}, qkv.options());
  const long M = B * L;
  const int threads = 256;
  const long blocks = (2 * M * 32 + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_WIDTH(qkv.scalar_type(), d / 256,
                 qk_norm_rotary_k<T, K><<<blocks, threads, 0, stream>>>(reinterpret_cast<const T*>(qkv.data_ptr()), (long)qkv.stride(1), wq.data_ptr<float>(),
                                                                         wk.data_ptr<float>(), cos.data_ptr<float>(), sin.data_ptr<float>(),
                                                                         reinterpret_cast<T*>(qo.data_ptr()), reinterpret_cast<T*>(ko.data_ptr()), M, (int)L,
                                                                         (int)D, (float)eps));
  return {qo, ko};
}

// x, y [..., d] bf16 / fp32 contiguous, w [d] (b [d] or None) fp32 -> (z = x + alpha * y, LayerNorm(z)), both like x.
std::vector<at::Tensor> add_layernorm(at::Tensor x, at::Tensor y, double alpha, at::Tensor w, c10::optional<at::Tensor> b, double eps) {
  TORCH_CHECK(x.is_cuda() && y.scalar_type() == x.scalar_type() && x.sizes() == y.sizes() && x.is_contiguous() && y.is_contiguous(),
              "x, y: contiguous CUDA, one dtype and shape");
  const int64_t d = x.size(-1);
  TORCH_CHECK(d % 256 == 0, "width a multiple of 256");
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.is_contiguous() && w.numel() == d && (uintptr_t)w.data_ptr() % 16 == 0, "w: contiguous fp32 [d]");
  const float* bp = nullptr;
  if (b.has_value() && b->defined()) {
    TORCH_CHECK(b->scalar_type() == at::kFloat && b->is_contiguous() && b->numel() == d && (uintptr_t)b->data_ptr() % 16 == 0, "b: contiguous fp32 [d]");
    bp = b->data_ptr<float>();
  }
  TORCH_CHECK((uintptr_t)x.data_ptr() % 16 == 0 && (uintptr_t)y.data_ptr() % 16 == 0, "16-byte aligned x, y");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor z = at::empty_like(x), ln = at::empty_like(x);
  const long M = x.numel() / d;
  const int threads = 256;
  const long blocks = (M * 32 + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_WIDTH(x.scalar_type(), d / 256,
                 add_layernorm_k<T, K><<<blocks, threads, 0, stream>>>(reinterpret_cast<const T*>(x.data_ptr()), reinterpret_cast<const T*>(y.data_ptr()),
                                                                        (float)alpha, w.data_ptr<float>(), bp, reinterpret_cast<T*>(z.data_ptr()),
                                                                        reinterpret_cast<T*>(ln.data_ptr()), M, (float)eps));
  return {z, ln};
}

// x [M, 2 * h] fp32 contiguous (gate | up), h % 4 == 0 -> silu(gate) * up [M, h]
at::Tensor swiglu_fp32(at::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 2 && x.size(1) % 8 == 0 && (uintptr_t)x.data_ptr() % 16 == 0,
              "x: contiguous fp32 [M, 2 * h], h a multiple of 4");
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t m = x.size(0), h = x.size(1) / 2;
  at::Tensor y = at::empty({m, h}, x.options());
  const long total = m * (h / 4);
  const int threads = 256;
  swiglu_fp32_k<<<(total + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(), m, (int)h);
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qk_norm_rotary", &qk_norm_rotary, "q / k LayerNorm + rotary of the packed qkv projection, one launch", py::arg("qkv"), py::arg("wq"), py::arg("wk"),
        py::arg("cos"), py::arg("sin"), py::arg("heads"), py::arg("eps"));
  m.def("add_layernorm", &add_layernorm, "z = x + alpha * y and LayerNorm(z), one launch", py::arg("x"), py::arg("y"), py::arg("alpha"), py::arg("w"),
        py::arg("b"), py::arg("eps"));
  m.def("swiglu_fp32", &swiglu_fp32, "silu(gate) * up for fp32, one launch", py::arg("x"));
}
