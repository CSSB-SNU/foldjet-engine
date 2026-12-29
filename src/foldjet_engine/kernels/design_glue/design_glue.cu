// Elementwise glue of the design models' hot paths, with a backward where the path trains (family ``design_glue``).
//
//   esmc_rope : ESM-C's rotary embedding of the query and the key (half-split layout, bf16 tables) in ONE launch, forward and backward. It reproduces
//               the torch statements of ``foldjet.modules.esmc.modeling._apply_rotary_emb_torch`` bit for bit, intermediate bf16 roundings included:
//                   out1 = bf(bf(x1 * c) + bf(-x2 * s)),  out2 = bf(bf(x2 * c) + bf(x1 * s))
//               and the backward the autograd of those statements gives:
//                   dx1 = bf(bf(g1 * c) + bf(g2 * s)),    dx2 = bf(bf(g2 * c) - bf(g1 * s)).
//               (a bf16 x bf16 product is exact in fp32, so each bf() is the one rounding torch's bf16 multiply makes.)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rb(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

struct Plane {
  const __nv_bfloat16* x;
  __nv_bfloat16* o;
  long sb, sl, sh;  // element strides of x over batch, position, head (last dim contiguous)
};

// One thread = the pair (i, i + D/2) of one (b, l, h); blockIdx.y picks q / k.
template <bool BWD>
__global__ void rope_k(Plane p0, Plane p1, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ sn, long total, int L, int H, int D) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const Plane p = blockIdx.y == 0 ? p0 : p1;
  const int half = D >> 1;
  const int i = (int)(t % half);
  long r = t / half;  // (b * L + l) * H + h
  const int h = (int)(r % H);
  r /= H;
  const int l = (int)(r % L);
  const long b = r / L;
  const __nv_bfloat16* xp = p.x + b * p.sb + (long)l * p.sl + (long)h * p.sh;
  const float x1 = bf(xp[i]), x2 = bf(xp[half + i]);
  const float c = bf(cs[(long)l * half + i]), s = bf(sn[(long)l * half + i]);
  float o1, o2;
  if (!BWD) {
    o1 = rb(rb(x1 * c) + rb(-x2 * s));
    o2 = rb(rb(x2 * c) + rb(x1 * s));
  } else {
    o1 = rb(rb(x1 * c) + rb(x2 * s));
    o2 = rb(rb(x2 * c) - rb(x1 * s));
  }
  __nv_bfloat16* op = p.o + (((b * L + l) * H + h) * D);
  op[i] = __float2bfloat16_rn(o1);
  op[half + i] = __float2bfloat16_rn(o2);
}

Plane plane(const at::Tensor& x, const at::Tensor& o) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 4 && x.stride(3) == 1, "esmc_rope: x must be bf16 [B, L, H, D], last dim contiguous");
  return Plane{reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(o.data_ptr()), x.stride(0), x.stride(1), x.stride(2)};
}

}  // namespace

// q, k: [B, L, H, D] bf16 (strided views are fine); cos, sin: [L, D/2] bf16 contiguous. Returns the two rotated tensors, contiguous [B, L, H, D].
std::vector<at::Tensor> esmc_rope(const at::Tensor& q, const at::Tensor& k, const at::Tensor& cos, const at::Tensor& sin, bool backward) {
  TORCH_CHECK(q.sizes() == k.sizes(), "esmc_rope: q and k differ in shape");
  TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous() && cos.scalar_type() == at::kBFloat16 && sin.scalar_type() == at::kBFloat16, "esmc_rope: bf16 contiguous tables");
  const int B = q.size(0), L = q.size(1), H = q.size(2), D = q.size(3);
  TORCH_CHECK(D % 2 == 0 && cos.size(0) >= L && cos.size(1) == D / 2, "esmc_rope: tables [>= L, D/2]");
  const c10::cuda::CUDAGuard guard(q.device());
  auto qo = at::empty({B, L, H, D}, q.options());
  auto ko = at::empty({B, L, H, D}, q.options());
  const long total = (long)B * L * H * (D / 2);
  const dim3 grid((unsigned)((total + 255) / 256), 2);
  const Plane a = plane(q, qo), b = plane(k, ko);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* cp = reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr());
  const auto* sp = reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr());
  if (backward)
    rope_k<true><<<grid, 256, 0, stream>>>(a, b, cp, sp, total, L, H, D);
  else
    rope_k<false><<<grid, 256, 0, stream>>>(a, b, cp, sp, total, L, H, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {qo, ko};
}


// ============================================================================================================================================
// Mini triangular update (BoltzGen's Miniformer pair block, ``modules.mini_triangle.MiniTriangularUpdate``): the gates and the layout changes
// around its two batched matmuls, forward and backward. Channel-last pair tensors <-> the plane-major matrices the bmm reads:
//   mtu_in  : y [B, N, N, 2D] bf16 (the projection and its gate in one GEMM)  ->  P [4, B*q, N, N] bf16, P[g][b*q + ch][i][j] = (y1 * sigmoid(y2) * m_ij)[b, i, j, g*q + ch]
//             with q = D / 4, m_ij = mask_i & mask_j (or 1); one rounding to bf16 (the torch statements round after the sigmoid, the product and the mask)
//   mtu_cat : o1, o2 [B*q, N, N] bf16  ->  O [B, N, N, 2q]  (bf16 or fp32), O[..., ch] = o1, O[..., q + ch] = o2
//   gate    : z [R, 2D] bf16 -> out [R, D] (bf16 / fp32) = z1 * sigmoid(z2)
// and their backwards. fp32 arithmetic inside, bf16 stored.
// ============================================================================================================================================
namespace {

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

constexpr int TJ = 32;  // j columns per block
constexpr int MAXD = 256;

template <bool MASK>
__global__ void mtu_in_k(const __nv_bfloat16* __restrict__ y, const unsigned char* __restrict__ mask, __nv_bfloat16* __restrict__ P, int B, int N, int D, bool pairmask) {
  __shared__ __nv_bfloat16 sm[MAXD * (TJ + 1)];
  const int j0 = blockIdx.x * TJ, i = blockIdx.y, b = blockIdx.z, q = D >> 2;
  for (int idx = threadIdx.x; idx < TJ * D; idx += blockDim.x) {
    const int jj = idx / D, c = idx - jj * D, j = j0 + jj;
    if (j < N) {
      const long r = ((long)(b * N + i) * N + j) * 2 * D;
      float x = bf(y[r + c]) * sigm(bf(y[r + D + c]));
      if (MASK) x = (pairmask ? mask[((long)b * N + i) * N + j] : (mask[b * N + i] && mask[b * N + j])) ? x : 0.f;
      sm[c * (TJ + 1) + jj] = __float2bfloat16_rn(x);
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < TJ * D; idx += blockDim.x) {
    const int c = idx / TJ, jj = idx - c * TJ, j = j0 + jj;
    if (j < N) {
      const int g = c / q, ch = c - g * q;
      P[(((long)g * B * q + (long)b * q + ch) * N + i) * N + j] = sm[c * (TJ + 1) + jj];
    }
  }
}

template <bool MASK>
__global__ void mtu_in_bwd_k(const __nv_bfloat16* __restrict__ dP, const __nv_bfloat16* __restrict__ y, const unsigned char* __restrict__ mask,
                             __nv_bfloat16* __restrict__ dy, int B, int N, int D, bool pairmask) {
  __shared__ __nv_bfloat16 sm[MAXD * (TJ + 1)];
  const int j0 = blockIdx.x * TJ, i = blockIdx.y, b = blockIdx.z, q = D >> 2;
  for (int idx = threadIdx.x; idx < TJ * D; idx += blockDim.x) {
    const int c = idx / TJ, jj = idx - c * TJ, j = j0 + jj;
    if (j < N) {
      const int g = c / q, ch = c - g * q;
      sm[c * (TJ + 1) + jj] = dP[(((long)g * B * q + (long)b * q + ch) * N + i) * N + j];
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < TJ * D; idx += blockDim.x) {
    const int jj = idx / D, c = idx - jj * D, j = j0 + jj;
    if (j < N) {
      const long r = ((long)(b * N + i) * N + j) * 2 * D;
      float gx = bf(sm[c * (TJ + 1) + jj]);
      if (MASK) gx = (pairmask ? mask[((long)b * N + i) * N + j] : (mask[b * N + i] && mask[b * N + j])) ? gx : 0.f;
      const float y1 = bf(y[r + c]), s = sigm(bf(y[r + D + c]));
      dy[r + c] = __float2bfloat16_rn(gx * s);
      dy[r + D + c] = __float2bfloat16_rn(gx * y1 * s * (1.f - s));
    }
  }
}

template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

// o1, o2 [B*q, N, N] -> O [B, N, N, 2q]
template <typename T>
__global__ void mtu_cat_k(const __nv_bfloat16* __restrict__ o1, const __nv_bfloat16* __restrict__ o2, T* __restrict__ O, int B, int N, int q) {
  __shared__ float sm[2 * 64 * (TJ + 1)];
  const int j0 = blockIdx.x * TJ, i = blockIdx.y, b = blockIdx.z, C = 2 * q;
  for (int idx = threadIdx.x; idx < TJ * C; idx += blockDim.x) {
    const int c = idx / TJ, jj = idx - c * TJ, j = j0 + jj;
    if (j < N) {
      const int g = c >= q, ch = c - g * q;
      sm[c * (TJ + 1) + jj] = bf((g ? o2 : o1)[((long)b * q + ch) * N * N + (long)i * N + j]);
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < TJ * C; idx += blockDim.x) {
    const int jj = idx / C, c = idx - jj * C, j = j0 + jj;
    if (j < N) O[((long)(b * N + i) * N + j) * C + c] = from_f<T>(sm[c * (TJ + 1) + jj]);
  }
}

template <typename T>
__global__ void mtu_cat_bwd_k(const T* __restrict__ dO, __nv_bfloat16* __restrict__ d1, __nv_bfloat16* __restrict__ d2, int B, int N, int q) {
  __shared__ float sm[2 * 64 * (TJ + 1)];
  const int j0 = blockIdx.x * TJ, i = blockIdx.y, b = blockIdx.z, C = 2 * q;
  for (int idx = threadIdx.x; idx < TJ * C; idx += blockDim.x) {
    const int jj = idx / C, c = idx - jj * C, j = j0 + jj;
    if (j < N) sm[c * (TJ + 1) + jj] = to_f(dO[((long)(b * N + i) * N + j) * C + c]);
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < TJ * C; idx += blockDim.x) {
    const int c = idx / TJ, jj = idx - c * TJ, j = j0 + jj;
    if (j < N) {
      const int g = c >= q, ch = c - g * q;
      (g ? d2 : d1)[((long)b * q + ch) * N * N + (long)i * N + j] = __float2bfloat16_rn(sm[c * (TJ + 1) + jj]);
    }
  }
}

template <typename T>
__global__ void gate_k(const __nv_bfloat16* __restrict__ z, T* __restrict__ out, long rows, int D) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * D) return;
  const long r = t / D;
  const int c = (int)(t - r * D);
  out[t] = from_f<T>(bf(z[r * 2 * D + c]) * sigm(bf(z[r * 2 * D + D + c])));
}

template <typename T>
__global__ void gate_bwd_k(const T* __restrict__ g, const __nv_bfloat16* __restrict__ z, __nv_bfloat16* __restrict__ dz, long rows, int D) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * D) return;
  const long r = t / D;
  const int c = (int)(t - r * D);
  const float z1 = bf(z[r * 2 * D + c]), s = sigm(bf(z[r * 2 * D + D + c])), gv = to_f(g[t]);
  dz[r * 2 * D + c] = __float2bfloat16_rn(gv * s);
  dz[r * 2 * D + D + c] = __float2bfloat16_rn(gv * z1 * s * (1.f - s));
}

inline const __nv_bfloat16* bfp(const at::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }
inline __nv_bfloat16* bfp_m(at::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); }

}  // namespace

at::Tensor mtu_in(const at::Tensor& y, const c10::optional<at::Tensor>& mask) {
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.is_contiguous() && y.dim() == 4 && y.size(1) == y.size(2), "mtu_in: y bf16 contiguous [B, N, N, 2D]");
  const int B = y.size(0), N = y.size(1), D = y.size(3) / 2, q = D / 4;
  TORCH_CHECK(D % 4 == 0 && D <= MAXD, "mtu_in: D % 4 == 0 and D <= 256");
  const c10::cuda::CUDAGuard guard(y.device());
  auto P = at::empty({4, (long)B * q, N, N}, y.options());
  const dim3 grid((N + TJ - 1) / TJ, N, B);
  auto st = at::cuda::getCurrentCUDAStream();
  if (mask.has_value()) {
    TORCH_CHECK(mask->scalar_type() == at::kBool && mask->is_contiguous(), "mtu_in: mask bool [B, N]");
    mtu_in_k<true><<<grid, 256, 0, st>>>(bfp(y), reinterpret_cast<const unsigned char*>(mask->data_ptr()), bfp_m(P), B, N, D, mask->dim() == 3);
  } else {
    mtu_in_k<false><<<grid, 256, 0, st>>>(bfp(y), nullptr, bfp_m(P), B, N, D, false);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return P;
}

at::Tensor mtu_in_bwd(const at::Tensor& dP, const at::Tensor& y, const c10::optional<at::Tensor>& mask) {
  TORCH_CHECK(dP.is_contiguous() && y.is_contiguous() && dP.scalar_type() == at::kBFloat16, "mtu_in_bwd: contiguous bf16");
  const int B = y.size(0), N = y.size(1), D = y.size(3) / 2;
  const c10::cuda::CUDAGuard guard(y.device());
  auto dy = at::empty_like(y);
  const dim3 grid((N + TJ - 1) / TJ, N, B);
  auto st = at::cuda::getCurrentCUDAStream();
  if (mask.has_value())
    mtu_in_bwd_k<true><<<grid, 256, 0, st>>>(bfp(dP), bfp(y), reinterpret_cast<const unsigned char*>(mask->data_ptr()), bfp_m(dy), B, N, D, mask->dim() == 3);
  else
    mtu_in_bwd_k<false><<<grid, 256, 0, st>>>(bfp(dP), bfp(y), nullptr, bfp_m(dy), B, N, D, false);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dy;
}

// o1, o2 [B*q, N, N] bf16 contiguous; out_f32: fp32 result
at::Tensor mtu_cat(const at::Tensor& o1, const at::Tensor& o2, int64_t B, bool out_f32) {
  TORCH_CHECK(o1.is_contiguous() && o2.is_contiguous() && o1.scalar_type() == at::kBFloat16 && o1.sizes() == o2.sizes(), "mtu_cat: contiguous bf16 pair");
  const int N = o1.size(1), q = o1.size(0) / B;
  TORCH_CHECK(q <= 64, "mtu_cat: q <= 64");
  const c10::cuda::CUDAGuard guard(o1.device());
  auto O = at::empty({B, N, N, 2 * q}, o1.options().dtype(out_f32 ? at::kFloat : at::kBFloat16));
  const dim3 grid((N + TJ - 1) / TJ, N, B);
  auto st = at::cuda::getCurrentCUDAStream();
  if (out_f32)
    mtu_cat_k<float><<<grid, 256, 0, st>>>(bfp(o1), bfp(o2), reinterpret_cast<float*>(O.data_ptr()), B, N, q);
  else
    mtu_cat_k<__nv_bfloat16><<<grid, 256, 0, st>>>(bfp(o1), bfp(o2), bfp_m(O), B, N, q);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return O;
}

std::vector<at::Tensor> mtu_cat_bwd(const at::Tensor& dO, int64_t q) {
  TORCH_CHECK(dO.is_contiguous() && dO.dim() == 4 && dO.size(3) == 2 * q, "mtu_cat_bwd: contiguous [B, N, N, 2q]");
  const int B = dO.size(0), N = dO.size(1);
  const c10::cuda::CUDAGuard guard(dO.device());
  auto d1 = at::empty({(long)B * q, N, N}, dO.options().dtype(at::kBFloat16));
  auto d2 = at::empty_like(d1);
  const dim3 grid((N + TJ - 1) / TJ, N, B);
  auto st = at::cuda::getCurrentCUDAStream();
  if (dO.scalar_type() == at::kFloat)
    mtu_cat_bwd_k<float><<<grid, 256, 0, st>>>(reinterpret_cast<const float*>(dO.data_ptr()), bfp_m(d1), bfp_m(d2), B, N, q);
  else
    mtu_cat_bwd_k<__nv_bfloat16><<<grid, 256, 0, st>>>(bfp(dO), bfp_m(d1), bfp_m(d2), B, N, q);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d1, d2};
}

at::Tensor gate_mul(const at::Tensor& z, bool out_f32) {
  TORCH_CHECK(z.is_cuda() && z.is_contiguous() && z.scalar_type() == at::kBFloat16, "gate_mul: bf16 contiguous [..., 2D]");
  const int D = z.size(-1) / 2;
  const long rows = z.numel() / (2 * D);
  const c10::cuda::CUDAGuard guard(z.device());
  auto sizes = z.sizes().vec();
  sizes.back() = D;
  auto out = at::empty(sizes, z.options().dtype(out_f32 ? at::kFloat : at::kBFloat16));
  const long n = rows * D;
  auto st = at::cuda::getCurrentCUDAStream();
  if (out_f32)
    gate_k<float><<<(n + 255) / 256, 256, 0, st>>>(bfp(z), reinterpret_cast<float*>(out.data_ptr()), rows, D);
  else
    gate_k<__nv_bfloat16><<<(n + 255) / 256, 256, 0, st>>>(bfp(z), bfp_m(out), rows, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor gate_mul_bwd(const at::Tensor& g, const at::Tensor& z) {
  TORCH_CHECK(g.is_contiguous() && z.is_contiguous(), "gate_mul_bwd: contiguous");
  const int D = z.size(-1) / 2;
  const long rows = z.numel() / (2 * D);
  const c10::cuda::CUDAGuard guard(z.device());
  auto dz = at::empty_like(z);
  const long n = rows * D;
  auto st = at::cuda::getCurrentCUDAStream();
  if (g.scalar_type() == at::kFloat)
    gate_bwd_k<float><<<(n + 255) / 256, 256, 0, st>>>(reinterpret_cast<const float*>(g.data_ptr()), bfp(z), bfp_m(dz), rows, D);
  else
    gate_bwd_k<__nv_bfloat16><<<(n + 255) / 256, 256, 0, st>>>(bfp(g), bfp(z), bfp_m(dz), rows, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dz;
}

// ESM-C SwiGLU: out = bf(silu(x1)) * x2 on h [R, 2F] bf16, rounded as the bf16 torch ops (silu to bf16, then the product); backward as their autograd.
namespace {
__global__ void swiglu_k(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ out, long rows, int F) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * F) return;
  const long r = t / F;
  const int c = (int)(t - r * F);
  const float x1 = bf(h[r * 2 * F + c]), x2 = bf(h[r * 2 * F + F + c]);
  const float s = rb(x1 / (1.0f + expf(-x1)));
  out[t] = __float2bfloat16_rn(s * x2);
}
__global__ void swiglu_bwd_k(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ dh, long rows, int F) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * F) return;
  const long r = t / F;
  const int c = (int)(t - r * F);
  const float x1 = bf(h[r * 2 * F + c]), x2 = bf(h[r * 2 * F + F + c]), gv = bf(g[t]);
  const float s = rb(x1 / (1.0f + expf(-x1)));
  const float da = rb(gv * x2);  // grad of silu(x1)
  const float sg = 1.0f / (1.0f + expf(-x1));
  dh[r * 2 * F + c] = __float2bfloat16_rn(da * sg * (1.0f + x1 * (1.0f - sg)));
  dh[r * 2 * F + F + c] = __float2bfloat16_rn(gv * s);
}
}  // namespace

at::Tensor swiglu(const at::Tensor& h) {
  TORCH_CHECK(h.is_cuda() && h.is_contiguous() && h.scalar_type() == at::kBFloat16, "swiglu: bf16 contiguous [.., 2F]");
  const int F = h.size(-1) / 2;
  const long rows = h.numel() / (2 * F);
  const c10::cuda::CUDAGuard guard(h.device());
  auto sizes = h.sizes().vec();
  sizes.back() = F;
  auto out = at::empty(sizes, h.options());
  const long n = rows * F;
  swiglu_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(bfp(h), bfp_m(out), rows, F);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor swiglu_bwd(const at::Tensor& g, const at::Tensor& h) {
  TORCH_CHECK(g.is_contiguous() && h.is_contiguous(), "swiglu_bwd: contiguous");
  const int F = h.size(-1) / 2;
  const long rows = h.numel() / (2 * F);
  const c10::cuda::CUDAGuard guard(h.device());
  auto dh = at::empty_like(h);
  const long n = rows * F;
  swiglu_bwd_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(bfp(g), bfp(h), bfp_m(dh), rows, F);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dh;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("esmc_rope", &esmc_rope, "ESM-C rotary embedding of q and k, forward / backward (bf16, bit-equal to the torch statements)");
  m.def("mtu_in", &mtu_in, "mini triangular update: gate * projection * mask -> plane-major matrices");
  m.def("mtu_in_bwd", &mtu_in_bwd, "backward of mtu_in");
  m.def("mtu_cat", &mtu_cat, "mini triangular update: the two bmm outputs -> channel-last pair");
  m.def("mtu_cat_bwd", &mtu_cat_bwd, "backward of mtu_cat");
  m.def("gate_mul", &gate_mul, "z1 * sigmoid(z2) of a packed [.., 2D] tensor");
  m.def("gate_mul_bwd", &gate_mul_bwd, "backward of gate_mul");
  m.def("swiglu", &swiglu, "ESM-C SwiGLU, bf16, bit-equal to the torch ops");
  m.def("swiglu_bwd", &swiglu_bwd, "backward of swiglu");
}
