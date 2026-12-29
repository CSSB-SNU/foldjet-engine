// The pair bias of AlphaFold 2's MSA row attention, fused: bias[h, i, j] = sum_c LN(z[i, j, :])[c] * W[h, c]   (H = 8 heads, c = 128)
// (the LayerNorm offset beta adds one constant per head to every key of a query row, which the softmax over the keys cancels exactly,
//  so it is not read; AlphaFold 2's weights carry it and the module keeps it)
//   pair_bias_fwd  z [L, L, 128] (fp32 | bf16) -> bias [8, L, L] fp32       one pass over z
//   pair_bias_bwd  z, dbias [8, L, L] fp32 -> dz [L, L, 128] (z's dtype)    one pass over z, dbias; no weight gradient
// One warp = 4 rows (i, j..j+3); a lane holds 4 channels of each row. The 32 per-lane partial dot products (4 rows x 8 heads) are
// summed across the warp by a transposing reduction (31 shuffles for the 32 sums, not 5 per sum).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {
constexpr int CZ = 128, H = 8, JW = 32;   // JW: consecutive j per CTA (8 warps x 4 rows)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <typename T> __device__ __forceinline__ float4 load4(const T* p);
template <> __device__ __forceinline__ float4 load4<float>(const float* p) { return *(const float4*)p; }
template <> __device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16* p) {
  uint2 u = *(const uint2*)p;
  __nv_bfloat162 a = *(__nv_bfloat162*)&u.x, b = *(__nv_bfloat162*)&u.y;
  return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}
template <typename T> __device__ __forceinline__ void store4(T* p, float4 v);
template <> __device__ __forceinline__ void store4<float>(float* p, float4 v) { *(float4*)p = v; }
template <> __device__ __forceinline__ void store4<__nv_bfloat16>(__nv_bfloat16* p, float4 v) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
  uint2 u; u.x = *(unsigned*)&a; u.y = *(unsigned*)&b;
  *(uint2*)p = u;
}

// sums of 32 values across the warp, lane l ends with the sum of value l (halving exchange)
__device__ __forceinline__ float reduce_scatter32(float (&v)[32], int lane) {
#pragma unroll
  for (int step = 0; step < 5; ++step) {
    const int off = 16 >> step, n = 32 >> step;
    const bool hi = lane & off;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < n / 2) {
        float send = hi ? v[t] : v[t + n / 2];
        float keep = hi ? v[t + n / 2] : v[t];
        v[t] = keep + __shfl_xor_sync(0xffffffffu, send, off);
      }
    }
  }
  return v[0];
}

template <typename T>
__global__ void __launch_bounds__(256) pair_bias_fwd_k(const T* __restrict__ z, const float* __restrict__ gamma, const float* __restrict__ w,
                                                       float* __restrict__ bias, int L, float eps) {
  __shared__ float sOut[H][JW];
  const int i = blockIdx.y, jb = blockIdx.x * JW, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float u[H][4];   // gamma * W[h, lane*4 + e]
  {
    const float4 g = *(const float4*)(gamma + lane * 4);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float4 ww = *(const float4*)(w + h * CZ + lane * 4);
      u[h][0] = g.x * ww.x; u[h][1] = g.y * ww.y; u[h][2] = g.z * ww.z; u[h][3] = g.w * ww.w;
    }
  }
  float4 x[4];
  float mean[4], rstd[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int j = jb + warp * 4 + r;
    x[r] = j < L ? load4<T>(z + ((size_t)i * L + j) * CZ + lane * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    mean[r] = warp_sum(x[r].x + x[r].y + x[r].z + x[r].w) * (1.f / CZ);
    x[r].x -= mean[r]; x[r].y -= mean[r]; x[r].z -= mean[r]; x[r].w -= mean[r];
    float var = warp_sum(x[r].x * x[r].x + x[r].y * x[r].y + x[r].z * x[r].z + x[r].w * x[r].w) * (1.f / CZ);
    rstd[r] = rsqrtf(var + eps);
  }
  float v[32];
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int h = 0; h < H; ++h) v[r * H + h] = (x[r].x * u[h][0] + x[r].y * u[h][1] + x[r].z * u[h][2] + x[r].w * u[h][3]);
  float s = reduce_scatter32(v, lane);   // lane = r * 8 + h
  const int r = lane >> 3, h = lane & 7;
  float rs = rstd[0];
  rs = r == 1 ? rstd[1] : rs; rs = r == 2 ? rstd[2] : rs; rs = r == 3 ? rstd[3] : rs;
  sOut[h][warp * 4 + r] = s * rs;
  __syncthreads();
  const int hh = threadIdx.x / JW, jj = threadIdx.x % JW;
  if (jb + jj < L) bias[((size_t)hh * L + i) * L + jb + jj] = sOut[hh][jj];
}

template <typename T>
__global__ void __launch_bounds__(256) pair_bias_bwd_k(const T* __restrict__ z, const float* __restrict__ dbias, const float* __restrict__ gamma,
                                                       const float* __restrict__ w, T* __restrict__ dz, int L, float eps) {
  __shared__ float sD[H][JW];
  const int i = blockIdx.y, jb = blockIdx.x * JW, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  {
    const int hh = threadIdx.x / JW, jj = threadIdx.x % JW;
    sD[hh][jj] = jb + jj < L ? dbias[((size_t)hh * L + i) * L + jb + jj] : 0.f;
  }
  const float4 g = *(const float4*)(gamma + lane * 4);
  float4 wv[H];
#pragma unroll
  for (int h = 0; h < H; ++h) wv[h] = *(const float4*)(w + h * CZ + lane * 4);
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int jl = warp * 4 + r, j = jb + jl;
    if (j >= L) break;
    float4 x = load4<T>(z + ((size_t)i * L + j) * CZ + lane * 4);
    const float mean = warp_sum(x.x + x.y + x.z + x.w) * (1.f / CZ);
    x.x -= mean; x.y -= mean; x.z -= mean; x.w -= mean;
    const float rstd = rsqrtf(warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) * (1.f / CZ) + eps);
    x.x *= rstd; x.y *= rstd; x.z *= rstd; x.w *= rstd;   // xhat
    float4 d = make_float4(0.f, 0.f, 0.f, 0.f);   // sum_h dbias_h W[h, c] gamma[c]
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float db = sD[h][jl];
      d.x += db * wv[h].x; d.y += db * wv[h].y; d.z += db * wv[h].z; d.w += db * wv[h].w;
    }
    d.x *= g.x; d.y *= g.y; d.z *= g.z; d.w *= g.w;
    const float m1 = warp_sum(d.x + d.y + d.z + d.w) * (1.f / CZ);
    const float m2 = warp_sum(d.x * x.x + d.y * x.y + d.z * x.z + d.w * x.w) * (1.f / CZ);
    float4 o;
    o.x = rstd * (d.x - m1 - x.x * m2); o.y = rstd * (d.y - m1 - x.y * m2);
    o.z = rstd * (d.z - m1 - x.z * m2); o.w = rstd * (d.w - m1 - x.w * m2);
    store4<T>(dz + ((size_t)i * L + j) * CZ + lane * 4, o);
  }
}
}  // namespace

at::Tensor pair_bias_fwd(const at::Tensor& z, const at::Tensor& gamma, const at::Tensor& w, double eps) {
  TORCH_CHECK(z.is_cuda() && z.is_contiguous() && z.dim() == 3 && z.size(0) == z.size(1) && z.size(2) == CZ, "pair_bias_fwd: z [L, L, 128]");
  TORCH_CHECK(gamma.scalar_type() == at::kFloat && gamma.is_contiguous() && gamma.numel() == CZ, "pair_bias_fwd: gamma fp32 [128]");
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.is_contiguous() && w.size(0) == H && w.size(1) == CZ, "pair_bias_fwd: w fp32 [8, 128]");
  const int L = z.size(0);
  c10::cuda::CUDAGuard guard(z.device());
  at::Tensor bias = at::empty({H, L, L}, z.options().dtype(at::kFloat));
  dim3 grid((L + JW - 1) / JW, L);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (z.scalar_type() == at::kFloat)
    pair_bias_fwd_k<float><<<grid, 256, 0, stream>>>(z.data_ptr<float>(), gamma.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(), L, (float)eps);
  else if (z.scalar_type() == at::kBFloat16)
    pair_bias_fwd_k<__nv_bfloat16><<<grid, 256, 0, stream>>>((const __nv_bfloat16*)z.data_ptr(), gamma.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(), L, (float)eps);
  else TORCH_CHECK(false, "pair_bias_fwd: z must be fp32 or bf16");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return bias;
}

at::Tensor pair_bias_bwd(const at::Tensor& z, const at::Tensor& dbias, const at::Tensor& gamma, const at::Tensor& w, double eps) {
  TORCH_CHECK(z.is_cuda() && z.is_contiguous() && z.dim() == 3 && z.size(2) == CZ, "pair_bias_bwd: z");
  TORCH_CHECK(dbias.scalar_type() == at::kFloat && dbias.is_contiguous() && dbias.size(0) == H, "pair_bias_bwd: dbias fp32 [8, L, L]");
  const int L = z.size(0);
  c10::cuda::CUDAGuard guard(z.device());
  at::Tensor dz = at::empty_like(z);
  dim3 grid((L + JW - 1) / JW, L);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (z.scalar_type() == at::kFloat)
    pair_bias_bwd_k<float><<<grid, 256, 0, stream>>>(z.data_ptr<float>(), dbias.data_ptr<float>(), gamma.data_ptr<float>(), w.data_ptr<float>(), dz.data_ptr<float>(), L, (float)eps);
  else if (z.scalar_type() == at::kBFloat16)
    pair_bias_bwd_k<__nv_bfloat16><<<grid, 256, 0, stream>>>((const __nv_bfloat16*)z.data_ptr(), dbias.data_ptr<float>(), gamma.data_ptr<float>(), w.data_ptr<float>(), (__nv_bfloat16*)dz.data_ptr(), L, (float)eps);
  else TORCH_CHECK(false, "pair_bias_bwd: z must be fp32 or bf16");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dz;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pair_bias_fwd", &pair_bias_fwd);
  m.def("pair_bias_bwd", &pair_bias_bwd);
}
