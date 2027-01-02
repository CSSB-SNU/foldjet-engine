// token_dit_common.cuh -- shared helpers of the token DiT row kernels: sigmoid, warp / block sums, 4-wide fp32 / bf16 vectors.
#pragma once
#include <cuda_bf16.h>
#include "../../adaln/cuda/row_math.cuh"   // the one definition of warp_sum / sigmoid shared with the AdaLN kernels

namespace tdr {

__device__ __forceinline__ float sigm(float v) { return rowmath::sigmoid(v); }
__device__ __forceinline__ float warp_sum(float v) { return rowmath::warp_sum(v); }

// 4-wide fp32 lane arithmetic
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 mul4(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 zero4() { return make_float4(0.f, 0.f, 0.f, 0.f); }
__device__ __forceinline__ float sum4(float4 a) { return a.x + a.y + a.z + a.w; }
__device__ __forceinline__ float4 sig4(float4 a) { return make_float4(sigm(a.x), sigm(a.y), sigm(a.z), sigm(a.w)); }
__device__ __forceinline__ float4 dsig4(float4 v, float4 s) {   // v * s * (1 - s)
  return make_float4(v.x * s.x * (1.f - s.x), v.y * s.y * (1.f - s.y), v.z * s.z * (1.f - s.z), v.w * s.w * (1.f - s.w));
}
template <typename AT> __device__ __forceinline__ float4 rnd(float4 a) { return a; }   // the value a store of AT keeps
template <> __device__ __forceinline__ float4 rnd<__nv_bfloat16>(float4 a) {           // (sums use what was stored)
  return make_float4(__bfloat162float(__float2bfloat16_rn(a.x)), __bfloat162float(__float2bfloat16_rn(a.y)),
                     __bfloat162float(__float2bfloat16_rn(a.z)), __bfloat162float(__float2bfloat16_rn(a.w)));
}

// dst [N, M] = src [M, N]^T (either operand dtype): 32 x 32 tiles through shared memory, both sides coalesced. Launch: grid (ceil(N / 32),
// ceil(M / 32)), 256 threads. GUARD = false: M and N are multiples of 32 (the token DiT / pair kernels). GUARD = true: any M, N
// (bounds-checked; the DiT variant training rows).
template <typename T, bool GUARD = false>
__global__ void __launch_bounds__(256) transpose_k(const T* __restrict__ S_, T* __restrict__ Dst, long M, long N) {
  __shared__ T tile[32][33];
  const long r0 = (long)blockIdx.y * 32, c0 = (long)blockIdx.x * 32;
  const int tx = threadIdx.x % 32, ty = threadIdx.x / 32;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    if (GUARD && !((r0 + ty + i) < M && (c0 + tx) < N)) continue;
    tile[ty + i][tx] = S_[(r0 + ty + i) * N + c0 + tx];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    if (GUARD && !((c0 + ty + i) < N && (r0 + tx) < M)) continue;
    Dst[(c0 + ty + i) * M + r0 + tx] = tile[tx][ty + i];
  }
}

template <typename T> struct V4;
template <> struct V4<float> {
  static __device__ __forceinline__ float4 load(const float* p) { return *reinterpret_cast<const float4*>(p); }
  static __device__ __forceinline__ void store(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
};
template <> struct V4<__nv_bfloat16> {
  static __device__ __forceinline__ float4 load(const __nv_bfloat16* p) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    __nv_bfloat162 a = *reinterpret_cast<__nv_bfloat162*>(&u.x), b = *reinterpret_cast<__nv_bfloat162*>(&u.y);
    float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
  }
  static __device__ __forceinline__ void store(__nv_bfloat16* p, float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<unsigned*>(&a);
    u.y = *reinterpret_cast<unsigned*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
  }
};


// Sum over a block of NT threads (NT a multiple of 32); red holds NT / 32 floats. Ends with a barrier so red can be reused.
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red[i];
  __syncthreads();
  return t;
}

// Single-barrier block sum into a caller-managed ping-pong slot (red holds 2 * (NT / 32) floats).
// Caller alternates slot = 0, 1 across consecutive reductions; the next reduction's barrier protects the previous slot.
template <int NT>
__device__ __forceinline__ float block_sum_s(float v, float* red_slot) {
  v = warp_sum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) red_slot[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red_slot[i];
  return t;
}

// Single-barrier 2-way block sum (two independent sums in one barrier). Caller alternates ping-pong slots.
template <int NT>
__device__ __forceinline__ float2 block_sum2_s(float v0, float v1, float2* red_slot) {
  v0 = warp_sum(v0);
  v1 = warp_sum(v1);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) red_slot[w] = make_float2(v0, v1);
  __syncthreads();
  float t0 = 0.f, t1 = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) {
    float2 r = red_slot[i];
    t0 += r.x;
    t1 += r.y;
  }
  return make_float2(t0, t1);
}

// 8-wide lane vector (two float4s): 128-bit uint4 load/store for bf16, two 128-bit float4s for fp32.
struct f4x2 {
  float4 a, b;
};

template <typename T> struct V8;
template <> struct V8<float> {
  static __device__ __forceinline__ f4x2 load(const float* p) {
    return {*reinterpret_cast<const float4*>(p), *reinterpret_cast<const float4*>(p + 4)};
  }
  static __device__ __forceinline__ void store(float* p, f4x2 v) {
    *reinterpret_cast<float4*>(p) = v.a;
    *reinterpret_cast<float4*>(p + 4) = v.b;
  }
};
template <> struct V8<__nv_bfloat16> {
  static __device__ __forceinline__ f4x2 load(const __nv_bfloat16* p) {
    uint4 u = *reinterpret_cast<const uint4*>(p);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.w));
    return {make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y)};
  }
  static __device__ __forceinline__ void store(__nv_bfloat16* p, f4x2 v) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v.a.x, v.a.y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v.a.z, v.a.w);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v.b.x, v.b.y);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v.b.z, v.b.w);
    uint4 u;
    u.x = *reinterpret_cast<unsigned*>(&b0);
    u.y = *reinterpret_cast<unsigned*>(&b1);
    u.z = *reinterpret_cast<unsigned*>(&b2);
    u.w = *reinterpret_cast<unsigned*>(&b3);
    *reinterpret_cast<uint4*>(p) = u;
  }
};
}  // namespace tdr
