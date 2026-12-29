// The atom <-> token transfers of BoltzGen's DiffusionModule step, as four row kernels (bf16 activations, fp32 sums):
//   enc_in:     q[a, i, :]  = q0[i, :] + r[a, i, :] Wr^T                      (r_to_q_trans: Linear(3, 128), no bias)
//   seg_mean:   x[a, t, :]  = mean_{i in token t} relu(h[a, i, :]) + s[t, :]    (atom_to_token_trans' ReLU, the token mean, + s_to_a)
//   gather_add: q[a, i, :]  = y[a, tok[i], :] + skip[a, i, :]                 (a_to_q_trans broadcast to the atoms, + the encoder's q)
//   pos_head:   p[a, i, :]  = LN(x[a, i, :]) Wp^T                             (atom_feat_to_atom_pos_update: LayerNorm(128), Linear(128, 3))
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {
using bf = __nv_bfloat16;

__device__ __forceinline__ float4 ld4(const bf* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st4(bf* p, float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned*>(&a);
  u.y = *reinterpret_cast<const unsigned*>(&b);
  *reinterpret_cast<uint2*>(p) = u;
}
// the fp32 stream's twins
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void st4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

// one warp per atom row; lane owns 4 of the 128 columns. OT: the stream's type (bf16, or fp32)
template <typename OT>
__global__ void enc_in_k(const float* __restrict__ r, const float* __restrict__ q0, const float* __restrict__ wr, OT* __restrict__ out, long rows, int M) {
  const long row = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31, i = row % M;
  const float r0 = r[row * 3], r1 = r[row * 3 + 1], r2 = r[row * 3 + 2];
  const float4 q = *reinterpret_cast<const float4*>(q0 + (long)i * 128 + lane * 4);
  float v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float* w = wr + (lane * 4 + e) * 3;
    v[e] += r0 * w[0] + r1 * w[1] + r2 * w[2];
  }
  st4(out + row * 128 + lane * 4, make_float4(v[0], v[1], v[2], v[3]));
}

// grid (tokens, samples), 192 threads x 4 columns
__global__ void seg_mean_k(const bf* __restrict__ h, const int* __restrict__ order, const int* __restrict__ off, const float* __restrict__ wtok,
                           const float* __restrict__ s, bf* __restrict__ out, int M, int L) {
  const int t = blockIdx.x, a = blockIdx.y, col = threadIdx.x * 4;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const bf* hb = h + (long)a * M * 768;
  for (int j = off[t]; j < off[t + 1]; ++j) {
    const float4 v = ld4(hb + (long)order[j] * 768 + col);
    acc.x += fmaxf(v.x, 0.f); acc.y += fmaxf(v.y, 0.f); acc.z += fmaxf(v.z, 0.f); acc.w += fmaxf(v.w, 0.f);
  }
  const float w = wtok[t];
  const float4 sv = *reinterpret_cast<const float4*>(s + (long)t * 768 + col);
  st4(out + ((long)a * L + t) * 768 + col, make_float4(acc.x * w + sv.x, acc.y * w + sv.y, acc.z * w + sv.z, acc.w * w + sv.w));
}

// y bf16 (the GEMM's output), skip / out: the stream (bf16, or fp32: the sum is then not rounded)
template <typename ST>
__global__ void gather_add_k(const bf* __restrict__ y, const int* __restrict__ tok, const ST* __restrict__ skip, ST* __restrict__ out, long rows, int M, int L) {
  const long row = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31, a = row / M, i = row % M, t = tok[i];
  float4 v = ld4(skip + row * 128 + lane * 4);
  if (t >= 0) {
    const float4 g = ld4(y + ((long)a * L + t) * 128 + lane * 4);
    v.x += g.x; v.y += g.y; v.z += g.z; v.w += g.w;
  }
  st4(out + row * 128 + lane * 4, v);
}

template <typename ST>
__global__ void pos_head_k(const ST* __restrict__ x, const float* __restrict__ wg, const float* __restrict__ bw, float* __restrict__ out, long rows, float eps) {
  const long row = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float4 v = ld4(x + row * 128 + lane * 4);
  float s = v.x + v.y + v.z + v.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s * (1.f / 128.f);
  v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
  float q = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float rstd = rsqrtf(q * (1.f / 128.f) + eps);
  float d[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float4 w = *reinterpret_cast<const float4*>(wg + k * 128 + lane * 4);
    d[k] = v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w;
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) {
#pragma unroll
    for (int o = 16; o; o >>= 1) d[k] += __shfl_xor_sync(0xffffffffu, d[k], o);
  }
  if (lane < 3) out[row * 3 + lane] = rstd * d[lane] + bw[lane];
}

inline int blocks(long rows) { return (int)((rows + 7) / 8); }  // 8 warps (256 threads) per block
}  // namespace

void enc_in(at::Tensor r, at::Tensor q0, at::Tensor wr, at::Tensor out) {
  const at::cuda::CUDAGuard gd(r.device());
  const long rows = r.size(0) * r.size(1);
  if (out.scalar_type() == at::kFloat)
    enc_in_k<float><<<blocks(rows), 256, 0, at::cuda::getCurrentCUDAStream()>>>(r.data_ptr<float>(), q0.data_ptr<float>(), wr.data_ptr<float>(),
                                                                                out.data_ptr<float>(), rows, (int)r.size(1));
  else
    enc_in_k<bf><<<blocks(rows), 256, 0, at::cuda::getCurrentCUDAStream()>>>(r.data_ptr<float>(), q0.data_ptr<float>(), wr.data_ptr<float>(),
                                                                             reinterpret_cast<bf*>(out.data_ptr()), rows, (int)r.size(1));
}
void seg_mean(at::Tensor h, at::Tensor order, at::Tensor off, at::Tensor wtok, at::Tensor s, at::Tensor out) {
  const at::cuda::CUDAGuard gd(h.device());
  const int A = h.size(0), M = h.size(1), L = s.size(0);
  seg_mean_k<<<dim3(L, A), 192, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const bf*>(h.data_ptr()), order.data_ptr<int>(), off.data_ptr<int>(),
                                                                       wtok.data_ptr<float>(), s.data_ptr<float>(), reinterpret_cast<bf*>(out.data_ptr()), M, L);
}
void gather_add(at::Tensor y, at::Tensor tok, at::Tensor skip, at::Tensor out) {
  const at::cuda::CUDAGuard gd(y.device());
  const long rows = skip.size(0) * skip.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const bf* yp = reinterpret_cast<const bf*>(y.data_ptr());
  if (skip.scalar_type() == at::kFloat)
    gather_add_k<float><<<blocks(rows), 256, 0, st>>>(yp, tok.data_ptr<int>(), skip.data_ptr<float>(), out.data_ptr<float>(), rows, (int)skip.size(1), (int)y.size(1));
  else
    gather_add_k<bf><<<blocks(rows), 256, 0, st>>>(yp, tok.data_ptr<int>(), reinterpret_cast<const bf*>(skip.data_ptr()), reinterpret_cast<bf*>(out.data_ptr()), rows, (int)skip.size(1), (int)y.size(1));
}
void pos_head(at::Tensor x, at::Tensor wg, at::Tensor bw, at::Tensor out, double eps) {
  const at::cuda::CUDAGuard gd(x.device());
  const long rows = x.size(0) * x.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == at::kFloat)
    pos_head_k<float><<<blocks(rows), 256, 0, st>>>(x.data_ptr<float>(), wg.data_ptr<float>(), bw.data_ptr<float>(), out.data_ptr<float>(), rows, (float)eps);
  else
    pos_head_k<bf><<<blocks(rows), 256, 0, st>>>(reinterpret_cast<const bf*>(x.data_ptr()), wg.data_ptr<float>(), bw.data_ptr<float>(), out.data_ptr<float>(), rows, (float)eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("enc_in", &enc_in);
  m.def("seg_mean", &seg_mean);
  m.def("gather_add", &gather_add);
  m.def("pos_head", &pos_head);
}
