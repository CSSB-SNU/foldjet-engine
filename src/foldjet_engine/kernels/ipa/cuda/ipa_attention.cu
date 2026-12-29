// Invariant point attention (modules/ipa.py), hand-written CUDA: ONE source built for H100 (sm_90a, `ipa_attention_sm90`) by
// kernels/ipa/cuda/__init__.py.
//
//   fwd   attn[b, q, k, h] = softmax_k( logit_scale * ( sw <q_s, k_s> + w_h (<q_p, k_p> - |q_p|^2/2 - |k_p|^2/2)
//                                                       + bias[b, q, k, h] - 1e5 (1 - m_q m_k) ) )
//   bwd   dl[b, q, k, h]   = logit_scale * attn (d_attn - sum_k attn d_attn)
//
// The point term is AF2's -0.5 w_h sum_p |q_p - k_p|^2 written as the bilinear form (kernels/ipa/common.py), so a (query, key) pair costs
// two dot products over the packed features and no [L, L, H, P] tensor is ever built. Everything is fp32: the cancellation in
// <q, k> - |q|^2/2 - |k|^2/2 is the whole point term, and a TF32 dot would throw it away.
//
// One block per (batch, head, query): 256 threads, the query's packed features staged in shared memory once, each thread holding its own
// keys' logits in registers (kKeysPerThread), so the softmax is two block reductions and ONE global write of the row. The key features are
// read straight from L2 (one head's are a few tens of KB).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kKeysPerThread = 8;  // 256 * 8 = 2048 keys a block (the module refuses longer)
constexpr int kMaxFeat = 128;      // d_hidden + 3 * n_point_qk, staged in shared memory

__device__ __forceinline__ float warp_reduce_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// A block-wide reduction over kThreads / 32 warps; `scratch` holds one float a warp.
template <bool kMax>
__device__ __forceinline__ float block_reduce(float v, float* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = kMax ? warp_reduce_max(v) : warp_reduce_sum(v);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float out = (threadIdx.x < (kThreads / 32)) ? scratch[threadIdx.x] : (kMax ? -FLT_MAX : 0.0f);
  if (warp == 0) out = kMax ? warp_reduce_max(out) : warp_reduce_sum(out);
  if (threadIdx.x == 0) scratch[0] = out;
  __syncthreads();
  out = scratch[0];
  __syncthreads();
  return out;
}

__global__ __launch_bounds__(kThreads) void ipa_attn_fwd_k(const float* __restrict__ qf, const float* __restrict__ kf,
                                                           const float* __restrict__ bias, const float* __restrict__ maskf,
                                                           const float* __restrict__ wh, float* __restrict__ attn, int B, int H, int L,
                                                           int C, int J, float sw, float scale) {
  const int bh = blockIdx.x;          // batch * H + head
  const int q = blockIdx.y;           // query token
  const int b = bh / H, h = bh - b * H;
  const int F = C + J;

  extern __shared__ float smem[];
  float* qs = smem;                   // [F] the query's packed features
  float* scratch = smem + F;          // [kThreads / 32]

  const float* qrow = qf + ((size_t)(b * H + h) * L + q) * F;
  for (int f = threadIdx.x; f < F; f += kThreads) qs[f] = qrow[f];
  __syncthreads();

  const float w = wh[h];
  float qn = 0.0f;
  for (int j = 0; j < J; ++j) qn += qs[C + j] * qs[C + j];
  const float qterm = -0.5f * w * qn;
  const float mq = maskf[b * L + q];

  float lg[kKeysPerThread];
  float mx = -FLT_MAX;
#pragma unroll
  for (int t = 0; t < kKeysPerThread; ++t) {
    const int k = t * kThreads + threadIdx.x;
    if (k >= L) {
      lg[t] = -FLT_MAX;
      continue;
    }
    const float* krow = kf + ((size_t)(b * H + h) * L + k) * F;
    float ds = 0.0f, dp = 0.0f, kn = 0.0f;
    for (int c = 0; c < C; ++c) ds += qs[c] * __ldg(krow + c);
    for (int j = 0; j < J; ++j) {
      const float kv = __ldg(krow + C + j);
      dp += qs[C + j] * kv;
      kn += kv * kv;
    }
    float v = sw * ds + w * (dp - 0.5f * kn) + qterm;
    v += __ldg(bias + (((size_t)(b * L + q) * L + k) * H + h));
    v += -1e5f * (1.0f - mq * __ldg(maskf + b * L + k));
    lg[t] = v * scale;
    mx = fmaxf(mx, lg[t]);
  }

  mx = block_reduce<true>(mx, scratch);
  float sum = 0.0f;
#pragma unroll
  for (int t = 0; t < kKeysPerThread; ++t) {
    const int k = t * kThreads + threadIdx.x;
    if (k >= L) continue;
    lg[t] = expf(lg[t] - mx);
    sum += lg[t];
  }
  sum = block_reduce<false>(sum, scratch);
  const float inv = 1.0f / sum;
#pragma unroll
  for (int t = 0; t < kKeysPerThread; ++t) {
    const int k = t * kThreads + threadIdx.x;
    if (k >= L) continue;
    attn[((size_t)(b * L + q) * L + k) * H + h] = lg[t] * inv;
  }
}

__global__ __launch_bounds__(kThreads) void ipa_attn_bwd_k(const float* __restrict__ attn, const float* __restrict__ dattn,
                                                           float* __restrict__ dl, int B, int H, int L, float scale) {
  const int bh = blockIdx.x;
  const int q = blockIdx.y;
  const int b = bh / H, h = bh - b * H;
  extern __shared__ float smem[];

  float a[kKeysPerThread], da[kKeysPerThread];
  float dot = 0.0f;
#pragma unroll
  for (int t = 0; t < kKeysPerThread; ++t) {
    const int k = t * kThreads + threadIdx.x;
    if (k >= L) continue;
    const size_t idx = ((size_t)(b * L + q) * L + k) * H + h;
    a[t] = attn[idx];
    da[t] = dattn[idx];
    dot += a[t] * da[t];
  }
  dot = block_reduce<false>(dot, smem);
#pragma unroll
  for (int t = 0; t < kKeysPerThread; ++t) {
    const int k = t * kThreads + threadIdx.x;
    if (k >= L) continue;
    dl[((size_t)(b * L + q) * L + k) * H + h] = scale * a[t] * (da[t] - dot);
  }
}

void check_f32(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), "ipa_attention: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == at::kFloat, "ipa_attention: ", name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), "ipa_attention: ", name, " must be contiguous");
}

}  // namespace

at::Tensor forward(at::Tensor qf, at::Tensor kf, at::Tensor bias, at::Tensor maskf, at::Tensor w, int64_t d_hidden, double scalar_weight,
                   double logit_scale) {
  check_f32(qf, "qf");
  check_f32(kf, "kf");
  check_f32(bias, "bias");
  check_f32(maskf, "mask");
  check_f32(w, "w");
  TORCH_CHECK(qf.dim() == 4 && kf.sizes() == qf.sizes(), "ipa_attention: qf / kf must be [B, H, L, F]");
  const int B = (int)qf.size(0), H = (int)qf.size(1), L = (int)qf.size(2), F = (int)qf.size(3);
  const int C = (int)d_hidden, J = F - C;
  TORCH_CHECK(C > 0 && J > 0 && F <= kMaxFeat, "ipa_attention: d_hidden + 3 n_point_qk must be in (0, ", kMaxFeat, "]");
  TORCH_CHECK(L <= kThreads * kKeysPerThread, "ipa_attention: the kernel takes L <= ", kThreads * kKeysPerThread);
  TORCH_CHECK(bias.dim() == 4 && bias.size(0) == B && bias.size(1) == L && bias.size(2) == L && bias.size(3) == H,
              "ipa_attention: bias must be [B, L, L, H]");
  TORCH_CHECK(w.numel() == H && maskf.numel() == (int64_t)B * L, "ipa_attention: w [H] and mask [B, L]");

  at::Tensor attn = at::empty({B, L, L, H}, qf.options());
  const at::cuda::CUDAGuard guard(qf.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const size_t smem = (size_t)(F + kThreads / 32) * sizeof(float);
  ipa_attn_fwd_k<<<dim3(B * H, L), kThreads, smem, stream>>>(qf.data_ptr<float>(), kf.data_ptr<float>(), bias.data_ptr<float>(),
                                                             maskf.data_ptr<float>(), w.data_ptr<float>(), attn.data_ptr<float>(), B, H, L,
                                                             C, J, (float)scalar_weight, (float)logit_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return attn;
}

at::Tensor backward(at::Tensor attn, at::Tensor dattn, double logit_scale) {
  check_f32(attn, "attn");
  check_f32(dattn, "d_attn");
  TORCH_CHECK(attn.dim() == 4 && dattn.sizes() == attn.sizes(), "ipa_attention backward: attn / d_attn must be [B, L, L, H]");
  const int B = (int)attn.size(0), L = (int)attn.size(1), H = (int)attn.size(3);
  TORCH_CHECK(L <= kThreads * kKeysPerThread, "ipa_attention backward: the kernel takes L <= ", kThreads * kKeysPerThread);
  at::Tensor dl = at::empty_like(attn);
  const at::cuda::CUDAGuard guard(attn.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const size_t smem = (size_t)(kThreads / 32) * sizeof(float);
  ipa_attn_bwd_k<<<dim3(B * H, L), kThreads, smem, stream>>>(attn.data_ptr<float>(), dattn.data_ptr<float>(), dl.data_ptr<float>(), B, H, L,
                                                             (float)logit_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dl;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "IPA attention: fused logits (scalar dot, point bilinear form, pair bias, mask, scale) and softmax",
        py::arg("qf"), py::arg("kf"), py::arg("bias"), py::arg("maskf"), py::arg("w"), py::arg("d_hidden"), py::arg("scalar_weight"),
        py::arg("logit_scale"));
  m.def("backward", &backward, "IPA attention: the gradient of the scaled logits from attn and d_attn", py::arg("attn"), py::arg("dattn"),
        py::arg("logit_scale"));
}
