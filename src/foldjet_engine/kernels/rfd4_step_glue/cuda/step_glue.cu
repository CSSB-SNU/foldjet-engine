// step_glue.cu -- the pair-track statements around the RFD4 trunk in the native sampler's step, H100 (any sm_80+; plain CUDA).
//
//   rms_mod:  y[r, :] = rmsnorm(x[r, :]) * w, then (with gamma / beta) y = y * gamma[r / L, :] + beta[r / L, :]   (r = (b i) L + j,
//             so r / L = b N + i: the per-token modulation of the pair row i)
//             x bf16 [R, D]; w, gamma, beta bf16 (the parameters / AdaLN outputs of the autocast Linears); fp32 inside, ONE rounding
//             to the outputs: out16 bf16 (the trunk graph's input buffer) and optionally out32 fp32 (the state the recycles add to).
//             PyTorch under bf16 autocast runs it as: cast x to fp32, rms_norm (fp32 out), fp32 * gamma, + beta, copy into the graph's
//             bf16 buffer: five kernels over [R, D] (16 + 22 + 31 + 31 + 11 us at R = 16384, D = 384) against one of ~9 us.
//   add_cast: out16[r, :] = bf16(a32[r, :] + float(b16[r, :]))  (the recycle's  z_init + z_cycle(z)  written straight into the graph's
//             input: PyTorch makes the fp32 sum, then a contiguous copy, then the cast copy into the buffer).
// Memory-bound row kernels: one warp per row, 16-byte vectors, no shared memory.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

DEVI void unpack8(const uint4& v, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    float2 t = __bfloat1622float2(h[e]);
    f[2 * e] = t.x;
    f[2 * e + 1] = t.y;
  }
}

DEVI uint4 pack8(const float* f) {
  uint4 v;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) h[e] = __floats2bfloat162_rn(f[2 * e], f[2 * e + 1]);
  return v;
}

constexpr int MAXV = 16;  // 16-byte vectors per lane: D <= 32 * 16 * 8 = 4096

template <int KV, bool MOD, bool OUT32>
__global__ void __launch_bounds__(256) k_rms_mod(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ gamma,
                                                 const bf16* __restrict__ beta, bf16* __restrict__ out16, float* __restrict__ out32,
                                                 int64_t rows, int D, int L, float eps) {
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int V = D / 8;
  float v[KV][8];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < KV; ++k) {
    const int c = lane + 32 * k;
    if (c < V) {
      unpack8(*reinterpret_cast<const uint4*>(x + row * D + c * 8), v[k]);
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += v[k][e] * v[k][e];
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(ss / (float)D + eps);
  const int64_t g = MOD ? row / L : 0;
#pragma unroll
  for (int k = 0; k < KV; ++k) {
    const int c = lane + 32 * k;
    if (c < V) {
      float wf[8], o[8];
      unpack8(*reinterpret_cast<const uint4*>(w + c * 8), wf);
      if (MOD) {
        float gf[8], bf_[8];
        unpack8(*reinterpret_cast<const uint4*>(gamma + g * D + c * 8), gf);
        unpack8(*reinterpret_cast<const uint4*>(beta + g * D + c * 8), bf_);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = ((v[k][e] * rs) * wf[e]) * gf[e] + bf_[e];
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = (v[k][e] * rs) * wf[e];
      }
      if (OUT32) {
        float4* p = reinterpret_cast<float4*>(out32 + row * D + c * 8);
        p[0] = make_float4(o[0], o[1], o[2], o[3]);
        p[1] = make_float4(o[4], o[5], o[6], o[7]);
      }
      *reinterpret_cast<uint4*>(out16 + row * D + c * 8) = pack8(o);
    }
  }
}

__global__ void k_add_cast(const float* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ out, int64_t vectors) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < vectors; i += (int64_t)gridDim.x * blockDim.x) {
    float fa[8], fb[8];
    const float4* pa = reinterpret_cast<const float4*>(a + i * 8);
    float4 a0 = pa[0], a1 = pa[1];
    fa[0] = a0.x; fa[1] = a0.y; fa[2] = a0.z; fa[3] = a0.w; fa[4] = a1.x; fa[5] = a1.y; fa[6] = a1.z; fa[7] = a1.w;
    unpack8(*reinterpret_cast<const uint4*>(b + i * 8), fb);
#pragma unroll
    for (int e = 0; e < 8; ++e) fa[e] = fa[e] + fb[e];
    *reinterpret_cast<uint4*>(out + i * 8) = pack8(fa);
  }
}

// x [R, D] bf16, w [D] bf16, gamma / beta [R / L, D] bf16 or empty (no modulation), out16 [R, D] bf16, out32 [R, D] fp32 or empty
void rms_mod(torch::Tensor x, torch::Tensor w, torch::Tensor gamma, torch::Tensor beta, torch::Tensor out16, torch::Tensor out32, int64_t L,
             double eps) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x: contiguous bf16 [R, D]");
  const int64_t R = x.size(0);
  const int D = (int)x.size(1);
  TORCH_CHECK(D % 8 == 0 && D <= 32 * MAXV * 8, "D must be a multiple of 8, at most 4096");
  TORCH_CHECK(w.scalar_type() == torch::kBFloat16 && w.is_contiguous() && w.numel() == D, "w: contiguous bf16 [D]");
  TORCH_CHECK(out16.scalar_type() == torch::kBFloat16 && out16.is_contiguous() && out16.numel() == R * D, "out16: contiguous bf16, R D elements");
  const bool mod = gamma.numel() > 0, o32 = out32.numel() > 0;
  if (mod) {
    TORCH_CHECK(L > 0 && R % L == 0 && gamma.scalar_type() == torch::kBFloat16 && beta.scalar_type() == torch::kBFloat16 &&
                    gamma.is_contiguous() && beta.is_contiguous() && gamma.numel() == (R / L) * D && beta.numel() == (R / L) * D,
                "gamma / beta: contiguous bf16 [R / L, D]");
  }
  if (o32) TORCH_CHECK(out32.scalar_type() == torch::kFloat && out32.is_contiguous() && out32.numel() == R * D, "out32: contiguous fp32, R D elements");
  const int threads = 256;
  const unsigned blocks = (unsigned)((R + 7) / 8);
  auto stream = at::cuda::getCurrentCUDAStream();
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  const bf16* wp = reinterpret_cast<const bf16*>(w.data_ptr());
  const bf16* gp = mod ? reinterpret_cast<const bf16*>(gamma.data_ptr()) : nullptr;
  const bf16* bp = mod ? reinterpret_cast<const bf16*>(beta.data_ptr()) : nullptr;
  bf16* o16 = reinterpret_cast<bf16*>(out16.data_ptr());
  float* o32p = o32 ? out32.data_ptr<float>() : nullptr;
#define LAUNCH1(K, M, O) k_rms_mod<K, M, O><<<blocks, threads, 0, stream>>>(xp, wp, gp, bp, o16, o32p, R, D, (int)L, (float)eps)
#define LAUNCH(M, O) do { const int V = D / 8; if (V <= 64) LAUNCH1(2, M, O); else if (V <= 128) LAUNCH1(4, M, O); else if (V <= 256) LAUNCH1(8, M, O); else LAUNCH1(16, M, O); } while (0)
  if (mod && o32) LAUNCH(true, true);
  else if (mod) LAUNCH(true, false);
  else if (o32) LAUNCH(false, true);
  else LAUNCH(false, false);
#undef LAUNCH
}

void add_cast(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
  TORCH_CHECK(a.is_cuda() && a.scalar_type() == torch::kFloat && a.is_contiguous(), "a: contiguous fp32");
  TORCH_CHECK(b.scalar_type() == torch::kBFloat16 && b.is_contiguous() && b.numel() == a.numel(), "b: contiguous bf16, a's size");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.numel() == a.numel() && a.numel() % 8 == 0,
              "out: contiguous bf16, a's size (a multiple of 8)");
  const int64_t vectors = a.numel() / 8;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, a.get_device());
  const int64_t blocks = std::min<int64_t>((vectors + 255) / 256, (int64_t)sms * 8);
  k_add_cast<<<(unsigned)blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      a.data_ptr<float>(), reinterpret_cast<const bf16*>(b.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), vectors);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_mod", &rms_mod);
  m.def("add_cast", &add_cast);
}
