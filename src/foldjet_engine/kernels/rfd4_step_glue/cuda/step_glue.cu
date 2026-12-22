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

// ------------------------------------------------------------------------------------------------------------------------------------
// step_pre / step_post: the per-step statements of the native sampler OUTSIDE the trunk graph (about forty ATen launches of 1-3 us each).
//   step_pre   t = ts[step]; t_emb = [sin(t f), cos(t f)] (f_k = exp(-ln(1e4) k / (half - 1)), 256 wide) rounded once to bf16, written to
//              cond[:, 0:256] and cond[:, 256:512] (the Linear's input buffer) and to t512 [L, 512] (= cat(t_emb, t_emb), the pair
//              conditioning's input); x_ca / x_ll rounded to bf16 into seq[:, 0:3] / seq[:, 3:35]; the pair distance features
//              exp(-0.5 ((|x_i - x_j| - c_b) / w)^2), b < 30, rounded once to bf16 into pair[(i L + j), 0:30].  The columns beyond those are
//              never written by anybody: the buffers are zeroed once, not once per step.
//   step_post  dt = ts[step + 1] - ts[step]; x_ca += emit (v_ca dt); x_ca = emit > 0.5 ? x_ca - mean_emit(x_ca) : x_ca; x_ll += emit (v_ll dt)
//              (in place; one block: the mean over the tokens is a block reduction).
// fp32 arithmetic of torch's statements (centres as torch.linspace, width as a float scalar, expf / sinf / cosf, no fused multiply-add).
constexpr int NB = 30, HALF = 128;

__device__ __forceinline__ float centre(int b) {
  const float step = (3.0f - 0.1f) / (float)(NB - 1);
  return b < NB / 2 ? 0.1f + step * (float)b : 3.0f - step * (float)(NB - b - 1);
}

__global__ void __launch_bounds__(128) k_step_pre(const float* __restrict__ ts, int step, const float* __restrict__ xca, const float* __restrict__ xll,
                                                  bf16* __restrict__ seq, int S, bf16* __restrict__ cond, int C, bf16* __restrict__ t512,
                                                  bf16* __restrict__ pair, int P, int L, int pair_blocks, float width) {
  const int b = blockIdx.x;
  if (b < pair_blocks) {
    const int p = b * 128 + threadIdx.x;
    if (p >= L * L) return;
    const int i = p / L, j = p - i * L;
    const float dx = xca[3 * i] - xca[3 * j], dy = xca[3 * i + 1] - xca[3 * j + 1], dz = xca[3 * i + 2] - xca[3 * j + 2];
    const float d = sqrtf(dx * dx + dy * dy + dz * dz);
    bf16* o = pair + (int64_t)p * P;                       // P may be odd (107 in the model): scalar stores
#pragma unroll
    for (int c = 0; c < NB; ++c) {
      const float v = (d - centre(c)) / width;
      o[c] = __float2bfloat16_rn(expf(-0.5f * (v * v)));
    }
    return;
  }
  const int row = b - pair_blocks, k = threadIdx.x;
  const float t = ts[step];
  const float f = expf((-9.210340371976184f * (float)k) / (float)(HALF - 1));
  const float a = t * f;
  const bf16 s = __float2bfloat16_rn(sinf(a)), c = __float2bfloat16_rn(cosf(a));
  bf16* cr = cond + (int64_t)row * C;
  bf16* tr = t512 + (int64_t)row * 512;
  cr[k] = s; cr[HALF + k] = c; cr[256 + k] = s; cr[256 + HALF + k] = c;
  tr[k] = s; tr[HALF + k] = c; tr[256 + k] = s; tr[256 + HALF + k] = c;
  if (k < 3) seq[(int64_t)row * S + k] = __float2bfloat16_rn(xca[3 * row + k]);
  if (k < 32) seq[(int64_t)row * S + 3 + k] = __float2bfloat16_rn(xll[32 * row + k]);
}

__global__ void __launch_bounds__(1024) k_step_post(const float* __restrict__ ts, int step, float* __restrict__ xca, float* __restrict__ xll,
                                                    const bf16* __restrict__ vca, const bf16* __restrict__ vll, const float* __restrict__ emit,
                                                    int L, float inv_nb) {
  __shared__ float red[3][32];
  const float dt = ts[step + 1] - ts[step];
  const int tid = threadIdx.x;
  float acc[3] = {0.f, 0.f, 0.f};
  for (int i = tid; i < L; i += blockDim.x) {
    const float e = emit[i];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float x = xca[3 * i + c] + e * (__bfloat162float(vca[3 * i + c]) * dt);
      xca[3 * i + c] = x;
      acc[c] += x * e;
    }
  }
  for (int idx = tid; idx < L * 32; idx += blockDim.x) {
    const float e = emit[idx >> 5];
    xll[idx] = xll[idx] + e * (__bfloat162float(vll[idx]) * dt);
  }
#pragma unroll
  for (int c = 0; c < 3; ++c) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
    if ((tid & 31) == 0) red[c][tid >> 5] = acc[c];
  }
  __syncthreads();
  float mean[3];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float s = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) s += red[c][w];
    mean[c] = s * inv_nb;
  }
  for (int i = tid; i < L; i += blockDim.x) {
    if (emit[i] > 0.5f) {
#pragma unroll
      for (int c = 0; c < 3; ++c) xca[3 * i + c] -= mean[c];
    }
  }
}

void step_pre(torch::Tensor ts, int64_t step, torch::Tensor xca, torch::Tensor xll, torch::Tensor seq, torch::Tensor cond, torch::Tensor t512,
              torch::Tensor pair) {
  const int L = (int)xca.size(1), S = (int)seq.size(-1), C = (int)cond.size(-1), P = (int)pair.size(-1);
  TORCH_CHECK(xca.is_cuda() && xca.scalar_type() == torch::kFloat && xca.is_contiguous() && xca.numel() == 3 * L, "x_ca: contiguous fp32 [1, L, 3]");
  TORCH_CHECK(xll.scalar_type() == torch::kFloat && xll.is_contiguous() && xll.numel() == 32 * L, "x_ll: contiguous fp32 [1, L, 32]");
  TORCH_CHECK(ts.scalar_type() == torch::kFloat && ts.is_contiguous() && step >= 0 && step < ts.numel(), "ts: fp32 [steps + 1]");
  TORCH_CHECK(seq.scalar_type() == torch::kBFloat16 && seq.is_contiguous() && seq.numel() == (int64_t)L * S && S >= 35, "seq: contiguous bf16 [1, L, >= 35]");
  TORCH_CHECK(cond.scalar_type() == torch::kBFloat16 && cond.is_contiguous() && cond.numel() == (int64_t)L * C && C >= 512, "cond: contiguous bf16 [1, L, >= 512]");
  TORCH_CHECK(t512.scalar_type() == torch::kBFloat16 && t512.is_contiguous() && t512.numel() == (int64_t)L * 512, "t512: contiguous bf16 [1, L, 512]");
  TORCH_CHECK(pair.scalar_type() == torch::kBFloat16 && pair.is_contiguous() && pair.numel() == (int64_t)L * L * P && P >= NB, "pair: contiguous bf16 [1, L, L, >= 30]");
  const int pair_blocks = (L * L + 127) / 128;
  const float width = (float)((3.0 - 0.1) / (double)(NB - 1));
  k_step_pre<<<pair_blocks + L, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      ts.data_ptr<float>(), (int)step, xca.data_ptr<float>(), xll.data_ptr<float>(), reinterpret_cast<bf16*>(seq.data_ptr()), S,
      reinterpret_cast<bf16*>(cond.data_ptr()), C, reinterpret_cast<bf16*>(t512.data_ptr()), reinterpret_cast<bf16*>(pair.data_ptr()), P, L, pair_blocks,
      width);
}

void step_post(torch::Tensor ts, int64_t step, torch::Tensor xca, torch::Tensor xll, torch::Tensor vca, torch::Tensor vll, torch::Tensor emit,
               int64_t binder_len) {
  const int L = (int)xca.size(1);
  TORCH_CHECK(xca.scalar_type() == torch::kFloat && xca.is_contiguous() && xca.numel() == 3 * L && xll.scalar_type() == torch::kFloat &&
                  xll.is_contiguous() && xll.numel() == 32 * L, "x_ca / x_ll: contiguous fp32 [1, L, 3 / 32]");
  TORCH_CHECK(vca.scalar_type() == torch::kBFloat16 && vca.is_contiguous() && vca.numel() == 3 * L && vll.scalar_type() == torch::kBFloat16 &&
                  vll.is_contiguous() && vll.numel() == 32 * L, "v_ca / v_ll: contiguous bf16 [1, L, 3 / 32]");
  TORCH_CHECK(emit.scalar_type() == torch::kFloat && emit.is_contiguous() && emit.numel() == L, "emit: fp32 [1, L, 1]");
  TORCH_CHECK(ts.scalar_type() == torch::kFloat && step + 1 < ts.numel(), "ts: fp32 [steps + 1]");
  const float inv_nb = 1.0f / (float)std::max<int64_t>(binder_len, 1);
  k_step_post<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(ts.data_ptr<float>(), (int)step, xca.data_ptr<float>(), xll.data_ptr<float>(),
      reinterpret_cast<const bf16*>(vca.data_ptr()), reinterpret_cast<const bf16*>(vll.data_ptr()), emit.data_ptr<float>(), L, inv_nb);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_mod", &rms_mod);
  m.def("add_cast", &add_cast);
  m.def("step_pre", &step_pre);
  m.def("step_post", &step_post);
}
