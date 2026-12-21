// Residual add + LayerNorm + cast of the ESM-IF1 decoder step, one warp per row, one launch:
//   x <- x + delta      (fp32 stream, in place; delta fp32 or bf16; skipped when there is no delta)
//   y  = LayerNorm(x) * w + b   (fp32 statistics, two-pass; y fp32 or bf16, round to nearest even)
// Replaces the add, the layer-norm and the autocast cast launches of the unfused step.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kMaxChunks = 8;  // float4 chunks per lane: D <= 1024

template <bool kDeltaBf16, bool kOutBf16>
__global__ void add_ln_k(float* __restrict__ x, const void* __restrict__ delta, const float* __restrict__ w, const float* __restrict__ b,
                         void* __restrict__ y, long rows, int d, float eps, bool has_delta) {
  const int lane = threadIdx.x & 31;
  const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int chunks = d >> 2;
  float4 v[kMaxChunks];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < kMaxChunks; ++k) {
    const int c = lane + 32 * k;
    if (c < chunks) {
      float4 a = reinterpret_cast<const float4*>(x + row * d)[c];
      if (has_delta) {
        float4 t;
        if (kDeltaBf16) {
          const uint2 u = reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(delta) + row * d)[c];
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
          t = make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
          t = reinterpret_cast<const float4*>(static_cast<const float*>(delta) + row * d)[c];
        }
        a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w;
        reinterpret_cast<float4*>(x + row * d)[c] = a;
      }
      v[k] = a;
      s += a.x + a.y + a.z + a.w;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / d;
  float q = 0.f;
#pragma unroll
  for (int k = 0; k < kMaxChunks; ++k) {
    if (lane + 32 * k < chunks) {
      const float a = v[k].x - mean, bb = v[k].y - mean, c = v[k].z - mean, e = v[k].w - mean;
      q += a * a + bb * bb + c * c + e * e;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float rstd = rsqrtf(q / d + eps);
#pragma unroll
  for (int k = 0; k < kMaxChunks; ++k) {
    const int c = lane + 32 * k;
    if (c < chunks) {
      const float4 g = reinterpret_cast<const float4*>(w)[c], h = reinterpret_cast<const float4*>(b)[c];
      const float o0 = (v[k].x - mean) * rstd * g.x + h.x, o1 = (v[k].y - mean) * rstd * g.y + h.y;
      const float o2 = (v[k].z - mean) * rstd * g.z + h.z, o3 = (v[k].w - mean) * rstd * g.w + h.w;
      if (kOutBf16) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(o0, o1), hi = __floats2bfloat162_rn(o2, o3);
        uint2 u;
        u.x = *reinterpret_cast<const unsigned*>(&lo);
        u.y = *reinterpret_cast<const unsigned*>(&hi);
        reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(y) + row * d)[c] = u;
      } else {
        reinterpret_cast<float4*>(static_cast<float*>(y) + row * d)[c] = make_float4(o0, o1, o2, o3);
      }
    }
  }
}

template <bool DB, bool OB>
void launch(at::Tensor& x, const void* delta, const at::Tensor& w, const at::Tensor& b, at::Tensor& y, float eps, bool has_delta, int warps) {
  const long rows = x.size(0);
  const int d = x.size(1);
  add_ln_k<DB, OB><<<(rows + warps - 1) / warps, warps * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), delta, w.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr(), rows, d, eps, has_delta);
}

}  // namespace

// x [M, D] fp32 contiguous (updated in place when delta is given), delta [M, D] fp32 / bf16 contiguous or an empty tensor, w, b [D] fp32.
at::Tensor add_layernorm(at::Tensor x, at::Tensor delta, at::Tensor w, at::Tensor b, double eps, bool out_bf16, int64_t warps) {
  TORCH_CHECK(warps >= 1 && warps <= 32, "warps per block: 1..32");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 2, "x: contiguous fp32 [M, D]");
  const int d = x.size(1);
  TORCH_CHECK(d % 4 == 0 && d <= 32 * 4 * kMaxChunks, "D must be a multiple of 4 and at most 1024");
  TORCH_CHECK(w.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat && w.is_contiguous() && b.is_contiguous(), "w, b: contiguous fp32");
  const c10::cuda::CUDAGuard guard(x.device());
  const bool has = delta.numel() > 0;
  bool dbf = false;
  if (has) {
    TORCH_CHECK(delta.is_contiguous() && delta.sizes() == x.sizes(), "delta: contiguous, the shape of x");
    TORCH_CHECK(delta.scalar_type() == at::kFloat || delta.scalar_type() == at::kBFloat16, "delta: fp32 / bf16");
    dbf = delta.scalar_type() == at::kBFloat16;
  }
  at::Tensor y = at::empty(x.sizes(), x.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  const void* dp = has ? delta.data_ptr() : nullptr;
  if (dbf) { if (out_bf16) launch<true, true>(x, dp, w, b, y, (float)eps, has, (int)warps); else launch<true, false>(x, dp, w, b, y, (float)eps, has, (int)warps); }
  else { if (out_bf16) launch<false, true>(x, dp, w, b, y, (float)eps, has, (int)warps); else launch<false, false>(x, dp, w, b, y, (float)eps, has, (int)warps); }
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_layernorm", &add_layernorm, "x += delta; y = LayerNorm(x) in the dtype asked, one launch", py::arg("x"), py::arg("delta"), py::arg("w"),
        py::arg("b"), py::arg("eps"), py::arg("out_bf16"), py::arg("warps") = 1);
}
