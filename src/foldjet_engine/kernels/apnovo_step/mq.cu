// AlphaProtein-Novo denoiser step: the modulation kernel with the conditioning bias folded in (its own extension: step.cu stays as it was).
//
//   mod_ln_bias   act += delta (in place, optional);  h = sigmoid(m[:, off:off+C] + bias[off:off+C]) * LN(act) + (m[:, off+C:off+2C] + bias[off+C:off+2C])
//
// ``m`` is the plain product ``qhat @ W`` of the conditioning modulation (one batched GEMM over all blocks, no C input): the fp32 sum ``acc + bias`` that
// ``baddbmm`` / the cuBLAS epilogue made is formed here, per element, from the same two fp32 values (the same single rounding), so ``h`` equals what
// ``step.cu``'s ``mod_ln`` gives on the biased product. Everything else is ``mod_ln_k`` of step.cu, line for line.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

template <int CH>
__global__ void mod_ln_b_k(float* __restrict__ act, const float* __restrict__ delta, const float* __restrict__ m, const float* __restrict__ bias, float* __restrict__ h,
                           long rows, int c, long m_stride, bool has_delta) {
  const int lane = threadIdx.x & 31;
  const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int chunks = c >> 2;
  const float* mr = m + row * m_stride;
  float4 v[CH], sc[CH], bi[CH], dl[CH];
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      v[k] = reinterpret_cast<const float4*>(act + row * c)[i];
      if (has_delta) dl[k] = reinterpret_cast<const float4*>(delta + row * c)[i];
      sc[k] = reinterpret_cast<const float4*>(mr)[i];
      bi[k] = reinterpret_cast<const float4*>(mr + c)[i];
      const float4 bs = reinterpret_cast<const float4*>(bias)[i], bb = reinterpret_cast<const float4*>(bias + c)[i];
      sc[k].x = __fadd_rn(sc[k].x, bs.x); sc[k].y = __fadd_rn(sc[k].y, bs.y); sc[k].z = __fadd_rn(sc[k].z, bs.z); sc[k].w = __fadd_rn(sc[k].w, bs.w);
      bi[k].x = __fadd_rn(bi[k].x, bb.x); bi[k].y = __fadd_rn(bi[k].y, bb.y); bi[k].z = __fadd_rn(bi[k].z, bb.z); bi[k].w = __fadd_rn(bi[k].w, bb.w);
    }
  }
  float s = 0.f, s2 = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      float4 a = v[k];
      if (has_delta) {
        const float4 t = dl[k];
        a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w;
        reinterpret_cast<float4*>(act + row * c)[i] = a;
        v[k] = a;
      }
      s += (a.x + a.y) + (a.z + a.w);
      s2 += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  }
  const float mean = s / c;
  const float var = fmaxf(s2 / c - mean * mean, 0.f);
  const float rstd = rsqrtf(var + 1e-5f);
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      float4 o;
      o.x = sigm(sc[k].x) * ((v[k].x - mean) * rstd) + bi[k].x;
      o.y = sigm(sc[k].y) * ((v[k].y - mean) * rstd) + bi[k].y;
      o.z = sigm(sc[k].z) * ((v[k].z - mean) * rstd) + bi[k].z;
      o.w = sigm(sc[k].w) * ((v[k].w - mean) * rstd) + bi[k].w;
      reinterpret_cast<float4*>(h + row * c)[i] = o;
    }
  }
}

template <int CH>
void launch(at::Tensor& act, const float* delta, const at::Tensor& m, const at::Tensor& bias, int64_t off, at::Tensor& h, long rows, int c, bool has, int warps) {
  mod_ln_b_k<CH><<<(rows + warps - 1) / warps, warps * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      act.data_ptr<float>(), delta, m.data_ptr<float>() + off, bias.data_ptr<float>() + off, h.data_ptr<float>(), rows, c, m.stride(0), has);
}

}  // namespace

// act [R, C] fp32 (updated in place when delta is given), delta [R, C] fp32 or empty, m [R, >= off + 2C] fp32, bias [>= off + 2C] fp32 contiguous.
at::Tensor mod_ln_bias(at::Tensor act, at::Tensor delta, at::Tensor m, at::Tensor bias, int64_t off, int64_t warps) {
  TORCH_CHECK(act.is_cuda() && act.scalar_type() == at::kFloat && act.is_contiguous() && act.dim() == 2, "act: contiguous fp32 [R, C]");
  const int c = act.size(1);
  const long rows = act.size(0);
  TORCH_CHECK(c % 4 == 0 && c <= 1024, "C: a multiple of 4, at most 1024");
  TORCH_CHECK(m.scalar_type() == at::kFloat && m.dim() == 2 && m.size(0) == rows && m.stride(1) == 1 && m.size(1) >= off + 2 * c, "m: fp32 [R, >= off + 2C]");
  TORCH_CHECK(m.stride(0) % 4 == 0 && off % 4 == 0 && (reinterpret_cast<uintptr_t>(m.data_ptr()) % 16) == 0, "m: 16-byte aligned rows");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() >= off + 2 * c && (reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16) == 0, "bias: contiguous fp32, 16-byte aligned");
  TORCH_CHECK(warps >= 1 && warps <= 32, "warps per block: 1..32");
  const bool has = delta.numel() > 0;
  if (has) TORCH_CHECK(delta.scalar_type() == at::kFloat && delta.is_contiguous() && delta.sizes() == act.sizes(), "delta: contiguous fp32, the shape of act");
  const c10::cuda::CUDAGuard guard(act.device());
  at::Tensor h = at::empty(act.sizes(), act.options());
  const float* dp = has ? delta.data_ptr<float>() : nullptr;
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch<1>(act, dp, m, bias, off, h, rows, c, has, warps);
  else if (ch <= 2) launch<2>(act, dp, m, bias, off, h, rows, c, has, warps);
  else if (ch <= 4) launch<4>(act, dp, m, bias, off, h, rows, c, has, warps);
  else launch<8>(act, dp, m, bias, off, h, rows, c, has, warps);
  return h;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mod_ln_bias", &mod_ln_bias, "mod_ln with the conditioning bias added to the modulation columns", py::arg("act"), py::arg("delta"), py::arg("m"), py::arg("bias"), py::arg("off"), py::arg("warps") = 1);
}
