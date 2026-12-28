// The MSA LayerNorm of the PWA kernels on register A-fragments (sm_90a): y = bf16(gamma * (x - mean) * rstd + beta) for the two rows a
// thread's fragments touch, computed from the raw msa rows. The inference gate passes (pwa_fwd3 / pwa_fwd64 / pwa_gate64) load msa and
// normalise it here, so the y tensor ln_vg would otherwise write ([S, N, 64]) never leaves the chip. Same formula and precision as ln_vg
// (bf16 in, fp32 statistics, bf16 out); the row sums add in another order, so an element can round to the other bf16 neighbour.
#pragma once
#include <torch/extension.h>
#include <cuda_bf16.h>

struct LnRows {            // the LayerNorm parameters (fp32 [64] each); unused when a kernel is given y itself
  const float* w = nullptr;
  const float* b = nullptr;
  float eps = 0.f;
};

// f[k-step * 4 + {row r, row r + 8, row r (k + 8), row r + 8 (k + 8)}]: bf16 pairs of columns k-step * 16 + {0, 8} + cq + {0, 1}, the RS
// operand of m64nXk16; the four lanes lane & 3 (cq = 2 (lane & 3)) hold a row between them.
__device__ __forceinline__ void ln_rows_frag(uint32_t (&f)[16], const LnRows& ln, int cq) {
  float x[2][16];
#pragma unroll
  for (int R = 0; R < 2; ++R)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t u = f[(k >> 1) * 4 + (k & 1) * 2 + R];
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      x[R][2 * k] = v.x; x[R][2 * k + 1] = v.y;
    }
#pragma unroll
  for (int R = 0; R < 2; ++R) {
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) s += x[R][e];
    s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
    const float mean = s * (1.f / 64.f);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) { x[R][e] -= mean; ss += x[R][e] * x[R][e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + ln.eps);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[R][e] *= rstd;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float2 g = __ldg(reinterpret_cast<const float2*>(ln.w + 8 * k + cq)), b = __ldg(reinterpret_cast<const float2*>(ln.b + 8 * k + cq));
#pragma unroll
    for (int R = 0; R < 2; ++R) {
      const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(g.x * x[R][2 * k] + b.x, g.y * x[R][2 * k + 1] + b.y));
      f[(k >> 1) * 4 + (k & 1) * 2 + R] = *reinterpret_cast<const uint32_t*>(&h);
    }
  }
}

// host side: the launchers' optional (lnw, lnb, eps); absent = the kernel is given y
inline LnRows ln_rows_args(const c10::optional<torch::Tensor>& lnw, const c10::optional<torch::Tensor>& lnb, double eps) {
  LnRows ln;
  TORCH_CHECK(lnw.has_value() == lnb.has_value(), "lnw and lnb go together");
  if (!lnw.has_value()) return ln;
  for (const auto* t : {&*lnw, &*lnb})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kFloat && t->is_contiguous() && t->numel() == 64, "LayerNorm parameters: fp32[64]");
  ln.w = lnw->data_ptr<float>(); ln.b = lnb->data_ptr<float>(); ln.eps = (float)eps;
  return ln;
}
