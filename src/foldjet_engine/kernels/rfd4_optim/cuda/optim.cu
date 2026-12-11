// Fused GroupedMuon step pieces for the RFD4 optimizer graph (H100). Same arithmetic as upstream's ``GroupedMuon.step`` in the
// graph of foldjet.design.rfd4_optim, in two passes instead of ~14:
//   muon_prep : g = keep ? grad * clip_factor : 0 ; momentum += (g - momentum) * (on (1-m)) ; update = lerp(g, momentum, m) ->
//               bf16 into the stacked Newton-Schulz input ; grad = 0   (the NaN select, the clip, the momentum, the stack, the cast, the zeroing)
//   muon_apply: p = p * (1 - rate wd on) ; p += orthogonalized * (-rate ratio on)   (reads the Newton-Schulz output as it is, transposed or not)
// Every product and sum is a separate IEEE operation (no contraction), in the order of the torch ops they replace.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void k_prep(const int64_t* __restrict__ gp, const int64_t* __restrict__ bp, __nv_bfloat16* __restrict__ out, long n4,
                       float m, float omm, int nesterov, const float* __restrict__ on_p, const float* __restrict__ fac_p, int zero) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const int t = blockIdx.y;
  float4* g4 = reinterpret_cast<float4*>(gp[t]);
  float4* b4 = reinterpret_cast<float4*>(bp[t]);
  const float on = *on_p, fac = *fac_p, c1 = __fmul_rn(on, omm);
  const bool keep = on != 0.f;
  float4 g = g4[i], b = b4[i];
  float gv[4] = {g.x, g.y, g.z, g.w}, bv[4] = {b.x, b.y, b.z, b.w}, u[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float gg = keep ? __fmul_rn(gv[k], fac) : 0.f;
    const float change = __fmul_rn(__fsub_rn(gg, bv[k]), c1);
    const float nb = __fadd_rn(bv[k], change);
    bv[k] = nb;
    if (nesterov) {
      const float d = __fsub_rn(nb, gg);
      u[k] = (m < 0.5f) ? __fadd_rn(gg, __fmul_rn(m, d)) : __fsub_rn(nb, __fmul_rn(d, __fsub_rn(1.f, m)));
    } else {
      u[k] = nb;
    }
  }
  b4[i] = make_float4(bv[0], bv[1], bv[2], bv[3]);
  if (zero) g4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + (long)t * n4 * 4 + i * 4);
  o2[0] = __floats2bfloat162_rn(u[0], u[1]);
  o2[1] = __floats2bfloat162_rn(u[2], u[3]);
}

// 32 x 32 tile of one [M, N] parameter; `orth` is [N, M] row-major when tr (the transposed Newton-Schulz result), else [M, N].
__global__ void k_apply(const int64_t* __restrict__ pp, const __nv_bfloat16* __restrict__ orth, int M, int N, int tr,
                        const float* __restrict__ on_p, const float* __restrict__ rate_p, float wd, float ratio) {
  __shared__ float tile[32][33];
  const int t = blockIdx.z;
  float* p = reinterpret_cast<float*>(pp[t]);
  const __nv_bfloat16* o = orth + (long)t * M * N;
  const int j0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
  const float on = *on_p, rate = *rate_p;
  const float decay = __fsub_rn(1.f, __fmul_rn(__fmul_rn(rate, wd), on));
  const float coef = __fmul_rn(__fmul_rn(-rate, ratio), on);
  if (tr) {  // tile[jj][ii] = orth[(j0 + jj) * M + i0 + ii], read along ii (= i, the contiguous axis of orth)
    for (int r = threadIdx.y; r < 32; r += 8) {
      const int jj = r, ii = threadIdx.x;
      tile[jj][ii] = (j0 + jj < N && i0 + ii < M) ? __bfloat162float(o[(long)(j0 + jj) * M + i0 + ii]) : 0.f;
    }
    __syncthreads();
  }
  for (int r = threadIdx.y; r < 32; r += 8) {
    const int i = i0 + r, j = j0 + threadIdx.x;
    if (i < M && j < N) {
      const float u = tr ? tile[threadIdx.x][r] : __bfloat162float(o[(long)i * N + j]);
      float v = __fmul_rn(p[(long)i * N + j], decay);
      v = __fadd_rn(v, __fmul_rn(u, coef));
      p[(long)i * N + j] = v;
    }
  }
}

void muon_prep(torch::Tensor gp, torch::Tensor bp, torch::Tensor out, double m, double omm, bool nesterov, torch::Tensor on,
               torch::Tensor fac, bool zero) {
  const long B = out.size(0), n = out.numel() / B, n4 = n / 4;
  TORCH_CHECK(n % 4 == 0 && out.is_contiguous() && gp.size(0) == B && bp.size(0) == B);
  dim3 grid((unsigned)((n4 + 255) / 256), (unsigned)B);
  k_prep<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(gp.data_ptr<int64_t>(), bp.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), n4, (float)m, (float)omm, (int)nesterov, on.data_ptr<float>(),
      fac.data_ptr<float>(), (int)zero);
}

void muon_apply(torch::Tensor pp, torch::Tensor orth, int64_t M, int64_t N, bool tr, torch::Tensor on, torch::Tensor rate, double wd,
                double ratio) {
  const long B = pp.size(0);
  TORCH_CHECK(orth.is_contiguous() && orth.numel() == B * M * N);
  dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), (unsigned)B), block(32, 8);
  k_apply<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(pp.data_ptr<int64_t>(),
      reinterpret_cast<const __nv_bfloat16*>(orth.data_ptr<at::BFloat16>()), (int)M, (int)N, (int)tr, on.data_ptr<float>(),
      rate.data_ptr<float>(), (float)wd, (float)ratio);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("muon_prep", &muon_prep);
  m.def("muon_apply", &muon_apply);
}
