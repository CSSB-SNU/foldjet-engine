// transition_dual_sm86.cu -- the RTX A5000 / A6000 (sm_86) dual GEMM with the LayerNorm folded into its epilogue, the register-lean variant.
//
// ``dual_swiglu_kernel<C, 0, true>`` (tw_kernels_sm80.cuh, FOLD) keeps the epilogue's per-row (mean, rstd) and per-column (cs, bias) terms in registers
// across the whole mainloop (16 + 32 more live registers next to 128 accumulators at 2 CTAs per SM): on the A6000 it runs 24 % slower than the same
// kernel without the fold (L 512 pair, D 256 / hidden 512).  Here the same mainloop (dual_mainloop), the terms loaded after it, a hidden unit pair at a
// time (the staging stores' memory clobber re-issues loads left in a loop, so the loop order is hidden unit outer, rows inner).  The arithmetic of
// the epilogue is the same expression (fma order unchanged): the same bits as the FOLD kernel.
// New file and extension for sm_86 only: the A100 / H100 / RTX 5090 / B200 builds do not include it.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "tw_kernels_sm80.cuh"

namespace {
template <class C>
__global__ void __launch_bounds__(C::NTHR, C::MINB) dual_ln_late_kernel(const a100::DualParams p) {
  using namespace a100;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t smem = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q = lane & 3;
  const int wm = warp / C::WN, wn = warp % C::WN;
  const int hn0 = blockIdx.x * C::HPW * C::WN, m0 = blockIdx.y * C::BM;
  Frag<C> fr(wm, wn, lane);
  float acc[C::MT][C::NT][4];
  zero_acc<C>(acc);
  dual_mainloop<C>(acc, smem, p, m0, hn0, fr, tid);
  float2 fst[C::MT][2];
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int srow = m0 + wm * C::MT * 16 + 16 * mt + 8 * hh + g8;
      fst[mt][hh] = __ldg(p.stats + (srow < p.M ? srow : p.M - 1));
    }
#pragma unroll
  for (int j = 0; j < C::NT / 2; ++j) {
    const int col = hn0 + wn * C::HPW + j * 8 + 2 * q;
    const float2 ca = __ldg(reinterpret_cast<const float2*>(p.cs + col)), cb = __ldg(reinterpret_cast<const float2*>(p.cs + p.H + col));
    const float2 ba = __ldg(reinterpret_cast<const float2*>(p.bias + col)), bb = __ldg(reinterpret_cast<const float2*>(p.bias + p.H + col));
    const float fcs_a[2] = {ca.x, ca.y}, fcs_b[2] = {cb.x, cb.y}, fbi_a[2] = {ba.x, ba.y}, fbi_b[2] = {bb.x, bb.y};
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float hv[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          float av = acc[mt][j][2 * hh + k], bv = acc[mt][C::NT / 2 + j][2 * hh + k];
          av = fmaf(fst[mt][hh].y, fmaf(-fst[mt][hh].x, fcs_a[k], av), fbi_a[k]);
          bv = fmaf(fst[mt][hh].y, fmaf(-fst[mt][hh].x, fcs_b[k], bv), fbi_b[k]);
          hv[k] = av * sigmoid(av) * bv;
        }
        const uint32_t row = (uint32_t)(wm * C::MT * 16 + 16 * mt + 8 * hh + g8), chunk = (uint32_t)(wn * (C::HPW / 8) + j);
        sts32(smem + swz_off<C::CPH>(row, chunk) + 4 * q, pack_bf16(hv[0], hv[1]));
      }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < (C::BM * C::CPH) / C::NTHR; ++j) {
    const int i = tid + j * C::NTHR, r = i / C::CPH, c = i % C::CPH;
    if (m0 + r < p.M) stg128(p.h + (size_t)(m0 + r) * p.H + (size_t)hn0 + c * 8, lds128(smem + swz_off<C::CPH>(r, c)));
  }
}

using Cfg0 = a100::DualCfg<128, 64, 2, 2, 4>;
using Cfg2 = a100::DualCfg<64, 64, 2, 2, 4>;
using Cfg13 = a100::DualCfg<64, 32, 2, 2, 4>;
using Cfg14 = a100::DualCfg<128, 64, 2, 2, 3>;

template <class C>
void launch(const a100::DualParams& p, cudaStream_t st) {
  const dim3 grid((unsigned)(p.H / (C::HPW * C::WN)), (unsigned)((p.M + C::BM - 1) / C::BM));
  TORCH_CHECK(C::SMEM <= 101376, "tile config needs ", C::SMEM, " B of shared memory");
  static int set = 0;
  if (!set) { C10_CUDA_CHECK(cudaFuncSetAttribute(dual_ln_late_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM)); set = 1; }
  dual_ln_late_kernel<C><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// h = SwiGLU(LN(x) [Wa; Wb]^T), as ``dual_swiglu_ln`` of the wide extension (same arguments, same bits); cfg 0 / 2 / 13 / 14
torch::Tensor dual_swiglu_ln_late(torch::Tensor x, torch::Tensor stats, torch::Tensor cs, torch::Tensor bias, torch::Tensor wa, torch::Tensor wb, int64_t cfg,
                                  c10::optional<torch::Tensor> out_buf = c10::nullopt) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16, "x: [M, K] bf16");
  TORCH_CHECK(wa.is_contiguous() && wb.is_contiguous() && wa.sizes() == wb.sizes() && wa.size(1) == x.size(1), "wa / wb: [H, K]");
  TORCH_CHECK(stats.is_contiguous() && stats.scalar_type() == at::kFloat && stats.size(0) == x.size(0), "stats [M, 2] f32");
  TORCH_CHECK(cs.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat && cs.is_contiguous() && bias.is_contiguous() && cs.numel() == 2 * wa.size(0) &&
              bias.numel() == 2 * wa.size(0), "cs / bias: [2, H] f32");
  const int64_t M = x.size(0), K = x.size(1), H = wa.size(0);
  TORCH_CHECK(K % 32 == 0 && H % 64 == 0, "dual tiling: K % 32, H % 64");
  torch::Tensor h = out_buf.has_value() ? *out_buf : torch::empty({M, H}, x.options());
  if (out_buf.has_value()) TORCH_CHECK(h.is_cuda() && h.is_contiguous() && h.scalar_type() == at::kBFloat16 && h.size(0) == M && h.size(1) == H, "out: [M, H] bf16");
  if (M == 0) return h;
  a100::DualParams p{};
  p.a = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); p.wa = reinterpret_cast<const __nv_bfloat16*>(wa.data_ptr());
  p.wb = reinterpret_cast<const __nv_bfloat16*>(wb.data_ptr()); p.h = reinterpret_cast<__nv_bfloat16*>(h.data_ptr());
  p.stats = reinterpret_cast<const float2*>(stats.data_ptr()); p.cs = cs.data_ptr<float>(); p.bias = bias.data_ptr<float>();
  p.M = (int)M; p.K = (int)K; p.H = (int)H;
  auto st = at::cuda::getCurrentCUDAStream();
  switch (cfg) {
    case 0: launch<Cfg0>(p, st); break;
    case 2: launch<Cfg2>(p, st); break;
    case 13: TORCH_CHECK(H % 32 == 0, "H % 32"); launch<Cfg13>(p, st); break;
    case 14: launch<Cfg14>(p, st); break;
    default: TORCH_CHECK(false, "dual_ln_late: tile config ", cfg, " (0 / 2 / 13 / 14)");
  }
  return h;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dual_swiglu_ln_late", &dual_swiglu_ln_late, pybind11::arg("x"), pybind11::arg("stats"), pybind11::arg("cs"), pybind11::arg("bias"), pybind11::arg("wa"),
        pybind11::arg("wb"), pybind11::arg("cfg"), pybind11::arg("out") = pybind11::none());
}
