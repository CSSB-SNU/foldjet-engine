// transition_xw_sm80.cu -- the LayerNorm row passes of the A100 (sm_80) wide Transition chain at the extra widths D 192 / 320 / 448
// (Mol-1: c_m 192, pair 320 / 448), whose 16-byte chunk count per row (24 / 40 / 56) is not a power of two.
//   ln_fwd_xw   x [M, D] bf16, gamma / beta fp32 [D] -> xn [M, D] bf16 = bf16((x - mean) rstd gamma + beta), (mean, rstd) [M, 2] f32 (save)
//   ln_bwd_xw   d_xn [M, D] (bf16 or f32), x, (mean, rstd), gamma, dy -> dx = rstd (g - mean(g) - xhat mean(g xhat)) + dy (bf16), dgamma /
//               dbeta (fp32 or bf16): per-CTA partials summed in a fixed order by tw_kernels_sm80.cuh's ln_finalize_kernel (no atomics)
// One warp per row, lane l owns chunks l, l + 32 (8 channels each); fp32 statistics, two passes in registers: the arithmetic of
// tw_kernels_sm80.cuh's ln_fwd_kernel / ln_bwd_kernel, whose lane groups need a power-of-two chunk count. The dual GEMM + SwiGLU, its
// backward and the weight / d_xn GEMMs are the wide extension's (transition_wide_sm80.cu) and cuBLAS.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>

#include "tw_kernels_sm80.cuh"

namespace {
using a100::bf16hi;
using a100::bf16lo;
using a100::pack_bf16;

template <int D, bool SAVE, bool WRITE = true>
__global__ void __launch_bounds__(256) ln_fwd_xw_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma,
                                                       const float* __restrict__ beta, __nv_bfloat16* __restrict__ xn, float2* __restrict__ stats,
                                                       int M, float eps) {
  constexpr int CH = D / 8, XPL = (CH + 31) / 32;
  static_assert(D % 8 == 0 && CH > 16, "D a multiple of 8, more than 16 chunks");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int row = blockIdx.x * 8 + warp; row < M; row += gridDim.x * 8) {
    float v[XPL][8];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
      uint4 u = make_uint4(0u, 0u, 0u, 0u);
      if (c < CH) u = *reinterpret_cast<const uint4*>(x + (size_t)row * D + c * 8);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) { v[i][2 * e] = bf16lo(w[e]); v[i][2 * e + 1] = bf16hi(w[e]); s += v[i][2 * e] + v[i][2 * e + 1]; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / D);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
#pragma unroll
      for (int e = 0; e < 8; ++e) { v[i][e] -= mean; if (c < CH) q = fmaf(v[i][e], v[i][e], q); }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rstd = rsqrtf(q * (1.f / D) + eps);
    if (SAVE && lane == 0) stats[row] = make_float2(mean, rstd);
    if constexpr (!WRITE) continue;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
      if (c < CH) {
        const float4 g0 = *reinterpret_cast<const float4*>(gamma + c * 8), g1 = *reinterpret_cast<const float4*>(gamma + c * 8 + 4);
        const float4 b0 = *reinterpret_cast<const float4*>(beta + c * 8), b1 = *reinterpret_cast<const float4*>(beta + c * 8 + 4);
        const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w}, bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
          o[e] = pack_bf16(fmaf(v[i][2 * e] * rstd, gg[2 * e], bb[2 * e]), fmaf(v[i][2 * e + 1] * rstd, gg[2 * e + 1], bb[2 * e + 1]));
        *reinterpret_cast<uint4*>(xn + (size_t)row * D + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }
}

// 4 warps a CTA, one row per warp at a time; the dgamma / dbeta column sums per lane over the warp's rows, then the 4 warps in order
// through shared memory -> part[blockIdx][2][D]
template <int D, bool RES, bool DXB>
__global__ void __launch_bounds__(128) ln_bwd_xw_kernel(const void* __restrict__ dxn, const __nv_bfloat16* __restrict__ x,
                                                       const float2* __restrict__ stats, const float* __restrict__ gamma,
                                                       const __nv_bfloat16* __restrict__ dy, __nv_bfloat16* __restrict__ dx, float* __restrict__ part,
                                                       int M) {
  constexpr int CH = D / 8, XPL = (CH + 31) / 32;
  __shared__ float sred[4][2][D];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float dg[XPL][8], db[XPL][8], gm[XPL][8];
#pragma unroll
  for (int i = 0; i < XPL; ++i) {
    const int c = lane + 32 * i;
    float4 g0 = make_float4(0.f, 0.f, 0.f, 0.f), g1 = g0;
    if (c < CH) { g0 = *reinterpret_cast<const float4*>(gamma + c * 8); g1 = *reinterpret_cast<const float4*>(gamma + c * 8 + 4); }
    gm[i][0] = g0.x; gm[i][1] = g0.y; gm[i][2] = g0.z; gm[i][3] = g0.w; gm[i][4] = g1.x; gm[i][5] = g1.y; gm[i][6] = g1.z; gm[i][7] = g1.w;
#pragma unroll
    for (int e = 0; e < 8; ++e) dg[i][e] = db[i][e] = 0.f;
  }
  for (int row = blockIdx.x * 4 + warp; row < M; row += gridDim.x * 4) {
    const float2 st = stats[row];
    float xh[XPL][8], g[XPL][8];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
      uint4 u = make_uint4(0u, 0u, 0u, 0u);
      float4 d0 = make_float4(0.f, 0.f, 0.f, 0.f), d1 = d0;
      if (c < CH) {
        u = *reinterpret_cast<const uint4*>(x + (size_t)row * D + c * 8);
        a100::load_dxn8(dxn, (size_t)row * D + c * 8, DXB, d0, d1);
      }
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      const float dd[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int j = 2 * e + k;
          const float xv = k ? bf16hi(w[e]) : bf16lo(w[e]);
          xh[i][j] = (xv - st.x) * st.y;
          g[i][j] = gm[i][j] * dd[j];
          s1 = fmaf(g[i][j], xh[i][j], s1);
          s2 += g[i][j];
          dg[i][j] = fmaf(dd[j], xh[i][j], dg[i][j]);
          db[i][j] += dd[j];
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { s1 += __shfl_xor_sync(0xffffffffu, s1, o); s2 += __shfl_xor_sync(0xffffffffu, s2, o); }
    const float c1 = s1 * (1.f / D), c2 = s2 * (1.f / D);
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int c = lane + 32 * i;
      if (c < CH) {
        const uint4 y = RES ? *reinterpret_cast<const uint4*>(dy + (size_t)row * D + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t yw[4] = {y.x, y.y, y.z, y.w};
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float v0 = fmaf(g[i][2 * e] - fmaf(xh[i][2 * e], c1, c2), st.y, bf16lo(yw[e]));
          const float v1 = fmaf(g[i][2 * e + 1] - fmaf(xh[i][2 * e + 1], c1, c2), st.y, bf16hi(yw[e]));
          o[e] = pack_bf16(v0, v1);
        }
        *reinterpret_cast<uint4*>(dx + (size_t)row * D + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < XPL; ++i) {
    const int c = lane + 32 * i;
    if (c < CH) {
#pragma unroll
      for (int e = 0; e < 8; ++e) { sred[warp][0][c * 8 + e] = dg[i][e]; sred[warp][1][c * 8 + e] = db[i][e]; }
    }
  }
  __syncthreads();
  for (int k = threadIdx.x; k < 2 * D; k += 128) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) s += sred[w][k / D][k % D];
    part[(size_t)blockIdx.x * 2 * D + k] = s;
  }
}

int num_sms() {
  static int n = 0;
  if (n == 0) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, at::cuda::current_device());
  return n;
}
template <class T> const T* cptr(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
template <class T> T* mptr(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
}  // namespace

std::vector<torch::Tensor> ln_fwd_xw(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps, bool save) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16, "x: [M, D] bf16");
  TORCH_CHECK(gamma.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat && gamma.is_contiguous() && beta.is_contiguous(), "f32 affine");
  const int64_t M = x.size(0);
  const int D = (int)x.size(1);
  TORCH_CHECK(gamma.numel() == D && beta.numel() == D, "affine width");
  TORCH_CHECK(M <= INT32_MAX, "rows");
  auto xn = torch::empty_like(x);
  auto stats = torch::empty({save ? M : 0, 2}, x.options().dtype(at::kFloat));
  if (M == 0) return {xn, stats};
  const int blocks = (int)std::max<int64_t>(1, std::min<int64_t>((M + 7) / 8, 8 * (int64_t)num_sms()));
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = cptr<__nv_bfloat16>(x);
  auto* op = mptr<__nv_bfloat16>(xn);
  float2* sp = save ? mptr<float2>(stats) : nullptr;
#define XW_FWD(DV)                                                                                                                    \
  case DV:                                                                                                                            \
    if (save) ln_fwd_xw_kernel<DV, true><<<blocks, 256, 0, st>>>(xp, gamma.data_ptr<float>(), beta.data_ptr<float>(), op, sp, (int)M, (float)eps); \
    else ln_fwd_xw_kernel<DV, false><<<blocks, 256, 0, st>>>(xp, gamma.data_ptr<float>(), beta.data_ptr<float>(), op, sp, (int)M, (float)eps); \
    break;
  switch (D) {
    XW_FWD(192) XW_FWD(320) XW_FWD(448)
    default: TORCH_CHECK(false, "ln_fwd_xw: width ", D, " (192 / 320 / 448)");
  }
#undef XW_FWD
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {xn, stats};
}

// as transition_wide_sm80.cu's ln_bwd (bf16 rows): dxn bf16 or f32, dy empty (no residual branch) or bf16, dgamma / dbeta in adt
std::vector<torch::Tensor> ln_bwd_xw(torch::Tensor dxn, torch::Tensor x, torch::Tensor stats, torch::Tensor gamma, torch::Tensor dy, at::ScalarType adt) {
  TORCH_CHECK(dxn.is_cuda() && dxn.is_contiguous() && (dxn.scalar_type() == at::kFloat || dxn.scalar_type() == at::kBFloat16) && dxn.dim() == 2, "dxn: [M, D] f32 / bf16");
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.sizes() == dxn.sizes(), "x: bf16 [M, D]");
  const bool dxb = dxn.scalar_type() == at::kBFloat16, has_dy = dy.numel() > 0;
  TORCH_CHECK(!has_dy || (dy.is_contiguous() && dy.scalar_type() == at::kBFloat16 && dy.sizes() == dxn.sizes()), "dy: bf16 [M, D]");
  TORCH_CHECK(stats.is_contiguous() && stats.size(0) == dxn.size(0) && stats.scalar_type() == at::kFloat && gamma.scalar_type() == at::kFloat && gamma.is_contiguous(), "stats / gamma");
  TORCH_CHECK(adt == at::kFloat || adt == at::kBFloat16, "f32 / bf16 affine gradients");
  const int64_t M = dxn.size(0);
  const int D = (int)dxn.size(1);
  TORCH_CHECK(M <= INT32_MAX && gamma.numel() == D, "rows / gamma");
  auto dx = torch::empty_like(x);
  auto dgam = torch::empty({D}, x.options().dtype(adt)), dbeta = torch::empty({D}, x.options().dtype(adt));
  if (M == 0) { dgam.zero_(); dbeta.zero_(); return {dx, dgam, dbeta}; }
  auto st = at::cuda::getCurrentCUDAStream();
  const int tot = (int)M;
  const int nb = std::max(1, std::min((tot + 3) / 4, 2 * num_sms()));
  auto part = torch::empty({nb, 2, D}, x.options().dtype(at::kFloat));
  const auto* dyp = has_dy ? cptr<__nv_bfloat16>(dy) : nullptr;
#define XW_BWD(DV)                                                                                                                                  \
  case DV:                                                                                                                                          \
    if (has_dy && dxb) ln_bwd_xw_kernel<DV, true, true><<<nb, 128, 0, st>>>(dxn.data_ptr(), cptr<__nv_bfloat16>(x), cptr<float2>(stats), cptr<float>(gamma), dyp, mptr<__nv_bfloat16>(dx), mptr<float>(part), tot); \
    else if (has_dy) ln_bwd_xw_kernel<DV, true, false><<<nb, 128, 0, st>>>(dxn.data_ptr(), cptr<__nv_bfloat16>(x), cptr<float2>(stats), cptr<float>(gamma), dyp, mptr<__nv_bfloat16>(dx), mptr<float>(part), tot); \
    else if (dxb) ln_bwd_xw_kernel<DV, false, true><<<nb, 128, 0, st>>>(dxn.data_ptr(), cptr<__nv_bfloat16>(x), cptr<float2>(stats), cptr<float>(gamma), dyp, mptr<__nv_bfloat16>(dx), mptr<float>(part), tot); \
    else ln_bwd_xw_kernel<DV, false, false><<<nb, 128, 0, st>>>(dxn.data_ptr(), cptr<__nv_bfloat16>(x), cptr<float2>(stats), cptr<float>(gamma), dyp, mptr<__nv_bfloat16>(dx), mptr<float>(part), tot); \
    break;
  switch (D) {
    XW_BWD(192) XW_BWD(320) XW_BWD(448)
    default: TORCH_CHECK(false, "ln_bwd_xw: width ", D, " (192 / 320 / 448)");
  }
#undef XW_BWD
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int fin_blocks = (2 * D + 31) / 32;
  if (adt == at::kFloat)
    a100::ln_finalize_kernel<float><<<fin_blocks, 256, 0, st>>>(cptr<float>(part), nb, D, mptr<float>(dgam), mptr<float>(dbeta));
  else
    a100::ln_finalize_kernel<__nv_bfloat16><<<fin_blocks, 256, 0, st>>>(cptr<float>(part), nb, D, mptr<__nv_bfloat16>(dgam), mptr<__nv_bfloat16>(dbeta));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, dgam, dbeta};
}


// (mean, rstd) per row only (xn is not written): the statistics of the folded-LayerNorm forward below
torch::Tensor ln_stats_xw(torch::Tensor x, double eps) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16, "x: [M, D] bf16");
  const int64_t M = x.size(0);
  const int D = (int)x.size(1);
  TORCH_CHECK(M <= INT32_MAX, "rows");
  auto stats = torch::empty({M, 2}, x.options().dtype(at::kFloat));
  if (M == 0) return stats;
  const int blocks = (int)std::max<int64_t>(1, std::min<int64_t>((M + 7) / 8, 8 * (int64_t)num_sms()));
  auto st = at::cuda::getCurrentCUDAStream();
  switch (D) {
    case 192: ln_fwd_xw_kernel<192, true, false><<<blocks, 256, 0, st>>>(cptr<__nv_bfloat16>(x), nullptr, nullptr, nullptr, mptr<float2>(stats), (int)M, (float)eps); break;
    case 320: ln_fwd_xw_kernel<320, true, false><<<blocks, 256, 0, st>>>(cptr<__nv_bfloat16>(x), nullptr, nullptr, nullptr, mptr<float2>(stats), (int)M, (float)eps); break;
    case 448: ln_fwd_xw_kernel<448, true, false><<<blocks, 256, 0, st>>>(cptr<__nv_bfloat16>(x), nullptr, nullptr, nullptr, mptr<float2>(stats), (int)M, (float)eps); break;
    default: TORCH_CHECK(false, "ln_stats_xw: width ", D);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return stats;
}

namespace {
// the dual-B tile configs of transition_wide_sm80.cu (same numbering): <BM, HN, WM, WN, stages[, BK]>
using XCfg0 = a100::DualCfg<128, 64, 2, 2, 4>;
using XCfg2 = a100::DualCfg<64, 64, 2, 2, 4>;
using XCfg9 = a100::DualCfg<128, 64, 2, 2, 5>;
using XCfg14 = a100::DualCfg<128, 64, 2, 2, 3>;
template <class C>
void launch_dual_ln(const a100::DualParams& p, cudaStream_t st) {
  const int hn = C::HPW * C::WN;
  TORCH_CHECK(p.H % hn == 0 && p.K % 32 == 0, "dual tiling: H % hidden per tile, K % 32");
  const dim3 grid((unsigned)(p.H / hn), (unsigned)((p.M + C::BM - 1) / C::BM));
  static bool done = false;
  if (!done) { C10_CUDA_CHECK(cudaFuncSetAttribute(a100::dual_swiglu_kernel<C, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM)); done = true; }
  a100::dual_swiglu_kernel<C, 0, true><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// h = SwiGLU(LN(x) [Wa; Wb]^T) with the LayerNorm folded into the epilogue (tw_kernels_sm80.cuh's dual_swiglu_kernel FOLD, the RTX 5090
// form of transition_wide_sm80.cu built for the A100 here): wa / wb = bf16(gamma W), cs / bias [2, H] f32, stats from ln_stats_xw
torch::Tensor dual_swiglu_ln_xw(torch::Tensor x, torch::Tensor stats, torch::Tensor cs, torch::Tensor bias, torch::Tensor wa, torch::Tensor wb, int64_t cfg,
                                c10::optional<torch::Tensor> out_buf) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16, "x: [M, K] bf16");
  TORCH_CHECK(wa.is_contiguous() && wb.is_contiguous() && wa.sizes() == wb.sizes() && wa.size(1) == x.size(1), "wa / wb: [H, K]");
  TORCH_CHECK(stats.is_contiguous() && stats.scalar_type() == at::kFloat && stats.size(0) == x.size(0), "stats [M, 2] f32");
  TORCH_CHECK(cs.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat && cs.is_contiguous() && bias.is_contiguous() && cs.numel() == 2 * wa.size(0) && bias.numel() == 2 * wa.size(0), "cs / bias: [2, H] f32");
  const int64_t M = x.size(0), K = x.size(1), H = wa.size(0);
  torch::Tensor h = out_buf.has_value() ? *out_buf : torch::empty({M, H}, x.options());
  if (out_buf.has_value()) TORCH_CHECK(h.is_cuda() && h.is_contiguous() && h.scalar_type() == at::kBFloat16 && h.size(0) == M && h.size(1) == H, "out: [M, H] bf16");
  if (M == 0) return h;
  a100::DualParams p{};
  p.a = cptr<__nv_bfloat16>(x); p.wa = cptr<__nv_bfloat16>(wa); p.wb = cptr<__nv_bfloat16>(wb); p.h = mptr<__nv_bfloat16>(h);
  p.stats = cptr<float2>(stats); p.cs = cptr<float>(cs); p.bias = cptr<float>(bias);
  p.M = (int)M; p.K = (int)K; p.H = (int)H;
  auto st = at::cuda::getCurrentCUDAStream();
  switch (cfg) {
    case 0: launch_dual_ln<XCfg0>(p, st); break;
    case 2: launch_dual_ln<XCfg2>(p, st); break;
    case 9: launch_dual_ln<XCfg9>(p, st); break;
    case 14: launch_dual_ln<XCfg14>(p, st); break;
    default: TORCH_CHECK(false, "dual_swiglu_ln_xw: tile config ", cfg, " (0 / 2 / 9 / 14)");
  }
  return h;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ln_fwd_xw", &ln_fwd_xw);
  m.def("ln_bwd_xw", &ln_bwd_xw);
  m.def("ln_stats_xw", &ln_stats_xw);
  m.def("dual_swiglu_ln_xw", &dual_swiglu_ln_xw, pybind11::arg("x"), pybind11::arg("stats"), pybind11::arg("cs"), pybind11::arg("bias"), pybind11::arg("wa"), pybind11::arg("wb"), pybind11::arg("cfg"), pybind11::arg("out") = pybind11::none());
}
