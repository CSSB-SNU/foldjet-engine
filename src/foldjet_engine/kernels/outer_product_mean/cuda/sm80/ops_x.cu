// ops_x.cu -- the A100 (sm_80) OuterProductMean forward at the extra widths (Mol-1: d_msa 192, d_pair 448), inference only.
//
//   prologue_x   opm_prologue_sm80.cuh at d_msa 192 (a PrologueCfg of its own: 24 chunks of 16 B per MSA row, 128 tokens x 2 tile buffers
//                or 64 tokens x 3 so that the tiles fit one CTA's shared memory)
//   epilogue_x   opm_epilogue_sm80.cuh at d_pair 448 (= 7 x 64, not a multiple of the shipped 128-channel column tile): 7 column tiles of
//                64 channels (variant 0), all 448 channels on 128 pairs and 16 warps (1) or on 64 pairs and 8 warps (2: the one sm80.py
//                launches, measured fastest)
// The kernels are the shipped ones (same headers, same arithmetic per output element); only their template arguments are new. The
// grouped outer product between them is the same cuBLAS / CUTLASS product (``integrations/opm_sm80.py``).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <set>
#include <utility>

#include "opm_epilogue_sm80.cuh"
#include "opm_prologue_sm80.cuh"
#include "../../../_sm_count.cuh"

namespace opm80 {
// d_msa 192: NB 2 -> 128 tokens (8 warps), NB 3 -> 64 tokens (4 warps)
template <int NB> struct PrologueCfg<192, NB> {
  static constexpr int CM = 192;
  static constexpr int NTOK = NB == 2 ? 128 : 64, NTHR = 2 * NTOK, NCH = CM / 8;
  static constexpr int MB = NTOK * CM * 2, WB = 64 * CM * 2, OB = 2 * NTOK * 64;
  static constexpr int SMEM = NB * MB + WB + OB + 2 * CM * 4;
  static_assert(NB == 2 || NB == 3, "buffers");
  static_assert(SMEM <= 166912, "sm_80 shared memory");
  static_assert(NTOK * NCH % NTHR == 0 && NTOK * 4 % NTHR == 0, "tile loops");
};
}  // namespace opm80

namespace {
void check_bf16(const torch::Tensor& t, const char* name) { TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(), name, ": a contiguous bf16 CUDA tensor"); }
void check_f32(const torch::Tensor& t, const char* name) { TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), name, ": a contiguous fp32 CUDA tensor"); }
template <class K> void raise_smem(K kernel, int bytes) {
  static std::set<std::pair<const void*, int>> done;
  const std::pair<const void*, int> key{reinterpret_cast<const void*>(kernel), (int)at::cuda::current_device()};
  if (done.insert(key).second) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
template <typename T> const T* ptr(const torch::Tensor& t) { return t.numel() ? reinterpret_cast<const T*>(t.data_ptr()) : nullptr; }

template <int NB> void launch_prologue192(opm80::PrologueParams p, int L, cudaStream_t st) {
  using C = opm80::PrologueCfg<192, NB>;
  constexpr int NMINB = C::SMEM <= 80 * 1024 ? 2 : 1;
  raise_smem(opm80::opm_prologue_kernel<192, NB, false, NMINB>, C::SMEM);
  p.nti = (L + C::NTOK - 1) / C::NTOK;
  p.ntile = p.S * p.nti;
  const int grid = std::min(p.ntile, mw::sm_count() * NMINB);
  opm80::opm_prologue_kernel<192, NB, false, NMINB><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int CZ, int NS, int NB, bool WIDE = false> void launch_epilogue(const opm80::EpilogueParams& p, cudaStream_t st) {
  using C = opm80::EpCfg<CZ, NS, NB, WIDE>;
  raise_smem(opm80::opm_epilogue_kernel<CZ, NS, NB, WIDE>, C::SMEM);
  dim3 grid(((p.L + C::BJ - 1) / C::BJ) * p.ntile, (p.L + C::BI - 1) / C::BI);
  opm80::opm_epilogue_kernel<CZ, NS, NB, WIDE><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// as ops.cu's prologue at d_msa 192, without saved statistics (inference)
void prologue_x(torch::Tensor m, torch::Tensor mask, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wl, torch::Tensor wr, torch::Tensor a, torch::Tensor b,
                double eps, int64_t variant, torch::Tensor bl, torch::Tensor br) {
  check_bf16(m, "m"); check_bf16(wl, "wl"); check_bf16(wr, "wr"); check_bf16(a, "a"); check_bf16(b, "b");
  check_f32(lnw, "lnw"); check_f32(lnb, "lnb");
  TORCH_CHECK(m.dim() == 3 && m.size(2) == 192, "m: [S, L, 192]");
  const int S = (int)m.size(0), L = (int)m.size(1), CM = 192;
  TORCH_CHECK(a.dim() == 2 && a.size(0) == S && a.size(1) == (int64_t)L * 32 && b.sizes() == a.sizes(), "a / b: [S, L * 32]");
  TORCH_CHECK(wl.sizes() == torch::IntArrayRef({32, CM}) && wr.sizes() == wl.sizes() && lnw.numel() == CM && lnb.numel() == CM, "weights");
  TORCH_CHECK(mask.numel() == 0 || (mask.is_cuda() && mask.scalar_type() == at::kByte && mask.is_contiguous() && mask.numel() == (int64_t)S * L), "mask: uint8 [S, L]");
  TORCH_CHECK(bl.numel() == br.numel() && (bl.numel() == 0 || (bl.numel() == 32 && bl.is_cuda() && bl.scalar_type() == at::kFloat && bl.is_contiguous() && br.is_cuda() && br.scalar_type() == at::kFloat && br.is_contiguous())),
              "bl / br: fp32 [32] (the projection biases) or both empty");
  const at::cuda::CUDAGuard guard(m.device());
  opm80::PrologueParams p;
  p.m = ptr<__nv_bfloat16>(m); p.mask = mask.numel() ? reinterpret_cast<const uint8_t*>(mask.data_ptr()) : nullptr;
  p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>(); p.wl = ptr<__nv_bfloat16>(wl); p.wr = ptr<__nv_bfloat16>(wr);
  p.a = reinterpret_cast<__nv_bfloat16*>(a.data_ptr()); p.b = reinterpret_cast<__nv_bfloat16*>(b.data_ptr());
  p.stats = nullptr;
  p.bl = bl.numel() ? bl.data_ptr<float>() : nullptr; p.br = br.numel() ? br.data_ptr<float>() : nullptr;
  p.S = S; p.L = L; p.eps = (float)eps;
  auto st = at::cuda::getCurrentCUDAStream();
  if (variant == 1) launch_prologue192<3>(p, L, st);
  else launch_prologue192<2>(p, L, st);
}

// as ops.cu's epilogue at d_pair 448
void epilogue_x(torch::Tensor O, torch::Tensor norm, double norm_const, torch::Tensor wo, torch::Tensor bias, torch::Tensor residual, torch::Tensor out, int64_t norm_first,
                int64_t variant, double norm_min, double norm_add) {
  check_bf16(O, "O"); check_bf16(wo, "wo"); check_bf16(out, "out"); check_f32(bias, "bias");
  const int L = (int)out.size(0), CZ = (int)out.size(2);
  TORCH_CHECK(CZ == 448, "epilogue_x: d_pair 448");
  TORCH_CHECK(out.dim() == 3 && out.size(1) == L && O.dim() == 2 && O.size(0) == (int64_t)L * 32 && O.size(1) == (int64_t)L * 32, "O / out shapes");
  TORCH_CHECK(wo.sizes() == torch::IntArrayRef({CZ, 1024}) && bias.numel() == CZ, "wo / bias");
  TORCH_CHECK(norm.numel() == 0 || (norm.is_cuda() && norm.scalar_type() == at::kFloat && norm.is_contiguous() && norm.numel() == (int64_t)L * L), "norm: fp32 [L, L]");
  TORCH_CHECK(residual.numel() == 0 || (residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous() && residual.numel() == out.numel()), "residual");
  const at::cuda::CUDAGuard guard(O.device());
  opm80::EpilogueParams p;
  p.O = ptr<__nv_bfloat16>(O); p.norm = norm.numel() ? norm.data_ptr<float>() : nullptr; p.wo = ptr<__nv_bfloat16>(wo); p.bias = bias.data_ptr<float>();
  p.residual = residual.numel() ? ptr<__nv_bfloat16>(residual) : nullptr; p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ldo = O.stride(0); p.L = L; p.norm_const = (float)norm_const; p.norm_first = (int)norm_first; p.cz = CZ; p.ntile = 1;
  p.norm_min = (float)norm_min; p.norm_add = (float)norm_add;
  auto st = at::cuda::getCurrentCUDAStream();
  if (variant == 1) launch_epilogue<448, 2, 1, true>(p, st);        // 16 warps, 128 pairs x 448 channels
  else if (variant == 2) launch_epilogue<448, 2, 1>(p, st);         // 8 warps, 64 pairs x 448 channels
  else if (variant == 3) { p.ntile = 7; launch_epilogue<64, 4, 2>(p, st); }   // variant 0 with a 4-stage ring
  else { p.ntile = 7; launch_epilogue<64, 3, 2>(p, st); }          // 7 column tiles of 64 channels, two CTAs per SM
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("prologue_x", &prologue_x);
  mod.def("epilogue_x", &epilogue_x);
}
