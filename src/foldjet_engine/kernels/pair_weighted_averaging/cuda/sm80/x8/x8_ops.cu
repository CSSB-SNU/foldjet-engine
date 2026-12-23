// x8_ops.cu -- the A100 (sm_80) fused kernels of ops.cu at the 8 x 8 widths it does not build (OpenDDE-v2 d_msa 128 / d_pair 512, Mol-1
// d_msa 192 / d_pair 448; integrations/pwa_extra_sm80.py). The kernels are the headers' own templates (the shapes ops.cu builds are
// unchanged); this file holds their launchers, as ops.cu's at the other widths:
//   pair_fwd  d_pair 448 / 512 (8 warps, one tile each; the row of logits fp32, bf16 or in the output rows as ops.cu)
//   pair_bwd  d_pair 448 / 512 (8 warps, one tile buffer each)
// and, at d_msa 192:
//   ln_v      tiles of 128 MSA rows (137 KiB of shared memory)
//   gate_out  GO_NW warps (16 rows each): the 8-warp tile of ops.cu needs 170 KiB at d_msa 192, past the A100's 163 KiB
//   glue      4 warps (the d_msa 128 grid)
//   dgv_bwd   a ring of 3 items (pwa_dgv_bwd_sm80.cuh NRING)
// The five pwa_*_sm80.cuh next to this file are ops.cu's headers with the 8 x 8 widths admitted. They are separate files: ops.cu's extensions
// (pwa_sm80, pwa_sm80_sm120) keep their sources, and so their build keys. The other headers come from the directory above (extra_include_paths).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <set>
#include <utility>

#include "pwa_dgv_bwd_sm80.cuh"
#include "pwa_gate_out_sm80.cuh"
#include "pwa_glue_sm80.cuh"
#include "pwa_ln_v_sm80.cuh"
#include "pwa_pair_bwd_sm80.cuh"
#include "pwa_pair_fwd_sm80.cuh"
#include "../../../../_sm_count.cuh"

#ifndef GO_NW
#define GO_NW 6
#endif

namespace {
constexpr int D = 192, C = 8, NW_GO = GO_NW;

void check_bf16(const torch::Tensor& t, const char* name) { TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(), name, ": a contiguous bf16 CUDA tensor"); }
void check_f32(const torch::Tensor& t, const char* name) { TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), name, ": a contiguous fp32 CUDA tensor"); }

template <class K> void raise_smem(K kernel, int bytes) {
  static std::set<std::pair<const void*, int>> done;
  const std::pair<const void*, int> key{reinterpret_cast<const void*>(kernel), (int)at::cuda::current_device()};
  if (done.insert(key).second) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
template <typename T> const T* ptr(const torch::Tensor& t) { return t.numel() ? reinterpret_cast<const T*>(t.data_ptr()) : nullptr; }
struct HeadMajor { int ns, kp; };
HeadMajor head_major(const torch::Tensor& t, int S, int L, const char* name) {
  TORCH_CHECK(t.dim() == 3 && t.size(0) % 8 == 0 && t.size(1) == L && t.size(2) % C == 0, name, ": [8 ns, L, kp C]");
  const int ns = (int)(t.size(0) / 8), kp = (int)(t.size(2) / C);
  TORCH_CHECK((int64_t)ns * kp == S && (ns == 1 || kp % 128 == 0), name, ": S = ns kp, with kp a multiple of 128 when ns > 1");
  TORCH_CHECK(8LL * S * L < (1LL << 31), name, ": the head-major row index (8 S L) must fit 32 bits (hm_row)");
  return {ns, kp};
}
int num_sms() { return mw::sm_count(); }
void check_shapes(const torch::Tensor& m, const torch::Tensor& w8c, const char* name) {
  TORCH_CHECK(m.dim() == 3 && m.size(2) == D && w8c.dim() == 2 && w8c.size(0) == 8 * C && w8c.size(1) == D, name, ": d_msa 192, 8 x 8");
}
void check_mask(const torch::Tensor& t, int64_t n, const char* name) {
  TORCH_CHECK(t.numel() == 0 || (t.is_cuda() && t.scalar_type() == at::kByte && t.is_contiguous() && t.numel() == n), name, ": uint8 [", n, "] (or empty)");
}

// ops.cu's launch_pair_fwd / launch_pair_bwd
template <int DZ> void launch_pair_fwd(const pwa80::PairFwdParams& p, cudaStream_t st) {
  using G = pwa80::PairFwdCfg<DZ>;
  const int smem = G::FIXED + 8 * (p.L + 4) * 4;
  if (smem <= MWE_SMEM_MAX) {
    raise_smem(pwa80::pwa_pair_fwd_kernel<DZ>, MWE_SMEM_MAX);
    pwa80::pwa_pair_fwd_kernel<DZ><<<p.L, G::NTHR, smem, st>>>(p);
  } else {
    const int smem16 = G::FIXED + 8 * (p.L + 4) * 2;
    if (smem16 <= MWE_SMEM_MAX) {
      raise_smem(pwa80::pwa_pair_fwd_kernel<DZ, __nv_bfloat16>, MWE_SMEM_MAX);
      pwa80::pwa_pair_fwd_kernel<DZ, __nv_bfloat16><<<p.L, G::NTHR, smem16, st>>>(p);
    } else {
      raise_smem(pwa80::pwa_pair_fwd_kernel<DZ, __nv_bfloat16, true>, G::FIXED);
      pwa80::pwa_pair_fwd_kernel<DZ, __nv_bfloat16, true><<<p.L, G::NTHR, G::FIXED, st>>>(p);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int DZ> void launch_pair_bwd(const pwa80::PairBwdParams& p, cudaStream_t st) {
  using G = pwa80::PairBwdCfg<DZ>;
  const int smem = G::TILES + G::PREP + 16 * p.L;
  TORCH_CHECK(smem <= MWE_SMEM_MAX, "pair_bwd: L too long for shared memory");
  raise_smem(pwa80::pwa_pair_bwd_kernel<DZ, 1>, MWE_SMEM_MAX);
  pwa80::pwa_pair_bwd_kernel<DZ, 1><<<p.L, G::NTHR, smem, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int glue_ctas(int ntile) { return std::max(1, std::min(ntile, num_sms() * 2 / pwa80::GlueCfg<D, C>::NG)); }
int dgv_ctas(int ntile) { return std::min(ntile, num_sms()); }
}  // namespace

// z [L, L, DZ] bf16 (DZ 448 / 512), key mask uint8 [L] (empty: all valid), lnw / lnb fp32 [DZ], wb [8, DZ] bf16 -> w [8, L, L] bf16
void pair_fwd(torch::Tensor z, torch::Tensor mask, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wb, torch::Tensor w, double eps) {
  check_bf16(z, "z"); check_bf16(wb, "wb"); check_bf16(w, "w"); check_f32(lnw, "lnw"); check_f32(lnb, "lnb");
  const int L = (int)z.size(0), DZ = (int)z.size(2);
  TORCH_CHECK(z.dim() == 3 && z.size(1) == L && L % 16 == 0 && wb.sizes() == torch::IntArrayRef({8, DZ}) && w.sizes() == torch::IntArrayRef({8, L, L}), "pair_fwd shapes");
  check_mask(mask, L, "mask");
  const at::cuda::CUDAGuard guard(z.device());
  pwa80::PairFwdParams p;
  p.z = ptr<__nv_bfloat16>(z); p.mask = mask.numel() ? reinterpret_cast<const uint8_t*>(mask.data_ptr()) : nullptr; p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>();
  p.wb = ptr<__nv_bfloat16>(wb); p.w = reinterpret_cast<__nv_bfloat16*>(w.data_ptr()); p.L = L; p.eps = (float)eps;
  auto st = at::cuda::getCurrentCUDAStream();
  if (DZ == 448) launch_pair_fwd<448>(p, st);
  else if (DZ == 512) launch_pair_fwd<512>(p, st);
  else TORCH_CHECK(false, "pair_fwd: d_pair must be 448 or 512");
}

// ops.cu's pair_bwd at d_pair 448 / 512: dw fp32 [8 ns, L, L] -> dz bf16, pM fp32 [L, 8, DZ], pS fp32 [L, 8]
void pair_bwd(torch::Tensor z, torch::Tensor w, torch::Tensor dw, torch::Tensor mask, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wb, torch::Tensor dz, torch::Tensor pM,
              torch::Tensor pS, double eps) {
  check_bf16(z, "z"); check_bf16(w, "w"); check_bf16(wb, "wb"); check_bf16(dz, "dz"); check_f32(dw, "dw"); check_f32(lnw, "lnw"); check_f32(lnb, "lnb"); check_f32(pM, "pM"); check_f32(pS, "pS");
  const int L = (int)z.size(0), DZ = (int)z.size(2);
  TORCH_CHECK(z.dim() == 3 && z.size(1) == L && L % 16 == 0 && w.sizes() == torch::IntArrayRef({8, L, L}) && dw.dim() == 3 && dw.size(0) % 8 == 0 && dw.size(0) >= 8 &&
              dw.size(1) == L && dw.size(2) == L && dz.sizes() == z.sizes() && pM.numel() == (int64_t)L * 8 * DZ && pS.numel() == (int64_t)L * 8 &&
              wb.sizes() == torch::IntArrayRef({8, DZ}), "pair_bwd shapes");
  check_mask(mask, L, "mask");
  const at::cuda::CUDAGuard guard(z.device());
  pwa80::PairBwdParams p;
  p.z = ptr<__nv_bfloat16>(z); p.w = ptr<__nv_bfloat16>(w); p.dw = dw.data_ptr<float>(); p.mask = mask.numel() ? reinterpret_cast<const uint8_t*>(mask.data_ptr()) : nullptr;
  p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>(); p.wb = ptr<__nv_bfloat16>(wb); p.dz = reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()); p.pM = pM.data_ptr<float>();
  p.pS = pS.data_ptr<float>(); p.L = L; p.ns = (int)(dw.size(0) / 8); p.eps = (float)eps;
  auto st = at::cuda::getCurrentCUDAStream();
  if (DZ == 448) launch_pair_bwd<448>(p, st);
  else if (DZ == 512) launch_pair_bwd<512>(p, st);
  else TORCH_CHECK(false, "pair_bwd: d_pair must be 448 or 512");
}

void ln_v(torch::Tensor m, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wv, torch::Tensor v, torch::Tensor stats, double eps) {
  check_bf16(m, "m"); check_bf16(wv, "wv"); check_bf16(v, "v"); check_f32(lnw, "lnw"); check_f32(lnb, "lnb"); check_shapes(m, wv, "ln_v");
  const int S = (int)m.size(0), L = (int)m.size(1);
  const HeadMajor hm = head_major(v, S, L, "v");
  TORCH_CHECK(stats.numel() == 0 || (stats.is_cuda() && stats.scalar_type() == at::kFloat && stats.is_contiguous() && stats.numel() == (int64_t)S * L * 2), "stats: fp32 [S, L, 2]");
  const at::cuda::CUDAGuard guard(m.device());
  using G = pwa80::LnVCfg<D, C>;
  pwa80::LnVParams p;
  p.m = ptr<__nv_bfloat16>(m); p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>(); p.wv = ptr<__nv_bfloat16>(wv); p.v = reinterpret_cast<__nv_bfloat16*>(v.data_ptr());
  p.stats = stats.numel() ? reinterpret_cast<float2*>(stats.data_ptr()) : nullptr;
  p.S = S; p.L = L; p.ntile_s = (S + G::NTOK - 1) / G::NTOK; p.ntile = L * p.ntile_s; p.kp = hm.kp; p.ns = hm.ns; p.eps = (float)eps;
  auto st = at::cuda::getCurrentCUDAStream();
  const int grid = std::min(p.ntile, num_sms() * (G::SMEM <= 80 * 1024 ? 2 : 1));
  if (stats.numel()) {
    raise_smem(pwa80::pwa_ln_v_kernel<D, C, true>, G::SMEM);
    pwa80::pwa_ln_v_kernel<D, C, true><<<grid, G::NTHR, G::SMEM, st>>>(p);
  } else {
    raise_smem(pwa80::pwa_ln_v_kernel<D, C, false>, G::SMEM);
    pwa80::pwa_ln_v_kernel<D, C, false><<<grid, G::NTHR, G::SMEM, st>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_out(torch::Tensor m, torch::Tensor o, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wg, torch::Tensor wo, torch::Tensor keep, torch::Tensor out, double eps,
              double dscale) {
  check_bf16(m, "m"); check_bf16(o, "o"); check_bf16(wg, "wg"); check_bf16(wo, "wo"); check_bf16(out, "out"); check_f32(lnw, "lnw"); check_f32(lnb, "lnb");
  check_shapes(m, wg, "gate_out");
  const int S = (int)m.size(0), L = (int)m.size(1);
  TORCH_CHECK(wo.sizes() == torch::IntArrayRef({D, 8 * C}) && out.sizes() == m.sizes(), "gate_out shapes");
  const HeadMajor hm = head_major(o, S, L, "o");
  TORCH_CHECK(keep.numel() == 0 || (keep.is_cuda() && keep.scalar_type() == at::kBFloat16 && keep.is_contiguous() && keep.numel() == (int64_t)L * D), "keep: bf16 [L, D]");
  const at::cuda::CUDAGuard guard(m.device());
  using G = pwa80::GoCfg<D, C, NW_GO>;
  pwa80::GateOutParams p;
  p.m = ptr<__nv_bfloat16>(m); p.o = ptr<__nv_bfloat16>(o); p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>(); p.wg = ptr<__nv_bfloat16>(wg); p.wo = ptr<__nv_bfloat16>(wo);
  p.keep = keep.numel() ? ptr<__nv_bfloat16>(keep) : nullptr; p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.S = S; p.L = L; p.ntile_s = (S + G::NTOK - 1) / G::NTOK; p.ntile = L * p.ntile_s; p.kp = hm.kp; p.ns = hm.ns; p.eps = (float)eps; p.dscale = (float)dscale;
  raise_smem(pwa80::pwa_gate_out_kernel<D, C, NW_GO>, G::SMEM);
  pwa80::pwa_gate_out_kernel<D, C, NW_GO><<<std::min(p.ntile, num_sms()), G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> bwd_grids(int64_t S, int64_t L) {
  const int ntok = pwa80::GlueCfg<D, C>::NTOK;
  return {glue_ctas((int)(L * ((S + ntok - 1) / ntok))), dgv_ctas((int)(L * ((S + 127) / 128)))};
}

void glue(torch::Tensor m, torch::Tensor dres, torch::Tensor o, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wg, torch::Tensor wo, torch::Tensor keep, torch::Tensor dO,
          torch::Tensor dgp, torch::Tensor part, double eps, double dscale) {
  check_bf16(m, "m"); check_bf16(dres, "dres"); check_bf16(o, "o"); check_bf16(wg, "wg"); check_bf16(wo, "wo"); check_bf16(dO, "dO"); check_bf16(dgp, "dgp");
  check_f32(lnw, "lnw"); check_f32(lnb, "lnb"); check_f32(part, "part"); check_shapes(m, wg, "glue");
  const int S = (int)m.size(0), L = (int)m.size(1);
  const HeadMajor hm = head_major(o, S, L, "o");
  TORCH_CHECK(dres.sizes() == m.sizes() && dO.sizes() == o.sizes() && dgp.sizes() == o.sizes() && wo.sizes() == torch::IntArrayRef({D, 8 * C}), "glue shapes");
  TORCH_CHECK(keep.numel() == 0 || (keep.is_cuda() && keep.scalar_type() == at::kBFloat16 && keep.is_contiguous() && keep.numel() == (int64_t)L * D), "keep: bf16 [L, D]");
  const at::cuda::CUDAGuard guard(m.device());
  using G = pwa80::GlueCfg<D, C>;
  pwa80::GlueParams p;
  p.m = ptr<__nv_bfloat16>(m); p.dres = ptr<__nv_bfloat16>(dres); p.o = ptr<__nv_bfloat16>(o); p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>();
  p.wg = ptr<__nv_bfloat16>(wg); p.wo = ptr<__nv_bfloat16>(wo); p.keep = keep.numel() ? ptr<__nv_bfloat16>(keep) : nullptr;
  p.dO = reinterpret_cast<__nv_bfloat16*>(dO.data_ptr()); p.dgp = reinterpret_cast<__nv_bfloat16*>(dgp.data_ptr()); p.part = part.data_ptr<float>();
  p.S = S; p.L = L; p.kp = hm.kp; p.ns = hm.ns; p.eps = (float)eps; p.dscale = (float)dscale;
  p.ntile_s = (S + G::NTOK - 1) / G::NTOK; p.ntile = L * p.ntile_s;
  const int nbx = glue_ctas(p.ntile);
  TORCH_CHECK(part.numel() == (int64_t)nbx * G::NG * 2 * D * G::GCH, "glue: part [nbx, NG, 2 D GCH]");
  raise_smem(pwa80::pwa_glue_kernel<D, C>, G::SMEM);
  pwa80::pwa_glue_kernel<D, C><<<dim3(nbx, G::NG), G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dgv_bwd(torch::Tensor m, torch::Tensor dres, torch::Tensor dgp, torch::Tensor dv, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wg, torch::Tensor wv, torch::Tensor dm,
             torch::Tensor part, double eps) {
  check_bf16(m, "m"); check_bf16(dres, "dres"); check_bf16(dgp, "dgp"); check_bf16(dv, "dv"); check_bf16(wg, "wg"); check_bf16(wv, "wv"); check_bf16(dm, "dm");
  check_f32(lnw, "lnw"); check_f32(lnb, "lnb"); check_f32(part, "part"); check_shapes(m, wg, "dgv_bwd");
  const int S = (int)m.size(0), L = (int)m.size(1);
  const HeadMajor hm = head_major(dgp, S, L, "dgp");
  TORCH_CHECK(dres.sizes() == m.sizes() && dm.sizes() == m.sizes() && dv.sizes() == dgp.sizes() && wv.sizes() == wg.sizes(), "dgv_bwd shapes");
  const at::cuda::CUDAGuard guard(m.device());
  using G = pwa80::DgvCfg<D, C>;
  pwa80::DgvParams p;
  p.m = ptr<__nv_bfloat16>(m); p.dres = ptr<__nv_bfloat16>(dres); p.dgp = ptr<__nv_bfloat16>(dgp); p.dv = ptr<__nv_bfloat16>(dv); p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>();
  p.wg = ptr<__nv_bfloat16>(wg); p.wv = ptr<__nv_bfloat16>(wv); p.dm = reinterpret_cast<__nv_bfloat16*>(dm.data_ptr()); p.part = part.data_ptr<float>();
  p.S = S; p.L = L; p.ntile_s = (S + G::NTOK - 1) / G::NTOK; p.ntile = L * p.ntile_s; p.kp = hm.kp; p.ns = hm.ns; p.eps = (float)eps;
  const int nb = dgv_ctas(p.ntile);
  TORCH_CHECK(part.numel() == (int64_t)nb * (8 * C * D + 2 * D), "dgv_bwd: part [nb, 8 C D + 2 D]");
  raise_smem(pwa80::pwa_dgv_bwd_kernel<D, C>, G::SMEM);
  pwa80::pwa_dgv_bwd_kernel<D, C><<<nb, G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("pair_fwd", &pair_fwd);
  mod.def("pair_bwd", &pair_bwd);
  mod.def("ln_v", &ln_v);
  mod.def("gate_out", &gate_out);
  mod.def("bwd_grids", &bwd_grids);
  mod.def("glue", &glue);
  mod.def("dgv_bwd", &dgv_bwd);
}
