// cond_ln_wide.cu -- the A100 (sm_80) AdaLN conditioning rows at d_cond 512 (OpenDDE-v2's token DiT): aff = LN(cond) w [P, 512] (+ the
// (mean, rstd) of every row), adaln_rows.cuh's cond_ln_kernel instantiated at this width. A separate extension (built by
// kernels/adaln/cuda/sm80.py ``_wide_ext``), so ops.cu keeps its source and the content keys of the sm_80 / sm_120a builds.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include "adaln_rows.cuh"

namespace {
using namespace adl;

void check_rows(const at::Tensor& t, const char* name, int64_t cols) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.size(1) == cols && t.stride(1) == 1, name, ": a CUDA [rows, ", cols, "] view with unit column stride");
  const int64_t es = t.element_size();
  TORCH_CHECK(t.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % (4 * es) == 0, name, ": rows must start on a ", 4 * es, "-byte boundary");
}

void cond_ln(at::Tensor cond, at::Tensor w, at::Tensor aff, c10::optional<at::Tensor> st, double eps) {
  constexpr int D = 512;
  const int64_t P = cond.size(0);
  check_rows(cond, "cond_ln cond", D);
  check_rows(aff, "cond_ln aff", D);
  TORCH_CHECK(aff.is_contiguous() && aff.size(0) == P && aff.scalar_type() == cond.scalar_type(), "cond_ln: aff [P, 512] contiguous, in cond's dtype");
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == D && w.scalar_type() == at::kFloat && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "cond_ln w: a 16-byte aligned contiguous fp32 vector of 512");
  if (st) TORCH_CHECK(st->is_cuda() && st->is_contiguous() && st->scalar_type() == at::kFloat && st->numel() == 2 * P, "cond_ln: st [P, 2] fp32");
  const at::cuda::CUDAGuard g(cond.device());
  float2* stp = st ? reinterpret_cast<float2*>(st->data_ptr()) : nullptr;
  const unsigned grid = (unsigned)((P + RW - 1) / RW);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (cond.scalar_type() == at::kFloat) {
    cond_ln_kernel<D, float><<<grid, RW * 32, 0, stream>>>(cond.data_ptr<float>(), cond.stride(0), w.data_ptr<float>(), aff.data_ptr<float>(), stp, P, (float)eps);
  } else {
    TORCH_CHECK(cond.scalar_type() == at::kBFloat16, "cond_ln: fp32 or bf16 rows");
    cond_ln_kernel<D, bf><<<grid, RW * 32, 0, stream>>>(reinterpret_cast<const bf*>(cond.data_ptr()), cond.stride(0), w.data_ptr<float>(),
                                                         reinterpret_cast<bf*>(aff.data_ptr()), stp, P, (float)eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// the training backward of cond_ln at width 512 (ops.cu's cond_ln_bwd): dcond [M, 512] (+ dextra), pw [blocks, 512] fp32 = the column sums of
// dcond_aff cond_hat, one row per block
void cond_ln_bwd(at::Tensor dca, at::Tensor cond, at::Tensor cst, at::Tensor w, c10::optional<at::Tensor> dextra, at::Tensor dcond, at::Tensor pw) {
  constexpr int D = 512;
  const int64_t M = cond.size(0);
  check_rows(cond, "cond_ln_bwd cond", D);
  TORCH_CHECK(cond.is_contiguous(), "cond_ln_bwd: contiguous cond");
  TORCH_CHECK(dca.is_cuda() && dca.is_contiguous() && dca.scalar_type() == at::kFloat && dca.size(0) == M && dca.size(1) == D, "cond_ln_bwd: dca [M, 512] fp32");
  TORCH_CHECK(cst.is_cuda() && cst.is_contiguous() && cst.scalar_type() == at::kFloat && cst.numel() == 2 * M, "cond_ln_bwd: cst [M, 2] fp32");
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == D && w.scalar_type() == at::kFloat && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "cond_ln_bwd w: a 16-byte aligned contiguous fp32 vector of 512");
  TORCH_CHECK(dcond.is_cuda() && dcond.is_contiguous() && dcond.size(0) == M && dcond.size(1) == D && dcond.scalar_type() == cond.scalar_type(),
              "cond_ln_bwd: dcond like cond");
  if (dextra) TORCH_CHECK(dextra->is_cuda() && dextra->is_contiguous() && dextra->scalar_type() == cond.scalar_type() && dextra->size(0) == M,
                          "cond_ln_bwd: dextra like cond");
  TORCH_CHECK(pw.is_cuda() && pw.is_contiguous() && pw.scalar_type() == at::kFloat && pw.dim() == 2 && pw.size(1) == D, "cond_ln_bwd: pw [blocks, 512] fp32");
  const at::cuda::CUDAGuard g(cond.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const float2* cs = reinterpret_cast<const float2*>(cst.data_ptr());
  if (cond.scalar_type() == at::kFloat) {
    cond_ln_bwd_kernel<D, float><<<(unsigned)pw.size(0), RW * 32, 0, stream>>>(dca.data_ptr<float>(), cond.data_ptr<float>(), cs, w.data_ptr<float>(),
        dextra ? dextra->data_ptr<float>() : nullptr, dcond.data_ptr<float>(), pw.data_ptr<float>(), M);
  } else {
    TORCH_CHECK(cond.scalar_type() == at::kBFloat16, "cond_ln_bwd: fp32 or bf16 rows");
    cond_ln_bwd_kernel<D, bf><<<(unsigned)pw.size(0), RW * 32, 0, stream>>>(dca.data_ptr<float>(), reinterpret_cast<const bf*>(cond.data_ptr()), cs, w.data_ptr<float>(),
        dextra ? reinterpret_cast<const bf*>(dextra->data_ptr()) : nullptr, reinterpret_cast<bf*>(dcond.data_ptr()), pw.data_ptr<float>(), M);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cond_ln", &cond_ln);
  m.def("cond_ln_bwd", &cond_ln_bwd);
}
