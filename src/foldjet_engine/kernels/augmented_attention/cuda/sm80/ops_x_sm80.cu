// ops_x_sm80.cu -- A100 (sm_80) only: the generic pair-bias backward (aux_sm80.cuh pair_bias_gen_bwd_kernel, unchanged) at the pair widths
// of FoldJet Mol-1, 320 and 448 (16 heads), which the shared extension (ops.cu) does not instantiate. The kernel is generic in C (a multiple
// of 64, up to 512; a tile of 16 elements past 256, as at 384 / 512). Only this file's extension (sm80.py ``_ext_x``) compiles it: ops.cu, the
// extensions built from it (A100 and the RTX 5090's sm_120a build) and their keys are untouched. The shared module body is kept (its
// PYBIND11_MODULE renamed into a plain function), then ``pair_bias_gen_bwd_x`` is added.
#include <torch/extension.h>
#pragma push_macro("PYBIND11_MODULE")
#undef PYBIND11_MODULE
#define PYBIND11_MODULE(name, variable) static void aa80_shared_defs(pybind11::module_& variable)
#include "ops.cu"
#pragma pop_macro("PYBIND11_MODULE")

namespace {
// ``pair_bias_gen_bwd`` at C 320 / 448 with 16 heads (same arguments, same per-block partials pw [grid.x grid.y, H, C])
void pair_bias_gen_bwd_x(torch::Tensor z, torch::Tensor wcm, torch::Tensor db, torch::Tensor dz, torch::Tensor pw, torch::Tensor kv, int64_t N,
                         int64_t NZ, double eps, int64_t rows) {
  TORCH_CHECK(z.is_cuda() && (z.scalar_type() == at::kBFloat16 || z.scalar_type() == at::kFloat) && dz.is_cuda() && dz.scalar_type() == z.scalar_type() &&
                  z.is_contiguous() && dz.is_contiguous() && dz.numel() == z.numel(),
              "pair_bias_gen_bwd_x: z and dz contiguous CUDA tensors of one dtype (bf16 or fp32)");
  const int64_t C = z.numel() / (NZ * NZ), H = wcm.size(1);
  TORCH_CHECK((C == 320 || C == 448) && H == 16 && z.numel() == NZ * NZ * C && NZ <= N && N % 64 == 0 && rows >= 1 && wcm.dim() == 2 &&
                  wcm.size(0) == C && wcm.scalar_type() == at::kFloat && wcm.is_contiguous() && wcm.is_cuda(),
              "pair_bias_gen_bwd_x: z [NZ, NZ, C] with C 320 / 448, wcm fp32 [C, 16]");
  check_f32(db, "pair_bias_gen_bwd_x db", H * N * N);
  TORCH_CHECK(pw.is_cuda() && pw.scalar_type() == at::kFloat && pw.is_contiguous(), "pair_bias_gen_bwd_x: pw fp32");
  const unsigned char* kvp = mask_bytes(kv, NZ, "pair_bias_gen_bwd_x");
  const at::cuda::CUDAGuard guard(z.device());
  auto go = [&](auto tag) {
    using T = decltype(tag);
    if (C == 320) launch_gen_bwd<16, 320, T>(z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
    else launch_gen_bwd<16, 448, T>(z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
  };
  if (z.scalar_type() == at::kBFloat16) go(__nv_bfloat16{});
  else go(float{});
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  aa80_shared_defs(m);
  m.def("pair_bias_gen_bwd_x", &pair_bias_gen_bwd_x);
}
