// pair_bwd_wide.cu -- the A100 (sm_80) backward of the generic pair bias at d_pair 448 (Mol-1's diffusion pair): aux_sm80.cuh's
// pair_bias_gen_bwd_kernel instantiated at C = 448 (a multiple of 64: PbBwdCfg's 16-element tile) for 8 / 12 / 16 / 24 heads, bf16 or fp32
// pair. A separate extension (built by kernels/augmented_attention/cuda/sm80.py ``_wide_bwd_ext``), so ops.cu keeps its source and the
// content keys of the sm_80 / sm_120a builds. The host function is ops.cu's ``pair_bias_gen_bwd`` at this width.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_bwd_dkv_sm80.cuh"  // (sm80_common.cuh and the helpers aux_sm80.cuh reads, as ops.cu includes them)
#include "aux_sm80.cuh"

#define AA80_SMEM_CAP (160 * 1024)

namespace {
constexpr int C = 448;

template <int H, typename T>
void launch(const torch::Tensor& z, const torch::Tensor& wcm, const torch::Tensor& db, torch::Tensor& dz, torch::Tensor& pw, const unsigned char* kvp, int64_t N,
            int64_t NZ, int64_t rows, double eps) {
  using G = aa80::PbBwdCfg<C, H>;
  const size_t smem = (size_t)G::smem(H);
  TORCH_CHECK(smem <= AA80_SMEM_CAP, "pair_bias_gen_bwd (448): C x H too large for shared memory");
  static bool set[64] = {};
  const int dev = at::cuda::current_device() & 63;
  if (!set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(aa80::pair_bias_gen_bwd_kernel<H, C, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, AA80_SMEM_CAP));
    set[dev] = true;
  }
  dim3 grid((unsigned)((NZ + G::TE - 1) / G::TE), (unsigned)((NZ + rows - 1) / rows));
  TORCH_CHECK(pw.numel() >= (int64_t)grid.x * grid.y * H * C, "pair_bias_gen_bwd (448): pw needs ", (int64_t)grid.x * grid.y * H * C, " floats");
  aa80::pair_bias_gen_bwd_kernel<H, C, T><<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const T*>(z.data_ptr()), wcm.data_ptr<float>(), db.data_ptr<float>(), reinterpret_cast<T*>(dz.data_ptr()), pw.data_ptr<float>(), (int)N, (int)NZ,
      (int)rows, kvp, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_h(int64_t H, const torch::Tensor& z, const torch::Tensor& wcm, const torch::Tensor& db, torch::Tensor& dz, torch::Tensor& pw, const unsigned char* kvp, int64_t N,
              int64_t NZ, int64_t rows, double eps) {
  if (H == 8) launch<8, T>(z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
  else if (H == 12) launch<12, T>(z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
  else if (H == 16) launch<16, T>(z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
  else if (H == 24) launch<24, T>(z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
  else TORCH_CHECK(false, "pair_bias_gen_bwd (448): heads 8, 12, 16 or 24");
}

// dz [NZ, NZ, 448] (z's dtype) and the per-block partials pw [grid.x grid.y, H, 448] fp32 of dW' from z, wcm = W' channel-major [448, H] fp32 and
// db [H, N, N] fp32 (natural units, summed over the samples); kv (bool [NZ] or empty) drops dbias on masked keys
void pair_bias_gen_bwd(torch::Tensor z, torch::Tensor wcm, torch::Tensor db, torch::Tensor dz, torch::Tensor pw, torch::Tensor kv, int64_t N, int64_t NZ, double eps,
                       int64_t rows) {
  TORCH_CHECK(z.is_cuda() && (z.scalar_type() == at::kBFloat16 || z.scalar_type() == at::kFloat) && dz.is_cuda() && dz.scalar_type() == z.scalar_type() && z.is_contiguous() &&
                  dz.is_contiguous() && dz.numel() == z.numel(),
              "pair_bias_gen_bwd (448): z and dz contiguous CUDA tensors of one dtype (bf16 or fp32)");
  const int64_t H = wcm.size(1);
  TORCH_CHECK(z.numel() == NZ * NZ * C && NZ <= N && N % 64 == 0 && rows >= 1 && wcm.dim() == 2 && wcm.size(0) == C && wcm.scalar_type() == at::kFloat && wcm.is_contiguous() &&
                  wcm.is_cuda(),
              "pair_bias_gen_bwd (448): z [NZ, NZ, 448], wcm fp32 [448, H]");
  TORCH_CHECK(db.is_cuda() && db.scalar_type() == at::kFloat && db.is_contiguous() && db.numel() == H * N * N, "pair_bias_gen_bwd (448): db fp32 [H, N, N]");
  TORCH_CHECK(pw.is_cuda() && pw.scalar_type() == at::kFloat && pw.is_contiguous(), "pair_bias_gen_bwd (448): pw fp32");
  const unsigned char* kvp = nullptr;
  if (kv.numel() != 0) {
    TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == at::kBool && kv.is_contiguous() && kv.numel() == NZ, "pair_bias_gen_bwd (448): kv a bool CUDA tensor [NZ]");
    kvp = reinterpret_cast<const unsigned char*>(kv.data_ptr());
  }
  const at::cuda::CUDAGuard guard(z.device());
  if (z.scalar_type() == at::kBFloat16) launch_h<__nv_bfloat16>(H, z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
  else launch_h<float>(H, z, wcm, db, dz, pw, kvp, N, NZ, rows, eps);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("pair_bias_gen_bwd", &pair_bias_gen_bwd); }
