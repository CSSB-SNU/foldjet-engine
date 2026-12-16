// attn_fwd_tf32_n64_sm120.cu -- torch binding of attn_fwd_tf32_n64_sm120.cuh, the fp32 (TF32) inference core with 64-query CTAs: the RTX
// 5090 at an odd multiple of 64 tokens. Built as it is and with -DAA80_TF32_RNA, as ops_tf32.cu is.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_fwd_tf32_n64_sm120.cuh"

namespace {

void check_f32t(const torch::Tensor& t, const char* name, int64_t T, int64_t ld, int64_t cols) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.dim() == 2 && t.stride(1) == 1 && t.stride(0) == ld && ld >= cols && ld % 4 == 0, name, ": a fp32 CUDA view [T][ld], ld a multiple of 4");
  TORCH_CHECK((t.storage_offset() + (T - 1) * ld + cols) * 4 <= (int64_t)t.storage().nbytes() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, ": extents / alignment");
}

template <class G>
void launch(const aa80n64::Fwd32Params& p, int A) {
  static bool set[64] = {};
  const int dev = at::cuda::current_device() & 63;
  if (!set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(aa80n64::attn_fwd_tf32_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM));
    set[dev] = true;
  }
  dim3 grid(p.L / aa80n64::BQ64, A, p.H);
  aa80n64::attn_fwd_tf32_kernel<G><<<grid, G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// The operands of attn_fwd_tf32 of ops_tf32.cu without the per-sample key penalties: with `gate`, sigmoid(g) o is written to `out` (which may
// be q); without, o and lse [A][H][L]. kmask: a bool [1 or A, n <= L] key mask, or empty. L a multiple of 64.
void attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias, torch::Tensor gate, torch::Tensor out, torch::Tensor lse, int64_t A, int64_t L, int64_t H,
              int64_t hd, int64_t ldq, int64_t ldk, int64_t ldv, int64_t ldg, int64_t ldo, double scl, double bscl, torch::Tensor kmask) {
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == H * L * L && reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16 == 0,
              "attn_fwd_tf32_n64: bias [H, L, L] fp32 contiguous");
  TORCH_CHECK(L % 64 == 0 && L >= 64 && A >= 1 && A <= 65535 && H <= 65535, "attn_fwd_tf32_n64: L a multiple of 64");
  const int64_t T = A * L, cols = H * hd;
  check_f32t(q, "attn_fwd_tf32_n64 q", T, ldq, cols); check_f32t(k, "attn_fwd_tf32_n64 k", T, ldk, cols); check_f32t(v, "attn_fwd_tf32_n64 v", T, ldv, cols);
  check_f32t(out, "attn_fwd_tf32_n64 out", T, ldo, cols);
  const bool gated = gate.numel() > 0;
  aa80n64::Fwd32Params p;
  p.q = q.data_ptr<float>(); p.k = k.data_ptr<float>(); p.v = v.data_ptr<float>(); p.bias = bias.data_ptr<float>(); p.out = out.data_ptr<float>();
  p.gate = nullptr; p.lse = nullptr;
  if (gated) { check_f32t(gate, "attn_fwd_tf32_n64 gate", T, ldg, cols); p.gate = gate.data_ptr<float>(); }
  else {
    TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous() && lse.numel() == A * H * L, "attn_fwd_tf32_n64: lse fp32 [A, H, L]");
    p.lse = lse.data_ptr<float>();
  }
  p.kpen = nullptr; p.kps = 0;
  p.kmb = nullptr; p.kms = 0; p.kml = 0;
  if (kmask.numel() > 0) {
    TORCH_CHECK(kmask.is_cuda() && kmask.element_size() == 1 && kmask.dim() == 2 && kmask.stride(1) == 1 && (kmask.size(0) == 1 || kmask.size(0) == A) &&
                kmask.size(1) <= L, "attn_fwd_tf32_n64: kmask bool [1 or A, n <= L]");
    p.kmb = reinterpret_cast<const uint8_t*>(kmask.data_ptr()); p.kms = kmask.size(0) > 1 ? kmask.stride(0) : 0; p.kml = (int)kmask.size(1);
  }
  p.ldq = ldq; p.ldk = ldk; p.ldv = ldv; p.ldg = ldg; p.ldo = ldo; p.ss = L; p.L = (int)L; p.H = (int)H; p.scl = (float)scl; p.bscl = (float)bscl;
  const at::cuda::CUDAGuard guard(q.device());
#define N64(HD, MINB, GATE) if (hd == HD && gated == GATE) { launch<aa80n64::Fwd32Cfg<HD, 2, MINB, GATE, 0>>(p, (int)A); return; }
  N64(32, 2, 0) N64(32, 2, 1) N64(48, 1, 0) N64(48, 1, 1) N64(64, 1, 0) N64(64, 1, 1)
#undef N64
  TORCH_CHECK(false, "attn_fwd_tf32_n64: head dim 32 / 48 / 64");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn_fwd", &attn_fwd); }
