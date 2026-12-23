// attn_fwd_n64_sm120.cu -- the gated and ungated inference cores of attn_fwd_sm80.cuh with CTAs of four warps (64 queries), for the RTX 5090 (sm_120a) at
// an odd multiple of 64 tokens: the 128-query CTAs of ops.cu would need the call padded to the next multiple of 128. The kernel template is
// the shared one (a warp owns 16 queries whatever the CTA size), only the instantiations are here, so the sm_80 build of ops.cu and its key
// stay as they are.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "attn_fwd_sm80.cuh"

namespace {

template <class G>
void launch(const aa80::FwdParams& p, int A) {
  static bool set[64] = {};
  const int dev = at::cuda::current_device() & 63;
  if (!set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(aa80::attn_fwd_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM));
    set[dev] = true;
  }
  dim3 grid(p.L / G::BQ, A, p.H);
  aa80::attn_fwd_kernel<G><<<grid, G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_tokens(const torch::Tensor& t, const char* name, int64_t T, int64_t ld, int64_t cols) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, name, ": a bf16 CUDA tensor");
  TORCH_CHECK(ld >= cols && ld % 8 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, ": row stride / alignment");
  TORCH_CHECK((t.storage_offset() + (T - 1) * ld + cols) * t.element_size() <= (int64_t)t.storage().nbytes(), name, ": tensor extents");
}

}  // namespace

// sigmoid(g) softmax(scl q k^T + bias) v (mode 2: without the gate, `gate` not read) written to `out` (which may be q), A samples of L tokens
// sharing bias [H][L][L] bf16. mode 0
// (MODE_GATE: bias in base-2 units times bscl, head dim 16 / 32 / 48), 2 (MODE_PLAIN) or 3 (MODE_PGATE; both: bias in raw units, head dim
// 32 / 48 / 64); kmask as
// attn_fwd_km of ops.cu (a bool [1 or A, n <= L] key mask, or empty). L a multiple of 64.
void attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias, torch::Tensor gate, torch::Tensor out, int64_t A, int64_t L, int64_t H,
              int64_t hd, int64_t ldq, int64_t ldk, int64_t ldv, int64_t ldg, int64_t ldo, double scl, double bscl, int64_t mode, torch::Tensor kmask) {
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kBFloat16 && bias.is_contiguous() && bias.numel() == H * L * L, "attn_fwd_n64: bias [H, L, L] bf16 contiguous");
  TORCH_CHECK(L % 64 == 0 && L >= 64 && A >= 1 && A <= 65535 && H <= 65535, "attn_fwd_n64: L a multiple of 64");
  const int64_t T = A * L, cols = H * hd;
  check_tokens(q, "attn_fwd_n64 q", T, ldq, cols); check_tokens(k, "attn_fwd_n64 k", T, ldk, cols); check_tokens(v, "attn_fwd_n64 v", T, ldv, cols);
  check_tokens(gate, "attn_fwd_n64 gate", T, ldg, cols); check_tokens(out, "attn_fwd_n64 out", T, ldo, cols);
  aa80::FwdParams p;
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()); p.k = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  p.v = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()); p.bias = reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr());
  p.gate = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()); p.out = out.data_ptr(); p.lse = nullptr;
  p.kpen = nullptr; p.kps = 0;
  p.ldq = ldq; p.ldk = ldk; p.ldv = ldv; p.ldg = ldg; p.ldo = ldo; p.ss = L; p.L = (int)L; p.H = (int)H; p.scl = (float)scl; p.bscl = (float)bscl;
  p.kmb = nullptr; p.kms = 0; p.kml = 0;
  if (kmask.numel() > 0) {
    TORCH_CHECK(kmask.is_cuda() && kmask.element_size() == 1 && kmask.dim() == 2 && kmask.stride(1) == 1 && (kmask.size(0) == 1 || kmask.size(0) == A) &&
                kmask.size(1) <= L, "attn_fwd_n64: kmask bool [1 or A, n <= L]");
    p.kmb = reinterpret_cast<const uint8_t*>(kmask.data_ptr()); p.kms = kmask.size(0) > 1 ? kmask.stride(0) : 0; p.kml = (int)kmask.size(1);
  }
  const at::cuda::CUDAGuard guard(q.device());
#define N64(HD, MODE) if (hd == HD && mode == MODE) { launch<aa80::FwdCfg<HD, 1, 4, 2, MODE, 0, 4, 32>>(p, (int)A); return; }
  N64(16, 0) N64(32, 0) N64(48, 0) N64(32, 2) N64(48, 2) N64(64, 2) N64(32, 3) N64(48, 3) N64(64, 3)
#undef N64
  TORCH_CHECK(false, "attn_fwd_n64: head dim 16 / 32 / 48 (mode 0) or 32 / 48 / 64 (modes 2, 3)");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn_fwd", &attn_fwd); }
