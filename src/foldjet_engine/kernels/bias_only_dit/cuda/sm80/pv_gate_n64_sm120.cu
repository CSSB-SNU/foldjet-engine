// pv_gate_n64_sm120.cu -- the bf16 core of pv_gate_sm80.cuh with CTAs of four warps (64 queries), for the RTX 5090 (sm_120a) at an odd
// multiple of 64 tokens, which the 128-query CTAs of ops.cu do not divide. The kernel template is the shared one (a warp owns 16 queries and
// takes everything else from its configuration), only the configuration and the instantiations are here, so the sm_80 build of ops.cu and
// its key stay as they are.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "pv_gate_sm80.cuh"

namespace {
using bf = __nv_bfloat16;

template <int DH_, int NST_, int SG_>
struct PvCfg64 {
  static constexpr int DH = DH_, NT = DH_ / 8, NTHR = 128, QT = 64, KC = 64, SG = SG_, NST = NST_;
  static constexpr int PROW = KC * 2 + 16;
  static constexpr int VROW = DH_ * 2 + 16;
  static constexpr int PBYTES = QT * PROW, VBYTES = KC * VROW, STAGE = PBYTES + SG_ * VBYTES;
  static constexpr int SMEM = NST_ * STAGE;
};

void check_view(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 2 && t.stride(1) == 1, what, " must be a CUDA bf16 matrix with unit column stride");
  TORCH_CHECK(t.size(0) <= 1 || t.stride(0) % 8 == 0, what, " must have a row stride that is a multiple of 8 elements");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0, what, " must be 16-byte aligned");
}

template <int DH, int SG>
void launch(const bo80::PvParams& p) {
  using G = PvCfg64<DH, 2, SG>;
  static bool set[64] = {};
  const int dev = at::cuda::current_device() & 63;
  if (!set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(bo80::pv_gate_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM));
    set[dev] = true;
  }
  const dim3 grid((unsigned)(p.L / G::QT), (unsigned)p.nh, (unsigned)((p.S + SG - 1) / SG));
  bo80::pv_gate_kernel<G><<<grid, G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int DH>
void launch_sg(const bo80::PvParams& p, int sg) {
  switch (sg) {
    case 1: launch<DH, 1>(p); break;
    case 2: launch<DH, 2>(p); break;
    case 3: launch<DH, 3>(p); break;
    default: launch<DH, 4>(p); break;
  }
}
}  // namespace

// As pv_gate of ops.cu (same operands; a two-stage ring), L a multiple of 64.
void pv_gate(torch::Tensor v, torch::Tensor P, torch::Tensor out, torch::Tensor g, int64_t S, int64_t nh, int64_t dh, int64_t sg, torch::Tensor kmask) {
  check_view(v, "v"); check_view(out, "out");
  const bool gate = g.numel() > 0;
  if (gate) check_view(g, "g");
  TORCH_CHECK(P.is_cuda() && P.scalar_type() == torch::kBFloat16 && P.is_contiguous() && P.dim() == 2, "P must be a contiguous CUDA bf16 [nh L, L]");
  const int64_t L = P.size(1);
  TORCH_CHECK(P.size(0) == nh * L && L % 64 == 0, "P must be [nh L, L] with L a multiple of 64");
  TORCH_CHECK(v.size(0) == S * L && out.size(0) == S * L && v.size(1) >= nh * dh && out.size(1) >= nh * dh && (!gate || (g.size(0) == S * L && g.size(1) >= nh * dh)), "bad operand sizes");
  TORCH_CHECK(sg >= 1 && sg <= 4, "a CTA takes 1 to 4 samples");
  c10::cuda::CUDAGuard guard(v.device());
  const uint8_t* kmb = nullptr;
  if (kmask.numel() > 0) {
    TORCH_CHECK(kmask.is_cuda() && kmask.element_size() == 1 && kmask.is_contiguous() && kmask.numel() == L, "kmask must be a contiguous bool [L]");
    kmb = reinterpret_cast<const uint8_t*>(kmask.data_ptr());
  }
  bo80::PvParams p{reinterpret_cast<const bf*>(P.data_ptr()), reinterpret_cast<const bf*>(v.data_ptr()), gate ? reinterpret_cast<const bf*>(g.data_ptr()) : nullptr,
                   reinterpret_cast<bf*>(out.data_ptr()), (int)L, (int)nh, (int)S, v.stride(0), gate ? g.stride(0) : 0, out.stride(0), dh, dh, dh, kmb};
  switch (dh) {
    case 32: launch_sg<32>(p, (int)sg); break;
    case 48: launch_sg<48>(p, (int)sg); break;
    case 64: launch_sg<64>(p, (int)sg); break;
    default: TORCH_CHECK(false, "head width must be 32, 48 or 64");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("pv_gate", &pv_gate); }
