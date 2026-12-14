// wide_stats_odd.cu -- the two LayerNorm statistics kernels of the A100 / RTX 5090 "wide" TriMul (wide_rows.cuh) at the widths that are
// not one of wide_ops.cu's instantiations: D = H = 320 / 448 (Mol-1, one direction, inference). The same templates, the same launch
// shapes as wide_ops.cu's stats_rows / stats_cm; a separate extension so the existing wide_ops builds stay as they are.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "wide_rows.cuh"

namespace {

int num_sms() {
  static int n = 0;
  if (n == 0) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, at::cuda::current_device());
  return n;
}
inline cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }
template <class E> inline const typename E::T* cp(const torch::Tensor& t) { return reinterpret_cast<const typename E::T*>(t.data_ptr()); }
inline bool is_f32(const torch::Tensor& t) {
  TORCH_CHECK(t.scalar_type() == at::kBFloat16 || t.scalar_type() == at::kFloat, "wide TriMul: bf16 or fp32 tensors");
  return t.scalar_type() == at::kFloat;
}
inline float2* mf2(torch::Tensor& t) { return reinterpret_cast<float2*>(t.data_ptr<float>()); }
template <class E> int rows_per_pass(int D) { const int g = D / E::VEC, lpr = g < 32 ? g : 32; return 8 * (32 / lpr); }

}  // namespace

template <class E>
void stats_rows_t(torch::Tensor z, torch::Tensor st, double eps) {
  const int T = (int)z.size(0), D = (int)z.size(1);
  const int rpp = rows_per_pass<E>(D);
  const int grid = std::max(1, std::min((T + rpp - 1) / rpp, num_sms() * 8));
  float2* o = mf2(st);
#define RS(DD) if (D == DD) { a100::ln_stats_rows_kernel<DD, E><<<grid, 256, 0, stream()>>>(cp<E>(z), o, T, (float)eps); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  RS(320) RS(448)
#undef RS
  TORCH_CHECK(false, "stats_rows (odd widths): unsupported width ", D);
}
void stats_rows(torch::Tensor z, torch::Tensor st, double eps) {
  TORCH_CHECK(z.is_contiguous() && z.dim() == 2 && st.is_contiguous() && st.numel() == 2 * z.size(0), "stats_rows: z [T, D], st [T, 2]");
  if (is_f32(z)) stats_rows_t<a100::F32>(z, st, eps); else stats_rows_t<a100::Bf16>(z, st, eps);
}

template <class E>
void stats_cm_t(torch::Tensor x, torch::Tensor st, double eps) {
  const int H = (int)x.size(0), M = (int)x.size(1);
  constexpr int V = E::VEC;
  constexpr int TPL4 = 4 / E::BYTES;
  const bool wide = M % (32 * V) == 0 && M / (32 * V) >= 2 * num_sms();
  float2* o = mf2(st);
#define CM(HH) if (H == HH) { if (wide) a100::ln_stats_cm_kernel<HH, V, E><<<M / (32 * V), 256, 0, stream()>>>(cp<E>(x), o, M, (float)eps); \
                              else a100::ln_stats_cm_kernel<HH, TPL4, E><<<M / (32 * TPL4), 256, 0, stream()>>>(cp<E>(x), o, M, (float)eps); \
                              C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  CM(320) CM(448)
#undef CM
  TORCH_CHECK(false, "stats_cm (odd widths): unsupported hidden width ", H);
}
void stats_cm(torch::Tensor x, torch::Tensor st, double eps) {
  TORCH_CHECK(x.is_contiguous() && x.dim() == 2 && st.is_contiguous() && st.numel() == 2 * x.size(1), "stats_cm: x [H, T], st [T, 2]");
  TORCH_CHECK(x.size(1) % 64 == 0, "stats_cm: T % 64");
  if (is_f32(x)) stats_cm_t<a100::F32>(x, st, eps); else stats_cm_t<a100::Bf16>(x, st, eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stats_rows", &stats_rows);
  m.def("stats_cm", &stats_cm);
}
