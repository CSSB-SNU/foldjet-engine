// wide_stats_odd.cu -- the width-templated row kernels of the A100 / RTX 5090 "wide" TriMul (wide_rows.cuh, wide_bwd.cuh) at the widths that
// are not one of wide_ops.cu's instantiations: D = H = 320 / 448 (Mol-1, one direction): the LayerNorm statistics (inference and training)
// and the backward's gate / LN_in / LN-apply kernels, with the bindings and launch shapes of wide_ops.cu; a separate extension so the existing
// wide_ops builds stay as they are.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "wide_rows.cuh"
#include "wide_bwd.cuh"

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
inline const float2* f2(const torch::Tensor& t) { return reinterpret_cast<const float2*>(t.data_ptr<float>()); }
template <class E> inline typename E::T* mp(torch::Tensor& t) { return reinterpret_cast<typename E::T*>(t.data_ptr()); }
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

// backward bindings grid of the blocks that write one row of per-block partials each (gate_bwd, lnin_bwd): a fixed function of the card, so
// replays are bit-identical
int64_t gate_bwd_blocks(int64_t T, int64_t D, bool f32) {
  const int rpp = f32 ? rows_per_pass<a100::F32>((int)D) : rows_per_pass<a100::Bf16>((int)D);
  return std::max<int64_t>(1, std::min<int64_t>((T + rpp - 1) / rpp, 4 * num_sms()));
}
int64_t lnin_bwd_blocks(int64_t T, int64_t D, bool f32) {
  const int rpp = 2 * (f32 ? rows_per_pass<a100::F32>((int)D) : rows_per_pass<a100::Bf16>((int)D));
  return std::max<int64_t>(1, std::min<int64_t>((T + rpp - 1) / rpp, 4 * num_sms()));
}
template <class E>
void gate_bwd_t(torch::Tensor dy, torch::Tensor ps, torch::Tensor gs, torch::Tensor ds, torch::Tensor spx, torch::Tensor epx, torch::Tensor sto, torch::Tensor dpr,
                torch::Tensor dcat, int64_t col0, torch::Tensor s12, torch::Tensor part, int64_t L) {
  const int T = (int)dy.size(0), D = (int)dy.size(1);
  const int grid = (int)gate_bwd_blocks(T, D, E::IS_F32);
  const typename E::T* dsp = ds.numel() ? cp<E>(ds) : nullptr;
  typename E::T* dg = mp<E>(dcat) + col0;
#define GB(DD) if (D == DD) { a100::gate_bwd_kernel<DD, E><<<grid, 256, 0, stream()>>>(cp<E>(dy), cp<E>(ps), cp<E>(gs), dsp, spx.data_ptr<float>(), epx.data_ptr<float>(), \
    f2(sto), mp<E>(dpr), dg, (int)dcat.stride(0), mf2(s12), part.data_ptr<float>(), T, (int)L); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  GB(320) GB(448)
#undef GB
  TORCH_CHECK(false, "gate_bwd: unsupported width ", D);
}
// dy, ps, gs [T, D]; ds [L, D] or empty; spx, epx [D] fp32; sto [T, 2] -> dpr [T, D]; dg
// into dcat[:, col0 : col0 + D] (row stride dcat.stride(0)); s12 [T, 2]; part [blocks, 2 D]
void gate_bwd(torch::Tensor dy, torch::Tensor ps, torch::Tensor gs, torch::Tensor ds, torch::Tensor spx, torch::Tensor epx, torch::Tensor sto, torch::Tensor dpr,
              torch::Tensor dcat, int64_t col0, torch::Tensor s12, torch::Tensor part, int64_t L) {
  const int T = (int)dy.size(0), D = (int)dy.size(1);
  const bool f = is_f32(dy);
  const int vec = f ? 4 : 8;
  TORCH_CHECK(dy.is_contiguous() && ps.is_contiguous() && gs.is_contiguous() && dpr.is_contiguous() && dcat.stride(1) == 1 && dcat.stride(0) % vec == 0 && col0 % vec == 0, "gate_bwd: layouts");
  TORCH_CHECK(part.numel() == gate_bwd_blocks(T, D, f) * 2 * D && s12.numel() == 2 * (int64_t)T, "gate_bwd: part / s12 sizes");
  if (f) gate_bwd_t<a100::F32>(dy, ps, gs, ds, spx, epx, sto, dpr, dcat, col0, s12, part, L);
  else gate_bwd_t<a100::Bf16>(dy, ps, gs, ds, spx, epx, sto, dpr, dcat, col0, s12, part, L);
}
template <class E>
void lnin_bwd_t(torch::Tensor dxn, torch::Tensor z, torch::Tensor dy, torch::Tensor sti, torch::Tensor gi, torch::Tensor dx, torch::Tensor part) {
  const int T = (int)z.size(0), D = (int)z.size(1);
  const int grid = (int)lnin_bwd_blocks(T, D, E::IS_F32);
#define LB(DD) if (D == DD) { a100::lnin_bwd_kernel<DD, E><<<grid, 256, 0, stream()>>>(cp<E>(dxn), cp<E>(z), cp<E>(dy), f2(sti), gi.data_ptr<float>(), mp<E>(dx), \
    part.data_ptr<float>(), T); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  LB(320) LB(448)
#undef LB
  TORCH_CHECK(false, "lnin_bwd: unsupported width ", D);
}
// dxn, z, dy [T, D]; sti [T, 2]; gi [D] -> dx [T, D], part [blocks, 2 D]
void lnin_bwd(torch::Tensor dxn, torch::Tensor z, torch::Tensor dy, torch::Tensor sti, torch::Tensor gi, torch::Tensor dx, torch::Tensor part) {
  const int T = (int)z.size(0), D = (int)z.size(1);
  const bool f = is_f32(z);
  TORCH_CHECK(dxn.is_contiguous() && z.is_contiguous() && dy.is_contiguous() && dx.is_contiguous() && part.numel() == lnin_bwd_blocks(T, D, f) * 2 * D, "lnin_bwd: shapes");
  if (f) lnin_bwd_t<a100::F32>(dxn, z, dy, sti, gi, dx, part); else lnin_bwd_t<a100::Bf16>(dxn, z, dy, sti, gi, dx, part);
}

template <class E>
void ln_apply_t(torch::Tensor z, torch::Tensor sti, torch::Tensor g, torch::Tensor b, torch::Tensor xn) {
  const int T = (int)z.size(0), D = (int)z.size(1);
#define LA(DD) if (D == DD) { a100::ln_apply_kernel<DD, E><<<num_sms() * 8, 256, 0, stream()>>>(cp<E>(z), f2(sti), g.data_ptr<float>(), b.data_ptr<float>(), mp<E>(xn), T); \
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  LA(320) LA(448)
#undef LA
  TORCH_CHECK(false, "ln_apply: unsupported width ", D);
}
void ln_apply(torch::Tensor z, torch::Tensor sti, torch::Tensor g, torch::Tensor b, torch::Tensor xn) {
  TORCH_CHECK(z.is_contiguous() && xn.is_contiguous(), "ln_apply: layouts");
  if (is_f32(z)) ln_apply_t<a100::F32>(z, sti, g, b, xn); else ln_apply_t<a100::Bf16>(z, sti, g, b, xn);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stats_rows", &stats_rows);
  m.def("stats_cm", &stats_cm);
  m.def("gate_bwd_blocks", &gate_bwd_blocks);
  m.def("lnin_bwd_blocks", &lnin_bwd_blocks);
  m.def("gate_bwd", &gate_bwd);
  m.def("lnin_bwd", &lnin_bwd);
  m.def("ln_apply", &ln_apply);
}
