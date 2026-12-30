// PyTorch extension glue for triattn_train_cf.cuh (BF16 + FP32 softmax + base-2 LSE training forward cores on H100).
#include <torch/extension.h>
#include <algorithm>
#include <cstdlib>
#include "sm90.cuh"
#include "triattn_train_cf.cuh"

namespace {

inline bool train_cf_pdl_on(long S = 128) {
  const char* v = std::getenv("FJE_TRIATTN_TRAIN_CF_PDL");
  if (v) return !(v[0] == '0' && v[1] == '\0');
  return S <= 128;
}

template <int TQ>
void launch_short(const cft::ShortTrainParams& p, int sms, bool bias_transposed) {
  using L = cft::RBLayTrain<TQ>;
  static const bool ready = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(cft::triattn_short_train_cf_sm90<TQ, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES));
    C10_CUDA_CHECK(cudaFuncSetAttribute(cft::triattn_short_train_cf_sm90<TQ, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES));
    return true;
  }();
  (void)ready;
  const int QT = (p.n / cft::BQ + TQ - 1) / TQ;
  const int NC = p.batch * p.heads * QT;
  const int RG = p.n / L::RR;
  const int grid = std::min(NC * RG, sms);
  auto kernel = bias_transposed ? cft::triattn_short_train_cf_sm90<TQ, true> : cft::triattn_short_train_cf_sm90<TQ, false>;
  C10_CUDA_CHECK(fjepdl::launch(train_cf_pdl_on(p.n), kernel, dim3(grid), dim3(L::THREADS), L::BYTES, at::cuda::getCurrentCUDAStream(), p));
}

}  // namespace

std::vector<torch::Tensor> triattn_short_train(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale,
                                               bool want_lse, c10::optional<torch::Tensor> key_mask, bool bias_transposed) {
  using namespace cft;
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(4) == D && q.size(1) == q.size(2), "q [B, S, S, H, 32]");
  const long B = q.size(0), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S >= 64 && S <= 256 && S % 64 == 0, "short train core: S in {64, 128, 192, 256}");
  auto rows_at = [&](const torch::Tensor& t) {
    return t.sizes() == q.sizes() && t.stride(4) == 1 && t.stride(3) == D && t.stride(2) >= H * D && t.stride(2) % 8 == 0 &&
           t.stride(1) == S * t.stride(2) && (B == 1 || t.stride(0) == S * S * t.stride(2)) &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  for (const auto* t : {&q, &k, &v})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kBFloat16 && rows_at(*t), "q/k/v: bf16 [B, S, S, H, 32]");
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.dim() == 4 &&
              sbias.size(0) == B && sbias.size(1) == H && sbias.size(2) == S && sbias.size(3) >= S && sbias.size(3) % 8 == 0,
              "sbias: bf16 [B, H, S, Sp >= S] contiguous");
  const bool km = key_mask.has_value();
  TORCH_CHECK(!km || (key_mask->is_cuda() && key_mask->scalar_type() == torch::kBool && key_mask->is_contiguous() &&
              key_mask->numel() == B * S && B <= KM_MAXB && reinterpret_cast<uintptr_t>(key_mask->data_ptr()) % 16 == 0),
              "key_mask: bool [B, S] contiguous, 16-byte aligned, B <= 64");

  const uint64_t W = H * D, rows = B * S, n = S, sp = sbias.size(3);
  auto out = torch::empty(q.sizes(), q.options());
  auto lse = want_lse ? torch::empty({B, S, H, S}, q.options().dtype(torch::kFloat32)) : torch::empty(0, q.options().dtype(torch::kFloat32));

  ShortTrainParams p{};
  auto m3 = [&](const torch::Tensor& t, CUtensorMapSwizzle sw, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {W, n, rows}, {(uint64_t)t.stride(2), n * (uint64_t)t.stride(2)},
                             {32, 64, 1}, sw, what, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
  };
  p.mq = m3(q, CU_TENSOR_MAP_SWIZZLE_NONE, "q");
  p.mk = m3(k, CU_TENSOR_MAP_SWIZZLE_64B, "k");
  p.mv = m3(v, CU_TENSOR_MAP_SWIZZLE_64B, "v");
  p.mb = sm90::make_map<3>(sbias.data_ptr(), {n, n, (uint64_t)(B * H)}, {sp, n * sp}, {64, 64, 1},
                           CU_TENSOR_MAP_SWIZZLE_128B, "sbias", CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.lse = want_lse ? lse.data_ptr<float>() : nullptr;
  p.km = km ? reinterpret_cast<const unsigned char*>(key_mask->data_ptr()) : nullptr;
  p.n = (int)S; p.heads = (int)H; p.batch = (int)B;
  p.scl = (float)(scale * 1.4426950408889634);

  const int sms = sm90::num_sms(q.device().index());
  const int tq = (S == 64 || S == 192) ? 1 : 2;
  if (tq == 1) launch_short<1>(p, sms, bias_transposed);
  else launch_short<2>(p, sms, bias_transposed);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}

std::vector<torch::Tensor> triattn_stream_train(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale,
                                                bool want_lse, c10::optional<torch::Tensor> key_mask, bool bias_transposed) {
  using namespace cft;
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(4) == D, "q [B, N, S, H, 32]");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S >= 128 && S % 128 == 0, "stream train core: S >= 128, S % 128 == 0");
  auto rows_at = [&](const torch::Tensor& t) {
    return t.sizes() == q.sizes() && t.stride(4) == 1 && t.stride(3) == D && t.stride(2) >= H * D && t.stride(2) % 8 == 0 &&
           t.stride(1) == S * t.stride(2) && (B == 1 || t.stride(0) == N * S * t.stride(2)) &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  for (const auto* t : {&q, &k, &v})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kBFloat16 && rows_at(*t), "q/k/v: bf16 [B, N, S, H, 32]");
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.dim() == 4 &&
              sbias.size(0) == B && sbias.size(1) == H && sbias.size(2) == S && sbias.size(3) >= S && sbias.size(3) % 8 == 0,
              "sbias: bf16 [B, H, S, Sp >= S] contiguous");
  const bool km = key_mask.has_value();
  TORCH_CHECK(!km || (key_mask->is_cuda() && key_mask->scalar_type() == torch::kBool && key_mask->is_contiguous() &&
              key_mask->numel() == B * S && B <= KM_MAXB), "key_mask: bool [B, S] contiguous, B <= 64");

  const uint64_t W = H * D, sp = sbias.size(3);
  auto out = torch::empty(q.sizes(), q.options());
  auto lse = want_lse ? torch::empty({B, N, H, S}, q.options().dtype(torch::kFloat32)) : torch::empty(0, q.options().dtype(torch::kFloat32));

  StreamTrainParams p{};
  auto m2 = [&](const torch::Tensor& t, const char* what) {
    return sm90::make_map<2>(t.data_ptr(), {W, (uint64_t)(B * N * S)}, {(uint64_t)t.stride(2)},
                             {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, what, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
  };
  p.mq = m2(q, "q");
  p.mk = m2(k, "k");
  p.mv = m2(v, "v");
  p.mb = sm90::make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {sp}, {64, 64},
                           CU_TENSOR_MAP_SWIZZLE_128B, "sbias", CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.lse = want_lse ? lse.data_ptr<float>() : nullptr;
  p.km = km ? reinterpret_cast<const unsigned char*>(key_mask->data_ptr()) : nullptr;
  p.n = (int)S; p.N = (int)N; p.heads = (int)H; p.batch = (int)B;
  const int NG = (int)((N + st2::R - 1) / st2::R);
  p.items = (int)(S / 128) * NG * (int)H * (int)B;
  p.scl = (float)(scale * 1.4426950408889634);

  const int sms = sm90::num_sms(q.device().index());
  static const bool ready = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(cft::triattn_stream_train_cf_sm90<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, cft::st2::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(cft::triattn_stream_train_cf_sm90<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, cft::st2::SMEM));
    return true;
  }();
  (void)ready;
  auto kernel = bias_transposed ? cft::triattn_stream_train_cf_sm90<true> : cft::triattn_stream_train_cf_sm90<false>;
  C10_CUDA_CHECK(fjepdl::launch(train_cf_pdl_on(p.n), kernel, dim3(std::min(p.items, sms)), dim3(st2::THREADS), cft::st2::SMEM, at::cuda::getCurrentCUDAStream(), p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_short_train", &triattn_short_train, "TriangleAttention BF16+LSE short training forward core (sm90)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("scale"),
        py::arg("want_lse") = true, py::arg("key_mask") = py::none(), py::arg("bias_transposed") = false);
  m.def("triattn_stream_train", &triattn_stream_train, "TriangleAttention BF16+LSE 4-row streaming training forward core (sm90)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("scale"),
        py::arg("want_lse") = true, py::arg("key_mask") = py::none(), py::arg("bias_transposed") = false);
}
