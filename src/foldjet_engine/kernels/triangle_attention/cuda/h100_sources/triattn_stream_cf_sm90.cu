// The glue of triattn_stream_cf.cuh (colabfold-cuda's 4-row streaming kernel): the 32-channel-head fp16 inference core of TriangleAttention for H100 at
// S % 64 == 0, S >= 128.
#include <torch/extension.h>
#include <algorithm>
#include "sm90.cuh"
#include "triattn_stream_cf.cuh"

#ifndef WIDE_BIAS_L2
#define WIDE_BIAS_L2 (32 << 20)   // bytes of bias (hg S^2 fp16) the tasks running together share: 4 heads at S 1536 - 2048, all at S <= 1024
#endif

// q, k, v [B, S, S, H, 32] fp16 contiguous; sbias fp16 [B, H, S, Sp >= S] = bias / scale (masked keys -inf; `bias_transposed`: [B, H, key, query]);
// key_mask: bool [B, S] or none (the trailing key tiles it leaves empty are skipped; the keys themselves are masked by sbias).  -> [B, S, S, H, 32] bf16
// gate: [B, S, S, H, 32] fp16 or bf16, rows at one stride, or none: returns sigmoid(gate) o instead of o; head_group: heads a group of tasks (a divisor of H; 0: all
// without a gate, else the most whose bias fits WIDE_BIAS_L2)
torch::Tensor triattn_stream(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale,
                             c10::optional<torch::Tensor> key_mask, bool bias_transposed, c10::optional<torch::Tensor> gate, int head_group) {
  using namespace cfs;
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(4) == D && q.size(1) == q.size(2), "q [B, S, S, H, 32]");
  const long B = q.size(0), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % 64 == 0 && S >= 128, "S % 64 == 0, S >= 128");
  auto rows_at = [&](const torch::Tensor& t) {
    return t.sizes() == q.sizes() && t.stride(4) == 1 && t.stride(3) == D && t.stride(2) >= H * D && t.stride(2) % 8 == 0 && t.stride(1) == S * t.stride(2) &&
           (B == 1 || t.stride(0) == S * S * t.stride(2)) && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  for (const auto* t : {&q, &k, &v})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kHalf && rows_at(*t), "q / k / v: fp16 [B, S, S, H, 32], rows at one stride");
  const bool wide = gate.has_value() || (head_group > 0 && head_group < H);
  TORCH_CHECK(!gate.has_value() || (gate->is_cuda() && (gate->scalar_type() == torch::kHalf || gate->scalar_type() == torch::kBFloat16) && rows_at(*gate)),
              "gate: fp16 or bf16 [B, S, S, H, 32], rows at one stride");
  TORCH_CHECK(head_group >= 0 && (head_group == 0 || H % head_group == 0), "head_group: a divisor of H, or 0");
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.dim() == 4 && sbias.size(0) == B &&
              sbias.size(1) == H && sbias.size(2) == S && sbias.size(3) >= S && sbias.size(3) % 8 == 0, "sbias: fp16 [B, H, S, Sp >= S] contiguous");
  const bool km = key_mask.has_value();
  TORCH_CHECK(!km || (key_mask->is_cuda() && key_mask->scalar_type() == torch::kBool && key_mask->is_contiguous() && key_mask->numel() == B * S &&
              B <= KM_MAXB && reinterpret_cast<uintptr_t>(key_mask->data_ptr()) % 16 == 0), "key_mask: bool [B, S] contiguous, 16-byte aligned, B <= 64");
  const uint64_t W = H * D, rows = B * S, n = S, sp = sbias.size(3);
  auto out = torch::empty(q.sizes(), q.options().dtype(torch::kBFloat16));
  Params p{};
  auto m3 = [&](const torch::Tensor& t, CUtensorMapSwizzle sw, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {W, n, rows}, {(uint64_t)t.stride(2), n * (uint64_t)t.stride(2)}, {32, 64, 4}, sw, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  };
  p.mq = m3(q, CU_TENSOR_MAP_SWIZZLE_64B, "q"); p.mk = m3(k, CU_TENSOR_MAP_SWIZZLE_64B, "k"); p.mv = m3(v, CU_TENSOR_MAP_SWIZZLE_64B, "v");
  p.mb = sm90::make_map<3>(sbias.data_ptr(), {n, n, (uint64_t)(B * H)}, {sp, n * sp}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias",
                           CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.km = km ? reinterpret_cast<const unsigned char*>(key_mask->data_ptr()) : nullptr;
  p.n = (int)S; p.heads = (int)H; p.rows = (int)rows;
  p.has_gate = gate.has_value();
  if (p.has_gate) p.mg = m3(*gate, CU_TENSOR_MAP_SWIZZLE_NONE, "gate");
  p.gate_h16 = gate.has_value() && gate->scalar_type() == torch::kHalf;
  p.hg = head_group > 0 ? head_group : (int)H;
  if (head_group == 0 && wide) while (p.hg > 1 && (H % p.hg != 0 || (double)p.hg * S * S * 2 > (double)WIDE_BIAS_L2)) --p.hg;
  const __half c = __float2half((float)(scale * 1.4426950408889634));
  const uint32_t cu = *reinterpret_cast<const uint16_t*>(&c);
  p.c = __half2float(c); p.c2 = cu | (cu << 16);
  const int sms = sm90::num_sms(q.device().index());
  const int qt = (int)(S / 64), nPair = (3 - qt % 3) % 3, nTrip = (qt - 2 * nPair) / 3;
  p.items = (nTrip + nPair) * (int)(rows / 4) * (int)H;
  fillTailBal(p, sms, 2, nTrip + nPair, nTrip);
  TORCH_CHECK(fillItemDiv(p, sms, nTrip + nPair, nTrip, nPair), "triattn_stream: the item count is past the reciprocal item decode's range");
  static const bool ready = [] {
    for (auto kernel : {triattn_stream_cf_sm90<false>, triattn_stream_cf_sm90<true>, triattn_stream_cf_sm90<false, true>, triattn_stream_cf_sm90<true, true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    return true;
  }();
  (void)ready;
  const auto kernel = wide ? (bias_transposed ? triattn_stream_cf_sm90<true, true> : triattn_stream_cf_sm90<false, true>)
                           : (bias_transposed ? triattn_stream_cf_sm90<true> : triattn_stream_cf_sm90<false>);
  kernel<<<std::min(p.items, sms), 640, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_stream", &triattn_stream, "TriangleAttention inference core, 4 pair rows x 3 query tiles a task (sm90)", py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("sbias"), py::arg("scale"), py::arg("key_mask") = py::none(), py::arg("bias_transposed") = false,
        py::arg("gate") = py::none(), py::arg("head_group") = 0);
}
