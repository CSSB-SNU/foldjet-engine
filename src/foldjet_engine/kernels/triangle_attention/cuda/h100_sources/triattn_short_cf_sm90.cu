// The glue of triattn_short_cf.cuh (colabfold-cuda's resident-bias kernel for short pairs): the 32-channel-head fp16 inference core of TriangleAttention for
// H100 at S = 64, 128, 192, 256.
#include <torch/extension.h>
#include <algorithm>
#include "sm90.cuh"
#include "triattn_short_cf.cuh"

// q, k, v [B, S, S, H, 32] fp16 contiguous; sbias fp16 [B, H, S, Sp >= S] = bias / scale (masked keys -inf; `bias_transposed`: [B, H, key, query]);
// key_mask: bool [B, S] or none (the trailing key tiles it leaves empty are skipped; the keys themselves are masked by sbias).  -> [B, S, S, H, 32] bf16
// query_tiles: query tiles of 64 an item (2: x 2 rows, 1: x 4 rows; 0: the faster one: 2 at S = 256 and in batches at S = 128, else 1)
namespace {
// Blocks for nc resident combinations of rg row groups each.  Upstream's one block an SM shares the row groups of a combination evenly only when many blocks
// serve each; with a batch it is nc m blocks (m a combination) when that finishes earlier: rounds of blocks x (row groups a block + 1 for its start).
int short_blocks(int nc, int rg, int sms) {
  auto up = [](int a, int b) { return (a + b - 1) / b; };
  int best = std::min(nc * rg, sms), cost = nc <= sms ? up(rg, sms / nc) + 1 : 1 << 30;
  for (int m = 1; m <= rg; ++m) {
    const int c = up(nc * m, sms) * (up(rg, m) + 1);
    if (c < cost) { cost = c; best = nc * m; }
  }
  return best;
}
}  // namespace

torch::Tensor triattn_short(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale,
                            c10::optional<torch::Tensor> key_mask, bool bias_transposed, int query_tiles) {
  using namespace cfr;
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(4) == D && q.size(1) == q.size(2), "q [B, S, S, H, 32]");
  const long B = q.size(0), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % 64 == 0 && S >= 64 && S <= 256, "S = 64, 128, 192, 256");
  TORCH_CHECK(query_tiles >= 0 && query_tiles <= 2, "query_tiles 0, 1 or 2");
  if (query_tiles == 0) query_tiles = S == 256 || (S == 128 && B > 1) ? 2 : 1;
  for (const auto* t : {&q, &k, &v})
    TORCH_CHECK(t->scalar_type() == torch::kHalf && t->sizes() == q.sizes() && t->is_contiguous(), "q / k / v: fp16 [B, S, S, H, 32] contiguous");
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.dim() == 4 && sbias.size(0) == B &&
              sbias.size(1) == H && sbias.size(2) == S && sbias.size(3) >= S && sbias.size(3) % 8 == 0, "sbias: fp16 [B, H, S, Sp >= S] contiguous");
  const bool km = key_mask.has_value();
  TORCH_CHECK(!km || (key_mask->is_cuda() && key_mask->scalar_type() == torch::kBool && key_mask->is_contiguous() && key_mask->numel() == B * S &&
              reinterpret_cast<uintptr_t>(key_mask->data_ptr()) % 16 == 0), "key_mask: bool [B, S] contiguous, 16-byte aligned");
  const uint64_t W = H * D, rows = B * S, n = S, sp = sbias.size(3);
  auto out = torch::empty(q.sizes(), q.options().dtype(torch::kBFloat16));
  ShortParams p;
  auto m3 = [&](const torch::Tensor& t, CUtensorMapSwizzle sw, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {W, n, rows}, {W, n * W}, {32, 64, 1}, sw, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  };
  p.mq = m3(q, CU_TENSOR_MAP_SWIZZLE_NONE, "q"); p.mk = m3(k, CU_TENSOR_MAP_SWIZZLE_64B, "k"); p.mv = m3(v, CU_TENSOR_MAP_SWIZZLE_64B, "v");
  p.mb = sm90::make_map<3>(sbias.data_ptr(), {n, n, (uint64_t)(B * H)}, {sp, n * sp}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias",
                           CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.km = km ? reinterpret_cast<const unsigned char*>(key_mask->data_ptr()) : nullptr;
  p.n = (int)S; p.heads = (int)H; p.batch = (int)B;
  const __half c = __float2half((float)(scale * 1.4426950408889634));
  const uint32_t cu = *reinterpret_cast<const uint16_t*>(&c);
  p.c = __half2float(c); p.c2 = cu | (cu << 16);
  const int sms = sm90::num_sms(q.device().index()), qt = (int)(S / 64), rr = 4 / query_tiles;
  const int nc = (int)(B * H) * ((qt + query_tiles - 1) / query_tiles);        // resident (element, head, query tiles) combinations
  const int blocks = short_blocks(nc, (int)(S / rr), sms);
  static const bool ready = [] {
    for (auto kernel : {triattn_short_cf_sm90<1, false>, triattn_short_cf_sm90<1, true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, RBLay<1>::BYTES));
    for (auto kernel : {triattn_short_cf_sm90<2, false>, triattn_short_cf_sm90<2, true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, RBLay<2>::BYTES));
    return true;
  }();
  (void)ready;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (query_tiles == 1)
    (bias_transposed ? triattn_short_cf_sm90<1, true> : triattn_short_cf_sm90<1, false>)<<<blocks, RBLay<1>::THREADS, RBLay<1>::BYTES, stream>>>(p);
  else
    (bias_transposed ? triattn_short_cf_sm90<2, true> : triattn_short_cf_sm90<2, false>)<<<blocks, RBLay<2>::THREADS, RBLay<2>::BYTES, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_short", &triattn_short, "TriangleAttention inference core for S <= 256, resident bias (sm90)", py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("sbias"), py::arg("scale"), py::arg("key_mask") = py::none(), py::arg("bias_transposed") = false, py::arg("query_tiles") = 0);
}
