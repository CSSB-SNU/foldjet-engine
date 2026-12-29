// Mean of the GVP messages at their destination node (the aggregation of ``GVPConv``), as a segmented sum over the edges sorted by destination:
//   total[b, d, :] = (sum over the edges e of d, in sorted order, of merged[b, e, :]) / max(sum of weight[b, e], 1)
// The unfused path multiplies the messages by a dense 0 / 1 incidence matrix ``[L, L * k]`` (a batched fp32 GEMM of L * L * k * F multiply-adds: milliseconds for a
// 256-residue backbone, four times per encoder) to get a fixed summation order. Sorting the edges by destination (a stable argsort) gives the same fixed order
// and the sum costs one read of the messages: one block per (batch, node), a thread takes four consecutive columns, no atomics, bitwise reproducible.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads) segment_mean_k(const float* __restrict__ merged, const long* __restrict__ order, const long* __restrict__ starts,
                                                           const float* __restrict__ weight, float* __restrict__ total, int nodes, int edges, int width) {
  const int b = blockIdx.x / nodes, d = blockIdx.x % nodes;
  const long lo = starts[(long)b * (nodes + 1) + d], hi = starts[(long)b * (nodes + 1) + d + 1];
  const long* ord = order + (long)b * edges;
  float count = 0.f;
  for (long e = lo; e < hi; ++e) count += weight[(long)b * edges + ord[e]];
  const float inv = 1.f / fmaxf(count, 1.f);
  float* dst = total + ((long)b * nodes + d) * width;
  for (int c = threadIdx.x * 4; c < width; c += kThreads * 4) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (long e = lo; e < hi; ++e) {
      const float4 v = *reinterpret_cast<const float4*>(merged + ((long)b * edges + ord[e]) * width + c);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    acc.x *= inv;
    acc.y *= inv;
    acc.z *= inv;
    acc.w *= inv;
    *reinterpret_cast<float4*>(dst + c) = acc;
  }
}

}  // namespace

// merged [B, E, F] fp32 (F a multiple of 4), order [B, E] int64 (the stable argsort of the destination of each edge), starts [B, nodes + 1] int64 (first sorted
// slot of each destination), weight [B, E] fp32 (1 for a valid edge); returns [B, nodes, F].
at::Tensor segment_mean(at::Tensor merged, at::Tensor order, at::Tensor starts, at::Tensor weight, int64_t nodes) {
  TORCH_CHECK(merged.is_cuda() && merged.is_contiguous() && merged.scalar_type() == at::kFloat && merged.dim() == 3, "merged: contiguous fp32 [B, E, F]");
  TORCH_CHECK(order.is_contiguous() && order.scalar_type() == at::kLong && starts.is_contiguous() && starts.scalar_type() == at::kLong, "order / starts: contiguous int64");
  TORCH_CHECK(weight.is_contiguous() && weight.scalar_type() == at::kFloat, "weight: contiguous fp32");
  const int batch = merged.size(0), edges = merged.size(1), width = merged.size(2);
  TORCH_CHECK(width % 4 == 0, "F must be a multiple of 4");
  TORCH_CHECK(order.sizes() == at::IntArrayRef({batch, edges}) && weight.sizes() == order.sizes() && starts.sizes() == at::IntArrayRef({batch, nodes + 1}), "shapes");
  const c10::cuda::CUDAGuard guard(merged.device());
  at::Tensor out = at::empty({batch, nodes, width}, merged.options());
  segment_mean_k<<<batch * nodes, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(merged.data_ptr<float>(), order.data_ptr<long>(), starts.data_ptr<long>(),
                                                                                     weight.data_ptr<float>(), out.data_ptr<float>(), (int)nodes, edges, width);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("segment_mean", &segment_mean, "mean of the messages at their destination node", py::arg("merged"), py::arg("order"), py::arg("starts"), py::arg("weight"),
        py::arg("nodes"));
}
