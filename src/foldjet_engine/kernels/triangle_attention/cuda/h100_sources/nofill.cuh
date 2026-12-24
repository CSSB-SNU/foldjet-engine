// Pre-filled float32 buffers inside a CUDA-graph capture (the `_ugn_` kernel variants).
//
// The granule-16 kernels (`*_ug_sm90.cu`) allocate two small tensors with a fill kernel per call: the forward's LSE rows padded to 64 with +inf
// (`torch::full`) and the gate backward's delta rows padded to 64 with zeros (`torch::zeros`).  Only the pad columns need the value (the kernels
// write every real column), yet a captured step launches one fill per call (about 270 per BoltzDesign1 step).  Inside a capture the variants take
// these tensors as consecutive slices of a 64 MiB chunk that is filled ONCE (one fill node per chunk): the pad columns keep the value, the real
// columns are overwritten by the kernels in every replay.  Outside a capture (eager, warm-up) the call is the plain `at::full`.
// A chunk belongs to one capture (its capture id): a later capture starts a new chunk.
#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/extension.h>
#include <map>
#include <utility>

namespace nofill {
inline bool capturing(unsigned long long& id) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  id = 0;
#if CUDART_VERSION >= 12030
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(at::cuda::getCurrentCUDAStream(), &st, &id, nullptr, nullptr, nullptr));
#elif CUDART_VERSION >= 11030
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo_v2(at::cuda::getCurrentCUDAStream(), &st, &id, nullptr, nullptr, nullptr));
#else
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(at::cuda::getCurrentCUDAStream(), &st, &id));
#endif
  return st == cudaStreamCaptureStatusActive;
}

inline at::Tensor filled(at::IntArrayRef sizes, double value, at::TensorOptions opt) {
  unsigned long long id = 0;
  int64_t n = 1;
  for (auto s : sizes) n *= s;
  const int64_t slot = (n + 63) / 64 * 64;  // 256-byte aligned slices
  constexpr int64_t kChunk = 16 << 20;      // floats (64 MiB)
  if (opt.dtype() != at::kFloat || n <= 0 || slot > kChunk || !capturing(id)) return at::full(sizes, value, opt);
  struct Chunk {
    unsigned long long id = 0;
    at::Tensor t;
    int64_t used = 0;
  };
  static std::map<std::pair<int, double>, Chunk> chunks;
  auto& c = chunks[{(int)opt.device().index(), value}];
  if (!c.t.defined() || c.id != id || c.used + slot > kChunk) {
    c.t = at::full({kChunk}, value, opt);
    c.id = id;
    c.used = 0;
  }
  auto out = c.t.narrow(0, c.used, n).view(sizes);
  c.used += slot;
  return out;
}
}  // namespace nofill

namespace torch {
inline at::Tensor nf_full(at::IntArrayRef sizes, double value, at::TensorOptions opt) { return nofill::filled(sizes, value, opt); }
inline at::Tensor nf_zeros(at::IntArrayRef sizes, at::TensorOptions opt) { return nofill::filled(sizes, 0.0, opt); }
}  // namespace torch
