// The pair prologue of the fp32 residual stream (modules/pair_prologue.py), hand-written CUDA: ONE source, built per arch by kernels/pair_prologue/cuda/__init__.py.
//
//   new  = chain + (left[b, i, :] + right[b, j, :])      chain fp32 [B, N, N, C], left / right fp32 [B, N, C]: the per-token projections of the single
//                                                         stream that a pair block adds to every (i, j) (Genie 3's linear_p(linear_pi(s)_i + linear_pj(s)_j))
//   cast = bf16(new)                                      the next operation's input, produced in the same pass
//
// The unfused statements are two broadcast passes over [B, N, N, C] (the broadcast sum, the add into the stream) and the cast pass; this is ONE read of the
// chain and ONE write each of the stream and its bf16 copy. The arithmetic is the same fp32 operations in the same order (l + r first, then the add), and the
// cast is the round-to-nearest-even of torch's ``.to(bfloat16)``, so the outputs are bit-identical to the unfused statements.
// A pure streaming pass: 8 elements a thread (two 16-byte fp32 vectors of the chain, two of each projection row, one 16-byte bf16 vector of the cast).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace {
constexpr int kThreads = 256;

__device__ __forceinline__ uint4 pack(const float* f) {
  uint4 v;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return v;
}

__device__ __forceinline__ void load8(const float4* __restrict__ p, int64_t i8, float* f) {
  float4 a = p[2 * i8], b = p[2 * i8 + 1];
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

template <bool kCast>
__global__ void fwd_kernel(const float4* __restrict__ chain, const float4* __restrict__ left, const float4* __restrict__ right, float4* __restrict__ out,
                           uint4* __restrict__ cast, int64_t n8, int vpr, int n) {
  int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x;
  if (i >= n8) return;
  const int64_t row = i / vpr;           // (b * n + ii) * n + jj
  const int col = (int)(i - row * vpr);  // 8-channel group inside the row
  const int64_t bi = row / n;            // b * n + ii
  const int jj = (int)(row - bi * n);
  const int64_t bj = (bi / n) * n + jj;  // b * n + jj
  float c[8], l[8], r[8];
  load8(chain, i, c);
  load8(left, bi * vpr + col, l);
  load8(right, bj * vpr + col, r);
#pragma unroll
  for (int j = 0; j < 8; ++j) c[j] = c[j] + (l[j] + r[j]);
  out[2 * i] = make_float4(c[0], c[1], c[2], c[3]);
  out[2 * i + 1] = make_float4(c[4], c[5], c[6], c[7]);
  if (kCast) cast[i] = pack(c);
}

void check(const torch::Tensor& t, int64_t dim, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat && t.dim() == dim, "pair_prologue: ", what, " must be a contiguous CUDA fp32 tensor of ", dim, " dims");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "pair_prologue: ", what, " must be 16-byte aligned");
}
}  // namespace

// chain fp32 [B, N, N, C], left / right fp32 [B, N, C] -> {new fp32, cast bf16 (empty when !want_cast)}
std::vector<torch::Tensor> forward(torch::Tensor chain, torch::Tensor left, torch::Tensor right, bool want_cast) {
  check(chain, 4, "chain");
  check(left, 3, "left");
  check(right, 3, "right");
  const int64_t B = chain.size(0), N = chain.size(1), C = chain.size(3);
  TORCH_CHECK(chain.size(2) == N && C % 8 == 0, "pair_prologue: chain must be [B, N, N, C] with C a multiple of 8");
  TORCH_CHECK(left.size(0) == B && left.size(1) == N && left.size(2) == C && right.sizes() == left.sizes(), "pair_prologue: left / right must be [B, N, C]");
  const c10::cuda::CUDAGuard guard(chain.device());
  auto out = torch::empty_like(chain);
  auto cast = want_cast ? torch::empty(chain.sizes(), chain.options().dtype(at::kBFloat16)) : torch::empty({0}, chain.options().dtype(at::kBFloat16));
  const int64_t n8 = chain.numel() / 8;
  dim3 grid((unsigned)((n8 + kThreads - 1) / kThreads));
  auto st = at::cuda::getCurrentCUDAStream();
  auto* cp = reinterpret_cast<const float4*>(chain.data_ptr<float>());
  auto* lp = reinterpret_cast<const float4*>(left.data_ptr<float>());
  auto* rp = reinterpret_cast<const float4*>(right.data_ptr<float>());
  auto* op = reinterpret_cast<float4*>(out.data_ptr<float>());
  auto* sp = want_cast ? reinterpret_cast<uint4*>(cast.data_ptr()) : nullptr;
  if (want_cast) fwd_kernel<true><<<grid, kThreads, 0, st>>>(cp, lp, rp, op, sp, n8, (int)(C / 8), (int)N);
  else fwd_kernel<false><<<grid, kThreads, 0, st>>>(cp, lp, rp, op, sp, n8, (int)(C / 8), (int)N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, cast};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
