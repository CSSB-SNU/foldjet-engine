// The pair input of a template-conditioned pair stream (modules/pair_input.py), hand-written CUDA: ONE source, built per arch by kernels/pair_input/cuda/__init__.py.
//
//   z[b, g + i, g + j, :] = m_ij * ( ((zi[b, i, :] + zj[b, j, :]) + base[b, i, j, :]) + (table[bin_ij, :] + m_ij * (q_ij . W4)[:]) ),   m_ij the pair mask (0 / 1),
//   zero everywhere else of the [B, M, M, C] output (M = N + front + back: the leading global tokens and the masked tail the batched TriMul needs).
//
// The unfused statements are about a dozen passes over [B, N, N, C] (the table gather, the quaternion Linear, two mask multiplies, the broadcast sum, two adds, the
// pair mask and the pad); this is ONE read of ``base`` (skipped where the pair mask is 0: a padded token's rows are never read) and ONE write of the padded output.
// The sums are fp32 in the order written; the quaternion Linear is the four products added in order (cuBLAS's order for K = 4 may differ in the last bit).
// 8 channels a thread.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

namespace {
constexpr int kThreads = 256;

__device__ __forceinline__ void load8(const float* __restrict__ p, float* f) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__global__ void fwd_kernel(const float* __restrict__ zi, const float* __restrict__ zj, const float* __restrict__ base, const float* __restrict__ mask,
                           const int64_t* __restrict__ bins, const float* __restrict__ quat, const float* __restrict__ table, const float* __restrict__ wq,
                           float* __restrict__ out, int64_t n_vec, int C, int N, int M, int front) {
  const int64_t v = (int64_t)blockIdx.x * kThreads + threadIdx.x;
  if (v >= n_vec) return;
  const int vpr = C / 8;
  const int64_t row = v / vpr;
  const int c = (int)(v - row * vpr) * 8;
  const int J = (int)(row % M);
  const int64_t bI = row / M;
  const int I = (int)(bI % M);
  const int64_t b = bI / M;
  const int i = I - front, j = J - front;
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] = 0.f;
  if (i >= 0 && i < N && j >= 0 && j < N) {
    const int64_t pair = (b * N + i) * N + j;
    const float m = mask[pair];
    if (m != 0.f) {
      float a[8], bb[8], s[8], t[8], w0[8], w1[8], w2[8], w3[8];
      load8(zi + (b * N + i) * C + c, a);
      load8(zj + (b * N + j) * C + c, bb);
      load8(base + pair * C + c, s);
      load8(table + bins[pair] * C + c, t);
      load8(wq + c, w0);
      load8(wq + C + c, w1);
      load8(wq + 2 * C + c, w2);
      load8(wq + 3 * C + c, w3);
      const float4 q = reinterpret_cast<const float4*>(quat)[pair];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float lin = ((q.x * w0[k] + q.y * w1[k]) + q.z * w2[k]) + q.w * w3[k];
        const float tpl = (t[k] + lin * m) * m;
        o[k] = (((a[k] + bb[k]) + s[k]) + tpl) * m;
      }
    }
  }
  float4* dst = reinterpret_cast<float4*>(out + row * C + c);
  dst[0] = make_float4(o[0], o[1], o[2], o[3]);
  dst[1] = make_float4(o[4], o[5], o[6], o[7]);
}

void check(const torch::Tensor& t, at::ScalarType dt, int64_t dim, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.dim() == dim, "pair_input: ", what, " must be a contiguous CUDA ", dt, " tensor of ", dim, " dims");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "pair_input: ", what, " must be 16-byte aligned");
}
}  // namespace

// zi, zj [B, N, C]; base [B, N, N, C]; mask [B, N, N]; bins int64 [B, N, N]; quat [B, N, N, 4]; table [n_bins, C]; wq [4, C]  ->  [B, M, M, C]
torch::Tensor forward(torch::Tensor zi, torch::Tensor zj, torch::Tensor base, torch::Tensor mask, torch::Tensor bins, torch::Tensor quat, torch::Tensor table,
                      torch::Tensor wq, int64_t front, int64_t back) {
  check(zi, at::kFloat, 3, "zi");
  check(zj, at::kFloat, 3, "zj");
  check(base, at::kFloat, 4, "base");
  check(mask, at::kFloat, 3, "mask");
  check(bins, at::kLong, 3, "bins");
  check(quat, at::kFloat, 4, "quat");
  check(table, at::kFloat, 2, "table");
  check(wq, at::kFloat, 2, "wq");
  const int64_t B = base.size(0), N = base.size(1), C = base.size(3);
  TORCH_CHECK(base.size(2) == N && C % 8 == 0 && zi.sizes() == zj.sizes() && zi.size(0) == B && zi.size(1) == N && zi.size(2) == C, "pair_input: shapes of base / zi / zj");
  TORCH_CHECK(mask.size(0) == B && mask.size(1) == N && mask.size(2) == N && bins.sizes() == mask.sizes(), "pair_input: shapes of mask / bins");
  TORCH_CHECK(quat.size(0) == B && quat.size(1) == N && quat.size(2) == N && quat.size(3) == 4, "pair_input: quat must be [B, N, N, 4]");
  TORCH_CHECK(table.size(1) == C && wq.size(0) == 4 && wq.size(1) == C && front >= 0 && back >= 0, "pair_input: table / wq / padding");
  const c10::cuda::CUDAGuard guard(base.device());
  const int64_t M = N + front + back;
  auto out = torch::empty({B, M, M, C}, base.options());
  const int64_t n_vec = B * M * M * (C / 8);
  dim3 grid((unsigned)((n_vec + kThreads - 1) / kThreads));
  fwd_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(zi.data_ptr<float>(), zj.data_ptr<float>(), base.data_ptr<float>(), mask.data_ptr<float>(),
                                                                       bins.data_ptr<int64_t>(), quat.data_ptr<float>(), table.data_ptr<float>(), wq.data_ptr<float>(),
                                                                       out.data_ptr<float>(), n_vec, (int)C, (int)N, (int)M, (int)front);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
