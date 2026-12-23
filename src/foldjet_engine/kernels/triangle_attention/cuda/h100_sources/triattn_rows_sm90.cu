// triattn_rows_sm90.cu -- H100 row-blocked TriangleAttention inference, the ending node (rows of the logical pair are the pair's COLUMNS): the LayerNorm of a
// block of logical rows read in place from the sample's pair (no copy of the block).  The logical row (i, j) is the physical row (j, i) of the pair.
//   y[r] = LN(x[phys(i0 + r / L, r % L)]) * w + b   (r < nrows L), fp16 or bf16, C % 8 == 0, 128 < C <= 512: one warp a row, the arithmetic of
// triattn_generic_sm90.cu's ln_fwd_k<32> (the same order of sums).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
using bf16 = __nv_bfloat16;
constexpr int MAXV = 2;
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint32_t pk(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
__device__ __forceinline__ uint32_t pkh(float a, float b) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
__device__ __forceinline__ void unpack8(const uint4& v, float (&f)[8]) {
  f[0] = bf_lo(v.x); f[1] = bf_hi(v.x); f[2] = bf_lo(v.y); f[3] = bf_hi(v.y); f[4] = bf_lo(v.z); f[5] = bf_hi(v.z); f[6] = bf_lo(v.w); f[7] = bf_hi(v.w);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__global__ void __launch_bounds__(256) ln_rows_k(const bf16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bs, bf16* __restrict__ y,
                                                 long M, int C, float eps, int L, int i0, int h16) {
  const int lane = threadIdx.x & 31, nv = C >> 3;
  for (long row = ((long)blockIdx.x * 256 + threadIdx.x) >> 5; row < M; row += (long)gridDim.x * 8) {
    const long prow = (row % L) * L + i0 + row / L;
    float v[MAXV][8];
    float s = 0.f;
#pragma unroll
    for (int a = 0; a < MAXV; ++a) {
      const int idx = lane + 32 * a;
      if (idx < nv) {
        unpack8(*reinterpret_cast<const uint4*>(x + prow * C + idx * 8), v[a]);
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[a][e];
      }
    }
    const float mean = warp_sum(s) / C;
    float q = 0.f;
#pragma unroll
    for (int a = 0; a < MAXV; ++a) {
      if (lane + 32 * a < nv) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[a][e] - mean; q = fmaf(d, d, q); }
      }
    }
    const float rstd = rsqrtf(warp_sum(q) / C + eps);
#pragma unroll
    for (int a = 0; a < MAXV; ++a) {
      const int idx = lane + 32 * a;
      if (idx < nv) {
        const float4 w0 = *reinterpret_cast<const float4*>(w + idx * 8), w1 = *reinterpret_cast<const float4*>(w + idx * 8 + 4);
        const float4 b0 = *reinterpret_cast<const float4*>(bs + idx * 8), b1 = *reinterpret_cast<const float4*>(bs + idx * 8 + 4);
        const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        float o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = fmaf((v[a][e] - mean) * rstd, ww[e], bb[e]);
        uint4 r;
        if (h16) r = make_uint4(pkh(o[0], o[1]), pkh(o[2], o[3]), pkh(o[4], o[5]), pkh(o[6], o[7]));
        else r = make_uint4(pk(o[0], o[1]), pk(o[2], o[3]), pk(o[4], o[5]), pk(o[6], o[7]));
        *reinterpret_cast<uint4*>(y + row * C + idx * 8) = r;
      }
    }
  }
}
}  // namespace

// x: one sample's pair [L L, C] bf16 contiguous -> y [nrows L, C] (fp16 when h16, else bf16)
torch::Tensor ln_rows(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps, int64_t L, int64_t i0, int64_t nrows, bool h16) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.size(0) == L * L, "x [L L, C] bf16 contiguous");
  const int C = (int)x.size(1);
  TORCH_CHECK(C % 8 == 0 && C > 128 && C <= 512 && i0 >= 0 && i0 + nrows <= L, "128 < C <= 512, C % 8 == 0, rows inside the pair");
  const long M = nrows * L;
  auto y = torch::empty({M, C}, x.options().dtype(h16 ? torch::kHalf : torch::kBFloat16));
  const int grid = (int)std::min<long>((M + 7) / 8, 132L * 16);
  ln_rows_k<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const bf16*>(x.data_ptr()), w.data_ptr<float>(), b.data_ptr<float>(),
                                                                 reinterpret_cast<bf16*>(y.data_ptr()), M, C, (float)eps, (int)L, (int)i0, (int)h16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ln_rows", &ln_rows, py::arg("x"), py::arg("w"), py::arg("b"), py::arg("eps"), py::arg("L"), py::arg("i0"), py::arg("nrows"), py::arg("h16") = false);
}
