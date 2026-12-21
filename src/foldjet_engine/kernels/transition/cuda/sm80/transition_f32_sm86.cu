// transition_f32_sm86.cu -- the RTX A5000 / A6000 (sm_86) fp32 Transition step's weight forms and gradient scalings, in fewer passes.
//
// The fp32 training step (fused_wide_sm80._F32TransitionSM80) makes the fp16 weight forms of every step (stats pass + apply pass of
// tw_kernels_sm80.cuh: ``f32_forms``) and scales the two weight gradients by device scalars (``scale_inplace``).  Both scales are 1 unless a weight
// or gradient is out of fp16's comfortable range (each is max(bound / 30000, 1)), so:
//   forms      ONE pass reads the fp32 weights once, writes the fp16 forms as if the scales were 1 and takes the statistics; a second launch
//              reads the statistics, writes sc and -- only when s_w or s_ws is not 1 -- redoes the cast with the true scales
//              (a blocks-exit-at-once launch otherwise).  The outputs are bit-identical to ``f32_forms``: v / 1 == v, the L1 sums add in
//              the same order as f32_forms_stats_kernel.
//   wgrad      the two weight gradients [dWa; dWb], dWs as the hand GEMM with the gradient scale in its epilogue (one pass over the gradient, no scaling pass)
// New file and extension for sm_86 only: the A100 / H100 / RTX 5090 / B200 builds do not include it.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "tw_kernels_sm80.cuh"

namespace {
using a100::F16_BOUND;

int num_sms() {
  static int n = 0;
  if (n == 0) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, at::cuda::current_device());
  return n;
}

// blocks [0, nrow): 8 warps, a warp per row of [Wa; Wb] (absmax, L1, fp16 at scale 1); blocks [nrow, ..): a 32 x 32 tile of Ws (absmax,
// Ws16 and, when wst16, Ws16^T at scale 1).  Block 0's warp 0 also takes max|gamma|, max|beta|.
__global__ void __launch_bounds__(256) forms_pass_kernel(const float* __restrict__ gamma, const float* __restrict__ beta, const float* __restrict__ wa,
                                                         const float* __restrict__ wb, const float* __restrict__ ws, float* __restrict__ st,
                                                         uint16_t* __restrict__ wab16, uint16_t* __restrict__ ws16, uint16_t* __restrict__ wst16,
                                                         int D, int H, int nrow) {
  __shared__ float red[5][8];
  __shared__ float tile[32][33];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  float mg = 0.f, mb = 0.f, mw = 0.f, ml = 0.f, ms = 0.f;
  if ((int)blockIdx.x < nrow) {
    if (blockIdx.x == 0 && w == 0)
      for (int c = lane; c < D; c += 32) { mg = fmaxf(mg, fabsf(gamma[c])); mb = fmaxf(mb, fabsf(beta[c])); }
    const int r = blockIdx.x * 8 + w;
    if (r < 2 * H) {
      const int d4 = D / 4;
      const float4* p = reinterpret_cast<const float4*>(r < H ? wa + (size_t)r * D : wb + (size_t)(r - H) * D);
      uint2* o = reinterpret_cast<uint2*>(wab16 + (size_t)r * D);
      float l1 = 0.f;
#pragma unroll 4
      for (int c = lane; c < d4; c += 32) {
        const float4 v = __ldg(p + c);
        const float a0 = fabsf(v.x), a1 = fabsf(v.y), a2 = fabsf(v.z), a3 = fabsf(v.w);
        l1 += (a0 + a1) + (a2 + a3);
        mw = fmaxf(mw, fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
        o[c] = a100::pack_f16x4(v, 1.f);
      }
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
      ml = l1;
    }
  } else {
    const int t = blockIdx.x - nrow, tiles_h = H / 32, d0 = (t / tiles_h) * 32, h0 = (t % tiles_h) * 32;
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
#pragma unroll
    for (int r = ty; r < 32; r += 8) {
      const float v = __ldg(ws + (size_t)(d0 + r) * H + h0 + tx);
      tile[r][tx] = v;
      ms = fmaxf(ms, fabsf(v));
      ws16[(size_t)(d0 + r) * H + h0 + tx] = __half_as_ushort(__float2half_rn(v));
    }
    if (wst16 != nullptr) {
      __syncthreads();
#pragma unroll
      for (int r = ty; r < 32; r += 8) wst16[(size_t)(h0 + r) * D + d0 + tx] = __half_as_ushort(__float2half_rn(tile[tx][r]));
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    mw = fmaxf(mw, __shfl_xor_sync(0xffffffffu, mw, o)); ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, o));
  }
  if (lane == 0) { red[0][w] = mg; red[1][w] = mb; red[2][w] = mw; red[3][w] = ml; red[4][w] = ms; }
  __syncthreads();
  if (threadIdx.x < 5) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, red[threadIdx.x][i]);
    atomicMax(reinterpret_cast<int*>(st) + threadIdx.x, __float_as_int(m));
  }
}

// f32_forms_apply_kernel's scales and sc; its casts only when a scale is not 1 (the pass kernel wrote the scale-1 forms)
__global__ void __launch_bounds__(256) forms_fix_kernel(const float* __restrict__ wa, const float* __restrict__ wb, const float* __restrict__ ws,
                                                        const float* __restrict__ st, uint16_t* __restrict__ wab16, uint16_t* __restrict__ ws16,
                                                        uint16_t* __restrict__ wst16, float* __restrict__ sc, int D, int H, int nflat) {
  const float xn_max = sqrtf((float)D) * st[0] + st[1];
  const float s_x = fmaxf(xn_max / F16_BOUND, 1.f), s_w = fmaxf(st[2] / F16_BOUND, 1.f);
  const float a_max = xn_max * st[3];
  const float s_h = fmaxf(a_max * a_max / F16_BOUND, 1.f), s_ws = fmaxf(st[4] / F16_BOUND, 1.f);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    sc[0] = 1.f / s_x; sc[1] = s_x * s_w; sc[2] = 1.f / s_h; sc[3] = s_h * s_ws; sc[4] = a_max; sc[5] = (float)D * st[4]; sc[6] = 0.f; sc[7] = 0.f;
  }
  if (s_w == 1.f && s_ws == 1.f) return;
  if ((int)blockIdx.x < nflat) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x, step = (long long)nflat * blockDim.x, n4 = (long long)D * H / 4;
    const float4 *a4 = reinterpret_cast<const float4*>(wa), *b4 = reinterpret_cast<const float4*>(wb), *s4 = reinterpret_cast<const float4*>(ws);
    uint2* o = reinterpret_cast<uint2*>(wab16);
    uint2* os = reinterpret_cast<uint2*>(ws16);
    for (long long i = tid; i < n4; i += step) {
      o[i] = a100::pack_f16x4(__ldg(a4 + i), s_w);
      o[n4 + i] = a100::pack_f16x4(__ldg(b4 + i), s_w);
      os[i] = a100::pack_f16x4(__ldg(s4 + i), s_ws);
    }
    return;
  }
  if (wst16 == nullptr) return;
  __shared__ float tile[32][33];
  const int t = blockIdx.x - nflat, tiles_h = H / 32, d0 = (t / tiles_h) * 32, h0 = (t % tiles_h) * 32;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
#pragma unroll
  for (int r = ty; r < 32; r += 8) tile[r][tx] = __ldg(ws + (size_t)(d0 + r) * H + h0 + tx);
  __syncthreads();
#pragma unroll
  for (int r = ty; r < 32; r += 8) wst16[(size_t)(h0 + r) * D + d0 + tx] = __half_as_ushort(__float2half_rn(tile[tx][r] / s_ws));
}

}  // namespace

// (Wab16 [2H, D], Ws16 [D, H], Ws16^T [H, D] | [0, D], sc [8]): the outputs of ``f32_forms`` (transition_wide_sm80.cu), bit for bit
std::vector<torch::Tensor> f32_forms_fast(torch::Tensor gamma, torch::Tensor beta, torch::Tensor wa, torch::Tensor wb, torch::Tensor ws, bool transposed) {
  const int64_t H = wa.size(0), D = wa.size(1);
  for (auto* t : {&gamma, &beta, &wa, &wb, &ws}) TORCH_CHECK(t->is_cuda() && t->is_contiguous() && t->scalar_type() == at::kFloat, "f32_forms_fast: contiguous fp32");
  TORCH_CHECK(wb.sizes() == wa.sizes() && ws.size(0) == D && ws.size(1) == H && gamma.numel() == D && beta.numel() == D, "f32_forms_fast: shapes");
  TORCH_CHECK(D % 32 == 0 && H % 32 == 0, "f32_forms_fast: D, H multiples of 32");
  auto f16 = wa.options().dtype(at::kHalf);
  auto st = torch::empty({8}, wa.options()), sc = torch::empty({8}, wa.options());
  auto wab16 = torch::empty({2 * H, D}, f16), ws16 = torch::empty({D, H}, f16), wst16 = torch::empty({transposed ? H : 0, D}, f16);
  auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(st.data_ptr(), 0, 8 * sizeof(float), stream));
  uint16_t* pst = transposed ? reinterpret_cast<uint16_t*>(wst16.data_ptr()) : nullptr;
  const int nrow = (int)((2 * H + 7) / 8), ntile = (int)(D / 32 * (H / 32));
  forms_pass_kernel<<<nrow + ntile, 256, 0, stream>>>(gamma.data_ptr<float>(), beta.data_ptr<float>(), wa.data_ptr<float>(), wb.data_ptr<float>(),
                                                      ws.data_ptr<float>(), st.data_ptr<float>(), reinterpret_cast<uint16_t*>(wab16.data_ptr()),
                                                      reinterpret_cast<uint16_t*>(ws16.data_ptr()), pst, (int)D, (int)H, nrow);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int nflat = std::max(1, std::min((int)((D * H / 4 + 255) / 256), 4 * num_sms()));
  const int ntr = transposed ? ntile : 0;
  forms_fix_kernel<<<nflat + ntr, 256, 0, stream>>>(wa.data_ptr<float>(), wb.data_ptr<float>(), ws.data_ptr<float>(), st.data_ptr<float>(),
                                                    reinterpret_cast<uint16_t*>(wab16.data_ptr()), reinterpret_cast<uint16_t*>(ws16.data_ptr()), pst,
                                                    sc.data_ptr<float>(), (int)D, (int)H, nflat);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {wab16, ws16, wst16, sc};
}


// ---------------------------------------------------------------------------------------------------------------------------------
// the weight gradients with their scale in the GEMM epilogue.  out [M, N] fp32 = s (a w^T), a [M, K], w [N, K] fp16 (K contiguous), s = bs[idx]
// (a device scalar): the fp32 Transition's hand squeeze GEMM (``gemm_res_kernel`` of the F16Of configs, whose epilogue is out32 = acc sc[3] + res32,
// no residual here), instead of a cuBLAS GEMM and a read + write pass over the gradient that scales it.  ``sc`` is passed as ``bs + idx - 3`` so that the
// kernel's sc[3] is bs[idx] (only element 3 is read).
namespace {
using WCfg0 = a100::GCfg<128, 128, 32, 2, 2, 4>;
using WCfg2 = a100::GCfg<64, 128, 32, 2, 2, 4>;
using WCfg3 = a100::GCfg<128, 64, 32, 4, 1, 4>;
using WCfg11 = a100::GCfg<64, 64, 32, 2, 2, 4>;
template <class C>
void launch_w(const a100::ResParams& p, cudaStream_t st) {
  using F = a100::F16Of<C>;
  TORCH_CHECK(p.N % F::BN == 0 && p.K % F::BK == 0, "wgrad tiling: N % BN, K % BK");
  const dim3 grid((unsigned)(p.N / F::BN), (unsigned)((p.M + F::BM - 1) / F::BM), 1u);
  static int set = 0;
  if (!set) { C10_CUDA_CHECK(cudaFuncSetAttribute(a100::gemm_res_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, F::SMEM)); set = 1; }
  a100::gemm_res_kernel<F><<<grid, F::NTHR, F::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

torch::Tensor wgrad_scaled(torch::Tensor a, torch::Tensor w, torch::Tensor bs, int64_t idx, int64_t cfg) {
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.scalar_type() == at::kHalf && w.is_cuda() && w.is_contiguous() && w.scalar_type() == at::kHalf &&
              w.size(1) == K, "wgrad_scaled: a [M, K], w [N, K] fp16");
  TORCH_CHECK(bs.is_cuda() && bs.is_contiguous() && bs.scalar_type() == at::kFloat && bs.numel() == 8 && idx >= 0 && idx < 3, "wgrad_scaled: bs fp32 [8]");
  auto out = torch::empty({M, N}, a.options().dtype(at::kFloat));
  a100::ResParams p{};
  p.a = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()); p.w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  p.sc = bs.data_ptr<float>() + idx - 3; p.res32 = nullptr; p.out32 = out.data_ptr<float>();
  p.M = (int)M; p.N = (int)N; p.K = (int)K; p.kt = 0;
  auto st = at::cuda::getCurrentCUDAStream();
  switch ((int)cfg) {
    case 0: launch_w<WCfg0>(p, st); break;
    case 2: launch_w<WCfg2>(p, st); break;
    case 3: launch_w<WCfg3>(p, st); break;
    case 11: launch_w<WCfg11>(p, st); break;
    default: TORCH_CHECK(false, "wgrad tile config ", cfg, " (0 / 2 / 3 / 11)");
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("f32_forms_fast", &f32_forms_fast);
  m.def("wgrad_scaled", &wgrad_scaled);
}
