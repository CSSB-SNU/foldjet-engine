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

// ---------------------------------------------------------------------------------------------------------------------------------
// the few-rows fp32 training step, saved-activation form (sm_86): the forward keeps a | b (fp32, the dual GEMM's own accumulators scaled by s_ab) and h16,
// so the backward does not redo the a | b GEMM (2/3 of gate_f16's MMAs) nor the h16 epilogue, and the weight gradients read the saved tensors as they are
// (operands whose M / N dimension is contiguous: ldmatrix.trans) instead of through transposing copies.  Every value is the bit pattern the recomputing
// kernels (gate_f16_kernel, ``wgrad_scaled`` on the transposed copies) produce: the same mainloops, the same epilogue expressions.
namespace {
using namespace a100;

// dual_swiglu_kernel<F16Of<C>, 0>'s epilogue plus the saves: p.ab (read as float*) [M][2H] = (a | b) * s_ab
template <class C>
__global__ void __launch_bounds__(C::NTHR, C::MINB) dual_save_f16_kernel(const DualParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t smem = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q = lane & 3;
  const int wm = warp / C::WN, wn = warp % C::WN;
  const int hn0 = blockIdx.x * C::HPW * C::WN, m0 = blockIdx.y * C::BM;
  Frag<C> fr(wm, wn, lane);
  float acc[C::MT][C::NT][4];
  zero_acc<C>(acc);
  dual_mainloop<C>(acc, smem, p, m0, hn0, fr, tid);
  const float s_ab = __ldg(p.sc + 1), s_h = __ldg(p.sc + 2);
  float* abf = reinterpret_cast<float*>(p.ab);
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int j = 0; j < C::NT / 2; ++j)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float av[2], bv[2], hv[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          av[k] = acc[mt][j][2 * hh + k] * s_ab;
          bv[k] = acc[mt][C::NT / 2 + j][2 * hh + k] * s_ab;
          hv[k] = av[k] * sigmoid_f32(av[k]) * bv[k] * s_h;
        }
        const uint32_t rl = (uint32_t)(wm * C::MT * 16 + 16 * mt + 8 * hh + g8), chunk = (uint32_t)(wn * (C::HPW / 8) + j);
        sts32(smem + swz_off<C::CPH>(rl, chunk) + 4 * q, pack_f16(hv[0], hv[1]));
        const int row = m0 + (int)rl;
        if (row < p.M) {
          const size_t o = (size_t)row * 2 * p.H + hn0 + chunk * 8 + 2 * q;
          *reinterpret_cast<float2*>(abf + o) = make_float2(av[0], av[1]);
          *reinterpret_cast<float2*>(abf + o + p.H) = make_float2(bv[0], bv[1]);
        }
      }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < (C::BM * C::CPH) / C::NTHR; ++j) {
    const int i = tid + j * C::NTHR, r = i / C::CPH, c = i % C::CPH;
    if (m0 + r < p.M) stg128(p.h + (size_t)(m0 + r) * p.H + (size_t)hn0 + c * 8, lds128(smem + swz_off<C::CPH>(r, c)));
  }
}

// gate_f16_kernel with a | b read from p.ab (fp32, saved by the forward) instead of recomputed: C = F16Of<GCfg<BM, BN, 32, WM, WN, ST>> is the dh tile (dh =
// dy16 Ws16, A = p.a2 [M][K], B = p.wsT [H][K]); out p.dab = fp16 [dA | dB] / s_dab.  h16 is not written (the forward's is bit-identical).
template <class C>
__global__ void __launch_bounds__(C::NTHR, C::MINB) gate_saved_kernel(const DualParams p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t smem = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q = lane & 3;
  const int wm = warp / C::WN, wn = warp % C::WN;
  const int hn0 = blockIdx.x * C::BN, m0 = blockIdx.y * C::BM;
  float dacc[C::MT][C::NT][4];
  zero_acc<C>(dacc);
  const int KT = p.K / C::BK;
  if (m0 + C::BM <= p.M) {
    using L = LeanCopies<C>;
    const char* pa[L::NJA];
    const char* pb[L::NJB];
    const int ra = tid / C::CPA, ca = tid % C::CPA, rb = tid / C::CPB, cb = tid % C::CPB;
#pragma unroll
    for (int j = 0; j < L::NJA; ++j) pa[j] = reinterpret_cast<const char*>(p.a2 + (size_t)(m0 + ra + j * L::RPJA) * p.K) + ca * 16;
#pragma unroll
    for (int j = 0; j < L::NJB; ++j) pb[j] = reinterpret_cast<const char*>(p.wsT + (size_t)(hn0 + rb + j * L::RPJB) * p.K) + cb * 16;
    gemm_mainloop_lean<C>(dacc, smem, KT, pa, pb, LeanFrag<C>(wm, wn, lane), tid);
  } else {
    auto load_a = [&](uint32_t stage, int kt) {
      load_rows_k<C::BM, C::CPA, C::NTHR>(stage, kt * C::BK, [&](int r) { return m0 + r < p.M ? p.a2 + (size_t)(m0 + r) * p.K : nullptr; }, tid);
    };
    auto load_b = [&](uint32_t stage, int kt) {
      load_rows_k<C::BN, C::CPB, C::NTHR>(stage, kt * C::BK, [&](int r) { return p.wsT + (size_t)(hn0 + r) * p.K; }, tid);
    };
    gemm_mainloop<C>(dacc, smem, KT, load_a, load_b, Frag<C>(wm, wn, lane));
  }
  const float s_dh = __ldg(p.bs + 5), inv_dab = __ldg(p.bs + 4);
  const float* abf = reinterpret_cast<const float*>(p.ab);
  uint32_t* dab16 = reinterpret_cast<uint32_t*>(p.dab);
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int row = m0 + wm * C::MT * 16 + 16 * mt + 8 * hh + g8;
      if (row >= p.M) continue;
#pragma unroll
      for (int j = 0; j < C::NT; ++j) {
        const int col = hn0 + (wn * C::NT + j) * 8 + 2 * q;
        const size_t o = (size_t)row * 2 * p.H + col;
        const float2 a2 = __ldg(reinterpret_cast<const float2*>(abf + o)), b2 = __ldg(reinterpret_cast<const float2*>(abf + o + p.H));
        const float av[2] = {a2.x, a2.y}, bv[2] = {b2.x, b2.y};
        float dav[2], dbv[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float d = dacc[mt][j][2 * hh + k] * s_dh;
          const float sg = sigmoid_f32(av[k]), silu = av[k] * sg;
          dbv[k] = d * silu * inv_dab;
          dav[k] = d * bv[k] * fmaf(silu, 1.f - sg, sg) * inv_dab;
        }
        dab16[o >> 1] = pack_f16(dav[0], dav[1]);
        dab16[(o + p.H) >> 1] = pack_f16(dbv[0], dbv[1]);
      }
    }
}

// out [M, N] fp32 = s sum_k A[k][m] B[k][n], A [K][M] and B [K][N] fp16 row-major (the weight gradients of row-major saves: dW = (saved operand)^T (saved
// operand)), s = *sp.  The accumulation order is the one of ``gemm_res_kernel`` (k slices of BK = 32, k steps of 16 in order): the same bits as wgrad_scaled
// on the transposed copies.
template <int BM_, int BN_, int WM_, int WN_, int ST_>
struct WgCfg {
  static constexpr int BM = BM_, BN = BN_, BK = 32, WM = WM_, WN = WN_, ST = ST_;
  static constexpr int NTHR = 32 * WM * WN, MT = BM / (16 * WM), NT = BN / (8 * WN);
  static constexpr int CPA = BM / 8, CPB = BN / 8;                       // 16-byte chunks per smem row of an A / B stage ([BK][BM], [BK][BN])
  static constexpr int A_STAGE = BK * BM * 2, B_STAGE = BK * BN * 2;
  static constexpr int SMEM = ST * (A_STAGE + B_STAGE);
  static constexpr int MINB = NTHR <= 128 ? 2 : 1;
  static_assert(BM % (16 * WM) == 0 && BN % (8 * WN) == 0 && NT % 2 == 0, "warp tiling");
  static_assert((BK * CPA) % NTHR == 0 && (BK * CPB) % NTHR == 0, "tile copy");
  static_assert(SMEM <= 48 * 1024, "dynamic shared memory above 48 KB needs the attribute");
};

template <class C>
__global__ void __launch_bounds__(C::NTHR, C::MINB) wgrad_nt_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, float* __restrict__ out,
                                                                    const float* __restrict__ sp, int M, int N, int K) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t smem = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q = lane & 3;
  const int wm = warp / C::WN, wn = warp % C::WN;
  const int n0 = blockIdx.x * C::BN, m0 = blockIdx.y * C::BM;
  const uint32_t sA = smem, sB = smem + C::ST * C::A_STAGE;
  float acc[C::MT][C::NT][4];
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < C::NT; ++nt) { acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f; }
  const int KT = K / C::BK;
  // per-thread copy sources at k = 0 (an A / B stage row is one k row: advancing k adds BK rows)
  constexpr int NJA = C::BK * C::CPA / C::NTHR, NJB = C::BK * C::CPB / C::NTHR, RPJA = C::NTHR / C::CPA, RPJB = C::NTHR / C::CPB;
  const char* pa[NJA];
  const char* pb[NJB];
  const int ra = tid / C::CPA, ca = tid % C::CPA, rb = tid / C::CPB, cb = tid % C::CPB;
#pragma unroll
  for (int j = 0; j < NJA; ++j) pa[j] = reinterpret_cast<const char*>(A + (size_t)(ra + j * RPJA) * M + m0) + ca * 16;
#pragma unroll
  for (int j = 0; j < NJB; ++j) pb[j] = reinterpret_cast<const char*>(B + (size_t)(rb + j * RPJB) * N + n0) + cb * 16;
  auto issue = [&](int stage, int kt) {
    const size_t ka = (size_t)kt * C::BK * M * 2, kb = (size_t)kt * C::BK * N * 2;
#pragma unroll
    for (int j = 0; j < NJA; ++j) cp_async16(sA + stage * C::A_STAGE + swz_off<C::CPA>(ra + j * RPJA, ca), pa[j] + ka);
#pragma unroll
    for (int j = 0; j < NJB; ++j) cp_async16(sB + stage * C::B_STAGE + swz_off<C::CPB>(rb + j * RPJB, cb), pb[j] + kb);
  };
#pragma unroll
  for (int s = 0; s < C::ST - 1; ++s) {
    if (s < KT) issue(s, s);
    cp_async_commit();
  }
  const uint32_t a_krow = (uint32_t)((lane & 7) + 8 * (lane >> 4)), a_mc = (uint32_t)((lane >> 3) & 1);
  const uint32_t b_krow = (uint32_t)((lane & 7) + 8 * ((lane >> 3) & 1)), b_nc = (uint32_t)(lane >> 4);
  int rd = 0, wr = C::ST - 1;
#pragma unroll 1
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<C::ST - 2>();
    __syncthreads();
    if (kt + C::ST - 1 < KT) issue(wr, kt + C::ST - 1);
    cp_async_commit();
    const uint32_t a_base = sA + rd * C::A_STAGE, b_base = sB + rd * C::B_STAGE;
    uint32_t fa[2][C::MT][4], fb[2][C::NT / 2][4];
    auto load_frags = [&](int buf, int ks) {
#pragma unroll
      for (int mt = 0; mt < C::MT; ++mt) ldsm_x4_t(fa[buf][mt], a_base + swz_off<C::CPA>(16 * ks + a_krow, (uint32_t)(wm * C::MT * 2 + 2 * mt) + a_mc));
#pragma unroll
      for (int np = 0; np < C::NT / 2; ++np) ldsm_x4_t(fb[buf][np], b_base + swz_off<C::CPB>(16 * ks + b_krow, (uint32_t)(wn * C::NT + 2 * np) + b_nc));
    };
    load_frags(0, 0);
#pragma unroll
    for (int ks = 0; ks < C::BK / 16; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < C::BK / 16) load_frags(cur ^ 1, ks + 1);
#pragma unroll
      for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int np = 0; np < C::NT / 2; ++np) {
          mma16816_f16(acc[mt][2 * np], fa[cur][mt], fb[cur][np][0], fb[cur][np][1]);
          mma16816_f16(acc[mt][2 * np + 1], fa[cur][mt], fb[cur][np][2], fb[cur][np][3]);
        }
    }
    rd = rd + 1 == C::ST ? 0 : rd + 1;
    wr = wr + 1 == C::ST ? 0 : wr + 1;
  }
  cp_async_wait<0>();
  const float s_o = __ldg(sp);
#pragma unroll
  for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int row = m0 + wm * C::MT * 16 + 16 * mt + 8 * hh + g8;
#pragma unroll
      for (int nt = 0; nt < C::NT; ++nt) {
        const size_t o = (size_t)row * N + n0 + (wn * C::NT + nt) * 8 + 2 * q;
        *reinterpret_cast<float2*>(out + o) = make_float2(fmaf(acc[mt][nt][2 * hh], s_o, 0.f), fmaf(acc[mt][nt][2 * hh + 1], s_o, 0.f));
      }
    }
}

using SDual12 = a100::F16Of<a100::DualCfg<64, 32, 2, 2, 4>>;            // few rows: 64 rows x 32 hidden units
using SGate0 = a100::F16Of<a100::GCfg<64, 32, 32, 2, 2, 4, false>>;     // dh tiles of the saved gate backward
using SGate1 = a100::F16Of<a100::GCfg<64, 64, 32, 2, 2, 4, false>>;
using SGate2 = a100::F16Of<a100::GCfg<128, 32, 32, 4, 1, 4, false>>;
using SGate3 = a100::F16Of<a100::GCfg<32, 64, 32, 2, 2, 4, false>>;
using WNt0 = WgCfg<64, 64, 2, 2, 4>;
using WNt1 = WgCfg<128, 64, 2, 2, 4>;
using WNt2 = WgCfg<64, 128, 2, 2, 4>;
using WNt3 = WgCfg<128, 128, 2, 4, 3>;

template <class C>
void launch_gate_saved(const a100::DualParams& p, cudaStream_t st) {
  static_assert(C::SMEM <= 48 * 1024, "dynamic shared memory above 48 KB needs the attribute");
  const dim3 grid((unsigned)(p.H / C::BN), (unsigned)((p.M + C::BM - 1) / C::BM));
  gate_saved_kernel<C><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <class C>
void launch_wg(const uint16_t* A, const uint16_t* B, float* out, const float* sp, int M, int N, int K, cudaStream_t st) {
  TORCH_CHECK(M % C::BM == 0 && N % C::BN == 0 && K % C::BK == 0, "wgrad_nt tiling: M % BM, N % BN, K % 32");
  const dim3 grid((unsigned)(N / C::BN), (unsigned)(M / C::BM));
  wgrad_nt_kernel<C><<<grid, C::NTHR, C::SMEM, st>>>(A, B, out, sp, M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void check16(const torch::Tensor& t, int64_t r, int64_t c, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 2 && t.scalar_type() == at::kHalf && t.size(0) == r && t.size(1) == c, what);
}
}  // namespace

// (h16 [M, H] = fp16 silu(a) b / s_h, ab [M, 2H] fp32 = (a | b) s_ab): the forward's dual GEMM + SwiGLU of ``dual_swiglu_f16`` (config 12) with a | b saved
std::vector<torch::Tensor> dual_swiglu_f16_save(torch::Tensor a, torch::Tensor wa, torch::Tensor wb, torch::Tensor sc) {
  const int64_t M = a.size(0), K = a.size(1), H = wa.size(0);
  check16(a, M, K, "a: [M, K] fp16"); check16(wa, H, K, "wa: [H, K] fp16"); check16(wb, H, K, "wb: [H, K] fp16");
  TORCH_CHECK(sc.is_cuda() && sc.is_contiguous() && sc.scalar_type() == at::kFloat && sc.numel() == 8, "sc: fp32 [8]");
  using F = SDual12;
  static_assert(F::SMEM <= 48 * 1024, "dynamic shared memory above 48 KB needs the attribute");
  TORCH_CHECK(K % 32 == 0 && H % (F::HPW * F::WN) == 0, "dual tiling: K % 32, H % 32");
  auto h = torch::empty({M, H}, a.options());
  auto ab = torch::empty({M, 2 * H}, a.options().dtype(at::kFloat));
  if (M == 0) return {h, ab};
  a100::DualParams p{};
  p.a = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()); p.wa = reinterpret_cast<const __nv_bfloat16*>(wa.data_ptr());
  p.wb = reinterpret_cast<const __nv_bfloat16*>(wb.data_ptr()); p.h = reinterpret_cast<__nv_bfloat16*>(h.data_ptr());
  p.ab = reinterpret_cast<__nv_bfloat16*>(ab.data_ptr()); p.sc = sc.data_ptr<float>();
  p.M = (int)M; p.K = (int)K; p.H = (int)H;
  const dim3 grid((unsigned)(H / (F::HPW * F::WN)), (unsigned)((M + F::BM - 1) / F::BM));
  dual_save_f16_kernel<F><<<grid, F::NTHR, F::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {h, ab};
}

// dab [M, 2H] fp16 = [dA | dB] / s_dab from dy16 [M, D], Ws16^T [H, D], the saved ab [M, 2H] fp32 and the scales (sc: forward's, bs: dy_f16's)
torch::Tensor gate_f16_saved(torch::Tensor dy16, torch::Tensor wst16, torch::Tensor ab, torch::Tensor sc, torch::Tensor bs, int64_t cfg) {
  const int64_t M = dy16.size(0), K = dy16.size(1), H = wst16.size(0);
  check16(dy16, M, K, "dy16: [M, K] fp16"); check16(wst16, H, K, "wst16: [H, K] fp16");
  TORCH_CHECK(ab.is_cuda() && ab.is_contiguous() && ab.scalar_type() == at::kFloat && ab.size(0) == M && ab.size(1) == 2 * H, "ab: [M, 2H] fp32");
  TORCH_CHECK(sc.is_cuda() && sc.scalar_type() == at::kFloat && sc.numel() == 8 && bs.is_cuda() && bs.scalar_type() == at::kFloat && bs.numel() == 8, "sc / bs: fp32 [8]");
  TORCH_CHECK(K % 32 == 0 && H % 64 == 0, "gate tiling: K % 32, H % 64");
  auto dab = torch::empty({M, 2 * H}, dy16.options());
  if (M == 0) return dab;
  a100::DualParams p{};
  p.a2 = reinterpret_cast<const __nv_bfloat16*>(dy16.data_ptr()); p.wsT = reinterpret_cast<const __nv_bfloat16*>(wst16.data_ptr());
  p.ab = reinterpret_cast<__nv_bfloat16*>(ab.data_ptr()); p.sc = sc.data_ptr<float>(); p.bs = bs.data_ptr<float>();
  p.dab = reinterpret_cast<__nv_bfloat16*>(dab.data_ptr());
  p.M = (int)M; p.K = (int)K; p.H = (int)H;
  auto st = at::cuda::getCurrentCUDAStream();
  switch ((int)cfg) {
    case 0: launch_gate_saved<SGate0>(p, st); break;
    case 1: launch_gate_saved<SGate1>(p, st); break;
    case 2: launch_gate_saved<SGate2>(p, st); break;
    case 3: launch_gate_saved<SGate3>(p, st); break;
    default: TORCH_CHECK(false, "gate_f16_saved tile config ", cfg, " (0 .. 3)");
  }
  return dab;
}

// out [M, N] fp32 = bs[idx] sum_k a[k][m] b[k][n]: a [K, M], b [K, N] fp16 row-major (no transposed copies), K % 32 == 0
torch::Tensor wgrad_scaled_nt(torch::Tensor a, torch::Tensor b, torch::Tensor bs, int64_t idx, int64_t cfg) {
  const int64_t K = a.size(0), M = a.size(1), N = b.size(1);
  check16(a, K, M, "a: [K, M] fp16"); check16(b, K, N, "b: [K, N] fp16");
  TORCH_CHECK(bs.is_cuda() && bs.is_contiguous() && bs.scalar_type() == at::kFloat && bs.numel() == 8 && idx >= 0 && idx < 3, "wgrad_scaled_nt: bs fp32 [8]");
  auto out = torch::empty({M, N}, a.options().dtype(at::kFloat));
  auto st = at::cuda::getCurrentCUDAStream();
  const uint16_t* pa = reinterpret_cast<const uint16_t*>(a.data_ptr());
  const uint16_t* pb = reinterpret_cast<const uint16_t*>(b.data_ptr());
  float* po = out.data_ptr<float>();
  const float* sp = bs.data_ptr<float>() + idx;
  switch ((int)cfg) {
    case 0: launch_wg<WNt0>(pa, pb, po, sp, (int)M, (int)N, (int)K, st); break;
    case 1: launch_wg<WNt1>(pa, pb, po, sp, (int)M, (int)N, (int)K, st); break;
    case 2: launch_wg<WNt2>(pa, pb, po, sp, (int)M, (int)N, (int)K, st); break;
    case 3: launch_wg<WNt3>(pa, pb, po, sp, (int)M, (int)N, (int)K, st); break;
    default: TORCH_CHECK(false, "wgrad_scaled_nt tile config ", cfg, " (0 .. 3)");
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("f32_forms_fast", &f32_forms_fast);
  m.def("wgrad_scaled", &wgrad_scaled);
  m.def("dual_swiglu_f16_save", &dual_swiglu_f16_save);
  m.def("gate_f16_saved", &gate_f16_saved);
  m.def("wgrad_scaled_nt", &wgrad_scaled_nt);
}
