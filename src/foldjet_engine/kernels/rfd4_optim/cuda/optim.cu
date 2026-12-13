// Fused optimizer passes for the RFD4 optimizer graph (H100). Same arithmetic as upstream's ``GroupedMuon.step`` / ``torch.optim.Adam`` in the graph
// of foldjet.design.rfd4_optim, in a few passes instead of dozens. Every product and sum is a separate IEEE operation (no contraction), in the
// order of the torch ops they replace.
//
//   muon_prep : g = keep ? grad * clip_factor : 0 ; momentum += (g - momentum) * (on (1-m)) ; update = lerp(g, momentum, m) -> bf16 into the
//               stacked Newton-Schulz input, with a partial sum of squares per block ; grad = 0
//   ns_norm   : the Newton-Schulz start, ``updates / updates.norm(dim=(-2, -1)).clamp(min=eps)`` in bf16 (one block per matrix sums the partials
//               in a fixed order, then every element is divided)
//   muon_apply: p = p * (1 - rate wd on) ; p += orthogonalized * (-rate ratio on)   (reads the Newton-Schulz output as it is, transposed or not)
//   adam      : clip + NaN select + Adam over a list of tensors (a block = a 4096-element chunk of one tensor) ; grad = 0
//   ema (optional, muon_apply and adam): average = lerp(average, new p, 1 - decay), torch's formula -- the EMA callback's update, done while p
//               is in registers (it runs whether the step was skipped or not, as the callback does)
//   gemm_beta : out = alpha a b + beta c for bf16 stacks (cuBLASLt, fp32 accumulation and epilogue) with c and out distinct: the
//               Newton-Schulz baddbmm without the copy of c into the result that torch.baddbmm makes first
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cublasLt.h>
#include <map>
#include <vector>

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// torch's lerp (``torch._foreach_lerp_(average, current, w)`` of the EMA callback): small weights from the average, large from the end
__device__ __forceinline__ float lerp_torch(float e, float v, float w) {
  const float diff = __fsub_rn(v, e);
  return fabsf(w) < 0.5f ? __fmaf_rn(w, diff, e) : __fsub_rn(v, __fmul_rn(diff, __fsub_rn(1.f, w)));
}

__global__ void k_prep(const int64_t* __restrict__ gp, const int64_t* __restrict__ bp, __nv_bfloat16* __restrict__ out,
                       float* __restrict__ part, long n4, float m, float omm, int nesterov, const float* __restrict__ on_p,
                       const float* __restrict__ fac_p, int zero) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  float sq = 0.f;
  if (i < n4) {
    float4* g4 = reinterpret_cast<float4*>(gp[t]);
    float4* b4 = reinterpret_cast<float4*>(bp[t]);
    const float on = *on_p, fac = *fac_p, c1 = __fmul_rn(on, omm);
    const bool keep = on != 0.f;
    float4 g = g4[i], b = b4[i];
    float gv[4] = {g.x, g.y, g.z, g.w}, bv[4] = {b.x, b.y, b.z, b.w}, u[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float gg = keep ? __fmul_rn(gv[k], fac) : 0.f;
      const float change = __fmul_rn(__fsub_rn(gg, bv[k]), c1);
      const float nb = __fadd_rn(bv[k], change);
      bv[k] = nb;
      if (nesterov) {
        const float d = __fsub_rn(nb, gg);
        u[k] = (m < 0.5f) ? __fadd_rn(gg, __fmul_rn(m, d)) : __fsub_rn(nb, __fmul_rn(d, __fsub_rn(1.f, m)));
      } else {
        u[k] = nb;
      }
    }
    b4[i] = make_float4(bv[0], bv[1], bv[2], bv[3]);
    if (zero) g4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + (long)t * n4 * 4 + i * 4);
    const __nv_bfloat162 a = __floats2bfloat162_rn(u[0], u[1]), c = __floats2bfloat162_rn(u[2], u[3]);
    o2[0] = a;
    o2[1] = c;
    const float2 fa = __bfloat1622float2(a), fc = __bfloat1622float2(c);
    sq = __fadd_rn(__fadd_rn(__fmul_rn(fa.x, fa.x), __fmul_rn(fa.y, fa.y)), __fadd_rn(__fmul_rn(fc.x, fc.x), __fmul_rn(fc.y, fc.y)));
  }
  // fixed-order block sum -> one partial per block
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  __shared__ float w[8];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int k = 0; k < (int)(blockDim.x >> 5); ++k) s += w[k];
    part[(long)t * gridDim.x + blockIdx.x] = s;
  }
}

// the bf16 norm of every matrix: sum the partials in a fixed order, round to bf16, clamp, round again (torch: norm -> bf16, clamp(min) -> bf16)
__global__ void k_norm(const float* __restrict__ part, int np, float eps, float* __restrict__ scale) {
  const int t = blockIdx.x;
  float s = 0.f;
  for (int k = threadIdx.x; k < np; k += blockDim.x) s += part[(long)t * np + k];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float w[32];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.f;
    for (int k = 0; k < (int)(blockDim.x >> 5); ++k) tot += w[k];
    const float nrm = bf16r(sqrtf(tot));
    scale[t] = bf16r(fmaxf(nrm, eps));
  }
}

__global__ void k_scale(__nv_bfloat16* __restrict__ x, const float* __restrict__ scale, long n4) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const int t = blockIdx.y;
  const float s = scale[t];
  __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(x + (long)t * n4 * 4 + i * 4);
  const float2 a = __bfloat1622float2(x2[0]), c = __bfloat1622float2(x2[1]);
  x2[0] = __floats2bfloat162_rn(__fdiv_rn(a.x, s), __fdiv_rn(a.y, s));
  x2[1] = __floats2bfloat162_rn(__fdiv_rn(c.x, s), __fdiv_rn(c.y, s));
}

// 32 x 32 tile of one [M, N] parameter; `orth` is [N, M] row-major when tr (the transposed Newton-Schulz result), else [M, N].
__global__ void k_apply(const int64_t* __restrict__ pp, const __nv_bfloat16* __restrict__ orth, int M, int N, int tr,
                        const float* __restrict__ on_p, const float* __restrict__ rate_p, float wd, float ratio,
                        const int64_t* __restrict__ ep, float ew) {
  __shared__ float tile[32][33];
  const int t = blockIdx.z;
  float* p = reinterpret_cast<float*>(pp[t]);
  float* ema = ep ? reinterpret_cast<float*>(ep[t]) : nullptr;
  const __nv_bfloat16* o = orth + (long)t * M * N;
  const int j0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
  const float on = *on_p, rate = *rate_p;
  const float decay = __fsub_rn(1.f, __fmul_rn(__fmul_rn(rate, wd), on));
  const float coef = __fmul_rn(__fmul_rn(-rate, ratio), on);
  if (tr) {  // tile[jj][ii] = orth[(j0 + jj) * M + i0 + ii], read along ii (= i, the contiguous axis of orth)
    for (int r = threadIdx.y; r < 32; r += 8) {
      const int jj = r, ii = threadIdx.x;
      tile[jj][ii] = (j0 + jj < N && i0 + ii < M) ? __bfloat162float(o[(long)(j0 + jj) * M + i0 + ii]) : 0.f;
    }
    __syncthreads();
  }
  for (int r = threadIdx.y; r < 32; r += 8) {
    const int i = i0 + r, j = j0 + threadIdx.x;
    if (i < M && j < N) {
      const float u = tr ? tile[threadIdx.x][r] : __bfloat162float(o[(long)i * N + j]);
      float v = __fmul_rn(p[(long)i * N + j], decay);
      v = __fadd_rn(v, __fmul_rn(u, coef));
      p[(long)i * N + j] = v;
      if (ema) ema[(long)i * N + j] = lerp_torch(ema[(long)i * N + j], v, ew);
    }
  }
}

// k_apply for orth in the parameter's orientation, 4 elements per thread (float4 p / EMA, 8-byte orth): the same statements per element
__global__ void k_apply4(const int64_t* __restrict__ pp, const __nv_bfloat16* __restrict__ orth, long n4,
                         const float* __restrict__ on_p, const float* __restrict__ rate_p, float wd, float ratio,
                         const int64_t* __restrict__ ep, float ew) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const int t = blockIdx.y;
  float4* p4 = reinterpret_cast<float4*>(pp[t]);
  const uint2 ov = reinterpret_cast<const uint2*>(orth + (long)t * n4 * 4)[i];
  const float on = *on_p, rate = *rate_p;
  const float decay = __fsub_rn(1.f, __fmul_rn(__fmul_rn(rate, wd), on));
  const float coef = __fmul_rn(__fmul_rn(-rate, ratio), on);
  const float u[4] = {__uint_as_float(ov.x << 16), __uint_as_float(ov.x & 0xffff0000u), __uint_as_float(ov.y << 16),
                      __uint_as_float(ov.y & 0xffff0000u)};
  float4 pv = p4[i];
  float v[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = __fadd_rn(__fmul_rn(v[k], decay), __fmul_rn(u[k], coef));
  p4[i] = make_float4(v[0], v[1], v[2], v[3]);
  if (ep) {
    float4* e4 = reinterpret_cast<float4*>(ep[t]);
    const float4 e = e4[i];
    e4[i] = make_float4(lerp_torch(e.x, v[0], ew), lerp_torch(e.y, v[1], ew), lerp_torch(e.z, v[2], ew), lerp_torch(e.w, v[3], ew));
  }
}

// Adam over tensors that share one step count. starts[T + 1]: the first block of every tensor.
#define ADAM_CHUNK 4096
__global__ void k_adam(const int64_t* __restrict__ pp, const int64_t* __restrict__ gp, const int64_t* __restrict__ mp,
                       const int64_t* __restrict__ vp, const int64_t* __restrict__ sizes, const int* __restrict__ starts, int T,
                       const float* __restrict__ on_p, const float* __restrict__ fac_p, const float* __restrict__ rate_p,
                       const double* __restrict__ count_p, float c1f, float c2f, double b1, double b2, float eps,
                       const int64_t* __restrict__ ep, float ew) {
  int lo = 0, hi = T;  // the tensor of this block: last t with starts[t] <= blockIdx.x
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (starts[mid] <= (int)blockIdx.x) lo = mid; else hi = mid;
  }
  const int t = lo;
  float* p = reinterpret_cast<float*>(pp[t]);
  float* g = reinterpret_cast<float*>(gp[t]);
  float* m = reinterpret_cast<float*>(mp[t]);
  float* v = reinterpret_cast<float*>(vp[t]);
  float* ema = ep ? reinterpret_cast<float*>(ep[t]) : nullptr;
  const long n = sizes[t];
  const float on = *on_p, fac = *fac_p, rate = *rate_p;
  const bool keep = on != 0.f;
  const double count = *count_p;
  const float correct1 = (float)(1.0 - pow(b1, count)), correct2 = (float)(1.0 - pow(b2, count));
  const float sq2 = sqrtf(correct2);
  const float k1 = __fmul_rn(on, c1f), k2 = __fmul_rn(on, c2f);
  const float coef = __fmul_rn(__fdiv_rn(-rate, correct1), on);
  const long base = (long)(blockIdx.x - starts[t]) * ADAM_CHUNK;
  for (long e = base + threadIdx.x; e < base + ADAM_CHUNK && e < n; e += blockDim.x) {
    const float gg = keep ? __fmul_rn(g[e], fac) : 0.f;
    const float m0 = m[e], v0 = v[e];
    const float m1 = __fadd_rn(m0, __fmul_rn(__fsub_rn(gg, m0), k1));
    const float v1 = __fadd_rn(v0, __fmul_rn(__fsub_rn(__fmul_rn(gg, gg), v0), k2));
    const float den = __fadd_rn(__fdiv_rn(sqrtf(v1), sq2), eps);
    const float upd = __fmul_rn(__fdiv_rn(m1, den), coef);
    m[e] = m1;
    v[e] = v1;
    const float p1 = __fadd_rn(p[e], upd);
    p[e] = p1;
    if (ema) ema[e] = lerp_torch(ema[e], p1, ew);
    g[e] = 0.f;
  }
}

void muon_prep(torch::Tensor gp, torch::Tensor bp, torch::Tensor out, torch::Tensor part, double m, double omm, bool nesterov,
               torch::Tensor on, torch::Tensor fac, bool zero) {
  const long B = out.size(0), n = out.numel() / B, n4 = n / 4;
  TORCH_CHECK(n % 4 == 0 && out.is_contiguous() && gp.size(0) == B && bp.size(0) == B);
  const unsigned gx = (unsigned)((n4 + 255) / 256);
  TORCH_CHECK(part.numel() == (long)gx * B && part.scalar_type() == torch::kFloat32);
  dim3 grid(gx, (unsigned)B);
  k_prep<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(gp.data_ptr<int64_t>(), bp.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), part.data_ptr<float>(), n4, (float)m, (float)omm, (int)nesterov,
      on.data_ptr<float>(), fac.data_ptr<float>(), (int)zero);
}

// divide every matrix of the stack by its clamped bf16 norm (the partials come from muon_prep)
void ns_norm(torch::Tensor out, torch::Tensor part, torch::Tensor scale, double eps) {
  const long B = out.size(0), n = out.numel() / B, n4 = n / 4;
  const int np = (int)(part.numel() / B);
  k_norm<<<(unsigned)B, 256, 0, at::cuda::getCurrentCUDAStream()>>>(part.data_ptr<float>(), np, (float)eps, scale.data_ptr<float>());
  dim3 grid((unsigned)((n4 + 255) / 256), (unsigned)B);
  k_scale<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                                                               scale.data_ptr<float>(), n4);
}

void muon_apply(torch::Tensor pp, torch::Tensor orth, int64_t M, int64_t N, bool tr, torch::Tensor on, torch::Tensor rate, double wd,
                double ratio, torch::Tensor ep, double ew) {
  const long B = pp.size(0);
  TORCH_CHECK(orth.is_contiguous() && orth.numel() == B * M * N);
  if (!tr && (M * N) % 4 == 0) {   // parameters are 16-byte aligned (ops.supported)
    const long n4 = M * N / 4;
    k_apply4<<<dim3((unsigned)((n4 + 255) / 256), (unsigned)B), 256, 0, at::cuda::getCurrentCUDAStream()>>>(pp.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(orth.data_ptr<at::BFloat16>()), n4, on.data_ptr<float>(), rate.data_ptr<float>(), (float)wd,
        (float)ratio, ep.numel() ? ep.data_ptr<int64_t>() : nullptr, (float)ew);
    return;
  }
  dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), (unsigned)B), block(32, 8);
  k_apply<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(pp.data_ptr<int64_t>(),
      reinterpret_cast<const __nv_bfloat16*>(orth.data_ptr<at::BFloat16>()), (int)M, (int)N, (int)tr, on.data_ptr<float>(),
      rate.data_ptr<float>(), (float)wd, (float)ratio, ep.numel() ? ep.data_ptr<int64_t>() : nullptr, (float)ew);
}

void adam(torch::Tensor pp, torch::Tensor gp, torch::Tensor mp, torch::Tensor vp, torch::Tensor sizes, torch::Tensor starts, int64_t blocks,
          torch::Tensor on, torch::Tensor fac, torch::Tensor rate, torch::Tensor count, double b1, double b2, double eps,
          torch::Tensor ep, double ew) {
  const int T = (int)sizes.numel();
  TORCH_CHECK(starts.numel() == T + 1 && count.scalar_type() == torch::kFloat64);
  k_adam<<<(unsigned)blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pp.data_ptr<int64_t>(), gp.data_ptr<int64_t>(),
      mp.data_ptr<int64_t>(), vp.data_ptr<int64_t>(), sizes.data_ptr<int64_t>(), starts.data_ptr<int>(), T, on.data_ptr<float>(),
      fac.data_ptr<float>(), rate.data_ptr<float>(), count.data_ptr<double>(), (float)(1 - b1), (float)(1 - b2), b1, b2,
      (float)eps, ep.numel() ? ep.data_ptr<int64_t>() : nullptr, (float)ew);
}

#define LT_CHECK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cuBLASLt: " #x)

// (op transposed?, leading dimension) of a [B, R, C] operand with unit-stride rows or columns
static void lt_operand(const torch::Tensor& t, bool& tr, int64_t& ld) {
  if (t.stride(2) == 1 && t.stride(1) >= t.size(2)) { tr = false; ld = t.stride(1); return; }
  TORCH_CHECK(t.stride(1) == 1 && t.stride(2) >= t.size(1), "gemm_beta: operands need a unit-stride row or column");
  tr = true; ld = t.stride(2);
}

static cublasLtMatrixLayout_t lt_layout(int64_t rows, int64_t cols, int64_t ld, int64_t batch, int64_t bstride) {
  cublasLtMatrixLayout_t l;
  LT_CHECK(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, (uint64_t)rows, (uint64_t)cols, ld));
  const int32_t count = (int32_t)batch;
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &bstride, sizeof(bstride)));
  return l;
}

struct LtPlan { cublasLtMatmulDesc_t desc; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; };

// out [B, M, N] = alpha a [B, M, K] b [B, K, N] + beta c [B, M, N]; c and out contiguous and distinct; no workspace (graph-safe)
void gemm_beta(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor out, double alpha, double beta) {
  TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16 && c.scalar_type() == torch::kBFloat16 &&
              out.scalar_type() == torch::kBFloat16 && a.dim() == 3 && b.dim() == 3 && c.dim() == 3 && out.dim() == 3);
  const int64_t B = a.size(0), M = a.size(1), K = a.size(2), N = b.size(2);
  TORCH_CHECK(b.size(0) == B && b.size(1) == K && c.sizes() == out.sizes() && out.size(0) == B && out.size(1) == M && out.size(2) == N);
  TORCH_CHECK(c.is_contiguous() && out.is_contiguous() && c.data_ptr() != out.data_ptr(), "gemm_beta: c, out contiguous and distinct");
  bool ta, tb;
  int64_t lda, ldb;
  lt_operand(a, ta, lda);
  lt_operand(b, tb, ldb);
  // column-major: out^T (N x M) = b^T (N x K) a^T (K x M): cuBLAS's first operand is b's memory, the second a's
  static std::map<std::vector<int64_t>, LtPlan> plans;
  const std::vector<int64_t> key{B, M, K, N, ta, tb, lda, ldb, a.stride(0), b.stride(0), (int64_t)a.get_device()};
  auto it = plans.find(key);
  cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
  if (it == plans.end()) {
    LtPlan p;
    LT_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t opa = tb ? CUBLAS_OP_T : CUBLAS_OP_N, opb = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
    p.la = tb ? lt_layout(K, N, ldb, B, b.stride(0)) : lt_layout(N, K, ldb, B, b.stride(0));
    p.lb = ta ? lt_layout(M, K, lda, B, a.stride(0)) : lt_layout(K, M, lda, B, a.stride(0));
    p.lc = lt_layout(N, M, N, B, M * N);
    cublasLtMatmulPreference_t pref;
    LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t ws = 0;
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res;
    int found = 0;
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, p.desc, p.la, p.lb, p.lc, p.lc, pref, 1, &res, &found));
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(found > 0, "gemm_beta: no cuBLASLt algorithm without workspace");
    p.algo = res.algo;
    it = plans.emplace(key, p).first;
  }
  const LtPlan& p = it->second;
  const float fa = (float)alpha, fb = (float)beta;
  LT_CHECK(cublasLtMatmul(handle, p.desc, &fa, b.data_ptr(), p.la, a.data_ptr(), p.lb, &fb, c.data_ptr(), p.lc, out.data_ptr(), p.lc,
                          &p.algo, nullptr, 0, at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_beta", &gemm_beta);
  m.def("muon_prep", &muon_prep);
  m.def("ns_norm", &ns_norm);
  m.def("muon_apply", &muon_apply);
  m.def("adam", &adam);
}
