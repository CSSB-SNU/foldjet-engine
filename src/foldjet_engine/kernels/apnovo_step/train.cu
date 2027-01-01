// AlphaProtein-Novo TRAINING kernels: forward + backward of the elementwise / row ops of the denoiser block that autograd otherwise runs as many small
// kernels. fp32, contiguous, C a multiple of 4 (one warp per row for the row ops; LayerNorm with the two-pass variance, as F.layer_norm).
//
//   ada_fwd / ada_bwd     y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]  (adaptive LayerNorm; one [R, 2C] modulation tensor; the backward returns dx and the
//                         [R, 2C] gradient  [dy * xhat * sigmoid(s) * (1 - sigmoid(s)) | dy])
//   colsum                db[n] = sum_r dy[r, n]  (the bias gradient of a Dense), deterministic two-stage reduction (last block of a column tile sums the
//                         partials in a fixed order)
#include <cfloat>
#include <cstdint>
#include <cstring>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kD = 32;

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

template <int CH>
__global__ void ada_fwd_k(const float* __restrict__ x, const float* __restrict__ s,
                          const float* __restrict__ b, const float* __restrict__ be, float* __restrict__ y, float2* __restrict__ st, long rows, int c) {
  const int lane = threadIdx.x & 31;
  const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int chunks = c >> 2;
  float4 v[CH];
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      const float4 a = reinterpret_cast<const float4*>(x + row * c)[i];
      v[k] = a;
      sum += (a.x + a.y) + (a.z + a.w);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const float mean = sum / c;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      const float4 a = v[k];
      const float d0 = a.x - mean, d1 = a.y - mean, d2 = a.z - mean, d3 = a.w - mean;
      ss += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = rsqrtf(ss / c + 1e-5f);
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      float4 sc = reinterpret_cast<const float4*>(s + row * 2 * c)[i], bi = reinterpret_cast<const float4*>(b + row * 2 * c)[i];
      if (be) {  // the folded bias of the bank (``beff``): added here, not by the GEMM
        const float4 e0 = reinterpret_cast<const float4*>(be)[i], e1 = reinterpret_cast<const float4*>(be + c)[i];
        sc.x += e0.x; sc.y += e0.y; sc.z += e0.z; sc.w += e0.w; bi.x += e1.x; bi.y += e1.y; bi.z += e1.z; bi.w += e1.w;
      }
      float4 o;
      o.x = sigm(sc.x) * ((v[k].x - mean) * rstd) + bi.x;
      o.y = sigm(sc.y) * ((v[k].y - mean) * rstd) + bi.y;
      o.z = sigm(sc.z) * ((v[k].z - mean) * rstd) + bi.z;
      o.w = sigm(sc.w) * ((v[k].w - mean) * rstd) + bi.w;
      reinterpret_cast<float4*>(y + row * c)[i] = o;
    }
  }
  if (lane == 0) st[row] = make_float2(mean, rstd);
}

template <int CH>
__global__ void ada_bwd_k(const float* __restrict__ x, const float* __restrict__ s, const float2* __restrict__ st, const float* __restrict__ dy,
                          const float* __restrict__ be, const float* __restrict__ res, float* __restrict__ dx, float* __restrict__ ds, long rows, int c) {
  const int lane = threadIdx.x & 31;
  const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int chunks = c >> 2;
  const float2 ms = st[row];
  const float mean = ms.x, rstd = ms.y;
  float4 xh[CH], g[CH];
  float sg_ = 0.f, sgx = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      const float4 xv = reinterpret_cast<const float4*>(x + row * c)[i];
      float4 sv = reinterpret_cast<const float4*>(s + row * 2 * c)[i];
      if (be) {
        const float4 e0 = reinterpret_cast<const float4*>(be)[i];
        sv.x += e0.x; sv.y += e0.y; sv.z += e0.z; sv.w += e0.w;
      }
      const float4 dv = reinterpret_cast<const float4*>(dy + row * c)[i];
      float4 h, gg, dsv;
      h.x = (xv.x - mean) * rstd; h.y = (xv.y - mean) * rstd; h.z = (xv.z - mean) * rstd; h.w = (xv.w - mean) * rstd;
      const float s0 = sigm(sv.x), s1 = sigm(sv.y), s2 = sigm(sv.z), s3 = sigm(sv.w);
      gg.x = dv.x * s0; gg.y = dv.y * s1; gg.z = dv.z * s2; gg.w = dv.w * s3;
      dsv.x = dv.x * h.x * s0 * (1.f - s0); dsv.y = dv.y * h.y * s1 * (1.f - s1);
      dsv.z = dv.z * h.z * s2 * (1.f - s2); dsv.w = dv.w * h.w * s3 * (1.f - s3);
      reinterpret_cast<float4*>(ds + row * 2 * c)[i] = dsv;
      reinterpret_cast<float4*>(ds + row * 2 * c + c)[i] = dv;  // db = dy
      xh[k] = h; g[k] = gg;
      sg_ += (gg.x + gg.y) + (gg.z + gg.w);
      sgx += (gg.x * h.x + gg.y * h.y) + (gg.z * h.z + gg.w * h.w);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sg_ += __shfl_xor_sync(0xffffffffu, sg_, o);
    sgx += __shfl_xor_sync(0xffffffffu, sgx, o);
  }
  const float m1 = sg_ / c, m2 = sgx / c;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      float4 o;
      o.x = rstd * (g[k].x - m1 - xh[k].x * m2); o.y = rstd * (g[k].y - m1 - xh[k].y * m2);
      o.z = rstd * (g[k].z - m1 - xh[k].z * m2); o.w = rstd * (g[k].w - m1 - xh[k].w * m2);
      if (res) { const float4 r = reinterpret_cast<const float4*>(res + row * c)[i]; o.x += r.x; o.y += r.y; o.z += r.z; o.w += r.w; }
      reinterpret_cast<float4*>(dx + row * c)[i] = o;
    }
  }
}

// column sums: block (32 x 8) = 32 float4 columns x 8 row groups; blockIdx.x a column tile (128 columns), blockIdx.y a row chunk of `chunk` rows.
constexpr int kMaxTiles = 4096;
__device__ unsigned g_count[2 * kMaxTiles];  // two counter sets: the side stream's column sums (overlapped weight gradients) never share counters with the main stream's
__global__ void colsum_k(const float* __restrict__ dy, float* __restrict__ part, float* __restrict__ out, long rows, int n, int chunk, int nchunks, int cbase) {
  __shared__ float4 red[8][32];
  __shared__ bool last;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int col4 = blockIdx.x * 32 + tx;
  const bool live = col4 * 4 < n;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const long r0 = (long)blockIdx.y * chunk;
  const long r1 = min(rows, r0 + chunk);
  if (live)
#pragma unroll 4
    for (long r = r0 + ty; r < r1; r += 8) {
      const float4 v = reinterpret_cast<const float4*>(dy + r * n)[col4];
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  red[ty][tx] = acc;
  __syncthreads();
  if (ty == 0) {
    float4 a = red[0][tx];
    for (int k = 1; k < 8; ++k) { const float4 t = red[k][tx]; a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w; }
    if (live) reinterpret_cast<float4*>(part + (long)blockIdx.y * n)[col4] = a;
  }
  __threadfence();
  __syncthreads();
  if (tx == 0 && ty == 0) {
    const unsigned prev = atomicAdd(&g_count[cbase + blockIdx.x], 1u);
    last = (prev == (unsigned)nchunks - 1);
  }
  __syncthreads();
  if (last) {  // block-uniform: the last block of this column tile adds the partials (fixed order: chunk k of group k % 8, then the 8 groups)
    __threadfence();
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live)
#pragma unroll 4
      for (int k = ty; k < nchunks; k += 8) {
        const float4 t = __ldcg(reinterpret_cast<const float4*>(part + (long)k * n) + col4);
        a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w;
      }
    red[ty][tx] = a;
    __syncthreads();
    if (ty == 0 && live) {
      float4 s = red[0][tx];
      for (int k = 1; k < 8; ++k) { const float4 t = red[k][tx]; s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w; }
      reinterpret_cast<float4*>(out)[col4] = s;
    }
    if (tx == 0 && ty == 0) g_count[cbase + blockIdx.x] = 0;
  }
}

template <int CH>
void launch_fwd(const at::Tensor& x, const at::Tensor& s, const float* be, at::Tensor& y, at::Tensor& st, long rows, int c) {
  ada_fwd_k<CH><<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), s.data_ptr<float>(), s.data_ptr<float>() + c, be, y.data_ptr<float>(),
                                                                                reinterpret_cast<float2*>(st.data_ptr<float>()), rows, c);
}
template <int CH>
void launch_bwd(const at::Tensor& x, const at::Tensor& s, const float* be, const float* res, const at::Tensor& st, const at::Tensor& dy, at::Tensor& dx, at::Tensor& ds, long rows, int c) {
  ada_bwd_k<CH><<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), s.data_ptr<float>(), reinterpret_cast<const float2*>(st.data_ptr<float>()),
                                                                                dy.data_ptr<float>(), be, res, dx.data_ptr<float>(), ds.data_ptr<float>(), rows, c);
}

void check_rows(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous() && t.dim() == 2, name, ": contiguous fp32 [R, C]");
}

// Folded conditioning of an adaptive LayerNorm: [scale | bias] = (LN(c) * g + lb) @ [ws | wb] + [bs | 0]  ==  LN(c) @ Weff + beff with
//   Weff[k, n] = g[k] * W[k, n],  beff[n] = sum_k lb[k] * W[k, n] + (n < C ? bs[n] : 0),  W = [ws | wb] ([K, 2C]).
// The kernels serve several instances of one launch (blockIdx.y = the instance; the pointers travel by value), so one launch folds all the adaptive
// LayerNorms of a block (``block_prep``) and the single-instance ops are the same kernels with one job.
constexpr int kMaxFold = 32;
struct FoldFwdJobs {
  const float *g[kMaxFold], *lb[kMaxFold], *ws[kMaxFold], *wb[kMaxFold], *bs[kMaxFold];
  float *weff[kMaxFold], *beff[kMaxFold];
};
struct FoldBwdJobs {
  const float *g[kMaxFold], *lb[kMaxFold], *ws[kMaxFold], *wb[kMaxFold], *dweff[kMaxFold], *dbeff[kMaxFold];
  float *dg[kMaxFold], *dlb[kMaxFold], *dws[kMaxFold], *dwb[kMaxFold], *dbs[kMaxFold];
};
__global__ void fold_w_k(FoldFwdJobs J, int K, int C) {
  const int j = blockIdx.y;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = (2 * C) >> 2;
  if (idx >= (long)K * n4) return;
  const int k = idx / n4, i = idx - (long)k * n4;
  const int n = i * 4;
  const float4 w = n < C ? reinterpret_cast<const float4*>(J.ws[j] + (long)k * C + n)[0] : reinterpret_cast<const float4*>(J.wb[j] + (long)k * C + n - C)[0];
  const float s = J.g[j][k];
  reinterpret_cast<float4*>(J.weff[j])[idx] = make_float4(w.x * s, w.y * s, w.z * s, w.w * s);
}
__global__ void fold_b_k(FoldFwdJobs J, int K, int C) {
  __shared__ float red[32][32];
  const int j = blockIdx.y;
  const int n = blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
  float a = 0.f;
  const float *lb = J.lb[j], *ws = J.ws[j], *wb = J.wb[j];
  if (n < 2 * C)
    for (int k = ty; k < K; k += 32) a += lb[k] * (n < C ? ws[(long)k * C + n] : wb[(long)k * C + n - C]);
  red[ty][threadIdx.x] = a;
  __syncthreads();
  if (ty == 0 && n < 2 * C) {
    float s = n < C ? J.bs[j][n] : 0.f;
    for (int jj = 0; jj < 32; ++jj) s += red[jj][threadIdx.x];
    J.beff[j][n] = s;
  }
}
// one warp per k: dg[k] = sum_n dWeff[k, n] W[k, n];  dlb[k] = sum_n W[k, n] dbeff[n];  dW[k, n] = g[k] dWeff[k, n] + lb[k] dbeff[n]  (split into dws | dwb)
__global__ void fold_bwd_k(FoldBwdJobs J, int K, int C) {
  const int j = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int k = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const float *ws = J.ws[j], *wb = J.wb[j], *dweff = J.dweff[j], *dbeff = J.dbeff[j];
  float *dws = J.dws[j], *dwb = J.dwb[j];
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < C; i += blockDim.x) J.dbs[j][i] = dbeff[i];
  if (k >= K) return;
  const float gk = J.g[j][k], lk = J.lb[j][k];
  float sg = 0.f, sl = 0.f;
  for (int n = lane * 4; n < 2 * C; n += 128) {
    const bool first = n < C;
    const float4 w = first ? *reinterpret_cast<const float4*>(ws + (long)k * C + n) : *reinterpret_cast<const float4*>(wb + (long)k * C + n - C);
    const float4 d = *reinterpret_cast<const float4*>(dweff + (long)k * 2 * C + n);
    const float4 e = *reinterpret_cast<const float4*>(dbeff + n);
    sg += (d.x * w.x + d.y * w.y) + (d.z * w.z + d.w * w.w);
    sl += (e.x * w.x + e.y * w.y) + (e.z * w.z + e.w * w.w);
    const float4 o = make_float4(gk * d.x + lk * e.x, gk * d.y + lk * e.y, gk * d.z + lk * e.z, gk * d.w + lk * e.w);
    *reinterpret_cast<float4*>(first ? dws + (long)k * C + n : dwb + (long)k * C + n - C) = o;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sg += __shfl_xor_sync(0xffffffffu, sg, o);
    sl += __shfl_xor_sync(0xffffffffu, sl, o);
  }
  if (lane == 0) { J.dg[j][k] = sg; J.dlb[j][k] = sl; }
}

// rectangle copies of several jobs in one launch (the concatenation of the projection weights and the scatter of their gradients): dst[r, c] = src[r, c]
// (src null: zeros) over rows x cols floats (cols a multiple of 4) with row strides sld / dld.
constexpr int kMaxCopy = 40, kCopyThreads = 256;
struct CopyJob {
  const float* src;
  float* dst;
  int rows, cols, sld, dld, blk0;
};
struct CopyJobs {
  CopyJob j[kMaxCopy];
  int n;
};
__global__ void __launch_bounds__(kCopyThreads) copy_jobs_k(CopyJobs J) {
  int t = 0;
  while (t + 1 < J.n && (int)blockIdx.x >= J.j[t + 1].blk0) ++t;
  const CopyJob c = J.j[t];
  const long idx = (long)(blockIdx.x - c.blk0) * kCopyThreads + threadIdx.x;
  const int c4 = c.cols >> 2;
  if (idx >= (long)c.rows * c4) return;
  const int r = idx / c4, k = idx - (long)r * c4;
  const float4 v = c.src ? reinterpret_cast<const float4*>(c.src + (long)r * c.sld)[k] : make_float4(0.f, 0.f, 0.f, 0.f);
  reinterpret_cast<float4*>(c.dst + (long)r * c.dld)[k] = v;
}

}  // namespace

static void launch_fold_fwd(const FoldFwdJobs& J, int n, int K, int C) {
  auto s = at::cuda::getCurrentCUDAStream();
  const long total = (long)K * (C / 2);
  fold_w_k<<<dim3((total + 255) / 256, n), 256, 0, s>>>(J, K, C);
  fold_b_k<<<dim3((2 * C + 31) / 32, n), dim3(32, 32), 0, s>>>(J, K, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
static void launch_fold_bwd(const FoldBwdJobs& J, int n, int K, int C) {
  fold_bwd_k<<<dim3((K + 7) / 8, n), 256, 0, at::cuda::getCurrentCUDAStream()>>>(J, K, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ws, wb [K, C] (the scale and bias Dense weights), bs [C], g, lb [K] (the conditioning LayerNorm's scale, bias). Returns (Weff [K, 2C], beff [2C]).
std::vector<at::Tensor> fold_fwd(at::Tensor g, at::Tensor lb, at::Tensor ws, at::Tensor wb, at::Tensor bs) {
  check_rows(ws, "ws"); check_rows(wb, "wb");
  const int K = ws.size(0), C = ws.size(1);
  TORCH_CHECK(C % 4 == 0 && wb.sizes() == ws.sizes() && g.numel() == K && lb.numel() == K && bs.numel() == C, "fold: shapes");
  TORCH_CHECK(g.is_contiguous() && lb.is_contiguous() && bs.is_contiguous() && g.scalar_type() == at::kFloat && lb.scalar_type() == at::kFloat && bs.scalar_type() == at::kFloat, "fold: contiguous fp32");
  const c10::cuda::CUDAGuard guard(ws.device());
  at::Tensor weff = at::empty({K, 2 * C}, ws.options()), beff = at::empty({2 * C}, ws.options());
  FoldFwdJobs J;
  J.g[0] = g.data_ptr<float>(); J.lb[0] = lb.data_ptr<float>(); J.ws[0] = ws.data_ptr<float>(); J.wb[0] = wb.data_ptr<float>(); J.bs[0] = bs.data_ptr<float>();
  J.weff[0] = weff.data_ptr<float>(); J.beff[0] = beff.data_ptr<float>();
  launch_fold_fwd(J, 1, K, C);
  return {weff, beff};
}
// Returns (dg [K], dlb [K], dws, dwb [K, C], dbs [C]).
std::vector<at::Tensor> fold_bwd(at::Tensor g, at::Tensor lb, at::Tensor ws, at::Tensor wb, at::Tensor dweff, at::Tensor dbeff) {
  check_rows(dweff, "dweff");
  const int K = ws.size(0), C = ws.size(1);
  TORCH_CHECK(dweff.size(0) == K && dweff.size(1) == 2 * C && dbeff.is_contiguous() && dbeff.numel() == 2 * C && C % 4 == 0 && (2 * C) % 128 == 0, "fold_bwd: shapes (2C a multiple of 128)");
  const c10::cuda::CUDAGuard guard(ws.device());
  at::Tensor dg = at::empty({K}, ws.options()), dlb = at::empty({K}, ws.options()), dws = at::empty_like(ws), dwb = at::empty_like(wb), dbs = at::empty({C}, ws.options());
  FoldBwdJobs J;
  J.g[0] = g.data_ptr<float>(); J.lb[0] = lb.data_ptr<float>(); J.ws[0] = ws.data_ptr<float>(); J.wb[0] = wb.data_ptr<float>(); J.dweff[0] = dweff.data_ptr<float>();
  J.dbeff[0] = dbeff.data_ptr<float>(); J.dg[0] = dg.data_ptr<float>(); J.dlb[0] = dlb.data_ptr<float>(); J.dws[0] = dws.data_ptr<float>(); J.dwb[0] = dwb.data_ptr<float>();
  J.dbs[0] = dbs.data_ptr<float>();
  launch_fold_bwd(J, 1, K, C);
  return {dg, dlb, dws, dwb, dbs};
}

// Many folds in one launch. Each job is the pointer list (as integers) of fold_fwd's operands (g, lb, ws, wb, bs, weff, beff); all jobs share K and C.
void fold_many_fwd(std::vector<std::vector<int64_t>> jobs, int64_t K, int64_t C, int64_t device) {
  TORCH_CHECK(!jobs.empty() && jobs.size() <= (size_t)kMaxFold && C % 4 == 0, "fold_many_fwd: 1..", kMaxFold, " jobs");
  const c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
  FoldFwdJobs J;
  for (size_t i = 0; i < jobs.size(); ++i) {
    TORCH_CHECK(jobs[i].size() == 7, "fold_many_fwd: 7 pointers a job");
    const auto& p = jobs[i];
    J.g[i] = (const float*)p[0]; J.lb[i] = (const float*)p[1]; J.ws[i] = (const float*)p[2]; J.wb[i] = (const float*)p[3]; J.bs[i] = (const float*)p[4];
    J.weff[i] = (float*)p[5]; J.beff[i] = (float*)p[6];
  }
  launch_fold_fwd(J, (int)jobs.size(), (int)K, (int)C);
}
// Each job: (g, lb, ws, wb, dweff, dbeff, dg, dlb, dws, dwb, dbs) pointers.
void fold_many_bwd(std::vector<std::vector<int64_t>> jobs, int64_t K, int64_t C, int64_t device) {
  TORCH_CHECK(!jobs.empty() && jobs.size() <= (size_t)kMaxFold && C % 4 == 0 && (2 * C) % 128 == 0, "fold_many_bwd: 1..", kMaxFold, " jobs, 2C a multiple of 128");
  const c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
  FoldBwdJobs J;
  for (size_t i = 0; i < jobs.size(); ++i) {
    TORCH_CHECK(jobs[i].size() == 11, "fold_many_bwd: 11 pointers a job");
    const auto& p = jobs[i];
    J.g[i] = (const float*)p[0]; J.lb[i] = (const float*)p[1]; J.ws[i] = (const float*)p[2]; J.wb[i] = (const float*)p[3]; J.dweff[i] = (const float*)p[4];
    J.dbeff[i] = (const float*)p[5]; J.dg[i] = (float*)p[6]; J.dlb[i] = (float*)p[7]; J.dws[i] = (float*)p[8]; J.dwb[i] = (float*)p[9]; J.dbs[i] = (float*)p[10];
  }
  launch_fold_bwd(J, (int)jobs.size(), (int)K, (int)C);
}
// Rectangle copies, one launch: each job (src pointer or 0, dst pointer, rows, cols, src row stride, dst row stride) in floats.
void copy_many(std::vector<std::vector<int64_t>> jobs, int64_t device) {
  TORCH_CHECK(!jobs.empty() && jobs.size() <= (size_t)kMaxCopy, "copy_many: 1..", kMaxCopy, " jobs");
  const c10::cuda::CUDAGuard guard((c10::DeviceIndex)device);
  CopyJobs J;
  std::memset(&J, 0, sizeof(J));
  int blk = 0;
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& p = jobs[i];
    TORCH_CHECK(p.size() == 6 && p[3] % 4 == 0 && p[4] % 4 == 0 && p[5] % 4 == 0 && p[1] % 16 == 0 && p[0] % 16 == 0, "copy_many: (src, dst, rows, cols, sld, dld), 16-byte aligned");
    J.j[i] = {(const float*)p[0], (float*)p[1], (int)p[2], (int)p[3], (int)p[4], (int)p[5], blk};
    blk += (int)((p[2] * (p[3] / 4) + kCopyThreads - 1) / kCopyThreads);
  }
  J.n = (int)jobs.size();
  copy_jobs_k<<<blk, kCopyThreads, 0, at::cuda::getCurrentCUDAStream()>>>(J);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// x [R, C], sb [R, 2C] fp32. Returns (y [R, C], stats [R, 2] (mean, rstd)).
std::vector<at::Tensor> ada_fwd(at::Tensor x, at::Tensor s, c10::optional<at::Tensor> beff) {
  check_rows(x, "x"); check_rows(s, "sb");
  const long rows = x.size(0);
  const int c = x.size(1);
  TORCH_CHECK(c % 4 == 0 && c <= 1024 && s.size(0) == x.size(0) && s.size(1) == 2 * c, "C: a multiple of 4, at most 1024; sb [R, 2C]");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor y = at::empty_like(x), st = at::empty({rows, 2}, x.options());
  const float* be = beff.has_value() ? beff->data_ptr<float>() : nullptr;
  TORCH_CHECK(!beff.has_value() || (beff->is_cuda() && beff->scalar_type() == at::kFloat && beff->numel() == 2 * c && beff->data_ptr<float>() != nullptr && reinterpret_cast<uintptr_t>(be) % 16 == 0), "ada_fwd: beff fp32 [2C]");
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_fwd<1>(x, s, be, y, st, rows, c);
  else if (ch <= 2) launch_fwd<2>(x, s, be, y, st, rows, c);
  else if (ch <= 4) launch_fwd<4>(x, s, be, y, st, rows, c);
  else launch_fwd<8>(x, s, be, y, st, rows, c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, st};
}

// x, sb, stats from ada_fwd, dy [R, C]. Returns (dx [R, C], dsb [R, 2C]).
std::vector<at::Tensor> ada_bwd(at::Tensor x, at::Tensor s, at::Tensor st, at::Tensor dy, c10::optional<at::Tensor> beff, c10::optional<at::Tensor> dsb, c10::optional<at::Tensor> res) {
  check_rows(x, "x"); check_rows(s, "s"); check_rows(dy, "dy");
  const long rows = x.size(0);
  const int c = x.size(1);
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor dx = at::empty_like(x), ds = dsb.has_value() ? *dsb : at::empty_like(s);
  TORCH_CHECK(ds.sizes() == s.sizes() && ds.is_contiguous() && ds.is_cuda() && ds.scalar_type() == at::kFloat, "ada_bwd: dsb like sb");
  if (res) check_rows(*res, "res");
  TORCH_CHECK(!res || res->sizes() == x.sizes(), "ada_bwd: res like x");
  const float* rp = res ? res->data_ptr<float>() : nullptr;
  const float* be = beff.has_value() ? beff->data_ptr<float>() : nullptr;
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_bwd<1>(x, s, be, rp, st, dy, dx, ds, rows, c);
  else if (ch <= 2) launch_bwd<2>(x, s, be, rp, st, dy, dx, ds, rows, c);
  else if (ch <= 4) launch_bwd<4>(x, s, be, rp, st, dy, dx, ds, rows, c);
  else launch_bwd<8>(x, s, be, rp, st, dy, dx, ds, rows, c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, ds};
}

// dy [R, N] fp32 contiguous, N % 4 == 0 -> [N]; out [N] and part [nchunks, N] may be given (allocated by the caller, e.g. on another stream)
at::Tensor colsum(at::Tensor dy, int chunk, c10::optional<at::Tensor> out_, c10::optional<at::Tensor> part_, bool side) {
  check_rows(dy, "dy");
  const long rows = dy.size(0);
  const int n = dy.size(1);
  TORCH_CHECK(n % 4 == 0 && (n + 127) / 128 <= kMaxTiles, "N: a multiple of 4");
  const c10::cuda::CUDAGuard guard(dy.device());
  const int nchunks = (int)std::max<long>(1, (rows + chunk - 1) / chunk);
  at::Tensor out = out_ ? *out_ : at::empty({n}, dy.options()), part = part_ ? *part_ : at::empty({nchunks, n}, dy.options());
  TORCH_CHECK(out.numel() == n && part.numel() >= (long)nchunks * n, "colsum: out [N], part [nchunks, N]");
  const dim3 grid((n / 4 + 31) / 32, nchunks), block(32, 8);
  colsum_k<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(dy.data_ptr<float>(), part.data_ptr<float>(), out.data_ptr<float>(), rows, n, chunk, nchunks, side ? kMaxTiles : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Optimiser tail: global gradient norm (deterministic two-stage sum), clip coefficient, AdamW step and the EMA update in ONE pass over the parameters.
// fp32 contiguous tensors; the pointers travel as kernel arguments (<= kMaxT tensors a launch), so the launches are graph-capture safe.
constexpr int kMaxT = 40, kChunk = 4096, kThreads = 256;
struct Multi {
  float* p[kMaxT];
  float* g[kMaxT];
  float* m[kMaxT];
  float* v[kMaxT];
  float* e[kMaxT];
  long n[kMaxT];
  int blk0[kMaxT + 1];
  int nt;
};

__device__ __forceinline__ int find_tensor(const Multi& M, int b) {
  int t = 0;
  while (t + 1 < M.nt && b >= M.blk0[t + 1]) ++t;
  return t;
}

__global__ void __launch_bounds__(kThreads) sumsq_k(Multi M, float* __restrict__ part, int base) {
  const int b = blockIdx.x, t = find_tensor(M, b);
  const long lo = (long)(b - M.blk0[t]) * kChunk, hi = min(lo + (long)kChunk, M.n[t]);
  const float* g = M.g[t];
  float s = 0.f;
  for (long i = lo + threadIdx.x; i < hi; i += kThreads) s += g[i] * g[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float w[kThreads / 32];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float r = 0.f;
    for (int i = 0; i < kThreads / 32; ++i) r += w[i];
    part[base + b] = r;
  }
}

// one block: norm = sqrt(sum part), coef = min(1, clip / (norm + 1e-6)); out[0] = norm, out[1] = coef
__global__ void fin_k(const float* __restrict__ part, int n, float clip, float* __restrict__ out) {
  double s = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += (double)part[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ double w[32];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    double r = 0.0;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) r += w[i];
    const float norm = (float)sqrt(r);
    out[0] = norm;
    out[1] = fminf(1.f, clip / (norm + 1e-6f));
  }
}

__global__ void __launch_bounds__(kThreads) upd_k(Multi M, const float* __restrict__ nc, const float* __restrict__ lr, const float* __restrict__ step,
                                                  const float* __restrict__ emaw, float b1, float b2, float eps, float wd) {
  const int b = blockIdx.x, t = find_tensor(M, b);
  const long lo = (long)(b - M.blk0[t]) * kChunk, hi = min(lo + (long)kChunk, M.n[t]);
  const float coef = nc[1], lrv = *lr, s = *step, w = *emaw;
  const float bc1 = 1.f - powf(b1, s), bc2s = sqrtf(1.f - powf(b2, s));
  const float step_size = lrv / bc1, decay = 1.f - lrv * wd;
  float *p = M.p[t], *m = M.m[t], *v = M.v[t], *e = M.e[t];
  const float* g = M.g[t];
  for (long i = lo + threadIdx.x; i < hi; i += kThreads) {
    const float gr = g[i] * coef;
    float mm = m[i], vv = v[i], pp = p[i] * decay;
    mm += (gr - mm) * (1.f - b1);
    vv = b2 * vv + (1.f - b2) * gr * gr;
    pp -= step_size * mm / (sqrtf(vv) / bc2s + eps);
    m[i] = mm;
    v[i] = vv;
    p[i] = pp;
    e[i] += w * (pp - e[i]);
  }
}

// Returns [norm, coef]. step: the (already incremented) step counter of the first parameter, lr / emaw: 0-d fp32 CUDA tensors.
at::Tensor opt_tail(std::vector<at::Tensor> params, std::vector<at::Tensor> grads, std::vector<at::Tensor> ms, std::vector<at::Tensor> vs, std::vector<at::Tensor> emas,
                    at::Tensor step, at::Tensor lr, at::Tensor emaw, double clip, double b1, double b2, double eps, double wd) {
  const size_t T = params.size();
  TORCH_CHECK(grads.size() == T && ms.size() == T && vs.size() == T && emas.size() == T, "opt_tail: list lengths");
  const c10::cuda::CUDAGuard guard(params[0].device());
  auto stream = at::cuda::getCurrentCUDAStream();
  std::vector<Multi> launches;
  std::vector<int> bases;
  int total = 0;
  Multi cur;
  cur.nt = 0;
  cur.blk0[0] = 0;
  auto flush = [&]() {
    if (cur.nt == 0) return;
    launches.push_back(cur);
    bases.push_back(total);
    total += cur.blk0[cur.nt];
    cur.nt = 0;
    cur.blk0[0] = 0;
  };
  for (size_t i = 0; i < T; ++i) {
    for (const at::Tensor* x : {&params[i], &grads[i], &ms[i], &vs[i], &emas[i]})
      TORCH_CHECK(x->is_cuda() && x->scalar_type() == at::kFloat && x->is_contiguous() && x->numel() == params[i].numel(), "opt_tail: fp32 contiguous tensors of one shape");
    if (params[i].numel() == 0) continue;
    if (cur.nt == kMaxT) flush();
    const int k = cur.nt++;
    cur.p[k] = params[i].data_ptr<float>();
    cur.g[k] = grads[i].data_ptr<float>();
    cur.m[k] = ms[i].data_ptr<float>();
    cur.v[k] = vs[i].data_ptr<float>();
    cur.e[k] = emas[i].data_ptr<float>();
    cur.n[k] = params[i].numel();
    cur.blk0[k + 1] = cur.blk0[k] + (int)((cur.n[k] + kChunk - 1) / kChunk);
  }
  flush();
  at::Tensor part = at::empty({total}, params[0].options()), out = at::empty({2}, params[0].options());
  for (size_t l = 0; l < launches.size(); ++l)
    sumsq_k<<<launches[l].blk0[launches[l].nt], kThreads, 0, stream>>>(launches[l], part.data_ptr<float>(), bases[l]);
  fin_k<<<1, 1024, 0, stream>>>(part.data_ptr<float>(), total, (float)clip, out.data_ptr<float>());
  for (size_t l = 0; l < launches.size(); ++l)
    upd_k<<<launches[l].blk0[launches[l].nt], kThreads, 0, stream>>>(launches[l], out.data_ptr<float>(), lr.data_ptr<float>(), step.data_ptr<float>(), emaw.data_ptr<float>(), (float)b1,
                                                                    (float)b2, (float)eps, (float)wd);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Training self / cross attention, forward + backward, fp32 on the CUDA cores: one CTA per (batch, head), the whole [Lq x Lk] logit tile in shared memory
// (Lq, Lk in {32, 128}, head dim 32). Logits = scale * q.k + bias (strided, optional), keys masked by a [B, Lk] mask (a masked logit is the lowest float; a row
// without a valid key is uniform, and masked positions pass no gradient: the semantics of ``model.attention``). The forward saves the row log-sum-exp; the
// backward recomputes the probabilities, returns dq, dk, dv and the bias gradient (written with the bias' own strides).
struct AttnTArgs {
  const float *q, *k, *v, *bias, *mask, *o, *lse, *dout;
  float *oout, *lseout, *dq, *dk, *dv, *dbias;
  // gated attention (the gate is a [B, T, H, 32] view like q): forward writes gout = o * sigmoid(gate); backward writes dgate and dq, dk, dv with their own strides (null gate: plain)
  const float* gate;
  float *gout, *dgate;
  long gb, gt, gh, dqb, dqt, dqh, dkb, dkt, dkh, dvb, dvt, dvh, dgb, dgt, dgh;
  long qb, qt, qh, kb, kt, kh, vb, vt, vh, bb, bh, bi, bj;
  int H;
  float scale;
};
constexpr int kAP = 33;  // padded smem row of a head-dim-32 tile

template <int M, int N, int K, int TY, int TX, class FA, class FB, class FE>
__device__ __forceinline__ void mm_tile(int tid, FA a, FB b, FE epi) {
  constexpr int R = M / TY, C = N / TX;
  const int tx = tid % TX, ty = tid / TX;
  float acc[R][C];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < C; ++c) acc[r][c] = 0.f;
#pragma unroll 4
  for (int k = 0; k < K; ++k) {
    float fa[R], fb[C];
#pragma unroll
    for (int r = 0; r < R; ++r) fa[r] = a(ty + TY * r, k);
#pragma unroll
    for (int c = 0; c < C; ++c) fb[c] = b(k, tx + TX * c);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < C; ++c) acc[r][c] = fmaf(fa[r], fb[c], acc[r][c]);
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < C; ++c) epi(ty + TY * r, tx + TX * c, acc[r][c]);
}

template <int T>
__device__ __forceinline__ void load_tile(float* s, const float* g, long strideT, int tid, int nt) {
  for (int idx = tid; idx < T * 8; idx += nt) {
    const int row = idx >> 3, c4 = idx & 7;
    const float4 x = reinterpret_cast<const float4*>(g + (long)row * strideT)[c4];
    float* d = s + row * kAP + c4 * 4;
    d[0] = x.x; d[1] = x.y; d[2] = x.z; d[3] = x.w;
  }
}

template <int LQ, int LK, bool HB, int NT>
__global__ void __launch_bounds__(NT) attn_t_fwd_k(AttnTArgs a) {
  extern __shared__ float sm[];
  float *sQ = sm, *sKV = sQ + LQ * kAP, *sP = sKV + LK * kAP;
  constexpr int LP = LK + 1;
  const int bh = blockIdx.x, b = bh / a.H, h = bh % a.H, tid = threadIdx.x;
  load_tile<LQ>(sQ, a.q + b * a.qb + h * a.qh, a.qt, tid, NT);
  load_tile<LK>(sKV, a.k + b * a.kb + h * a.kh, a.kt, tid, NT);
  __syncthreads();
  const float* mk = a.mask + (long)b * LK;
  mm_tile<LQ, LK, 32, NT / 16, 16>(
      tid, [&](int i, int k) { return sQ[i * kAP + k]; }, [&](int k, int j) { return sKV[j * kAP + k]; },
      [&](int i, int j, float acc) {
        float s = acc * a.scale;
        if (HB) s += a.bias[b * a.bb + h * a.bh + i * a.bi + j * a.bj];
        sP[i * LP + j] = mk[j] > 0.f ? s : -FLT_MAX;
      });
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  for (int i = warp; i < LQ; i += NT / 32) {
    float v[LK / 32];
    float m = -FLT_MAX;
#pragma unroll
    for (int t = 0; t < LK / 32; ++t) {
      v[t] = sP[i * LP + lane + 32 * t];
      m = fmaxf(m, v[t]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < LK / 32; ++t) {
      v[t] = expf(v[t] - m);
      sum += v[t];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.f / sum;
#pragma unroll
    for (int t = 0; t < LK / 32; ++t) sP[i * LP + lane + 32 * t] = v[t] * inv;
    // a row without a valid key (all logits the lowest float): the sentinel makes the backward use the uniform row
    if (lane == 0) a.lseout[bh * LQ + i] = (m == -FLT_MAX) ? 3.0e38f : m + logf(sum);
  }
  __syncthreads();
  load_tile<LK>(sKV, a.v + b * a.vb + h * a.vh, a.vt, tid, NT);
  if (a.gate) load_tile<LQ>(sQ, a.gate + b * a.gb + h * a.gh, a.gt, tid, NT);  // q is dead after the logits: its tile holds the gate
  __syncthreads();
  mm_tile<LQ, 32, LK, NT / 8, 8>(
      tid, [&](int i, int k) { return sP[i * LP + k]; }, [&](int k, int d) { return sKV[k * kAP + d]; },
      [&](int i, int d, float acc) {
        const long oi = ((long)(b * LQ + i) * a.H + h) * 32 + d;
        a.oout[oi] = acc;
        if (a.gate) a.gout[oi] = acc * sigm(sQ[i * kAP + d]);
      });
}

template <int LQ, int LK, bool HB, int NT>
__global__ void __launch_bounds__(NT) attn_t_bwd_k(AttnTArgs a) {
  extern __shared__ float sm[];
  // Two tile slots (sA [LQ * kAP], sB [LK * kAP]) + sP [LQ * (LK + 1)] + sD/sL [2 * LQ]: 100,864 B <= 99 KiB for (128, 128) on sm_86.
  float *sA = sm, *sB = sA + LQ * kAP, *sP = sB + LK * kAP;
  float *sD = sP + LQ * (LK + 1), *sL = sD + LQ;
  constexpr int LP = LK + 1;
  const int bh = blockIdx.x, b = bh / a.H, h = bh % a.H, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  // Phase 1: P = exp(Q @ K^T * scale + bias - lse)
  load_tile<LQ>(sA, a.q + b * a.qb + h * a.qh, a.qt, tid, NT);
  load_tile<LK>(sB, a.k + b * a.kb + h * a.kh, a.kt, tid, NT);
  if (tid < LQ) sL[tid] = a.lse[bh * LQ + tid];
  __syncthreads();
  const float* mk = a.mask + (long)b * LK;
  mm_tile<LQ, LK, 32, NT / 16, 16>(
      tid, [&](int i, int k) { return sA[i * kAP + k]; }, [&](int k, int j) { return sB[j * kAP + k]; },
      [&](int i, int j, float acc) {
        const float l = sL[i];
        float p;
        if (l > 1.0e38f) {
          p = 1.f / LK;  // no valid key in the row: uniform
        } else if (mk[j] > 0.f) {
          float s = acc * a.scale;
          if (HB) s += a.bias[b * a.bb + h * a.bh + i * a.bi + j * a.bj];
          p = expf(s - l);
        } else {
          p = 0.f;
        }
        sP[i * LP + j] = p;
      });
  __syncthreads();
  // Phase 2: stage dO (gated) in sA, V in sB, compute D and dgate, then dV and dS
  const long ob = (long)b * LQ * a.H * 32 + h * 32;
  for (int i = warp; i < LQ; i += NT / 32) {
    float dO = a.dout[ob + (long)i * a.H * 32 + lane];
    const float ov = a.o[ob + (long)i * a.H * 32 + lane];
    if (a.gate) {  // gated output: dO = dout * sigmoid(g); dgate = dO * o * (1 - sigmoid(g))
      const float sg = sigm(a.gate[b * a.gb + i * a.gt + h * a.gh + lane]);
      dO *= sg;
      a.dgate[b * a.dgb + i * a.dgt + h * a.dgh + lane] = dO * ov * (1.f - sg);
    }
    sA[i * kAP + lane] = dO;
    float x = dO * ov;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if (lane == 0) sD[i] = x;
  }
  load_tile<LK>(sB, a.v + b * a.vb + h * a.vh, a.vt, tid, NT);
  __syncthreads();
  mm_tile<LK, 32, LQ, NT / 8, 8>(
      tid, [&](int j, int i) { return sP[i * LP + j]; }, [&](int i, int d) { return sA[i * kAP + d]; },
      [&](int j, int d, float acc) { a.dv[b * a.dvb + j * a.dvt + h * a.dvh + d] = acc; });
  __syncthreads();
  mm_tile<LQ, LK, 32, NT / 16, 16>(
      tid, [&](int i, int k) { return sA[i * kAP + k]; }, [&](int k, int j) { return sB[j * kAP + k]; },
      [&](int i, int j, float acc) {
        const float ds = mk[j] > 0.f ? sP[i * LP + j] * (acc - sD[i]) : 0.f;
        sP[i * LP + j] = ds;
        if (HB) a.dbias[b * a.bb + h * a.bh + i * a.bi + j * a.bj] = ds;
      });
  __syncthreads();
  // Phase 3: reload Q into sA and K into sB (L1/L2 hot), compute dK and dQ
  load_tile<LQ>(sA, a.q + b * a.qb + h * a.qh, a.qt, tid, NT);
  load_tile<LK>(sB, a.k + b * a.kb + h * a.kh, a.kt, tid, NT);
  __syncthreads();
  mm_tile<LK, 32, LQ, NT / 8, 8>(
      tid, [&](int j, int i) { return sP[i * LP + j]; }, [&](int i, int d) { return sA[i * kAP + d]; },
      [&](int j, int d, float acc) { a.dk[b * a.dkb + j * a.dkt + h * a.dkh + d] = acc * a.scale; });
  mm_tile<LQ, 32, LK, NT / 8, 8>(
      tid, [&](int i, int j) { return sP[i * LP + j]; }, [&](int j, int d) { return sB[j * kAP + d]; },
      [&](int i, int d, float acc) { a.dq[b * a.dqb + i * a.dqt + h * a.dqh + d] = acc * a.scale; });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// The same backward on the tensor cores: every GEMM is ``mma.sync.m16n8k8`` TF32 with the 3xTF32 split (x = hi + lo, hi = tf32(x), lo = tf32(x - hi); the
// products lo*hi + hi*lo + hi*hi accumulate in fp32), which keeps the fp32 accuracy of the CUDA-core kernel (the dropped lo*lo term is ~2^-22 relative). The
// head-dim tiles (q, k, v, dO) are split once on the way into shared memory, as (hi, lo) pairs (one 8-byte read per fragment element); the probability tile
// is fp32 and split when read. Rows are padded (36 pairs / LK + 8 floats) so that the fragment reads are free of bank conflicts.
constexpr int kTS = 36;

__device__ __forceinline__ uint2 split_tf32(float x) {
  uint2 r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r.x) : "f"(x));
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r.y) : "f"(x - __uint_as_float(r.x)));
  return r;
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// C[M x N] = A[M x K] B[K x N]; accessors a(i, k), b(k, j) return the (hi, lo) pair, epi(i, j, v0, v1) gets the two adjacent columns j, j + 1 of a row.
// One warp computes NG adjacent n-tiles of one 16-row block.
template <int M, int N, int K, int NW, class FA, class FB, class FE>
__device__ __forceinline__ void mma_tile(int warp, int lane, FA a, FB b, FE epi) {
  constexpr int MT = M / 16, NTL = N / 8;
  constexpr int PER = MT * NTL / NW;
  constexpr int NG = PER < 1 ? 1 : PER;
  static_assert(NTL % NG == 0, "n-tile groups");
  constexpr int NGRP = MT * NTL / NG;
  const int g = lane >> 2, t = lane & 3;
  for (int grp = warp; grp < NGRP; grp += NW) {
    const int mb = grp / (NTL / NG), nb0 = (grp % (NTL / NG)) * NG;
    float acc[NG][4];
#pragma unroll
    for (int n = 0; n < NG; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll 4
    for (int k0 = 0; k0 < K; k0 += 8) {
      const uint2 a0 = a(mb * 16 + g, k0 + t), a1 = a(mb * 16 + g + 8, k0 + t), a2 = a(mb * 16 + g, k0 + t + 4), a3 = a(mb * 16 + g + 8, k0 + t + 4);
      const uint32_t ah[4] = {a0.x, a1.x, a2.x, a3.x}, al[4] = {a0.y, a1.y, a2.y, a3.y};
#pragma unroll
      for (int n = 0; n < NG; ++n) {
        const uint2 b0 = b(k0 + t, (nb0 + n) * 8 + g), b1 = b(k0 + t + 4, (nb0 + n) * 8 + g);
        const uint32_t bh[2] = {b0.x, b1.x}, bl[2] = {b0.y, b1.y};
        mma_tf32(acc[n], al, bh);
        mma_tf32(acc[n], ah, bl);
        mma_tf32(acc[n], ah, bh);
      }
    }
#pragma unroll
    for (int n = 0; n < NG; ++n) {
      const int r = mb * 16 + g, c = (nb0 + n) * 8 + 2 * t;
      epi(r, c, acc[n][0], acc[n][1]);
      epi(r + 8, c, acc[n][2], acc[n][3]);
    }
  }
}

template <int T>
__device__ __forceinline__ void load_split(uint2* s, const float* g, long strideT, int tid, int nt) {
  for (int idx = tid; idx < T * 8; idx += nt) {
    const int row = idx >> 3, c4 = idx & 7;
    const float4 x = reinterpret_cast<const float4*>(g + (long)row * strideT)[c4];
    uint2* d = s + row * kTS + c4 * 4;
    d[0] = split_tf32(x.x); d[1] = split_tf32(x.y); d[2] = split_tf32(x.z); d[3] = split_tf32(x.w);
  }
}

template <int LQ, int LK, bool HB, int NT>
__global__ void __launch_bounds__(NT) attn_tc_bwd_k(AttnTArgs a) {
  extern __shared__ __align__(16) unsigned char smraw[];
  constexpr int LP = LK + 8, NW = NT / 32;
  uint2 *sQ = reinterpret_cast<uint2*>(smraw), *sK = sQ + LQ * kTS, *sV = sK + LK * kTS, *sO = sV + LK * kTS;
  float *sP = reinterpret_cast<float*>(sO + LQ * kTS), *sD = sP + LQ * LP, *sL = sD + LQ;
  const int bh = blockIdx.x, b = bh / a.H, h = bh % a.H, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  load_split<LQ>(sQ, a.q + b * a.qb + h * a.qh, a.qt, tid, NT);
  load_split<LK>(sK, a.k + b * a.kb + h * a.kh, a.kt, tid, NT);
  load_split<LK>(sV, a.v + b * a.vb + h * a.vh, a.vt, tid, NT);
  {  // dO (times the gate's sigmoid for a gated output), D = rowsum(dO * o), the gate gradient: one warp per row, lane = head-dim index
    const long ob = (long)b * LQ * a.H * 32 + h * 32;
    for (int i = warp; i < LQ; i += NW) {
      float dO = a.dout[ob + (long)i * a.H * 32 + lane];
      const float ov = a.o[ob + (long)i * a.H * 32 + lane];
      if (a.gate) {  // dO = dout * sigmoid(g); dgate = dO * o * (1 - sigmoid(g))
        const float sg = sigm(a.gate[b * a.gb + i * a.gt + h * a.gh + lane]);
        dO *= sg;
        a.dgate[b * a.dgb + i * a.dgt + h * a.dgh + lane] = dO * ov * (1.f - sg);
      }
      sO[i * kTS + lane] = split_tf32(dO);
      float x = dO * ov;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
      if (lane == 0) {
        sD[i] = x;
        sL[i] = a.lse[bh * LQ + i];
      }
    }
  }
  __syncthreads();
  const float* mk = a.mask + (long)b * LK;
  const long bbase = (long)b * a.bb + (long)h * a.bh;
  const bool bpair = a.bj == 1;
  // logits -> probabilities (recomputed from the row log-sum-exp)
  mma_tile<LQ, LK, 32, NW>(
      warp, lane, [&](int i, int k) { return sQ[i * kTS + k]; }, [&](int k, int j) { return sK[j * kTS + k]; },
      [&](int i, int j, float v0, float v1) {
        const float l = sL[i];
        const float2 m = *reinterpret_cast<const float2*>(mk + j);
        float s0 = v0 * a.scale, s1 = v1 * a.scale;
        if (HB) {
          if (bpair) {
            const float2 bz = *reinterpret_cast<const float2*>(a.bias + bbase + (long)i * a.bi + j);
            s0 += bz.x; s1 += bz.y;
          } else {
            s0 += a.bias[bbase + (long)i * a.bi + (long)j * a.bj];
            s1 += a.bias[bbase + (long)i * a.bi + (long)(j + 1) * a.bj];
          }
        }
        float2 p;
        if (l > 1.0e38f) {  // no valid key in the row: uniform
          p = make_float2(1.f / LK, 1.f / LK);
        } else {
          p.x = m.x > 0.f ? expf(s0 - l) : 0.f;
          p.y = m.y > 0.f ? expf(s1 - l) : 0.f;
        }
        *reinterpret_cast<float2*>(sP + i * LP + j) = p;
      });
  __syncthreads();
  mma_tile<LK, 32, LQ, NW>(
      warp, lane, [&](int j, int i) { return split_tf32(sP[i * LP + j]); }, [&](int i, int d) { return sO[i * kTS + d]; },
      [&](int j, int d, float v0, float v1) { *reinterpret_cast<float2*>(a.dv + b * a.dvb + j * a.dvt + h * a.dvh + d) = make_float2(v0, v1); });
  __syncthreads();
  mma_tile<LQ, LK, 32, NW>(
      warp, lane, [&](int i, int k) { return sO[i * kTS + k]; }, [&](int k, int j) { return sV[j * kTS + k]; },
      [&](int i, int j, float v0, float v1) {
        const float2 m = *reinterpret_cast<const float2*>(mk + j);
        float2 p = *reinterpret_cast<const float2*>(sP + i * LP + j);
        const float d = sD[i];
        p.x = m.x > 0.f ? p.x * (v0 - d) : 0.f;
        p.y = m.y > 0.f ? p.y * (v1 - d) : 0.f;
        *reinterpret_cast<float2*>(sP + i * LP + j) = p;
        if (HB) {
          if (bpair) {
            *reinterpret_cast<float2*>(a.dbias + bbase + (long)i * a.bi + j) = p;
          } else {
            a.dbias[bbase + (long)i * a.bi + (long)j * a.bj] = p.x;
            a.dbias[bbase + (long)i * a.bi + (long)(j + 1) * a.bj] = p.y;
          }
        }
      });
  __syncthreads();
  mma_tile<LK, 32, LQ, NW>(
      warp, lane, [&](int j, int i) { return split_tf32(sP[i * LP + j]); }, [&](int i, int d) { return sQ[i * kTS + d]; },
      [&](int j, int d, float v0, float v1) { *reinterpret_cast<float2*>(a.dk + b * a.dkb + j * a.dkt + h * a.dkh + d) = make_float2(v0 * a.scale, v1 * a.scale); });
  mma_tile<LQ, 32, LK, NW>(
      warp, lane, [&](int i, int j) { return split_tf32(sP[i * LP + j]); }, [&](int j, int d) { return sK[j * kTS + d]; },
      [&](int i, int d, float v0, float v1) { *reinterpret_cast<float2*>(a.dq + b * a.dqb + i * a.dqt + h * a.dqh + d) = make_float2(v0 * a.scale, v1 * a.scale); });
}

// Forward on the tensor cores (3xTF32, see above): logits -> row softmax in shared memory (as the CUDA-core kernel) -> P V.
template <int LQ, int LK, bool HB, int NT>
__global__ void __launch_bounds__(NT) attn_tc_fwd_k(AttnTArgs a) {
  extern __shared__ __align__(16) unsigned char smraw[];
  constexpr int LP = LK + 8, NW = NT / 32;
  uint2 *sQ = reinterpret_cast<uint2*>(smraw), *sK = sQ + LQ * kTS, *sV = sK + LK * kTS;
  float* sP = reinterpret_cast<float*>(sV + LK * kTS);
  const int bh = blockIdx.x, b = bh / a.H, h = bh % a.H, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  load_split<LQ>(sQ, a.q + b * a.qb + h * a.qh, a.qt, tid, NT);
  load_split<LK>(sK, a.k + b * a.kb + h * a.kh, a.kt, tid, NT);
  load_split<LK>(sV, a.v + b * a.vb + h * a.vh, a.vt, tid, NT);
  __syncthreads();
  const float* mk = a.mask + (long)b * LK;
  const long bbase = (long)b * a.bb + (long)h * a.bh;
  const bool bpair = a.bj == 1;
  mma_tile<LQ, LK, 32, NW>(
      warp, lane, [&](int i, int k) { return sQ[i * kTS + k]; }, [&](int k, int j) { return sK[j * kTS + k]; },
      [&](int i, int j, float v0, float v1) {
        const float2 m = *reinterpret_cast<const float2*>(mk + j);
        float s0 = v0 * a.scale, s1 = v1 * a.scale;
        if (HB) {
          if (bpair) {
            const float2 bz = *reinterpret_cast<const float2*>(a.bias + bbase + (long)i * a.bi + j);
            s0 += bz.x; s1 += bz.y;
          } else {
            s0 += a.bias[bbase + (long)i * a.bi + (long)j * a.bj];
            s1 += a.bias[bbase + (long)i * a.bi + (long)(j + 1) * a.bj];
          }
        }
        *reinterpret_cast<float2*>(sP + i * LP + j) = make_float2(m.x > 0.f ? s0 : -FLT_MAX, m.y > 0.f ? s1 : -FLT_MAX);
      });
  __syncthreads();
  for (int i = warp; i < LQ; i += NW) {
    float v[LK / 32];
    float m = -FLT_MAX;
#pragma unroll
    for (int t = 0; t < LK / 32; ++t) {
      v[t] = sP[i * LP + lane + 32 * t];
      m = fmaxf(m, v[t]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < LK / 32; ++t) {
      v[t] = expf(v[t] - m);
      sum += v[t];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.f / sum;
#pragma unroll
    for (int t = 0; t < LK / 32; ++t) sP[i * LP + lane + 32 * t] = v[t] * inv;
    if (lane == 0) a.lseout[bh * LQ + i] = (m == -FLT_MAX) ? 3.0e38f : m + logf(sum);
  }
  __syncthreads();
  mma_tile<LQ, 32, LK, NW>(
      warp, lane, [&](int i, int j) { return split_tf32(sP[i * LP + j]); }, [&](int j, int d) { return sV[j * kTS + d]; },
      [&](int i, int d, float v0, float v1) {
        const long oi = ((long)(b * LQ + i) * a.H + h) * 32 + d;
        *reinterpret_cast<float2*>(a.oout + oi) = make_float2(v0, v1);
        if (a.gate) {
          const float2 gt = *reinterpret_cast<const float2*>(a.gate + b * a.gb + i * a.gt + h * a.gh + d);
          *reinterpret_cast<float2*>(a.gout + oi) = make_float2(v0 * sigm(gt.x), v1 * sigm(gt.y));
        }
      });
}

static void attn_check(const at::Tensor& x, const char* n, int T) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 4 && x.size(1) == T && x.size(3) == 32 && x.stride(3) == 1, "attn: ", n, " fp32 [B, T, H, 32], unit last stride");
}
static AttnTArgs attn_args(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const c10::optional<at::Tensor>& bias, const at::Tensor& mask, double scale) {
  AttnTArgs a;
  std::memset(&a, 0, sizeof(a));
  a.q = q.data_ptr<float>(); a.k = k.data_ptr<float>(); a.v = v.data_ptr<float>();
  a.qb = q.stride(0); a.qt = q.stride(1); a.qh = q.stride(2);
  a.kb = k.stride(0); a.kt = k.stride(1); a.kh = k.stride(2);
  a.vb = v.stride(0); a.vt = v.stride(1); a.vh = v.stride(2);
  TORCH_CHECK(q.stride(1) % 4 == 0 && k.stride(1) % 4 == 0 && v.stride(1) % 4 == 0 && q.stride(2) % 4 == 0 && k.stride(2) % 4 == 0 && v.stride(2) % 4 == 0 &&
              q.stride(0) % 4 == 0 && k.stride(0) % 4 == 0 && v.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0, "attn: 16-byte aligned rows");
  a.H = q.size(2);
  a.scale = (float)scale;
  TORCH_CHECK(mask.is_cuda() && mask.scalar_type() == at::kFloat && mask.is_contiguous() && mask.size(0) == q.size(0) && mask.size(1) == k.size(1), "attn: mask fp32 [B, Lk]");
  a.mask = mask.data_ptr<float>();
  if (bias.has_value()) {
    const at::Tensor& bt = *bias;
    TORCH_CHECK(bt.is_cuda() && bt.scalar_type() == at::kFloat && bt.dim() == 4 && bt.size(0) == q.size(0) && bt.size(1) == q.size(2) && bt.size(2) == q.size(1) && bt.size(3) == k.size(1), "attn: bias fp32 [B, H, Lq, Lk]");
    a.bias = bt.data_ptr<float>();
    a.bb = bt.stride(0); a.bh = bt.stride(1); a.bi = bt.stride(2); a.bj = bt.stride(3);
  }
  return a;
}

static int train_device_smem_optin() {
  static int cache[16] = {};
  int dev = 0;
  AT_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
  int lim = 0;
  AT_CUDA_CHECK(cudaDeviceGetAttribute(&lim, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (dev >= 0 && dev < 16) cache[dev] = lim;
  return lim;
}

#define ATTN_DISPATCH(LQV, LKV, HBV, NTV, KERNEL, SMEM, ARGS)                                                                                  \
  if (lq == LQV && lk == LKV && hb == HBV) {                                                                                               \
    const size_t smem = (SMEM);                                                                                                            \
    if (smem > 48 * 1024) AT_CUDA_CHECK(cudaFuncSetAttribute(KERNEL<LQV, LKV, HBV, NTV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); \
    KERNEL<LQV, LKV, HBV, NTV><<<q.size(0) * q.size(2), NTV, smem, at::cuda::getCurrentCUDAStream()>>>(ARGS);                                  \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                                                        \
    return;                                                                                                                                \
  }

#define ATTN_DISPATCH_TC(LQV, LKV, HBV, NTV, KERNEL, SMEM, ARGS)                                                                               \
  if (lq == LQV && lk == LKV && hb == HBV && (int)(SMEM) <= max_smem) {                                                                     \
    const size_t smem = (SMEM);                                                                                                            \
    if (smem > 48 * 1024) AT_CUDA_CHECK(cudaFuncSetAttribute(KERNEL<LQV, LKV, HBV, NTV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); \
    KERNEL<LQV, LKV, HBV, NTV><<<q.size(0) * q.size(2), NTV, smem, at::cuda::getCurrentCUDAStream()>>>(ARGS);                                  \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                                                        \
    return;                                                                                                                                \
  }

static void attn_fwd_launch(int lq, int lk, bool hb, const at::Tensor& q, const AttnTArgs& a, bool tc) {
  const size_t f = sizeof(float);
#define TFSM(LQV, LKV) ((size_t)((LQV) + 2 * (LKV)) * kTS * 8 + (size_t)(LQV) * ((LKV) + 8) * 4)
  if (tc) {
    const int max_smem = train_device_smem_optin();
    ATTN_DISPATCH_TC(128, 128, true, 512, attn_tc_fwd_k, TFSM(128, 128), a)
    ATTN_DISPATCH_TC(32, 32, true, 256, attn_tc_fwd_k, TFSM(32, 32), a)
    ATTN_DISPATCH_TC(128, 32, false, 512, attn_tc_fwd_k, TFSM(128, 32), a)
  }
#define FSM(LQV, LKV) ((size_t)(((LQV) + (LKV)) * kAP + (LQV) * ((LKV) + 1)) * f)
  ATTN_DISPATCH(128, 128, true, 512, attn_t_fwd_k, FSM(128, 128), a)
  ATTN_DISPATCH(32, 32, true, 256, attn_t_fwd_k, FSM(32, 32), a)
  ATTN_DISPATCH(128, 32, false, 256, attn_t_fwd_k, FSM(128, 32), a)
  TORCH_CHECK(false, "attn: unsupported (Lq, Lk, bias) = (", lq, ", ", lk, ", ", (int)hb, ")");
}
static void attn_bwd_launch(int lq, int lk, bool hb, const at::Tensor& q, const AttnTArgs& a, bool tc) {
  const size_t f = sizeof(float);
#define TSM(LQV, LKV) ((size_t)((2 * (LQV) + 2 * (LKV)) * kTS * 8 + (LQV) * ((LKV) + 8) * 4 + 2 * (LQV) * 4))
  if (tc) {
    const int max_smem = train_device_smem_optin();
    ATTN_DISPATCH_TC(128, 128, true, 512, attn_tc_bwd_k, TSM(128, 128), a)
    ATTN_DISPATCH_TC(32, 32, true, 256, attn_tc_bwd_k, TSM(32, 32), a)
    ATTN_DISPATCH_TC(128, 32, false, 512, attn_tc_bwd_k, TSM(128, 32), a)
  }
#define BSM(LQV, LKV) ((size_t)(((LQV) + (LKV)) * kAP + (LQV) * ((LKV) + 1) + 2 * (LQV)) * f)
  ATTN_DISPATCH(128, 128, true, 512, attn_t_bwd_k, BSM(128, 128), a)
  ATTN_DISPATCH(32, 32, true, 256, attn_t_bwd_k, BSM(32, 32), a)
  ATTN_DISPATCH(128, 32, false, 256, attn_t_bwd_k, BSM(128, 32), a)
  TORCH_CHECK(false, "attn: unsupported (Lq, Lk, bias) = (", lq, ", ", lk, ", ", (int)hb, ")");
}

// q [B, Lq, H, 32], k / v [B, Lk, H, 32] (any strides with a unit last one, rows 16-byte aligned), bias [B, H, Lq, Lk] (any strides) or None, mask [B, Lk] fp32.
// Returns (o [B, Lq, H, 32], lse [B * H, Lq]).
std::vector<at::Tensor> attn_fwd(at::Tensor q, at::Tensor k, at::Tensor v, c10::optional<at::Tensor> bias, at::Tensor mask, double scale, bool tc) {
  attn_check(q, "q", q.size(1)); attn_check(k, "k", k.size(1)); attn_check(v, "v", k.size(1));
  const c10::cuda::CUDAGuard guard(q.device());
  AttnTArgs a = attn_args(q, k, v, bias, mask, scale);
  at::Tensor o = at::empty_like(q, q.options().memory_format(at::MemoryFormat::Contiguous)), lse = at::empty({q.size(0) * q.size(2), q.size(1)}, q.options());
  a.oout = o.data_ptr<float>();
  a.lseout = lse.data_ptr<float>();
  attn_fwd_launch((int)q.size(1), (int)k.size(1), bias.has_value(), q, a, tc);
  return {o, lse};
}

static void set_out_strides(AttnTArgs& a, const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv) {
  a.dqb = dq.stride(0); a.dqt = dq.stride(1); a.dqh = dq.stride(2);
  a.dkb = dk.stride(0); a.dkt = dk.stride(1); a.dkh = dk.stride(2);
  a.dvb = dv.stride(0); a.dvt = dv.stride(1); a.dvh = dv.stride(2);
}

// Returns (dq, dk, dv, dbias [empty when there is no bias]); dbias has the bias' strides.
std::vector<at::Tensor> attn_bwd(at::Tensor q, at::Tensor k, at::Tensor v, c10::optional<at::Tensor> bias, at::Tensor mask, at::Tensor o, at::Tensor lse, at::Tensor dout,
                                 double scale, bool tc) {
  attn_check(q, "q", q.size(1)); attn_check(k, "k", k.size(1)); attn_check(v, "v", k.size(1));
  TORCH_CHECK(o.is_contiguous() && dout.is_contiguous() && lse.is_contiguous() && o.sizes() == q.sizes() && dout.sizes() == q.sizes(), "attn_bwd: o, dout contiguous like q");
  const c10::cuda::CUDAGuard guard(q.device());
  AttnTArgs a = attn_args(q, k, v, bias, mask, scale);
  at::Tensor dq = at::empty(q.sizes(), q.options()), dk = at::empty(k.sizes(), k.options()), dv = at::empty(v.sizes(), v.options()), db;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_non_overlapping_and_dense(), "attn_bwd: a dense bias");
    db = at::empty_strided(bias->sizes(), bias->strides(), bias->options());
    a.dbias = db.data_ptr<float>();
  } else {
    db = at::empty({0}, q.options());
  }
  a.o = o.data_ptr<float>(); a.lse = lse.data_ptr<float>(); a.dout = dout.data_ptr<float>();
  a.dq = dq.data_ptr<float>(); a.dk = dk.data_ptr<float>(); a.dv = dv.data_ptr<float>();
  set_out_strides(a, dq, dk, dv);
  attn_bwd_launch((int)q.size(1), (int)k.size(1), bias.has_value(), q, a, tc);
  return {dq, dk, dv, db};
}

// ---- SwiGLU: y = silu(t[:, :n]) * t[:, n:] of t [R, 2n] and its [R, 2n] gradient, one kernel each (autograd: silu, mul, and for the gradient two muls, silu_backward and a cat)
static __global__ void swiglu_fwd_k(const float* __restrict__ t, float* __restrict__ y, long rows, int n) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (idx >= rows * n4) return;
  const long r = idx / n4;
  const int i = idx - r * n4;
  const float4 a = reinterpret_cast<const float4*>(t + r * 2 * n)[i], b = reinterpret_cast<const float4*>(t + r * 2 * n + n)[i];
  reinterpret_cast<float4*>(y)[idx] = make_float4(a.x * sigm(a.x) * b.x, a.y * sigm(a.y) * b.y, a.z * sigm(a.z) * b.z, a.w * sigm(a.w) * b.w);
}
static __device__ __forceinline__ void swiglu_grad(float a, float b, float dy, float& da, float& db) {
  const float s = sigm(a);
  db = dy * a * s;
  da = dy * b * s * (1.f + a * (1.f - s));
}
static __global__ void swiglu_bwd_k(const float* __restrict__ t, const float* __restrict__ dy, float* __restrict__ dt, long rows, int n) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (idx >= rows * n4) return;
  const long r = idx / n4;
  const int i = idx - r * n4;
  const float4 a = reinterpret_cast<const float4*>(t + r * 2 * n)[i], b = reinterpret_cast<const float4*>(t + r * 2 * n + n)[i];
  const float4 d = reinterpret_cast<const float4*>(dy)[idx];
  float4 da, db;
  swiglu_grad(a.x, b.x, d.x, da.x, db.x); swiglu_grad(a.y, b.y, d.y, da.y, db.y);
  swiglu_grad(a.z, b.z, d.z, da.z, db.z); swiglu_grad(a.w, b.w, d.w, da.w, db.w);
  reinterpret_cast<float4*>(dt + r * 2 * n)[i] = da;
  reinterpret_cast<float4*>(dt + r * 2 * n + n)[i] = db;
}
at::Tensor swiglu_fwd(at::Tensor t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous() && t.dim() == 2 && t.size(1) % 8 == 0, "t: contiguous fp32 [R, 2n], n % 4 == 0");
  const c10::cuda::CUDAGuard guard(t.device());
  const long rows = t.size(0);
  const int n = t.size(1) / 2;
  at::Tensor y = at::empty({rows, n}, t.options());
  const long total = rows * (n / 4);
  swiglu_fwd_k<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(), y.data_ptr<float>(), rows, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
at::Tensor swiglu_bwd(at::Tensor t, at::Tensor dy) {
  TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.is_contiguous() && dy.dim() == 2 && dy.size(0) == t.size(0) && 2 * dy.size(1) == t.size(1), "dy: contiguous fp32 [R, n]");
  const c10::cuda::CUDAGuard guard(t.device());
  const long rows = t.size(0);
  const int n = t.size(1) / 2;
  at::Tensor dt = at::empty_like(t);
  const long total = rows * (n / 4);
  swiglu_bwd_k<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(), dy.data_ptr<float>(), dt.data_ptr<float>(), rows, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dt;
}

// ---- narrow row LayerNorm with affine (the pair-embedding LayerNorms: C = 16 and C = 160 over 262144 rows; torch's kernel runs ~35x off the bandwidth bound at C = 16) ----
// G lanes of a warp serve one row (G = the smallest power of two >= C / 4, at most 32), 32 / G rows per warp at a time, J float4 chunks per lane (J = 2 for 128 < C <= 256).
// Two-pass variance as F.layer_norm (eps 1e-5). Forward saves (mean, rstd) per row; the backward returns dx and the per-block partials of dgamma / dbeta,
// which the column-sum kernel adds in a fixed order (deterministic).
template <int G>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int o = G / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
static __device__ __forceinline__ float4 f4zero() { return make_float4(0.f, 0.f, 0.f, 0.f); }

template <int G, int J>
__global__ void __launch_bounds__(256) ln_fwd_k(const float4* __restrict__ x, const float4* __restrict__ gm, const float4* __restrict__ bt, float4* __restrict__ y,
                                                float2* __restrict__ st, long rows, int c4, float inv_c) {
  constexpr int S = 32 / G;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane & (G - 1), slot = lane / G;
  float4 gg[J], bb[J];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int c = g + G * j;
    gg[j] = c < c4 ? gm[c] : f4zero();
    bb[j] = c < c4 ? bt[c] : f4zero();
  }
  for (long r0 = ((long)blockIdx.x * 8 + warp) * S; r0 < rows; r0 += (long)gridDim.x * 8 * S) {
    const long row = r0 + slot;
    const bool rv = row < rows;
    float4 v[J];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int c = g + G * j;
      v[j] = (rv && c < c4) ? x[row * c4 + c] : f4zero();
      s += v[j].x + v[j].y + v[j].z + v[j].w;
    }
    const float mean = group_sum<G>(s) * inv_c;
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      if (g + G * j < c4) {
        const float a = v[j].x - mean, b = v[j].y - mean, c = v[j].z - mean, d = v[j].w - mean;
        q += a * a + b * b + c * c + d * d;
      }
    }
    const float rstd = rsqrtf(group_sum<G>(q) * inv_c + 1e-5f);
    if (rv) {
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int c = g + G * j;
        if (c < c4)
          y[row * c4 + c] = make_float4((v[j].x - mean) * rstd * gg[j].x + bb[j].x, (v[j].y - mean) * rstd * gg[j].y + bb[j].y,
                                        (v[j].z - mean) * rstd * gg[j].z + bb[j].z, (v[j].w - mean) * rstd * gg[j].w + bb[j].w);
      }
      if (g == 0) st[row] = make_float2(mean, rstd);
    }
  }
}

template <int G, int J>
__global__ void __launch_bounds__(256) ln_bwd_k(const float4* __restrict__ x, const float4* __restrict__ gm, const float2* __restrict__ st, const float4* __restrict__ dy,
                                                float4* __restrict__ dx, float4* __restrict__ part, long rows, int c4, float inv_c) {
  constexpr int S = 32 / G;
  __shared__ float4 red[8][J * G][2];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane & (G - 1), slot = lane / G;
  float4 gg[J], dg[J], db[J];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    gg[j] = (g + G * j) < c4 ? gm[g + G * j] : f4zero();
    dg[j] = f4zero();
    db[j] = f4zero();
  }
  for (long r0 = ((long)blockIdx.x * 8 + warp) * S; r0 < rows; r0 += (long)gridDim.x * 8 * S) {
    const long row = r0 + slot;
    const bool rv = row < rows;
    float4 xv[J], dv[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int c = g + G * j;
      const bool live = rv && c < c4;
      xv[j] = live ? x[row * c4 + c] : f4zero();
      dv[j] = live ? dy[row * c4 + c] : f4zero();
    }
    const float2 sv = rv ? st[row] : make_float2(0.f, 0.f);
    float s1 = 0.f, s2 = 0.f;
    float4 xh[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const bool live = rv && (g + G * j) < c4;
      xh[j] = live ? make_float4((xv[j].x - sv.x) * sv.y, (xv[j].y - sv.x) * sv.y, (xv[j].z - sv.x) * sv.y, (xv[j].w - sv.x) * sv.y) : f4zero();
      const float ax = dv[j].x * gg[j].x, ay = dv[j].y * gg[j].y, az = dv[j].z * gg[j].z, aw = dv[j].w * gg[j].w;
      s1 += ax + ay + az + aw;
      s2 += ax * xh[j].x + ay * xh[j].y + az * xh[j].z + aw * xh[j].w;
      dg[j].x += dv[j].x * xh[j].x; dg[j].y += dv[j].y * xh[j].y; dg[j].z += dv[j].z * xh[j].z; dg[j].w += dv[j].w * xh[j].w;
      db[j].x += dv[j].x; db[j].y += dv[j].y; db[j].z += dv[j].z; db[j].w += dv[j].w;
    }
    s1 = group_sum<G>(s1) * inv_c;
    s2 = group_sum<G>(s2) * inv_c;
    if (rv) {
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int c = g + G * j;
        if (c < c4)
          dx[row * c4 + c] = make_float4(sv.y * (dv[j].x * gg[j].x - s1 - xh[j].x * s2), sv.y * (dv[j].y * gg[j].y - s1 - xh[j].y * s2),
                                          sv.y * (dv[j].z * gg[j].z - s1 - xh[j].z * s2), sv.y * (dv[j].w * gg[j].w - s1 - xh[j].w * s2));
      }
    }
  }
  // sum the row slots of the warp, then the warps, in a fixed order
#pragma unroll
  for (int j = 0; j < J; ++j) {
#pragma unroll
    for (int o = G; o < 32; o <<= 1) {
      dg[j].x += __shfl_xor_sync(0xffffffffu, dg[j].x, o); dg[j].y += __shfl_xor_sync(0xffffffffu, dg[j].y, o);
      dg[j].z += __shfl_xor_sync(0xffffffffu, dg[j].z, o); dg[j].w += __shfl_xor_sync(0xffffffffu, dg[j].w, o);
      db[j].x += __shfl_xor_sync(0xffffffffu, db[j].x, o); db[j].y += __shfl_xor_sync(0xffffffffu, db[j].y, o);
      db[j].z += __shfl_xor_sync(0xffffffffu, db[j].z, o); db[j].w += __shfl_xor_sync(0xffffffffu, db[j].w, o);
    }
    if (slot == 0) { red[warp][g + G * j][0] = dg[j]; red[warp][g + G * j][1] = db[j]; }
  }
  __syncthreads();
  for (int c = threadIdx.x; c < c4; c += 256) {
    float4 a = red[0][c][0], b = red[0][c][1];
    for (int w = 1; w < 8; ++w) {
      const float4 p = red[w][c][0], q = red[w][c][1];
      a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
      b.x += q.x; b.y += q.y; b.z += q.z; b.w += q.w;
    }
    part[(long)blockIdx.x * 2 * c4 + c] = a;
    part[(long)blockIdx.x * 2 * c4 + c4 + c] = b;
  }
}

static void ln_dims(int c4, int& g) {
  g = c4 > 16 ? 32 : c4 > 8 ? 16 : c4 > 4 ? 8 : c4 > 2 ? 4 : c4 > 1 ? 2 : 1;
}
static void ln_check(const at::Tensor& x, const at::Tensor& gm) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 2 && x.size(1) % 4 == 0 && x.size(1) <= 256 && x.data_ptr() != nullptr &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
              "ln: contiguous 16-byte aligned fp32 [R, C], C a multiple of 4, C <= 256");
  TORCH_CHECK(gm.is_cuda() && gm.scalar_type() == at::kFloat && gm.is_contiguous() && gm.numel() == x.size(1) && (reinterpret_cast<uintptr_t>(gm.data_ptr()) & 15) == 0, "ln: affine [C]");
}

#define LN_DISPATCH(KERNEL, GRID, ...)                                                                                                     \
  do {                                                                                                                                     \
    switch (g) {                                                                                                                           \
      case 1: KERNEL<1, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break;                                                                  \
      case 2: KERNEL<2, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break;                                                                  \
      case 4: KERNEL<4, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break;                                                                  \
      case 8: KERNEL<8, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break;                                                                  \
      case 16: KERNEL<16, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break;                                                                \
      default: if (c4 <= 32) KERNEL<32, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); else KERNEL<32, 2><<<GRID, 256, 0, stream>>>(__VA_ARGS__); \
    }                                                                                                                                      \
  } while (0)

std::vector<at::Tensor> ln_fwd(at::Tensor x, at::Tensor gm, at::Tensor bt) {
  ln_check(x, gm);
  TORCH_CHECK(bt.is_cuda() && bt.scalar_type() == at::kFloat && bt.is_contiguous() && bt.numel() == x.size(1) && (reinterpret_cast<uintptr_t>(bt.data_ptr()) & 15) == 0, "ln: bias [C]");
  const c10::cuda::CUDAGuard guard(x.device());
  const long rows = x.size(0);
  const int c4 = x.size(1) / 4;
  int g;
  ln_dims(c4, g);
  at::Tensor y = at::empty_like(x), st = at::empty({rows, 2}, x.options());
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const long need = (rows + (8L * (32 / g)) - 1) / (8L * (32 / g));
  const int grid = (int)std::max<long>(1, std::min<long>(need, 16L * sms));
  auto stream = at::cuda::getCurrentCUDAStream();
  LN_DISPATCH(ln_fwd_k, grid, (const float4*)x.data_ptr<float>(), (const float4*)gm.data_ptr<float>(), (const float4*)bt.data_ptr<float>(), (float4*)y.data_ptr<float>(),
              (float2*)st.data_ptr<float>(), rows, c4, 1.f / (float)x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, st};
}

// returns (dx [R, C], dgamma_dbeta [2C])
std::vector<at::Tensor> ln_bwd(at::Tensor x, at::Tensor gm, at::Tensor st, at::Tensor dy) {
  ln_check(x, gm);
  TORCH_CHECK(dy.is_cuda() && dy.scalar_type() == at::kFloat && dy.is_contiguous() && dy.sizes() == x.sizes() && (reinterpret_cast<uintptr_t>(dy.data_ptr()) & 15) == 0, "ln: dy");
  const c10::cuda::CUDAGuard guard(x.device());
  const long rows = x.size(0);
  const int c4 = x.size(1) / 4;
  int g;
  ln_dims(c4, g);
  at::Tensor dx = at::empty_like(x);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const long need = (rows + (8L * (32 / g)) - 1) / (8L * (32 / g));
  const int grid = (int)std::max<long>(1, std::min<long>(need, 4L * sms));
  at::Tensor part = at::empty({grid, 2 * x.size(1)}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  LN_DISPATCH(ln_bwd_k, grid, (const float4*)x.data_ptr<float>(), (const float4*)gm.data_ptr<float>(), (const float2*)st.data_ptr<float>(), (const float4*)dy.data_ptr<float>(),
              (float4*)dx.data_ptr<float>(), (float4*)part.data_ptr<float>(), rows, c4, 1.f / (float)x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, colsum(part, 64, c10::nullopt, c10::nullopt, false)};
}

// ---- gated attention on the projection outputs, no split / cat copies --------------------------------------------------------------------------------
// qsrc [B, Lq, Cq] holds q at columns [oq, oq + H * 32) and the gate at [og, og + H * 32); ksrc [B, Lk, Ck] holds k at [ok, ...) and v at [ov, ...) (self-attention:
// ksrc is qsrc, one tensor [q | k | v | gate]). Forward: avg = o * sigmoid(gate) [B, Lq, H, 32] (+ the raw o and the row log-sum-exp for the backward);
// backward: dqsrc / dksrc with dq, dk, dv, dgate written in place of the columns (no cat of four gradients, no sigmoid / mul kernels).
static at::Tensor col_view(const at::Tensor& src, long off, int heads) {
  TORCH_CHECK(src.is_cuda() && src.scalar_type() == at::kFloat && src.dim() == 3 && src.is_contiguous() && off % 4 == 0 && off + heads * 32 <= src.size(2), "gattn: contiguous fp32 [B, T, C]");
  return src.as_strided({src.size(0), src.size(1), heads, 32}, {src.stride(0), src.stride(1), 32, 1}, src.storage_offset() + off);
}

std::vector<at::Tensor> gattn_fwd(at::Tensor qsrc, at::Tensor ksrc, long oq, long og, long ok, long ov, int heads, c10::optional<at::Tensor> bias, at::Tensor mask, double scale, bool tc) {
  const at::Tensor q = col_view(qsrc, oq, heads), gate = col_view(qsrc, og, heads), k = col_view(ksrc, ok, heads), v = col_view(ksrc, ov, heads);
  attn_check(q, "q", q.size(1)); attn_check(k, "k", k.size(1)); attn_check(v, "v", k.size(1));
  const c10::cuda::CUDAGuard guard(q.device());
  AttnTArgs a = attn_args(q, k, v, bias, mask, scale);
  at::Tensor o = at::empty(q.sizes(), q.options()), avg = at::empty(q.sizes(), q.options()), lse = at::empty({q.size(0) * q.size(2), q.size(1)}, q.options());
  a.oout = o.data_ptr<float>();
  a.lseout = lse.data_ptr<float>();
  a.gate = gate.data_ptr<float>(); a.gout = avg.data_ptr<float>();
  a.gb = gate.stride(0); a.gt = gate.stride(1); a.gh = gate.stride(2);
  attn_fwd_launch((int)q.size(1), (int)k.size(1), bias.has_value(), q, a, tc);
  return {avg, o, lse};
}

// davg [B, Lq, H, 32] contiguous. Returns (dqsrc, dksrc [empty when ksrc is qsrc: the same tensor holds all four], dbias).
std::vector<at::Tensor> gattn_bwd(at::Tensor qsrc, at::Tensor ksrc, bool same, long oq, long og, long ok, long ov, int heads, c10::optional<at::Tensor> bias, at::Tensor mask, at::Tensor o,
                                  at::Tensor lse, at::Tensor davg, double scale, bool tc) {
  const at::Tensor q = col_view(qsrc, oq, heads), gate = col_view(qsrc, og, heads), k = col_view(ksrc, ok, heads), v = col_view(ksrc, ov, heads);
  attn_check(q, "q", q.size(1)); attn_check(k, "k", k.size(1)); attn_check(v, "v", k.size(1));
  TORCH_CHECK(o.is_contiguous() && davg.is_contiguous() && lse.is_contiguous() && o.sizes() == q.sizes() && davg.sizes() == q.sizes(), "gattn_bwd: o, davg contiguous like q");
  const c10::cuda::CUDAGuard guard(q.device());
  AttnTArgs a = attn_args(q, k, v, bias, mask, scale);
  at::Tensor dqsrc = at::empty(qsrc.sizes(), qsrc.options()), dksrc = same ? at::empty({0}, qsrc.options()) : at::empty(ksrc.sizes(), ksrc.options()), db;
  const at::Tensor& dkd = same ? dqsrc : dksrc;
  const at::Tensor dq = col_view(dqsrc, oq, heads), dgate = col_view(dqsrc, og, heads), dk = col_view(dkd, ok, heads), dv = col_view(dkd, ov, heads);
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_non_overlapping_and_dense(), "gattn_bwd: a dense bias");
    db = at::empty_strided(bias->sizes(), bias->strides(), bias->options());
    a.dbias = db.data_ptr<float>();
  } else {
    db = at::empty({0}, q.options());
  }
  a.o = o.data_ptr<float>(); a.lse = lse.data_ptr<float>(); a.dout = davg.data_ptr<float>();
  a.dq = dq.data_ptr<float>(); a.dk = dk.data_ptr<float>(); a.dv = dv.data_ptr<float>();
  set_out_strides(a, dq, dk, dv);
  a.gate = gate.data_ptr<float>(); a.gb = gate.stride(0); a.gt = gate.stride(1); a.gh = gate.stride(2);
  a.dgate = dgate.data_ptr<float>(); a.dgb = dgate.stride(0); a.dgt = dgate.stride(1); a.dgh = dgate.stride(2);
  attn_bwd_launch((int)q.size(1), (int)k.size(1), bias.has_value(), q, a, tc);
  return {dqsrc, dksrc, db};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ada_fwd", &ada_fwd, "y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]; (y, stats)", py::arg("x"), py::arg("sb"), py::arg("beff") = py::none());
  m.def("ada_bwd", &ada_bwd, "adaptive LayerNorm backward (dx, dsb)", py::arg("x"), py::arg("sb"), py::arg("st"), py::arg("dy"), py::arg("beff") = py::none(), py::arg("dsb") = py::none(), py::arg("res") = py::none());
  m.def("colsum", &colsum, "sum over rows of [R, N] (rows per block: chunk)", py::arg("dy"), py::arg("chunk") = 32, py::arg("out") = py::none(), py::arg("part") = py::none(), py::arg("side") = false);
  m.def("fold_fwd", &fold_fwd, "folded conditioning weights (Weff, beff)", py::arg("g"), py::arg("lb"), py::arg("ws"), py::arg("wb"), py::arg("bs"));
  m.def("fold_bwd", &fold_bwd, "gradients of the folded conditioning weights", py::arg("g"), py::arg("lb"), py::arg("ws"), py::arg("wb"), py::arg("dweff"), py::arg("dbeff"));
  m.def("opt_tail", &opt_tail, "grad norm + clip + AdamW + EMA in one pass; returns [norm, coef]");
  m.def("attn_fwd", &attn_fwd, "training attention forward (o, lse)", py::arg("q"), py::arg("k"), py::arg("v"), py::arg("bias"), py::arg("mask"), py::arg("scale"), py::arg("tc") = false);
  m.def("fold_many_fwd", &fold_many_fwd, "several fold_fwd in one launch (pointer jobs)");
  m.def("fold_many_bwd", &fold_many_bwd, "several fold_bwd in one launch (pointer jobs)");
  m.def("copy_many", &copy_many, "rectangle copies of several jobs in one launch (pointer jobs)");
  m.def("swiglu_fwd", &swiglu_fwd, "y = silu(t[:, :n]) * t[:, n:]");
  m.def("swiglu_bwd", &swiglu_bwd, "gradient of swiglu_fwd");
  m.def("ln_fwd", &ln_fwd, "narrow row LayerNorm with affine: (y, stats)");
  m.def("ln_bwd", &ln_bwd, "narrow row LayerNorm backward: (dx, [dgamma | dbeta])");
  m.def("gattn_fwd", &gattn_fwd, "gated attention forward on the projection outputs (avg, o, lse)");
  m.def("gattn_bwd", &gattn_bwd, "gated attention backward (dqsrc, dksrc, dbias)");
  m.def("attn_bwd", &attn_bwd, "training attention backward (dq, dk, dv, dbias)", py::arg("q"), py::arg("k"), py::arg("v"), py::arg("bias"), py::arg("mask"), py::arg("o"), py::arg("lse"), py::arg("dout"), py::arg("scale"), py::arg("tc") = false);
}
