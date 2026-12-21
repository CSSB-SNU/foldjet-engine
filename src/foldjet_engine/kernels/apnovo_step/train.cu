// AlphaProtein-Novo TRAINING kernels: forward + backward of the elementwise / row ops of the denoiser block that autograd otherwise runs as many small
// kernels. fp32, contiguous, C a multiple of 4 (one warp per row for the row ops; LayerNorm with the two-pass variance, as F.layer_norm).
//
//   ada_fwd / ada_bwd     y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]  (adaptive LayerNorm; one [R, 2C] modulation tensor; the backward returns dx and the
//                         [R, 2C] gradient  [dy * xhat * sigmoid(s) * (1 - sigmoid(s)) | dy])
//   colsum                db[n] = sum_r dy[r, n]  (the bias gradient of a Dense), deterministic two-stage reduction (last block of a column tile sums the
//                         partials in a fixed order)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kD = 32;

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

template <int CH>
__global__ void ada_fwd_k(const float* __restrict__ x, const float* __restrict__ s,
                          const float* __restrict__ b, float* __restrict__ y, float2* __restrict__ st, long rows, int c) {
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
      const float4 sc = reinterpret_cast<const float4*>(s + row * 2 * c)[i], bi = reinterpret_cast<const float4*>(b + row * 2 * c)[i];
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
                          float* __restrict__ dx, float* __restrict__ ds, long rows, int c) {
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
      const float4 sv = reinterpret_cast<const float4*>(s + row * 2 * c)[i];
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
      reinterpret_cast<float4*>(dx + row * c)[i] = o;
    }
  }
}

// column sums: block (32 x 8) = 32 float4 columns x 8 row groups; blockIdx.x a column tile (128 columns), blockIdx.y a row chunk of `chunk` rows.
constexpr int kMaxTiles = 4096;
__device__ unsigned g_count[kMaxTiles];
__global__ void colsum_k(const float* __restrict__ dy, float* __restrict__ part, float* __restrict__ out, long rows, int n, int chunk, int nchunks) {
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
    const unsigned prev = atomicAdd(&g_count[blockIdx.x], 1u);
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
    if (tx == 0 && ty == 0) g_count[blockIdx.x] = 0;
  }
}

template <int CH>
void launch_fwd(const at::Tensor& x, const at::Tensor& s, at::Tensor& y, at::Tensor& st, long rows, int c) {
  ada_fwd_k<CH><<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), s.data_ptr<float>(), s.data_ptr<float>() + c, y.data_ptr<float>(),
                                                                                reinterpret_cast<float2*>(st.data_ptr<float>()), rows, c);
}
template <int CH>
void launch_bwd(const at::Tensor& x, const at::Tensor& s, const at::Tensor& st, const at::Tensor& dy, at::Tensor& dx, at::Tensor& ds, long rows, int c) {
  ada_bwd_k<CH><<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), s.data_ptr<float>(), reinterpret_cast<const float2*>(st.data_ptr<float>()),
                                                                                dy.data_ptr<float>(), dx.data_ptr<float>(), ds.data_ptr<float>(), rows, c);
}

void check_rows(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous() && t.dim() == 2, name, ": contiguous fp32 [R, C]");
}

// Folded conditioning of an adaptive LayerNorm: [scale | bias] = (LN(c) * g + lb) @ [ws | wb] + [bs | 0]  ==  LN(c) @ Weff + beff with
//   Weff[k, n] = g[k] * W[k, n],  beff[n] = sum_k lb[k] * W[k, n] + (n < C ? bs[n] : 0),  W = [ws | wb] ([K, 2C]).
__global__ void fold_w_k(const float* __restrict__ g, const float* __restrict__ ws, const float* __restrict__ wb, float* __restrict__ weff, int K, int C) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = (2 * C) >> 2;
  if (idx >= (long)K * n4) return;
  const int k = idx / n4, i = idx - (long)k * n4;
  const int n = i * 4;
  const float4 w = n < C ? reinterpret_cast<const float4*>(ws + (long)k * C + n)[0] : reinterpret_cast<const float4*>(wb + (long)k * C + n - C)[0];
  const float s = g[k];
  reinterpret_cast<float4*>(weff)[idx] = make_float4(w.x * s, w.y * s, w.z * s, w.w * s);
}
__global__ void fold_b_k(const float* __restrict__ lb, const float* __restrict__ ws, const float* __restrict__ wb, const float* __restrict__ bs, float* __restrict__ beff, int K, int C) {
  __shared__ float red[32][32];
  const int n = blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
  float a = 0.f;
  if (n < 2 * C)
    for (int k = ty; k < K; k += 32) a += lb[k] * (n < C ? ws[(long)k * C + n] : wb[(long)k * C + n - C]);
  red[ty][threadIdx.x] = a;
  __syncthreads();
  if (ty == 0 && n < 2 * C) {
    float s = n < C ? bs[n] : 0.f;
    for (int j = 0; j < 32; ++j) s += red[j][threadIdx.x];
    beff[n] = s;
  }
}
// one warp per k: dg[k] = sum_n dWeff[k, n] W[k, n];  dlb[k] = sum_n W[k, n] dbeff[n];  dW[k, n] = g[k] dWeff[k, n] + lb[k] dbeff[n]  (split into dws | dwb)
__global__ void fold_bwd_k(const float* __restrict__ g, const float* __restrict__ lb, const float* __restrict__ ws, const float* __restrict__ wb, const float* __restrict__ dweff,
                           const float* __restrict__ dbeff, float* __restrict__ dg, float* __restrict__ dlb, float* __restrict__ dws, float* __restrict__ dwb, float* __restrict__ dbs,
                           int K, int C) {
  const int lane = threadIdx.x & 31;
  const int k = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < C; i += blockDim.x) dbs[i] = dbeff[i];
  if (k >= K) return;
  const float gk = g[k], lk = lb[k];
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
  if (lane == 0) { dg[k] = sg; dlb[k] = sl; }
}

}  // namespace

// ws, wb [K, C] (the scale and bias Dense weights), bs [C], g, lb [K] (the conditioning LayerNorm's scale, bias). Returns (Weff [K, 2C], beff [2C]).
std::vector<at::Tensor> fold_fwd(at::Tensor g, at::Tensor lb, at::Tensor ws, at::Tensor wb, at::Tensor bs) {
  check_rows(ws, "ws"); check_rows(wb, "wb");
  const int K = ws.size(0), C = ws.size(1);
  TORCH_CHECK(C % 4 == 0 && wb.sizes() == ws.sizes() && g.numel() == K && lb.numel() == K && bs.numel() == C, "fold: shapes");
  TORCH_CHECK(g.is_contiguous() && lb.is_contiguous() && bs.is_contiguous() && g.scalar_type() == at::kFloat && lb.scalar_type() == at::kFloat && bs.scalar_type() == at::kFloat, "fold: contiguous fp32");
  const c10::cuda::CUDAGuard guard(ws.device());
  at::Tensor weff = at::empty({K, 2 * C}, ws.options()), beff = at::empty({2 * C}, ws.options());
  const long total = (long)K * (C / 2);
  auto s = at::cuda::getCurrentCUDAStream();
  fold_w_k<<<(total + 255) / 256, 256, 0, s>>>(g.data_ptr<float>(), ws.data_ptr<float>(), wb.data_ptr<float>(), weff.data_ptr<float>(), K, C);
  fold_b_k<<<(2 * C + 31) / 32, dim3(32, 32), 0, s>>>(lb.data_ptr<float>(), ws.data_ptr<float>(), wb.data_ptr<float>(), bs.data_ptr<float>(), beff.data_ptr<float>(), K, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {weff, beff};
}
// Returns (dg [K], dlb [K], dws, dwb [K, C], dbs [C]).
std::vector<at::Tensor> fold_bwd(at::Tensor g, at::Tensor lb, at::Tensor ws, at::Tensor wb, at::Tensor dweff, at::Tensor dbeff) {
  check_rows(dweff, "dweff");
  const int K = ws.size(0), C = ws.size(1);
  TORCH_CHECK(dweff.size(0) == K && dweff.size(1) == 2 * C && dbeff.is_contiguous() && dbeff.numel() == 2 * C && C % 4 == 0 && (2 * C) % 128 == 0, "fold_bwd: shapes (2C a multiple of 128)");
  const c10::cuda::CUDAGuard guard(ws.device());
  at::Tensor dg = at::empty({K}, ws.options()), dlb = at::empty({K}, ws.options()), dws = at::empty_like(ws), dwb = at::empty_like(wb), dbs = at::empty({C}, ws.options());
  fold_bwd_k<<<(K + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(), lb.data_ptr<float>(), ws.data_ptr<float>(), wb.data_ptr<float>(), dweff.data_ptr<float>(),
                                                                       dbeff.data_ptr<float>(), dg.data_ptr<float>(), dlb.data_ptr<float>(), dws.data_ptr<float>(), dwb.data_ptr<float>(), dbs.data_ptr<float>(), K, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dg, dlb, dws, dwb, dbs};
}

// x [R, C], sb [R, 2C] fp32. Returns (y [R, C], stats [R, 2] (mean, rstd)).
std::vector<at::Tensor> ada_fwd(at::Tensor x, at::Tensor s) {
  check_rows(x, "x"); check_rows(s, "sb");
  const long rows = x.size(0);
  const int c = x.size(1);
  TORCH_CHECK(c % 4 == 0 && c <= 1024 && s.size(0) == x.size(0) && s.size(1) == 2 * c, "C: a multiple of 4, at most 1024; sb [R, 2C]");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor y = at::empty_like(x), st = at::empty({rows, 2}, x.options());
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_fwd<1>(x, s, y, st, rows, c);
  else if (ch <= 2) launch_fwd<2>(x, s, y, st, rows, c);
  else if (ch <= 4) launch_fwd<4>(x, s, y, st, rows, c);
  else launch_fwd<8>(x, s, y, st, rows, c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, st};
}

// x, sb, stats from ada_fwd, dy [R, C]. Returns (dx [R, C], dsb [R, 2C]).
std::vector<at::Tensor> ada_bwd(at::Tensor x, at::Tensor s, at::Tensor st, at::Tensor dy) {
  check_rows(x, "x"); check_rows(s, "s"); check_rows(dy, "dy");
  const long rows = x.size(0);
  const int c = x.size(1);
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor dx = at::empty_like(x), ds = at::empty_like(s);
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_bwd<1>(x, s, st, dy, dx, ds, rows, c);
  else if (ch <= 2) launch_bwd<2>(x, s, st, dy, dx, ds, rows, c);
  else if (ch <= 4) launch_bwd<4>(x, s, st, dy, dx, ds, rows, c);
  else launch_bwd<8>(x, s, st, dy, dx, ds, rows, c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, ds};
}

// dy [R, N] fp32 contiguous, N % 4 == 0 -> [N]
at::Tensor colsum(at::Tensor dy) {
  check_rows(dy, "dy");
  const long rows = dy.size(0);
  const int n = dy.size(1);
  TORCH_CHECK(n % 4 == 0 && (n + 127) / 128 <= kMaxTiles, "N: a multiple of 4");
  const c10::cuda::CUDAGuard guard(dy.device());
  const int chunk = 32;
  const int nchunks = (int)std::max<long>(1, (rows + chunk - 1) / chunk);
  at::Tensor out = at::empty({n}, dy.options()), part = at::empty({nchunks, n}, dy.options());
  const dim3 grid((n / 4 + 31) / 32, nchunks), block(32, 8);
  colsum_k<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(dy.data_ptr<float>(), part.data_ptr<float>(), out.data_ptr<float>(), rows, n, chunk, nchunks);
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ada_fwd", &ada_fwd, "y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]; (y, stats)", py::arg("x"), py::arg("sb"));
  m.def("ada_bwd", &ada_bwd, "adaptive LayerNorm backward (dx, dsb)", py::arg("x"), py::arg("sb"), py::arg("st"), py::arg("dy"));
  m.def("colsum", &colsum, "sum over rows of [R, N]", py::arg("dy"));
  m.def("fold_fwd", &fold_fwd, "folded conditioning weights (Weff, beff)", py::arg("g"), py::arg("lb"), py::arg("ws"), py::arg("wb"), py::arg("bs"));
  m.def("fold_bwd", &fold_bwd, "gradients of the folded conditioning weights", py::arg("g"), py::arg("lb"), py::arg("ws"), py::arg("wb"), py::arg("dweff"), py::arg("dbeff"));
  m.def("opt_tail", &opt_tail, "grad norm + clip + AdamW + EMA in one pass; returns [norm, coef]");
}
