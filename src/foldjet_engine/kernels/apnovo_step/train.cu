// AlphaProtein-Novo TRAINING kernels: forward + backward of the elementwise / row ops of the denoiser block that autograd otherwise runs as many small
// kernels. fp32, contiguous, C a multiple of 4 (one warp per row for the row ops; LayerNorm with the two-pass variance, as F.layer_norm).
//
//   ada_fwd / ada_bwd     [x = a + delta;]  y = sigmoid(s) * LN(x) + b                      (adaptive LayerNorm; the optional residual add is fused:
//                         the backward returns  dx = LN-backward(dy * sigmoid(s)) [+ dres]  and  ds = dy * xhat * sigmoid'(s);  db = dy)
//   gate_fwd / gate_bwd   y[b, l, h*32 + d] = o[b, h, l, d] * sigmoid(g[b, l, h*32 + d])   (the attention output head-merge with the gate)
//   swiglu_fwd / _bwd     y = silu(t[:, :n]) * t[:, n:]  and its [R, 2n] gradient in one kernel
//   colsum                db[n] = sum_r dy[r, n]  (the bias gradient of a Dense), deterministic two-stage reduction (last block of a column tile sums the
//                         partials in a fixed order)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kD = 32;

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

template <int CH>
__global__ void ada_fwd_k(const float* __restrict__ x, const float* __restrict__ delta, float* __restrict__ xo, const float* __restrict__ s,
                          const float* __restrict__ b, float* __restrict__ y, float2* __restrict__ st, long rows, int c, bool has_delta) {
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
      float4 a = reinterpret_cast<const float4*>(x + row * c)[i];
      if (has_delta) {
        const float4 t = reinterpret_cast<const float4*>(delta + row * c)[i];
        a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w;
        reinterpret_cast<float4*>(xo + row * c)[i] = a;
      }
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
                          const float* __restrict__ dres, float* __restrict__ dx, float* __restrict__ ds, long rows, int c, bool has_dres) {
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
      if (has_dres) {
        const float4 r = reinterpret_cast<const float4*>(dres + row * c)[i];
        o.x += r.x; o.y += r.y; o.z += r.z; o.w += r.w;
      }
      reinterpret_cast<float4*>(dx + row * c)[i] = o;
    }
  }
}

// o [B, H, L, 32], g [B, L, H*32] -> y [B, L, H*32]
__global__ void gate_fwd_k(const float* __restrict__ o, const float* __restrict__ g, float* __restrict__ y, int H, int L, long total4) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total4) return;
  const int c = idx & 7;
  long r = idx >> 3;
  const int h = r % H;
  r /= H;
  const int l = r % L, b = r / L;
  const float4 ov = reinterpret_cast<const float4*>(o + (((long)b * H + h) * L + l) * kD)[c];
  const float4 gv = reinterpret_cast<const float4*>(g)[idx];
  reinterpret_cast<float4*>(y)[idx] = make_float4(ov.x * sigm(gv.x), ov.y * sigm(gv.y), ov.z * sigm(gv.z), ov.w * sigm(gv.w));
}
__global__ void gate_bwd_k(const float* __restrict__ o, const float* __restrict__ g, const float* __restrict__ dy, float* __restrict__ do_, float* __restrict__ dg,
                           int H, int L, long total4) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total4) return;
  const int c = idx & 7;
  long r = idx >> 3;
  const int h = r % H;
  r /= H;
  const int l = r % L, b = r / L;
  const float4 ov = reinterpret_cast<const float4*>(o + (((long)b * H + h) * L + l) * kD)[c];
  const float4 gv = reinterpret_cast<const float4*>(g)[idx];
  const float4 dv = reinterpret_cast<const float4*>(dy)[idx];
  const float s0 = sigm(gv.x), s1 = sigm(gv.y), s2 = sigm(gv.z), s3 = sigm(gv.w);
  reinterpret_cast<float4*>(do_ + (((long)b * H + h) * L + l) * kD)[c] = make_float4(dv.x * s0, dv.y * s1, dv.z * s2, dv.w * s3);
  reinterpret_cast<float4*>(dg)[idx] = make_float4(dv.x * ov.x * s0 * (1.f - s0), dv.y * ov.y * s1 * (1.f - s1), dv.z * ov.z * s2 * (1.f - s2), dv.w * ov.w * s3 * (1.f - s3));
}

__global__ void swiglu_fwd_k(const float* __restrict__ t, float* __restrict__ y, long rows, int n) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (idx >= rows * n4) return;
  const long r = idx / n4;
  const int i = idx - r * n4;
  const float4 a = reinterpret_cast<const float4*>(t + r * 2 * n)[i], b = reinterpret_cast<const float4*>(t + r * 2 * n + n)[i];
  reinterpret_cast<float4*>(y)[idx] = make_float4(a.x * sigm(a.x) * b.x, a.y * sigm(a.y) * b.y, a.z * sigm(a.z) * b.z, a.w * sigm(a.w) * b.w);
}
__device__ __forceinline__ void swiglu_grad(float a, float b, float dy, float& da, float& db) {
  const float s = sigm(a);
  db = dy * a * s;
  da = dy * b * s * (1.f + a * (1.f - s));
}
__global__ void swiglu_bwd_k(const float* __restrict__ t, const float* __restrict__ dy, float* __restrict__ dt, long rows, int n) {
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
void launch_fwd(const at::Tensor& x, const float* delta, float* xo, const at::Tensor& s, at::Tensor& y, at::Tensor& st, long rows, int c) {
  ada_fwd_k<CH><<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), delta, xo, s.data_ptr<float>(), s.data_ptr<float>() + c, y.data_ptr<float>(),
                                                                                reinterpret_cast<float2*>(st.data_ptr<float>()), rows, c, delta != nullptr);
}
template <int CH>
void launch_bwd(const at::Tensor& x, const at::Tensor& s, const at::Tensor& st, const at::Tensor& dy, const float* dres, at::Tensor& dx, at::Tensor& ds, long rows, int c) {
  ada_bwd_k<CH><<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), s.data_ptr<float>(), reinterpret_cast<const float2*>(st.data_ptr<float>()),
                                                                                dy.data_ptr<float>(), dres, dx.data_ptr<float>(), ds.data_ptr<float>(), rows, c, dres != nullptr);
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

// x, delta (optional, empty = none), s, b: [R, C] fp32. Returns (y, stats [R, 2] (mean, rstd), x + delta (or x itself when there is no delta)).
std::vector<at::Tensor> ada_fwd(at::Tensor x, at::Tensor delta, at::Tensor s) {
  check_rows(x, "x"); check_rows(s, "sb");
  const long rows = x.size(0);
  const int c = x.size(1);
  TORCH_CHECK(c % 4 == 0 && c <= 1024 && s.size(0) == x.size(0) && s.size(1) == 2 * c, "C: a multiple of 4, at most 1024; sb [R, 2C]");
  const bool has = delta.numel() > 0;
  if (has) check_rows(delta, "delta");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor y = at::empty_like(x), st = at::empty({rows, 2}, x.options());
  at::Tensor xo = has ? at::empty_like(x) : x;
  const float* dp = has ? delta.data_ptr<float>() : nullptr;
  float* xp = has ? xo.data_ptr<float>() : nullptr;
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_fwd<1>(x, dp, xp, s, y, st, rows, c);
  else if (ch <= 2) launch_fwd<2>(x, dp, xp, s, y, st, rows, c);
  else if (ch <= 4) launch_fwd<4>(x, dp, xp, s, y, st, rows, c);
  else launch_fwd<8>(x, dp, xp, s, y, st, rows, c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, st, xo};
}

// x: the LayerNorm input (x + delta), s, st from ada_fwd, dy; dres (optional, empty = none) is added to dx. Returns (dx, ds).
std::vector<at::Tensor> ada_bwd(at::Tensor x, at::Tensor s, at::Tensor st, at::Tensor dy, at::Tensor dres) {
  check_rows(x, "x"); check_rows(s, "s"); check_rows(dy, "dy");
  const long rows = x.size(0);
  const int c = x.size(1);
  const bool has = dres.numel() > 0;
  if (has) check_rows(dres, "dres");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor dx = at::empty_like(x), ds = at::empty_like(s);
  const float* rp = has ? dres.data_ptr<float>() : nullptr;
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_bwd<1>(x, s, st, dy, rp, dx, ds, rows, c);
  else if (ch <= 2) launch_bwd<2>(x, s, st, dy, rp, dx, ds, rows, c);
  else if (ch <= 4) launch_bwd<4>(x, s, st, dy, rp, dx, ds, rows, c);
  else launch_bwd<8>(x, s, st, dy, rp, dx, ds, rows, c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, ds};
}

at::Tensor gate_fwd(at::Tensor o, at::Tensor g) {
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kFloat && o.is_contiguous() && o.dim() == 4 && o.size(3) == kD, "o: contiguous fp32 [B, H, L, 32]");
  const int B = o.size(0), H = o.size(1), L = o.size(2);
  TORCH_CHECK(g.scalar_type() == at::kFloat && g.is_contiguous() && g.numel() == (long)B * L * H * kD, "g: contiguous fp32 [B, L, H * 32]");
  const c10::cuda::CUDAGuard guard(o.device());
  at::Tensor y = at::empty({B, L, H * kD}, o.options());
  const long total4 = (long)B * L * H * (kD / 4);
  gate_fwd_k<<<(total4 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(o.data_ptr<float>(), g.data_ptr<float>(), y.data_ptr<float>(), H, L, total4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
std::vector<at::Tensor> gate_bwd(at::Tensor o, at::Tensor g, at::Tensor dy) {
  const int B = o.size(0), H = o.size(1), L = o.size(2);
  TORCH_CHECK(dy.scalar_type() == at::kFloat && dy.is_contiguous() && dy.numel() == (long)B * L * H * kD, "dy: contiguous fp32 [B, L, H * 32]");
  const c10::cuda::CUDAGuard guard(o.device());
  at::Tensor d_o = at::empty_like(o), dg = at::empty({B, L, H * kD}, o.options());
  const long total4 = (long)B * L * H * (kD / 4);
  gate_bwd_k<<<(total4 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(o.data_ptr<float>(), g.data_ptr<float>(), dy.data_ptr<float>(), d_o.data_ptr<float>(), dg.data_ptr<float>(), H, L, total4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d_o, dg};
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ada_fwd", &ada_fwd, "[x + delta]; y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]", py::arg("x"), py::arg("delta"), py::arg("sb"));
  m.def("ada_bwd", &ada_bwd, "adaptive LayerNorm backward (dx [+ dres], ds)", py::arg("x"), py::arg("s"), py::arg("st"), py::arg("dy"), py::arg("dres"));
  m.def("gate_fwd", &gate_fwd, "o [B,H,L,32] * sigmoid(g [B,L,H*32]) merged to [B,L,H*32]", py::arg("o"), py::arg("g"));
  m.def("gate_bwd", &gate_bwd, "gate backward (do, dg)", py::arg("o"), py::arg("g"), py::arg("dy"));
  m.def("swiglu_fwd", &swiglu_fwd, "silu(t[:, :n]) * t[:, n:]", py::arg("t"));
  m.def("swiglu_bwd", &swiglu_bwd, "swiglu backward ([R, 2n])", py::arg("t"), py::arg("dy"));
  m.def("colsum", &colsum, "sum over rows of [R, N]", py::arg("dy"));
  m.def("fold_fwd", &fold_fwd, "folded conditioning weights (Weff, beff)", py::arg("g"), py::arg("lb"), py::arg("ws"), py::arg("wb"), py::arg("bs"));
  m.def("fold_bwd", &fold_bwd, "gradients of the folded conditioning weights", py::arg("g"), py::arg("lb"), py::arg("ws"), py::arg("wb"), py::arg("dweff"), py::arg("dbeff"));
}
