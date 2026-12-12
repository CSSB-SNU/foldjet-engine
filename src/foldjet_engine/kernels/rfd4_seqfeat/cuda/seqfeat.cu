// seqfeat.cu -- RFD4-Proteina per-token feature rows (FeatureFactory, seq mode) and the conditioning Transitions, H100.
//
// Upstream's seq FeatureFactory runs every feature creator (a few elementwise kernels each), casts each output to bf16 (autocast),
// concatenates them, masks the rows and projects them with a bias-free Linear: ~300 kernels forward and ~90 backward per step.
// The features split three ways:
//   * data-only columns (condition flags, coordinates, groups, ...): computed by upstream's own creators on the host before the
//     batch goes to the GPU, in bf16, in their final columns (the "base" row, zeros elsewhere);
//   * columns read from GPU tensors at call time (noisy coordinates, latents, aligned chirality: DENSE; time embeddings: TIME;
//     the recycle one-hot: ONE);
//   * learned embedding lookups (EMB): the host computes the row indices (-1: a zero row).
// k_assemble writes the dense bf16 feature row X [rows, Kp] in one pass (base row, then the GPU columns, all masked), and the Linear
// is one cuBLAS GEMM (bf16 in, fp32 accumulation, bf16 out: what autocast runs). Backward: dW = dy^T X (one GEMM into .grad),
// dX = dy W (one GEMM), and k_emb_grad adds the embedding rows' gradients (a warp per table row, rows visited in order: no atomics).
// k_cast_pad: the fp32 weights to bf16 (autocast's cast), padded to Kp columns. k_swiglu_*: Transition's SwiGLU (x, gate halves:
// silu(gate) * x) with the row mask, forward and backward, fp32 inside.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__
#define MAXS 24
#define MAXE 8
#define MAXC 8

enum { S_DENSE = 0, S_EMB = 1, S_TIME = 2, S_ONE = 3 };

struct Seg {
  const float* src;  // DENSE: [rows / div, stride]; EMB: table [V, width]; TIME: t [rows / div]
  int kind, col, width, aux, stride, div;  // aux: EMB index column; ONE: the hot column (< 0: none)
  float f, g;  // TIME: max_positions, -log(max_positions) / (half - 1)
};
struct Segs {
  Seg s[MAXS];
  int pre[MAXS + 1];
  int ns;
};

// one block per row
__global__ void __launch_bounds__(128) k_assemble(const bf16* __restrict__ base, const uint8_t* __restrict__ mask, Segs S,
                                                  const int* __restrict__ idx, int nE, int Kp, bf16* __restrict__ X) {
  const long r = blockIdx.x;
  const bool m = mask[r] != 0;
  uint4* xo = reinterpret_cast<uint4*>(X + r * Kp);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  for (int c = threadIdx.x; c < Kp / 8; c += blockDim.x)
    xo[c] = (m && base != nullptr) ? reinterpret_cast<const uint4*>(base + r * Kp)[c] : zero;
  if (!m) return;
  __syncthreads();
  const int total = S.pre[S.ns];
  for (int t = threadIdx.x; t < total; t += blockDim.x) {
    int s = 0;
    while (t >= S.pre[s + 1]) s++;
    const Seg& g = S.s[s];
    const int j = t - S.pre[s];
    float v = 0.f;
    if (g.kind == S_DENSE) {
      v = g.src[(r / g.div) * g.stride + j];
    } else if (g.kind == S_EMB) {
      const int i = idx[r * nE + g.aux];
      v = i < 0 ? 0.f : g.src[(long)i * g.width + j];
    } else if (g.kind == S_TIME) {
      const int half = g.width / 2;
      if (j < 2 * half) {
        const float tt = g.src[r / g.div] * g.f;
        const int k = j < half ? j : j - half;
        const float a = tt * expf((float)k * g.g);
        v = j < half ? sinf(a) : cosf(a);
      }
    } else {
      v = j == g.aux ? 1.f : 0.f;
    }
    X[r * Kp + g.col + j] = __float2bfloat16_rn(v);
  }
}

struct EmbG {
  float* grad;  // [V, width] fp32
  int col, width, aux, V, pad, acc;
};
struct EmbGs {
  EmbG e[MAXE];
  int pre[MAXE + 1];
  int ne;
};

// a warp per (table, row v): the rows whose index is v, in row order; grad[v] = (acc ? grad[v] : 0) + sum
__global__ void __launch_bounds__(128) k_emb_grad(const bf16* __restrict__ dX, int Kp, const int* __restrict__ idx, int nE, long rows, EmbGs G) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (gw >= G.pre[G.ne]) return;
  int e = 0;
  while (gw >= G.pre[e + 1]) e++;
  const EmbG& d = G.e[e];
  const int v = gw - G.pre[e];
  float a0 = 0.f, a1 = 0.f;
  for (long b0 = 0; b0 < rows; b0 += 32) {
    const long r = b0 + lane;
    const int i = r < rows ? idx[r * nE + d.aux] : -1;
    unsigned bm = __ballot_sync(0xffffffffu, i == v);
    while (bm) {
      const int q = __ffs(bm) - 1;
      bm &= bm - 1;
      const bf16* p = dX + (b0 + q) * Kp + d.col;
      if (lane < d.width) a0 += __bfloat162float(p[lane]);
      if (lane + 32 < d.width) a1 += __bfloat162float(p[lane + 32]);
    }
  }
  if (v == d.pad) a0 = a1 = 0.f;  // padding_idx: no gradient
  float* g = d.grad + (long)v * d.width;
  if (lane < d.width) g[lane] = d.acc ? g[lane] + a0 : a0;
  if (lane + 32 < d.width) g[lane + 32] = d.acc ? g[lane + 32] + a1 : a1;
}

struct CastJob {
  const float* src;
  bf16* dst;
  int R, K, Kp;
};
struct CastJobs {
  CastJob j[MAXC];
  int n;
};

// blockIdx.y: the job; dst [R, Kp] = bf16(src [R, K]), zero columns K..Kp
__global__ void k_cast_pad(CastJobs J) {
  const CastJob& c = J.j[blockIdx.y];
  const long total = (long)c.R * c.Kp;
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
    const int r = (int)(t / c.Kp), k = (int)(t - (long)r * c.Kp);
    c.dst[t] = __float2bfloat16_rn(k < c.K ? c.src[(long)r * c.K + k] : 0.f);
  }
}

DEVI void ld8(const bf16* p, float* f) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) { const float2 v = __bfloat1622float2(h[i]); f[2 * i] = v.x; f[2 * i + 1] = v.y; }
}
DEVI void st8(bf16* p, const float* f) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}

// h [rows, I] = mask * silu(U[:, I:]) * U[:, :I]
__global__ void k_swiglu_fwd(const bf16* __restrict__ U, const uint8_t* __restrict__ mask, long rows, int I, bf16* __restrict__ h) {
  const long total = rows * (I / 8);
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
    const long r = t / (I / 8);
    const int c = (int)(t - r * (I / 8)) * 8;
    float o[8];
    if (mask[r]) {
      float x[8], g[8];
      ld8(U + r * 2 * I + c, x); ld8(U + r * 2 * I + I + c, g);
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] = g[i] / (1.f + expf(-g[i])) * x[i];
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] = 0.f;
    }
    st8(h + r * I + c, o);
  }
}

// dU from dh (masked rows: 0)
__global__ void k_swiglu_bwd(const bf16* __restrict__ dh, const bf16* __restrict__ U, const uint8_t* __restrict__ mask, long rows, int I,
                             bf16* __restrict__ dU) {
  const long total = rows * (I / 8);
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
    const long r = t / (I / 8);
    const int c = (int)(t - r * (I / 8)) * 8;
    float dx[8], dg[8];
    if (mask[r]) {
      float x[8], g[8], d[8];
      ld8(U + r * 2 * I + c, x); ld8(U + r * 2 * I + I + c, g); ld8(dh + r * I + c, d);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float s = 1.f / (1.f + expf(-g[i]));
        dx[i] = d[i] * g[i] * s;
        dg[i] = d[i] * x[i] * s * (1.f + g[i] * (1.f - s));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) dx[i] = dg[i] = 0.f;
    }
    st8(dU + r * 2 * I + c, dx);
    st8(dU + r * 2 * I + I + c, dg);
  }
}

static int grid_for(long work, int threads) {
  int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return (int)std::max<long>(1, std::min<long>((work + threads - 1) / threads, (long)sms * 8));
}

// -> X [rows, Kp] bf16
at::Tensor assemble(c10::optional<at::Tensor> base, at::Tensor mask, std::vector<c10::optional<at::Tensor>> srcs, std::vector<int64_t> kinds,
                    std::vector<int64_t> cols, std::vector<int64_t> widths, std::vector<int64_t> aux, std::vector<int64_t> divs,
                    std::vector<double> fs, std::vector<double> gs, c10::optional<at::Tensor> idx, int64_t Kp) {
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.is_cuda());
  TORCH_CHECK(Kp % 8 == 0);
  const int64_t rows = mask.numel();
  const int ns = (int)srcs.size();
  TORCH_CHECK(ns <= MAXS && (int)kinds.size() == ns && (int)cols.size() == ns && (int)widths.size() == ns && (int)aux.size() == ns &&
              (int)divs.size() == ns && (int)fs.size() == ns && (int)gs.size() == ns);
  Segs S;
  S.ns = ns; S.pre[0] = 0;
  int nE = 0;
  const int* ip = nullptr;
  if (idx.has_value()) {
    TORCH_CHECK(idx->scalar_type() == at::kInt && idx->is_contiguous() && idx->dim() == 2 && idx->size(0) == rows);
    nE = (int)idx->size(1); ip = idx->data_ptr<int>();
  }
  for (int s = 0; s < ns; s++) {
    Seg& g = S.s[s];
    g.kind = (int)kinds[s]; g.col = (int)cols[s]; g.width = (int)widths[s]; g.aux = (int)aux[s]; g.div = (int)divs[s];
    g.f = (float)fs[s]; g.g = (float)gs[s]; g.src = nullptr; g.stride = g.width;
    TORCH_CHECK(g.col + g.width <= Kp && g.div >= 1);
    if (g.kind != S_ONE) {
      TORCH_CHECK(srcs[s].has_value(), "segment ", s, " needs a source");
      const at::Tensor& t = *srcs[s];
      TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), "segment ", s, ": a contiguous fp32 CUDA tensor");
      g.src = t.data_ptr<float>();
      if (g.kind == S_DENSE) TORCH_CHECK(t.numel() == rows / g.div * g.width, "segment ", s, ": ", t.numel(), " values");
      if (g.kind == S_EMB) TORCH_CHECK(ip != nullptr && g.aux < nE && t.dim() == 2 && t.size(1) == g.width);
      if (g.kind == S_TIME) TORCH_CHECK(t.numel() == rows / g.div);
    }
    S.pre[s + 1] = S.pre[s] + g.width;
  }
  const bf16* bp = nullptr;
  if (base.has_value()) {
    TORCH_CHECK(base->scalar_type() == at::kBFloat16 && base->is_contiguous() && base->numel() == rows * Kp && base->is_cuda());
    bp = reinterpret_cast<const bf16*>(base->data_ptr());
  }
  auto X = at::empty({rows, Kp}, mask.options().dtype(at::kBFloat16));
  if (rows == 0) return X;
  k_assemble<<<(unsigned)rows, 128, 0, at::cuda::getCurrentCUDAStream()>>>(bp, reinterpret_cast<const uint8_t*>(mask.data_ptr()), S, ip, nE,
                                                                          (int)Kp, reinterpret_cast<bf16*>(X.data_ptr()));
  return X;
}

void emb_grad(at::Tensor dX, at::Tensor idx, std::vector<at::Tensor> grads, std::vector<int64_t> cols, std::vector<int64_t> aux,
              std::vector<int64_t> pads, std::vector<int64_t> accs) {
  TORCH_CHECK(dX.scalar_type() == at::kBFloat16 && dX.is_contiguous() && dX.dim() == 2);
  TORCH_CHECK(idx.scalar_type() == at::kInt && idx.is_contiguous() && idx.dim() == 2 && idx.size(0) == dX.size(0));
  const int ne = (int)grads.size();
  TORCH_CHECK(ne <= MAXE && (int)cols.size() == ne && (int)aux.size() == ne && (int)pads.size() == ne && (int)accs.size() == ne);
  if (ne == 0) return;
  EmbGs G;
  G.ne = ne; G.pre[0] = 0;
  for (int e = 0; e < ne; e++) {
    const at::Tensor& g = grads[e];
    TORCH_CHECK(g.scalar_type() == at::kFloat && g.is_contiguous() && g.dim() == 2 && g.size(1) <= 64);
    G.e[e] = EmbG{g.data_ptr<float>(), (int)cols[e], (int)g.size(1), (int)aux[e], (int)g.size(0), (int)pads[e], (int)accs[e]};
    TORCH_CHECK(cols[e] + g.size(1) <= dX.size(1) && aux[e] < idx.size(1));
    G.pre[e + 1] = G.pre[e] + (int)g.size(0);
  }
  const int warps = G.pre[ne];
  k_emb_grad<<<(unsigned)((warps + 3) / 4), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(dX.data_ptr()), (int)dX.size(1), idx.data_ptr<int>(), (int)idx.size(1), dX.size(0), G);
}

// -> bf16 [R, Kp] per weight
std::vector<at::Tensor> cast_pad(std::vector<at::Tensor> ws, std::vector<int64_t> kps) {
  const int n = (int)ws.size();
  TORCH_CHECK(n <= MAXC && (int)kps.size() == n);
  CastJobs J;
  J.n = n;
  std::vector<at::Tensor> out;
  long most = 0;
  for (int i = 0; i < n; i++) {
    const at::Tensor& w = ws[i];
    TORCH_CHECK(w.scalar_type() == at::kFloat && w.is_contiguous() && w.dim() == 2 && kps[i] >= w.size(1));
    out.push_back(at::empty({w.size(0), kps[i]}, w.options().dtype(at::kBFloat16)));
    J.j[i] = CastJob{w.data_ptr<float>(), reinterpret_cast<bf16*>(out.back().data_ptr()), (int)w.size(0), (int)w.size(1), (int)kps[i]};
    most = std::max<long>(most, w.size(0) * kps[i]);
  }
  if (n == 0 || most == 0) return out;
  k_cast_pad<<<dim3((unsigned)std::min<long>((most + 255) / 256, 1024), (unsigned)n), 256, 0, at::cuda::getCurrentCUDAStream()>>>(J);
  return out;
}

at::Tensor swiglu_fwd(at::Tensor U, at::Tensor mask) {
  TORCH_CHECK(U.scalar_type() == at::kBFloat16 && U.is_contiguous() && U.dim() == 2 && U.size(1) % 16 == 0);
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == U.size(0));
  const long rows = U.size(0); const int I = (int)(U.size(1) / 2);
  auto h = at::empty({rows, I}, U.options());
  if (rows == 0) return h;
  const long work = rows * (I / 8);
  k_swiglu_fwd<<<grid_for(work, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(U.data_ptr()), reinterpret_cast<const uint8_t*>(mask.data_ptr()), rows, I,
      reinterpret_cast<bf16*>(h.data_ptr()));
  return h;
}

at::Tensor swiglu_bwd(at::Tensor dh, at::Tensor U, at::Tensor mask) {
  TORCH_CHECK(U.scalar_type() == at::kBFloat16 && U.is_contiguous() && U.dim() == 2 && U.size(1) % 16 == 0);
  TORCH_CHECK(dh.scalar_type() == at::kBFloat16 && dh.is_contiguous() && dh.size(0) == U.size(0) && dh.size(1) * 2 == U.size(1));
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == U.size(0));
  const long rows = U.size(0); const int I = (int)(U.size(1) / 2);
  auto dU = at::empty_like(U);
  if (rows == 0) return dU;
  const long work = rows * (I / 8);
  k_swiglu_bwd<<<grid_for(work, 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(dh.data_ptr()), reinterpret_cast<const bf16*>(U.data_ptr()),
      reinterpret_cast<const uint8_t*>(mask.data_ptr()), rows, I, reinterpret_cast<bf16*>(dU.data_ptr()));
  return dU;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// y = LayerNorm(s * mask) (weight, bias; fp32 inside, bf16 out: what autocast's fp32 layer_norm then the bf16 cast of the following
// Linear give), block per row; backward: ds = mask * rstd (g - mean(g) - xhat mean(g xhat)), g = dy w (dy fp32), and the weight / bias
// gradients as column sums over the rows in a fixed order (row splits, then a final pass that writes or adds into the given tensors).
#define LNC 2   // up to 2 x 8 x 128 = 2048 channels
DEVI float bsum128(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  return (sh[0] + sh[1]) + (sh[2] + sh[3]);
}
__global__ void __launch_bounds__(128) k_ln_fwd(const bf16* __restrict__ s, const uint8_t* __restrict__ mask, const float* __restrict__ w,
                                                const float* __restrict__ b, int D, float eps, bf16* __restrict__ y, float* __restrict__ mean_o,
                                                float* __restrict__ rstd_o) {
  __shared__ float sh[4];
  const long row = blockIdx.x;
  const int nch = D / 8;
  const float m = mask[row] ? 1.f : 0.f;
  float v[LNC][8];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < LNC; i++) {
    const int ch = threadIdx.x + 128 * i;
    if (ch < nch) {
      ld8(s + row * D + ch * 8, v[i]);
#pragma unroll
      for (int k = 0; k < 8; k++) { v[i][k] *= m; sum += v[i][k]; }
    }
  }
  const float mu = bsum128(sum, sh) / (float)D;
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < LNC; i++)
    if (threadIdx.x + 128 * i < nch)
#pragma unroll
      for (int k = 0; k < 8; k++) { const float d = v[i][k] - mu; sq += d * d; }
  const float r = rsqrtf(bsum128(sq, sh) / (float)D + eps);
#pragma unroll
  for (int i = 0; i < LNC; i++) {
    const int ch = threadIdx.x + 128 * i;
    if (ch < nch) {
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = (v[i][k] - mu) * r * w[ch * 8 + k] + b[ch * 8 + k];
      st8(y + row * D + ch * 8, o);
    }
  }
  if (threadIdx.x == 0) { mean_o[row] = mu; rstd_o[row] = r; }
}
__global__ void __launch_bounds__(128) k_ln_bwd(const float* __restrict__ dy, const bf16* __restrict__ s, const uint8_t* __restrict__ mask,
                                                const float* __restrict__ w, const float* __restrict__ mean, const float* __restrict__ rstd, int D,
                                                bf16* __restrict__ ds) {
  __shared__ float sh[4];
  const long row = blockIdx.x;
  const int nch = D / 8;
  const float m = mask[row] ? 1.f : 0.f, mu = mean[row], r = rstd[row];
  float g[LNC][8], xh[LNC][8];
  float a = 0.f, c = 0.f;
#pragma unroll
  for (int i = 0; i < LNC; i++) {
    const int ch = threadIdx.x + 128 * i;
    if (ch < nch) {
      ld8(s + row * D + ch * 8, xh[i]);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        xh[i][k] = (xh[i][k] * m - mu) * r;
        g[i][k] = dy[row * D + ch * 8 + k] * w[ch * 8 + k];
        a += g[i][k]; c += g[i][k] * xh[i][k];
      }
    }
  }
  a = bsum128(a, sh) / (float)D;
  c = bsum128(c, sh) / (float)D;
#pragma unroll
  for (int i = 0; i < LNC; i++) {
    const int ch = threadIdx.x + 128 * i;
    if (ch < nch) {
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = m * r * (g[i][k] - a - xh[i][k] * c);
      st8(ds + row * D + ch * 8, o);
    }
  }
}
// grid (D / 32, RS), 256 threads = 32 columns x 8 row lanes; part [RS][2][D]: (dw, db) of the row split
__global__ void __launch_bounds__(256) k_ln_cols(const float* __restrict__ dy, const bf16* __restrict__ s, const uint8_t* __restrict__ mask,
                                                 const float* __restrict__ mean, const float* __restrict__ rstd, long M, int D, float* __restrict__ part) {
  __shared__ float red[2][8][33];
  const int cx = threadIdx.x & 31, ry = threadIdx.x >> 5, c = blockIdx.x * 32 + cx, rs = blockIdx.y, RS = gridDim.y;
  const long per = (M + RS - 1) / RS, r0 = rs * per, r1 = min(M, r0 + per);
  float sw = 0.f, sb = 0.f;
  if (c < D)
    for (long row = r0 + ry; row < r1; row += 8) {
      const float d = dy[row * D + c];
      const float xh = (__bfloat162float(s[row * D + c]) * (mask[row] ? 1.f : 0.f) - mean[row]) * rstd[row];
      sw += d * xh; sb += d;
    }
  red[0][ry][cx] = sw; red[1][ry][cx] = sb;
  __syncthreads();
  if (ry < 2 && c < D) {
    float t = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) t += red[ry][j][cx];
    part[((long)rs * 2 + ry) * D + c] = t;
  }
}
__global__ void k_ln_cols_fin(const float* __restrict__ part, int RS, int D, float* __restrict__ dw, float* __restrict__ db, int add) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  float a = 0.f, b = 0.f;
  for (int i = 0; i < RS; i++) { a += part[((long)i * 2) * D + c]; b += part[((long)i * 2 + 1) * D + c]; }
  dw[c] = (add & 1) ? dw[c] + a : a;
  db[c] = (add & 2) ? db[c] + b : b;
}
// -> {y bf16 [M, D], mean [M], rstd [M]}
std::vector<at::Tensor> ln_fwd(at::Tensor s, at::Tensor mask, at::Tensor w, at::Tensor b, double eps) {
  TORCH_CHECK(s.scalar_type() == at::kBFloat16 && s.is_contiguous() && s.dim() == 2 && s.size(1) % 8 == 0 && s.size(1) <= 8 * 128 * LNC);
  const long M = s.size(0); const int D = (int)s.size(1);
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == M);
  TORCH_CHECK(w.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat && w.numel() == D && b.numel() == D && w.is_contiguous() && b.is_contiguous());
  auto y = at::empty_like(s);
  auto mean = at::empty({M}, w.options()), rstd = at::empty({M}, w.options());
  if (M > 0)
    k_ln_fwd<<<(unsigned)M, 128, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const bf16*>(s.data_ptr()),
        reinterpret_cast<const uint8_t*>(mask.data_ptr()), w.data_ptr<float>(), b.data_ptr<float>(), D, (float)eps,
        reinterpret_cast<bf16*>(y.data_ptr()), mean.data_ptr<float>(), rstd.data_ptr<float>());
  return {y, mean, rstd};
}
// dy fp32 [M, D]; dw / db: fp32 [D] to write (add bit 0 / 1: add into); -> ds bf16 [M, D]
at::Tensor ln_bwd(at::Tensor dy, at::Tensor s, at::Tensor mask, at::Tensor w, at::Tensor mean, at::Tensor rstd, at::Tensor dw, at::Tensor db,
                  int64_t add) {
  const long M = s.size(0); const int D = (int)s.size(1);
  TORCH_CHECK(dy.scalar_type() == at::kFloat && dy.is_contiguous() && dy.numel() == M * D);
  TORCH_CHECK(dw.scalar_type() == at::kFloat && db.scalar_type() == at::kFloat && dw.is_contiguous() && db.is_contiguous() && dw.numel() == D && db.numel() == D);
  auto ds = at::empty_like(s);
  auto st = at::cuda::getCurrentCUDAStream();
  const int RS = 32;
  auto part = at::empty({RS, 2, D}, dy.options());
  if (M > 0)
    k_ln_bwd<<<(unsigned)M, 128, 0, st>>>(dy.data_ptr<float>(), reinterpret_cast<const bf16*>(s.data_ptr()), reinterpret_cast<const uint8_t*>(mask.data_ptr()),
                                         w.data_ptr<float>(), mean.data_ptr<float>(), rstd.data_ptr<float>(), D, reinterpret_cast<bf16*>(ds.data_ptr()));
  k_ln_cols<<<dim3((unsigned)((D + 31) / 32), RS), 256, 0, st>>>(dy.data_ptr<float>(), reinterpret_cast<const bf16*>(s.data_ptr()),
      reinterpret_cast<const uint8_t*>(mask.data_ptr()), mean.data_ptr<float>(), rstd.data_ptr<float>(), M, D, part.data_ptr<float>());
  k_ln_cols_fin<<<(D + 127) / 128, 128, 0, st>>>(part.data_ptr<float>(), RS, D, dw.data_ptr<float>(), db.data_ptr<float>(), (int)add);
  return ds;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Upstream ``align_chirality`` (the packed chirality vectors oriented / moved to the noisy CA state) without its host round trips: one
// thread per vector slot (b, n, s). A slot with owner o >= 0 (o = anchor token * S + source block) whose owner frame is active
// (frames[b, o / S, o % S, 0] >= 0 and the anchor token real) is turned by that frame's proper rotation (rotate) and moved by its noisy
// origin (translate); other slots keep their vector; padding is zero. The frame's rotation, as upstream: origin = mean of the noisy CA of
// its two origin atoms, per neighbour k (frames[..., 2 + k], -1: absent) the supplied vector of that neighbour's slot and the unit noisy
// direction from the origin; H = sum_k supplied_k^T noisy_k; R maximises tr(R^T H) over proper rotations. Upstream takes R from an SVD of
// H (fp32); here from Horn's quaternion (the top eigenvector of the 4x4 symmetric form of H, fp64 Jacobi): the same R wherever the optimum
// is unique (upstream: "an arbitrary optimum when non-unique"). Upstream's input checks (frames on padding, non-finite vectors) read the
// device back; they are not made here.
#define CHIR_K 6
DEVI long wrap(long i, long n) { return i < 0 ? i + n : i; }
__device__ void horn_rotation(const double H[3][3], float R[3][3]) {
  const double Sxx = H[0][0], Sxy = H[0][1], Sxz = H[0][2], Syx = H[1][0], Syy = H[1][1], Syz = H[1][2], Szx = H[2][0], Szy = H[2][1], Szz = H[2][2];
  double A[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                    {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                    {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                    {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
  double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int sweep = 0; sweep < 30; sweep++) {
    double off = 0.0;
    for (int p = 0; p < 4; p++) for (int q = p + 1; q < 4; q++) off += A[p][q] * A[p][q];
    if (off < 1e-30) break;
    for (int p = 0; p < 4; p++) {
      for (int q = p + 1; q < 4; q++) {
        if (fabs(A[p][q]) < 1e-300) continue;
        const double theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 4; k++) {   // A <- J^T A J
          const double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 4; k++) {
          const double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 4; k++) {
          const double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 4; i++) if (A[i][i] > A[best][best]) best = i;
  double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
  const double nq = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
  q0 /= nq; q1 /= nq; q2 /= nq; q3 /= nq;
  // column-vector rotation M (maximises sum q_k^T M p_k = tr(M H)); upstream's row-vector rotation is R = M^T
  const double M[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                          {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                          {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = (float)M[j][i];
}
__global__ void k_align_chirality(const float* __restrict__ chir, const float* __restrict__ xt, const uint8_t* __restrict__ valid,
                                  const int64_t* __restrict__ frames, const int64_t* __restrict__ owners, int B, int N, int S, int FW,
                                  int rotate, int translate, float* __restrict__ out) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long)B * N * S) return;
  const int s = (int)(t % S);
  const long bn = t / S;
  const int b = (int)(bn / N);
  const float* v = chir + t * 3;
  float o[3] = {v[0], v[1], v[2]};
  const int64_t own = owners[t];
  if (own >= 0) {
    const long ci = own / S, blk = own % S;
    const int64_t* f = frames + (((long)b * N + ci) * S + blk) * FW;
    if (ci < N && f[0] >= 0 && valid[(long)b * N + ci]) {
      const float* xb = xt + (long)b * N * 3;
      const long o0 = wrap(f[0], N), o1 = wrap(f[1], N);
      float org[3];
      for (int i = 0; i < 3; i++) org[i] = (xb[o0 * 3 + i] + xb[o1 * 3 + i]) / 2.f;
      if (rotate) {
        double H[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int k = 0; k < FW - 2 && k < CHIR_K; k++) {
          const int64_t nb = f[2 + k];
          if (nb < 0) continue;
          const float* sv = chir + (((long)b * N + nb) * S + blk) * 3;
          float d[3], nrm = 0.f;
          for (int i = 0; i < 3; i++) { d[i] = xb[nb * 3 + i] - org[i]; nrm += d[i] * d[i]; }
          nrm = fmaxf(sqrtf(nrm), 1e-8f);
          for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) H[i][j] += (double)sv[i] * (double)(d[j] / nrm);
        }
        float R[3][3];
        horn_rotation(H, R);
        float y[3];
        for (int j = 0; j < 3; j++) y[j] = v[0] * R[0][j] + v[1] * R[1][j] + v[2] * R[2][j];
        o[0] = y[0]; o[1] = y[1]; o[2] = y[2];
      }
      if (translate) for (int i = 0; i < 3; i++) o[i] += org[i];
    }
  }
  const float keep = valid[bn] ? 1.f : 0.f;
  float* w = out + t * 3;
  for (int i = 0; i < 3; i++) w[i] = o[i] * keep;
}
// chir [B, N, 3 S] fp32, xt [B, N, 3] fp32, valid [B, N] bool, frames [B, N, S, FW] int64, owners [B, N, S] int64 -> [B, N, 3 S] fp32
at::Tensor align_chirality(at::Tensor chir, at::Tensor xt, at::Tensor valid, at::Tensor frames, at::Tensor owners, bool rotate, bool translate) {
  TORCH_CHECK(chir.scalar_type() == at::kFloat && xt.scalar_type() == at::kFloat && chir.is_contiguous() && xt.is_contiguous());
  TORCH_CHECK(valid.scalar_type() == at::kBool && valid.is_contiguous() && frames.scalar_type() == at::kLong && owners.scalar_type() == at::kLong);
  TORCH_CHECK(frames.is_contiguous() && owners.is_contiguous() && frames.dim() == 4 && frames.size(-1) <= CHIR_K + 2);
  const int B = (int)chir.size(0), N = (int)chir.size(1), S = (int)(chir.size(2) / 3), FW = (int)frames.size(-1);
  TORCH_CHECK(chir.size(2) == 3 * S && frames.size(2) == S && owners.numel() == (long)B * N * S && xt.numel() == (long)B * N * 3);
  auto out = at::empty_like(chir);
  const long n = (long)B * N * S;
  if (n > 0)
    k_align_chirality<<<(unsigned)((n + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(chir.data_ptr<float>(), xt.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(valid.data_ptr()), frames.data_ptr<int64_t>(), owners.data_ptr<int64_t>(), B, N, S, FW,
        (int)rotate, (int)translate, out.data_ptr<float>());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("align_chirality", &align_chirality);
  m.def("ln_fwd", &ln_fwd);
  m.def("ln_bwd", &ln_bwd);
  m.def("assemble", &assemble);
  m.def("emb_grad", &emb_grad);
  m.def("cast_pad", &cast_pad);
  m.def("swiglu_fwd", &swiglu_fwd);
  m.def("swiglu_bwd", &swiglu_bwd);
}
