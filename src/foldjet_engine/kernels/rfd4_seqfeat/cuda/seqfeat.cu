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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("assemble", &assemble);
  m.def("emb_grad", &emb_grad);
  m.def("cast_pad", &cast_pad);
  m.def("swiglu_fwd", &swiglu_fwd);
  m.def("swiglu_bwd", &swiglu_bwd);
}
