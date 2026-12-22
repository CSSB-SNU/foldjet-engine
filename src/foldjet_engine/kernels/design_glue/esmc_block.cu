// ESM-C transformer block glue of the design models' masked-LM gradient (family ``design_glue``, extension ``design_glue_esmc_v1``).
//
// One LayerNorm row per CTA (D = 8 * blockDim.x elements, one 16-byte bf16 vector per thread, fp32 statistics and fp32 math, bf16 storage), so the
// fp32 casts, LayerNorms, residual adds / scalings, split-and-cat copies and rotary statements around the block's four GEMMs are one launch each, forward and
// backward (the LM gradient needs the input gradient only: the weights are frozen):
//
//   add_ln_fwd : x2 = bf(x + bf(a * (1 / s)))   (the block's residual add; absent for the first LayerNorm of the stack)
//                xn = bf(LayerNorm(x2) * w + b)  (the GEMM input) ; the row mean / rstd are kept for the backward
//   ln_bwd     : dx = bf(bf(LayerNorm backward) + dres) ; da = bf(dx * (1 / s))     (the residual path's gradient and the branch's)
//   qkr_fwd    : q, k = bf(LayerNorm(raw q / k) * w) (the QK norm), rotated (half-split rotary, the bf16 statements of
//                ``foldjet.modules.esmc.modeling._apply_rotary_emb_torch`` incl. their intermediate roundings), v copied: [M, 3D] -> three [M, D]
//   qkr_bwd    : the inverse for the input gradient: rotary backward, QK-norm backward, dq / dk / dv written as one [M, 3D] row
//
// Roundings follow the bf16 torch statements these replace (fp32 LayerNorm output cast to bf16 before the GEMM / the rotary; bf16 residual stream), except
// that each LayerNorm backward plus residual add rounds once.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float rb(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ void load8(const bf16* p, float* o) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    o[2 * i] = f.x;
    o[2 * i + 1] = f.y;
  }
}
__device__ __forceinline__ void load8(const float* p, float* o) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void store8(bf16* p, const float* v) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}

// sum of N values over the block (blockDim.x a multiple of 32, <= 1024)
template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N], float* sm) {
#pragma unroll
  for (int k = 0; k < N; ++k)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < N; ++k) sm[w * N + k] = v[k];
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < N; ++k) {
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sm[i * N + k];
    v[k] = s;
  }
  __syncthreads();
}

constexpr int MAXD = 4096;

template <typename W, bool ADD, bool BIAS>
__global__ void add_ln_fwd_k(const bf16* __restrict__ x, const bf16* __restrict__ a, const W* __restrict__ w, const W* __restrict__ b, bf16* __restrict__ xo,
                             bf16* __restrict__ xn, float* __restrict__ mean_o, float* __restrict__ rstd_o, int D, float inv_s, float eps) {
  __shared__ float sm[32 * 2];
  const long base = (long)blockIdx.x * D + threadIdx.x * 8;
  float xv[8];
  load8(x + base, xv);
  if (ADD) {
    float av[8];
    load8(a + base, av);
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = rb(xv[i] + rb(av[i] * inv_s));
    store8(xo + base, xv);
  }
  float s[1] = {0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) s[0] += xv[i];
  block_sum<1>(s, sm);
  const float mean = s[0] / D;
  float q[1] = {0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) q[0] += (xv[i] - mean) * (xv[i] - mean);
  block_sum<1>(q, sm);
  const float rstd = rsqrtf(q[0] / D + eps);
  float wv[8], bv[8];
  load8(w + threadIdx.x * 8, wv);
  if (BIAS) load8(b + threadIdx.x * 8, bv);
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = (xv[i] - mean) * rstd * wv[i] + (BIAS ? bv[i] : 0.f);
  store8(xn + base, y);
  if (threadIdx.x == 0) {
    mean_o[blockIdx.x] = mean;
    rstd_o[blockIdx.x] = rstd;
  }
}

template <typename W, bool RES, bool DA>
__global__ void ln_bwd_k(const bf16* __restrict__ dxn, const bf16* __restrict__ xo, const float* __restrict__ mean_i, const float* __restrict__ rstd_i,
                         const W* __restrict__ w, const bf16* __restrict__ dres, bf16* __restrict__ dx, bf16* __restrict__ da, int D, float inv_s) {
  __shared__ float sm[32 * 2];
  const long base = (long)blockIdx.x * D + threadIdx.x * 8;
  const float mean = mean_i[blockIdx.x], rstd = rstd_i[blockIdx.x];
  float gv[8], xv[8], wv[8];
  load8(dxn + base, gv);
  load8(xo + base, xv);
  load8(w + threadIdx.x * 8, wv);
  float r[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xv[i] = (xv[i] - mean) * rstd;  // xhat
    gv[i] *= wv[i];
    r[0] += gv[i];
    r[1] += gv[i] * xv[i];
  }
  block_sum<2>(r, sm);
  const float m1 = r[0] / D, m2 = r[1] / D;
  float o[8];
  if (RES) load8(dres + base, o);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float d = rb(rstd * (gv[i] - m1 - xv[i] * m2));
    o[i] = RES ? d + o[i] : d;
  }
  store8(dx + base, o);
  if (DA) {
    float t[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = rb(o[i]) * inv_s;
    store8(da + base, t);
  }
}

// ----------------------------------------------------------------------------------------------------------------------------------------------
// QK norm + rotary, one row (token) per CTA.  Dh = head width (the rotary pairs i and i + Dh / 2 of a head).

template <typename W>
__global__ void qkr_fwd_k(const bf16* __restrict__ qkv, const W* __restrict__ wq, const W* __restrict__ wk, const bf16* __restrict__ cs, const bf16* __restrict__ sn,
                          bf16* __restrict__ qo, bf16* __restrict__ ko, bf16* __restrict__ vo, float* __restrict__ st, int M, int S, int D, int Dh, float eps) {
  __shared__ float sm[32 * 2];
  __shared__ bf16 sq[MAXD], sk[MAXD];
  const int row = blockIdx.x, e0 = threadIdx.x * 8;
  const bf16* r = qkv + (long)row * 3 * D;
  float qv[8], kv[8];
  load8(r + e0, qv);
  load8(r + D + e0, kv);
  {
    float v[8];
    load8(r + 2 * D + e0, v);
    store8(vo + (long)row * D + e0, v);
  }
  float s[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s[0] += qv[i];
    s[1] += kv[i];
  }
  block_sum<2>(s, sm);
  const float mq = s[0] / D, mk = s[1] / D;
  float q[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q[0] += (qv[i] - mq) * (qv[i] - mq);
    q[1] += (kv[i] - mk) * (kv[i] - mk);
  }
  block_sum<2>(q, sm);
  const float rq = rsqrtf(q[0] / D + eps), rk = rsqrtf(q[1] / D + eps);
  float wqv[8], wkv[8];
  load8(wq + e0, wqv);
  load8(wk + e0, wkv);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sq[e0 + i] = __float2bfloat16_rn((qv[i] - mq) * rq * wqv[i]);
    sk[e0 + i] = __float2bfloat16_rn((kv[i] - mk) * rk * wkv[i]);
  }
  if (threadIdx.x == 0) {
    st[row] = mq;
    st[M + row] = rq;
    st[2 * M + row] = mk;
    st[3 * M + row] = rk;
  }
  __syncthreads();
  const int half = Dh >> 1, l = row % S;
  for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) {
    const int h = p / half, i = p - h * half, i1 = h * Dh + i, i2 = i1 + half;
    const float c = __bfloat162float(cs[l * half + i]), sv = __bfloat162float(sn[l * half + i]);
    float x1 = __bfloat162float(sq[i1]), x2 = __bfloat162float(sq[i2]);
    qo[(long)row * D + i1] = __float2bfloat16_rn(rb(x1 * c) + rb(-x2 * sv));
    qo[(long)row * D + i2] = __float2bfloat16_rn(rb(x2 * c) + rb(x1 * sv));
    x1 = __bfloat162float(sk[i1]);
    x2 = __bfloat162float(sk[i2]);
    ko[(long)row * D + i1] = __float2bfloat16_rn(rb(x1 * c) + rb(-x2 * sv));
    ko[(long)row * D + i2] = __float2bfloat16_rn(rb(x2 * c) + rb(x1 * sv));
  }
}

template <typename W>
__global__ void qkr_bwd_k(const bf16* __restrict__ dq, const bf16* __restrict__ dk, const bf16* __restrict__ dv, long sqb, long sqs, long skb, long sks, long svb, long svs,
                          const bf16* __restrict__ qkv, const float* __restrict__ st, const W* __restrict__ wq, const W* __restrict__ wk, const bf16* __restrict__ cs,
                          const bf16* __restrict__ sn, bf16* __restrict__ dqkv, int M, int S, int D, int Dh) {
  __shared__ float sm[32 * 4];
  __shared__ bf16 sq[MAXD], sk[MAXD];
  const int row = blockIdx.x, e0 = threadIdx.x * 8, b = row / S, l = row - b * S;
  const bf16* gq = dq + b * sqb + l * sqs;
  const bf16* gk = dk + b * skb + l * sks;
  const int half = Dh >> 1;
  for (int p = threadIdx.x; p < (D >> 1); p += blockDim.x) {
    const int h = p / half, i = p - h * half, i1 = h * Dh + i, i2 = i1 + half;
    const float c = __bfloat162float(cs[l * half + i]), sv = __bfloat162float(sn[l * half + i]);
    float g1 = __bfloat162float(gq[i1]), g2 = __bfloat162float(gq[i2]);
    sq[i1] = __float2bfloat16_rn(rb(g1 * c) + rb(g2 * sv));
    sq[i2] = __float2bfloat16_rn(rb(g2 * c) - rb(g1 * sv));
    g1 = __bfloat162float(gk[i1]);
    g2 = __bfloat162float(gk[i2]);
    sk[i1] = __float2bfloat16_rn(rb(g1 * c) + rb(g2 * sv));
    sk[i2] = __float2bfloat16_rn(rb(g2 * c) - rb(g1 * sv));
  }
  {
    float v[8];
    load8(dv + b * svb + l * svs + e0, v);
    store8(dqkv + (long)row * 3 * D + 2 * D + e0, v);
  }
  __syncthreads();
  const bf16* r = qkv + (long)row * 3 * D;
  float xq[8], xk[8], gqv[8], gkv[8], wqv[8], wkv[8];
  load8(r + e0, xq);
  load8(r + D + e0, xk);
  load8(wq + e0, wqv);
  load8(wk + e0, wkv);
  const float mq = st[row], rq = st[M + row], mk = st[2 * M + row], rk = st[3 * M + row];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xq[i] = (xq[i] - mq) * rq;
    xk[i] = (xk[i] - mk) * rk;
    gqv[i] = __bfloat162float(sq[e0 + i]) * wqv[i];
    gkv[i] = __bfloat162float(sk[e0 + i]) * wkv[i];
    acc[0] += gqv[i];
    acc[1] += gqv[i] * xq[i];
    acc[2] += gkv[i];
    acc[3] += gkv[i] * xk[i];
  }
  block_sum<4>(acc, sm);
  float oq[8], ok[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    oq[i] = rq * (gqv[i] - acc[0] / D - xq[i] * acc[1] / D);
    ok[i] = rk * (gkv[i] - acc[2] / D - xk[i] * acc[3] / D);
  }
  store8(dqkv + (long)row * 3 * D + e0, oq);
  store8(dqkv + (long)row * 3 * D + D + e0, ok);
}

// SwiGLU, eight columns per thread: out = bf(bf(silu(x1)) * x2) of h [R, 2F]; the backward as the torch autograd of those statements (the arithmetic of
// ``swiglu_k`` / ``swiglu_bwd_k`` in design_glue.cu, bit-equal; only the access is vectorised).
__global__ void swiglu_v_k(const bf16* __restrict__ h, bf16* __restrict__ out, long n8, int F) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n8) return;
  const long e = t * 8, r = e / F;
  const int c = (int)(e - r * F);
  float x1[8], x2[8], o[8];
  load8(h + r * 2 * F + c, x1);
  load8(h + r * 2 * F + F + c, x2);
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = rb(x1[i] / (1.0f + expf(-x1[i]))) * x2[i];
  store8(out + e, o);
}
__global__ void swiglu_v_bwd_k(const bf16* __restrict__ g, const bf16* __restrict__ h, bf16* __restrict__ dh, long n8, int F) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n8) return;
  const long e = t * 8, r = e / F;
  const int c = (int)(e - r * F);
  float x1[8], x2[8], gv[8], d1[8], d2[8];
  load8(h + r * 2 * F + c, x1);
  load8(h + r * 2 * F + F + c, x2);
  load8(g + e, gv);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float s = rb(x1[i] / (1.0f + expf(-x1[i])));
    const float da = rb(gv[i] * x2[i]);
    const float sg = 1.0f / (1.0f + expf(-x1[i]));
    d1[i] = da * sg * (1.0f + x1[i] * (1.0f - sg));
    d2[i] = gv[i] * s;
  }
  store8(dh + r * 2 * F + c, d1);
  store8(dh + r * 2 * F + F + c, d2);
}

inline const bf16* bfp(const at::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr()); }
inline bf16* bfp_m(at::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
inline void check_row(const at::Tensor& t, const char* name, int64_t D) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous() && t.size(-1) == D, name, ": bf16 contiguous [.., D]");
}
inline void check_w(const at::Tensor& w, int64_t D, const char* name) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == D && (w.scalar_type() == at::kBFloat16 || w.scalar_type() == at::kFloat), name, ": bf16 / fp32 [D]");
}
inline void check_d(int64_t D) { TORCH_CHECK(D % 256 == 0 && D <= MAXD, "D must be a multiple of 256 and <= ", MAXD); }

}  // namespace

// x [M, D] bf16; a [M, D] bf16 or None; w, b [D]; returns (xo, xn, mean, rstd); xo is x2 when a is given, else an empty tensor.
std::vector<at::Tensor> add_ln_fwd(const at::Tensor& x, const c10::optional<at::Tensor>& a, const at::Tensor& w, const c10::optional<at::Tensor>& b, double scale, double eps) {
  const int64_t D = x.size(-1), M = x.numel() / D;
  check_d(D);
  check_row(x, "add_ln_fwd x", D);
  check_w(w, D, "add_ln_fwd w");
  const c10::cuda::CUDAGuard guard(x.device());
  auto xn = at::empty_like(x);
  auto mean = at::empty({M}, x.options().dtype(at::kFloat)), rstd = at::empty({M}, x.options().dtype(at::kFloat));
  auto xo = a.has_value() ? at::empty_like(x) : at::empty({0}, x.options());
  const bf16* ap = nullptr;
  if (a.has_value()) {
    check_row(*a, "add_ln_fwd a", D);
    TORCH_CHECK(a->numel() == x.numel(), "add_ln_fwd: a and x differ in size");
    ap = bfp(*a);
  }
  const float inv_s = 1.0f / (float)scale;
  const int thr = D / 8;
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = w.scalar_type() == at::kFloat;
#define LAUNCH(W, ADD, BIAS)                                                                                                                                  \
  add_ln_fwd_k<W, ADD, BIAS><<<M, thr, 0, st>>>(bfp(x), ap, reinterpret_cast<const W*>(w.data_ptr()), BIAS ? reinterpret_cast<const W*>(b->data_ptr()) : nullptr, \
                                                 ADD ? bfp_m(xo) : nullptr, bfp_m(xn), mean.data_ptr<float>(), rstd.data_ptr<float>(), (int)D, inv_s, (float)eps)
  if (b.has_value()) {
    check_w(*b, D, "add_ln_fwd b");
    TORCH_CHECK(b->scalar_type() == w.scalar_type(), "add_ln_fwd: w and b dtypes differ");
  }
  const bool bias = b.has_value(), add = a.has_value();
  if (f32) {
    if (add) { if (bias) LAUNCH(float, true, true); else LAUNCH(float, true, false); }
    else { if (bias) LAUNCH(float, false, true); else LAUNCH(float, false, false); }
  } else {
    if (add) { if (bias) LAUNCH(bf16, true, true); else LAUNCH(bf16, true, false); }
    else { if (bias) LAUNCH(bf16, false, true); else LAUNCH(bf16, false, false); }
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {xo, xn, mean, rstd};
}

// dxn, xo [M, D] bf16; dres [M, D] bf16 or None; returns (dx, da) (da empty unless want_da)
std::vector<at::Tensor> ln_bwd(const at::Tensor& dxn, const at::Tensor& xo, const at::Tensor& mean, const at::Tensor& rstd, const at::Tensor& w, const c10::optional<at::Tensor>& dres,
                               double scale, bool want_da) {
  const int64_t D = xo.size(-1), M = xo.numel() / D;
  check_d(D);
  check_row(dxn, "ln_bwd dxn", D);
  check_row(xo, "ln_bwd xo", D);
  check_w(w, D, "ln_bwd w");
  const c10::cuda::CUDAGuard guard(xo.device());
  auto dx = at::empty_like(xo);
  auto da = want_da ? at::empty_like(xo) : at::empty({0}, xo.options());
  const bf16* rp = nullptr;
  if (dres.has_value()) {
    check_row(*dres, "ln_bwd dres", D);
    rp = bfp(*dres);
  }
  const float inv_s = 1.0f / (float)scale;
  const int thr = D / 8;
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = w.scalar_type() == at::kFloat, res = dres.has_value();
#define LAUNCH(W, RES, DA)                                                                                                                                    \
  ln_bwd_k<W, RES, DA><<<M, thr, 0, st>>>(bfp(dxn), bfp(xo), mean.data_ptr<float>(), rstd.data_ptr<float>(), reinterpret_cast<const W*>(w.data_ptr()), rp, bfp_m(dx), \
                                          DA ? bfp_m(da) : nullptr, (int)D, inv_s)
  if (f32) {
    if (res) { if (want_da) LAUNCH(float, true, true); else LAUNCH(float, true, false); }
    else { if (want_da) LAUNCH(float, false, true); else LAUNCH(float, false, false); }
  } else {
    if (res) { if (want_da) LAUNCH(bf16, true, true); else LAUNCH(bf16, true, false); }
    else { if (want_da) LAUNCH(bf16, false, true); else LAUNCH(bf16, false, false); }
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dx, da};
}

// qkv [M, 3D] bf16; cos, sin [>= S, Dh / 2] bf16; returns (q, k, v [M, D] bf16, stats [4, M] fp32)
std::vector<at::Tensor> qkr_fwd(const at::Tensor& qkv, const at::Tensor& wq, const at::Tensor& wk, const at::Tensor& cos, const at::Tensor& sin, int64_t S, int64_t Dh, double eps) {
  const int64_t D = qkv.size(-1) / 3, M = qkv.numel() / (3 * D);
  check_d(D);
  check_row(qkv, "qkr_fwd qkv", 3 * D);
  check_w(wq, D, "qkr_fwd wq");
  check_w(wk, D, "qkr_fwd wk");
  TORCH_CHECK(wq.scalar_type() == wk.scalar_type() && M % S == 0 && D % Dh == 0 && Dh % 2 == 0, "qkr_fwd: shapes");
  TORCH_CHECK(cos.scalar_type() == at::kBFloat16 && cos.is_contiguous() && cos.size(0) >= S && cos.size(1) == Dh / 2 && sin.sizes() == cos.sizes() && sin.is_contiguous(), "qkr_fwd: tables");
  const c10::cuda::CUDAGuard guard(qkv.device());
  auto q = at::empty({M, D}, qkv.options()), k = at::empty({M, D}, qkv.options()), v = at::empty({M, D}, qkv.options());
  auto stats = at::empty({4, M}, qkv.options().dtype(at::kFloat));
  auto st = at::cuda::getCurrentCUDAStream();
  if (wq.scalar_type() == at::kFloat)
    qkr_fwd_k<float><<<M, D / 8, 0, st>>>(bfp(qkv), reinterpret_cast<const float*>(wq.data_ptr()), reinterpret_cast<const float*>(wk.data_ptr()), bfp(cos), bfp(sin), bfp_m(q), bfp_m(k),
                                          bfp_m(v), stats.data_ptr<float>(), (int)M, (int)S, (int)D, (int)Dh, (float)eps);
  else
    qkr_fwd_k<bf16><<<M, D / 8, 0, st>>>(bfp(qkv), reinterpret_cast<const bf16*>(wq.data_ptr()), reinterpret_cast<const bf16*>(wk.data_ptr()), bfp(cos), bfp(sin), bfp_m(q), bfp_m(k),
                                         bfp_m(v), stats.data_ptr<float>(), (int)M, (int)S, (int)D, (int)Dh, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, k, v, stats};
}

// dq, dk, dv: [B, S, D] bf16 (any batch / position strides, last dim contiguous); returns dqkv [B * S, 3D]
at::Tensor qkr_bwd(const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv, const at::Tensor& qkv, const at::Tensor& stats, const at::Tensor& wq, const at::Tensor& wk,
                   const at::Tensor& cos, const at::Tensor& sin, int64_t S, int64_t Dh) {
  const int64_t D = qkv.size(-1) / 3, M = qkv.numel() / (3 * D);
  check_d(D);
  check_row(qkv, "qkr_bwd qkv", 3 * D);
  for (const at::Tensor* t : {&dq, &dk, &dv})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->dim() == 3 && t->size(0) * t->size(1) == M && t->size(1) == S && t->size(2) == D && t->stride(2) == 1 && t->stride(0) % 8 == 0 && t->stride(1) % 8 == 0 && (reinterpret_cast<uintptr_t>(t->data_ptr()) % 16) == 0,
                "qkr_bwd: grads must be bf16 [B, S, D] with a contiguous last dim");
  TORCH_CHECK(wq.scalar_type() == wk.scalar_type() && stats.is_contiguous() && stats.numel() == 4 * M, "qkr_bwd: shapes");
  const c10::cuda::CUDAGuard guard(qkv.device());
  auto dqkv = at::empty({M, 3 * D}, qkv.options());
  auto st = at::cuda::getCurrentCUDAStream();
  if (wq.scalar_type() == at::kFloat)
    qkr_bwd_k<float><<<M, D / 8, 0, st>>>(bfp(dq), bfp(dk), bfp(dv), dq.stride(0), dq.stride(1), dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1), bfp(qkv), stats.data_ptr<float>(),
                                          reinterpret_cast<const float*>(wq.data_ptr()), reinterpret_cast<const float*>(wk.data_ptr()), bfp(cos), bfp(sin), bfp_m(dqkv), (int)M, (int)S,
                                          (int)D, (int)Dh);
  else
    qkr_bwd_k<bf16><<<M, D / 8, 0, st>>>(bfp(dq), bfp(dk), bfp(dv), dq.stride(0), dq.stride(1), dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1), bfp(qkv), stats.data_ptr<float>(),
                                         reinterpret_cast<const bf16*>(wq.data_ptr()), reinterpret_cast<const bf16*>(wk.data_ptr()), bfp(cos), bfp(sin), bfp_m(dqkv), (int)M, (int)S, (int)D,
                                         (int)Dh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dqkv;
}

at::Tensor swiglu_v(const at::Tensor& h) {
  TORCH_CHECK(h.is_cuda() && h.is_contiguous() && h.scalar_type() == at::kBFloat16 && h.size(-1) % 16 == 0, "swiglu_v: bf16 contiguous [.., 2F], F % 8 == 0");
  const int F = h.size(-1) / 2;
  const long rows = h.numel() / (2 * F), n8 = rows * F / 8;
  const c10::cuda::CUDAGuard guard(h.device());
  auto sizes = h.sizes().vec();
  sizes.back() = F;
  auto out = at::empty(sizes, h.options());
  swiglu_v_k<<<(n8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(bfp(h), bfp_m(out), n8, F);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor swiglu_v_bwd(const at::Tensor& g, const at::Tensor& h) {
  TORCH_CHECK(g.is_contiguous() && h.is_contiguous() && h.scalar_type() == at::kBFloat16 && g.scalar_type() == at::kBFloat16 && h.size(-1) % 16 == 0, "swiglu_v_bwd: contiguous bf16");
  const int F = h.size(-1) / 2;
  const long rows = h.numel() / (2 * F), n8 = rows * F / 8;
  const c10::cuda::CUDAGuard guard(h.device());
  auto dh = at::empty_like(h);
  swiglu_v_bwd_k<<<(n8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(bfp(g), bfp(h), bfp_m(dh), n8, F);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dh;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("swiglu_v", &swiglu_v, "ESM-C SwiGLU, bf16, vectorised (bit-equal to design_glue.swiglu)");
  m.def("swiglu_v_bwd", &swiglu_v_bwd, "backward of swiglu_v");
  m.def("add_ln_fwd", &add_ln_fwd, "ESM-C block: residual add (optional) + LayerNorm, one launch");
  m.def("ln_bwd", &ln_bwd, "LayerNorm input gradient + residual-path gradient, one launch");
  m.def("qkr_fwd", &qkr_fwd, "ESM-C block: QK LayerNorm + rotary + v copy");
  m.def("qkr_bwd", &qkr_bwd, "ESM-C block: input gradient of qkr_fwd");
}
