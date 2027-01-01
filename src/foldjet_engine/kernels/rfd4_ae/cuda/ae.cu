// ae.cu -- RFD4-Proteina frozen AE encoder (12 x MultiheadAttnAndTransition, norm type "layer_norm", no pair bias), eval only, H100.
//
// The eval-only LayerNorm sibling of kernels/rfd4_token/cuda/tok.cu (whose attention helpers attn_core.cuh it includes):
//   row kernels, one warp per 768-wide row (every global load of the row issued before the first reduction, fp32 math, two-pass
//   mean / variance, bf16 storage) fusing every LayerNorm / modulation / mask / gate / residual of the block;
//   the cond LayerNorms of all the blocks' AdaLNs in one pass (C = 128);
//   the mask-only attention core (mma.sync, head 64): the upstream mask-only bias (-1e4 on masked keys) as a per-key additive term.
// No backward: the AE is frozen and runs under no_grad. Fixed-order sums only: bitwise repeatable.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

constexpr float LOG2E = 1.4426950408889634f;

DEVI void cvt8(const uint4& u, float* v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
}
DEVI void ld8(const bf16* p, float* v) { cvt8(*reinterpret_cast<const uint4*>(p), v); }
DEVI uint4 pk8(const float* v) {
  uint4 u; __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return u;
}
DEVI void st8(bf16* p, const float* v) { *reinterpret_cast<uint4*>(p) = pk8(v); }
DEVI void ld8f(const float* p, float* v) {
  float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
DEVI float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200   // B200 (sm_100 / sm_103 / sm_110): the exact division its tokens hold
DEVI float sigm(float a) { return 1.f / (1.f + __expf(-a)); }
#else
DEVI float sigm(float a) { return __fdividef(1.f, 1.f + __expf(-a)); }
#endif

#define ROW const int row = blockIdx.x * 4 + (threadIdx.x >> 5)
#define LANE (threadIdx.x & 31)
#define COL(c) (((c) * 32 + LANE) * 8)
template <int CH> DEVI void ldrow(uint4 (&r)[CH], const bf16* p) {
#pragma unroll
  for (int c = 0; c < CH; c++) r[c] = *reinterpret_cast<const uint4*>(p + COL(c));
}
DEVI void st8f(float* p, const float* v) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
// a 768-wide row of bf16 or fp32 held in registers (all loads issued by load())
template <typename T, int CH> struct RowV;
template <int CH> struct RowV<bf16, CH> {
  uint4 r[CH];
  DEVI void load(const bf16* p) { ldrow<CH>(r, p); }
  DEVI void get(int c, float* v) const { cvt8(r[c], v); }
};
template <int CH> struct RowV<float, CH> {
  float4 r[CH][2];
  DEVI void load(const float* p) {
#pragma unroll
    for (int c = 0; c < CH; c++) { r[c][0] = *reinterpret_cast<const float4*>(p + COL(c)); r[c][1] = *reinterpret_cast<const float4*>(p + COL(c) + 4); }
  }
  DEVI void get(int c, float* v) const {
    v[0] = r[c][0].x; v[1] = r[c][0].y; v[2] = r[c][0].z; v[3] = r[c][0].w; v[4] = r[c][1].x; v[5] = r[c][1].y; v[6] = r[c][1].z; v[7] = r[c][1].w;
  }
};
DEVI void st8x(bf16* p, const float* v) { st8(p, v); }
DEVI void st8x(float* p, const float* v) { st8f(p, v); }
// two-pass LayerNorm statistics of the warp's row held in registers: v <- (v - mean) rstd
template <int CH> DEVI void ln_rows(float (&v)[CH][8], float eps) {
  constexpr int D = CH * 256;
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) s += v[c][k];
  const float mean = wsum(s) / D;
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) { v[c][k] -= mean; ss += v[c][k] * v[c][k]; }
  const float r = rsqrtf(wsum(ss) / D + eps);
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) v[c][k] *= r;
}

// ------------------------------------------------------------------------------------------------ R1: AdaLN 1 + node LayerNorm
// x0 = m x;  a = m (LN(x0) sigmoid(pg1 + bg1) + b1);  h = LN(a) wn + bn
// FUSE4: the previous block's R4 first: x = bf16(m (y2 sigmoid(ps2) + x1)) (written to xo: the residual of this block), then R1 on it
template <int CH, bool FUSE4, typename XT>
__global__ void __launch_bounds__(128) k_r1(const XT* __restrict__ x, const uint8_t* __restrict__ mask, const bf16* __restrict__ ya, int ldya,
                                            const float* __restrict__ bga, const float* __restrict__ wn, const float* __restrict__ bn,
                                            bf16* __restrict__ h, float eps, const bf16* __restrict__ y2, const bf16* __restrict__ ys, int ldys,
                                            bf16* __restrict__ xo) {
  constexpr int D = CH * 256;
  ROW;
  RowV<XT, CH> X;
  uint4 G[CH], Bt[CH], Y[CH], S[CH];
  X.load(x + (size_t)row * D); ldrow<CH>(G, ya + (size_t)row * ldya); ldrow<CH>(Bt, ya + (size_t)row * ldya + D);
  if (FUSE4) { ldrow<CH>(Y, y2 + (size_t)row * D); ldrow<CH>(S, ys + (size_t)row * ldys); }
  const float m = mask[row] ? 1.f : 0.f;
  float v[CH][8];
#pragma unroll
  for (int c = 0; c < CH; c++) {
    X.get(c, v[c]);
    if (FUSE4) {
      float y[8], s[8];
      cvt8(Y[c], y); cvt8(S[c], s);
#pragma unroll
      for (int k = 0; k < 8; k++) v[c][k] = m * (y[k] * sigm(s[k]) + v[c][k]);
      const uint4 q = pk8(v[c]);
      *reinterpret_cast<uint4*>(xo + (size_t)row * D + COL(c)) = q;
      cvt8(q, v[c]);                          // the next block reads the bf16 block output (a separate compiled graph upstream)
    }
#pragma unroll
    for (int k = 0; k < 8; k++) v[c][k] *= m;
  }
  ln_rows<CH>(v, eps);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], gb[8];
    cvt8(G[c], g); cvt8(Bt[c], b); ld8f(bga + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) v[c][k] = m * (v[c][k] * sigm(g[k] + gb[k]) + b[k]);
  }
  ln_rows<CH>(v, eps);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float o[8], w[8], bb[8];
    ld8f(wn + COL(c), w); ld8f(bn + COL(c), bb);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = v[c][k] * w[k] + bb[k];
    st8(h + (size_t)row * D + COL(c), o);
  }
}

// ------------------------------------------------------------------------------------------------ R2: q / k LayerNorm (affine, over D)
template <int CH>
__global__ void __launch_bounds__(128) k_qk(const bf16* __restrict__ P, int ldp, const float* __restrict__ wq, const float* __restrict__ bq,
                                            const float* __restrict__ wk, const float* __restrict__ bk, bf16* __restrict__ QK, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 V[2][CH];
  ldrow<CH>(V[0], P + (size_t)row * ldp); ldrow<CH>(V[1], P + (size_t)row * ldp + D);
#pragma unroll
  for (int s = 0; s < 2; s++) {
    float v[CH][8];
#pragma unroll
    for (int c = 0; c < CH; c++) cvt8(V[s][c], v[c]);
    ln_rows<CH>(v, eps);
    const float* w = s ? wk : wq;
    const float* bb = s ? bk : bq;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float ww[8], b8[8], o[8];
      ld8f(w + COL(c), ww); ld8f(bb + COL(c), b8);
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = v[c][k] * ww[k] + b8[k];
      st8(QK + (size_t)row * 2 * D + s * D + COL(c), o);
    }
  }
}

// ------------------------------------------------------------------------------------------------ R3: output scale + residual + AdaLN 2
// x1 = m (y1 sigmoid(ps1) + m x) (stored as XT: fp32 keeps the attention residual unrounded up to the block output, as the compiled
// upstream block does -- inductor inlines it into its consumers);  t = m (LN(x1) sigmoid(pg2 + bg2) + b2) on the fp32 value
template <int CH, typename XT>
__global__ void __launch_bounds__(128) k_r3(const bf16* __restrict__ y1, const bf16* __restrict__ x, const uint8_t* __restrict__ mask,
                                            const bf16* __restrict__ yb, int ldyb, const float* __restrict__ bgb, const bf16* __restrict__ ys, int ldys,
                                            XT* __restrict__ x1o, bf16* __restrict__ t, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 Y[CH], X[CH], S1[CH], G[CH], Bt[CH];
  ldrow<CH>(Y, y1 + (size_t)row * D); ldrow<CH>(X, x + (size_t)row * D); ldrow<CH>(S1, ys + (size_t)row * ldys);
  ldrow<CH>(G, yb + (size_t)row * ldyb); ldrow<CH>(Bt, yb + (size_t)row * ldyb + D);
  const float m = mask[row] ? 1.f : 0.f;
  float v[CH][8];
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float y[8], xx[8], s[8];
    cvt8(Y[c], y); cvt8(X[c], xx); cvt8(S1[c], s);
#pragma unroll
    for (int k = 0; k < 8; k++) v[c][k] = m * (y[k] * sigm(s[k]) + m * xx[k]);
    st8x(x1o + (size_t)row * D + COL(c), v[c]);
  }
  ln_rows<CH>(v, eps);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], o[8], gb[8];
    cvt8(G[c], g); cvt8(Bt[c], b); ld8f(bgb + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * (v[c][k] * sigm(g[k] + gb[k]) + b[k]);
    st8(t + (size_t)row * D + COL(c), o);
  }
}

// ------------------------------------------------------------------------------------------------ R4: output scale + residual
// out = m (y2 sigmoid(ps2) + x1)
template <int CH, typename XT>
__global__ void __launch_bounds__(128) k_r4(const bf16* __restrict__ y2, const XT* __restrict__ x1, const bf16* __restrict__ ys, int ldys,
                                            const uint8_t* __restrict__ mask, bf16* __restrict__ out) {
  constexpr int D = CH * 256;
  ROW;
  uint4 Y[CH], S[CH];
  RowV<XT, CH> X;
  ldrow<CH>(Y, y2 + (size_t)row * D); X.load(x1 + (size_t)row * D); ldrow<CH>(S, ys + (size_t)row * ldys);
  const float m = mask[row] ? 1.f : 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float y[8], xx[8], s[8], o[8];
    cvt8(Y[c], y); X.get(c, xx); cvt8(S[c], s);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * (y[k] * sigm(s[k]) + xx[k]);
    st8(out + (size_t)row * D + COL(c), o);
  }
}

// ------------------------------------------------------------------------------------------------ SwiGLU: U = [u | z], hs = silu(z) u
__global__ void k_swiglu(const bf16* __restrict__ U, bf16* __restrict__ hs, int M, int F) {
  size_t n8 = (size_t)M * F / 8;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    size_t e = i * 8, row = e / F, col = e % F;
    float u[8], z[8], o[8];
    ld8(U + row * 2 * F + col, u); ld8(U + row * 2 * F + F + col, z);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = z[k] * sigm(z[k]) * u[k];
    st8(hs + e, o);
  }
}

// ------------------------------------------------------------------------------------------------ cond LayerNorms (all AdaLNs, C = 128)
// chs[k] = bf16(LN(cond) wc[k] + bc[k]) for the K norm_conds; one warp per row, 4 columns per lane
__global__ void __launch_bounds__(128) k_cond_ln(const bf16* __restrict__ cond, const float* __restrict__ wc, const float* __restrict__ bc, int K,
                                                 bf16* __restrict__ chs, int M, float eps) {
  ROW;
  const int c0 = LANE * 4;
  const uint2 u = *reinterpret_cast<const uint2*>(cond + (size_t)row * 128 + c0);
  const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
  float2 f0 = __bfloat1622float2(hp[0]), f1 = __bfloat1622float2(hp[1]);
  float v[4] = {f0.x, f0.y, f1.x, f1.y};
  const float mean = wsum(v[0] + v[1] + v[2] + v[3]) / 128;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) { v[k] -= mean; ss += v[k] * v[k]; }
  const float r = rsqrtf(wsum(ss) / 128 + eps);
#pragma unroll
  for (int k = 0; k < 4; k++) v[k] *= r;
  for (int j = 0; j < K; j++) {
    const float4 w = *reinterpret_cast<const float4*>(wc + j * 128 + c0), b = *reinterpret_cast<const float4*>(bc + j * 128 + c0);
    __nv_bfloat162 lo = __floats2bfloat162_rn(v[0] * w.x + b.x, v[1] * w.y + b.y), hi = __floats2bfloat162_rn(v[2] * w.z + b.z, v[3] * w.w + b.w);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&lo); o.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(chs + ((size_t)j * M + row) * 128 + c0) = o;
  }
}

#include "attn_core.cuh"

// ------------------------------------------------------------------------------------------------ mask-only attention (eval)
// grid (N / 64, H, B), 128 KS threads: 64 query rows (16 per warp of each key group) against all N keys, online softmax over 64-key blocks.
// KS key groups: warp w takes query rows (w & 3) 16 and the key blocks j with j % KS == w / 4; the groups merge (m, l, acc) through smem
// in a fixed order. QK [M, 2D] (qn | kn), P [M, 4D] (v at 2D, g at 3D), mask [B, N] (uint8). Logit bias = -1e4 on masked keys (upstream's
// mask-only bias; masked query rows attend everything there and here alike, and are zeroed downstream).
// Writes OG = sigmoid(g) softmax(q k^T / 8 + b) v.
template <int NB, int KS>
__global__ void __launch_bounds__(128 * KS) k_ae_attn(const bf16* __restrict__ QK, const bf16* __restrict__ P, const uint8_t* __restrict__ mask,
                                                      bf16* __restrict__ OG, int H, float sl2) {
  constexpr int N = NB * 64;
  constexpr float NEG = -1e4f * LOG2E;
  static_assert(NB % KS == 0, "key split");
  const int qt = blockIdx.x, h = blockIdx.y, b = blockIdx.z, D = H * 64;
  const int w = (threadIdx.x >> 5) & 3, kh = threadIdx.x >> 7, l = threadIdx.x & 31;
  extern __shared__ __align__(1024) uint8_t sm[];
#ifdef RFD4_SM86
  constexpr int STAGES = NB < 2 ? NB : 2;
  const uint32_t sQ = smem_u32(sm), sK = sQ + 8192, sV = sK + STAGES * 8192;
  const size_t rb = (size_t)b * N;
  load_tile<128 * KS>(sQ, QK + (rb + qt * 64) * 2 * D + h * 64, 2 * D);
  load_tile<128 * KS>(sK, QK + rb * 2 * D + D + h * 64, 2 * D);
  load_tile<128 * KS>(sV, P + rb * 4 * D + 2 * D + h * 64, 4 * D);
  cp_commit();
  if constexpr (NB > 1) {
    load_tile<128 * KS>(sK + 8192, QK + (rb + 64) * 2 * D + D + h * 64, 2 * D);
    load_tile<128 * KS>(sV + 8192, P + (rb + 64) * 4 * D + 2 * D + h * 64, 4 * D);
    cp_commit();
  }
#else
  const uint32_t sQ = smem_u32(sm), sK = sQ + 8192, sV = sK + NB * 8192;
  const size_t rb = (size_t)b * N;
  load_tile<128 * KS>(sQ, QK + (rb + qt * 64) * 2 * D + h * 64, 2 * D);
#pragma unroll
  for (int j = 0; j < NB; j++) {
    load_tile<128 * KS>(sK + j * 8192, QK + (rb + j * 64) * 2 * D + D + h * 64, 2 * D);
    load_tile<128 * KS>(sV + j * 8192, P + (rb + j * 64) * 4 * D + 2 * D + h * 64, 4 * D);
    cp_commit();
  }
#endif
  const int q0 = qt * 64 + w * 16 + (l >> 2);            // this thread's rows q0, q0 + 8
  const uint8_t* mrow = mask + rb + (l & 3) * 2;
  // every global load up front (their latency hides under the K / V tile loads): this thread's key-mask bytes of its key blocks as one
  // 16-bit word per block (bit 2 nt + e: key j 64 + nt 8 + (l & 3) 2 + e), and its gate values g of the epilogue
  uint32_t mbits[NB / KS];
#pragma unroll
  for (int it = 0; it < NB / KS; it++) {
    uint32_t bits = 0;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const unsigned short mm = __ldg(reinterpret_cast<const unsigned short*>(mrow + (it * KS + kh) * 64 + nt * 8));
      bits |= ((mm & 0xffu) ? 1u : 0u) << (2 * nt) | ((mm >> 8) ? 2u : 0u) << (2 * nt);
    }
    mbits[it] = bits;
  }
  uint32_t gv[2][8];
  if (kh == 0) {
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const bf16* gp = P + (rb + q0 + r * 8) * 4 * D + 3 * D + h * 64 + (l & 3) * 2;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) gv[r][nt] = __ldg(reinterpret_cast<const unsigned int*>(gp + nt * 8));
    }
  }
  float mx[2] = {-1e30f, -1e30f}, ls[2] = {0.f, 0.f}, acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t qf[4][4];
#pragma unroll
  for (int it = 0; it < NB / KS; it++) {
    const int j = it * KS + kh;
#ifdef RFD4_SM86
    const int st = j & 1;
#else
    const int st = j;
#endif
    float kb[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      kb[nt][0] = (mbits[it] >> (2 * nt) & 1u) ? 0.f : NEG; kb[nt][1] = (mbits[it] >> (2 * nt + 1) & 1u) ? 0.f : NEG;
    }
#ifdef RFD4_SM86
    if (j + 1 < NB) cp_wait<1>(); else cp_wait<0>();
#else
    cp_wait_dyn(NB - KS * (it + 1));
#endif
    __syncthreads();
    if (it == 0) {
#pragma unroll
      for (int kk = 0; kk < 4; kk++) lda(qf[kk], sQ, w * 16, kk * 16);
    }
    float s[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t bf[4];
        ldb_nk(bf, sK + st * 8192, np * 16, kk * 16);
        mma(s[2 * np], qf[kk], bf[0], bf[1]);
        mma(s[2 * np + 1], qf[kk], bf[2], bf[3]);
      }
    float bm[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][0] * sl2 + kb[nt][0]; s[nt][1] = s[nt][1] * sl2 + kb[nt][1];
      s[nt][2] = s[nt][2] * sl2 + kb[nt][0]; s[nt][3] = s[nt][3] * sl2 + kb[nt][1];
      bm[0] = fmaxf(bm[0], fmaxf(s[nt][0], s[nt][1])); bm[1] = fmaxf(bm[1], fmaxf(s[nt][2], s[nt][3]));
    }
    float al[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 1));
      bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 2));
      float mn = fmaxf(mx[r], bm[r]);
      al[r] = ex2(mx[r] - mn);
      mx[r] = mn;
      ls[r] *= al[r];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[i][0] *= al[0]; acc[i][1] *= al[0]; acc[i][2] *= al[1]; acc[i][3] *= al[1]; }
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = ex2(s[nt][0] - mx[0]); s[nt][1] = ex2(s[nt][1] - mx[0]);
      s[nt][2] = ex2(s[nt][2] - mx[1]); s[nt][3] = ex2(s[nt][3] - mx[1]);
      ls[0] += s[nt][0] + s[nt][1]; ls[1] += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                       pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int dp = 0; dp < 4; dp++) {
        uint32_t bf[4];
        ldb_kn(bf, sV + st * 8192, kk * 16, dp * 16);
        mma(acc[2 * dp], a, bf[0], bf[1]);
        mma(acc[2 * dp + 1], a, bf[2], bf[3]);
      }
    }
#ifdef RFD4_SM86
    if (j + 2 < NB) {
      __syncthreads();
      load_tile<128 * KS>(sK + st * 8192, QK + (rb + (j + 2) * 64) * 2 * D + D + h * 64, 2 * D);
      load_tile<128 * KS>(sV + st * 8192, P + (rb + (j + 2) * 64) * 4 * D + 2 * D + h * 64, 4 * D);
      cp_commit();
    }
#endif
  }
  if (KS > 1) {           // merge the key groups: groups 1.. hand (m, l, acc) to group 0, which adds them in group order
    float* mg = reinterpret_cast<float*>(sm + 8192 + 2 * NB * 8192);
    if (kh) {
      float* p = mg + (((kh - 1) * 4 + w) * 32 + l) * 36;
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) p[i * 4 + k] = acc[i][k];
      p[32] = mx[0]; p[33] = mx[1]; p[34] = ls[0]; p[35] = ls[1];
    }
    __syncthreads();
    if (kh) return;
#pragma unroll
    for (int g = 1; g < KS; g++) {
      const float* p = mg + (((g - 1) * 4 + w) * 32 + l) * 36;
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const float mo = p[32 + r], mn = fmaxf(mx[r], mo), a0 = ex2(mx[r] - mn), a1 = ex2(mo - mn);
        mx[r] = mn;
        ls[r] = ls[r] * a0 + p[34 + r] * a1;
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[i][2 * r] = acc[i][2 * r] * a0 + p[i * 4 + 2 * r] * a1; acc[i][2 * r + 1] = acc[i][2 * r + 1] * a0 + p[i * 4 + 2 * r + 1] * a1; }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 1);
    ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 2);
  }
  const float inv[2] = {1.f / ls[0], 1.f / ls[1]};
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const size_t row = rb + q0 + r * 8;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      float o0 = acc[nt][2 * r] * inv[r], o1 = acc[nt][2 * r + 1] * inv[r];
      float2 g = unpack2(gv[r][nt]);
      const size_t off = row * D + h * 64 + nt * 8 + (l & 3) * 2;
      *reinterpret_cast<uint32_t*>(OG + off) = pack2(o0 * sigm(g.x), o1 * sigm(g.y));
    }
  }
}

// ================================================================================================ host
#define S() at::cuda::getCurrentCUDAStream()
#define BF(t) reinterpret_cast<bf16*>((t).data_ptr())
#define CBF(t) reinterpret_cast<const bf16*>((t).data_ptr())
#define F32(t) (t).data_ptr<float>()
#define U8(t) (t).data_ptr<uint8_t>()
#define CHK(M, D) TORCH_CHECK((D) == 768 && (M) % 4 == 0, "row kernels built for D = 768, M % 4 == 0")
#define RGRID(M) ((M) / 4)

// y2 / ys / xo given: the previous block's R4 fused in front (x = its x1; xo = its output)
void r1(at::Tensor x, at::Tensor mask, at::Tensor ya, at::Tensor bga, at::Tensor wn, at::Tensor bn, at::Tensor h, double eps,
        c10::optional<at::Tensor> y2, c10::optional<at::Tensor> ys, c10::optional<at::Tensor> xo) {
  int M = x.size(0); CHK(M, x.size(1));
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || (y2.has_value() && x.scalar_type() == at::kFloat));
  if (y2.has_value() && x.scalar_type() == at::kFloat)
    k_r1<3, true, float><<<RGRID(M), 128, 0, S()>>>(F32(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), F32(bn), BF(h), (float)eps, CBF(*y2), CBF(*ys),
                                             ys->stride(0), BF(*xo));
  else if (y2.has_value())
    k_r1<3, true, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), F32(bn), BF(h), (float)eps, CBF(*y2), CBF(*ys),
                                             ys->stride(0), BF(*xo));
  else
    k_r1<3, false, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), F32(bn), BF(h), (float)eps, nullptr, nullptr, 0,
                                              nullptr);
}
void qk(at::Tensor P, at::Tensor wq, at::Tensor bq, at::Tensor wk, at::Tensor bk, at::Tensor QK, double eps) {
  int M = P.size(0); CHK(M, P.size(1) / 4);
  k_qk<3><<<RGRID(M), 128, 0, S()>>>(CBF(P), P.stride(0), F32(wq), F32(bq), F32(wk), F32(bk), BF(QK), (float)eps);
}
void r3(at::Tensor y1, at::Tensor x, at::Tensor mask, at::Tensor yb, at::Tensor bgb, at::Tensor ys, at::Tensor x1, at::Tensor t, double eps) {
  int M = x.size(0); CHK(M, x.size(1));
  if (x1.scalar_type() == at::kFloat)
    k_r3<3, float><<<RGRID(M), 128, 0, S()>>>(CBF(y1), CBF(x), U8(mask), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), F32(x1), BF(t), (float)eps);
  else
    k_r3<3, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(y1), CBF(x), U8(mask), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), BF(x1), BF(t), (float)eps);
}
void r4(at::Tensor y2, at::Tensor x1, at::Tensor ys, at::Tensor mask, at::Tensor out) {
  int M = x1.size(0); CHK(M, x1.size(1));
  if (x1.scalar_type() == at::kFloat) k_r4<3, float><<<RGRID(M), 128, 0, S()>>>(CBF(y2), F32(x1), CBF(ys), ys.stride(0), U8(mask), BF(out));
  else k_r4<3, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(y2), CBF(x1), CBF(ys), ys.stride(0), U8(mask), BF(out));
}
// grid 0: one 8-element vector per thread (no grid-stride loop)
void swiglu(at::Tensor U, at::Tensor hs, int64_t grid) {
  int M = U.size(0), F = U.size(1) / 2;
  k_swiglu<<<grid > 0 ? (int)grid : (int)(((size_t)M * F / 8 + 255) / 256), 256, 0, S()>>>(CBF(U), BF(hs), M, F);
}
void cond_ln(at::Tensor cond, at::Tensor wc, at::Tensor bc, at::Tensor chs, double eps) {
  int M = cond.size(0);
  TORCH_CHECK(cond.size(1) == 128 && M % 4 == 0 && cond.is_contiguous() && wc.is_contiguous() && bc.is_contiguous());
  k_cond_ln<<<M / 4, 128, 0, S()>>>(CBF(cond), F32(wc), F32(bc), wc.size(0), BF(chs), M, (float)eps);
}
template <int NB, int KS>
static void attn_launch(at::Tensor QK, at::Tensor P, at::Tensor mask, at::Tensor OG, int B, int H) {
#ifdef RFD4_SM86
  constexpr int STAGES = NB < 2 ? NB : 2;
  const int smem = 8192 + 2 * STAGES * 8192;
#else
  const int smem = 8192 + 2 * NB * 8192 + (KS - 1) * 4 * 32 * 36 * 4;
#endif
  auto k = k_ae_attn<NB, KS>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<dim3(NB, H, B), 128 * KS, smem, S()>>>(CBF(QK), CBF(P), U8(mask), BF(OG), H, 0.125f * LOG2E);
}
template <int NB>
static void attn_nb(at::Tensor QK, at::Tensor P, at::Tensor mask, at::Tensor OG, int B, int H, int ks) {
#ifndef RFD4_SM86
  if constexpr (NB % 4 == 0) { if (ks == 4) { attn_launch<NB, 4>(QK, P, mask, OG, B, H); return; } }
  if constexpr (NB % 2 == 0) { if (ks >= 2) { attn_launch<NB, 2>(QK, P, mask, OG, B, H); return; } }
#endif
  attn_launch<NB, 1>(QK, P, mask, OG, B, H);
}
// ks: key groups per CTA (1, 2, 4; reduced to what divides N / 64)
void attn(at::Tensor QK, at::Tensor P, at::Tensor mask, at::Tensor OG, int64_t B, int64_t H, int64_t ks) {
  const int N = mask.numel() / B;
  TORCH_CHECK(QK.size(1) == 2 * H * 64 && N % 64 == 0 && mask.is_contiguous() && QK.is_contiguous() && P.is_contiguous());
#define FW(nb) case nb: attn_nb<nb>(QK, P, mask, OG, B, H, ks); break;
  switch (N / 64) { FW(1) FW(2) FW(3) FW(4) FW(5) FW(6) FW(7) FW(8) default: TORCH_CHECK(false, "attention: N up to 512"); }
#undef FW
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("r1", &r1); m.def("qk", &qk); m.def("r3", &r3); m.def("r4", &r4); m.def("swiglu", &swiglu); m.def("cond_ln", &cond_ln);
  m.def("attn", &attn);
}
