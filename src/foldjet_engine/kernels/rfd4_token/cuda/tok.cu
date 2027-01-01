// tok.cu -- RFD4-Proteina trunk attention block, token side (MultiheadAttnAndTransition, rmsnorm_torch_fused), H100.
//
// Row kernels (one warp per 768-wide row, every global load of the row issued before the first reduction, fp32 math, bf16 storage)
// fusing every norm / modulation / mask / gate / residual of the block; the cond-side kernels of the all-block cond GEMMs; a
// deterministic column sum; a segmented fp32 -> bf16 cast; and the pair-bias attention core (attn_core.cuh). The GEMMs are cuBLAS (ops.py).
// Fused projection P = h [Wq; Wk; Wv; Wg]^T + b: [M, 4D] = q | k | v | g. QK = [qn | kn] [M, 2D]. Cond pre-activations per block:
// ya = (pg1 | b1), yb = (pg2 | b2) [M, 2D] each, ys = (ps1 | ps2) [M, 2D] (row strides free). Fixed-order sums only: bitwise repeatable.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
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
DEVI void st8f(float* p, const float* v) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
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

// one warp per row (grid M / 4, 128 threads); lane owns CH chunks of 8 columns: chunk c covers columns (c * 32 + lane) * 8 .. +7
#define ROW const int row = blockIdx.x * 4 + (threadIdx.x >> 5)
#define LANE (threadIdx.x & 31)
#define COL(c) (((c) * 32 + LANE) * 8)
template <int CH> DEVI void ldrow(uint4 (&r)[CH], const bf16* p) {
#pragma unroll
  for (int c = 0; c < CH; c++) r[c] = *reinterpret_cast<const uint4*>(p + COL(c));
}

// the CTA's 4 rows summed per column -> part[blockIdx.x][0:D] (fixed order)
template <int CH>
DEVI void col_partial(const float (&acc)[CH][8], float* part) {
  constexpr int D = CH * 256;
  __shared__ float red[4][D];
  const int w = threadIdx.x >> 5;
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) red[w][COL(c) + k] = acc[c][k];
  __syncthreads();
  for (int i = threadIdx.x; i < D; i += blockDim.x) part[(size_t)blockIdx.x * D + i] = (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]);
}

// ------------------------------------------------------------------------------------------------ R1: AdaLN + node RMSNorm
// x0 = m x; n1 = x0 r1; a = m (n1 sigmoid(pg1) + b1); h = a r2 w
template <int CH>
__global__ void __launch_bounds__(128) k_r1_fwd(const bf16* __restrict__ x, const uint8_t* __restrict__ mask, const bf16* __restrict__ ya, int ldya,
                                                const float* __restrict__ bga, const float* __restrict__ wn, bf16* __restrict__ h, float* __restrict__ r1o, float* __restrict__ r2o, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 X[CH], G[CH], Bt[CH];
  ldrow<CH>(X, x + (size_t)row * D); ldrow<CH>(G, ya + (size_t)row * ldya); ldrow<CH>(Bt, ya + (size_t)row * ldya + D);
  const float m = mask[row] ? 1.f : 0.f;
  float xv[CH][8], ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    cvt8(X[c], xv[c]);
#pragma unroll
    for (int k = 0; k < 8; k++) { xv[c][k] *= m; ss += xv[c][k] * xv[c][k]; }
  }
  const float r1 = rsqrtf(wsum(ss) / D + eps);
  float ss2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], gb[8];
    cvt8(G[c], g); cvt8(Bt[c], b); ld8f(bga + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) { xv[c][k] = m * (xv[c][k] * r1 * sigm(g[k] + gb[k]) + b[k]); ss2 += xv[c][k] * xv[c][k]; }
  }
  const float r2 = rsqrtf(wsum(ss2) / D + eps);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float o[8], w[8];
    ld8f(wn + COL(c), w);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = xv[c][k] * r2 * w[k];
    st8(h + (size_t)row * D + COL(c), o);
  }
  if (LANE == 0) { r1o[row] = r1; r2o[row] = r2; }
}

// dx = m (dx0 + dx0p); dya = (d pg1 | d b1); part[cta] = column sums of dh * ahat over the CTA's rows (the node norm's dw)
template <int CH>
__global__ void __launch_bounds__(128) k_r1_bwd(const bf16* __restrict__ dh, const bf16* __restrict__ x, const uint8_t* __restrict__ mask,
                                                const bf16* __restrict__ ya, int ldya, const float* __restrict__ bga, const float* __restrict__ wn, const float* __restrict__ r1o,
                                                const float* __restrict__ r2o, const float* __restrict__ dx0p, bf16* __restrict__ dx, bf16* __restrict__ dya,
                                                int lddya, float* __restrict__ part) {
  constexpr int D = CH * 256;
  ROW;
  uint4 X[CH], G[CH], Bt[CH], DH[CH];
  ldrow<CH>(X, x + (size_t)row * D); ldrow<CH>(G, ya + (size_t)row * ldya); ldrow<CH>(Bt, ya + (size_t)row * ldya + D);
  ldrow<CH>(DH, dh + (size_t)row * D);
  const float m = mask[row] ? 1.f : 0.f, r1 = r1o[row], r2 = r2o[row];
  float n1[CH][8], gs[CH][8], ah[CH][8], dA[CH][8], acc[CH][8], dot = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], d[8], w[8], gb[8];
    cvt8(X[c], n1[c]); cvt8(G[c], g); cvt8(Bt[c], b); cvt8(DH[c], d); ld8f(wn + COL(c), w); ld8f(bga + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      n1[c][k] *= m * r1;
      gs[c][k] = sigm(g[k] + gb[k]);
      ah[c][k] = m * (n1[c][k] * gs[c][k] + b[k]) * r2;
      acc[c][k] = d[k] * ah[c][k];
      dA[c][k] = d[k] * w[k];
      dot += dA[c][k] * ah[c][k];
    }
  }
  dot = wsum(dot) / D;
  float dot2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float dg[8], db[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float da = m * r2 * (dA[c][k] - ah[c][k] * dot);       // d a, masked
      db[k] = da;
      dg[k] = da * n1[c][k] * gs[c][k] * (1.f - gs[c][k]);
      dA[c][k] = da * gs[c][k];                                     // d n1
      dot2 += dA[c][k] * n1[c][k];
    }
    st8(dya + (size_t)row * lddya + COL(c), dg); st8(dya + (size_t)row * lddya + D + COL(c), db);
  }
  dot2 = wsum(dot2) / D;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float o[8], p[8];
    ld8f(dx0p + (size_t)row * D + COL(c), p);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * (r1 * (dA[c][k] - n1[c][k] * dot2) + p[k]);
    st8(dx + (size_t)row * D + COL(c), o);
  }
  col_partial<CH>(acc, part);
}

// ------------------------------------------------------------------------------------------------ R2: q / k RMSNorm (affine, over D)
template <int CH>
__global__ void __launch_bounds__(128) k_qk_fwd(const bf16* __restrict__ P, int ldp, const float* __restrict__ wq, const float* __restrict__ wk,
                                                bf16* __restrict__ QK, float* __restrict__ rq, float* __restrict__ rk, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 V[2][CH];
  ldrow<CH>(V[0], P + (size_t)row * ldp); ldrow<CH>(V[1], P + (size_t)row * ldp + D);
#pragma unroll
  for (int s = 0; s < 2; s++) {
    float v[CH][8], ss = 0.f;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      cvt8(V[s][c], v[c]);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += v[c][k] * v[c][k];
    }
    const float r = rsqrtf(wsum(ss) / D + eps);
    const float* w = s ? wk : wq;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float ww[8], o[8];
      ld8f(w + COL(c), ww);
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = v[c][k] * r * ww[k];
      st8(QK + (size_t)row * 2 * D + s * D + COL(c), o);
    }
    if (LANE == 0) (s ? rk : rq)[row] = r;
  }
}

// dq = sum of the NT fp32 partials dqp[t] (key tiles of the attention backward), dk fp32; writes dP[:, 0:D] / dP[:, D:2D] (bf16),
// part[cta][0:D] / [D:2D] = column sums of dqn qhat / dkn khat
template <int CH>
__global__ void __launch_bounds__(128) k_qk_bwd(const float* __restrict__ dqp, int NT, const float* __restrict__ dkf, const float* __restrict__ dvf, int QS, const bf16* __restrict__ P, int ldp,
                                                const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ rq,
                                                const float* __restrict__ rk, bf16* __restrict__ dP, float* __restrict__ part, int M) {
  constexpr int D = CH * 256;
  __shared__ float red[4][2 * D];
  ROW;
  uint4 V[2][CH];
  ldrow<CH>(V[0], P + (size_t)row * ldp); ldrow<CH>(V[1], P + (size_t)row * ldp + D);
  float dq[CH][8], dk[CH][8];
#pragma unroll
  for (int c = 0; c < CH; c++) { ld8f(dqp + (size_t)row * D + COL(c), dq[c]); ld8f(dkf + (size_t)row * D + COL(c), dk[c]); }
  for (int t = 1; t < NT; t++)
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float e[8];
      ld8f(dqp + ((size_t)t * M + row) * D + COL(c), e);
#pragma unroll
      for (int k = 0; k < 8; k++) dq[c][k] += e[k];
    }
  for (int t = 1; t < QS; t++)
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float e[8];
      ld8f(dkf + ((size_t)t * M + row) * D + COL(c), e);
#pragma unroll
      for (int k = 0; k < 8; k++) dk[c][k] += e[k];
    }
#pragma unroll
  for (int c = 0; c < CH; c++) {          // dv: the QS partials summed straight into dP[:, 2D:3D]
    float v[8];
    ld8f(dvf + (size_t)row * D + COL(c), v);
    for (int t = 1; t < QS; t++) {
      float e[8];
      ld8f(dvf + ((size_t)t * M + row) * D + COL(c), e);
#pragma unroll
      for (int k = 0; k < 8; k++) v[k] += e[k];
    }
    st8(dP + (size_t)row * ldp + 2 * D + COL(c), v);
  }
  const int w = threadIdx.x >> 5;
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const float r = (s ? rk : rq)[row];
    const float* wt = s ? wk : wq;
    float (&d)[CH][8] = s ? dk : dq;
    float vh[CH][8], dv[CH][8], dot = 0.f;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float ww[8];
      cvt8(V[s][c], vh[c]); ld8f(wt + COL(c), ww);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        vh[c][k] *= r;
        red[w][s * D + COL(c) + k] = d[c][k] * vh[c][k];
        dv[c][k] = d[c][k] * ww[k];
        dot += dv[c][k] * vh[c][k];
      }
    }
    dot = wsum(dot) / D;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = r * (dv[c][k] - vh[c][k] * dot);
      st8(dP + (size_t)row * ldp + s * D + COL(c), o);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 2 * D; i += blockDim.x) part[(size_t)blockIdx.x * 2 * D + i] = (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]);
}

// ------------------------------------------------------------------------------------------------ R3: output scale + residual + AdaLN 2
// x1 = bf16(m (y1 sigmoid(ps1) + m x));  t = m (x1 r3 sigmoid(pg2) + b2).  XT = float (calls without autograd): x1 is not rounded, as the
// compiled upstream block keeps its attention residual in fp32 up to the block output.
template <int CH, class XT>
__global__ void __launch_bounds__(128) k_r3_fwd(const bf16* __restrict__ y1, const bf16* __restrict__ x, const uint8_t* __restrict__ mask,
                                                const bf16* __restrict__ yb, int ldyb, const float* __restrict__ bgb, const bf16* __restrict__ ys, int ldys, XT* __restrict__ x1o,
                                                bf16* __restrict__ t, float* __restrict__ r3o, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 Y[CH], X[CH], S1[CH], G[CH], Bt[CH];
  ldrow<CH>(Y, y1 + (size_t)row * D); ldrow<CH>(X, x + (size_t)row * D); ldrow<CH>(S1, ys + (size_t)row * ldys);
  ldrow<CH>(G, yb + (size_t)row * ldyb); ldrow<CH>(Bt, yb + (size_t)row * ldyb + D);
  const float m = mask[row] ? 1.f : 0.f;
  float v[CH][8], ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float y[8], xx[8], s[8];
    cvt8(Y[c], y); cvt8(X[c], xx); cvt8(S1[c], s);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      v[c][k] = m * (y[k] * sigm(s[k]) + m * xx[k]);
      if constexpr (sizeof(XT) == 2) v[c][k] = __bfloat162float(__float2bfloat16(v[c][k]));
      ss += v[c][k] * v[c][k];
    }
    if constexpr (sizeof(XT) == 2) st8(x1o + (size_t)row * D + COL(c), v[c]);
    else st8f(x1o + (size_t)row * D + COL(c), v[c]);
  }
  const float r3 = rsqrtf(wsum(ss) / D + eps);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], o[8], gb[8];
    cvt8(G[c], g); cvt8(Bt[c], b); ld8f(bgb + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * (v[c][k] * r3 * sigm(g[k] + gb[k]) + b[k]);
    st8(t + (size_t)row * D + COL(c), o);
  }
  if (LANE == 0) r3o[row] = r3;
}

// from dt (= d t) and dout: dx1 = m dout + AdaLN2 backward; dy1 = m dx1 s1 (bf16), d ps1, (d pg2 | d b2), dx0p = m dx1 (fp32);
// part[cta] = column sums of dy1 (to_out_node's bias gradient)
template <int CH>
__global__ void __launch_bounds__(128) k_r3_bwd(const bf16* __restrict__ dt, const bf16* __restrict__ dout, const bf16* __restrict__ x1,
                                                const float* __restrict__ r3o, const bf16* __restrict__ yb, int ldyb, const float* __restrict__ bgb, const bf16* __restrict__ ys, int ldys,
                                                const bf16* __restrict__ y1, const uint8_t* __restrict__ mask, bf16* __restrict__ dy1,
                                                bf16* __restrict__ dyb, int lddyb, bf16* __restrict__ dys, int lddys, float* __restrict__ dx0p,
                                                float* __restrict__ part) {
  constexpr int D = CH * 256;
  ROW;
  uint4 X1[CH], G[CH], DT[CH], GO[CH], Y[CH], S1[CH];
  ldrow<CH>(X1, x1 + (size_t)row * D); ldrow<CH>(G, yb + (size_t)row * ldyb); ldrow<CH>(DT, dt + (size_t)row * D);
  ldrow<CH>(GO, dout + (size_t)row * D); ldrow<CH>(Y, y1 + (size_t)row * D); ldrow<CH>(S1, ys + (size_t)row * ldys);
  const float m = mask[row] ? 1.f : 0.f, r3 = r3o[row];
  float n3[CH][8], dn[CH][8], acc[CH][8], dot = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], d[8], dg[8], db[8], gb[8];
    cvt8(X1[c], n3[c]); cvt8(G[c], g); cvt8(DT[c], d); ld8f(bgb + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      n3[c][k] *= r3;
      const float gs = sigm(g[k] + gb[k]), dd = m * d[k];
      db[k] = dd;
      dg[k] = dd * n3[c][k] * gs * (1.f - gs);
      dn[c][k] = dd * gs;
      dot += dn[c][k] * n3[c][k];
    }
    st8(dyb + (size_t)row * lddyb + COL(c), dg); st8(dyb + (size_t)row * lddyb + D + COL(c), db);
  }
  dot = wsum(dot) / D;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float go[8], y[8], s[8], a[8], b[8], p[8];
    cvt8(GO[c], go); cvt8(Y[c], y); cvt8(S1[c], s);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float dx1 = m * (m * go[k] + r3 * (dn[c][k] - n3[c][k] * dot));   // m d x1 (x1 = m (...))
      const float ss = sigm(s[k]);
      a[k] = dx1 * ss;
      b[k] = dx1 * y[k] * ss * (1.f - ss);
      p[k] = dx1;
    }
    const uint4 A = pk8(a);
    *reinterpret_cast<uint4*>(dy1 + (size_t)row * D + COL(c)) = A;
    cvt8(A, acc[c]);                                       // the bias gradient sums the bf16 dy1 the GEMMs read
    st8(dys + (size_t)row * lddys + COL(c), b); st8f(dx0p + (size_t)row * D + COL(c), p);
  }
  col_partial<CH>(acc, part);
}

// ------------------------------------------------------------------------------------------------ R4: output scale + residual
// out = m (y2 sigmoid(ps2) + x1)
template <int CH, class XT>
__global__ void __launch_bounds__(128) k_r4_fwd(const bf16* __restrict__ y2, const XT* __restrict__ x1, const bf16* __restrict__ ys, int ldys,
                                                const uint8_t* __restrict__ mask, bf16* __restrict__ out) {
  constexpr int D = CH * 256;
  ROW;
  uint4 Y[CH], S[CH];
  ldrow<CH>(Y, y2 + (size_t)row * D); ldrow<CH>(S, ys + (size_t)row * ldys + D);
  const float m = mask[row] ? 1.f : 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float y[8], xx[8], s[8], o[8];
    cvt8(Y[c], y); cvt8(S[c], s);
    if constexpr (sizeof(XT) == 2) ld8(x1 + (size_t)row * D + COL(c), xx);
    else ld8f(x1 + (size_t)row * D + COL(c), xx);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * (y[k] * sigm(s[k]) + xx[k]);
    st8(out + (size_t)row * D + COL(c), o);
  }
}

template <int CH>
__global__ void __launch_bounds__(128) k_r4_bwd(const bf16* __restrict__ dout, const bf16* __restrict__ y2, const bf16* __restrict__ ys, int ldys,
                                                const uint8_t* __restrict__ mask, bf16* __restrict__ dy2, bf16* __restrict__ dys, int lddys) {
  constexpr int D = CH * 256;
  ROW;
  uint4 GO[CH], Y[CH], S[CH];
  ldrow<CH>(GO, dout + (size_t)row * D); ldrow<CH>(Y, y2 + (size_t)row * D); ldrow<CH>(S, ys + (size_t)row * ldys + D);
  const float m = mask[row] ? 1.f : 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], y[8], s[8], a[8], b[8];
    cvt8(GO[c], g); cvt8(Y[c], y); cvt8(S[c], s);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float ss = sigm(s[k]), d = m * g[k];
      a[k] = d * ss; b[k] = d * y[k] * ss * (1.f - ss);
    }
    st8(dy2 + (size_t)row * D + COL(c), a); st8(dys + (size_t)row * lddys + D + COL(c), b);
  }
}

// ------------------------------------------------------------------------------------------------ SwiGLU: U = [u | z], hs = silu(z) u
__global__ void k_swiglu_fwd(const bf16* __restrict__ U, bf16* __restrict__ hs, int M, int F) {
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
__global__ void k_swiglu_bwd(const bf16* __restrict__ dhs, const bf16* __restrict__ U, bf16* __restrict__ dU, int M, int F) {
  size_t n8 = (size_t)M * F / 8;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    size_t e = i * 8, row = e / F, col = e % F;
    float u[8], z[8], d[8], du[8], dz[8];
    ld8(U + row * 2 * F + col, u); ld8(U + row * 2 * F + F + col, z); ld8(dhs + e, d);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      float s = sigm(z[k]);
      du[k] = d[k] * z[k] * s;
      dz[k] = d[k] * u[k] * s * (1.f + z[k] * (1.f - s));
    }
    st8(dU + row * 2 * F + col, du); st8(dU + row * 2 * F + F + col, dz);
  }
}

// ------------------------------------------------------------------------------------------------ attention backward prep
// dO = dog sigmoid(g) (bf16); dP[:, 3D:4D] = dog O sigmoid'(g); Dd[b, h, n] = sum_d dO O      (head width 64: 8 lanes per head per chunk)
template <int CH>
__global__ void __launch_bounds__(128) k_attn_prep(const bf16* __restrict__ dog, const bf16* __restrict__ O, const bf16* __restrict__ P, int ldp,
                                                   bf16* __restrict__ dO, bf16* __restrict__ dP, float* __restrict__ Dd, int N, int H) {
  constexpr int D = CH * 256;
  ROW;
  uint4 DG[CH], OO[CH], GG[CH];
  ldrow<CH>(DG, dog + (size_t)row * D); ldrow<CH>(OO, O + (size_t)row * D); ldrow<CH>(GG, P + (size_t)row * ldp + 3 * D);
  const int b = row / N, n = row % N;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float d[8], o[8], g[8], a[8], dg[8], dot = 0.f;
    cvt8(DG[c], d); cvt8(OO[c], o); cvt8(GG[c], g);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float s = sigm(g[k]);
      a[k] = d[k] * s;
      dg[k] = d[k] * o[k] * s * (1.f - s);
    }
    const uint4 A = pk8(a);
    *reinterpret_cast<uint4*>(dO + (size_t)row * D + COL(c)) = A;
    st8(dP + (size_t)row * ldp + 3 * D + COL(c), dg);
    cvt8(A, a);
#pragma unroll
    for (int k = 0; k < 8; k++) dot += a[k] * o[k];
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    if ((LANE & 7) == 0) Dd[((size_t)b * H + COL(c) / 64) * N + n] = dot;
  }
}

// ------------------------------------------------------------------------------------------------ cond side (all blocks at once)
// chs[k] = bf16(cond rstd wc[k]) for the K = 2 L norm_conds (C = 256: one 8-column chunk per lane); rstd saved
__global__ void __launch_bounds__(128) k_cond_fwd(const bf16* __restrict__ cond, const float* __restrict__ wc, int K, bf16* __restrict__ chs,
                                                  float* __restrict__ rs, int M, float eps) {
  ROW;
  float v[8], ss = 0.f;
  ld8(cond + (size_t)row * 256 + COL(0), v);
#pragma unroll
  for (int k = 0; k < 8; k++) ss += v[k] * v[k];
  const float r = rsqrtf(wsum(ss) / 256 + eps);
  for (int j = 0; j < K; j++) {
    float w[8], o[8];
    ld8f(wc + j * 256 + COL(0), w);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = v[k] * r * w[k];
    st8(chs + ((size_t)j * M + row) * 256 + COL(0), o);
  }
  if (LANE == 0) rs[row] = r;
}
// dcond = RMS backward of dchat = sum_k dchs[k] wc[k], plus dcs (the output-scale Linears' input gradient, fp32)
template <class OT>   // dcond fp32 or bf16 (the cond dtype: no cast kernel after)
__global__ void __launch_bounds__(128) k_cond_bwd(const float* __restrict__ dchs, const bf16* __restrict__ cond, const float* __restrict__ rs,
                                                  const float* __restrict__ wc, int K, const float* __restrict__ dcs, OT* __restrict__ dcond, int M) {
  ROW;
  float v[8], d[8], dot = 0.f;
  ld8(cond + (size_t)row * 256 + COL(0), v);
  ld8f(dcs + (size_t)row * 256 + COL(0), d);
  float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < K; j++) {
    float e[8], w[8];
    ld8f(dchs + ((size_t)j * M + row) * 256 + COL(0), e); ld8f(wc + j * 256 + COL(0), w);
#pragma unroll
    for (int k = 0; k < 8; k++) g[k] += e[k] * w[k];
  }
  const float r = rs[row];
#pragma unroll
  for (int k = 0; k < 8; k++) { v[k] *= r; dot += g[k] * v[k]; }
  dot = wsum(dot) / 256;
#pragma unroll
  for (int k = 0; k < 8; k++) d[k] += r * (g[k] - v[k] * dot);
  if constexpr (sizeof(OT) == 4) st8f(dcond + (size_t)row * 256 + COL(0), d);
  else st8(dcond + (size_t)row * 256 + COL(0), d);
}
// dwc[k][c] = sum_m dchs[k][m][c] cond[m][c] rs[m]: grid (C / 32, K), 256 threads = 32 columns x 8 row groups, fixed order
struct RowOut { float* p[64]; int acc[64]; };   // per AdaLN k: its [256] output (accumulated into when acc[k])
__global__ void __launch_bounds__(256) k_cond_dw(const float* __restrict__ dchs, const bf16* __restrict__ cond, const float* __restrict__ rs,
                                                 RowOut dwc, int M) {
  __shared__ float red[8][32];
  const int c = blockIdx.x * 32 + (threadIdx.x & 31), rg = threadIdx.x >> 5, k = blockIdx.y;
  float acc = 0.f;
  for (int m = rg; m < M; m += 8) acc += dchs[((size_t)k * M + m) * 256 + c] * (__bfloat162float(cond[(size_t)m * 256 + c]) * rs[m]);
  red[rg][threadIdx.x & 31] = acc;
  __syncthreads();
  if (rg == 0) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += red[i][threadIdx.x & 31];
    float* o = dwc.p[k] + c; *o = dwc.acc[k] ? *o + s : s;
  }
}

// ------------------------------------------------------------------------------------------------ deterministic column sum
// out[b][c] = sum_r in[b][r][c] (fp32); grid (ceil(C / 64), batch), 256 threads = 8 column groups (8 columns) x 32 row groups
template <typename T>
__global__ void __launch_bounds__(256) k_colsum(const T* __restrict__ in, int R, int C, long long ld, long long bstride, float* __restrict__ out) {
  __shared__ float red[32][64 + 1];
  const int cg = threadIdx.x & 7, rg = threadIdx.x >> 3, c0 = blockIdx.x * 64 + cg * 8;
  const T* base = in + blockIdx.y * bstride;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (c0 < C) {
    for (int r = rg; r < R; r += 32) {
      float v[8];
      if constexpr (sizeof(T) == 2) ld8(reinterpret_cast<const bf16*>(base) + r * ld + c0, v);
      else ld8f(reinterpret_cast<const float*>(base) + r * ld + c0, v);
#pragma unroll
      for (int k = 0; k < 8; k++) acc[k] += v[k];
    }
  }
#pragma unroll
  for (int k = 0; k < 8; k++) red[rg][cg * 8 + k] = acc[k];
  __syncthreads();
  if (threadIdx.x < 64 && blockIdx.x * 64 + threadIdx.x < C) {
    float s = 0.f;
    for (int i = 0; i < 32; i++) s += red[i][threadIdx.x];
    out[(size_t)blockIdx.y * C + blockIdx.x * 64 + threadIdx.x] = s;
  }
}

// several column sums in one launch: segment s = (in, R, C, ld, bf16?, out). Each CTA sums 64 columns over CS_RS rows into the workspace;
// the last CTA of a column block (atomic ticket, reset after use) adds the row-split partials in order: one launch, deterministic.
#define NCS 64
#define CS_RS 128
struct ColArgs {
  const void* in[NCS]; float* out[NCS]; long long ld[NCS];
  int R[NCS], C[NCS], bf[NCS], acc[NCS], cta0[NCS + 1], wofs[NCS], cofs[NCS]; int n;
};
__global__ void __launch_bounds__(256) k_colsum_multi(ColArgs a, float* __restrict__ ws, int* __restrict__ cnt) {
  __shared__ float red[32][64 + 1];
  __shared__ int last;
  int s = 0;
  while (blockIdx.x >= a.cta0[s + 1]) s++;
  const int R = a.R[s], C = a.C[s], ncb = (C + 63) / 64, nrs = (R + CS_RS - 1) / CS_RS;
  const int li = blockIdx.x - a.cta0[s], cb = li % ncb, rsi = li / ncb;
  const int cg = threadIdx.x & 7, rg = threadIdx.x >> 3, c0 = cb * 64 + cg * 8, r0 = rsi * CS_RS, r1 = min(R, r0 + CS_RS);
  const long long ld = a.ld[s];
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (c0 < C) {
    if (a.bf[s]) {
      const bf16* p = reinterpret_cast<const bf16*>(a.in[s]) + c0;
#pragma unroll
      for (int r = r0 + rg; r < r1; r += 32) { float v[8]; ld8(p + r * ld, v);
#pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += v[k]; }
    } else {
      const float* p = reinterpret_cast<const float*>(a.in[s]) + c0;
#pragma unroll
      for (int r = r0 + rg; r < r1; r += 32) { float v[8]; ld8f(p + r * ld, v);
#pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += v[k]; }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; k++) red[rg][cg * 8 + k] = acc[k];
  __syncthreads();
  float* wp = ws + a.wofs[s];
  if (threadIdx.x < 64) {
    float t = 0.f;
    for (int i = 0; i < 32; i++) t += red[i][threadIdx.x];
    if (nrs == 1) { if (cb * 64 + threadIdx.x < C) { float* o = a.out[s] + cb * 64 + threadIdx.x; *o = a.acc[s] ? *o + t : t; } }
    else wp[((size_t)rsi * ncb + cb) * 64 + threadIdx.x] = t;
  }
  if (nrs == 1) return;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int ticket = atomicAdd(cnt + a.cofs[s] + cb, 1);
    last = ticket == nrs - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (threadIdx.x < 64 && cb * 64 + threadIdx.x < C) {
    float t = 0.f;
    for (int i = 0; i < nrs; i++) t += __ldcg(wp + ((size_t)i * ncb + cb) * 64 + threadIdx.x);
    float* o = a.out[s] + cb * 64 + threadIdx.x; *o = a.acc[s] ? *o + t : t;
  }
  if (threadIdx.x == 0) cnt[a.cofs[s] + cb] = 0;
}

// ------------------------------------------------------------------------------------------------ segmented fp32 -> bf16 cast
// segment s: n[s] elements from src[s] (nullptr: zeros) to dst + off[s]; grid (chunks of 4096, segments)
#define NSEG 192
struct SegArgs { const float* src[NSEG]; long long off[NSEG + 1]; };
__global__ void __launch_bounds__(256) k_cast(SegArgs a, bf16* __restrict__ dst) {
  const int s = blockIdx.y;
  const long long o = a.off[s], n = a.off[s + 1] - o;
  const long long i = (long long)blockIdx.x * 4096 + threadIdx.x * 4;
  if (i >= n) return;
  const float* src = a.src[s];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const long long e = i + j * 1024;
    if (e < n) {
      float4 v = src ? *reinterpret_cast<const float4*>(src + e) : make_float4(0.f, 0.f, 0.f, 0.f);
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&lo); u.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(dst + o + e) = u;
    }
  }
}

#include "attn_core.cuh"

// ================================================================================================ host
#define S() at::cuda::getCurrentCUDAStream()
#define BF(t) reinterpret_cast<bf16*>((t).data_ptr())
#define CBF(t) reinterpret_cast<const bf16*>((t).data_ptr())
#define F32(t) (t).data_ptr<float>()
#define U8(t) (t).data_ptr<uint8_t>()
#define CHK(M, D) TORCH_CHECK((D) == 768 && (M) % 4 == 0, "row kernels built for D = 768, M % 4 == 0")
#define RGRID(M) ((M) / 4)

void r1_fwd(at::Tensor x, at::Tensor mask, at::Tensor ya, at::Tensor bga, at::Tensor wn, at::Tensor h, at::Tensor r1, at::Tensor r2, double eps) {
  int M = x.size(0); CHK(M, x.size(1));
  k_r1_fwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), BF(h), F32(r1), F32(r2), (float)eps);
}
void r1_bwd(at::Tensor dh, at::Tensor x, at::Tensor mask, at::Tensor ya, at::Tensor bga, at::Tensor wn, at::Tensor r1, at::Tensor r2, at::Tensor dx0p,
            at::Tensor dx, at::Tensor dya, at::Tensor part) {
  int M = x.size(0); CHK(M, x.size(1));
  k_r1_bwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(dh), CBF(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), F32(r1), F32(r2), F32(dx0p), BF(dx), BF(dya),
                                         dya.stride(0), F32(part));
}
void qk_fwd(at::Tensor P, at::Tensor wq, at::Tensor wk, at::Tensor QK, at::Tensor rq, at::Tensor rk, double eps) {
  int M = P.size(0); CHK(M, P.size(1) / 4);
  k_qk_fwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(P), P.stride(0), F32(wq), F32(wk), BF(QK), F32(rq), F32(rk), (float)eps);
}
void qk_bwd(at::Tensor dqp, at::Tensor dk, at::Tensor dv, at::Tensor P, at::Tensor wq, at::Tensor wk, at::Tensor rq, at::Tensor rk, at::Tensor dP, at::Tensor part) {
  int M = P.size(0); CHK(M, P.size(1) / 4);
  k_qk_bwd<3><<<RGRID(M), 128, 0, S()>>>(F32(dqp), dqp.size(0), F32(dk), F32(dv), dk.size(0), CBF(P), P.stride(0), F32(wq), F32(wk), F32(rq), F32(rk), BF(dP), F32(part), M);
}
void r3_fwd(at::Tensor y1, at::Tensor x, at::Tensor mask, at::Tensor yb, at::Tensor bgb, at::Tensor ys, at::Tensor x1, at::Tensor t, at::Tensor r3, double eps) {
  int M = x.size(0); CHK(M, x.size(1));
  if (x1.scalar_type() == at::kFloat)
    k_r3_fwd<3, float><<<RGRID(M), 128, 0, S()>>>(CBF(y1), CBF(x), U8(mask), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), F32(x1), BF(t), F32(r3), (float)eps);
  else
    k_r3_fwd<3, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(y1), CBF(x), U8(mask), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), BF(x1), BF(t), F32(r3), (float)eps);
}
void r3_bwd(at::Tensor dt, at::Tensor dout, at::Tensor x1, at::Tensor r3, at::Tensor yb, at::Tensor bgb, at::Tensor ys, at::Tensor y1, at::Tensor mask,
            at::Tensor dy1, at::Tensor dyb, at::Tensor dys, at::Tensor dx0p, at::Tensor part) {
  int M = x1.size(0); CHK(M, x1.size(1));
  k_r3_bwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(dt), CBF(dout), CBF(x1), F32(r3), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), CBF(y1), U8(mask), BF(dy1),
                                         BF(dyb), dyb.stride(0), BF(dys), dys.stride(0), F32(dx0p), F32(part));
}
void r4_fwd(at::Tensor y2, at::Tensor x1, at::Tensor ys, at::Tensor mask, at::Tensor out) {
  int M = x1.size(0); CHK(M, x1.size(1));
  if (x1.scalar_type() == at::kFloat) k_r4_fwd<3, float><<<RGRID(M), 128, 0, S()>>>(CBF(y2), F32(x1), CBF(ys), ys.stride(0), U8(mask), BF(out));
  else k_r4_fwd<3, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(y2), CBF(x1), CBF(ys), ys.stride(0), U8(mask), BF(out));
}
void r4_bwd(at::Tensor dout, at::Tensor y2, at::Tensor ys, at::Tensor mask, at::Tensor dy2, at::Tensor dys) {
  int M = y2.size(0); CHK(M, y2.size(1));
  k_r4_bwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(dout), CBF(y2), CBF(ys), ys.stride(0), U8(mask), BF(dy2), BF(dys), dys.stride(0));
}
void swiglu_fwd(at::Tensor U, at::Tensor hs) {
  int M = U.size(0), F = U.size(1) / 2;
  k_swiglu_fwd<<<528, 256, 0, S()>>>(CBF(U), BF(hs), M, F);
}
void swiglu_bwd(at::Tensor dhs, at::Tensor U, at::Tensor dU) {
  int M = U.size(0), F = U.size(1) / 2;
  k_swiglu_bwd<<<528, 256, 0, S()>>>(CBF(dhs), CBF(U), BF(dU), M, F);
}
void attn_prep(at::Tensor dog, at::Tensor O, at::Tensor P, at::Tensor dO, at::Tensor dP, at::Tensor Dd, int64_t N, int64_t H) {
  int M = dog.size(0); CHK(M, dog.size(1));
  k_attn_prep<3><<<RGRID(M), 128, 0, S()>>>(CBF(dog), CBF(O), CBF(P), P.stride(0), BF(dO), BF(dP), F32(Dd), N, H);
}
void cond_fwd(at::Tensor cond, at::Tensor wc, at::Tensor chs, at::Tensor rs, double eps) {
  int M = cond.size(0);
  TORCH_CHECK(cond.size(1) == 256 && M % 4 == 0 && cond.is_contiguous());
  k_cond_fwd<<<M / 4, 128, 0, S()>>>(CBF(cond), F32(wc), wc.size(0), BF(chs), F32(rs), M, (float)eps);
}
// dwcs[k]: fp32 [256] output of AdaLN k's norm weight gradient, added into when acc[k] != 0
void cond_bwd_acc(at::Tensor dchs, at::Tensor cond, at::Tensor rs, at::Tensor wc, at::Tensor dcs, at::Tensor dcond, std::vector<at::Tensor> dwcs,
                  std::vector<int64_t> acc) {
  int M = cond.size(0), K = wc.size(0);
  TORCH_CHECK(K <= 64 && (int)dwcs.size() == K && (acc.empty() || (int)acc.size() == K));
  RowOut ro;
  for (int k = 0; k < K; k++) {
    TORCH_CHECK(dwcs[k].scalar_type() == at::kFloat && dwcs[k].is_contiguous() && dwcs[k].numel() == 256);
    ro.p[k] = F32(dwcs[k]); ro.acc[k] = acc.empty() ? 0 : (int)(acc[k] != 0);
  }
  if (dcond.scalar_type() == at::kFloat) k_cond_bwd<float><<<M / 4, 128, 0, S()>>>(F32(dchs), CBF(cond), F32(rs), F32(wc), K, F32(dcs), F32(dcond), M);
  else {
    TORCH_CHECK(dcond.scalar_type() == at::kBFloat16, "dcond: fp32 or bf16");
    k_cond_bwd<bf16><<<M / 4, 128, 0, S()>>>(F32(dchs), CBF(cond), F32(rs), F32(wc), K, F32(dcs), BF(dcond), M);
  }
  k_cond_dw<<<dim3(256 / 32, K), 256, 0, S()>>>(F32(dchs), CBF(cond), F32(rs), ro, M);
}
void cond_bwd(at::Tensor dchs, at::Tensor cond, at::Tensor rs, at::Tensor wc, at::Tensor dcs, at::Tensor dcond, at::Tensor dwc) {
  std::vector<at::Tensor> rows;
  for (int k = 0; k < wc.size(0); k++) rows.push_back(dwc[k]);
  cond_bwd_acc(dchs, cond, rs, wc, dcs, dcond, rows, {});
}
// in [batch][R][C] with row stride ld and batch stride bstride (elements) -> out [batch][C] fp32
void colsum(at::Tensor in, int64_t batch, int64_t R, int64_t C, int64_t ld, int64_t bstride, at::Tensor out) {
  TORCH_CHECK(C % 8 == 0 && ld % 8 == 0);
  dim3 g((C + 63) / 64, batch);
  if (in.scalar_type() == at::kBFloat16) k_colsum<bf16><<<g, 256, 0, S()>>>(CBF(in), R, C, ld, bstride, F32(out));
  else k_colsum<float><<<g, 256, 0, S()>>>(F32(in), R, C, ld, bstride, F32(out));
}
// column sums of several [R, C] (row stride ld) bf16 / fp32 matrices into fp32 [C] outputs, one launch; cnt: int32 tickets, all zero
// accum[i] != 0: add segment i into its output instead of writing it
void colsum_multi_acc(std::vector<at::Tensor> ins, std::vector<at::Tensor> outs, std::vector<int64_t> accum, at::Tensor cnt) {
  ColArgs a; a.n = ins.size(); a.cta0[0] = 0;
  TORCH_CHECK(a.n <= NCS && outs.size() == ins.size() && (accum.empty() || accum.size() == ins.size()));
  int wtot = 0, ctot = 0;
  for (int i = 0; i < a.n; i++) {
    const at::Tensor& t = ins[i];
    TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 && t.size(1) % 8 == 0 && t.stride(0) % 8 == 0);
    TORCH_CHECK(outs[i].scalar_type() == at::kFloat && outs[i].is_contiguous() && outs[i].numel() == t.size(1));
    a.in[i] = t.data_ptr(); a.out[i] = outs[i].data_ptr<float>(); a.ld[i] = t.stride(0); a.R[i] = t.size(0); a.C[i] = t.size(1);
    a.bf[i] = t.scalar_type() == at::kBFloat16; a.acc[i] = accum.empty() ? 0 : (int)(accum[i] != 0);
    const int ncb = (a.C[i] + 63) / 64, nrs = (a.R[i] + CS_RS - 1) / CS_RS;
    a.cta0[i + 1] = a.cta0[i] + ncb * nrs;
    a.wofs[i] = wtot; wtot += ncb * nrs * 64;
    a.cofs[i] = ctot; ctot += ncb;
  }
  TORCH_CHECK(cnt.scalar_type() == at::kInt && cnt.numel() >= ctot, "colsum tickets: ", ctot);
  auto ws = at::empty({std::max(wtot, 1)}, ins[0].options().dtype(at::kFloat));
  k_colsum_multi<<<a.cta0[a.n], 256, 0, S()>>>(a, ws.data_ptr<float>(), cnt.data_ptr<int>());
}
void colsum_multi(std::vector<at::Tensor> ins, std::vector<at::Tensor> outs, at::Tensor cnt) { colsum_multi_acc(ins, outs, {}, cnt); }
// segments: (src or None, numel) in order into dst (bf16, total numel)
void cast_seg(std::vector<c10::optional<at::Tensor>> src, std::vector<int64_t> numel, at::Tensor dst) {
  SegArgs a; const int n = src.size();
  TORCH_CHECK(n <= NSEG && (int)numel.size() == n);
  a.off[0] = 0;
  long long mx = 0;
  for (int i = 0; i < n; i++) {
    TORCH_CHECK(numel[i] % 4 == 0);
    if (src[i].has_value()) {
      const at::Tensor& t = *src[i];
      TORCH_CHECK(t.is_contiguous() && t.scalar_type() == at::kFloat && t.numel() == numel[i]);
      a.src[i] = t.data_ptr<float>();
    } else a.src[i] = nullptr;
    a.off[i + 1] = a.off[i] + numel[i];
    mx = std::max(mx, (long long)numel[i]);
  }
  TORCH_CHECK(dst.numel() == a.off[n] && dst.scalar_type() == at::kBFloat16);
  k_cast<<<dim3((mx + 4095) / 4096, n), 256, 0, S()>>>(a, BF(dst));
}

template <int NB, bool SAVE, int KS, class BT>
static void fwd_launch_t(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor O, at::Tensor OG, at::Tensor lse, int B, int H) {
#ifdef RFD4_SM86
  constexpr int STAGES = NB < 2 ? NB : 2;
  const int smem = 8192 + 2 * STAGES * 8192;
#else
  const int smem = 8192 + 2 * NB * 8192 + (KS == 2 ? 4 * 32 * 36 * 4 : 0);
#endif
  auto k = k_attn_fwd<NB, SAVE, KS, BT>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<dim3(NB, H, B), 128 * KS, smem, S()>>>(CBF(QK), CBF(P), reinterpret_cast<const BT*>(bias.data_ptr()), SAVE ? BF(O) : nullptr, BF(OG),
                                             SAVE ? F32(lse) : nullptr, H, 0.125f * LOG2E);
}
template <int NB, bool SAVE, int KS>
static void fwd_launch(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor O, at::Tensor OG, at::Tensor lse, int B, int H) {
  if (bias.scalar_type() == at::kFloat) fwd_launch_t<NB, SAVE, KS, float>(QK, P, bias, O, OG, lse, B, H);
  else fwd_launch_t<NB, SAVE, KS, bf16>(QK, P, bias, O, OG, lse, B, H);
}
template <int NB>
static void fwd_nb(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor O, at::Tensor OG, at::Tensor lse, int B, int H, bool save, int ks) {
#ifndef RFD4_SM86
  if constexpr (NB % 2 == 0) {
    if (ks == 2) {
      if (save) fwd_launch<NB, true, 2>(QK, P, bias, O, OG, lse, B, H); else fwd_launch<NB, false, 2>(QK, P, bias, O, OG, lse, B, H);
      return;
    }
  }
#endif
  if (save) fwd_launch<NB, true, 1>(QK, P, bias, O, OG, lse, B, H); else fwd_launch<NB, false, 1>(QK, P, bias, O, OG, lse, B, H);
}
// ks: key splits of the forward core (1, or 2 when N / 64 is even)
void attn_fwd(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor O, at::Tensor OG, at::Tensor lse, bool save, int64_t ks) {
  const int B = bias.size(0), H = bias.size(1), N = bias.size(2);
  TORCH_CHECK(QK.size(1) == 2 * H * 64 && N % 64 == 0 && bias.is_contiguous());
#define FW(nb) case nb: fwd_nb<nb>(QK, P, bias, O, OG, lse, B, H, save, ks); break;
  switch (N / 64) { FW(1) FW(2) FW(3) FW(4) FW(5) FW(6) FW(7) FW(8) default: TORCH_CHECK(false, "attention: N up to 512"); }
#undef FW
}
template <int NB, int QS, class BT, class DT>
static void bwd_launch_t(at::Tensor QK, at::Tensor P, at::Tensor dO, at::Tensor bias, at::Tensor lse, at::Tensor Dd, at::Tensor dbias,
                       at::Tensor dqp, at::Tensor dk, at::Tensor dv, int B, int H) {
  const int smem = 16384 + 2 * (16384 + 4096 * sizeof(BT)) + 8192 + 2 * 128 * 4;
  auto k = k_attn_bwd<NB, QS, BT, DT>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<dim3(NB, H, B * QS), 128, smem, S()>>>(CBF(QK), CBF(P), CBF(dO), reinterpret_cast<const BT*>(bias.data_ptr()), F32(lse), F32(Dd), reinterpret_cast<DT*>(dbias.data_ptr()),
                                             F32(dqp), F32(dk), F32(dv), H, 0.125f * LOG2E, 0.125f);
}
template <int NB, int QS>
static void bwd_launch(at::Tensor QK, at::Tensor P, at::Tensor dO, at::Tensor bias, at::Tensor lse, at::Tensor Dd, at::Tensor dbias,
                       at::Tensor dqp, at::Tensor dk, at::Tensor dv, int B, int H) {
  const bool d32 = dbias.scalar_type() == at::kFloat;
  TORCH_CHECK(d32 || dbias.scalar_type() == at::kBFloat16, "dbias: fp32 or bf16");
  if (bias.scalar_type() == at::kFloat) {
    if (d32) bwd_launch_t<NB, QS, float, float>(QK, P, dO, bias, lse, Dd, dbias, dqp, dk, dv, B, H);
    else bwd_launch_t<NB, QS, float, bf16>(QK, P, dO, bias, lse, Dd, dbias, dqp, dk, dv, B, H);
  } else {
    TORCH_CHECK(!d32, "a bf16 bias takes a bf16 dbias");
    bwd_launch_t<NB, QS, bf16, bf16>(QK, P, dO, bias, lse, Dd, dbias, dqp, dk, dv, B, H);
  }
}
// the query split QS of the backward core = dk.size(0) = dv.size(0) (1, or 2 when N / 64 is even)
void attn_bwd(at::Tensor QK, at::Tensor P, at::Tensor dO, at::Tensor bias, at::Tensor lse, at::Tensor Dd, at::Tensor dbias, at::Tensor dqp,
              at::Tensor dk, at::Tensor dv) {
  const int B = bias.size(0), H = bias.size(1), N = bias.size(2), qs = dk.size(0);
  TORCH_CHECK(dv.size(0) == qs && (qs == 1 || (qs == 2 && (N / 64) % 2 == 0)), "query split");
#define BW(nb) case nb: if constexpr (nb % 2 == 0) { if (qs == 2) { bwd_launch<nb, 2>(QK, P, dO, bias, lse, Dd, dbias, dqp, dk, dv, B, H); break; } } \
                        bwd_launch<nb, 1>(QK, P, dO, bias, lse, Dd, dbias, dqp, dk, dv, B, H); break;
  switch (N / 64) { BW(1) BW(2) BW(3) BW(4) BW(5) BW(6) BW(7) BW(8) default: TORCH_CHECK(false, "attention: N up to 512"); }
#undef BW
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Grouped weight gradients: out_i [R, C] fp32 (row-major, contiguous) = A_i^T B_i for A_i [M, R] bf16 (row stride lda, the same for all i)
// and B_i [M, C] bf16 (row stride ldb), as ONE cuBLAS pointer-array batched GEMM (beta 0: write; 1: add). The pointer arrays are written
// on the device by a small kernel from its arguments (CUDA-graph safe: no host copy).
#define WG_MAX 96
struct WgPtrs { const void* a[WG_MAX]; const void* b[WG_MAX]; void* c[WG_MAX]; int n; };
__global__ void k_wg_ptrs(WgPtrs p, const void** pa, const void** pb, void** pc) {
  const int i = threadIdx.x;
  if (i < p.n) { pa[i] = p.b[i]; pb[i] = p.a[i]; pc[i] = p.c[i]; }   // column-major: out^T [C, R] = B^T A
}
void wgrad_group(std::vector<at::Tensor> As, std::vector<at::Tensor> Bs, std::vector<at::Tensor> outs, int64_t add) {
  const int n = (int)As.size();
  TORCH_CHECK(n >= 1 && n <= WG_MAX && (int)Bs.size() == n && (int)outs.size() == n);
  const int64_t M = As[0].size(0), R = As[0].size(1), C = Bs[0].size(1), lda = As[0].stride(0), ldb = Bs[0].stride(0);
  WgPtrs p{};
  p.n = n;
  for (int i = 0; i < n; i++) {
    TORCH_CHECK(As[i].scalar_type() == at::kBFloat16 && Bs[i].scalar_type() == at::kBFloat16 && outs[i].scalar_type() == at::kFloat);
    TORCH_CHECK(As[i].size(0) == M && As[i].size(1) == R && As[i].stride(1) == 1 && As[i].stride(0) == lda, "A ", i);
    TORCH_CHECK(Bs[i].size(0) == M && Bs[i].size(1) == C && Bs[i].stride(1) == 1 && Bs[i].stride(0) == ldb, "B ", i);
    TORCH_CHECK(outs[i].is_contiguous() && outs[i].numel() == R * C, "out ", i);
    p.a[i] = As[i].data_ptr(); p.b[i] = Bs[i].data_ptr(); p.c[i] = outs[i].data_ptr();
  }
  auto arr = at::empty({3 * n}, As[0].options().dtype(at::kLong));
  void** base = reinterpret_cast<void**>(arr.data_ptr());
  const void** pa = const_cast<const void**>(base);
  const void** pb = const_cast<const void**>(base + n);
  void** pc = base + 2 * n;
  k_wg_ptrs<<<1, WG_MAX, 0, S()>>>(p, pa, pb, pc);
  cublasHandle_t h = at::cuda::getCurrentCUDABlasHandle();   // on the current stream, with PyTorch's workspace
  const float alpha = 1.f, beta = add ? 1.f : 0.f;
  const cublasStatus_t st = cublasGemmBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_T, (int)C, (int)R, (int)M, &alpha, pa, CUDA_R_16BF, (int)ldb, pb,
                                                CUDA_R_16BF, (int)lda, &beta, pc, CUDA_R_32F, (int)C, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmBatchedEx: ", (int)st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wgrad_group", &wgrad_group);
  m.def("r1_fwd", &r1_fwd); m.def("r1_bwd", &r1_bwd); m.def("qk_fwd", &qk_fwd); m.def("qk_bwd", &qk_bwd);
  m.def("r3_fwd", &r3_fwd); m.def("r3_bwd", &r3_bwd); m.def("r4_fwd", &r4_fwd); m.def("r4_bwd", &r4_bwd);
  m.def("swiglu_fwd", &swiglu_fwd); m.def("swiglu_bwd", &swiglu_bwd); m.def("attn_prep", &attn_prep);
  m.def("attn_fwd", &attn_fwd); m.def("attn_bwd", &attn_bwd); m.def("cast_seg", &cast_seg); m.def("colsum", &colsum); m.def("colsum_multi", &colsum_multi); m.def("colsum_multi_acc", &colsum_multi_acc); m.def("cond_bwd_acc", &cond_bwd_acc);
  m.def("cond_fwd", &cond_fwd); m.def("cond_bwd", &cond_bwd);
}
