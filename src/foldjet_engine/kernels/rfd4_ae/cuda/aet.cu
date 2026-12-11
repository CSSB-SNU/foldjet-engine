// aet.cu -- RFD4-Proteina AE blocks (MultiheadAttnAndTransition, norm type "layer_norm", no pair bias), training row kernels, H100.
//
// The LayerNorm sibling of kernels/rfd4_token/cuda/tok.cu (RMSNorm): the same block, the same one-warp-per-768-wide-row layout (every
// global load of the row issued first, fp32 math, bf16 storage, fixed-order sums), forward kernels that keep the row statistics
// (mean, rstd) and backward kernels that recompute the normalized values from them. The attention core, SwiGLU, R4 and the
// column sums are tok.cu's (called from ops.py); this file holds what differs with LayerNorm:
//   R1   x0 = m x;  a = m (LN(x0) sigmoid(pg1 + bg1) + b1);  h = LN(a) wn + bn
//   R2   qn = LN(q) wq + bq,  kn = LN(k) wk + bk                      (over the full 768)
//   R3   x1 = m (y1 sigmoid(ps1) + m x0);  t = m (LN(x1) sigmoid(pg2 + bg2) + b2)
//   cond n_k = LN(cond) wc_k + bc_k for the K = 2 L norm_conds of all the blocks (C = 128)
// LayerNorm backward of y = n w + b, n = (x - mu) r:  dn = dy w;  dx = r (dn - mean(dn) - n mean(dn n));  dw = sum dy n;  db = sum dy.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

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
DEVI float sigm(float a) { return 1.f / (1.f + __expf(-a)); }

#define ROW const int row = blockIdx.x * 4 + (threadIdx.x >> 5)
#define LANE (threadIdx.x & 31)
#define COL(c) (((c) * 32 + LANE) * 8)
template <int CH> DEVI void ldrow(uint4 (&r)[CH], const bf16* p) {
#pragma unroll
  for (int c = 0; c < CH; c++) r[c] = *reinterpret_cast<const uint4*>(p + COL(c));
}

// the CTA's 4 rows summed per column -> part[blockIdx.x][0:D] (fixed order)
template <int CH>
DEVI void col_partial(const float (&acc)[CH][8], float* part, int ldpart, int off) {
  constexpr int D = CH * 256;
  __shared__ float red[4][D];
  const int w = threadIdx.x >> 5;
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) red[w][COL(c) + k] = acc[c][k];
  __syncthreads();
  for (int i = threadIdx.x; i < D; i += blockDim.x) part[(size_t)blockIdx.x * ldpart + off + i] = (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]);
}

// two-pass LayerNorm statistics of the warp's row held in registers
template <int CH> DEVI void ln_stats(const float (&v)[CH][8], float eps, float& mu, float& r) {
  constexpr int D = CH * 256;
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) s += v[c][k];
  mu = wsum(s) / D;
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++)
#pragma unroll
    for (int k = 0; k < 8; k++) { const float d = v[c][k] - mu; ss += d * d; }
  r = rsqrtf(wsum(ss) / D + eps);
}

// ------------------------------------------------------------------------------------------------ R1: AdaLN 1 + node LayerNorm
// st[row] = (mu1, r1, mu2, r2)
template <int CH>
__global__ void __launch_bounds__(128) k_r1_fwd(const bf16* __restrict__ x, const uint8_t* __restrict__ mask, const bf16* __restrict__ ya, int ldya,
                                                const float* __restrict__ bga, const float* __restrict__ wn, const float* __restrict__ bn,
                                                bf16* __restrict__ h, float4* __restrict__ st, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 X[CH], G[CH], Bt[CH];
  ldrow<CH>(X, x + (size_t)row * D); ldrow<CH>(G, ya + (size_t)row * ldya); ldrow<CH>(Bt, ya + (size_t)row * ldya + D);
  const float m = mask[row] ? 1.f : 0.f;
  float v[CH][8];
#pragma unroll
  for (int c = 0; c < CH; c++) {
    cvt8(X[c], v[c]);
#pragma unroll
    for (int k = 0; k < 8; k++) v[c][k] *= m;
  }
  float mu1, r1;
  ln_stats<CH>(v, eps, mu1, r1);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], gb[8];
    cvt8(G[c], g); cvt8(Bt[c], b); ld8f(bga + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) v[c][k] = m * ((v[c][k] - mu1) * r1 * sigm(g[k] + gb[k]) + b[k]);
  }
  float mu2, r2;
  ln_stats<CH>(v, eps, mu2, r2);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float o[8], w[8], bb[8];
    ld8f(wn + COL(c), w); ld8f(bn + COL(c), bb);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = (v[c][k] - mu2) * r2 * w[k] + bb[k];
    st8(h + (size_t)row * D + COL(c), o);
  }
  if (LANE == 0) st[row] = make_float4(mu1, r1, mu2, r2);
}

// dx = m (dx0 + dx0p); dya = (d pg1 | d b1); part[cta][0:D] = column sums of dh * hhat (the node norm's dw)
template <int CH>
__global__ void __launch_bounds__(128) k_r1_bwd(const bf16* __restrict__ dh, const bf16* __restrict__ x, const uint8_t* __restrict__ mask,
                                                const bf16* __restrict__ ya, int ldya, const float* __restrict__ bga, const float* __restrict__ wn,
                                                const float4* __restrict__ st, const float* __restrict__ dx0p, bf16* __restrict__ dx,
                                                bf16* __restrict__ dya, int lddya, float* __restrict__ part) {
  constexpr int D = CH * 256;
  ROW;
  uint4 X[CH], G[CH], Bt[CH], DH[CH];
  ldrow<CH>(X, x + (size_t)row * D); ldrow<CH>(G, ya + (size_t)row * ldya); ldrow<CH>(Bt, ya + (size_t)row * ldya + D);
  ldrow<CH>(DH, dh + (size_t)row * D);
  const float m = mask[row] ? 1.f : 0.f;
  const float4 s4 = st[row];
  const float mu1 = s4.x, r1 = s4.y, mu2 = s4.z, r2 = s4.w;
  float n1[CH][8], gs[CH][8], ah[CH][8], dA[CH][8], acc[CH][8], sum1 = 0.f, sum2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float x0[8], g[8], b[8], d[8], w[8], gb[8];
    cvt8(X[c], x0); cvt8(G[c], g); cvt8(Bt[c], b); cvt8(DH[c], d); ld8f(wn + COL(c), w); ld8f(bga + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      n1[c][k] = (m * x0[k] - mu1) * r1;
      gs[c][k] = sigm(g[k] + gb[k]);
      ah[c][k] = (m * (n1[c][k] * gs[c][k] + b[k]) - mu2) * r2;
      acc[c][k] = d[k] * ah[c][k];
      dA[c][k] = d[k] * w[k];
      sum1 += dA[c][k];
      sum2 += dA[c][k] * ah[c][k];
    }
  }
  sum1 = wsum(sum1) / D;
  sum2 = wsum(sum2) / D;
  float t1 = 0.f, t2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float dg[8], db[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float da = m * r2 * (dA[c][k] - sum1 - ah[c][k] * sum2);     // d a, masked
      db[k] = da;
      dg[k] = da * n1[c][k] * gs[c][k] * (1.f - gs[c][k]);
      dA[c][k] = da * gs[c][k];                                            // d n1
      t1 += dA[c][k];
      t2 += dA[c][k] * n1[c][k];
    }
    st8(dya + (size_t)row * lddya + COL(c), dg); st8(dya + (size_t)row * lddya + D + COL(c), db);
  }
  t1 = wsum(t1) / D;
  t2 = wsum(t2) / D;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float o[8], p[8];
    ld8f(dx0p + (size_t)row * D + COL(c), p);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * (r1 * (dA[c][k] - t1 - n1[c][k] * t2) + p[k]);
    st8(dx + (size_t)row * D + COL(c), o);
  }
  col_partial<CH>(acc, part, D, 0);
}

// ------------------------------------------------------------------------------------------------ R2: q / k LayerNorm (affine, over D)
// st[row] = (mu_q, r_q, mu_k, r_k)
template <int CH>
__global__ void __launch_bounds__(128) k_qk_fwd(const bf16* __restrict__ P, int ldp, const float* __restrict__ wq, const float* __restrict__ bq,
                                                const float* __restrict__ wk, const float* __restrict__ bk, bf16* __restrict__ QK,
                                                float4* __restrict__ st, float eps) {
  constexpr int D = CH * 256;
  ROW;
  uint4 V[2][CH];
  ldrow<CH>(V[0], P + (size_t)row * ldp); ldrow<CH>(V[1], P + (size_t)row * ldp + D);
  float stat[4];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    float v[CH][8], mu, r;
#pragma unroll
    for (int c = 0; c < CH; c++) cvt8(V[s][c], v[c]);
    ln_stats<CH>(v, eps, mu, r);
    stat[2 * s] = mu; stat[2 * s + 1] = r;
    const float* w = s ? wk : wq;
    const float* bb = s ? bk : bq;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float ww[8], b8[8], o[8];
      ld8f(w + COL(c), ww); ld8f(bb + COL(c), b8);
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = (v[c][k] - mu) * r * ww[k] + b8[k];
      st8(QK + (size_t)row * 2 * D + s * D + COL(c), o);
    }
  }
  if (LANE == 0) st[row] = make_float4(stat[0], stat[1], stat[2], stat[3]);
}

// dq = sum of the NT fp32 partials dqp[t], dk fp32; writes dP[:, 0:D] / dP[:, D:2D] (bf16) and dv into dP[:, 2D:3D];
// part[cta][0:2D] = column sums of dqn qhat | dkn khat (dwq | dwk), part[cta][2D:4D] = column sums of dqn | dkn (dbq | dbk)
template <int CH>
__global__ void __launch_bounds__(128) k_qk_bwd(const float* __restrict__ dqp, int NT, const float* __restrict__ dkf, const float* __restrict__ dvf, int QS,
                                                const bf16* __restrict__ P, int ldp, const float* __restrict__ wq, const float* __restrict__ wk,
                                                const float4* __restrict__ st, bf16* __restrict__ dP, float* __restrict__ part, int M) {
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
  const float4 s4 = st[row];
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const float mu = s ? s4.z : s4.x, r = s ? s4.w : s4.y;
    const float* wt = s ? wk : wq;
    float (&d)[CH][8] = s ? dk : dq;
    float vh[CH][8], dv[CH][8], sum1 = 0.f, sum2 = 0.f;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float ww[8];
      cvt8(V[s][c], vh[c]); ld8f(wt + COL(c), ww);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        vh[c][k] = (vh[c][k] - mu) * r;
        red[w][s * D + COL(c) + k] = d[c][k] * vh[c][k];
        dv[c][k] = d[c][k] * ww[k];
        sum1 += dv[c][k];
        sum2 += dv[c][k] * vh[c][k];
      }
    }
    sum1 = wsum(sum1) / D;
    sum2 = wsum(sum2) / D;
#pragma unroll
    for (int c = 0; c < CH; c++) {
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = r * (dv[c][k] - sum1 - vh[c][k] * sum2);
      st8(dP + (size_t)row * ldp + s * D + COL(c), o);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 2 * D; i += blockDim.x) part[(size_t)blockIdx.x * 4 * D + i] = (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]);
  __syncthreads();
#pragma unroll
  for (int s = 0; s < 2; s++) {
    float (&d)[CH][8] = s ? dk : dq;
#pragma unroll
    for (int c = 0; c < CH; c++)
#pragma unroll
      for (int k = 0; k < 8; k++) red[w][s * D + COL(c) + k] = d[c][k];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 2 * D; i += blockDim.x) part[(size_t)blockIdx.x * 4 * D + 2 * D + i] = (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]);
}

// ------------------------------------------------------------------------------------------------ R3: output scale + residual + AdaLN 2
// x1 = XT(m (y1 sigmoid(ps1) + m x));  t = m (LN(x1) sigmoid(pg2 + bg2) + b2);  st[row] = (mu3, r3)
template <int CH, class XT>
__global__ void __launch_bounds__(128) k_r3_fwd(const bf16* __restrict__ y1, const bf16* __restrict__ x, const uint8_t* __restrict__ mask,
                                                const bf16* __restrict__ yb, int ldyb, const float* __restrict__ bgb, const bf16* __restrict__ ys, int ldys,
                                                XT* __restrict__ x1o, bf16* __restrict__ t, float2* __restrict__ st, float eps) {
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
    for (int k = 0; k < 8; k++) {
      v[c][k] = m * (y[k] * sigm(s[k]) + m * xx[k]);
      if constexpr (sizeof(XT) == 2) v[c][k] = __bfloat162float(__float2bfloat16(v[c][k]));
    }
    if constexpr (sizeof(XT) == 2) st8(reinterpret_cast<bf16*>(x1o) + (size_t)row * D + COL(c), v[c]);
    else st8f(reinterpret_cast<float*>(x1o) + (size_t)row * D + COL(c), v[c]);
  }
  float mu, r;
  ln_stats<CH>(v, eps, mu, r);
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], b[8], o[8], gb[8];
    cvt8(G[c], g); cvt8(Bt[c], b); ld8f(bgb + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = m * ((v[c][k] - mu) * r * sigm(g[k] + gb[k]) + b[k]);
    st8(t + (size_t)row * D + COL(c), o);
  }
  if (LANE == 0) st[row] = make_float2(mu, r);
}

// from dt (= d t) and dout: dx1 = m dout + AdaLN2 backward; dy1 = m dx1 s1 (bf16), d ps1, (d pg2 | d b2), dx0p = m dx1 (fp32);
// part[cta] = column sums of dy1 (to_out_node's bias gradient)
template <int CH>
__global__ void __launch_bounds__(128) k_r3_bwd(const bf16* __restrict__ dt, const bf16* __restrict__ dout, const bf16* __restrict__ x1,
                                                const float2* __restrict__ st, const bf16* __restrict__ yb, int ldyb, const float* __restrict__ bgb,
                                                const bf16* __restrict__ ys, int ldys, const bf16* __restrict__ y1, const uint8_t* __restrict__ mask,
                                                bf16* __restrict__ dy1, bf16* __restrict__ dyb, int lddyb, bf16* __restrict__ dys, int lddys,
                                                float* __restrict__ dx0p, float* __restrict__ part) {
  constexpr int D = CH * 256;
  ROW;
  uint4 X1[CH], G[CH], DT[CH], GO[CH], Y[CH], S1[CH];
  ldrow<CH>(X1, x1 + (size_t)row * D); ldrow<CH>(G, yb + (size_t)row * ldyb); ldrow<CH>(DT, dt + (size_t)row * D);
  ldrow<CH>(GO, dout + (size_t)row * D); ldrow<CH>(Y, y1 + (size_t)row * D); ldrow<CH>(S1, ys + (size_t)row * ldys);
  const float m = mask[row] ? 1.f : 0.f;
  const float2 s2 = st[row];
  const float mu = s2.x, r3 = s2.y;
  float n3[CH][8], dn[CH][8], acc[CH][8], sum1 = 0.f, sum2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float g[8], d[8], dg[8], db[8], gb[8];
    cvt8(X1[c], n3[c]); cvt8(G[c], g); cvt8(DT[c], d); ld8f(bgb + COL(c), gb);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      n3[c][k] = (n3[c][k] - mu) * r3;
      const float gs = sigm(g[k] + gb[k]), dd = m * d[k];
      db[k] = dd;
      dg[k] = dd * n3[c][k] * gs * (1.f - gs);
      dn[c][k] = dd * gs;
      sum1 += dn[c][k];
      sum2 += dn[c][k] * n3[c][k];
    }
    st8(dyb + (size_t)row * lddyb + COL(c), dg); st8(dyb + (size_t)row * lddyb + D + COL(c), db);
  }
  sum1 = wsum(sum1) / D;
  sum2 = wsum(sum2) / D;
#pragma unroll
  for (int c = 0; c < CH; c++) {
    float go[8], y[8], s[8], a[8], b[8], p[8];
    cvt8(GO[c], go); cvt8(Y[c], y); cvt8(S1[c], s);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float dx1 = m * (m * go[k] + r3 * (dn[c][k] - sum1 - n3[c][k] * sum2));   // m d x1 (x1 = m (...))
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
  col_partial<CH>(acc, part, D, 0);
}

// ------------------------------------------------------------------------------------------------ cond side (all blocks at once, C = 128)
// chs[k] = bf16(LN(cond) wc[k] + bc[k]) for the K norm_conds; st[row] = (mu, r); one warp per row, 4 columns per lane
__global__ void __launch_bounds__(128) k_cond_fwd(const bf16* __restrict__ cond, const float* __restrict__ wc, const float* __restrict__ bc, int K,
                                                  bf16* __restrict__ chs, float2* __restrict__ st, int M, float eps) {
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
  if (LANE == 0) st[row] = make_float2(mean, r);
}
// dcond = LayerNorm backward of g = sum_k dchs[k] wc[k], plus dcs (the output-scale Linears' input gradient, fp32)
__global__ void __launch_bounds__(128) k_cond_bwd(const float* __restrict__ dchs, const bf16* __restrict__ cond, const float2* __restrict__ st,
                                                  const float* __restrict__ wc, int K, const float* __restrict__ dcs, float* __restrict__ dcond, int M) {
  ROW;
  const int c0 = LANE * 4;
  const uint2 u = *reinterpret_cast<const uint2*>(cond + (size_t)row * 128 + c0);
  const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
  float2 f0 = __bfloat1622float2(hp[0]), f1 = __bfloat1622float2(hp[1]);
  float n[4] = {f0.x, f0.y, f1.x, f1.y};
  float g[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < K; j++) {
    const float4 e = *reinterpret_cast<const float4*>(dchs + ((size_t)j * M + row) * 128 + c0);
    const float4 w = *reinterpret_cast<const float4*>(wc + j * 128 + c0);
    g[0] += e.x * w.x; g[1] += e.y * w.y; g[2] += e.z * w.z; g[3] += e.w * w.w;
  }
  const float2 s2 = st[row];
  float sum1 = 0.f, sum2 = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) { n[k] = (n[k] - s2.x) * s2.y; sum1 += g[k]; sum2 += g[k] * n[k]; }
  sum1 = wsum(sum1) / 128;
  sum2 = wsum(sum2) / 128;
  const float4 d = *reinterpret_cast<const float4*>(dcs + (size_t)row * 128 + c0);
  const float dd[4] = {d.x, d.y, d.z, d.w};
  float o[4];
#pragma unroll
  for (int k = 0; k < 4; k++) o[k] = dd[k] + s2.y * (g[k] - sum1 - n[k] * sum2);
  *reinterpret_cast<float4*>(dcond + (size_t)row * 128 + c0) = make_float4(o[0], o[1], o[2], o[3]);
}
// dwc[k][c] = sum_m dchs[k][m][c] nhat[m][c], dbc[k][c] = sum_m dchs[k][m][c]: grid (C / 32, K), 256 threads = 32 columns x 8 row groups
__global__ void __launch_bounds__(256) k_cond_dw(const float* __restrict__ dchs, const bf16* __restrict__ cond, const float2* __restrict__ st,
                                                 float* __restrict__ dwc, float* __restrict__ dbc, int M) {
  __shared__ float red[2][8][32];
  const int c = blockIdx.x * 32 + (threadIdx.x & 31), rg = threadIdx.x >> 5, k = blockIdx.y;
  float acc = 0.f, accb = 0.f;
  for (int m = rg; m < M; m += 8) {
    const float2 s2 = st[m];
    const float e = dchs[((size_t)k * M + m) * 128 + c];
    acc += e * ((__bfloat162float(cond[(size_t)m * 128 + c]) - s2.x) * s2.y);
    accb += e;
  }
  red[0][rg][threadIdx.x & 31] = acc;
  red[1][rg][threadIdx.x & 31] = accb;
  __syncthreads();
  if (rg == 0) {
    float s = 0.f, sb = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { s += red[0][i][threadIdx.x & 31]; sb += red[1][i][threadIdx.x & 31]; }
    dwc[k * 128 + c] = s;
    dbc[k * 128 + c] = sb;
  }
}

// ================================================================================================ host
#define S() at::cuda::getCurrentCUDAStream()
#define BF(t) reinterpret_cast<bf16*>((t).data_ptr())
#define CBF(t) reinterpret_cast<const bf16*>((t).data_ptr())
#define F32(t) (t).data_ptr<float>()
#define F4(t) reinterpret_cast<float4*>((t).data_ptr())
#define CF4(t) reinterpret_cast<const float4*>((t).data_ptr())
#define F2(t) reinterpret_cast<float2*>((t).data_ptr())
#define CF2(t) reinterpret_cast<const float2*>((t).data_ptr())
#define U8(t) (t).data_ptr<uint8_t>()
#define CHK(M, D) TORCH_CHECK((D) == 768 && (M) % 4 == 0, "row kernels built for D = 768, M % 4 == 0")
#define RGRID(M) ((M) / 4)

void r1_fwd(at::Tensor x, at::Tensor mask, at::Tensor ya, at::Tensor bga, at::Tensor wn, at::Tensor bn, at::Tensor h, at::Tensor st, double eps) {
  int M = x.size(0); CHK(M, x.size(1));
  k_r1_fwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), F32(bn), BF(h), F4(st), (float)eps);
}
void r1_bwd(at::Tensor dh, at::Tensor x, at::Tensor mask, at::Tensor ya, at::Tensor bga, at::Tensor wn, at::Tensor st, at::Tensor dx0p, at::Tensor dx,
            at::Tensor dya, at::Tensor part) {
  int M = x.size(0); CHK(M, x.size(1));
  k_r1_bwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(dh), CBF(x), U8(mask), CBF(ya), ya.stride(0), F32(bga), F32(wn), CF4(st), F32(dx0p), BF(dx), BF(dya),
                                         dya.stride(0), F32(part));
}
void qk_fwd(at::Tensor P, at::Tensor wq, at::Tensor bq, at::Tensor wk, at::Tensor bk, at::Tensor QK, at::Tensor st, double eps) {
  int M = P.size(0); CHK(M, P.size(1) / 4);
  k_qk_fwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(P), P.stride(0), F32(wq), F32(bq), F32(wk), F32(bk), BF(QK), F4(st), (float)eps);
}
void qk_bwd(at::Tensor dqp, at::Tensor dk, at::Tensor dv, at::Tensor P, at::Tensor wq, at::Tensor wk, at::Tensor st, at::Tensor dP, at::Tensor part) {
  int M = P.size(0); CHK(M, P.size(1) / 4);
  k_qk_bwd<3><<<RGRID(M), 128, 0, S()>>>(F32(dqp), dqp.size(0), F32(dk), F32(dv), dk.size(0), CBF(P), P.stride(0), F32(wq), F32(wk), CF4(st), BF(dP), F32(part), M);
}
void r3_fwd(at::Tensor y1, at::Tensor x, at::Tensor mask, at::Tensor yb, at::Tensor bgb, at::Tensor ys, at::Tensor x1, at::Tensor t, at::Tensor st, double eps) {
  int M = x.size(0); CHK(M, x.size(1));
  if (x1.scalar_type() == at::kFloat)
    k_r3_fwd<3, float><<<RGRID(M), 128, 0, S()>>>(CBF(y1), CBF(x), U8(mask), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), F32(x1), BF(t), F2(st), (float)eps);
  else
    k_r3_fwd<3, bf16><<<RGRID(M), 128, 0, S()>>>(CBF(y1), CBF(x), U8(mask), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), BF(x1), BF(t), F2(st), (float)eps);
}
void r3_bwd(at::Tensor dt, at::Tensor dout, at::Tensor x1, at::Tensor st, at::Tensor yb, at::Tensor bgb, at::Tensor ys, at::Tensor y1, at::Tensor mask,
            at::Tensor dy1, at::Tensor dyb, at::Tensor dys, at::Tensor dx0p, at::Tensor part) {
  int M = x1.size(0); CHK(M, x1.size(1));
  k_r3_bwd<3><<<RGRID(M), 128, 0, S()>>>(CBF(dt), CBF(dout), CBF(x1), CF2(st), CBF(yb), yb.stride(0), F32(bgb), CBF(ys), ys.stride(0), CBF(y1), U8(mask), BF(dy1),
                                         BF(dyb), dyb.stride(0), BF(dys), dys.stride(0), F32(dx0p), F32(part));
}
void cond_fwd(at::Tensor cond, at::Tensor wc, at::Tensor bc, at::Tensor chs, at::Tensor st, double eps) {
  int M = cond.size(0);
  TORCH_CHECK(cond.size(1) == 128 && M % 4 == 0 && cond.is_contiguous());
  k_cond_fwd<<<M / 4, 128, 0, S()>>>(CBF(cond), F32(wc), F32(bc), wc.size(0), BF(chs), F2(st), M, (float)eps);
}
void cond_bwd(at::Tensor dchs, at::Tensor cond, at::Tensor st, at::Tensor wc, at::Tensor dcs, at::Tensor dcond, at::Tensor dwc, at::Tensor dbc) {
  int M = cond.size(0), K = wc.size(0);
  k_cond_bwd<<<M / 4, 128, 0, S()>>>(F32(dchs), CBF(cond), CF2(st), F32(wc), K, F32(dcs), F32(dcond), M);
  k_cond_dw<<<dim3(128 / 32, K), 256, 0, S()>>>(F32(dchs), CBF(cond), CF2(st), F32(dwc), F32(dbc), M);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("r1_fwd", &r1_fwd); m.def("r1_bwd", &r1_bwd); m.def("qk_fwd", &qk_fwd); m.def("qk_bwd", &qk_bwd);
  m.def("r3_fwd", &r3_fwd); m.def("r3_bwd", &r3_bwd); m.def("cond_fwd", &cond_fwd); m.def("cond_bwd", &cond_bwd);
}
