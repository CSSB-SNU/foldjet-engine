// Invariant point attention, the fused path (modules/ipa.py), hand-written CUDA, ONE source built for H100 (sm_90a, `ipa_fused_sm90`).
//
// Everything of AF2's IPA that is not a dense GEMM runs in a handful of kernels; the six projections and the output projection are
// cuBLAS GEMMs around them (fp32, no TF32: the point term is a cancellation).
//
//   fwd  prep   proj [B,L,NP] -> q / k / v features in the GLOBAL frame:  qf, kf [B,L,H,28] = (scalar 16 | point 4x3),  vf [B,L,H,40] = (scalar 16 | point 8x3)
//        main   one block per (b, q), all heads: pair bias (a dot of the pair row with W_b), logits, softmax, then
//               res_scalar / res_point (global) / res_pair, the point values returned to the query's frame (R^T (x - t)), their norms,
//               written straight into the output projection's input row `feats`.
//   bwd  A      one block per (b, q): d_res_* from d feats, d attn, the softmax backward (dl), d pair, the pair-bias weight partials,
//               the query-side feature gradients, the gradient into the frame through the read-out.
//        B       one block per (b, head, 32 keys): the key-side feature gradients and the value gradients (dl^T, attn^T contractions).
//        D       the fixed-order reductions (dW_b, d bias, d point weight).
//        C       one block per token: global-frame feature gradients -> local, the gradient into R and t, the bias-free projection input grad.
//
// The point logit is AF2's -0.5 w_h sum_p |q_p - k_p|^2 written as the bilinear form w_h (<q,k> - |q|^2/2 - |k|^2/2) (kernels/ipa/common.py).
// All fp32; every reduction has a fixed order (no atomics), so a run is bitwise reproducible.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int kT = 256;
constexpr int NC = 16;           // scalar query/key channels a head
constexpr int NFK = 28;          // + 4 points x 3
constexpr int NCV = 16;          // scalar value channels
constexpr int NFV = 40;          // + 8 points x 3
constexpr int KT = 64;           // key tile (pair rows held in shared memory)
constexpr float kEps2 = 1e-16f;  // AF2's norm epsilon squared (1e-8)^2

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float4 ldg4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

template <int H, int DP>
struct Lay {
  static constexpr int OFF_S = 0;
  static constexpr int OFF_X = H * NCV;
  static constexpr int OFF_Y = OFF_X + H * 8;
  static constexpr int OFF_Z = OFF_Y + H * 8;
  static constexpr int OFF_N = OFF_Z + H * 8;
  static constexpr int OFF_P = OFF_N + H * 8;
  static constexpr int DFEAT = OFF_P + H * DP;
};

// Load the KT pair rows of (b, q) starting at key k0 into `pt` (row stride DP + 4), zero beyond the row.
template <int DP>
__device__ __forceinline__ void load_pair_tile(const float* __restrict__ pair, size_t row0, int k0, int L, float* pt) {
  const int rows = min(KT, L - k0);
  const float* src = pair + (row0 + k0) * DP;
  for (int i = threadIdx.x; i < KT * DP / 4; i += kT) {
    const int r = i / (DP / 4), c4 = i % (DP / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < rows) v = ldg4(src + (size_t)r * DP + c4 * 4);
    *reinterpret_cast<float4*>(pt + r * (DP + 4) + c4 * 4) = v;
  }
}

// ----------------------------------------------------------------------------------------------------------------- forward: prep
template <int H>
__global__ __launch_bounds__(128) void prep_fwd_k(const float* __restrict__ proj, const float* __restrict__ bq, const float* __restrict__ bk,
                                                  const float* __restrict__ bv, const float* __restrict__ R, const float* __restrict__ tr,
                                                  float* __restrict__ qf, float* __restrict__ kf, float* __restrict__ vf, int NP) {
  const size_t tok = blockIdx.x;
  const float* pr = proj + tok * NP;
  constexpr int oQP = 3 * H * 16, oKP = oQP + H * 12, oVP = oKP + H * 12;
  const float* Rm = R + tok * 9;
  const float* t = tr + tok * 3;
  for (int i = threadIdx.x; i < H * 48; i += blockDim.x) {
    const int which = i / (H * 16), r = i % (H * 16), h = r / 16, c = r % 16;
    const float v = pr[which * H * 16 + r];
    if (which == 0) qf[(tok * H + h) * NFK + c] = v;
    else if (which == 1) kf[(tok * H + h) * NFK + c] = v;
    else vf[(tok * H + h) * NFV + c] = v;
  }
  for (int i = threadIdx.x; i < H * 16; i += blockDim.x) {
    const int h = i / 16, s = i % 16;
    const float* lin;
    const float* bias;
    float* dst;
    int np, p;
    if (s < 4) { np = 4; p = s; lin = pr + oQP + h * 12; bias = bq + h * 12; dst = qf + (tok * H + h) * NFK + NC + p * 3; }
    else if (s < 8) { np = 4; p = s - 4; lin = pr + oKP + h * 12; bias = bk + h * 12; dst = kf + (tok * H + h) * NFK + NC + p * 3; }
    else { np = 8; p = s - 8; lin = pr + oVP + h * 24; bias = bv + h * 24; dst = vf + (tok * H + h) * NFV + NCV + p * 3; }
    const float l0 = lin[0 * np + p] + bias[0 * np + p];
    const float l1 = lin[1 * np + p] + bias[1 * np + p];
    const float l2 = lin[2 * np + p] + bias[2 * np + p];
    dst[0] = Rm[0] * l0 + Rm[1] * l1 + Rm[2] * l2 + t[0];
    dst[1] = Rm[3] * l0 + Rm[4] * l1 + Rm[5] * l2 + t[1];
    dst[2] = Rm[6] * l0 + Rm[7] * l1 + Rm[8] * l2 + t[2];
  }
}

// ----------------------------------------------------------------------------------------------------------------- forward: main
template <int DP, int H>
__global__ __launch_bounds__(kT) void ipa_fwd_k(const float* __restrict__ qf, const float* __restrict__ kf, const float* __restrict__ vf,
                                                const float* __restrict__ pair, const float* __restrict__ Wb, const float* __restrict__ bb,
                                                const uint8_t* __restrict__ mask, const float* __restrict__ wraw, const float* __restrict__ R,
                                                const float* __restrict__ tr, float* __restrict__ attn, float* __restrict__ feats,
                                                float* __restrict__ rpg, int L, int LP, float sw, float scale, float pw, int write_attn) {
  using LY = Lay<H, DP>;
  const int q = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  const size_t tok = (size_t)b * L + q;
  extern __shared__ __align__(16) float sm[];
  float* Wb_s = sm;                       // H * DP
  float* pt = Wb_s + H * DP;              // KT * (DP + 4)
  float* lg = pt + KT * (DP + 4);         // LP * H   [k][h]
  float* qs = lg + (size_t)LP * H;        // H * NFK
  float* rv = qs + H * NFK;               // H * NFV
  float* wv = rv + H * NFV;               // H
  float* qterm = wv + H;                  // H

  for (int i = tid; i < H * DP / 4; i += kT) reinterpret_cast<float4*>(Wb_s)[i] = ldg4(Wb + i * 4);
  for (int i = tid; i < H * NFK; i += kT) qs[i] = qf[tok * H * NFK + i];
  if (tid < H) wv[tid] = softplusf(wraw[tid]) * pw;
  __syncthreads();
  if (tid < H) {
    float qn = 0.f;
    for (int j = 0; j < 12; ++j) qn += qs[tid * NFK + NC + j] * qs[tid * NFK + NC + j];
    qterm[tid] = -0.5f * wv[tid] * qn;
  }
  __syncthreads();
  const float mq = mask[tok] ? 1.f : 0.f;

  // ---- phase A: logits (pair bias, scalar dot, point bilinear form, mask), tile by tile
  constexpr int HPT = H / 4;
  const int kl = tid & 63, hg = tid >> 6;
  for (int k0 = 0; k0 < L; k0 += KT) {
    load_pair_tile<DP>(pair, tok * L, k0, L, pt);
    __syncthreads();
    const int k = k0 + kl;
    if (k < L) {
      float acc[HPT];
#pragma unroll
      for (int i = 0; i < HPT; ++i) acc[i] = 0.f;
      const float* prow = pt + kl * (DP + 4);
#pragma unroll 4
      for (int c = 0; c < DP; c += 4) {
        const float4 x = *reinterpret_cast<const float4*>(prow + c);
#pragma unroll
        for (int i = 0; i < HPT; ++i) acc[i] += dot4(x, *reinterpret_cast<const float4*>(Wb_s + (hg * HPT + i) * DP + c));
      }
      const float mk = mask[(size_t)b * L + k] ? 1.f : 0.f;
#pragma unroll
      for (int i = 0; i < HPT; ++i) {
        const int h = hg * HPT + i;
        const float* kp = kf + (((size_t)b * L + k) * H + h) * NFK;
        const float* qh = qs + h * NFK;
        float ds = 0.f, dp = 0.f, kn = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) ds += dot4(*reinterpret_cast<const float4*>(qh + 4 * c), ldg4(kp + 4 * c));
#pragma unroll
        for (int c = 4; c < 7; ++c) {
          const float4 kv = ldg4(kp + 4 * c);
          dp += dot4(*reinterpret_cast<const float4*>(qh + 4 * c), kv);
          kn += dot4(kv, kv);
        }
        float v = sw * ds + wv[h] * (dp - 0.5f * kn) + qterm[h];
        v += acc[i] + __ldg(bb + h);
        v += -1e5f * (1.0f - mq * mk);
        lg[k * H + h] = v * scale;
      }
    }
    __syncthreads();
  }

  // ---- phase B: softmax over the keys, per head (a warp a head); the probabilities stay in `lg`
  {
    const int lane = tid & 31, warp = tid >> 5;
    for (int h = warp; h < H; h += kT / 32) {
      float m = -FLT_MAX;
      for (int k = lane; k < L; k += 32) m = fmaxf(m, lg[k * H + h]);
      m = warp_max(m);
      float s = 0.f;
      for (int k = lane; k < L; k += 32) {
        const float e = expf(lg[k * H + h] - m);
        lg[k * H + h] = e;
        s += e;
      }
      s = warp_sum(s);
      const float inv = 1.0f / s;
      for (int k = lane; k < LP; k += 32) {
        const float v = k < L ? lg[k * H + h] * inv : 0.f;
        lg[k * H + h] = v;
        if (write_attn && k < L) attn[(((size_t)b * H + h) * L + q) * L + k] = v;
      }
    }
  }
  __syncthreads();

  // ---- phase C2: value aggregation (scalar 16 + global points 24 a head), straight from L2
  {
    constexpr int NO = (H * NFV + kT - 1) / kT;
    float a[NO];
#pragma unroll
    for (int i = 0; i < NO; ++i) a[i] = 0.f;
    const float* vb = vf + (size_t)b * L * H * NFV;
#pragma unroll 16
    for (int k = 0; k < L; ++k) {
#pragma unroll
      for (int i = 0; i < NO; ++i) {
        const int o = tid + i * kT;
        if (o < H * NFV) a[i] += lg[k * H + o / NFV] * __ldg(vb + (size_t)k * H * NFV + o);
      }
    }
#pragma unroll
    for (int i = 0; i < NO; ++i) {
      const int o = tid + i * kT;
      if (o < H * NFV) rv[o] = a[i];
    }
  }

  // ---- phase C1: pair aggregation, the pair row streamed once more; two key halves, 128 threads each
  constexpr int NCQ = DP / 4, NHG = 128 / NCQ, HPG = (H + NHG - 1) / NHG;
  const int kh = tid >> 7, tl = tid & 127, c4 = tl % NCQ, hp = tl / NCQ;
  float pa[HPG][4];
#pragma unroll
  for (int i = 0; i < HPG; ++i) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0.f;
  for (int k0 = 0; k0 < L; k0 += KT) {
    load_pair_tile<DP>(pair, tok * L, k0, L, pt);
    __syncthreads();
    const int rows = min(KT, L - k0);
    for (int r = kh; r < rows; r += 2) {
      const float4 x = *reinterpret_cast<const float4*>(pt + r * (DP + 4) + 4 * c4);
#pragma unroll
      for (int i = 0; i < HPG; ++i) {
        const int h = hp * HPG + i;
        if (h < H) {
          const float wgt = lg[(k0 + r) * H + h];
          pa[i][0] += wgt * x.x; pa[i][1] += wgt * x.y; pa[i][2] += wgt * x.z; pa[i][3] += wgt * x.w;
        }
      }
    }
    __syncthreads();
  }
  float* sc = pt;  // [H][DP] second-half partials
  if (kh == 1) {
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
      const int h = hp * HPG + i;
      if (h < H) *reinterpret_cast<float4*>(sc + h * DP + 4 * c4) = make_float4(pa[i][0], pa[i][1], pa[i][2], pa[i][3]);
    }
  }
  __syncthreads();
  float* frow = feats + tok * LY::DFEAT;
  if (kh == 0) {
#pragma unroll
    for (int i = 0; i < HPG; ++i) {
      const int h = hp * HPG + i;
      if (h < H) {
        const float4 o = *reinterpret_cast<const float4*>(sc + h * DP + 4 * c4);
        *reinterpret_cast<float4*>(frow + LY::OFF_P + h * DP + 4 * c4) = make_float4(pa[i][0] + o.x, pa[i][1] + o.y, pa[i][2] + o.z, pa[i][3] + o.w);
      }
    }
  }

  // ---- epilogue: scalars, point values back into the query's frame (R^T (x - t)), their norms
  if (tid < H * NCV) frow[LY::OFF_S + tid] = rv[(tid / NCV) * NFV + tid % NCV];
  if (tid < H * 8) {
    const int h = tid >> 3, p = tid & 7;
    const float* Rm = R + tok * 9;
    const float* t = tr + tok * 3;
    const float g0 = rv[h * NFV + NCV + p * 3 + 0], g1 = rv[h * NFV + NCV + p * 3 + 1], g2 = rv[h * NFV + NCV + p * 3 + 2];
    const float c0 = g0 - t[0], c1 = g1 - t[1], c2 = g2 - t[2];
    const float l0 = Rm[0] * c0 + Rm[3] * c1 + Rm[6] * c2;
    const float l1 = Rm[1] * c0 + Rm[4] * c1 + Rm[7] * c2;
    const float l2 = Rm[2] * c0 + Rm[5] * c1 + Rm[8] * c2;
    const float nrm = sqrtf(fmaxf(l0 * l0 + l1 * l1 + l2 * l2, kEps2));
    const int o = h * 8 + p;
    frow[LY::OFF_X + o] = l0;
    frow[LY::OFF_Y + o] = l1;
    frow[LY::OFF_Z + o] = l2;
    frow[LY::OFF_N + o] = nrm;
    float* rg = rpg + (tok * H + h) * 24 + p * 3;
    rg[0] = g0; rg[1] = g1; rg[2] = g2;
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: A
template <int DP, int H>
__global__ __launch_bounds__(kT) void ipa_bwd_q_k(
    const float* __restrict__ qf, const float* __restrict__ kf, const float* __restrict__ vf, const float* __restrict__ pair,
    const float* __restrict__ Wb, const float* __restrict__ wraw, const float* __restrict__ R, const float* __restrict__ tr,
    const float* __restrict__ attn, const float* __restrict__ feats, const float* __restrict__ rpg, const float* __restrict__ dfeats,
    float* __restrict__ dl_out, float* __restrict__ dpair, float* __restrict__ gq, float* __restrict__ dres_out, float* __restrict__ dRt,
    float* __restrict__ wpart, float* __restrict__ sq, float* __restrict__ dwq, int L, int LP, float sw, float scale, float pw,
    int need_dpair) {
  using LY = Lay<H, DP>;
  const int q = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  const size_t tok = (size_t)b * L + q;
  extern __shared__ __align__(16) float sm[];
  float* Wb_s = sm;                          // H * DP
  float* dp_s = Wb_s + H * DP;               // H * DP   d_res_pair
  float* pt = dp_s + H * DP;                 // KT * (DP + 4)
  float* at_s = pt + KT * (DP + 4);          // LP * H   attn  [k][h]
  float* dl_s = at_s + (size_t)LP * H;       // LP * H   dattn, then dl
  float* qs = dl_s + (size_t)LP * H;         // H * NFK
  float* dres = qs + H * NFK;                // H * NFV
  float* dqr = dres + H * NFV;               // H * NFK
  float* wv = dqr + H * NFK;                 // H
  float* sh = wv + H;                        // H   S_q
  float* red = sh + H;                       // 8 * 12

  const float* df = dfeats + tok * LY::DFEAT;
  for (int i = tid; i < H * DP / 4; i += kT) {
    reinterpret_cast<float4*>(Wb_s)[i] = ldg4(Wb + i * 4);
    reinterpret_cast<float4*>(dp_s)[i] = ldg4(df + LY::OFF_P + i * 4);
  }
  for (int i = tid; i < H * NFK; i += kT) qs[i] = qf[tok * H * NFK + i];
  for (int i = tid; i < H * L; i += kT) {  // attn row [h][k] -> at_s[k][h]
    const int h = i / L, k = i % L;
    at_s[k * H + h] = attn[(((size_t)b * H + h) * L + q) * L + k];
  }
  if (tid < H * NCV) dres[(tid / NCV) * NFV + tid % NCV] = df[LY::OFF_S + tid];
  if (tid < H) wv[tid] = softplusf(wraw[tid]) * pw;
  {  // the read-out's inverse frame and norms
    float v[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) v[i] = 0.f;
    if (tid < H * 8) {
      const int h = tid >> 3, p = tid & 7, o = h * 8 + p;
      const float* fr = feats + tok * LY::DFEAT;
      const float lx = fr[LY::OFF_X + o], ly = fr[LY::OFF_Y + o], lz = fr[LY::OFF_Z + o], nrm = fr[LY::OFF_N + o];
      const float n2 = lx * lx + ly * ly + lz * lz;
      const float scl = n2 >= kEps2 ? df[LY::OFF_N + o] / nrm : 0.f;
      const float dl0 = df[LY::OFF_X + o] + scl * lx, dl1 = df[LY::OFF_Y + o] + scl * ly, dl2 = df[LY::OFF_Z + o] + scl * lz;
      const float* Rm = R + tok * 9;
      const float* t = tr + tok * 3;
      const float* g = rpg + (tok * H + h) * 24 + p * 3;
      const float c0 = g[0] - t[0], c1 = g[1] - t[1], c2 = g[2] - t[2];
      const float dg0 = Rm[0] * dl0 + Rm[1] * dl1 + Rm[2] * dl2;
      const float dg1 = Rm[3] * dl0 + Rm[4] * dl1 + Rm[5] * dl2;
      const float dg2 = Rm[6] * dl0 + Rm[7] * dl1 + Rm[8] * dl2;
      dres[h * NFV + NCV + p * 3 + 0] = dg0;
      dres[h * NFV + NCV + p * 3 + 1] = dg1;
      dres[h * NFV + NCV + p * 3 + 2] = dg2;
      v[0] = c0 * dl0; v[1] = c0 * dl1; v[2] = c0 * dl2;
      v[3] = c1 * dl0; v[4] = c1 * dl1; v[5] = c1 * dl2;
      v[6] = c2 * dl0; v[7] = c2 * dl1; v[8] = c2 * dl2;
      v[9] = -dg0; v[10] = -dg1; v[11] = -dg2;
    }
#pragma unroll
    for (int i = 0; i < 12; ++i) v[i] = warp_sum(v[i]);
    if ((tid & 31) == 0) {
#pragma unroll
      for (int i = 0; i < 12; ++i) red[(tid >> 5) * 12 + i] = v[i];
    }
  }
  __syncthreads();
  if (tid < 12) {
    float s = 0.f;
    for (int w = 0; w < kT / 32; ++w) s += red[w * 12 + tid];
    dRt[tok * 12 + tid] = s;
  }
  for (int i = tid; i < H * NFV; i += kT) dres_out[tok * H * NFV + i] = dres[i];

  // ---- pass 1: d attn = d_res_pair . pair_row + d_res_value . value
  constexpr int HPT = H / 4;
  const int kl = tid & 63, hg = tid >> 6;
  for (int k0 = 0; k0 < L; k0 += KT) {
    load_pair_tile<DP>(pair, tok * L, k0, L, pt);
    __syncthreads();
    const int k = k0 + kl;
    if (k < L) {
      float acc[HPT];
#pragma unroll
      for (int i = 0; i < HPT; ++i) acc[i] = 0.f;
      const float* prow = pt + kl * (DP + 4);
#pragma unroll 4
      for (int c = 0; c < DP; c += 4) {
        const float4 x = *reinterpret_cast<const float4*>(prow + c);
#pragma unroll
        for (int i = 0; i < HPT; ++i) acc[i] += dot4(x, *reinterpret_cast<const float4*>(dp_s + (hg * HPT + i) * DP + c));
      }
#pragma unroll
      for (int i = 0; i < HPT; ++i) {
        const int h = hg * HPT + i;
        const float* vp = vf + (((size_t)b * L + k) * H + h) * NFV;
        float a = 0.f;
#pragma unroll
        for (int c = 0; c < 10; ++c) a += dot4(*reinterpret_cast<const float4*>(dres + h * NFV + 4 * c), ldg4(vp + 4 * c));
        dl_s[k * H + h] = acc[i] + a;
      }
    }
    __syncthreads();
  }

  // ---- softmax backward, a warp a head: dl = scale * a * (dattn - sum a dattn); S_q = sum dl
  {
    const int lane = tid & 31, warp = tid >> 5;
    for (int h = warp; h < H; h += kT / 32) {
      float d = 0.f;
      for (int k = lane; k < L; k += 32) d += at_s[k * H + h] * dl_s[k * H + h];
      d = warp_sum(d);
      float s = 0.f;
      for (int k = lane; k < LP; k += 32) {
        float v = 0.f;
        if (k < L) {
          v = scale * at_s[k * H + h] * (dl_s[k * H + h] - d);
          dl_out[(((size_t)b * H + h) * L + q) * L + k] = v;
        }
        dl_s[k * H + h] = v;
        s += v;
      }
      s = warp_sum(s);
      if (lane == 0) sh[h] = s;
    }
  }
  __syncthreads();

  // ---- query-side feature gradients: dq_raw[h][j] = sum_k dl[k][h] kf[k][h][j]
  {
    constexpr int NQ = (H * NFK + kT - 1) / kT;
    float a[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i) a[i] = 0.f;
    const float* kb = kf + (size_t)b * L * H * NFK;
#pragma unroll 16
    for (int k = 0; k < L; ++k) {
#pragma unroll
      for (int i = 0; i < NQ; ++i) {
        const int o = tid + i * kT;
        if (o < H * NFK) a[i] += dl_s[k * H + o / NFK] * __ldg(kb + (size_t)k * H * NFK + o);
      }
    }
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      const int o = tid + i * kT;
      if (o < H * NFK) dqr[o] = a[i];
    }
  }
  __syncthreads();
  for (int o = tid; o < H * NFK; o += kT) {
    const int h = o / NFK, j = o % NFK;
    gq[tok * H * NFK + o] = j < NC ? sw * dqr[o] : wv[h] * (dqr[o] - qs[o] * sh[h]);
  }
  if (tid < H) {
    float bil = 0.f, qn = 0.f;
    for (int j = NC; j < NFK; ++j) {
      bil += qs[tid * NFK + j] * dqr[tid * NFK + j];
      qn += qs[tid * NFK + j] * qs[tid * NFK + j];
    }
    dwq[tok * H + tid] = bil - 0.5f * sh[tid] * qn;
    sq[tok * H + tid] = sh[tid];
  }

  // ---- pass 2: d pair = sum_h (attn dres_pair + dl W_b), and the W_b partial sum_k dl pair
  constexpr int NKG = kT / DP;
  const int c = tid % DP, kg = tid / DP;
  float dpc[H], wbc[H], dwb[H];
#pragma unroll
  for (int h = 0; h < H; ++h) {
    dpc[h] = dp_s[h * DP + c];
    wbc[h] = Wb_s[h * DP + c];
    dwb[h] = 0.f;
  }
  for (int k0 = 0; k0 < L; k0 += KT) {
    __syncthreads();
    load_pair_tile<DP>(pair, tok * L, k0, L, pt);
    __syncthreads();
    const int rows = min(KT, L - k0);
    for (int r = kg; r < rows; r += NKG) {
      const float x = pt[r * (DP + 4) + c];
      const int k = k0 + r;
      float o = 0.f;
#pragma unroll
      for (int h4 = 0; h4 < H; h4 += 4) {
        const float4 a = *reinterpret_cast<const float4*>(at_s + k * H + h4);
        const float4 d = *reinterpret_cast<const float4*>(dl_s + k * H + h4);
        o += a.x * dpc[h4] + d.x * wbc[h4] + a.y * dpc[h4 + 1] + d.y * wbc[h4 + 1] + a.z * dpc[h4 + 2] + d.z * wbc[h4 + 2] +
             a.w * dpc[h4 + 3] + d.w * wbc[h4 + 3];
        dwb[h4] += d.x * x; dwb[h4 + 1] += d.y * x; dwb[h4 + 2] += d.z * x; dwb[h4 + 3] += d.w * x;
      }
      if (need_dpair) dpair[(tok * L + k) * DP + c] = o;
    }
  }
  __syncthreads();
  float* scp = pt;  // [NKG][H*DP]
#pragma unroll
  for (int h = 0; h < H; ++h) scp[kg * H * DP + h * DP + c] = dwb[h];
  __syncthreads();
  for (int i = tid; i < H * DP; i += kT) {
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < NKG; ++g) s += scp[g * H * DP + i];
    wpart[tok * H * DP + i] = s;
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: B (keys)
template <int H>
__global__ __launch_bounds__(kT) void ipa_bwd_k_k(const float* __restrict__ attn, const float* __restrict__ dl, const float* __restrict__ qf,
                                                  const float* __restrict__ kf, const float* __restrict__ dres,
                                                  const float* __restrict__ wraw, float* __restrict__ gk, float* __restrict__ gv,
                                                  float* __restrict__ dwk, int L, float sw, float pw) {
  const int k0 = blockIdx.x * 32, h = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  const int kl = tid & 31, g = tid >> 5;
  extern __shared__ __align__(16) float qd[];  // [L][68]
  for (int i = tid; i < L * 17; i += kT) {
    const int q = i / 17, j = i % 17;
    const float4 v = j < 7 ? ldg4(qf + (((size_t)b * L + q) * H + h) * NFK + 4 * j)
                           : ldg4(dres + (((size_t)b * L + q) * H + h) * NFV + 4 * (j - 7));
    *reinterpret_cast<float4*>(qd + q * 68 + 4 * j) = v;
  }
  __syncthreads();
  const int k = k0 + kl;
  if (k >= L) return;
  const float* src = (g < 3 ? dl : attn) + (((size_t)b * H + h) * L) * L + k;
  float acc[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) acc[i] = 0.f;
  float S = 0.f;
  if (g < 2) {
    const int off = g * 8;
#pragma unroll 16
    for (int q = 0; q < L; ++q) {
      const float d = __ldg(src + (size_t)q * L);
      const float4 u0 = *reinterpret_cast<const float4*>(qd + q * 68 + off), u1 = *reinterpret_cast<const float4*>(qd + q * 68 + off + 4);
      acc[0] += d * u0.x; acc[1] += d * u0.y; acc[2] += d * u0.z; acc[3] += d * u0.w;
      acc[4] += d * u1.x; acc[5] += d * u1.y; acc[6] += d * u1.z; acc[7] += d * u1.w;
    }
  } else if (g == 2) {
#pragma unroll 8
    for (int q = 0; q < L; ++q) {
      const float d = __ldg(src + (size_t)q * L);
      S += d;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const float4 u = *reinterpret_cast<const float4*>(qd + q * 68 + 16 + 4 * i);
        acc[4 * i] += d * u.x; acc[4 * i + 1] += d * u.y; acc[4 * i + 2] += d * u.z; acc[4 * i + 3] += d * u.w;
      }
    }
  } else {
    const int off = 28 + (g - 3) * 8;
#pragma unroll 16
    for (int q = 0; q < L; ++q) {
      const float a = __ldg(src + (size_t)q * L);
      const float4 u0 = *reinterpret_cast<const float4*>(qd + q * 68 + off), u1 = *reinterpret_cast<const float4*>(qd + q * 68 + off + 4);
      acc[0] += a * u0.x; acc[1] += a * u0.y; acc[2] += a * u0.z; acc[3] += a * u0.w;
      acc[4] += a * u1.x; acc[5] += a * u1.y; acc[6] += a * u1.z; acc[7] += a * u1.w;
    }
  }
  const size_t tok = (size_t)b * L + k;
  if (g < 2) {
#pragma unroll
    for (int i = 0; i < 8; ++i) gk[(tok * H + h) * NFK + g * 8 + i] = sw * acc[i];
  } else if (g == 2) {
    const float w = softplusf(wraw[h]) * pw;
    const float* kp = kf + (tok * H + h) * NFK + NC;
    float kn = 0.f;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      const float kv = __ldg(kp + i);
      kn += kv * kv;
      gk[(tok * H + h) * NFK + NC + i] = w * (acc[i] - kv * S);
    }
    dwk[tok * H + h] = -0.5f * S * kn;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) gv[(tok * H + h) * NFV + (g - 3) * 8 + i] = acc[i];
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: D (reductions)
template <int H, int DP>
__global__ __launch_bounds__(1024) void ipa_bwd_reduce_k(const float* __restrict__ wpart, const float* __restrict__ sq, const float* __restrict__ dwq,
                                                       const float* __restrict__ dwk, const float* __restrict__ wraw, float* __restrict__ dWb,
                                                       float* __restrict__ dbb, float* __restrict__ dwraw, int rows, float pw) {
  constexpr int NW = H * DP, NCOL = NW + 2 * H;
  __shared__ float sc[32][32];
  const int col = blockIdx.x * 32 + (threadIdx.x & 31), rg = threadIdx.x >> 5;
  float a = 0.f;
  if (col < NCOL) {
    for (int r = rg; r < rows; r += 32) {
      if (col < NW) a += wpart[(size_t)r * NW + col];
      else if (col < NW + H) a += sq[(size_t)r * H + col - NW];
      else a += dwq[(size_t)r * H + col - NW - H] + dwk[(size_t)r * H + col - NW - H];
    }
  }
  sc[rg][threadIdx.x & 31] = a;
  __syncthreads();
  if (rg == 0 && col < NCOL) {
    float s = 0.f;
    for (int i = 0; i < 32; ++i) s += sc[i][threadIdx.x & 31];
    if (col < NW) dWb[col] = s;
    else if (col < NW + H) dbb[col - NW] = s;
    else {
      const int h = col - NW - H;
      const float sg = 1.0f / (1.0f + expf(-wraw[h]));
      dwraw[h] = s * pw * sg;
    }
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: C (per token)
template <int H>
__global__ __launch_bounds__(192) void ipa_bwd_prep_k(const float* __restrict__ proj, const float* __restrict__ bq, const float* __restrict__ bk,
                                                      const float* __restrict__ bv, const float* __restrict__ R, const float* __restrict__ gq,
                                                      const float* __restrict__ gk, const float* __restrict__ gv, const float* __restrict__ dRt,
                                                      float* __restrict__ dproj, float* __restrict__ dR, float* __restrict__ dt, int NP) {
  const size_t tok = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int oQP = 3 * H * 16, oKP = oQP + H * 12, oVP = oKP + H * 12;
  __shared__ float red[6][12];
  for (int i = tid; i < H * 48; i += blockDim.x) {
    const int which = i / (H * 16), r = i % (H * 16), h = r / 16, c = r % 16;
    dproj[tok * NP + which * H * 16 + r] = which == 0 ? gq[(tok * H + h) * NFK + c] : which == 1 ? gk[(tok * H + h) * NFK + c] : gv[(tok * H + h) * NFV + c];
  }
  float v[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) v[i] = 0.f;
  if (tid < H * 16) {
    const int h = tid / 16, s = tid % 16;
    const float *g, *lin, *bias;
    float* dst;
    int np, p;
    if (s < 4) { np = 4; p = s; g = gq + (tok * H + h) * NFK + NC + p * 3; lin = proj + tok * NP + oQP + h * 12; bias = bq + h * 12; dst = dproj + tok * NP + oQP + h * 12; }
    else if (s < 8) { np = 4; p = s - 4; g = gk + (tok * H + h) * NFK + NC + p * 3; lin = proj + tok * NP + oKP + h * 12; bias = bk + h * 12; dst = dproj + tok * NP + oKP + h * 12; }
    else { np = 8; p = s - 8; g = gv + (tok * H + h) * NFV + NCV + p * 3; lin = proj + tok * NP + oVP + h * 24; bias = bv + h * 24; dst = dproj + tok * NP + oVP + h * 24; }
    const float* Rm = R + tok * 9;
    const float g0 = g[0], g1 = g[1], g2 = g[2];
    float l[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) l[j] = lin[j * np + p] + bias[j * np + p];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      dst[j * np + p] = Rm[0 * 3 + j] * g0 + Rm[1 * 3 + j] * g1 + Rm[2 * 3 + j] * g2;
      v[0 * 3 + j] = g0 * l[j];
      v[1 * 3 + j] = g1 * l[j];
      v[2 * 3 + j] = g2 * l[j];
    }
    v[9] = g0; v[10] = g1; v[11] = g2;
  }
#pragma unroll
  for (int i = 0; i < 12; ++i) v[i] = warp_sum(v[i]);
  if ((tid & 31) == 0) {
#pragma unroll
    for (int i = 0; i < 12; ++i) red[tid >> 5][i] = v[i];
  }
  __syncthreads();
  if (tid < 12) {
    float s = dRt[tok * 12 + tid];
    for (int w = 0; w < 6; ++w) s += red[w][tid];
    if (tid < 9) dR[tok * 9 + tid] = s;
    else dt[tok * 3 + tid - 9] = s;
  }
}

// ----------------------------------------------------------------------------------------------------------------- host
void check_f32(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), "ipa_fused: ", name, " must be a contiguous float32 CUDA tensor");
}

template <typename K>
void set_smem(K kernel, size_t bytes) {
  TORCH_CHECK(bytes <= 227 * 1024, "ipa_fused: needs ", bytes, " bytes of shared memory (the token axis is too long)");
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

#define IPA_DISPATCH(H_, DP_, ...)                  \
  if ((H_) == 12 && (DP_) == 128) { constexpr int HH = 12, DD = 128; __VA_ARGS__; } \
  else if ((H_) == 4 && (DP_) == 32) { constexpr int HH = 4, DD = 32; __VA_ARGS__; } \
  else { TORCH_CHECK(false, "ipa_fused: unsupported (heads, d_pair) = (", H_, ", ", DP_, ")"); }

}  // namespace

std::vector<at::Tensor> forward(at::Tensor proj, at::Tensor bq, at::Tensor bk, at::Tensor bv, at::Tensor pair, at::Tensor Wb, at::Tensor bb,
                                at::Tensor mask, at::Tensor wraw, at::Tensor R, at::Tensor t, int64_t H, double sw, double scale, double pw,
                                bool write_attn) {
  for (auto* x : {&proj, &bq, &bk, &bv, &pair, &Wb, &bb, &wraw, &R, &t}) check_f32(*x, "input");
  TORCH_CHECK(mask.is_cuda() && mask.scalar_type() == at::kBool && mask.is_contiguous(), "ipa_fused: mask must be a contiguous bool tensor");
  const int B = (int)pair.size(0), L = (int)pair.size(1), DPv = (int)pair.size(3), NP = (int)proj.size(2);
  const int LP = (L + KT - 1) / KT * KT;
  const at::cuda::CUDAGuard guard(proj.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto opt = proj.options();
  at::Tensor qf = at::empty({B, L, H, NFK}, opt), kf = at::empty({B, L, H, NFK}, opt), vf = at::empty({B, L, H, NFV}, opt);
  at::Tensor attn = at::empty({B, H, L, L}, opt), rpg = at::empty({B, L, H, 24}, opt);
  at::Tensor feats;
  IPA_DISPATCH(H, DPv, {
    feats = at::empty({B, L, Lay<HH, DD>::DFEAT}, opt);
    prep_fwd_k<HH><<<B * L, 128, 0, stream>>>(proj.data_ptr<float>(), bq.data_ptr<float>(), bk.data_ptr<float>(), bv.data_ptr<float>(),
                                              R.data_ptr<float>(), t.data_ptr<float>(), qf.data_ptr<float>(), kf.data_ptr<float>(), vf.data_ptr<float>(), NP);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t smem = (size_t)(HH * DD + KT * (DD + 4) + LP * HH + HH * NFK + HH * NFV + 2 * HH) * sizeof(float);
    set_smem(ipa_fwd_k<DD, HH>, smem);
    ipa_fwd_k<DD, HH><<<dim3(L, B), kT, smem, stream>>>(qf.data_ptr<float>(), kf.data_ptr<float>(), vf.data_ptr<float>(), pair.data_ptr<float>(),
                                                        Wb.data_ptr<float>(), bb.data_ptr<float>(), reinterpret_cast<const uint8_t*>(mask.data_ptr<bool>()), wraw.data_ptr<float>(),
                                                        R.data_ptr<float>(), t.data_ptr<float>(), attn.data_ptr<float>(), feats.data_ptr<float>(),
                                                        rpg.data_ptr<float>(), L, LP, (float)sw, (float)scale, (float)pw, write_attn ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {feats, qf, kf, vf, attn, rpg};
}

// returns dproj, dR, dt, dWb, dbb, dwraw, dpair (empty when not needed)
std::vector<at::Tensor> backward(at::Tensor proj, at::Tensor bq, at::Tensor bk, at::Tensor bv, at::Tensor pair, at::Tensor Wb, at::Tensor wraw,
                                 at::Tensor R, at::Tensor t, at::Tensor qf, at::Tensor kf, at::Tensor vf, at::Tensor attn, at::Tensor feats,
                                 at::Tensor rpg, at::Tensor dfeats, int64_t H, double sw, double scale, double pw, bool need_dpair) {
  for (auto* x : {&proj, &bq, &bk, &bv, &pair, &Wb, &wraw, &R, &t, &qf, &kf, &vf, &attn, &feats, &rpg, &dfeats}) check_f32(*x, "input");
  const int B = (int)pair.size(0), L = (int)pair.size(1), DPv = (int)pair.size(3), NP = (int)proj.size(2);
  const int LP = (L + KT - 1) / KT * KT;
  const at::cuda::CUDAGuard guard(proj.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto opt = proj.options();
  at::Tensor dl = at::empty({B, H, L, L}, opt), gq = at::empty({B, L, H, NFK}, opt), gk = at::empty({B, L, H, NFK}, opt),
             gv = at::empty({B, L, H, NFV}, opt), dres = at::empty({B, L, H, NFV}, opt), dRt = at::empty({B, L, 12}, opt),
             sq = at::empty({B, L, H}, opt), dwq = at::empty({B, L, H}, opt), dwk = at::empty({B, L, H}, opt);
  at::Tensor dproj = at::empty({B, L, NP}, opt), dR = at::empty({B, L, 3, 3}, opt), dt = at::empty({B, L, 3}, opt);
  at::Tensor dWb = at::empty({H, DPv}, opt), dbb = at::empty({H}, opt), dwraw = at::empty({H}, opt);
  at::Tensor dpair = need_dpair ? at::empty({B, L, L, DPv}, opt) : at::empty({0}, opt);
  IPA_DISPATCH(H, DPv, {
    at::Tensor wpart = at::empty({B, L, HH * DD}, opt);
    const size_t smem = (size_t)(2 * HH * DD + KT * (DD + 4) + 2 * LP * HH + 2 * HH * NFK + HH * NFV + 2 * HH + 8 * 12) * sizeof(float);
    set_smem(ipa_bwd_q_k<DD, HH>, smem);
    ipa_bwd_q_k<DD, HH><<<dim3(L, B), kT, smem, stream>>>(
        qf.data_ptr<float>(), kf.data_ptr<float>(), vf.data_ptr<float>(), pair.data_ptr<float>(), Wb.data_ptr<float>(), wraw.data_ptr<float>(),
        R.data_ptr<float>(), t.data_ptr<float>(), attn.data_ptr<float>(), feats.data_ptr<float>(), rpg.data_ptr<float>(), dfeats.data_ptr<float>(),
        dl.data_ptr<float>(), need_dpair ? dpair.data_ptr<float>() : nullptr, gq.data_ptr<float>(), dres.data_ptr<float>(), dRt.data_ptr<float>(),
        wpart.data_ptr<float>(), sq.data_ptr<float>(), dwq.data_ptr<float>(), L, LP, (float)sw, (float)scale, (float)pw, need_dpair ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t smemk = (size_t)L * 68 * sizeof(float);
    set_smem(ipa_bwd_k_k<HH>, smemk);
    ipa_bwd_k_k<HH><<<dim3((L + 31) / 32, HH, B), kT, smemk, stream>>>(attn.data_ptr<float>(), dl.data_ptr<float>(), qf.data_ptr<float>(),
                                                                       kf.data_ptr<float>(), dres.data_ptr<float>(), wraw.data_ptr<float>(),
                                                                       gk.data_ptr<float>(), gv.data_ptr<float>(), dwk.data_ptr<float>(), L, (float)sw, (float)pw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ipa_bwd_reduce_k<HH, DD><<<(HH * DD + 2 * HH + 31) / 32, 1024, 0, stream>>>(wpart.data_ptr<float>(), sq.data_ptr<float>(), dwq.data_ptr<float>(),
                                                                          dwk.data_ptr<float>(), wraw.data_ptr<float>(), dWb.data_ptr<float>(),
                                                                          dbb.data_ptr<float>(), dwraw.data_ptr<float>(), B * L, (float)pw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ipa_bwd_prep_k<HH><<<B * L, 192, 0, stream>>>(proj.data_ptr<float>(), bq.data_ptr<float>(), bk.data_ptr<float>(), bv.data_ptr<float>(),
                                                  R.data_ptr<float>(), gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(),
                                                  dRt.data_ptr<float>(), dproj.data_ptr<float>(), dR.data_ptr<float>(), dt.data_ptr<float>(), NP);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {dproj, dR, dt, dWb, dbb, dwraw, dpair};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "IPA fused forward: prep + attention + read-out");
  m.def("backward", &backward, "IPA fused backward");
}
