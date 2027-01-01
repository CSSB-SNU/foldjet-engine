// Invariant point attention, the tensor-core fused path (modules/ipa.py), hand-written CUDA, ONE source built for H100 (sm_90a, `ipa_tc_sm90`).
//
// The L^2 work of AF2's IPA, split into a few streaming kernels that each do one thing at the card's memory or tensor-core rate; the
// projections and the output projection stay cuBLAS fp32 GEMMs around them (no TF32: the point term is a cancellation).
//
// The GEMMs that carry the pair representation (the pair bias, the pair aggregation, the pair gradient) and the per-head aggregations run on
// the TENSOR CORES as 3xTF32 (hi*hi + hi*lo + lo*hi with fp32 accumulation, `mma.m16n8k8.tf32`): operands split into a TF32 head and a TF32
// tail, which keeps ~fp32 accuracy (error ~2^-22 relative to the operand magnitude) at a third of the tensor-core rate. The point /
// scalar logit (the cancelling bilinear form) is plain fp32 FFMA.
//
//   fwd  prep    proj -> per-head packed global-frame features  qh, kh [B,H,L,32] = (scalar 16 | point 4x3 | 1 | 0 0 0),  vh [B,H,L,40]
//        rowdot  bias[b,h,q,k] = pair[b,q,k,:] . W_b[h,:]                      (3xTF32, streams the pair once)
//        logits  per (b, h, 16 queries): logits, mask, softmax -> attn [B,H,L,L]
//        headgemm  res_v[b,h,q,:] = attn[b,h,q,:] . vh[b,h,:,:]               (3xTF32)
//        pairagg   res_pair[b,q,h,:] = sum_k attn[b,h,q,k] pair[b,q,k,:]       (3xTF32, streams the pair a second time) -> feats
//        epi     scalars, points back into the query's frame, norms -> feats
//   bwd  B0      d_res_v (global frame), the frame gradient through the read-out
//        rowdot  d_attn pair term = pair[b,q,k,:] . d_res_pair[b,q,h,:]
//        dsoft   + d_res_v . vh, softmax backward -> dl
//        headgemm dq = dl . kh,  dk = dl^T . qh (column 28 of both is 1: S_q and S_k fall out), dv = attn^T . d_res_v
//        pairagg  W_b partials = sum_k dl pair
//        dpair    d pair[b,q,k,:] = sum_h attn[h] d_res_pair[h] + dl[h] W_b[h]    (3xTF32)
//        fin, reduce, prep   the point-weight / bias reductions, the local-frame gradients, the gradient into R and t.
//
// The point logit is AF2's -0.5 w_h sum_p |q_p - k_p|^2 written as w_h (<q,k> - |q|^2/2 - |k|^2/2) (kernels/ipa/common.py). Every reduction has a
// fixed order (no atomics), so a run is bitwise reproducible.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int NC = 16;           // scalar query/key channels a head
constexpr int NFK = 28;          // + 4 points x 3
constexpr int NFP = 32;          // packed query / key row: NFK, a one (column 28), three zeros
constexpr int NCV = 16;          // scalar value channels
constexpr int NFV = 40;          // + 8 points x 3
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

// ------------------------------------------------------------------------------------------------------------- 3xTF32 tensor-core helpers
__device__ __forceinline__ uint32_t f2tf(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void split_tf(float x, uint32_t& hi, uint32_t& lo) {
  hi = f2tf(x);
  lo = f2tf(x - __uint_as_float(hi));
}
__device__ __forceinline__ void mma_tf(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// c += a b with the two operands split into head and tail: the tail products first (smallest), then the head product.
__device__ __forceinline__ void mma3(float* c, const uint32_t* ah, const uint32_t* al, const uint32_t* bh, const uint32_t* bl) {
  mma_tf(c, al, bh);
  mma_tf(c, ah, bl);
  mma_tf(c, ah, bh);
}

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

// ----------------------------------------------------------------------------------------------------------------- forward: prep
// proj -> qh, kh [B,H,L,32], vh [B,H,L,40] (global frame points)
template <int H>
__global__ __launch_bounds__(128) void prep_fwd_k(const float* __restrict__ proj, const float* __restrict__ bq, const float* __restrict__ bk,
                                                  const float* __restrict__ bv, const float* __restrict__ R, const float* __restrict__ tr,
                                                  float* __restrict__ qh, float* __restrict__ kh, float* __restrict__ vh, int NP, int L) {
  const size_t tok = blockIdx.x;
  const size_t b = tok / L, l = tok % L;
  const float* pr = proj + tok * NP;
  constexpr int oQP = 3 * H * 16, oKP = oQP + H * 12, oVP = oKP + H * 12;
  const float* Rm = R + tok * 9;
  const float* t = tr + tok * 3;
  for (int i = threadIdx.x; i < H * 48; i += blockDim.x) {
    const int which = i / (H * 16), r = i % (H * 16), h = r / 16, c = r % 16;
    const float v = pr[which * H * 16 + r];
    const size_t row = (b * H + h) * L + l;
    if (which == 0) qh[row * NFP + c] = v;
    else if (which == 1) kh[row * NFP + c] = v;
    else vh[row * NFV + c] = v;
  }
  for (int i = threadIdx.x; i < H * 16; i += blockDim.x) {
    const int h = i / 16, s = i % 16;
    const float* lin;
    const float* bias;
    float* dst;
    int np, p;
    const size_t row = (b * H + h) * L + l;
    if (s < 4) { np = 4; p = s; lin = pr + oQP + h * 12; bias = bq + h * 12; dst = qh + row * NFP + NC + p * 3; }
    else if (s < 8) { np = 4; p = s - 4; lin = pr + oKP + h * 12; bias = bk + h * 12; dst = kh + row * NFP + NC + p * 3; }
    else { np = 8; p = s - 8; lin = pr + oVP + h * 24; bias = bv + h * 24; dst = vh + row * NFV + NCV + p * 3; }
    const float l0 = lin[0 * np + p] + bias[0 * np + p];
    const float l1 = lin[1 * np + p] + bias[1 * np + p];
    const float l2 = lin[2 * np + p] + bias[2 * np + p];
    dst[0] = Rm[0] * l0 + Rm[1] * l1 + Rm[2] * l2 + t[0];
    dst[1] = Rm[3] * l0 + Rm[4] * l1 + Rm[5] * l2 + t[1];
    dst[2] = Rm[6] * l0 + Rm[7] * l1 + Rm[8] * l2 + t[2];
  }
  if (threadIdx.x < H) {  // the pad columns: a one (so a GEMM against dl also returns its row / column sum), three zeros
    const size_t row = (b * H + threadIdx.x) * L + l;
    float* a = qh + row * NFP + NFK;
    float* c = kh + row * NFP + NFK;
    a[0] = 1.f; a[1] = a[2] = a[3] = 0.f;
    c[0] = 1.f; c[1] = c[2] = c[3] = 0.f;
  }
}

// ----------------------------------------------------------------------------------------------------------------- rowdot
// out[b, h, q, k] = sum_c pair[b, q, k, c] W_q[h, c], W_q = W + (b L + q) wq_stride  (the pair bias with one shared W_b: stride 0;
// the pair term of d attn with d_res_pair of the query: stride DFEAT). One block = 128 keys of one query; M = heads (16, H real), N = keys, K = c.
template <int H, int DP>
__global__ __launch_bounds__(128) void rowdot_k(const float* __restrict__ pair, const float* __restrict__ W, size_t wq_stride,
                                                float* __restrict__ out, int L) {
  constexpr int S = DP + 4;
  extern __shared__ __align__(16) float sm[];
  float* Wh = sm;
  float* Wl = sm + 16 * S;
  float* Xs = sm + 32 * S;  // 4 warps x 32 keys x S
  const int k0 = blockIdx.x * 256, q = blockIdx.y, b = blockIdx.z, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float* Wsrc = W + ((size_t)b * L + q) * wq_stride;
  for (int i = tid; i < 16 * DP; i += 128) {
    const int r = i / DP, c = i % DP;
    uint32_t hi, lo;
    split_tf(r < H ? Wsrc[r * DP + c] : 0.f, hi, lo);
    Wh[r * S + c] = __uint_as_float(hi);
    Wl[r * S + c] = __uint_as_float(lo);
  }
  __syncthreads();
  const float* prow = pair + ((size_t)b * L + q) * L * DP;
  float* X = Xs + warp * 16 * S;
  constexpr int V = DP / 4;
  constexpr int NG = 4;
  for (int gi = 0; gi < NG; ++gi) {
    const int keyb = k0 + (gi * 4 + warp) * 16;
    if (keyb >= L) break;
    __syncwarp();
    for (int i = lane; i < 16 * V; i += 32) {
      const int r = i / V, c4 = i % V;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (keyb + r < L) v = ldg4(prow + (size_t)(keyb + r) * DP + c4 * 4);
      *reinterpret_cast<float4*>(X + r * S + c4 * 4) = v;
    }
    __syncwarp();
    float acc[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll 2
    for (int ks = 0; ks < DP / 8; ++ks) {
      uint32_t ah[4], al[4];
      const int c0 = ks * 8 + t;
      ah[0] = __float_as_uint(Wh[g * S + c0]);      al[0] = __float_as_uint(Wl[g * S + c0]);
      ah[1] = __float_as_uint(Wh[(g + 8) * S + c0]); al[1] = __float_as_uint(Wl[(g + 8) * S + c0]);
      ah[2] = __float_as_uint(Wh[g * S + c0 + 4]);   al[2] = __float_as_uint(Wl[g * S + c0 + 4]);
      ah[3] = __float_as_uint(Wh[(g + 8) * S + c0 + 4]); al[3] = __float_as_uint(Wl[(g + 8) * S + c0 + 4]);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const float x0 = X[(n * 8 + g) * S + ks * 8 + t];
        const float x1 = X[(n * 8 + g) * S + ks * 8 + t + 4];
        uint32_t bh[2], bl[2];
        split_tf(x0, bh[0], bl[0]);
        split_tf(x1, bh[1], bl[1]);
        mma3(acc[n], ah, al, bh, bl);
      }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int key = keyb + n * 8 + 2 * t;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int h = g + ((e >> 1) << 3), kk = key + (e & 1);
        if (h < H && kk < L) out[(((size_t)b * H + h) * L + q) * L + kk] = acc[n][e];
      }
    }
  }
}

// ----------------------------------------------------------------------------------------------------------------- logits + softmax
// per (b, h, 8 queries): attn[b,h,q,:] = softmax_k(scale * (sw <q_s,k_s> + w (<q_p,k_p> - |q_p|^2/2 - |k_p|^2/2) + pairbias + b + mask)). FFMA.
// 8 queries/block (= 1 warp/query in softmax) halves dynamic smem vs 16 queries/block, fitting L <= 2048 within sm_86's 99 KB opt-in limit
// and doubling/tripling SM occupancy at L >= 512.
template <int H>
__global__ __launch_bounds__(256) void logits_k(const float* __restrict__ qh, const float* __restrict__ kh, const float* __restrict__ bias,
                                                const uint8_t* __restrict__ mask, const float* __restrict__ bb, const float* __restrict__ wraw,
                                                float* __restrict__ attn, int L, float sw, float scale, float pw) {
  constexpr int QB = 8;
  const int q0 = blockIdx.x * QB, h = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  const size_t bh = (size_t)b * H + h;
  extern __shared__ __align__(16) float sm[];
  float* qs = sm;             // QB * 28
  float* qterm = qs + QB * NFK;
  float* mq = qterm + QB;
  float* lg = mq + QB;        // QB * L
  const float w = softplusf(wraw[h]) * pw;
  for (int i = tid; i < QB * NFK; i += 256) {
    const int q = i / NFK, j = i % NFK;
    qs[i] = q0 + q < L ? qh[(bh * L + q0 + q) * NFP + j] : 0.f;
  }
  __syncthreads();
  if (tid < QB) {
    float qn = 0.f;
    for (int j = NC; j < NFK; ++j) qn += qs[tid * NFK + j] * qs[tid * NFK + j];
    qterm[tid] = -0.5f * w * qn;
    mq[tid] = (q0 + tid < L && mask[(size_t)b * L + q0 + tid]) ? 1.f : 0.f;
  }
  __syncthreads();
  const float bbh = __ldg(bb + h);
  for (int k = tid; k < L; k += 256) {
    const float* kp = kh + (bh * L + k) * NFP;
    float kv[NFK];
#pragma unroll
    for (int c = 0; c < 7; ++c) {
      const float4 v = ldg4(kp + 4 * c);
      kv[4 * c] = v.x; kv[4 * c + 1] = v.y; kv[4 * c + 2] = v.z; kv[4 * c + 3] = v.w;
    }
    const float mk = mask[(size_t)b * L + k] ? 1.f : 0.f;
    float kn = 0.f;
#pragma unroll
    for (int j = NC; j < NFK; ++j) kn += kv[j] * kv[j];
#pragma unroll
    for (int q = 0; q < QB; ++q) {
      if (q0 + q < L) {
        float ds = 0.f, dp = 0.f;
#pragma unroll
        for (int j = 0; j < NC; ++j) ds += qs[q * NFK + j] * kv[j];
#pragma unroll
        for (int j = NC; j < NFK; ++j) dp += qs[q * NFK + j] * kv[j];
        float v = sw * ds + w * (dp - 0.5f * kn) + qterm[q];
        v += bias[(bh * L + q0 + q) * L + k] + bbh;
        v += -1e5f * (1.0f - mq[q] * mk);
        lg[q * L + k] = v * scale;
      }
    }
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5;
  const int q = warp;
  if (q0 + q < L) {
    float m = -FLT_MAX;
    for (int k = lane; k < L; k += 32) m = fmaxf(m, lg[q * L + k]);
    m = warp_max(m);
    float s = 0.f;
    for (int k = lane; k < L; k += 32) {
      const float e = expf(lg[q * L + k] - m);
      lg[q * L + k] = e;
      s += e;
    }
    s = warp_sum(s);
    const float inv = 1.0f / s;
    float* arow = attn + (bh * L + q0 + q) * L;
    for (int k = lane; k < L; k += 32) arow[k] = lg[q * L + k] * inv;
  }
}

// ----------------------------------------------------------------------------------------------------------------- per-head GEMM
// C[b,h,m,n] = sum_k A(m,k) Bm[b,h,k,n]; A(m,k) = Amat[b,h,m,k] (TA = false) or Amat[b,h,k,m] (TA = true). N = 8 NT. One warp = 16 rows m.
template <int NT, bool TA>
__global__ __launch_bounds__(128) void headgemm_k(const float* __restrict__ Amat, const float* __restrict__ Bm, float* __restrict__ C, int L, int H) {
  constexpr int N = NT * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.y, b = blockIdx.z;
  const size_t bh = (size_t)b * H + h;
  const int m0 = blockIdx.x * 16;
  __shared__ float red[4][NT][32][4];
  const float* A = Amat + bh * L * L;
  const float* Bb = Bm + bh * L * N;
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  const int ma = m0 + g, mb = m0 + g + 8;
#pragma unroll 2
  for (int k0 = warp * 8; k0 < L; k0 += 32) {
    const int ka = k0 + t, kb = k0 + t + 4;
    float a0, a1, a2, a3;
    if (!TA) {
      a0 = (ma < L && ka < L) ? __ldg(A + (size_t)ma * L + ka) : 0.f;
      a1 = (mb < L && ka < L) ? __ldg(A + (size_t)mb * L + ka) : 0.f;
      a2 = (ma < L && kb < L) ? __ldg(A + (size_t)ma * L + kb) : 0.f;
      a3 = (mb < L && kb < L) ? __ldg(A + (size_t)mb * L + kb) : 0.f;
    } else {
      a0 = (ma < L && ka < L) ? __ldg(A + (size_t)ka * L + ma) : 0.f;
      a1 = (mb < L && ka < L) ? __ldg(A + (size_t)ka * L + mb) : 0.f;
      a2 = (ma < L && kb < L) ? __ldg(A + (size_t)kb * L + ma) : 0.f;
      a3 = (mb < L && kb < L) ? __ldg(A + (size_t)kb * L + mb) : 0.f;
    }
    uint32_t ah[4], al[4];
    split_tf(a0, ah[0], al[0]); split_tf(a1, ah[1], al[1]); split_tf(a2, ah[2], al[2]); split_tf(a3, ah[3], al[3]);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const float x0 = ka < L ? __ldg(Bb + (size_t)ka * N + n * 8 + g) : 0.f;
      const float x1 = kb < L ? __ldg(Bb + (size_t)kb * N + n * 8 + g) : 0.f;
      uint32_t bh_[2], bl_[2];
      split_tf(x0, bh_[0], bl_[0]);
      split_tf(x1, bh_[1], bl_[1]);
      mma3(acc[n], ah, al, bh_, bl_);
    }
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][n][lane][e] = acc[n][e];
  __syncthreads();
  if (warp == 0) {
    float* Cb = C + bh * L * N;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) v[e] = red[0][n][lane][e] + red[1][n][lane][e] + red[2][n][lane][e] + red[3][n][lane][e];
      if (ma < L) *reinterpret_cast<float2*>(Cb + (size_t)ma * N + n * 8 + 2 * t) = make_float2(v[0], v[1]);
      if (mb < L) *reinterpret_cast<float2*>(Cb + (size_t)mb * N + n * 8 + 2 * t) = make_float2(v[2], v[3]);
    }
  }
}

// ----------------------------------------------------------------------------------------------------------------- pair aggregation
// out[(b L + q) ostride + ooff + h DP + c] = sum_k A[b,h,q,k] pair[b,q,k,c]. One block = one query; M = heads (16), N = c, K = keys.
template <int H, int DP>
__global__ __launch_bounds__(256) void pairagg_k(const float* __restrict__ Amat, const float* __restrict__ pair, float* __restrict__ out,
                                                 size_t ostride, int ooff, int L) {
  constexpr int NTW = (DP / 8 + 7) / 8;
  constexpr int KT = 64, PS = DP + 4, AS = KT + 4;
  extern __shared__ __align__(16) float sm[];
  float* Ps = sm;                 // KT x PS
  float* Ah = Ps + KT * PS;       // 16 x AS
  float* Al = Ah + 16 * AS;
  const int q = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float* prow = pair + ((size_t)b * L + q) * L * DP;
  float acc[NTW][4];
#pragma unroll
  for (int n = 0; n < NTW; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  constexpr int V = DP / 4;
  constexpr int NPF = KT * V / 256;
  float4 pf[NPF];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NPF; ++j) {
      const int i = tid + j * 256, r = i / V, c4 = i % V;
      pf[j] = (k0 + r < L) ? ldg4(prow + (size_t)(k0 + r) * DP + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  fetch(0);
  for (int k0 = 0; k0 < L; k0 += KT) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPF; ++j) {
      const int i = tid + j * 256, r = i / V, c4 = i % V;
      *reinterpret_cast<float4*>(Ps + r * PS + c4 * 4) = pf[j];
    }
    if (k0 + KT < L) fetch(k0 + KT);
    for (int i = tid; i < 16 * KT; i += 256) {
      const int h = i / KT, k = i % KT;
      float v = 0.f;
      if (h < H && k0 + k < L) v = __ldg(Amat + (((size_t)b * H + h) * L + q) * L + k0 + k);
      uint32_t hi, lo;
      split_tf(v, hi, lo);
      Ah[h * AS + k] = __uint_as_float(hi);
      Al[h * AS + k] = __uint_as_float(lo);
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < KT / 8; ++ks) {
      uint32_t ah[4], al[4];
      const int c0 = ks * 8 + t;
      ah[0] = __float_as_uint(Ah[g * AS + c0]);       al[0] = __float_as_uint(Al[g * AS + c0]);
      ah[1] = __float_as_uint(Ah[(g + 8) * AS + c0]);  al[1] = __float_as_uint(Al[(g + 8) * AS + c0]);
      ah[2] = __float_as_uint(Ah[g * AS + c0 + 4]);    al[2] = __float_as_uint(Al[g * AS + c0 + 4]);
      ah[3] = __float_as_uint(Ah[(g + 8) * AS + c0 + 4]); al[3] = __float_as_uint(Al[(g + 8) * AS + c0 + 4]);
#pragma unroll
      for (int n = 0; n < NTW; ++n) {
        const int nt = warp + n * 8;
        if (nt < DP / 8) {
          uint32_t bh_[2], bl_[2];
          split_tf(Ps[(ks * 8 + t) * PS + nt * 8 + g], bh_[0], bl_[0]);
          split_tf(Ps[(ks * 8 + t + 4) * PS + nt * 8 + g], bh_[1], bl_[1]);
          mma3(acc[n], ah, al, bh_, bl_);
        }
      }
    }
  }
  const bool v0 = g < H, v1 = g + 8 < H;
  float* orow = out + ((size_t)b * L + q) * ostride + ooff;
#pragma unroll
  for (int n = 0; n < NTW; ++n) {
    const int nt = warp + n * 8;
    if (nt < DP / 8) {
      if (v0) *reinterpret_cast<float2*>(orow + g * DP + nt * 8 + 2 * t) = make_float2(acc[n][0], acc[n][1]);
      if (v1) *reinterpret_cast<float2*>(orow + (g + 8) * DP + nt * 8 + 2 * t) = make_float2(acc[n][2], acc[n][3]);
    }
  }
}

// ----------------------------------------------------------------------------------------------------------------- forward: epilogue
// res_v [B,H,L,40] -> feats row (scalars, point values back into the query's frame R^T (x - t), norms) and rpg (the global points)
template <int H, int DP>
__global__ __launch_bounds__(192) void epi_fwd_k(const float* __restrict__ rv, const float* __restrict__ R, const float* __restrict__ tr,
                                                 float* __restrict__ feats, float* __restrict__ rpg, int L) {
  using LY = Lay<H, DP>;
  const size_t tok = blockIdx.x, b = tok / L, l = tok % L;
  const int tid = threadIdx.x;
  float* frow = feats + tok * LY::DFEAT;
  for (int i = tid; i < H * NCV; i += blockDim.x) {
    const int h = i / NCV, c = i % NCV;
    frow[LY::OFF_S + i] = rv[((b * H + h) * L + l) * NFV + c];
  }
  if (tid < H * 8) {
    const int h = tid >> 3, p = tid & 7;
    const float* Rm = R + tok * 9;
    const float* t = tr + tok * 3;
    const float* r = rv + ((b * H + h) * L + l) * NFV + NCV + p * 3;
    const float g0 = r[0], g1 = r[1], g2 = r[2];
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

// ----------------------------------------------------------------------------------------------------------------- backward: B0
// d feats -> d_res_v [B,H,L,40] (scalar grads + global-frame point grads), the frame gradient through the read-out (dRt 12 / token)
template <int H, int DP>
__global__ __launch_bounds__(256) void bwd_b0_k(const float* __restrict__ R, const float* __restrict__ tr, const float* __restrict__ feats,
                                                const float* __restrict__ rpg, const float* __restrict__ dfeats, float* __restrict__ dres,
                                                float* __restrict__ dRt, int L) {
  using LY = Lay<H, DP>;
  const size_t tok = blockIdx.x, b = tok / L, l = tok % L;
  const int tid = threadIdx.x;
  __shared__ float red[8][12];
  const float* df = dfeats + tok * LY::DFEAT;
  if (tid < H * NCV) dres[((b * H + tid / NCV) * L + l) * NFV + tid % NCV] = df[LY::OFF_S + tid];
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
    float* dr = dres + ((b * H + h) * L + l) * NFV + NCV + p * 3;
    dr[0] = dg0; dr[1] = dg1; dr[2] = dg2;
    v[0] = c0 * dl0; v[1] = c0 * dl1; v[2] = c0 * dl2;
    v[3] = c1 * dl0; v[4] = c1 * dl1; v[5] = c1 * dl2;
    v[6] = c2 * dl0; v[7] = c2 * dl1; v[8] = c2 * dl2;
    v[9] = -dg0; v[10] = -dg1; v[11] = -dg2;
  }
#pragma unroll
  for (int i = 0; i < 12; ++i) v[i] = warp_sum(v[i]);
  if ((tid & 31) == 0) {
#pragma unroll
    for (int i = 0; i < 12; ++i) red[tid >> 5][i] = v[i];
  }
  __syncthreads();
  if (tid < 12) {
    float s = 0.f;
    for (int w = 0; w < 8; ++w) s += red[w][tid];
    dRt[tok * 12 + tid] = s;
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: dsoft
// dl = scale * attn * (dattn - sum_k attn dattn), dattn = dattn_pair (in `dl` on entry) + d_res_v . vh. Per (b, h, 8 queries).
template <int H>
__global__ __launch_bounds__(256) void dsoft_k(const float* __restrict__ vh, const float* __restrict__ dres, const float* __restrict__ attn,
                                               float* __restrict__ dl, int L, float scale) {
  constexpr int QB = 8;
  const int q0 = blockIdx.x * QB, h = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  const size_t bh = (size_t)b * H + h;
  extern __shared__ __align__(16) float sm[];
  float* ds = sm;              // QB * 40
  float* lg = ds + QB * NFV;   // QB * L
  for (int i = tid; i < QB * NFV; i += 256) {
    const int q = i / NFV, j = i % NFV;
    ds[i] = q0 + q < L ? dres[(bh * L + q0 + q) * NFV + j] : 0.f;
  }
  __syncthreads();
  for (int k = tid; k < L; k += 256) {
    const float* vp = vh + (bh * L + k) * NFV;
    float vv[NFV];
#pragma unroll
    for (int c = 0; c < 10; ++c) {
      const float4 x = ldg4(vp + 4 * c);
      vv[4 * c] = x.x; vv[4 * c + 1] = x.y; vv[4 * c + 2] = x.z; vv[4 * c + 3] = x.w;
    }
#pragma unroll
    for (int q = 0; q < QB; ++q) {
      if (q0 + q < L) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < NFV; ++j) a += ds[q * NFV + j] * vv[j];
        lg[q * L + k] = dl[(bh * L + q0 + q) * L + k] + a;
      }
    }
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5;
  const int q = warp;
  if (q0 + q < L) {
    const float* arow = attn + (bh * L + q0 + q) * L;
    float d = 0.f;
    for (int k = lane; k < L; k += 32) d += arow[k] * lg[q * L + k];
    d = warp_sum(d);
    float* orow = dl + (bh * L + q0 + q) * L;
    for (int k = lane; k < L; k += 32) orow[k] = scale * arow[k] * (lg[q * L + k] - d);
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: dpair
// d pair[b,q,k,c] = sum_h attn[b,h,q,k] d_res_pair[b,q,h,c] + dl[b,h,q,k] W_b[h,c]. One block = 64 keys of one query; M = keys, N = c, K = 32 = (16 attn heads | 16 dl heads).
template <int H, int DP>
__global__ __launch_bounds__(128) void dpair_k(const float* __restrict__ attn, const float* __restrict__ dl, const float* __restrict__ dfeats,
                                               const float* __restrict__ Wb, float* __restrict__ dpair, int L) {
  using LY = Lay<H, DP>;
  constexpr int S = DP + 8;
  extern __shared__ __align__(16) float sm[];
  float* Bh = sm;
  float* Bl = sm + 32 * S;
  const int k0 = blockIdx.x * 64, q = blockIdx.y, b = blockIdx.z, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float* dr = dfeats + ((size_t)b * L + q) * LY::DFEAT + LY::OFF_P;
  for (int i = tid; i < 32 * DP; i += 128) {
    const int j = i / DP, c = i % DP, h = j & 15;
    float v = 0.f;
    if (h < H) v = j < 16 ? dr[h * DP + c] : Wb[h * DP + c];
    uint32_t hi, lo;
    split_tf(v, hi, lo);
    Bh[j * S + c] = __uint_as_float(hi);
    Bl[j * S + c] = __uint_as_float(lo);
  }
  __syncthreads();
  const int m0 = k0 + warp * 16;
  if (m0 >= L) return;
  const int ka = m0 + g, kb = m0 + g + 8;
  float acc[DP / 8][4];
#pragma unroll
  for (int n = 0; n < DP / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const float* src = ks < 2 ? attn : dl;
    const int h0 = (ks & 1) * 8 + t, h1 = h0 + 4;
    uint32_t ah[4], al[4];
    auto ld = [&](int h, int key) -> float {
      return (h < H && key < L) ? __ldg(src + (((size_t)b * H + h) * L + q) * L + key) : 0.f;
    };
    split_tf(ld(h0, ka), ah[0], al[0]);
    split_tf(ld(h0, kb), ah[1], al[1]);
    split_tf(ld(h1, ka), ah[2], al[2]);
    split_tf(ld(h1, kb), ah[3], al[3]);
#pragma unroll
    for (int n = 0; n < DP / 8; ++n) {
      uint32_t bh_[2], bl_[2];
      bh_[0] = __float_as_uint(Bh[(ks * 8 + t) * S + n * 8 + g]);
      bl_[0] = __float_as_uint(Bl[(ks * 8 + t) * S + n * 8 + g]);
      bh_[1] = __float_as_uint(Bh[(ks * 8 + t + 4) * S + n * 8 + g]);
      bl_[1] = __float_as_uint(Bl[(ks * 8 + t + 4) * S + n * 8 + g]);
      mma3(acc[n], ah, al, bh_, bl_);
    }
  }
  float* o = dpair + ((size_t)b * L + q) * L * DP;
#pragma unroll
  for (int n = 0; n < DP / 8; ++n) {
    if (ka < L) *reinterpret_cast<float2*>(o + (size_t)ka * DP + n * 8 + 2 * t) = make_float2(acc[n][0], acc[n][1]);
    if (kb < L) *reinterpret_cast<float2*>(o + (size_t)kb * DP + n * 8 + 2 * t) = make_float2(acc[n][2], acc[n][3]);
  }
}

// ----------------------------------------------------------------------------------------------------------------- backward: fin (per token)
// raw GEMM results -> the feature gradients (gq, gk, gv in the [B, L, H, *] layout of ipa_bwd_prep_k), S_q, and the point-weight partials
template <int H>
__global__ __launch_bounds__(256) void bwd_fin_k(const float* __restrict__ dqr, const float* __restrict__ dkr, const float* __restrict__ dvr,
                                                 const float* __restrict__ qh, const float* __restrict__ kh, const float* __restrict__ wraw,
                                                 float* __restrict__ gq, float* __restrict__ gk, float* __restrict__ gv, float* __restrict__ sq,
                                                 float* __restrict__ dwq, float* __restrict__ dwk, int L, float sw, float pw) {
  const size_t tok = blockIdx.x, b = tok / L, l = tok % L;
  const int tid = threadIdx.x;
  for (int i = tid; i < H * NFK; i += 256) {
    const int h = i / NFK, j = i % NFK;
    const size_t row = (b * H + h) * L + l;
    const float w = softplusf(wraw[h]) * pw;
    const float Sq = dqr[row * NFP + NFK], Sk = dkr[row * NFP + NFK];
    gq[tok * H * NFK + i] = j < NC ? sw * dqr[row * NFP + j] : w * (dqr[row * NFP + j] - qh[row * NFP + j] * Sq);
    gk[tok * H * NFK + i] = j < NC ? sw * dkr[row * NFP + j] : w * (dkr[row * NFP + j] - kh[row * NFP + j] * Sk);
  }
  for (int i = tid; i < H * NFV; i += 256) {
    const int h = i / NFV, j = i % NFV;
    gv[tok * H * NFV + i] = dvr[((b * H + h) * L + l) * NFV + j];
  }
  if (tid < H) {
    const size_t row = (b * H + tid) * L + l;
    float bil = 0.f, qn = 0.f, kn = 0.f;
    for (int j = NC; j < NFK; ++j) {
      bil += qh[row * NFP + j] * dqr[row * NFP + j];
      qn += qh[row * NFP + j] * qh[row * NFP + j];
      kn += kh[row * NFP + j] * kh[row * NFP + j];
    }
    const float Sq = dqr[row * NFP + NFK], Sk = dkr[row * NFP + NFK];
    dwq[tok * H + tid] = bil - 0.5f * Sq * qn;
    dwk[tok * H + tid] = -0.5f * Sk * kn;
    sq[tok * H + tid] = Sq;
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
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), "ipa_tc: ", name, " must be a contiguous float32 CUDA tensor");
}

template <typename K>
void set_smem(K kernel, size_t bytes, int device) {
  int max_optin = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  TORCH_CHECK(bytes <= (size_t)max_optin, "ipa_tc: needs ", bytes, " bytes of shared memory (device limit ", max_optin, " bytes)");
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

#define IPA_DISPATCH(H_, DP_, ...)                  \
  if ((H_) == 12 && (DP_) == 128) { constexpr int HH = 12, DD = 128; __VA_ARGS__; } \
  else if ((H_) == 4 && (DP_) == 32) { constexpr int HH = 4, DD = 32; __VA_ARGS__; } \
  else { TORCH_CHECK(false, "ipa_tc: unsupported (heads, d_pair) = (", H_, ", ", DP_, ")"); }

inline int cdiv(int a, int b) { return (a + b - 1) / b; }
template <int DP>
constexpr size_t pairagg_smem() { return (size_t)(64 * (DP + 4) + 2 * 16 * 68) * sizeof(float); }

}  // namespace

std::vector<at::Tensor> forward(at::Tensor proj, at::Tensor bq, at::Tensor bk, at::Tensor bv, at::Tensor pair, at::Tensor Wb, at::Tensor bb,
                                at::Tensor mask, at::Tensor wraw, at::Tensor R, at::Tensor t, int64_t H, double sw, double scale, double pw,
                                bool write_attn) {
  for (auto* x : {&proj, &bq, &bk, &bv, &pair, &Wb, &bb, &wraw, &R, &t}) check_f32(*x, "input");
  TORCH_CHECK(mask.is_cuda() && mask.scalar_type() == at::kBool && mask.is_contiguous(), "ipa_tc: mask must be a contiguous bool tensor");
  const int B = (int)pair.size(0), L = (int)pair.size(1), DPv = (int)pair.size(3), NP = (int)proj.size(2);
  const at::cuda::CUDAGuard guard(proj.device());
  const int dev = proj.device().index();
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto opt = proj.options();
  at::Tensor qh = at::empty({B, H, L, NFP}, opt), kh = at::empty({B, H, L, NFP}, opt), vh = at::empty({B, H, L, NFV}, opt);
  at::Tensor attn = at::empty({B, H, L, L}, opt), rv = at::empty({B, H, L, NFV}, opt), rpg = at::empty({B, L, H, 24}, opt);
  at::Tensor feats;
  IPA_DISPATCH(H, DPv, {
    using LY = Lay<HH, DD>;
    const size_t smpa = pairagg_smem<DD>();
    feats = at::empty({B, L, LY::DFEAT}, opt);
    prep_fwd_k<HH><<<B * L, 128, 0, stream>>>(proj.data_ptr<float>(), bq.data_ptr<float>(), bk.data_ptr<float>(), bv.data_ptr<float>(),
                                              R.data_ptr<float>(), t.data_ptr<float>(), qh.data_ptr<float>(), kh.data_ptr<float>(),
                                              vh.data_ptr<float>(), NP, L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t smr = (size_t)(2 * 16 + 4 * 16) * (DD + 4) * sizeof(float);
    set_smem(rowdot_k<HH, DD>, smr, dev);
    // the pair bias goes into `attn`'s storage and is overwritten in place by the softmax (each block reads and writes only its own rows)
    rowdot_k<HH, DD><<<dim3(cdiv(L, 256), L, B), 128, smr, stream>>>(pair.data_ptr<float>(), Wb.data_ptr<float>(), 0, attn.data_ptr<float>(), L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t sml = (size_t)(8 * NFK + 16 + 8 * L) * sizeof(float);
    set_smem(logits_k<HH>, sml, dev);
    logits_k<HH><<<dim3(cdiv(L, 8), HH, B), 256, sml, stream>>>(qh.data_ptr<float>(), kh.data_ptr<float>(), attn.data_ptr<float>(),
                                                                reinterpret_cast<const uint8_t*>(mask.data_ptr<bool>()), bb.data_ptr<float>(),
                                                                wraw.data_ptr<float>(), attn.data_ptr<float>(), L, (float)sw, (float)scale, (float)pw);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    headgemm_k<NFV / 8, false><<<dim3(cdiv(L, 16), HH, B), 128, 0, stream>>>(attn.data_ptr<float>(), vh.data_ptr<float>(), rv.data_ptr<float>(), L, HH);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    set_smem(pairagg_k<HH, DD>, smpa, dev);
    pairagg_k<HH, DD><<<dim3(L, B), 256, smpa, stream>>>(attn.data_ptr<float>(), pair.data_ptr<float>(), feats.data_ptr<float>(), LY::DFEAT, LY::OFF_P, L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    epi_fwd_k<HH, DD><<<B * L, 192, 0, stream>>>(rv.data_ptr<float>(), R.data_ptr<float>(), t.data_ptr<float>(), feats.data_ptr<float>(),
                                                  rpg.data_ptr<float>(), L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {feats, qh, kh, vh, attn, rpg};
}

// returns dproj, dR, dt, dWb, dbb, dwraw, dpair (empty when not needed)
std::vector<at::Tensor> backward(at::Tensor proj, at::Tensor bq, at::Tensor bk, at::Tensor bv, at::Tensor pair, at::Tensor Wb, at::Tensor wraw,
                                 at::Tensor R, at::Tensor t, at::Tensor qh, at::Tensor kh, at::Tensor vh, at::Tensor attn, at::Tensor feats,
                                 at::Tensor rpg, at::Tensor dfeats, int64_t H, double sw, double scale, double pw, bool need_dpair) {
  for (auto* x : {&proj, &bq, &bk, &bv, &pair, &Wb, &wraw, &R, &t, &qh, &kh, &vh, &attn, &feats, &rpg, &dfeats}) check_f32(*x, "input");
  const int B = (int)pair.size(0), L = (int)pair.size(1), DPv = (int)pair.size(3), NP = (int)proj.size(2);
  const at::cuda::CUDAGuard guard(proj.device());
  const int dev = proj.device().index();
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto opt = proj.options();
  at::Tensor dl = at::empty({B, H, L, L}, opt), dres = at::empty({B, H, L, NFV}, opt), dRt = at::empty({B, L, 12}, opt);
  at::Tensor dqr = at::empty({B, H, L, NFP}, opt), dkr = at::empty({B, H, L, NFP}, opt), dvr = at::empty({B, H, L, NFV}, opt);
  at::Tensor gq = at::empty({B, L, H, NFK}, opt), gk = at::empty({B, L, H, NFK}, opt), gv = at::empty({B, L, H, NFV}, opt);
  at::Tensor sq = at::empty({B, L, H}, opt), dwq = at::empty({B, L, H}, opt), dwk = at::empty({B, L, H}, opt);
  at::Tensor dproj = at::empty({B, L, NP}, opt), dR = at::empty({B, L, 3, 3}, opt), dt = at::empty({B, L, 3}, opt);
  at::Tensor dWb = at::empty({H, DPv}, opt), dbb = at::empty({H}, opt), dwraw = at::empty({H}, opt);
  at::Tensor dpair = need_dpair ? at::empty({B, L, L, DPv}, opt) : at::empty({0}, opt);
  IPA_DISPATCH(H, DPv, {
    using LY = Lay<HH, DD>;
    const size_t smpa = pairagg_smem<DD>();
    at::Tensor wpart = at::empty({B, L, HH * DD}, opt);
    bwd_b0_k<HH, DD><<<B * L, 256, 0, stream>>>(R.data_ptr<float>(), t.data_ptr<float>(), feats.data_ptr<float>(), rpg.data_ptr<float>(),
                                                dfeats.data_ptr<float>(), dres.data_ptr<float>(), dRt.data_ptr<float>(), L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t smr = (size_t)(2 * 16 + 4 * 16) * (DD + 4) * sizeof(float);
    set_smem(rowdot_k<HH, DD>, smr, dev);
    rowdot_k<HH, DD><<<dim3(cdiv(L, 256), L, B), 128, smr, stream>>>(pair.data_ptr<float>(), dfeats.data_ptr<float>() + LY::OFF_P, LY::DFEAT,
                                                                    dl.data_ptr<float>(), L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t smd = (size_t)(8 * NFV + 8 * L) * sizeof(float);
    set_smem(dsoft_k<HH>, smd, dev);
    dsoft_k<HH><<<dim3(cdiv(L, 8), HH, B), 256, smd, stream>>>(vh.data_ptr<float>(), dres.data_ptr<float>(), attn.data_ptr<float>(), dl.data_ptr<float>(),
                                                               L, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const dim3 gg(cdiv(L, 16), HH, B);
    headgemm_k<NFP / 8, false><<<gg, 128, 0, stream>>>(dl.data_ptr<float>(), kh.data_ptr<float>(), dqr.data_ptr<float>(), L, HH);
    headgemm_k<NFP / 8, true><<<gg, 128, 0, stream>>>(dl.data_ptr<float>(), qh.data_ptr<float>(), dkr.data_ptr<float>(), L, HH);
    headgemm_k<NFV / 8, true><<<gg, 128, 0, stream>>>(attn.data_ptr<float>(), dres.data_ptr<float>(), dvr.data_ptr<float>(), L, HH);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    set_smem(pairagg_k<HH, DD>, smpa, dev);
    pairagg_k<HH, DD><<<dim3(L, B), 256, smpa, stream>>>(dl.data_ptr<float>(), pair.data_ptr<float>(), wpart.data_ptr<float>(), HH * DD, 0, L);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (need_dpair) {
      const size_t smp = (size_t)2 * 32 * (DD + 8) * sizeof(float);
      set_smem(dpair_k<HH, DD>, smp, dev);
      dpair_k<HH, DD><<<dim3(cdiv(L, 64), L, B), 128, smp, stream>>>(attn.data_ptr<float>(), dl.data_ptr<float>(), dfeats.data_ptr<float>(),
                                                                    Wb.data_ptr<float>(), dpair.data_ptr<float>(), L);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    bwd_fin_k<HH><<<B * L, 256, 0, stream>>>(dqr.data_ptr<float>(), dkr.data_ptr<float>(), dvr.data_ptr<float>(), qh.data_ptr<float>(), kh.data_ptr<float>(),
                                             wraw.data_ptr<float>(), gq.data_ptr<float>(), gk.data_ptr<float>(), gv.data_ptr<float>(), sq.data_ptr<float>(),
                                             dwq.data_ptr<float>(), dwk.data_ptr<float>(), L, (float)sw, (float)pw);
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
  m.def("forward", &forward, "IPA tensor-core forward: prep + pair bias + logits + aggregations");
  m.def("backward", &backward, "IPA tensor-core backward");
}
