// col_attn_sm90.cu -- AlphaFold 2's MSA COLUMN attention on H100 (sm_90a): its own kernel, written for the shape the module actually
// has, with NO bias term anywhere in it.
//
//   o[a, i, h, :] = softmax_k( scl q[a, i, h, :] . k[a, k, h, :] + kpen[a, k] ) @ v[a, k, h, :]        (base 2)
//
// a = an independent attention row (a RESIDUE column of the MSA: 215 of them at the design length), i / k = MSA rows (the queries and the
// keys are the same axis, L = the MSA depth), h = head.  ``kpen`` is AlphaFold 2's additive key mask, per row, in log2 units: 0 for a real
// key and -1e4 log2(e) for a padded one (never -inf -- see docs/h100/msa_attention.md, "AlphaFold 2's -1e9 and a row with no real key": a
// finite penalty cancels, so a row with no real key keeps the softmax of its raw logits, which is what AlphaFold 2 means).
//
// WHY A KERNEL OF ITS OWN.  The engine's sm_90a pair-bias core (kernels/augmented_attention/cuda) is a 288-thread CTA holding ~100 KB of
// shared memory at two CTAs an SM, built for the token DiT's L 768-2048 where one CTA streams 12-32 key blocks and its TMA pipeline runs in
// steady state.  A column attention hands it L = the MSA depth (2 to 8 key blocks) over hundreds of independent rows: a latency-bound
// shape, where that CTA spends its life in a prologue.  Measured, it loses to a portable Triton core there, which on an H100 is a rule
// violation.  This kernel is the other design point -- a 128-thread CTA, ~37 KB of shared memory, cp.async + ldmatrix + mma.sync m16n8k16,
// 16 queries a warp -- so that many light CTAs cover the machine.
//
// STRUCTURE (FlashAttention-2, the engine's own A100 attention family's structure with the bias machinery removed; the PTX helpers below
// are a copy of kernels/augmented_attention/cuda/sm80/sm80_common.cuh, which itself says every kernel family owns its own copy):
//
//   col_fwd    one CTA = (row a, head h, BQ-query tile); warp w owns queries [16w, 16w+16).  K | V stream through an NKV-stage cp.async
//              ring with the key tile's penalties; per key tile: S = Q K^T (mma), online softmax in base 2, O += P V (mma).  Writes O bf16
//              and the row log-sum-exp (base 2).
//   col_delta  delta[a, h, i] = sum_d o do, fp32 accumulation over bf16 operands (what the backward's dS needs).
//   col_dkv    one CTA = (row a, head h, BK-key tile); K and V live in registers as the A operands, the query tiles stream.  Per query
//              tile: S^T = K Q^T, P^T, dP^T = V dO^T, dS^T = P^T (dP^T - delta), dv += P^T dO, dk += dS^T Q.  A masked key's dk / dv are
//              exactly zero, so the penalty is applied once in the epilogue instead of inside the loop.
//   col_dq     one CTA = (row a, head h, BQ-query tile); the key tiles stream as in the forward.  Per key tile: S, P (from the forward's
//              log-sum-exp and the key penalties -- here they MUST be inside the loop, dq sums over the keys), dP = dO V^T, dS, dq += dS K.
//
// Operands are the module's own layout, taken as they are: q | k | v | o | dq | dk | dv are [A, L, H, D] bf16 contiguous (token-major
// [A L][H D], head h at columns [D h, D h + D)), lse | delta are [A, H, L] fp32, kpen is [A, L] fp32.  Nothing is reshaped, nothing is
// pre-scaled: ``scl`` = log2(e) / sqrt(D) is applied inside.
//
// The entry points check every layout they rely on.  They read raw pointers, so a transposed view would silently be read as its own
// transpose: that is a bug this family has already paid for once (the column attention's mask is a transposed view of the MSA mask).
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace msacol {

// ------------------------------------------------------------------------------------------------ PTX helpers
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// D = A B + D, A 16x16 bf16 (row), B 16x8 bf16 (col), D 16x8 fp32
DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
DEVI void stg32(void* p, uint32_t v) { asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
DEVI float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// How many CTAs a multiprocessor must be able to hold, as a hint to the register allocator. It is not a cap on residency, it is a floor
// on it: the compiler keeps registers low enough that this many of these CTAs fit. At 2 it may spend ~128 registers a thread, which
// leaves 8 warps an SM -- 12.5 % occupancy on kernels the roofline says are LATENCY bound (col_dq sits at 24 % of its memory roofline
// and 45 % of its compute roofline, so neither pipe is the constraint and what is missing is work in flight). Shared memory does not
// stand in the way: col_dq's 26 KB would let eight CTAs sit on an SM's 228 KB.
#ifndef COL_OCC
#define COL_OCC 2
#endif

// [rows][HD] bf16 tile: HD / 8 granules of 16 B in a row of an ODD number of granules, so the 8 rows of an ldmatrix matrix fall into 8
// different bank groups with no swizzle.
template <int HD>
struct Tile {
  static constexpr int HG = HD / 8;
  static constexpr int PITCH = (HG % 2 ? HG : HG + 1) * 16;
  static DEVI uint32_t off(uint32_t row, uint32_t g) { return row * PITCH + g * 16; }
};

// ------------------------------------------------------------------------------------------------ forward
// grid (L / BQ, A, H), NW warps; smem: Q tile, then an NKV-stage ring of (K | V | the key tile's penalties)
template <int HD_, int BN_, int NW_, int NKV_>
struct FwdCfg {
  static constexpr int HD = HD_, BN = BN_, NW = NW_, NKV = NKV_;
  static constexpr int NTHR = 32 * NW, BQ = 16 * NW;
  static constexpr int NT = BN / 8, KB = BN / 16, KS = HD / 16, NO = HD / 8, HG = HD / 8;
  using T = Tile<HD>;
  static constexpr int Q_BYTES = BQ * T::PITCH;
  static constexpr int KV_BYTES = 2 * BN * T::PITCH;
  static constexpr int PEN_BYTES = BN * 4;
  static constexpr int STAGE = KV_BYTES + PEN_BYTES;
  static constexpr int SMEM = Q_BYTES + NKV * STAGE;
  static constexpr int NC = 2 * BN * HG;            // K | V chunks of 16 B
  static constexpr int KVN = (NC + NTHR - 1) / NTHR;
};

struct FwdParams {
  const __nv_bfloat16 *q, *k, *v;
  const float* kpen;      // [A][L] log2 units (0 / -MASK), or null
  __nv_bfloat16* o;
  float* lse;             // [A][H][L] base 2
  long long ld, ss;       // ld = H * D (row stride), ss = L (tokens between rows)
  int L, H;
  float scl;              // log2(e) / sqrt(D)
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_fwd(const FwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KB = G::KB, KS = G::KS, HG = G::HG, BN = G::BN, NKV = G::NKV;
  using T = typename G::T;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;

  // ---- the cp.async work of key tile j
  auto issue = [&](int j) {
    if (j < NJ) {
      const uint32_t st = sbase + G::Q_BYTES + (j % NKV) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::KVN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.v : p.k) + (rowtok + j * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * (G::KV_BYTES / 2) + T::off(token, g), src);
        }
      }
      if (p.kpen != nullptr && tid < BN / 4) cp_async16(st + G::KV_BYTES + tid * 16, p.kpen + (long long)a * p.L + j * BN + tid * 4);
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BQ * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + T::off(token, g), p.q + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue(j);

  float acc[NO][4], m[2], l[2];
#pragma unroll
  for (int i = 0; i < NO; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  m[0] = m[1] = -INFINITY;
  l[0] = l[1] = 0.f;

  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa[KS][4];
  bool qloaded = false;

  for (int j = 0; j < NJ; ++j) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue(j + NKV - 1);
    if (!qloaded) {  // Q landed with the first stage and stays in registers
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(qa[ks], sbase + T::off(qrow, 2 * ks + (lane >> 4)));
      qloaded = true;
    }
    const uint32_t kbase = sbase + G::Q_BYTES + (j % NKV) * G::STAGE, vbase = kbase + G::KV_BYTES / 2;
    // ---- S = Q K^T
    float sacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
        mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
      }
    // ---- scale into log2 units, add the key penalties, online softmax
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float p0 = 0.f, p1 = 0.f;
      if (p.kpen != nullptr) {
        const uint2 pu = lds64(kbase + G::KV_BYTES + (8 * nt + 2 * (lane & 3)) * 4);
        p0 = __uint_as_float(pu.x);
        p1 = __uint_as_float(pu.y);
      }
      sacc[nt][0] = fmaf(sacc[nt][0], p.scl, p0);
      sacc[nt][1] = fmaf(sacc[nt][1], p.scl, p1);
      sacc[nt][2] = fmaf(sacc[nt][2], p.scl, p0);
      sacc[nt][3] = fmaf(sacc[nt][3], p.scl, p1);
      mx[0] = fmaxf(mx[0], fmaxf(sacc[nt][0], sacc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sacc[nt][2], sacc[nt][3]));
    }
    float mu[2], alpha[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      mx[hh] = quad_max(mx[hh]);
      const float mnew = fmaxf(m[hh], mx[hh]);
      mu[hh] = mnew == -INFINITY ? 0.f : mnew;
      alpha[hh] = ex2f(m[hh] - mu[hh]);
      m[hh] = mnew;
    }
    uint32_t pa[KB][4];
    float rs[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const float q0 = ex2f(sacc[nt][0] - mu[0]), q1 = ex2f(sacc[nt][1] - mu[0]);
      const float q2 = ex2f(sacc[nt][2] - mu[1]), q3 = ex2f(sacc[nt][3] - mu[1]);
      rs[0] += q0 + q1;
      rs[1] += q2 + q3;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(q0, q1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(q2, q3);
    }
    l[0] = fmaf(l[0], alpha[0], rs[0]);
    l[1] = fmaf(l[1], alpha[1], rs[1]);
#pragma unroll
    for (int nt = 0; nt < NO; ++nt) {
      acc[nt][0] *= alpha[0];
      acc[nt][1] *= alpha[0];
      acc[nt][2] *= alpha[1];
      acc[nt][3] *= alpha[1];
    }
    // ---- O += P V
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t vb[4];
        ldsm_x4_t(vb, vbase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(acc[2 * np], pa[c], vb[0], vb[1]);
        mma16816(acc[2 * np + 1], pa[c], vb[2], vb[3]);
      }
  }
  // ---- epilogue
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const float lt = quad_sum(l[hh]);
    const float inv = lt > 0.f ? 1.f / lt : 1.f;
    const int query = qt * G::BQ + warp * 16 + (lane >> 2) + 8 * hh;
    const long long tok = rowtok + query;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt)
      stg32(p.o + tok * p.ld + h * HD + 8 * nt + 2 * (lane & 3), pack_bf16(acc[nt][2 * hh] * inv, acc[nt][2 * hh + 1] * inv));
    if ((lane & 3) == 0 && p.lse != nullptr)
      p.lse[((long long)a * p.H + h) * p.L + query] = lt > 0.f ? m[hh] + __log2f(lt) : -1e38f;
  }
}

// ------------------------------------------------------------------------------------------------ delta = rowsum(dO o)
// This is a pure streaming kernel -- it reads o and dO once and writes one float a row -- so it belongs AT the memory roofline, and the
// only thing that decides whether it gets there is how many bytes each thread has in flight. The shape of the operand decides the shape
// of the kernel: in [A, L, H, D] the channels of one (row, head, query) are contiguous and 2 D bytes long, while consecutive queries are
// a whole `ld` apart, so a coalesced access can only be built along D. D / 8 lanes, each with ONE 16-byte load, cover a row exactly;
// a warp then covers 32 / (D / 8) rows, and the dot product is reduced over the D / 8 lanes that share a row. That is 8 bf16 a thread an
// operand instead of one, which is what the first version got wrong (a 2-byte load a thread cannot keep the memory system busy: measured
// 134.6 us against a portable Triton kernel's 42.6 and a 39 us roofline at 113 MB and 3.0 TB/s).
template <int D_>
__global__ void __launch_bounds__(128) col_delta_vec(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ dov,
                                                     float* __restrict__ delta, int L, int H, long long ld, long long ss) {
  constexpr int LPR = D_ / 8;          // lanes a row: one 16-byte load each
  constexpr int RPW = 32 / LPR;        // rows a warp
  constexpr int RPB = 4 * RPW;         // rows a block (4 warps)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int a = blockIdx.y, h = blockIdx.z;
  const int query = blockIdx.x * RPB + warp * RPW + lane / LPR;
  if (query >= L) return;
  const int chunk = lane % LPR;
  const long long base = ((long long)a * ss + query) * ld + (long long)h * D_ + chunk * 8;
  const uint4 ov = *reinterpret_cast<const uint4*>(o + base);
  const uint4 dv = *reinterpret_cast<const uint4*>(dov + base);
  const __nv_bfloat16* ob = reinterpret_cast<const __nv_bfloat16*>(&ov);
  const __nv_bfloat16* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < 8; ++c) s += __bfloat162float(ob[c]) * __bfloat162float(db[c]);
  // the LPR lanes of one row are consecutive and LPR-aligned, so a shuffle down inside the group stays inside the row
#pragma unroll
  for (int off = LPR / 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if (chunk == 0) delta[((long long)a * H + h) * L + query] = s;
}

// The general fallback (any D <= 64, a head width of 48 included): one warp a query, a lane a channel.
__global__ void __launch_bounds__(128) col_delta(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ dov, float* __restrict__ delta, int L,
                                                 int H, int D, long long ld, long long ss) {
  const int lane = threadIdx.x & 31;
  const int a = blockIdx.y, h = blockIdx.z;
  const int query = (threadIdx.x >> 5) + (blockIdx.x << 2);
  if (query >= L) return;
  const long long tok = (long long)a * ss + query;
  const __nv_bfloat16* op = o + tok * ld + h * D;
  const __nv_bfloat16* dp = dov + tok * ld + h * D;
  float s = 0.f;
  for (int c = lane; c < D; c += 32) s += __bfloat162float(op[c]) * __bfloat162float(dp[c]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if (lane == 0) delta[((long long)a * H + h) * L + query] = s;
}

// ------------------------------------------------------------------------------------------------ backward, key side
template <int HD_, int BN_, int NW_, int NST_>
struct DkvCfg {
  static constexpr int HD = HD_, BN = BN_, NW = NW_, NST = NST_;
  static constexpr int NTHR = 32 * NW, BK = 16 * NW;
  static constexpr int NT = BN / 8, KB = BN / 16, KS = HD / 16, NO = HD / 8, HG = HD / 8;
  using T = Tile<HD>;
  static constexpr int KV_BYTES = BK * T::PITCH;
  static constexpr int QD_BYTES = BN * T::PITCH;
  static constexpr int ROWT_BYTES = 2 * BN * 4;
  static constexpr int STAGE = 2 * QD_BYTES + ROWT_BYTES;
  static constexpr int OFF_K = 0, OFF_V = KV_BYTES, OFF_STAGE = 2 * KV_BYTES;
  static constexpr int SMEM = OFF_STAGE + NST * STAGE;
  static constexpr int NC = 2 * BN * HG;
  static constexpr int QDN = (NC + NTHR - 1) / NTHR;
};

struct BwdParams {
  const __nv_bfloat16 *q, *k, *v, *dov;
  const float *lse, *delta, *kpen;
  __nv_bfloat16 *dq, *dk, *dv;
  long long ld, ss;
  int L, H;
  float scl;      // log2(e) / sqrt(D): q . k -> log2 units
  float sm_scale; // 1 / sqrt(D): the gradient's own scale
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_dkv(const BwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KB = G::KB, KS = G::KS, HG = G::HG, BN = G::BN, NST = G::NST;
  using T = typename G::T;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;
  const int g8 = lane >> 2, q4 = lane & 3;

  auto issue = [&](int s) {
    if (s < NJ) {
      const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::QDN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.dov : p.q) + (rowtok + s * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * G::QD_BYTES + T::off(token, g), src);
        }
      }
      if (tid < BN / 4) {
        const long long ri = ((long long)a * p.H + h) * p.L + s * BN + tid * 4;
        cp_async16(st + 2 * G::QD_BYTES + tid * 16, p.lse + ri);
        cp_async16(st + 2 * G::QD_BYTES + BN * 4 + tid * 16, p.delta + ri);
      }
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BK * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + G::OFF_K + T::off(token, g), p.k + (rowtok + kt * G::BK + token) * p.ld + h * HD + g * 8);
    cp_async16(sbase + G::OFF_V + T::off(token, g), p.v + (rowtok + kt * G::BK + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) issue(s);

  float dkacc[NO][4], dvacc[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }
  const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t kf[KS][4], vf[KS][4];
  cp_async_wait<NST - 2>();
  __syncthreads();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm_x4(kf[ks], sbase + G::OFF_K + T::off(krow, 2 * ks + (lane >> 4)));
    ldsm_x4(vf[ks], sbase + G::OFF_V + T::off(krow, 2 * ks + (lane >> 4)));
  }

  for (int s = 0; s < NJ; ++s) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    issue(s + NST - 1);
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    const uint32_t qbase = st, dobase = st + G::QD_BYTES, rowt = st + 2 * G::QD_BYTES;
    float sacc[NT][4], dpacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t qb[4], ob[4];
        ldsm_x4(qb, qbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        ldsm_x4(ob, dobase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], kf[ks], qb[0], qb[1]);
        mma16816(sacc[2 * pp + 1], kf[ks], qb[2], qb[3]);
        mma16816(dpacc[2 * pp], vf[ks], ob[0], ob[1]);
        mma16816(dpacc[2 * pp + 1], vf[ks], ob[2], ob[3]);
      }
    // P^T = 2^(scl k.q - lse[q]); the key penalty is NOT needed here (a masked key's dk / dv are zeroed in the epilogue)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint2 lu = lds64(rowt + (8 * nt + 2 * q4) * 4);
      const float l0 = __uint_as_float(lu.x), l1 = __uint_as_float(lu.y);
      sacc[nt][0] = ex2f(fmaf(sacc[nt][0], p.scl, -l0));
      sacc[nt][1] = ex2f(fmaf(sacc[nt][1], p.scl, -l1));
      sacc[nt][2] = ex2f(fmaf(sacc[nt][2], p.scl, -l0));
      sacc[nt][3] = ex2f(fmaf(sacc[nt][3], p.scl, -l1));
    }
    uint32_t pa[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t ob[4];
        ldsm_x4_t(ob, dobase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np], pa[c], ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa[c], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint2 du = lds64(rowt + BN * 4 + (8 * nt + 2 * q4) * 4);
      const float d0 = __uint_as_float(du.x), d1 = __uint_as_float(du.y);
      sacc[nt][0] *= dpacc[nt][0] - d0;
      sacc[nt][1] *= dpacc[nt][1] - d1;
      sacc[nt][2] *= dpacc[nt][2] - d0;
      sacc[nt][3] *= dpacc[nt][3] - d1;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t qb[4];
        ldsm_x4_t(qb, qbase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dkacc[2 * np], pa[c], qb[0], qb[1]);
        mma16816(dkacc[2 * np + 1], pa[c], qb[2], qb[3]);
      }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int key = kt * G::BK + warp * 16 + g8 + 8 * hh;
    const long long tok = rowtok + key;
    const bool ok = p.kpen == nullptr || __ldg(p.kpen + (long long)a * p.L + key) == 0.f;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt) {
      const float k0 = ok ? dkacc[nt][2 * hh] * p.sm_scale : 0.f, k1 = ok ? dkacc[nt][2 * hh + 1] * p.sm_scale : 0.f;
      const float v0 = ok ? dvacc[nt][2 * hh] : 0.f, v1 = ok ? dvacc[nt][2 * hh + 1] : 0.f;
      stg32(p.dk + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(k0, k1));
      stg32(p.dv + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(v0, v1));
    }
  }
}

// ------------------------------------------------------------------------------------------------ backward, query side
template <int HD_, int BN_, int NW_, int NKV_>
struct DqCfg {
  static constexpr int HD = HD_, BN = BN_, NW = NW_, NKV = NKV_;
  static constexpr int NTHR = 32 * NW, BQ = 16 * NW;
  static constexpr int NT = BN / 8, KB = BN / 16, KS = HD / 16, NO = HD / 8, HG = HD / 8;
  using T = Tile<HD>;
  static constexpr int Q_BYTES = BQ * T::PITCH;
  static constexpr int KV_BYTES = 2 * BN * T::PITCH;
  static constexpr int PEN_BYTES = BN * 4;
  static constexpr int STAGE = KV_BYTES + PEN_BYTES;
  static constexpr int OFF_Q = 0, OFF_DO = Q_BYTES, OFF_KV = 2 * Q_BYTES;
  static constexpr int SMEM = OFF_KV + NKV * STAGE;
  static constexpr int NC = 2 * BN * HG;
  static constexpr int KVN = (NC + NTHR - 1) / NTHR;
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_dq(const BwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KB = G::KB, KS = G::KS, HG = G::HG, BN = G::BN, NKV = G::NKV;
  using T = typename G::T;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;
  const int g8 = lane >> 2, q4 = lane & 3;

  auto issue = [&](int j) {
    if (j < NJ) {
      const uint32_t st = sbase + G::OFF_KV + (j % NKV) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::KVN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.v : p.k) + (rowtok + j * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * (G::KV_BYTES / 2) + T::off(token, g), src);
        }
      }
      if (p.kpen != nullptr && tid < BN / 4) cp_async16(st + G::KV_BYTES + tid * 16, p.kpen + (long long)a * p.L + j * BN + tid * 4);
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BQ * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + G::OFF_Q + T::off(token, g), p.q + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
    cp_async16(sbase + G::OFF_DO + T::off(token, g), p.dov + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue(j);

  float acc[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float lsev[2], dlt[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const long long ri = ((long long)a * p.H + h) * p.L + qt * G::BQ + warp * 16 + g8 + 8 * hh;
    lsev[hh] = __ldg(p.lse + ri);
    dlt[hh] = __ldg(p.delta + ri);
  }

  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa[KS][4], da[KS][4];
  bool loaded = false;

  for (int j = 0; j < NJ; ++j) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue(j + NKV - 1);
    if (!loaded) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        ldsm_x4(qa[ks], sbase + G::OFF_Q + T::off(qrow, 2 * ks + (lane >> 4)));
        ldsm_x4(da[ks], sbase + G::OFF_DO + T::off(qrow, 2 * ks + (lane >> 4)));
      }
      loaded = true;
    }
    const uint32_t kbase = sbase + G::OFF_KV + (j % NKV) * G::STAGE, vbase = kbase + G::KV_BYTES / 2;
    float sacc[NT][4], dpacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t kb[4], vb[4];
        ldsm_x4(kb, kbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        ldsm_x4(vb, vbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
        mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
        mma16816(dpacc[2 * pp], da[ks], vb[0], vb[1]);
        mma16816(dpacc[2 * pp + 1], da[ks], vb[2], vb[3]);
      }
    uint32_t pa[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float p0 = 0.f, p1 = 0.f;
      if (p.kpen != nullptr) {
        const uint2 pu = lds64(kbase + G::KV_BYTES + (8 * nt + 2 * q4) * 4);
        p0 = __uint_as_float(pu.x);
        p1 = __uint_as_float(pu.y);
      }
      const float s0 = ex2f(fmaf(sacc[nt][0], p.scl, p0) - lsev[0]), s1 = ex2f(fmaf(sacc[nt][1], p.scl, p1) - lsev[0]);
      const float s2 = ex2f(fmaf(sacc[nt][2], p.scl, p0) - lsev[1]), s3 = ex2f(fmaf(sacc[nt][3], p.scl, p1) - lsev[1]);
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(s0 * (dpacc[nt][0] - dlt[0]), s1 * (dpacc[nt][1] - dlt[0]));
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(s2 * (dpacc[nt][2] - dlt[1]), s3 * (dpacc[nt][3] - dlt[1]));
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t kb[4];
        ldsm_x4_t(kb, kbase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(acc[2 * np], pa[c], kb[0], kb[1]);
        mma16816(acc[2 * np + 1], pa[c], kb[2], kb[3]);
      }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const long long tok = rowtok + qt * G::BQ + warp * 16 + g8 + 8 * hh;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt)
      stg32(p.dq + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(acc[nt][2 * hh] * p.sm_scale, acc[nt][2 * hh + 1] * p.sm_scale));
  }
}

}  // namespace msacol

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#ifndef COL_HD
#define COL_HD 32  // head width this build serves
#endif
#ifndef COL_NW
#define COL_NW 4  // warps a CTA: 16 queries (or keys) each
#endif
#ifndef COL_BN_F
#define COL_BN_F 64  // forward: keys a tile
#endif
#ifndef COL_BN_B
#define COL_BN_B 32  // dK / dV: the streamed QUERY tile
#endif
// dQ streams KEY tiles, and it is a different kernel with a different reuse pattern, so it gets its own knob: the first sweep moved the
// two together and 32 won on their SUM, which says nothing about either alone. The timeline ranks dQ at +68 us against Triton's, the
// largest remaining cell, and 16 iterations of a 32-key tile is the first thing to suspect.
#ifndef COL_BN_DQ
#define COL_BN_DQ COL_BN_B
#endif

namespace {
using FwdG = msacol::FwdCfg<COL_HD, COL_BN_F, COL_NW, 3>;
using DkvG = msacol::DkvCfg<COL_HD, COL_BN_B, COL_NW, 3>;
using DqG = msacol::DqCfg<COL_HD, COL_BN_DQ, COL_NW, 3>;

constexpr float LOG2E = 1.4426950408889634f;

// [A, L, H, D] bf16, contiguous. The kernels take raw pointers and check nothing themselves, so every layout they rely on is checked
// HERE -- a transposed or sliced view would otherwise be read as its own transpose, silently.
void check_bf16(const torch::Tensor& t, const char* name, int A, int L, int H, int D) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16, name, ": CUDA bf16 expected");
  TORCH_CHECK(t.dim() == 4 && t.size(0) == A && t.size(1) == L && t.size(2) == H && t.size(3) == D, name, ": [A, L, H, D] = [", A, ", ", L,
              ", ", H, ", ", D, "] expected, got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), name, ": contiguous expected (the kernel reads it as a raw row-major plane)");
}
void check_rows(const torch::Tensor& t, const char* name, int A, int H, int L) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, name, ": CUDA float32 expected");
  TORCH_CHECK(t.dim() == 3 && t.size(0) == A && t.size(1) == H && t.size(2) == L, name, ": [A, H, L] expected, got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), name, ": contiguous expected");
}
const float* check_pen(const c10::optional<torch::Tensor>& kpen, int A, int L) {
  if (!kpen.has_value() || !kpen->defined()) return nullptr;
  const torch::Tensor& t = *kpen;
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, "kpen: CUDA float32 expected");
  TORCH_CHECK(t.dim() == 2 && t.size(0) == A && t.size(1) == L, "kpen: [A, L] expected, got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), "kpen: contiguous expected (the column attention's mask is a transposed view: it must be made "
                                 "contiguous before it gets here, or the kernel reads its transpose)");
  return t.data_ptr<float>();
}
}  // namespace

// o = softmax_k(q . k / sqrt(D) + kmask) v over A independent rows of L queries = L keys, H heads of COL_HD.
// q / k / v / o [A, L, H, D] bf16; kpen [A, L] fp32 in LOG2 units (0 / -1e4 log2 e) or none; lse [A, H, L] fp32 (base 2).
void col_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> kpen, torch::Tensor o, torch::Tensor lse) {
  const int A = q.size(0), L = q.size(1), H = q.size(2), D = q.size(3);
  TORCH_CHECK(D == COL_HD, "head width ", D, ": this build serves ", COL_HD);
  TORCH_CHECK(L % FwdG::BQ == 0 && L % FwdG::BN == 0, "L ", L, ": a multiple of ", FwdG::BQ, " and ", FwdG::BN, " expected");
  check_bf16(q, "q", A, L, H, D);
  check_bf16(k, "k", A, L, H, D);
  check_bf16(v, "v", A, L, H, D);
  check_bf16(o, "o", A, L, H, D);
  check_rows(lse, "lse", A, H, L);
  msacol::FwdParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
                      check_pen(kpen, A, L),
                      reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                      lse.data_ptr<float>(),
                      (long long)H * D,
                      (long long)L,
                      L,
                      H,
                      LOG2E / sqrtf((float)D)};
  if (FwdG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_fwd<FwdG>, cudaFuncAttributeMaxDynamicSharedMemorySize, FwdG::SMEM);
  msacol::col_fwd<FwdG><<<dim3(L / FwdG::BQ, A, H), FwdG::NTHR, FwdG::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_fwd launch failed");
}

// delta[a, h, i] = sum_d o do, fp32 accumulation over bf16 operands.
void col_delta(torch::Tensor o, torch::Tensor dov, torch::Tensor delta) {
  const int A = o.size(0), L = o.size(1), H = o.size(2), D = o.size(3);
  check_bf16(o, "o", A, L, H, D);
  check_bf16(dov, "dO", A, L, H, D);
  check_rows(delta, "delta", A, H, L);
  const auto* op = reinterpret_cast<const __nv_bfloat16*>(o.data_ptr());
  const auto* dp = reinterpret_cast<const __nv_bfloat16*>(dov.data_ptr());
  float* dl = delta.data_ptr<float>();
  const long long ld = (long long)H * D, ss = (long long)L;
  auto stream = at::cuda::getCurrentCUDAStream();
  // The vectorised build where D / 8 is a power of two (the widths these modules actually run: 32 for the Evoformer, 16 for the
  // extra-MSA stack's 8-wide heads padded up, 64 at the top of the range). D = 48 keeps the scalar fallback: its 6 lanes a row do not
  // reduce by shuffle.
  const int rpb = 4 * (32 / (D / 8));
#define COL_DELTA_VEC(DD)                                                                                                                  \
  msacol::col_delta_vec<DD><<<dim3((L + rpb - 1) / rpb, A, H), 128, 0, stream>>>(op, dp, dl, L, H, ld, ss)
  if (D == 16)
    COL_DELTA_VEC(16);
  else if (D == 32)
    COL_DELTA_VEC(32);
  else if (D == 64)
    COL_DELTA_VEC(64);
  else
    msacol::col_delta<<<dim3((L + 3) / 4, A, H), 128, 0, stream>>>(op, dp, dl, L, H, D, ld, ss);
#undef COL_DELTA_VEC
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_delta launch failed");
}

// dq, dk, dv (all bf16 [A, L, H, D]) from the forward's lse and delta.
void col_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dov, torch::Tensor lse, torch::Tensor delta,
             c10::optional<torch::Tensor> kpen, torch::Tensor dq, torch::Tensor dk, torch::Tensor dv) {
  const int A = q.size(0), L = q.size(1), H = q.size(2), D = q.size(3);
  TORCH_CHECK(D == COL_HD, "head width ", D, ": this build serves ", COL_HD);
  TORCH_CHECK(L % DkvG::BK == 0 && L % DkvG::BN == 0 && L % DqG::BQ == 0 && L % DqG::BN == 0, "L ", L, ": not a multiple of the tiles");
  check_bf16(q, "q", A, L, H, D);
  check_bf16(k, "k", A, L, H, D);
  check_bf16(v, "v", A, L, H, D);
  check_bf16(dov, "dO", A, L, H, D);
  check_bf16(dq, "dq", A, L, H, D);
  check_bf16(dk, "dk", A, L, H, D);
  check_bf16(dv, "dv", A, L, H, D);
  check_rows(lse, "lse", A, H, L);
  check_rows(delta, "delta", A, H, L);
  msacol::BwdParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(dov.data_ptr()),
                      lse.data_ptr<float>(),
                      delta.data_ptr<float>(),
                      check_pen(kpen, A, L),
                      reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()),
                      reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
                      reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
                      (long long)H * D,
                      (long long)L,
                      L,
                      H,
                      LOG2E / sqrtf((float)D),
                      1.0f / sqrtf((float)D)};
  auto stream = at::cuda::getCurrentCUDAStream();
  if (DkvG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_dkv<DkvG>, cudaFuncAttributeMaxDynamicSharedMemorySize, DkvG::SMEM);
  if (DqG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_dq<DqG>, cudaFuncAttributeMaxDynamicSharedMemorySize, DqG::SMEM);
  msacol::col_dkv<DkvG><<<dim3(L / DkvG::BK, A, H), DkvG::NTHR, DkvG::SMEM, stream>>>(p);
  msacol::col_dq<DqG><<<dim3(L / DqG::BQ, A, H), DqG::NTHR, DqG::SMEM, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_bwd launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("col_fwd", &col_fwd, "MSA column attention forward (sm_90a, no bias)");
  m.def("col_delta", &col_delta, "rowsum(dO o)");
  m.def("col_bwd", &col_bwd, "MSA column attention backward (sm_90a, no bias)");
}
