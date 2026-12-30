// BF16 training forward cores for TriangleAttention on H100 (sm_90a), derived from sokrypton/colabfold-cuda's
// resident-bias (shortBias200 / flash90K) and 4-row streaming (streamRows16_4x3K) Hopper schedules:
//   - Native BF16 Q, K, V, sbias operands (no FP16 cast, no FP16 overflow risk)
//   - Exact FP32 score accumulation (wgmma.m64n64k16.f32.bf16.bf16), FP32 exp2 softmax with lazy peak update,
//     FP32 [O | l] accumulation (wgmma.m64n40k16.f32.bf16.bf16)
//   - Base-2 FP32 LSE output [B, N, H, S] matching triattn_bwd_sm90.cu
//   - Disjoint S[32] / P[16] register overlap with 120-reg consumer / 32-reg producer split (0 spills, 0 C7512)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#include "../../../_pdl.cuh"

namespace cft {

constexpr int BQ = 64, BK = 64, D = 32;
constexpr int BIAS_B = BQ * BK * 2;   // 8 KiB
constexpr int KT_B = BK * D * 2;      // 4 KiB
constexpr int KM_MAXB = 64;
constexpr float TA_TAU = 8.f;

#define CFT_DEVI __device__ __forceinline__

CFT_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CFT_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
CFT_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
CFT_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
CFT_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
CFT_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CFT_DEVI void tma3B(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
               " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CFT_DEVI void proxyFence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
CFT_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
CFT_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
CFT_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
CFT_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

template <int N> CFT_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> CFT_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
CFT_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
CFT_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
CFT_DEVI void ldsm4xT(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
CFT_DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
CFT_DEVI float2 bf2f(uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); }
CFT_DEVI uint32_t pack2bf(float a, float b) {
  const __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// S[64 x 64, f32] += A[64 x 16 bf16, regs] B[16 x 64 bf16, shared, K-major]
CFT_DEVI void mmaS_RS_bf16(float (&d)[32], const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

// S[64 x 64, f32] += A[64 x 16 bf16, shared] B[16 x 64 bf16, shared, K-major]
CFT_DEVI void mmaS_SS_bf16(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
}

// [O | l] += P[64 x 16 bf16, regs] [V | 1][16 x 40 bf16, shared, MN-major]
CFT_DEVI void mmaOL_bf16(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "{%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

struct PVAcc {
  float o[16] = {}, l[4] = {};
  CFT_DEVI void fence() { fenceF(o); fenceF(l); }
  CFT_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[4 * et] *= c0; o[4 * et + 1] *= c0;
      o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
    }
    l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
  }
  CFT_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL_bf16(l, o, a, b); }
  CFT_DEVI float sum(int side) const { return side ? l[2] : l[0]; }
  CFT_DEVI uint32_t packOut(int et, int side, float iv) const {
    const int pos = 4 * et + 2 * side;
    return pack2bf(o[pos] * iv, o[pos + 1] * iv);
  }
};

// Softmax in FP32 from S[32] -> packed BF16 P[16], updating running log2 max m[2] lazily (threshold TA_TAU = 8)
CFT_DEVI void softmaxPack(const float (&S)[32], uint32_t (&P)[16], PVAcc& acc, float (&m)[2], float scl, bool isFirst) {
  float rm0 = -INFINITY, rm1 = -INFINITY;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    rm0 = fmaxf(rm0, fmaxf(S[4 * c + 0], S[4 * c + 1]));
    rm1 = fmaxf(rm1, fmaxf(S[4 * c + 2], S[4 * c + 3]));
  }
  const float t0 = rm0 * scl, t1 = rm1 * scl;
  if (isFirst || __any_sync(0xffffffffu, (t0 > m[0] + TA_TAU) | (t1 > m[1] + TA_TAU))) {
    float mx0 = t0, mx1 = t1;
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float nm0 = fmaxf(m[0], mx0), nm1 = fmaxf(m[1], mx1);
    if (!isFirst) {
      const float c0 = (m[0] > -INFINITY) ? ex2f(m[0] - nm0) : 1.f;
      const float c1 = (m[1] > -INFINITY) ? ex2f(m[1] - nm1) : 1.f;
      acc.scale(c0, c1);
    }
    m[0] = nm0; m[1] = nm1;
  }
  const float off0 = (m[0] > -INFINITY) ? m[0] : 0.f;
  const float off1 = (m[1] > -INFINITY) ? m[1] : 0.f;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    P[4 * kk + 0] = pack2bf(ex2f(fmaf(S[8 * kk + 0], scl, -off0)), ex2f(fmaf(S[8 * kk + 1], scl, -off0)));
    P[4 * kk + 1] = pack2bf(ex2f(fmaf(S[8 * kk + 2], scl, -off1)), ex2f(fmaf(S[8 * kk + 3], scl, -off1)));
    P[4 * kk + 2] = pack2bf(ex2f(fmaf(S[8 * kk + 4], scl, -off0)), ex2f(fmaf(S[8 * kk + 5], scl, -off0)));
    P[4 * kk + 3] = pack2bf(ex2f(fmaf(S[8 * kk + 6], scl, -off1)), ex2f(fmaf(S[8 * kk + 7], scl, -off1)));
  }
}

// Load bf16 bias tile [64 q][64 k] (128B swizzle) into S[32] FP32
template <bool BT>
CFT_DEVI void loadBiasF32(float (&S)[32], uint32_t b0) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    uint32_t r4[4];
    if constexpr (BT) { ldsm4xT(r4, b0 + 2048u * c); }
    else { ldsm4x(r4, b0 ^ (32u * c)); }
    const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
    S[8 * c + 0] = a0.x; S[8 * c + 1] = a0.y;
    S[8 * c + 2] = a1.x; S[8 * c + 3] = a1.y;
    S[8 * c + 4] = a2.x; S[8 * c + 5] = a2.y;
    S[8 * c + 6] = a3.x; S[8 * c + 7] = a3.y;
  }
}

// =================================================================================================
// 1. Resident-bias short core (L = 64 .. 256): 4 consumer WGs + 1 producer WG, 120/32 reg split
// =================================================================================================
struct ShortTrainParams {
  CUtensorMap mq;               // [rows][n][H * 32] bf16, box (32, 64, 1), no swizzle
  CUtensorMap mk, mv;           // [rows][n][H * 32] bf16, box (32, 64, 1), 64B swizzle
  CUtensorMap mb;               // [B * H][n][n] bf16 bias / scale, box (64, 64, 1), 128B swizzle
  __nv_bfloat16* out;           // [rows][n][H * 32] bf16
  float* lse;                   // [B, N, H, S] fp32 base-2 LSE (or nullptr)
  const unsigned char* km;      // bool [B][n] key mask or nullptr
  int n, heads, batch;
  float scl;                    // scale * log2(e)
};

template <int TQ_>
struct RBLayTrain {
  static constexpr int R = 4, NST = 4, BT = 4, QSLOTS = 2, TQ = TQ_, RR = R / TQ;
  static constexpr int K_B = BK * D * 2, KV_ROW = 2 * K_B, STG = RR * KV_ROW, Q_B = BQ * D * 2, QGB = R * Q_B;
  static constexpr int O_ONES = NST * STG, O_QGS = O_ONES + 2048, O_BIASR = O_QGS + QSLOTS * QGB, O_BARS = O_BIASR + TQ * BT * BIAS_B;
  static constexpr int O_KT = O_BARS + (2 * NST + 2 * QSLOTS + 2) * 8, BYTES = O_KT + 16;
  static constexpr int THREADS = R * 128 + 128;
  static_assert(BYTES <= 232448, "smem");
  static_assert(O_ONES < (1 << 18), "O_ONES must fit 14-bit WGMMA offset");
};

template <int TQ_, bool BIAS_T>
__global__ void __launch_bounds__(RBLayTrain<TQ_>::THREADS, 1) triattn_short_train_cf_sm90(const __grid_constant__ ShortTrainParams p) {
  using L = RBLayTrain<TQ_>;
  constexpr int R = L::R, NST = L::NST, RR = L::RR, TQ = L::TQ, STG = L::STG, Q_B = L::Q_B, QGB = L::QGB, QSLOTS = L::QSLOTS, K_B = L::K_B, KV_ROW = L::KV_ROW;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  int* kt = reinterpret_cast<int*>(smem + L::O_KT);
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n / BQ + TQ - 1) / TQ, RG = n / RR;
  const int NC = p.batch * p.heads * QT, cmb0 = (int)blockIdx.x % NC, jj0 = (int)blockIdx.x / NC;
  const int JJ0 = ((int)gridDim.x - cmb0 + NC - 1) / NC;
  const int qt = cmb0 % QT, bh = cmb0 / QT, h = bh % p.heads, rowB = (bh / p.heads) * n;

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    barInit(bBar, 1);
    *kt = p.km == nullptr ? n : 1;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x3F803F80u;  // bf16 (1.0, 1.0)
  if (p.km != nullptr) {
    __syncthreads();
    if (tid < n / 16) {
      const uint4 v = *(reinterpret_cast<const uint4*>(p.km + rowB) + tid);
      const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
      int last = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) if (w4[i] != 0u) last = tid * 16 + 4 * i + (31 - __clz(w4[i])) / 8 + 1;
      if (last > 0) atomicMax(kt, last);
    }
  }
  proxyFence();
  __syncthreads();
  fjepdl::wait();
  if (tid == 0) fjepdl::trigger();
  const int tiles = __shfl_sync(~0u, (*kt + BK - 1) / BK, 0);
  auto itemAt = [&](uint32_t kk, int& row0) -> bool {
    const int rg = jj0 + (int)kk * JJ0;
    row0 = rowB + rg * RR;
    return rg < RG;
  };

  if (wg == R) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0;
      const int q0 = qt * TQ * BQ;
      auto issueQ = [&](uint32_t kk) {
        int row0;
        if (!itemAt(kk, row0)) return;
        const int qs = (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        barExpect(qFull + qs, R * Q_B);
#pragma unroll
        for (int r = 0; r < R; ++r)
          tma3(qg + r * Q_B, &p.mq, qFull + qs, h * D, q0 + (r / RR) * BQ, row0 + r % RR);
      };
      int row0;
      if (itemAt(0, row0)) {
        barExpect(bBar, TQ * tiles * BIAS_B);
        for (int tq = 0; tq < TQ; ++tq)
          for (int t = 0; t < tiles; ++t)
            tma3(su(smem) + L::O_BIASR + (tq * tiles + t) * BIAS_B, &p.mb, bBar,
                 BIAS_T ? q0 + tq * BQ : t * BK, BIAS_T ? t * BK : q0 + tq * BQ, bh);
      }
      issueQ(0);
      for (; itemAt(k, row0); ++k) {
        issueQ(k + 1);
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= (uint32_t)NST) barWait(empty + s, ((u / (uint32_t)NST) - 1u) & 1u);
          barExpect(full + s, STG);
          const uint32_t base = su(smem) + s * STG;
#pragma unroll
          for (int r = 0; r < RR; ++r) {
            tma3(base + r * KV_ROW, &p.mk, full + s, h * D, t * BK, row0 + r);
            tma3(base + r * KV_ROW + K_B, &p.mv, full + s, h * D, t * BK, row0 + r);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int wr = wg % RR, wtq = wg / RR;
  const int q0 = (qt * TQ + wtq) * BQ;
  const uint32_t smU = su(smem);
  const uint32_t qOff = (uint32_t)(warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * (D * 2) + (uint32_t)(lane >> 4) * 16u;
  const uint32_t bOff = BIAS_T
      ? (uint32_t)((lane & 7) + (lane >> 4) * 8) * 128u + ((((uint32_t)warp * 2u + ((lane >> 3) & 1u)) ^ (lane & 7u)) << 4)
      : (uint32_t)(warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * 128u + ((((uint32_t)(lane >> 4)) ^ (lane & 7u)) << 4);
  const uint32_t bBase0 = smU + L::O_BIASR + wtq * tiles * BIAS_B + bOff;
  const uint32_t onesU = smU + L::O_ONES;
  uint32_t u = 0;
  bool biasIn = false;

  for (uint32_t k = 0;; ++k) {
    int row0;
    if (!itemAt(k, row0)) break;
    const int qs = (int)(k & 1);
    barWait(qFull + qs, (k / (uint32_t)QSLOTS) & 1u);
    const uint32_t qBase = smU + L::O_QGS + qs * QGB + wg * Q_B + qOff;
    uint32_t qReg[2][4];
    ldsm4x(qReg[0], qBase);
    ldsm4x(qReg[1], qBase + 32u);
    fenceR(qReg[0]); fenceR(qReg[1]);
    proxyFence();
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qs);
    if (!biasIn) { barWait(bBar, 0); biasIn = true; }

    PVAcc acc{};
    float m[2] = {-INFINITY, -INFINITY};
    float S[32];
    uint32_t P[16];

    auto loadQK = [&](int t, uint32_t ut) __attribute__((always_inline)) {
      const int s = (int)(ut % NST);
      barWait(full + s, (ut / NST) & 1u);
      loadBiasF32<BIAS_T>(S, bBase0 + (uint32_t)t * BIAS_B);
      fenceF(S); wgFence();
      const uint32_t kBase = smU + s * STG + wr * KV_ROW;
      mmaS_RS_bf16(S, qReg[0], desc64(kBase));
      mmaS_RS_bf16(S, qReg[1], desc64(kBase + 32u));
      wgCommit();
    };
    auto issuePV = [&](int s) __attribute__((always_inline)) {
      const uint32_t vBase = smU + (uint32_t)s * STG + wr * KV_ROW + K_B;
      acc.fence();
      fenceR(P);
      wgFence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t va = vBase + (uint32_t)kk * 1024u;
        const uint64_t desc = (2ull << 62) | (32ull << 32) | ((uint64_t)((onesU - va) >> 4) << 16) | (uint64_t)((va >> 4) & 0x3fffu);
        acc.mma(P + 4 * kk, desc);
      }
      wgCommit();
    };

    loadQK(0, u);
    wgWait0();
    fenceF(S);
#pragma unroll 1
    for (int t = 0; t < tiles - 1; ++t, ++u) {
      const int s = (int)(u % NST);
      softmaxPack(S, P, acc, m, p.scl, t == 0);
      issuePV(s);
      loadQK(t + 1, u + 1);
      wgWait1();
      acc.fence();
      __syncwarp();
      if (lane == 0) barArrive(empty + s);
      wgWait0();
      fenceF(S);
    }
    {
      const int s = (int)(u % NST);
      softmaxPack(S, P, acc, m, p.scl, tiles == 1);
      issuePV(s);
      wgWait0();
      acc.fence();
      __syncwarp();
      if (lane == 0) barArrive(empty + s);
      ++u;
    }

    // Epilogue: O / l -> bf16 out + base-2 fp32 LSE
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const float l = acc.sum(side), inv = l > 0.f ? 1.f / l : 0.f;
      const int i = q0 + warp * 16 + side * 8 + g;
      if (p.lse != nullptr && tig == 0 && i < n) {
        p.lse[((size_t)(row0 + wr) * p.heads + h) * n + i] = (m[side] > -INFINITY ? m[side] : 0.f) + __log2f(l);
      }
      uint32_t r[4];
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) r[e4] = acc.packOut(e4, side, inv);
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
      const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
      const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
      if (i < n) {
        const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + wr) * n + i) * (p.heads * D) + h * D + tig * 8) = out4;
      }
    }
  }
}

// =================================================================================================
// 2. Streaming 3-row x 2-query-tile core (L >= 128, L % 128 == 0): 3 consumer WGs + 1 producer WG
//    160/32 reg split (= 65,536 regs exact), 4-stage TMA ring, disjoint S[32] / P[16] overlap, 0 spills, 0 C7512
// =================================================================================================
struct StreamTrainParams {
  CUtensorMap mq, mk, mv;       // [H * 32, B * N * S] bf16, box (32, 64), 64B swizzle
  CUtensorMap mb;               // [S, B * H * S] bf16 bias / scale, box (64, 64), 128B swizzle
  __nv_bfloat16* out;           // [B * N * S, H * 32] bf16
  float* lse;                   // [B, N, H, S] fp32 base-2 LSE (or nullptr)
  const unsigned char* km;      // bool [B][n] key mask or nullptr
  int n, N, heads, batch, items;
  float scl;                    // scale * log2(e)
};

namespace st2 {
constexpr int R = 3, NST = 4;
constexpr int STG = 2 * BIAS_B + 2 * R * KT_B;  // 16 KB bias + 24 KB K/V = 40 KiB (1024B-aligned)
constexpr int Q_TILE = R * BQ * D * 2;          // 12 KiB (3 rows x 64 q x 32 bf16)
constexpr int O_ONES = NST * STG;               // 160 KiB
constexpr int O_Q = O_ONES + 2048;              // 162 KiB
constexpr int O_BARS = O_Q + 2 * Q_TILE;        // 186 KiB
constexpr int O_KT = O_BARS + 128;
constexpr int SMEM = O_KT + KM_MAXB * 4;
static_assert(SMEM <= 232448, "smem");
constexpr int THREADS = 512;
}  // namespace st2

CFT_DEVI void tma2(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1) : "memory");
}
CFT_DEVI void tma2B(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
               " cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], pol;\n}\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1) : "memory");
}

template <bool BT>
__global__ void __launch_bounds__(st2::THREADS, 1) triattn_stream_train_cf_sm90(const __grid_constant__ StreamTrainParams p) {
  using namespace st2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  int* kts = reinterpret_cast<int*>(smem + O_KT);
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  const int n = p.n, N = p.N, heads = p.heads, qPairs = n / (2 * BQ), NG = (N + R - 1) / R;
  const int G = (int)gridDim.x, c = (int)blockIdx.x;

  auto decode = [&](int item, int& q0, int& b, int& rg, int& h) {
    const int qp = item % qPairs;
    int tmp = item / qPairs;
    h = tmp % heads; tmp /= heads;
    rg = tmp % NG; b = tmp / NG;
    q0 = qp * (2 * BQ);
  };
  auto row0 = [&](int b, int r_idx) -> int { return (b * N + min(r_idx, N - 1)) * n; };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 12); }
    barInit(qFull, 1); barInit(qEmpty, 12);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3F803F80u;  // bf16 (1.0, 1.0)
  if (p.km != nullptr) {
    if (tid < p.batch) {
      int last = 1;
      for (int i = 0; i < n; ++i) if (p.km[tid * n + i]) last = i + 1;
      kts[tid] = (last + BK - 1) / BK;
    }
  }
  proxyFence();
  __syncthreads();
  fjepdl::wait();
  if (tid == 0) fjepdl::trigger();

  auto keyTiles = [&](int b) -> int {
    return p.km == nullptr ? (n / BK) : kts[b];
  };

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t smU = su(smem);
      uint32_t u = 0, qk = 0;
      for (int item = c; item < p.items; item += G, ++qk) {
        int q0, b, rg, h;
        decode(item, q0, b, rg, h);
        const int bh = b * heads + h;
        const int tiles = keyTiles(b);
        if (qk > 0) barWait(qEmpty, (qk - 1u) & 1u);
        barExpect(qFull, 2 * Q_TILE);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int rw = row0(b, rg * R + r);
          tma2(smU + O_Q + r * KT_B, &p.mq, qFull, h * D, rw + q0);
          tma2(smU + O_Q + Q_TILE + r * KT_B, &p.mq, qFull, h * D, rw + q0 + BQ);
        }
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= (uint32_t)NST) barWait(empty + s, ((u / (uint32_t)NST) - 1u) & 1u);
          barExpect(full + s, STG);
          const uint32_t base = smU + s * STG;
          tma2B(base, &p.mb, full + s, BT ? q0 : t * BK, bh * n + (BT ? t * BK : q0));
          tma2B(base + BIAS_B, &p.mb, full + s, BT ? q0 + BQ : t * BK, bh * n + (BT ? t * BK : q0 + BQ));
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const int rw = row0(b, rg * R + r) + t * BK;
            tma2(base + 2 * BIAS_B + r * KT_B, &p.mk, full + s, h * D, rw);
            tma2(base + 2 * BIAS_B + R * KT_B + r * KT_B, &p.mv, full + s, h * D, rw);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smU = su(smem);
  const uint32_t bOff = BT
      ? (uint32_t)((lane & 7) + (lane >> 4) * 8) * 128u + ((((uint32_t)warp * 2u + ((lane >> 3) & 1u)) ^ (lane & 7u)) << 4)
      : (uint32_t)(warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * 128u + ((((uint32_t)(lane >> 4)) ^ (lane & 7u)) << 4);
  const uint32_t bBase0 = smU + bOff;
  const uint32_t onesU = smU + O_ONES;

  uint32_t u = 0, qk = 0;
  for (int item = c; item < p.items; item += G, ++qk) {
    int q0, b, rg, h;
    decode(item, q0, b, rg, h);
    const int tiles = keyTiles(b);
    barWait(qFull, qk & 1u);

    PVAcc a0{}, a1{};
    float m0[2] = {-INFINITY, -INFINITY}, m1[2] = {-INFINITY, -INFINITY};
    float S[32];
    uint32_t P[16];

    auto issueQK = [&](int tq, int s) __attribute__((always_inline)) {
      loadBiasF32<BT>(S, bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B);
      fenceF(S); wgFence();
      const uint32_t qa = smU + O_Q + (uint32_t)tq * Q_TILE + (uint32_t)wg * KT_B;
      const uint32_t ka = smU + (uint32_t)s * STG + 2 * BIAS_B + (uint32_t)wg * KT_B;
      mmaS_SS_bf16(S, desc64(qa), desc64(ka));
      mmaS_SS_bf16(S, desc64(qa + 32u), desc64(ka + 32u));
      wgCommit();
    };
    auto issuePV = [&](int s, PVAcc& acc) __attribute__((always_inline)) {
      const uint32_t vBase = smU + (uint32_t)s * STG + 2 * BIAS_B + R * KT_B + (uint32_t)wg * KT_B;
      acc.fence();
      fenceR(P);
      wgFence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t va = vBase + (uint32_t)kk * 1024u;
        const uint64_t desc = (2ull << 62) | (32ull << 32) | ((uint64_t)((onesU - va) >> 4) << 16) | (uint64_t)((va >> 4) & 0x3fffu);
        acc.mma(P + 4 * kk, desc);
      }
      wgCommit();
    };

    int curS = (int)(u % NST);
    uint32_t curPh = (u / NST) & 1u;
    barWait(full + curS, curPh);
    issueQK(0, curS);
    wgWait0();
    fenceF(S);

#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
      const bool hasNext = (t + 1 < tiles);
      softmaxPack(S, P, a0, m0, p.scl, t == 0);
      issuePV(curS, a0);
      issueQK(1, curS);
      wgWait1();
      a0.fence();
      wgWait0();
      fenceF(S);
      if (!hasNext) {
        __syncwarp();
        if (lane == 0) barArrive(qEmpty);
      }
      softmaxPack(S, P, a1, m1, p.scl, t == 0);
      issuePV(curS, a1);
      if (hasNext) {
        int nxtS = curS + 1;
        uint32_t nxtPh = curPh;
        if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
        barWait(full + nxtS, nxtPh);
        issueQK(0, nxtS);
        wgWait1();
        a1.fence();
        __syncwarp();
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceF(S);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        a1.fence();
        __syncwarp();
        if (lane == 0) barArrive(empty + curS);
      }
    }
    u += tiles;

    const int n_idx = rg * R + wg;
    if (n_idx < N) {
      const int rowIdx = b * N + n_idx;
      auto writeTile = [&](int tq, const PVAcc& acc, const float (&m)[2]) __attribute__((always_inline)) {
        const int qOff = q0 + tq * BQ;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const float l = acc.sum(side), inv = l > 0.f ? 1.f / l : 0.f;
          const int i = qOff + warp * 16 + side * 8 + g;
          if (p.lse != nullptr && tig == 0) {
            p.lse[((size_t)rowIdx * heads + h) * n + i] = (m[side] > -INFINITY ? m[side] : 0.f) + __log2f(l);
          }
          uint32_t r[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv);
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(p.out + ((size_t)rowIdx * n + i) * (heads * D) + h * D + tig * 8) = out4;
        }
      };
      writeTile(0, a0, m0);
      writeTile(1, a1, m1);
    }
  }
}

}  // namespace cft
