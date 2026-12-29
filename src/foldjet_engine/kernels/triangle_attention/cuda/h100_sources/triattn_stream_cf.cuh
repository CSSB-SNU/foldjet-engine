// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/flash90.cuh:streamRows16_4x3K (with its
// helpers: barriers, tma3 / tma4, desc64, mmaS_SS, mmaOL, PVAcc<false>, ldsm4x, ldsm4xT, fillTailBal, tailBalItem).
// Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md.
//
// Changed here ([fje] marks the lines):
//   - only the exact 16-bit branch is kept: no approximate exponentials (EXPF 14 / 16 / 24 / 28), no e4m3 operands, no environment switches;
//     (opt-in for measurement: the build define CF_EXPF, triattn_cf_expf.cuh; the default 0 compiles the exact branch)
//     whole 64-key tiles only (LAST = 64);
//   - the P V sums are fp32 (upstream's 4x3 form has fp16 sums, V / 256 and a rerun of the call on the host after an overflow): the fp16 sums raised the
//     rms error against fp64 by 11 - 21 %, and a rerun decided on the host cannot be captured in a graph.  Nothing overflows here, so there is no rerun.
//     Three fp32 sums fit the 112 registers only with every address a compile-time constant plus a uniform value (SM_* below);
//   - operands: q, k and v in three buffers (upstream: interleaved q | k | v | g), so a stage holds K of the 4 rows, then V of the 4 rows; the
//     bias is bias / scale and q is not pre-scaled: scale log2(e) is a factor of the fused multiply-add in front of the exponential;
//   - bf16 output, a fully masked row gives zeros;
//   - a batch of pairs (bias and live key tiles per batch element); the dead trailing key tiles of each element are skipped (from its key mask).
// Item decode without integer division (colabfold-cuda @ 560f103a72d552ab5fd9cfd0aa9da2a266d7ce83, #1213, DANIAL + ChatGPT: host-precomputed reciprocals,
// floor(x / d) = umulhi(x + 1, floor((2^32 - 1) / d)), exact while (x + 1) d <= 2^32, which fillItemDiv checks; the rotation mode from the host too).  [fje] on
// this file's own item order (row group, head, query tiles; WIDE: head groups) and its own tail map; the items are the same: bit-identical.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace cfs {
constexpr int BQ = 64, BK = 64, D = 32, NST = 3;
constexpr int BIAS_B = BQ * BK * 2;                     // a bias tile, 8 KB
constexpr int KT_B = BK * D * 2;                        // [fje] a K (or V) tile of one row, 4 KB
constexpr int STG = 3 * BIAS_B + 8 * KT_B;              // a stage: 3 bias tiles, K of 4 rows, V of 4 rows
constexpr int Q_TILE = 4 * BQ * D * 2;                  // a query tile of 4 rows
constexpr int O_ONES = NST * STG, O_Q = O_ONES + 2048, O_BARS = O_Q + 3 * Q_TILE;
constexpr int KM_MAXB = 64;                             // [fje] batch elements whose live key tiles are counted from the key mask
constexpr int O_KT = O_BARS + 64, SMEM = O_KT + KM_MAXB * 4;
static_assert(SMEM <= 232448, "smem");

struct Params {
  CUtensorMap mq, mk, mv;                               // [fje] [rows][n][H * 32] fp16, box (32, 64, 4), 64B swizzle
  CUtensorMap mb;                                       // [B * H][n][n] fp16 bias / scale, box (64, 64, 1), 128B swizzle
  __nv_bfloat16* out;                                   // [rows][n][H * 32]
  const unsigned char* km;                              // [fje] bool [B][n] key mask or nullptr
  int n, heads, rows, items;
  float c;                                              // [fje] scale * log2(e), rounded to fp16
  uint32_t c2;                                          // [fje] c as an fp16 pair
  int tailP, tailE, tailHA, tailHB, tailTotS;
  CUtensorMap mg;                                       // [fje] WIDE: the gate g, [rows][n][H * 32] fp16 (gate_h16) or bf16, box (32, 64, 4), no swizzle
  int has_gate, gate_h16, hg;                           // [fje] WIDE: out = sigmoid(g) o; heads a group (see itemAt), a divisor of heads
  // (#1213) the item decode's reciprocals floor((2^32 - 1) / d) of G, qtp, nTrip, nPair, heads, hg, n / 4, heads / hg; the rotation mode; tailP G / qtp
  uint32_t invG, invQ, invF, invS, invH, invHg, invRgB, invSets;
  int rotMode, tailG0;
};

inline void fillTailBal(Params& p, int sms, int w, int qtp, int nFull) {
  p.tailP = 0x7fffffff;
  const int nShort = qtp - nFull;
  const int G = std::min(p.items, sms);
  if (nFull <= 0 || nShort <= 0 || G <= 1 || p.items <= G || (p.items % qtp) != 0) return;
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const bool rot0Ok = (gcdInt(G, qtp) == 1);
  const bool rot1Ok = (!rot0Ok && gcdInt(G + 1, qtp) == 1 && (G % qtp) == 0);
  if (!rot0Ok && !rot1Ok) return;
  const int T = p.items, K = T / G, E = T % G;
  if (E == 0) return;
  const int Q = (T / qtp) * (w * qtp + nFull);
  const int W = Q / G, R = Q % G;
  const int Hmin = W - w * (K + 1) + (R >= E ? 1 : 0);
  const int Smin = (w + 1) * K - W - (R > E ? 1 : 0);
  if (Hmin < 0 || Smin < 0) return;
  const int cycles = std::min(Hmin / nFull, Smin / nShort);
  const int P = qtp * cycles;
  const int J = K - P;
  const int U = W - (w * qtp + nFull) * cycles;
  const int HA = (U - w * (J + 1)) * E + std::min(E, R);
  const int HB = (U - w * J) * (G - E) + std::max(0, R - E);
  const int totS = T - P * G - HA - HB;
  if (HA < 0 || HB < 0 || totS < 0) return;
  // Check that old schedule actually exceeds optimal max Q-tiles (W + (R > 0)) before activating
  const int optQ = W + (R > 0 ? 1 : 0);
  const int k0 = (K / qtp) * qtp;
  const int baseQ = (k0 / qtp) * (w * qtp + nFull);
  int oldMax = 0;
  for (int c = 0; c < G; ++c) {
    int qSum = baseQ;
    for (int k = k0; k <= K; ++k) {
      const int b = rot0Ok ? c : ((c + k) % G);
      const int it = b + k * G;
      if (it >= T) break;
      qSum += ((it % qtp) < nFull) ? (w + 1) : w;
    }
    if (qSum > oldMax) oldMax = qSum;
  }
  if (oldMax <= optQ) return;
  p.tailP = P; p.tailE = E; p.tailHA = HA; p.tailHB = HB; p.tailTotS = totS;
}
// (#1213) after fillTailBal and with p.hg set: the reciprocals of itemAt's divisors and the rotation mode (the kernel's former in-kernel gcd).  false when a
// quotient's domain leaves (x + 1) d <= 2^32 (never at the shapes the route serves; the caller refuses the call then).
inline bool fillItemDiv(Params& p, int sms, int qtp, int nTrip, int nPair) {
  const int G = std::min(p.items, sms);
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  p.rotMode = (nPair == 0 || gcdInt(G, qtp) == 1) ? 0 : (gcdInt(G + 1, qtp) == 1) ? 1 : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto inv = [](int d) { return d > 0 ? 0xffffffffu / (uint32_t)d : 0u; };
  const int rgB = p.n / 4, sets = p.heads / p.hg;
  p.invG = inv(G); p.invQ = inv(qtp); p.invF = inv(nTrip); p.invS = inv(nPair); p.invH = inv(p.heads);
  p.invHg = inv(p.hg); p.invRgB = inv(rgB); p.invSets = inv(sets);
  p.tailG0 = p.tailP < 0x7fffffff ? (p.tailP / qtp) * G : 0;   // tailP is a multiple of qtp (fillTailBal: qtp x cycles)
  auto fits = [](uint64_t maxX, int d) { return d <= 0 || (maxX + 1) * (uint64_t)d <= (1ull << 32); };
  const uint64_t items = (uint64_t)p.items, grp = items / (uint64_t)qtp + 1;
  return fits((uint64_t)G + 5ull * (items / (uint64_t)std::max(G, 1) + 2ull), G) && fits(items, qtp) && fits(items, nTrip) && fits(items, nPair) &&
         fits(grp, p.heads) && fits(grp, p.hg) && fits(grp / (uint64_t)p.hg + 1, rgB) && fits(grp / ((uint64_t)p.hg * rgB) + 1, sets);
}

#define CFS_DEVI __device__ __forceinline__
CFS_DEVI int tailBalItem(const Params& p, int k, int c, int G, int qtp, int nFull) {
  const int j = k - p.tailP, x = j * G + c;
  const int u = j * p.tailE + min(c, p.tailE), v = x - u;
  const int D_ = min(u, p.tailHA) + min(v, p.tailHB);
  const int nShort = qtp - nFull;
  if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB))
    return p.tailP * G + D_ + nShort * (D_ / nFull);
  const int rr = D_ + p.tailTotS - 1 - x;
  return p.tailP * G + nFull + rr + nFull * (rr / nShort);
}
CFS_DEVI uint32_t udiv(uint32_t x, uint32_t inv) { return __umulhi(x + 1u, inv); }   // (#1213) floor(x / d), inv = floor((2^32 - 1) / d)
CFS_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CFS_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
CFS_DEVI __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
CFS_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
CFS_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
CFS_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
CFS_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
CFS_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CFS_DEVI void tma3B(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {   // the bias plane kept in L2 while K / V stream
  asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
               " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CFS_DEVI void proxyFence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
CFS_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
CFS_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
CFS_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
CFS_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> CFS_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> CFS_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// shared-memory operand descriptor: K-major rows of 64 bytes as TMA's 64B swizzle lays them (8-row groups 512 B apart)
CFS_DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
// S[64 x 64, f16] += A[64 x 16 f16, shared] B[16 x 64 f16, shared, K-major]
CFS_DEVI void mmaS_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "l"(a), "l"(b));
}
// P [V | 1] accumulates D value columns and 8 copies of the row sum in one WGMMA
CFS_DEVI void mmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
CFS_DEVI void ldsm4xT(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
CFS_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
CFS_DEVI uint32_t ex2h2(uint32_t x) { uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
}  // namespace cfs
#include "triattn_cf_expf.cuh"   // [fje] CF_EXPF (opt-in approximate exponentials; 0: none)
namespace cfs {
struct PVAcc {
  float o[16] = {}, l[4] = {};
  CFS_DEVI void fence() { fenceF(o); fenceF(l); }
  CFS_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
    l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
  }
  CFS_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL(l, o, a, b); }
  CFS_DEVI float sum(int side) const { return side ? l[2] : l[0]; }
  CFS_DEVI uint32_t packOut(int et, int side, float iv) const {
    const int pos = 4 * et + 2 * side;
    const __nv_bfloat162 r = __floats2bfloat162_rn(o[pos] * iv, o[pos + 1] * iv);   // [fje] bf16
    return *reinterpret_cast<const uint32_t*>(&r);
  }
};
// [fje] u = sigmoid(g) o on the bf16-rounded o of 8 channels, the roundings of the engine's fp16 core (triattn_h16_sm90.cu)
CFS_DEVI uint4 gated(uint4 o4, uint4 g4, int gate_h16) {
  const uint32_t ow[4] = {o4.x, o4.y, o4.z, o4.w}, gw[4] = {g4.x, g4.y, g4.z, g4.w};
  uint32_t uw[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gg = gate_h16 ? __half22float2(asH2(gw[i])) : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[i]));
    const float2 oo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[i]));
    const __nv_bfloat162 r = __floats2bfloat162_rn(oo.x / (1.f + __expf(-gg.x)), oo.y / (1.f + __expf(-gg.y)));
    uw[i] = *reinterpret_cast<const uint32_t*>(&r);
  }
  return make_uint4(uw[0], uw[1], uw[2], uw[3]);
}
// One item: 4 pair rows x 3 (or 2) query tiles of one head; warpgroup w of the four consumers holds row w for every query tile, the fifth warpgroup
// issues the TMA loads.  BT: the bias plane is stored [key][query].  A row's peak is renewed (and its sums rescaled) when a logit exceeds it by 8.
// [fje] WIDE: many heads and / or a gate.  Items go through the row groups of hg heads before the next hg heads (their bias stays in L2).  The gate of an item
// is one more ring stage behind its key tiles, so it arrives under the last P V; the epilogue applies it.
template <bool BT, bool WIDE = false>
__global__ void __launch_bounds__(640, 1) triattn_stream_cf_sm90(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  int* kts = reinterpret_cast<int*>(smem + O_KT);
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, qt1 = n / BQ;
  const int nPair = (3 - qt1 % 3) % 3;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  const int G = (int)gridDim.x;
  // (#1213) no integer division: the reciprocals and the rotation mode come from the host (fillItemDiv); the same items as the division form
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    uint32_t grp;                                    // item / qtp
    int qi;                                          // item % qtp
    if (k < p.tailP) {
      const int rm = p.rotMode;
      const uint32_t t = (uint32_t)(c + k * rm);
      const int b = (rm == 0) ? c : (int)(t - udiv(t, p.invG) * (uint32_t)G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = udiv((uint32_t)item, p.invQ);
      qi = item - (int)grp * qtp;
    } else {                                         // tailBalItem, with its quotient by nFull / nShort kept as the query-tile group
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + min(c, p.tailE), v = x - u;
      const int D_ = min(u, p.tailHA) + min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = udiv((uint32_t)D_, p.invF);
        grp = (uint32_t)p.tailG0 + loc;
        qi = D_ - (int)loc * nTrip;
      } else {
        const int rr = D_ + p.tailTotS - 1 - x;
        const uint32_t loc = udiv((uint32_t)rr, p.invS);
        grp = (uint32_t)p.tailG0 + loc;
        qi = nTrip + rr - (int)loc * nPair;
      }
    }
    if constexpr (WIDE) {                            // [fje]
      const int rgB = n / 4, sets = heads / p.hg;
      const uint32_t t1 = udiv(grp, p.invHg), t2 = udiv(t1, p.invRgB), t3 = udiv(t2, p.invSets);
      const int hl = (int)(grp - t1 * (uint32_t)p.hg), rg = (int)(t1 - t2 * (uint32_t)rgB);
      h = (int)(t2 - t3 * (uint32_t)sets) * p.hg + hl; row0 = ((int)t3 * rgB + rg) * 4;
    } else {
      const uint32_t rg = (heads == 4) ? (grp >> 2) : udiv(grp, p.invH);
      h = (int)(grp - rg * (uint32_t)heads); row0 = (int)rg * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;   // [fje] ones (V is not scaled)
  if (p.km != nullptr) {   // [fje] the live 64-key tiles of each batch element (1 + the last attended key)
    if (tid < KM_MAXB) kts[tid] = 0;
    __syncthreads();
    const int chunks = p.rows / 16;                  // rows = B n
    for (int c = tid; c < chunks; c += 640) {
      const uint4 v = *(reinterpret_cast<const uint4*>(p.km) + c);
      const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
      int last = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) if (w4[i] != 0u) last = (c * 16) % n + 4 * i + (31 - __clz(w4[i])) / 8 + 1;
      if (last > 0) atomicMax(&kts[(c * 16) / n], last);
    }
  }
  proxyFence();
  __syncthreads();
  auto tilesOf = [&](int row0) -> int {              // [fje]
    const int t = p.km == nullptr ? qt1 : min(qt1, (kts[row0 / n] + BK - 1) / BK);
    return t < 2 ? 2 : t;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      auto issue = [&](int t, int q0, int row0, int h, bool isPair) {
        const int s = (int)(u % NST);
        if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); proxyFence(); }
        const uint32_t st = su(smem) + (uint32_t)s * STG;
        barExpect(full + s, isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
        const int bh = (row0 / n) * heads + h;       // [fje] the batch element's planes
        tma3B(st, &p.mb, full + s, BT ? q0 : t * BK, BT ? t * BK : q0, bh);
        tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ) : t * BK, BT ? t * BK : (q0 + BQ), bh);
        if (!isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : t * BK, BT ? t * BK : (q0 + 2 * BQ), bh);
        tma3(st + 3 * BIAS_B, &p.mk, full + s, h * D, t * BK, row0);            // [fje] K of the 4 rows, V of the 4 rows
        tma3(st + 3 * BIAS_B + 4 * KT_B, &p.mv, full + s, h * D, t * BK, row0);
        ++u;
      };
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        barExpect(qFull, isPair ? (2u * Q_TILE) : (3u * Q_TILE));
        tma3(qDst, &p.mq, qFull, h * D, q0, row0);
        tma3(qDst + Q_TILE, &p.mq, qFull, h * D, q0 + BQ, row0);
        if (!isPair) tma3(qDst + 2 * Q_TILE, &p.mq, qFull, h * D, q0 + 2 * BQ, row0);
        const int tiles = tilesOf(row0);
#pragma unroll 1
        for (int t = kvPre; t < tiles; ++t) issue(t, q0, row0, h, isPair);
        if constexpr (WIDE) if (p.has_gate) {          // [fje] the gate stage: the item's query tiles x 4 rows
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); proxyFence(); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, isPair ? (2u * Q_TILE) : (3u * Q_TILE));
          tma3(st, &p.mg, full + s, h * D, q0, row0);
          tma3(st + Q_TILE, &p.mg, full + s, h * D, q0 + BQ, row0);
          if (!isPair) tma3(st + 2 * Q_TILE, &p.mg, full + s, h * D, q0 + 2 * BQ, row0);
          ++u;
        }
        kvPre = 0;
        // KV-first: the next item's first stage, into its ordinary slot, before the wait for the query slot
        int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
        if (itemAt(k + 1, q0n, row0n, hn, pairN)) { issue(0, q0n, row0n, hn, pairN); kvPre = 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  // [fje] descriptors and addresses: compile-time constants + the base, stage and row (uniform values), so that none stays in a register
  const uint32_t smU = __shfl_sync(~0u, su(smem), 0);
  constexpr uint32_t SM_K = 3 * BIAS_B, SM_V = SM_K + 4 * KT_B;
  constexpr uint32_t KD0 = (SM_K >> 4) | (1u << 16), QD0 = ((uint32_t)O_Q >> 4) | (1u << 16);         // low words of desc64
  constexpr uint32_t VD0 = (SM_V >> 4) + (((uint32_t)O_ONES - SM_V) << 12);
  constexpr uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12), startStepR = ((uint32_t)KT_B >> 4) - ((uint32_t)KT_B << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const int brow = ((tid >> 5) & 3) * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * ((tid >> 5) & 3) + ((lane >> 3) & 1));
  const uint32_t bBase0 = su(smem) + (BT ? btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4)
                             : (uint32_t)brow * 128u + (((uint32_t)bkb ^ ((uint32_t)brow & 7u)) << 4));
  const int wgU = __shfl_sync(~0u, wg, 0);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    const int tiles = __shfl_sync(~0u, tilesOf(row0), 0);   // (uniform: the ring position u follows from it)
    // [fje] the item's coordinates are computed again after the loop instead of being kept in registers
    auto again = [&](int& q0, int& row0, int& h) __attribute__((always_inline)) {
      int kk = k; bool pr;
      asm volatile("" : "+r"(kk));
      itemAt(kk, q0, row0, h, pr);
    };
    auto loadGates = [&](auto& gv) __attribute__((always_inline)) {      // [fje] WIDE: this lane's 8 channels of the item's query tiles, out of the gate stage
      if (!p.has_gate) return;
      const uint32_t ug = u + (uint32_t)tiles;
      const int s = (int)(ug % NST), g = ((tid >> 5) & 3) * 16 + (lane >> 2);
      barWait(full + s, (ug / NST) & 1u);
#pragma unroll
      for (int i = 0; i < (int)(sizeof(gv) / sizeof(gv[0])); ++i)
        gv[i] = *reinterpret_cast<const uint4*>(smem + s * STG + (i >> 1) * Q_TILE + wg * KT_B + (g + 8 * (i & 1)) * (D * 2) + (lane & 3) * 16);
      __syncwarp();
      if (lane == 0) barArrive(empty + s);
    };
    auto writeOutRow = [&](int q0, int row0, int h, int tq, const PVAcc& acc, const uint4* gv) __attribute__((always_inline)) {
      const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
      const int rowIdx = row0 + wg, qOff = q0 + tq * BQ;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float l = acc.sum(side), inv = l > 0.f ? 1.f / l : 0.f;       // [fje] a fully masked row: 0, not NaN
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        if constexpr (WIDE) { if (p.has_gate) out4 = gated(out4, gv[side], p.gate_h16); }       // [fje]
        *reinterpret_cast<uint4*>(p.out + ((size_t)rowIdx * n + i) * (heads * D) + h * D + tig * 8) = out4;
      }
    };
    auto loadB = [&](int tq, int s, uint32_t (&S)[16]) __attribute__((always_inline)) {
      const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t a, r4[4];
        if constexpr (BT) { a = b0 + 2048u * c; ldsm4xT(r4, a); }
        else { a = b0 ^ (32u * c); ldsm4x(r4, a); }
        S[4 * c] = r4[0]; S[4 * c + 1] = r4[1]; S[4 * c + 2] = r4[2]; S[4 * c + 3] = r4[3];
      }
    };
    auto issueQK = [&](int tq, int s, uint32_t (&S)[16]) __attribute__((always_inline)) {
      fenceR(S); wgFence();
      const uint32_t kdLo = KD0 + (smU >> 4) + (uint32_t)s * (STG >> 4) + (uint32_t)wgU * (KT_B >> 4);
      const uint32_t qaLo = QD0 + (smU >> 4) + (uint32_t)tq * (Q_TILE >> 4) + (uint32_t)wgU * (KT_B >> 4);
      mmaS_SS(S, KD_HI | (uint64_t)qaLo, KD_HI | (uint64_t)kdLo);
      mmaS_SS(S, KD_HI | (uint64_t)(qaLo + 2u), KD_HI | (uint64_t)(kdLo + 2u));
      wgCommit();
    };
    // nm: the addend of the exponential's argument (fp16 pair, a row each): x = S c + nm, nm = -peak c
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc& acc, __half2& nm, auto firstTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      const __half2 TH = __float2half2_rn(EXPF_TH);                       // [fje] CF_EXPF: 8 (exact), 14 or 9.5
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(__hfma2(x0, asH2(p.c2), __low2half2(nm)), TH) | __hgt2_mask(__hfma2(x1, asH2(p.c2), __high2half2(nm)), TH))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, __float2half2_rn(-65504.f));
        const float2 pk = __half22float2(both);
        // [fje] the new addend, never above the old one (a row's peak only grows)
        float n0 = -pk.x * p.c, n1 = -pk.y * p.c;
        if constexpr (EXPF != 0) {                                      // [fje] CF_EXPF
          const float2 o = __half22float2(nm);
          n0 = expfAddend(pk.x, p.c, o.x, IS_FIRST); n1 = expfAddend(pk.y, p.c, o.y, IS_FIRST);
        } else if constexpr (!IS_FIRST) { const float2 o = __half22float2(nm); n0 = fminf(n0, o.x); n1 = fminf(n1, o.y); }
        const __half2 nw = __floats2half2_rn(n0, n1);
        const float2 nf = __half22float2(nw);
        if constexpr (!IS_FIRST) { const float2 o = __half22float2(nm); acc.scale(exp2f(nf.x - o.x), exp2f(nf.y - o.y)); }
        nm = nw;
      }
      const __half2 p0 = __low2half2(nm), p1 = __high2half2(nm);
      const uint32_t start = VD0 + (smU >> 4) + (uint32_t)s * startStepS + (uint32_t)wgU * startStepR;
      acc.fence();
      if constexpr (EXPF != 0) {                                        // [fje] CF_EXPF: upstream's per-(kk, j) forms
        auto doKk = [&](auto kkTag) __attribute__((always_inline)) {
          constexpr int kk = decltype(kkTag)::value;
          S[4 * kk + 0] = expfPair<kk, 0>(S[4 * kk + 0], p.c2, p0);
          S[4 * kk + 2] = expfPair<kk, 2>(S[4 * kk + 2], p.c2, p0);
          S[4 * kk + 1] = expfPair<kk, 1>(S[4 * kk + 1], p.c2, p1);
          S[4 * kk + 3] = expfPair<kk, 3>(S[4 * kk + 3], p.c2, p1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          acc.mma(S + 4 * kk, (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16))));
        };
        doKk(std::integral_constant<int, 0>{}); doKk(std::integral_constant<int, 1>{});
        doKk(std::integral_constant<int, 2>{}); doKk(std::integral_constant<int, 3>{});
      } else {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        S[4 * kk + 0] = ex2h2(asU32(__hfma2(asH2(S[4 * kk + 0]), asH2(p.c2), p0)));
        S[4 * kk + 2] = ex2h2(asU32(__hfma2(asH2(S[4 * kk + 2]), asH2(p.c2), p0)));
        S[4 * kk + 1] = ex2h2(asU32(__hfma2(asH2(S[4 * kk + 1]), asH2(p.c2), p1)));
        S[4 * kk + 3] = ex2h2(asU32(__hfma2(asH2(S[4 * kk + 3]), asH2(p.c2), p1)));
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        acc.mma(S + 4 * kk, (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16))));
      }
      }
      wgCommit();
    };
    constexpr std::true_type YES{};
    constexpr std::false_type NO{};
    int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
    auto next = [&](int& s, uint32_t& ph) __attribute__((always_inline)) { if (++s == NST) { s = 0; ph ^= 1u; } };
    PVAcc a0{}, a1{};
    __half2 nm0 = __float2half2_rn(0.f), nm1 = nm0;
    uint32_t carry[16], nxt[16];
    if (isPair) {
      barWait(full + curS, curPh);
      loadB(0, curS, carry); issueQK(0, curS, carry);
      wgWait0(); fenceR(carry);
      auto step = [&](auto firstTag, auto hasNext) __attribute__((always_inline)) {
        softmaxPV(curS, carry, a0, nm0, firstTag);
        loadB(1, curS, nxt); issueQK(1, curS, nxt);
        wgWait0(); fenceR(carry); fenceR(nxt); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, nxt, a1, nm1, firstTag);
        if constexpr (decltype(hasNext)::value) {
          int s = curS; uint32_t ph = curPh; next(s, ph);
          barWait(full + s, ph);
          loadB(0, s, carry); issueQK(0, s, carry);
          wgWait1(); fenceR(nxt); a1.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = s; curPh = ph;
        } else {
          wgWait0(); fenceR(nxt); a1.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      step(YES, YES);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) step(NO, YES);
      step(NO, NO);
      int qo, ro, ho; again(qo, ro, ho);
      uint4 gv[4] = {};
      if constexpr (WIDE) loadGates(gv);
      writeOutRow(qo, ro, ho, 0, a0, gv); writeOutRow(qo, ro, ho, 1, a1, gv + 2);
    } else {
      PVAcc a2{};
      __half2 nm2 = nm0;
      barWait(full + curS, curPh);
      loadB(0, curS, carry); issueQK(0, curS, carry);
      wgWait0(); fenceR(carry);
      auto step = [&](auto firstTag, auto hasNext) __attribute__((always_inline)) {
        softmaxPV(curS, carry, a0, nm0, firstTag);
        loadB(1, curS, nxt); issueQK(1, curS, nxt);
        wgWait0(); fenceR(carry); fenceR(nxt); a0.fence();
        softmaxPV(curS, nxt, a1, nm1, firstTag);
        loadB(2, curS, carry); issueQK(2, curS, carry);
        wgWait0(); fenceR(nxt); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, nm2, firstTag);
        if constexpr (decltype(hasNext)::value) {
          int s = curS; uint32_t ph = curPh; next(s, ph);
          barWait(full + s, ph);
          loadB(0, s, nxt); issueQK(0, s, nxt);
          wgWait1(); fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(nxt);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = nxt[i];
          curS = s; curPh = ph;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      step(YES, YES);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) step(NO, YES);
      step(NO, NO);
      int qo, ro, ho; again(qo, ro, ho);
      uint4 gv[6] = {};
      if constexpr (WIDE) loadGates(gv);
      writeOutRow(qo, ro, ho, 0, a0, gv); writeOutRow(qo, ro, ho, 1, a1, gv + 2); writeOutRow(qo, ro, ho, 2, a2, gv + 4);
    }
    u += WIDE ? tiles + p.has_gate : tiles;
  }
}
}  // namespace cfs
