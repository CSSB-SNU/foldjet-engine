// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/flash90.cuh:flash90K as shortBias200 instantiates it
// (R 4, NST 4, D 32, QQ, RB, NO_GATE, PIPE, PEAKS, EARLY_REL, EXP_FMA 0) with its layout RBLay; mmaS.  The other helpers come with triattn_stream_cf.cuh.
// Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md.
//
// Changed here ([fje] marks the lines):
//   - only this instance's branches are kept: exact exponentials, fp16 operands (no e4m3 bias / queries / output), no environment switches; whole 64-key tiles
//     only (LAST = 64), 1 - 4 of them (upstream: 4); (opt-in for measurement: the build define CF_EXPF, triattn_cf_expf.cuh: upstream's EF 24 / 25 and
//     the partial forms; the default 0 compiles the exact branch)
//   - TQ (query tiles of an item) 1 or 2: upstream's 2, and with 1 an item is 4 rows x 1 query tile;
//   - operands: q, k and v in three buffers (upstream: interleaved q | k | v | g); the bias is bias / scale and q is not pre-scaled: scale log2(e) is a
//     factor of the fused multiply-add in front of the exponential;
//   - bf16 output, a fully masked row gives zeros;
//   - a batch of pairs: the (head, query tiles) a block keeps resident is (batch element, head, query tiles); an element's dead trailing key tiles are
//     skipped (from its key mask); bias read in either orientation.
#pragma once
#include "triattn_stream_cf.cuh"

namespace cfr {
using namespace cfs;
struct ShortParams {
  CUtensorMap mq;                                       // [fje] [rows][n][H * 32] fp16, box (32, 64, 1), no swizzle
  CUtensorMap mk, mv;                                   // [fje] the same shape, box (32, 64, 1), 64B swizzle
  CUtensorMap mb;                                       // [B * H][n][n] fp16 bias / scale, box (64, 64, 1), 128B swizzle
  __nv_bfloat16* out;                                   // [rows][n][H * 32]
  const unsigned char* km;                              // [fje] bool [B][n] key mask or nullptr
  int n, heads, batch;
  float c;                                              // [fje] scale * log2(e), rounded to fp16
  uint32_t c2;                                          // [fje] c as an fp16 pair
  CUtensorMap mg;                                       // [fje] GATED: the gate g, as q: fp16 (gate_h16) or bf16
  int gate_h16;
};
template <int TQ_, bool GATED = false>
struct RBLay {
  static constexpr int R = 4, NST = 4, BT = 4, QSLOTS = 2, TQ = TQ_, RR = R / TQ;
  static constexpr int K_B = BK * D * 2, KV_ROW = 2 * K_B, STG = RR * KV_ROW, Q_B = BQ * D * 2, QSTR = GATED ? 2 * Q_B : Q_B, QGB = R * QSTR;
  static constexpr int O_ONES = NST * STG, O_QGS = O_ONES + 2048, O_BIASR = O_QGS + QSLOTS * QGB, O_BARS = O_BIASR + TQ * BT * BIAS_B;
  static constexpr int O_KT = O_BARS + (2 * NST + 2 * QSLOTS + 2) * 8, BYTES = O_KT + 16;   // [fje] + the live key count
  static constexpr int THREADS = R * 128 + 128;
  static_assert(BYTES <= 232448, "smem");
  static_assert(O_ONES < (1 << 18), "O_ONES must fit the 14-bit WGMMA leading-dimension offset");
};
// S[64 x 64, f16] += A[64 x 16 f16, registers] B[16 x 64 f16, shared, K-major]
CFS_DEVI void mmaS(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// A block keeps the bias of one (batch element, head, TQ query tiles) x all key tiles in shared memory and streams the K / V of RR rows an item past it;
// warpgroup w of the four consumers holds row w % RR, query tile w / RR; the fifth warpgroup issues the TMA loads.  BIAS_T: bias stored [key][query].
// [fje] GATED: upstream's layout with the gate behind the queries in their slot; the gate of this lane's 8 output channels stays in registers (upstream: its 2 x 4).
template <int TQ_, bool BIAS_T, bool GATED = false>
__global__ void __launch_bounds__(RBLay<TQ_, GATED>::THREADS, 1) triattn_short_cf_sm90(const __grid_constant__ ShortParams p) {
  using L = RBLay<TQ_, GATED>;
  constexpr int R = L::R, NST = L::NST, RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS, K_B = L::K_B, KV_ROW = L::KV_ROW;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  int* kt = reinterpret_cast<int*>(smem + L::O_KT);     // [fje]
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int QT = (n / BQ + TQ - 1) / TQ, RG = n / RR;
  // the block's combination and its k-th work item (row group jj0 + k JJ0)
  const int NC = p.batch * p.heads * QT, cmb0 = (int)blockIdx.x % NC, jj0 = (int)blockIdx.x / NC;
  const int JJ0 = ((int)gridDim.x - cmb0 + NC - 1) / NC;
  const int qt = cmb0 % QT, bh = cmb0 / QT, h = bh % p.heads, rowB = (bh / p.heads) * n;                // [fje] rowB: the batch element's first row
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    barInit(bBar, 1);
    *kt = p.km == nullptr ? n : 1;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x3C003C00u;
  if (p.km != nullptr) {                                // [fje] 1 + the element's last attended key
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
  const int tiles = __shfl_sync(~0u, (*kt + BK - 1) / BK, 0);
  auto itemAt = [&](uint32_t kk, int& row0) -> bool {
    const int rg = jj0 + (int)kk * JJ0;
    row0 = rowB + rg * RR;
    return rg < RG;
  };
  if (wg == R) {                          // ---- the loads
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0;
      const int q0 = qt * TQ * BQ;
      auto issueQG = [&](uint32_t kk) {
        int row0;
        if (!itemAt(kk, row0)) return;
        const int qs = (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        barExpect(qFull + qs, R * QSTR);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          tma3(qg + r * QSTR, &p.mq, qFull + qs, h * D, q0 + (r / RR) * BQ, row0 + r % RR);
          if constexpr (GATED) tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, h * D, q0 + (r / RR) * BQ, row0 + r % RR);
        }
      };
      int row0;
      if (itemAt(0, row0)) {              // the pair's bias, once
        barExpect(bBar, TQ * tiles * BIAS_B);
        for (int tq = 0; tq < TQ; ++tq)
          for (int t = 0; t < tiles; ++t)
            tma3(su(smem) + L::O_BIASR + (tq * tiles + t) * BIAS_B, &p.mb, bBar, BIAS_T ? q0 + tq * BQ : t * BK, BIAS_T ? t * BK : q0 + tq * BQ, bh);
      }
      issueQG(0);
      for (; itemAt(k, row0); ++k) {
        issueQG(k + 1);
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + s * STG;
          barExpect(full + s, STG);
#pragma unroll
          for (int r = 0; r < RR; ++r) {
            tma3(st + r * KV_ROW, &p.mk, full + s, h * D, t * BK, row0 + r);
            tma3(st + r * KV_ROW + K_B, &p.mv, full + s, h * D, t * BK, row0 + r);
          }
        }
      }
    }
    return;
  }
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const int wr = wg % RR, wq = wg / RR;                 // this warpgroup's row and query tile of the item
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));                    // [fje]
  const uint32_t bBase = su(smem) + (uint32_t)(L::O_BIASR + wq * tiles * BIAS_B) + (BIAS_T ? btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4)
                                                                                           : (uint32_t)brow * 128u + (((uint32_t)bkb ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, su(smem) + (uint32_t)(wr * KV_ROW), 0), v0Stage = k0Stage + K_B;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + L::O_ONES) - v0Stage) << 12), 0);
  constexpr uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  uint32_t u = 0, k = 0;
  bool biasIn = false;
  for (;; ++k) {
    int row0;
    if (!itemAt(k, row0)) break;
    if (!biasIn) { barWait(bBar, 0); biasIn = true; }
    const int q0 = (qt * TQ + wq) * BQ;
    // the queries out of the item's slot
    const int qsl = (int)(k & 1);
    barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
    const __half* Qs = reinterpret_cast<const __half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t { return *reinterpret_cast<const uint32_t*>(Qs + r * D + e); };   // [fje] not scaled here
    uint32_t qa[D / 16][4];
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
    }
    uint4 gv[2] = {};
    if constexpr (GATED) {
      const uint4* Gs = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
      gv[0] = Gs[ql * 4 + tig]; gv[1] = Gs[(ql + 8) * 4 + tig];
    }
    proxyFence();
    __syncwarp();   // (lane 0 gives the slot back for the whole warp - every lane's Q reads come first)
    if (lane == 0) barArrive(qEmpty + qsl);
    PVAcc acc{};
    __half2 nm = __float2half2_rn(0.f);
    auto loadQK = [&](int t, uint32_t uu, uint32_t (&S)[16]) __attribute__((always_inline)) {
      const int s = (int)(uu % NST);
      const uint32_t b0 = bBase + (uint32_t)(t * BIAS_B);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t r4[4];
        if constexpr (BIAS_T) ldsm4xT(r4, b0 + 2048u * c);   // [fje]
        else ldsm4x(r4, b0 ^ (32u * c));
        S[4 * c] = r4[0]; S[4 * c + 1] = r4[1]; S[4 * c + 2] = r4[2]; S[4 * c + 3] = r4[3];
      }
      barWait(full + s, (uu / NST) & 1u);
      fenceR(S);
      wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * ((uint32_t)STG >> 4);
      mmaS(S, qa[0], KD_HI | (uint64_t)kdLo);
      mmaS(S, qa[1], KD_HI | (uint64_t)(kdLo + 2u));
      wgCommit();
    };
    uint32_t carry[16];
    auto stepPipe = [&](int t, auto hasNext) __attribute__((always_inline)) {
      uint32_t S[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) S[i] = carry[i];
      const int s = (int)(u % NST);
      uint64_t* const relBar = empty + s;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      // [fje] nm: the addend of the exponential's argument (fp16 pair, a row each): x = S c + nm, nm = -peak c
      const __half2 TH = __float2half2_rn(EXPF_TH);                       // [fje] CF_EXPF: 8 (exact), 14 or 9.5
      if (t == 0 || __any_sync(~0u, __hgt2_mask(__hfma2(x0, asH2(p.c2), __low2half2(nm)), TH) | __hgt2_mask(__hfma2(x1, asH2(p.c2), __high2half2(nm)), TH))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, __float2half2_rn(-65504.f));
        const float2 pk = __half22float2(both);
        float n0 = -pk.x * p.c, n1 = -pk.y * p.c;
        const float2 o = __half22float2(nm);
        if constexpr (EXPF != 0) { n0 = expfAddend(pk.x, p.c, o.x, t == 0); n1 = expfAddend(pk.y, p.c, o.y, t == 0); }   // [fje] CF_EXPF
        else if (t > 0) { n0 = fminf(n0, o.x); n1 = fminf(n1, o.y); }
        const __half2 nw = __floats2half2_rn(n0, n1);
        const float2 nf = __half22float2(nw);
        if (t > 0) acc.scale(exp2f(nf.x - o.x), exp2f(nf.y - o.y));
        nm = nw;
      }
      const __half2 p0 = __low2half2(nm), p1 = __high2half2(nm);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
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
      if constexpr (decltype(hasNext)::value) {
        uint32_t next[16];
        loadQK(t + 1, u + 1, next);
        wgWait1();
        fenceR(S); acc.fence();
        if (lane == 0) barArrive(relBar);
        wgWait0();
        fenceR(next);
#pragma unroll
        for (int i = 0; i < 16; ++i) carry[i] = next[i];
      } else {
        wgWait0();
        fenceR(S); acc.fence();
        if (lane == 0) barArrive(relBar);
      }
    };
    loadQK(0, u, carry);
    wgWait0();
    fenceR(carry);
#pragma unroll 1
    for (int t = 0; t < tiles - 1; ++t, ++u) stepPipe(t, std::true_type{});
    stepPipe(tiles - 1, std::false_type{});
    ++u;
    // o / l, stored as whole 16-byte pieces
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const float l = acc.sum(side), inv = l > 0.f ? 1.f / l : 0.f;       // [fje] a fully masked row: 0, not NaN
      const int i = q0 + warp * 16 + side * 8 + g;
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
        uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        if constexpr (GATED) out4 = gated(out4, gv[side], p.gate_h16);       // [fje]
        *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + wr) * n + i) * (p.heads * D) + h * D + tig * 8) = out4;
      }
    }
  }
}
}  // namespace cfr
