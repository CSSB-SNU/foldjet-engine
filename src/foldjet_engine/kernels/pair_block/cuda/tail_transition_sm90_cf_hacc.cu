// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/gout90.cuh:goutTrans3F16K (with LayT3 and
// the helpers of cf_helpers.cuh).  Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per
// docs/credits-colabfold-cuda.md.
//
// PairformerBlock boundary kernel for H100 (sm_90a), d_pair 128: the ending-node TriangleAttention TAIL and the pair TRANSITION in one kernel (the
// same boundary as tail_transition_sm90.cu):
//   y   = bf16( x + (sigmoid(LN1(x) Wg^T) o O) Wo^T ),   out = bf16( y + (silu(a) o b) Ws^T ),  [a | b] = LN2(y) [Wa; Wb]^T
// Both LayerNorm affines are folded into the fp16 weights after them (zero-sum fold, packF16RingFoldK's ring order: per 64 hidden units the
// slots Wa [2 k-halves][64][64], Wb, Ws^T [128][64]; pair_block/cuda/__init__.py).
//
// OPT-IN APPROXIMATE FORMS (batch-5 measurement, agent e4): cf's fp16-ACCUMULATED arms of goutTrans3F16K, selected by
// pair_block.cuda.HACC (environment FOLDJET_ENGINE_CF_HACC, default 0 = this file is never built or launched; tail_transition_sm90_cf.cu
// is then the kernel):
//   HW = 1: cf's level-0 default (AF3_GT_HACC on, goutTrans3F16K<ParamsT, false, true, false, false>): the hidden products a, b of the
//           Transition accumulated in fp16 (chainRS64h, m64n64k16.f16), the gate, out-projection and Ws products in fp32. THREE consumer
//           warpgroups (setmaxnreg 160), a four-slot ring: cf's own schedule;
//   HW = 2: cf's level-1 arm (HACC_W2, goutTrans3F16K<ParamsT, true, true, false, ...>): in addition the gate, out-projection and Ws
//           products accumulated in fp16 (mmaRS128h), and cf's non-finite check on the stored pair (zs::nonfinite2 -> a device flag; cf
//           reruns the fold without HACC when it is set, the engine only reports it: *ovf).
//   HW = 3: HW 2 with cf's AB128 (goutTrans3F16K<ParamsT, true, true, false, true>, cf level 1's launch): Wa and Wb as ONE m64n128 fp16 chain over
//           a ring of [0.5 Wa | Wb] k-halves (pair_block/cuda/__init__.py tail_transition_folds_ab; cf packF16RingFoldAbK).
// Changed against cf: as tail_transition_sm90_cf.cu (bf16 O and pair, folded gate LayerNorm, output its own tensor, B samples behind 4-D
// maps, no edge / narrow / pre-pair branches); HW 2 is cf's HACC_W2 without AB128, HW 3 with it; no KEEP_P16 (the pair tile is
// re-read from shared memory), no GFOLD / LNTR (level 2).
#include <torch/extension.h>
#include "sm90.cuh"
#include "_pdl.cuh"
#include "cf_helpers.cuh"

namespace cfpb {
constexpr int BH = 64;
// af3/src/gout90.cuh: mmaRS64h, chainRS64h, mmaRS128h, mmaRS128h0, fenceR16, fenceR32 (bodies unchanged)
template <int OFFB, int SD>
TR90_DEVI void mmaRS64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  }
}
TR90_DEVI void chainRS64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64h<0, 0>(acc, af[0], blo, bhi);       mmaRS64h<32, 1>(acc, af[1], blo, bhi);
  mmaRS64h<64, 1>(acc, af[2], blo, bhi);      mmaRS64h<96, 1>(acc, af[3], blo, bhi);
  mmaRS64h<8192, 1>(acc, af[4], blo, bhi);    mmaRS64h<8192 + 32, 1>(acc, af[5], blo, bhi);
  mmaRS64h<8192 + 64, 1>(acc, af[6], blo, bhi); mmaRS64h<8192 + 96, 1>(acc, af[7], blo, bhi);
}
TR90_DEVI void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
TR90_DEVI void fenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int OFF>
TR90_DEVI void mmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRS128h0(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// 128-wide fp16-accumulated chain over the two 64-channel k-halves of a [128][128] K-major weight (cf's HACC_W2 gate / Wout products)
TR90_DEVI void chainRS128h(uint32_t (&acc)[32], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mmaRS128h0<0>(acc, af[0], lo, hi); mmaRS128h<32>(acc, af[1], lo, hi); mmaRS128h<64>(acc, af[2], lo, hi); mmaRS128h<96>(acc, af[3], lo, hi);
  mmaRS128h<16384>(acc, af[4], lo, hi); mmaRS128h<16384 + 32>(acc, af[5], lo, hi); mmaRS128h<16384 + 64>(acc, af[6], lo, hi); mmaRS128h<16384 + 96>(acc, af[7], lo, hi);
}
// bf16 pair: the sign bits (0x80008000) set where a stored element is Inf or NaN (af3/src/zstream.cuh:nonfinite2, bf16 arm)
TR90_DEVI uint32_t nonfinite2(uint32_t v) { return (v & 0x7f807f80u) + 0x00800080u; }
struct LayT3 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, BAR_O = WR_O + NSLOT * 16384;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K shared memory");
};
struct ParamsT {
  CUtensorMap mx;         // O bf16 [rows][C] (the ending node's frame)
  CUtensorMap mp, my;     // pair in / out bf16, 4-D (c, j, i, b) with strides (1, L C, C, L L C), box {64, 64, 1, 1}: the tile of O's rows
  CUtensorMap mw, mwg;    // Wout, folded Wg K-major f16 [C][C]
  CUtensorMap m1;         // the ring f16 [24 slots x 128 rows][64]
  int L, tilesRow, tiles, pairs;
  unsigned* ovf;          // HW >= 2: set to 1 where a stored element is not finite
};
}  // namespace cfpb

template <int HW>
__global__ void __launch_bounds__(cfpb::LayT3::NTHR, 1) tail_transition_sm90_cf_hacc(const __grid_constant__ cfpb::ParamsT p) {
  static_assert(HW >= 1 && HW <= 3, "HW");
  using namespace cfpb;
  using namespace tr90;
  using L = LayT3;
  constexpr int NHC = 8, PER = 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O; uint8_t* sWg = smem + L::WG_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    const int t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles;
    return min(t, p.tiles - 1);
  };
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 0);
  }
  __syncthreads();
  fjepdl::wait(); fjepdl::trigger();
  auto tileOf = [&](int t, int& b, int& ar, int& b0) {      // (sample, row of O, first position)
    const int row = t / p.tilesRow; b0 = (t - row * p.tilesRow) * 64; b = row / p.L; ar = row - b * p.L;
  };
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        barExpect(pFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          bool v; const int t = tileAt(it, c, v);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          int b, ar, b0; tileOf(t, b, ar, b0);
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(ar), "r"(b) : "memory");
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w % L::NSLOT); const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        barExpect(wFull + s, 16384);
        tma3(su(smem + L::WR_O) + (uint32_t)s * 16384u, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
      }
    }
    __syncwarp();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(160) : "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  barWait(wRes, 0);
  uint32_t w = 0;
  auto lnA = [&](uint32_t (&af)[8][4], const uint32_t (&x0)[16], const uint32_t (&x1)[16], float s0, float s1, float q0, float q1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
    q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
    const float m0 = s0 * (1.f / C), m1 = s1 * (1.f / C);
    const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / C, -m0 * m0), 0.f) + 1e-5f), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / C, -m1 * m1), 0.f) + 1e-5f);
    const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(zs::lo(x0[nb]), i0, n0), fmaf(zs::hi(x0[nb]), i0, n0));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(zs::lo(x1[nb]), i1, n1), fmaf(zs::hi(x1[nb]), i1, n1));
    }
  };
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const uint32_t uPw = su(smem + L::P_O + cw * L::HTILE), uXw = su(smem + L::XY_O + cw * L::HTILE);
    if (elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, L::HTILE);
      tma3(uXw, &p.mx, xFull + cw, 0, 64 * tIdx); tma3(uXw + 8192, &p.mx, xFull + cw, 64, 64 * tIdx);
    }
    barWait(pFull, it & 1);
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      lnA(af, x0, x1, s0, s1, q0, q1);
    }
    constexpr bool H2 = HW >= 2;
    float acc[H2 ? 1 : 64];
    uint32_t accH[H2 ? 32 : 1];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    if constexpr (H2) chainRS128h(accH, af, desc(su(sWg))); else chainRS128(acc, af, desc(su(sWg)));
    wgCommit();
    wgWait0();
    if constexpr (H2) fenceR32(accH); else fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      barWait(xFull + cw, it & 1);
      uint32_t xa[16], xb[16];
      ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1, t0, t1, h0, h1;
        if constexpr (H2) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
        } else {
          v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        }
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        h0 = packH(0.5f * zs::lo(xa[nb]), 0.5f * zs::hi(xa[nb])); h1 = packH(0.5f * zs::lo(xb[nb]), 0.5f * zs::hi(xb[nb]));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(af[nb >> 1][(nb & 1) * 2]) : "r"(h0), "r"(t0));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(af[nb >> 1][(nb & 1) * 2 + 1]) : "r"(h1), "r"(t1));
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    if constexpr (H2) chainRS128h(accH, af, desc(su(sWout))); else chainRS128(acc, af, desc(su(sWout)));
    wgCommit();
    wgWait0();
    if constexpr (H2) fenceR32(accH); else fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (ln == 0) barArrive(pEmpty);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1;
        if constexpr (H2) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          v0 = zs::pk(zs::lo(x0[nb]) + f0.x, zs::hi(x0[nb]) + f0.y);
          v1 = zs::pk(zs::lo(x1[nb]) + f1.x, zs::hi(x1[nb]) + f1.y);
        } else {
          v0 = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          v1 = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
        }
        x0[nb] = v0; x1[nb] = v1;
        s0 += zs::lo(v0) + zs::hi(v0); s1 += zs::lo(v1) + zs::hi(v1);
        q0 = fmaf(zs::lo(v0), zs::lo(v0), q0); q0 = fmaf(zs::hi(v0), zs::hi(v0), q0);
        q1 = fmaf(zs::lo(v1), zs::lo(v1), q1); q1 = fmaf(zs::hi(v1), zs::hi(v1), q1);
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);
      lnA(af, x0, x1, s0, s1, q0, q1);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      const uint32_t sWu = su(smem + L::WR_O);
      const int nextCw = (cw == L::NCWG - 1) ? 0 : (cw + 1);
      auto step3 = [&](int j, auto firstTag) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
        constexpr bool AB = HW == 3;
        uint32_t hf[4][4];
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
        if constexpr (AB) {
          // cf's AB128: one m64n128 fp16 chain over [0.5 Wa | Wb] (slot s1: k 0..63, slot s2: k 64..127)
          uint32_t ab[32];
          const uint64_t d1 = desc(sWu + s1 * 16384);
          const uint32_t l1 = (uint32_t)d1, h1 = (uint32_t)(d1 >> 32);
          wgFence();
          mmaRS128h0<0>(ab, af[0], l1, h1); mmaRS128h<32>(ab, af[1], l1, h1);
          mmaRS128h<64>(ab, af[2], l1, h1);  mmaRS128h<96>(ab, af[3], l1, h1);
          wgCommit();
          if constexpr (!IS_FIRST) { wgWait1(); __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          const uint64_t d2 = desc(sWu + s2 * 16384);
          const uint32_t l2 = (uint32_t)d2, h2 = (uint32_t)(d2 >> 32);
          wgFence();
          mmaRS128h<0>(ab, af[4], l2, h2);  mmaRS128h<32>(ab, af[5], l2, h2);
          mmaRS128h<64>(ab, af[6], l2, h2); mmaRS128h<96>(ab, af[7], l2, h2);
          wgCommit();
          if (cw != L::NCWG - 1 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
          wgWait1();
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s1);
          wgWait0();
          fenceR32(ab);
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s2);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              uint32_t h = ab[e2], t, shv;
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(shv) : "r"(h), "r"(t));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(shv), "r"(ab[16 + e2]));
            }
          }
        } else {
        uint32_t sh[16], bh[16];
        {
          uint32_t ah[16];
          wgFence(); chainRS64h(ah, af, desc(sWu + s1 * 16384)); wgCommit();
          if constexpr (!IS_FIRST) { wgWait1(); __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          wgFence(); chainRS64h(bh, af, desc(sWu + s2 * 16384)); wgCommit();
          if (cw != L::NCWG - 1 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
          wgWait1(); fenceR16(ah); __syncwarp(); if (lane == 0) barArrive(wEmpty + s1);
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h, t;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
          wgWait0(); fenceR16(bh);
        }
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
          }
        }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if constexpr (H2) {
            if constexpr (IS_FIRST) mmaRS128h0<0>(accH, hf[0], lo, hi); else mmaRS128h<0>(accH, hf[0], lo, hi);
            mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
          } else {
            downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
          }
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        w += 3;
      };
      step3(0, std::true_type{});
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step3(j, std::false_type{});
      wgWait0();
      if constexpr (H2) fenceR32(accH); else fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
      uint32_t bad = 0u;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (H2) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = zs::pk(zs::lo(x0[nb]) + f0.x, zs::hi(x0[nb]) + f0.y);
          x1[nb] = zs::pk(zs::lo(x1[nb]) + f1.x, zs::hi(x1[nb]) + f1.y);
          bad |= nonfinite2(x0[nb]) | nonfinite2(x1[nb]);
        } else {
          x0[nb] = zs::pk(zs::lo(x0[nb]) + acc[4 * nb],     zs::hi(x0[nb]) + acc[4 * nb + 1]);
          x1[nb] = zs::pk(zs::lo(x1[nb]) + acc[4 * nb + 2], zs::hi(x1[nb]) + acc[4 * nb + 3]);
        }
      }
      if constexpr (H2) { if (valid && (bad & 0x80008000u)) atomicExch(p.ovf, 1u); }
      stTile128(uXw, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      int b, ar, b0; tileOf(tIdx, b, ar, b0);
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                     :: "l"(&p.my), "r"(uXw + sl * 8192), "r"(64 * sl), "r"(b0), "r"(ar), "r"(b) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

// ------------------------------------------------------------------------------------------------------------ host
// x: the pair [B, L, L, 128] bf16 (the ending node's input); o: its core output [B L L, 128] bf16 in the transposed frame; fp16 weights: wo
// [128, 128], wg [128, 128] folded with the node's LayerNorm, ring [24 x 128, 64] folded with the Transition's; hw 1 or 2 (the file's head); ovf: int32 [1],
// set to 1 by hw 2 where a stored element is not finite (the caller zeroes it). Returns the new pair.
torch::Tensor tail_transition(torch::Tensor x, torch::Tensor o, torch::Tensor wo, torch::Tensor wg, torch::Tensor ring, int64_t L, int64_t hw, torch::Tensor ovf, bool pdl) {
  using namespace cfpb;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(-1) == 128, "x: contiguous bf16 [..., 128]");
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.numel() == x.numel(), "o: contiguous bf16 like x");
  TORCH_CHECK(L > 0 && L % 64 == 0 && x.numel() % (L * L * 128) == 0, "L must be a multiple of 64 and x [B, L, L, 128]");
  auto w16 = [](const torch::Tensor& t, int64_t n) { TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous() && t.numel() == n * 128, "folded fp16 weight"); };
  w16(wo, 128); w16(wg, 128); w16(ring, 24 * 64);
  TORCH_CHECK(hw >= 1 && hw <= 3, "hw 1, 2 or 3");
  TORCH_CHECK(ovf.is_cuda() && ovf.scalar_type() == at::kInt && ovf.numel() >= 1, "ovf: int32 cuda [1]");
  const int64_t R = x.numel() / 128, B = R / (L * L);
  TORCH_CHECK(R < (1ll << 31), "rows");
  const uint64_t uL = L;
  auto y = torch::empty_like(x);
  auto m3 = [&](const torch::Tensor& t, uint64_t k, uint64_t n, uint32_t bn, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {k, n, 1}, {k, n * k}, {64, bn, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  auto m4 = [&](const torch::Tensor& t, const char* what) {
    return sm90::make_map<4>(t.data_ptr(), {128, uL, uL, (uint64_t)B}, {uL * 128, 128, uL * uL * 128}, {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what,
                             CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  ParamsT p{};
  p.mx = m3(o, 128, R, 64, "o"); p.mp = m4(x, "x"); p.my = m4(y, "y"); p.mw = m3(wo, 128, 128, 128, "wo"); p.mwg = m3(wg, 128, 128, 128, "wg");
  p.m1 = m3(ring, 64, 24 * 128, 128, "ring");
  p.L = (int)L; p.tilesRow = (int)(L / 64); p.tiles = (int)(R / 64); p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
  const int grid = std::min(p.pairs, sm90::num_sms((int)x.get_device()));
  p.ovf = reinterpret_cast<unsigned*>(ovf.data_ptr<int>());
  auto go = [&](auto k) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, LayT3::SMEM));
    C10_CUDA_CHECK(fjepdl::launch(pdl, k, dim3(grid), dim3(LayT3::NTHR), LayT3::SMEM, at::cuda::getCurrentCUDAStream(), p));
  };
  if (hw == 3) go(tail_transition_sm90_cf_hacc<3>); else if (hw == 2) go(tail_transition_sm90_cf_hacc<2>); else go(tail_transition_sm90_cf_hacc<1>);
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tail_transition", &tail_transition, "sm90 PairformerBlock boundary (colabfold-cuda goutTrans3F16K, fp16-accumulated arms, opt-in): ending-node tail + Transition, bf16, d_pair 128");
}
