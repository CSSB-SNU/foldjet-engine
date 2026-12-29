// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/flash90.cuh: the approximate exponentials of the
// pair-attention softmax (ex2h2Fma, ex2h2Fast, ex2h2Fast3, ex2h2Mid, ex2h2Quad8, useExpFma, evalExpH2; ex2h2Fold192s, ex2h2Fold279, foldB192s / foldB279).
// Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md.
//
// OPT-IN, for measurement: the build define CF_EXPF picks one form for triattn_stream_cf.cuh / triattn_short_cf.cuh (the loaders build a separate extension
// per value, FJE_TRIATTN_CF_EXPF).  CF_EXPF 0 (the default) compiles the exact branch, unchanged.  The numbers are upstream's EXP_FMA values:
//    1  ex2h2Fma on 4 of 16 pairs a step (AF3_FL90_EXPFMA=1)             2  ex2h2Fast on 4 of 16, peak shifted by 6 (AF3_FL90_EXPFMA=2, upstream's default)
//    3  ex2h2Fast3 on 4 of 16, peak shifted by 6 (AF3_FL90_EXPFMA=3)      6  ex2h2Mid on 4 of 16 (AF3_FL_S16_EF / S8_EF / D16_EF / LONG_EF = 6)
//   14  ex2h2Quad8 on 6 of 16 (AF3_FL_S16_EF / S8_EF / D16_EF default 14) 16  ex2h2Quad8 on 8 of 16 (streamRows8 default)
//   24  #192s folded exp2, 6 mantissa bits (AF3_FL_192S, shortBias200 at level 2)
//   25  #279 two-phase folded exp2 (shortBias200 at level 1)              28  #192s P6, 2 mantissa bits (AF3_P6_16 / P8_16)
// The other exponentials of a step stay ex2.approx.f16x2, as upstream.  Changed here ([fje] marks the lines):
//   - the engine's logits are not pre-scaled (bias / scale, q unscaled): the exponential's argument is x = S c + nm (one fused multiply-add, as the exact
//     branch).  For the folded forms nm = -ceil(row peak of S c), so the fold runs with upstream's b at c = 0 (0x0480 / 0x0500 / 0x0048): one more HFMA2
//     per pair than upstream's 2-instruction fold, and no |c| <= 1000 limit (upstream flags a row above it and reruns the call at level 0);
//   - fp32 P V sums everywhere (upstream pairs EF 24 / 28 with fp16 sums in the stream kernels; flash90K / shortBias200 has fp32 sums with EF 24 / 25);
//   - the fold's rescale factor is exp2f of the (integer) peak difference in fp32, as upstream's fp32-sum flash90K.
#pragma once

#ifndef CF_EXPF
#define CF_EXPF 0
#endif

namespace cfs {
constexpr int EXPF = CF_EXPF;                                               // [fje]
constexpr bool EXPF_FOLD = EXPF == 24 || EXPF == 25 || EXPF == 28;          // [fje]
constexpr bool EXPF_SHIFT6 = EXPF == 2 || EXPF == 3;                        // [fje]
static_assert(EXPF == 0 || EXPF == 1 || EXPF == 2 || EXPF == 3 || EXPF == 6 || EXPF == 14 || EXPF == 16 || EXPF_FOLD, "CF_EXPF");
// [fje] the renewal threshold above the peak of x: upstream's 8 (exact), 14 (peak shifted by 6), and c + 9.5 for the folds (flash90K fp32 sums)
constexpr float EXPF_TH = EXPF_FOLD ? 9.5f : EXPF_SHIFT6 ? 14.f : 8.f;

// FA4-style pure-FP16x2 (HFMA2+ALU) exp2(x) for offloading saturated XU pipe (MUFU.EX2.F16) onto idle HFMA2+ALU pipes.
// Domain [-inf, +15.0]: clamps <=-26 -> n=-26 -> exact +0.0 for -inf & x<=-25.
// Magic 1566.0f (0x661e, ChatGPT) has +30 built into the low mantissa bits for the two-normal-factor subnormal split
// (floor((n+30)/2), floor((n+31)/2)); first scale uses exact ALU IADD3 (p + e1 - 0x3C003C00), degree-3 Taylor on [-0.5, 0.5]:
// max 1 ULP vs MUFU.EX2.F16 across all [-inf,+8], subnormal maxAbsErr 5.54e-8 (< hw 5.95e-8).
CFS_DEVI uint32_t ex2h2Fma(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1566.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t zu = asU32(z);
  const uint32_t e1 = (zu << 9) & 0x7C007C00u;
  const uint32_t e2 = ((zu + 0x00010001u) << 9) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.05550411f), __float2half2_rn(0.24022651f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r1 = asU32(p) + e1 - 0x3C003C00u;
  return asU32(__hmul2(asH2(r1), asH2(e2)));
}
// Single-factor pure-FP16x2 exp2(x) for common-shifted stepPipe (peaks stored as max - 6.0, so d = S - peaks <= +14.0):
// drops subnormal e2+HMUL2 split via magic=1039.0 (1024+15, 0x640F), clamp -15.0 (orig -21.0 -> exact +0.0), Chebyshev deg-2
// with exact p(0)=1 (0x3C00): normal-range [-14,+14] max rel err 0.00285 (2.92 x 2^-10), tail max abs err / 64 = 2^-21 (4.77e-7).
CFS_DEVI uint32_t ex2h2Fast(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  // Fable NOAND identity: z in [1024, 1055] has constant high exponent 25 (0x6400>>10), so (z<<10) - (25<<20) == (z<<10)&0x7C007C00.
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Fable EXP_FMA = 3: single-factor form (peaks stored as max - 6, clamp -15) with fitted deg-3 polynomial in f16
// (0x2b0b, 0x33c1, 0x398c): max 0.79 ULP / 5.6e-4 rel on [-14, 14].
CFS_DEVI uint32_t ex2h2Fast3(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Fable EXP_FMA = 5: NO peak shift (peaks, threshold=8, and the 12 SFU lanes stay bit-identical to EXP_FMA=0).
// Clamp -22 (ChatGPT): masked -inf gives exact +0; magic 1046 = 1024 + 22 scales to p * 2^(n+7) (normal for n>=-20),
// then one HMUL2 by 2^-7 rounds subnormals in hardware: max 0.82 ULP on [-20, 8], exact rounding on 96.7% of f16 inputs.
CFS_DEVI uint32_t ex2h2Mid(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0.0078125f)));
}
// 8-instruction minimax degree-2 quadratic on [-0.5, 0.5] (no HMUL2, no peak shift, clamp -15 -> exact +0 on -inf,
// p(0)=1 exact, max rel err 0.24% on [-13.5, 8], zero negative/non-finite outputs on all fp16 inputs <= 8):
CFS_DEVI uint32_t ex2h2Quad8(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.2410888671875f), __float2half2_rn(0.70361328125f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
template <int EXP_FMA, int KK, int J>
CFS_DEVI constexpr bool useExpFma() {
  if constexpr (EXP_FMA == 0) return false;
  if constexpr (EXP_FMA == 6) return J == ((KK & 1) ? 2 : 1); // ChatGPT/Fable alternating off-diagonal quadrants (4/16 = 25%)
  if constexpr (EXP_FMA == 14) return (KK & 1) ? (J == 1 || J == 2) : (J == ((KK & 2) ? 2 : 1)); // 6/16 = 37.5% (3/side)
  if constexpr (EXP_FMA == 16) return J == 1 || J == 2; // 8/16 = 50% (4/side)
  return J == 3;  // 4/16 (25%) XU->FMA offload
}
template <int EXP_FMA, int KK, int J>
CFS_DEVI uint32_t evalExpH2(uint32_t d) {
  if constexpr (!useExpFma<EXP_FMA, KK, J>()) return ex2h2(d);
  else if constexpr (EXP_FMA == 1) return ex2h2Fma(d);
  else if constexpr (EXP_FMA == 3) return ex2h2Fast3(d);
  else if constexpr (EXP_FMA == 5 || EXP_FMA == 6) return ex2h2Mid(d);
  else if constexpr (EXP_FMA == 14 || EXP_FMA == 16) return ex2h2Quad8(d);
  else return ex2h2Fast(d);
}
// #192s/#230b k=4 folded exp2 (strictly behind --approx): 2 SASS instructions total (HFMA2.RELU + SHF.L.U32, zero HSUB2, zero MUFU).
// Computes 16 * 2^(S - (c + 1)) directly from raw score pair S and exact b = fma.rn.f16x2(-c, 2^-18, 1152*2^-24) (0x0480, c = ceil(max)).
// (#745/#1161 P8, compile-time literal variant): P6=true uses FP16 arithmetic rounded to 2 mantissa bits (P8: 0x0004, << 8).
template <bool P6 = false>
CFS_DEVI uint32_t ex2h2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  if constexpr (P6) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00040004u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 8;" : "=r"(q) : "r"(r));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  }
  return q;
}
// ChatGPT #279: 4-op two-phase piecewise-linear exp2 for FP32-accum flash90K / streamRows16_D16_4x2K (0.655 pp interior TV).
// Intercept 0x0500 gives b = (1280 - 64*c) * 2^-24 exact for |c| <= 1025; for d <= 9.5, r <= 1888 (0x760), p <= 0x7600, q <= 0x7800 (no carry).
// First FMA is non-FTZ; final FMA is FTZ so masked -inf (r=0, p=0, q=0x0200 subnormal) flushes both contributions to exact 0.0.
CFS_DEVI uint32_t ex2h2Fold279(uint32_t s, uint32_t b) {
  uint32_t r, p, q, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(p) : "r"(r));
  q = p + 0x02000200u;
  asm("fma.rn.ftz.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(q), "r"(0x39a839a8u), "r"(p));
  return out;
}
// [fje] upstream's b (foldB192s / foldB279 / the P6 foldB192s) at c = 0: the peak is in nm instead
constexpr uint32_t EXPF_FOLD_B = EXPF == 25 ? 0x05000500u : EXPF == 28 ? 0x00480048u : 0x04800480u;
// [fje] the exponential of one fp16 pair of logits S with the row addend nm: x = S c + nm, then the form of CF_EXPF for (kk, j)
template <int KK, int J>
CFS_DEVI uint32_t expfPair(uint32_t S, uint32_t c2, __half2 nm) {
  const uint32_t x = asU32(__hfma2(asH2(S), asH2(c2), nm));
  if constexpr (EXPF == 25) return ex2h2Fold279(x, EXPF_FOLD_B);
  else if constexpr (EXPF == 24 || EXPF == 28) return ex2h2Fold192s<EXPF == 28>(x, EXPF_FOLD_B);
  else return evalExpH2<EXPF, KK, J>(x);
}
// [fje] the new row addend from the row's peak pk of S (fp32) and the old addend o (fp32; first: none): never above the old one
CFS_DEVI float expfAddend(float pk, float c, float o, bool first) {
  if constexpr (EXPF_FOLD) {
    float m = pk * c;
    if (!first) m = fmaxf(m, -o);
    return __half2float(__float2half_rd(-ceilf(m)));           // the integer peak (exact in fp16 up to 2048; rounded down past it)
  } else {
    float n = -pk * c + (EXPF_SHIFT6 ? 6.f : 0.f);
    if (!first) n = fminf(n, o);
    return n;
  }
}
}  // namespace cfs
