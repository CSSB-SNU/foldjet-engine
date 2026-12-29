// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853: the fp16-accumulating wgmma helpers of
// af3/src/gout90.cuh (mmaRS64h, chainRS64h, mmaRS128h, mmaRS128h0, fenceR16, fenceR32), goutggin90.cuh (ggChainRS128h), tout90.cuh
// (tgChainRS128h) and zstream.cuh (nonfinite2, bf16 arm).  Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt.
// Used ONLY by the opt-in HACC kernels (*_cf_hacc.cu; pair_block.cuda.HACC*), never by the default path.
#pragma once
#include "cf_helpers.cuh"
namespace cfpb {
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
// chainRS's fp16-accumulated twin: D[64 x 128] = A[64 x 128] B over k blocks at BLK * 16384 and WS + BLK * 16384 (tgChainRS128h's offsets)
template <int BLK, int WS>
TR90_DEVI void chainRSh(uint32_t (&acc)[32], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS128h0<BLK * 16384>(acc, ax[0], lo, hi);      mmaRS128h<BLK * 16384 + 32>(acc, ax[1], lo, hi);
  mmaRS128h<BLK * 16384 + 64>(acc, ax[2], lo, hi);  mmaRS128h<BLK * 16384 + 96>(acc, ax[3], lo, hi);
  mmaRS128h<WS + BLK * 16384>(acc, ax[4], lo, hi);      mmaRS128h<WS + BLK * 16384 + 32>(acc, ax[5], lo, hi);
  mmaRS128h<WS + BLK * 16384 + 64>(acc, ax[6], lo, hi); mmaRS128h<WS + BLK * 16384 + 96>(acc, ax[7], lo, hi);
}
// the bias product m64n8k16 with fp16 accumulators (cf: the bias rows ride in the fp16-accumulated K chain, m64n136k16.f16)
template <int OFF, int SD = 1>
TR90_DEVI void mmaRS8h(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %6, %8;\nmov.b64 ds, {l, %7};\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, ds, 0, 1, 1, 0;\n}\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %6, %8;\nmov.b64 ds, {l, %7};\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, ds, 1, 1, 1, 0;\n}\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI void chainRS8h(uint32_t (&ab)[2], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS8h<0, 0>(ab, ax[0], lo, hi); mmaRS8h<32>(ab, ax[1], lo, hi); mmaRS8h<64>(ab, ax[2], lo, hi); mmaRS8h<96>(ab, ax[3], lo, hi);
  mmaRS8h<1024>(ab, ax[4], lo, hi); mmaRS8h<1024 + 32>(ab, ax[5], lo, hi); mmaRS8h<1024 + 64>(ab, ax[6], lo, hi); mmaRS8h<1024 + 96>(ab, ax[7], lo, hi);
}
}  // namespace cfpb
