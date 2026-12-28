// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/trans90.cuh:tr90 (shared-memory,
// mbarrier, TMA and wgmma helpers), af3/src/zstream.cuh:zs (the bf16 stream's pack / unpack), af3/src/tout90.cuh:pfTmaps, mmaRS8, chainRS,
// chainRS8, af3/src/goutggin90.cuh:chainRS128, af3/src/gout90.cuh:ldTile128, stTile128, downFirst, chainRS64.  Beerware (Sergey Ovchinnikov); see
// licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md.
// Changed: nothing in the helpers' bodies; the f16 stream arms of zs are dropped (the pair is bf16), chainRS128 is spelled inside this namespace.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cstdint>
#include <type_traits>

#define TR90_DEVI __device__ __forceinline__
namespace tr90 {
TR90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TR90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TR90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TR90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TR90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TR90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
TR90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
TR90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
TR90_DEVI void barSync(int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(id) : "memory"); }
template <int N> TR90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
TR90_DEVI void fenceR4(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
// K-major rows of 128 bytes under the 128B swizzle, 8-row groups 1,024 B apart
TR90_DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// D[64 x 128 f32] += A[64 x 16, registers] B[16 x 128, descriptor (lo, hi) + offset]
template <int OFF>
TR90_DEVI void mmaRS(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// (opus-55-opt-h100) mmaRS's first step of a product: D = A B (scale-d 0), the accumulators need no zeroing
template <int OFF>
TR90_DEVI void mmaRS0(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// D[64 x 64 f32] += A[64 x 16, registers] B[16 x 64, descriptor (lo, hi) + offset]
template <int OFF>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
TR90_DEVI uint32_t swz(uint32_t row, uint32_t colByte) { return row * 128u + ((((colByte >> 4) ^ (row & 7u)) << 4) | (colByte & 15u)); }
TR90_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
TR90_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TR90_DEVI uint32_t packH(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
}  // namespace tr90

namespace zs {
#define ZS_X2 "bf16x2"
inline constexpr uint32_t HALF2 = 0x3F003F00u;     // (0.5, 0.5)
TR90_DEVI float lo(uint32_t v) { return __uint_as_float(v << 16); }
TR90_DEVI float hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TR90_DEVI uint32_t pk(float l, float h) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(h), "f"(l)); return r; }
}  // namespace zs

namespace cfpb {
constexpr int C = 128, KS = C / 16;
template <class... M> __device__ __forceinline__ void pfTmaps(const M*... m) {
  const void* const ms[] = { static_cast<const void*>(m)... };
#pragma unroll
  for (const void* x : ms) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory"); }
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void mmaRS8(float (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int BLK, int WS>
__device__ __forceinline__ void chainRS(float (&acc)[64], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS;
  using tr90::mmaRS0;
  mmaRS0<BLK * 16384>(acc, ax[0], lo, hi);
  mmaRS<BLK * 16384 + 32>(acc, ax[1], lo, hi);
  mmaRS<BLK * 16384 + 64>(acc, ax[2], lo, hi);
  mmaRS<BLK * 16384 + 96>(acc, ax[3], lo, hi);
  mmaRS<WS + BLK * 16384>(acc, ax[4], lo, hi);
  mmaRS<WS + BLK * 16384 + 32>(acc, ax[5], lo, hi);
  mmaRS<WS + BLK * 16384 + 64>(acc, ax[6], lo, hi);
  mmaRS<WS + BLK * 16384 + 96>(acc, ax[7], lo, hi);
}
__device__ __forceinline__ void chainRS8(float (&ab)[4], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS8<0, 0>(ab, ax[0], lo, hi);
  mmaRS8<32>(ab, ax[1], lo, hi);
  mmaRS8<64>(ab, ax[2], lo, hi);
  mmaRS8<96>(ab, ax[3], lo, hi);
  mmaRS8<1024>(ab, ax[4], lo, hi);
  mmaRS8<1024 + 32>(ab, ax[5], lo, hi);
  mmaRS8<1024 + 64>(ab, ax[6], lo, hi);
  mmaRS8<1024 + 96>(ab, ax[7], lo, hi);
}
TR90_DEVI void chainRS128(float (&acc)[64], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  tr90::mmaRS0<0>(acc, af[0], lo, hi);         tr90::mmaRS<32>(acc, af[1], lo, hi);
  tr90::mmaRS<64>(acc, af[2], lo, hi);         tr90::mmaRS<96>(acc, af[3], lo, hi);
  tr90::mmaRS<16384>(acc, af[4], lo, hi);      tr90::mmaRS<16384 + 32>(acc, af[5], lo, hi);
  tr90::mmaRS<16384 + 64>(acc, af[6], lo, hi); tr90::mmaRS<16384 + 96>(acc, af[7], lo, hi);
}
TR90_DEVI void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
using tr90::mmaRS64;
template <int OFF>
TR90_DEVI void downFirst(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFFB>
TR90_DEVI void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
TR90_DEVI void chainRS64(float (&acc)[32], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64_0<0>(acc, af[0], blo, bhi);       mmaRS64<32>(acc, af[1], blo, bhi);
  mmaRS64<64>(acc, af[2], blo, bhi);        mmaRS64<96>(acc, af[3], blo, bhi);
  mmaRS64<8192>(acc, af[4], blo, bhi);      mmaRS64<8192 + 32>(acc, af[5], blo, bhi);
  mmaRS64<8192 + 64>(acc, af[6], blo, bhi); mmaRS64<8192 + 96>(acc, af[7], blo, bhi);
}
}  // namespace cfpb
