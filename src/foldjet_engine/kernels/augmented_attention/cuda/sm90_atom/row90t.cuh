// row90t.cuh — helpers of the transposed row kernels (pre90t, post90t; bf16): the weights are the wgmma A operand (64 output channels),
// the atoms the B operand at N = NA, both from shared memory.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "row90.cuh"

namespace r90 {
#include "wg90t.cuh"
DEVI void wgbar(int wg) { asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory"); }
template <int N> DEVI void wg_waitn() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEVI void tma3d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int K> DEVI void fenceF(float (&a)[K]) {
#pragma unroll
  for (int i = 0; i < K; ++i) asm volatile("" : "+f"(a[i])::"memory");
}
// byte offset, in a [2 k-blocks][NA][128 B] swizzled tile in lane order (row90.cuh pcol), of memory columns 4 lane + 2 i, + 1 of row r
template <int NA> DEVI uint32_t xo(int r, int lane, int i) {
  const int L = 32 * (lane >> 3) + 8 * (2 * (lane & 1) + i) + 2 * ((lane >> 1) & 3);
  return (L >> 6) * (NA * 128) + r * 128 + ((((L & 63) >> 3) ^ (r & 7)) << 4) + (L & 7) * 2;
}
// Two words of an array the previous kernel may still be writing. A plain load of a const __restrict__ array is ld.global.nc, which ptxas
// may move ahead of griddepcontrol.wait; that is harmless only while the previous kernel does not trigger its dependents before its end.
DEVI uint2 ldg2(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
DEVI float4 up4(uint2 v) { const float2 a = up(v.x), b = up(v.y); return make_float4(a.x, a.y, b.x, b.y); }
template <int NA> DEVI uint2 ldx(const uint8_t* s, int r, int lane) {
  return make_uint2(*reinterpret_cast<const uint32_t*>(s + xo<NA>(r, lane, 0)), *reinterpret_cast<const uint32_t*>(s + xo<NA>(r, lane, 1)));
}
template <int NA> DEVI void stx(uint8_t* s, int r, int lane, uint2 v) {
  *reinterpret_cast<uint32_t*>(s + xo<NA>(r, lane, 0)) = v.x;
  *reinterpret_cast<uint32_t*>(s + xo<NA>(r, lane, 1)) = v.y;
}
// four 8 x 8 b16 matrices, stored transposed: lane l names row (l & 7) of matrix (l >> 3)
DEVI void stm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// d^T (64 channels x NA atoms, the warp's 16 channels), as bf16 pairs p[NA / 4] -> the k-block [NA][64] at dst
template <int NA> DEVI void put_t(uint32_t dst, const uint32_t (&p)[NA / 4], int warp, int lane) {
  const int mi = lane >> 3, mj = lane & 7;
#pragma unroll
  for (int j = 0; j < (NA + 8) / 16; ++j) {
    const int c0 = 2 * j;
    const int c1 = c0 + 1 < NA / 8 ? c0 + 1 : c0;          // NA % 16 == 8: the last block twice (the same bytes)
    const int atom = 8 * ((mi >> 1) ? c1 : c0) + mj, g8 = 2 * warp + (mi & 1);
    stm4t(dst + atom * 128 + ((g8 ^ (atom & 7)) << 4), p[2 * c0], p[2 * c0 + 1], p[2 * c1], p[2 * c1 + 1]);
  }
}
template <int NA> DEVI void put_f(uint32_t dst, const float (&d)[NA / 2], int warp, int lane) {
  uint32_t p[NA / 4];
#pragma unroll
  for (int i = 0; i < NA / 4; ++i) p[i] = pk(d[2 * i], d[2 * i + 1]);
  put_t<NA>(dst, p, warp, lane);
}
#if QKV_F16   // opt-in (FOLDJET_CF_ATOM_APPROX): put_f with f16 pairs, for the attention operands of lattn90_cfa.cu
template <int NA> DEVI void put_fh(uint32_t dst, const float (&d)[NA / 2], int warp, int lane) {
  uint32_t p[NA / 4];
#pragma unroll
  for (int i = 0; i < NA / 4; ++i) p[i] = pkh(d[2 * i], d[2 * i + 1]);
  put_t<NA>(dst, p, warp, lane);
}
#endif
// d (+)= A[64 rows, KB k-blocks of 64 at stride as] x tile^T
template <int NA, int KB, bool ACC> DEVI void gemm_t(float (&d)[NA / 2], uint32_t a, int as, uint32_t b) {
#pragma unroll
  for (int kb = 0; kb < KB; ++kb)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint64_t da = wdesc(a + kb * as + k * 32), db = wdesc(b + kb * NA * 128 + k * 32);
      if (!ACC && kb == 0 && k == 0) WgSS<NA, 0>::mma(d, da, db);
      else WgSS<NA, 1>::mma(d, da, db);
    }
}

template <int K> DEVI void rows_sum(float (&v)[K]) {       // over the warp, level by level (K independent chains in flight)
#pragma unroll
  for (int k = 1; k < 32; k <<= 1)
#pragma unroll
    for (int r = 0; r < K; ++r) v[r] += __shfl_xor_sync(~0u, v[r], k);
}
// mean and 1 / std of K rows (RMS: mean 0)
template <int K> DEVI void rows_stats(const float4 (&y)[K], float eps, float (&mean)[K], float (&rs)[K], bool rms) {
#pragma unroll
  for (int r = 0; r < K; ++r) mean[r] = rms ? 0.f : y[r].x + y[r].y + y[r].z + y[r].w;
  if (!rms) rows_sum(mean);
#pragma unroll
  for (int r = 0; r < K; ++r) {
    mean[r] *= 1.f / 128.f;
    const float a = y[r].x - mean[r], b = y[r].y - mean[r], c = y[r].z - mean[r], d = y[r].w - mean[r];
    rs[r] = a * a + b * b + c * c + d * d;
  }
  rows_sum(rs);
#pragma unroll
  for (int r = 0; r < K; ++r) rs[r] = rsqrtf(rs[r] * (1.f / 128.f) + eps);
}

}  // namespace r90
#ifdef PROF   // probe build only: clock at phase i of warpgroup 0 -> buf[CTA][i]
#define STAMP(buf, i) do { if ((threadIdx.x & 127) == 0 && (threadIdx.x >> 7) == PROF) reinterpret_cast<long long*>(buf)[blockIdx.x * 32 + (i)] = clock64(); } while (0)
#else
#define STAMP(buf, i) do { } while (0)
#endif
