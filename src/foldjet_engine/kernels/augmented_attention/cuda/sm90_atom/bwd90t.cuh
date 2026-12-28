// bwd90t.cuh — shared parts of the transposed backward row kernels (tr_bwd90t, post_bwd90t, pre_bwd90t; bf16):
// one persistent CTA per SM, the weights resident in shared memory, tiles of NA rows (16 or 32: 64 rows spill at 512 threads) as the
// wgmma N, 16 warps of RP = NA / 16 rows each for everything done per row.
// Written for this engine on row90t.cuh (see post90t.cu for the source of the idea).
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "row90t.cuh"

namespace r90 {
DEVI void allbar() { asm volatile("bar.sync 0, 512;" ::: "memory"); }
constexpr int FSTR = 132;                                  // row stride of a [rows][128] fp32 tile in shared memory

// Index type of the global arrays: 32 bits (rows x 768 < 2^32) cost the shared tile fewer registers, 64 bits are faster where they fit.
template <bool SH> struct Ix { typedef size_t T; };
template <> struct Ix<true> { typedef uint32_t T; };
// The rows of tile b. Per-sample modulation: rows b NA .. (the last tile is moved up to end at row M; its repeated rows give the same bytes
// again and are left out of the column sums). Shared modulation (SH: samples a multiple of four, NA = 32): 16 atoms of two samples, an atom
// a warp; tiles 2 i and 2 i + 1 are the two halves of a group of four samples and run one after the other on the same CTA, so the group sum
// of the modulation gradients stays in registers.
template <int NA, bool SH> struct Rows {
  typedef typename Ix<SH>::T I;                          // row indices
  static constexpr int RP = NA / 16;
  static_assert(!SH || RP == 2, "a shared tile is 16 atoms x 2 samples");
  I first;                                                 // memory row of this warp's row 0
  I step;                                                  // row stride inside the warp
  I mrow;                                                  // row of the modulation tables (SH: one for all rows)
  I grow;                                                  // SH: row of the group sums
  int skip;                                                // rows of this warp already done by the tile before
  int half;                                                // SH: 0, 1 the samples 0, 1 | 2, 3 of the group
  static DEVI int begin(int cta) { return SH ? 2 * cta : cta; }
  static DEVI int next(int b, int ctas) { return SH ? ((b & 1) ? b + 2 * ctas - 1 : b + 1) : b + ctas; }
  DEVI void set(int b, int wall, int M, int nmod, int natoms) {
    if (SH) {
      const int per = natoms / 16, i = b >> 1, atom = (i % per) * 16 + wall, sg = i / per;
      half = b & 1;
      first = (I)(sg * 4 + 2 * half) * natoms + atom; step = natoms; mrow = atom; grow = (I)sg * natoms + atom; skip = 0;
    } else {
      const int t0 = min(b * NA, M - NA);
      first = t0 + wall * RP; step = 1; grow = first; mrow = first % nmod; half = 0;
      skip = b * NA - (int)first;
    }
  }
  DEVI I row(int r) const { return first + r * step; }
  DEVI float w(int r) const { return SH || r >= skip ? 1.f : 0.f; }
};
// 4 columns (4 lane ..) of a bf16 row, of an array another kernel wrote
template <class I> DEVI uint2 rd4(const T* p, I row, int ld, int col, int lane) { return ldg2(p + (row * ld + col + 4 * lane)); }
template <class I> DEVI void wr4(T* p, I row, int ld, int col, int lane, float4 v) {
  *reinterpret_cast<uint2*>(p + (row * ld + col + 4 * lane)) = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
}
DEVI float4 rnd4(float4 v) { return up4(make_uint2(pk(v.x, v.y), pk(v.z, v.w))); }
DEVI float4 operator*(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
DEVI float4 operator*(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
DEVI float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
DEVI float4 operator-(float4 a, float s) { return make_float4(a.x - s, a.y - s, a.z - s, a.w - s); }
DEVI float hsum(float4 a) { return (a.x + a.y) + (a.z + a.w); }
DEVI float4 dsig(float4 s) { return make_float4(s.x * (1.f - s.x), s.y * (1.f - s.y), s.z * (1.f - s.z), s.w * (1.f - s.w)); }

// Defines the accumulators of a product, right before it, from a value that changes with the tile (any number: the first wgmma
// overwrites it).
//  * Two uninitialised arrays may be given the same PTX registers; ptxas (12.9) then drops the first product when a second one overwrites
//    them (its wgmma are missing from the SASS, and both readers see the second product).
//  * An accumulator without a definition inside the tile loop is live around the whole loop (wgmma counts as a read), and a constant is
//    moved out of the loop: both hold NA / 2 registers a product for good.
template <int K> DEVI void initF(float (&a)[K], int v) {
#pragma unroll
  for (int i = 0; i < K; ++i) asm volatile("mov.b32 %0, %1;" : "=f"(a[i]) : "r"(v));
}
// a gradient of the modulation: per sample row by row; shared: added to acc, stored after the group's second tile
// sum: the column sum the rows, or the finished group (a fourth as many terms: less rounding), are added to
template <int NA, bool SH> DEVI void put_mod(T* p, const Rows<NA, SH>& R, const float4 (&v)[NA / 16], float4& acc, int ld, int col,
                                                     int lane, float4* sum = nullptr) {
  if (SH) {
    const float4 s = v[0] + v[NA / 16 - 1];
    acc = R.half ? acc + s : s;
    if (R.half) wr4(p, R.grow, ld, col, lane, acc);
    if (sum && R.half) *sum = *sum + acc;
  } else {
#pragma unroll
    for (int r = 0; r < NA / 16; ++r) {
      if (sum) *sum = *sum + v[r] * R.w(r);
      wr4(p, R.row(r), ld, col, lane, v[r]);
    }
  }
}
// the same with the group sum in shared memory (red: [16 warps][128] fp32, the thread's own slot), for a kernel short of registers
template <int NA, bool SH> DEVI void put_mod_s(T* p, const Rows<NA, SH>& R, const float4 (&v)[NA / 16], float4* red, int ld, int col,
                                                     int lane, float4* sum = nullptr) {
  if (SH) {
    float4 s = v[0] + v[NA / 16 - 1];
    if (!R.half) { *red = s; return; }
    s = *red + s;
    wr4(p, R.grow, ld, col, lane, s);
    if (sum) *sum = *sum + s;
  } else {
#pragma unroll
    for (int r = 0; r < NA / 16; ++r) {
      if (sum) *sum = *sum + v[r] * R.w(r);
      wr4(p, R.row(r), ld, col, lane, v[r]);
    }
  }
}
// LayerNorm backward of K rows: dn -> rstd (dn - mean(dn) - n mean(dn n))
template <int K> DEVI void rows_ln_bwd(float4 (&dn)[K], const float4 (&n)[K], const float (&rs)[K]) {
  float p[2 * K];
#pragma unroll
  for (int r = 0; r < K; ++r) { p[r] = hsum(dn[r]); p[K + r] = hsum(dn[r] * n[r]); }
  rows_sum(p);
#pragma unroll
  for (int r = 0; r < K; ++r) {
    const float a = p[r] * (1.f / 128.f), q = p[K + r] * (1.f / 128.f), s = rs[r];
    const float4 d = dn[r], m = n[r];
    dn[r] = make_float4(s * (d.x - a - m.x * q), s * (d.y - a - m.y * q), s * (d.z - a - m.z * q), s * (d.w - a - m.w * q));
  }
}
template <int K> DEVI void rows_norm(float4 (&y)[K], float eps, float (&rs)[K]) {   // y -> LN(y)
  float mean[K];
  rows_stats(y, eps, mean, rs, false);
#pragma unroll
  for (int r = 0; r < K; ++r) y[r] = (y[r] - mean[r]) * rs[r];
}
// memory columns of a 64-channel half's accumulator rows g, g + 8 (lane order, row90.cuh pcol)
DEVI int mcolt(int half, int hi, int warp, int lane) {
  const int L = 16 * warp + (lane >> 2) + 8 * hi;
  return 64 * half + pcol(L >> 3, (L & 7) >> 1) + (L & 1);
}
// d^T of half ``half`` -> the fp32 tile sf [NA][FSTR] at the memory columns; ADD: on top of what is there
template <int NA, bool ADD> DEVI void put_f32(float* sf, const float (&d)[NA / 2], int half, int warp, int lane) {
  const int c0 = mcolt(half, 0, warp, lane), c1 = mcolt(half, 1, warp, lane), t = lane & 3;
#pragma unroll
  for (int i = 0; i < NA / 8; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float* p = sf + (8 * i + 2 * t + e) * FSTR;
      p[c0] = ADD ? p[c0] + d[4 * i + e] : d[4 * i + e];
      p[c1] = ADD ? p[c1] + d[4 * i + 2 + e] : d[4 * i + 2 + e];
    }
}
// the CTA's column sums: each warp's 4 columns a lane -> out[128], warps added pairwise (scratch: 16 x 128 fp32, dead shared memory)
DEVI void put_cols(float* red, float4 v, float* out, int tid) {
  reinterpret_cast<float4*>(red)[tid] = v;
  allbar();
  if (tid < 128) {
    float s[16];
#pragma unroll
    for (int w = 0; w < 16; ++w) s[w] = red[w * 128 + tid];
    // pairwise: a running sum is less accurate than the old kernels
#pragma unroll
    for (int w = 0; w < 8; ++w) s[w] += s[w + 8];
#pragma unroll
    for (int w = 0; w < 4; ++w) s[w] += s[w + 4];
    out[tid] = (s[0] + s[2]) + (s[1] + s[3]);
  }
  allbar();
}
}  // namespace r90
