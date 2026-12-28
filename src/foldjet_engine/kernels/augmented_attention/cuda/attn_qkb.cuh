// attn_qkb.cuh -- the QK-norm backward as the epilogue of the bf16 backward cores (attn_dqb / attn_dq / attn_dkv, token DiT training).
//
// Without it the cores write dQ / dK / dV as fp32 [M, D] rows and qknorm_bwd_k (token_dit_train_rows.cu) reads them back, applies the
// RMS-norm backward per head and writes the bf16 columns 0 .. 3D of dqkvg: 12 M D bytes written and read again only to change hands.
// A consumer thread already holds the final fp32 values, and the four threads of a lane quad hold one row's whole head, so
// everything that kernel does per (row, head) fits here:
//     xh = x rr,  dxh = dn w,  m = mean_head(dxh xh),  dx = rr (dxh - xh m)   (x: the raw bf16 projection in qkvg, rr: the saved 1 / rms)
// in the same fp32 arithmetic, rounded once to bf16 on the store. Only the order of the head sum and of the column sums differs.
// Column sums (d bias of to_query, d weight of norm_query / norm_key) leave as partial rows of `prpb` token rows, one per block of the
// other row kernels (allp [M / prpb, 7 D]: column block 4 = dbq, 5 = dwq, 6 = dwk). Which of the rows of a 16-row group a partial row
// holds does not matter (the partial rows are only ever summed), so a caller may give the lane quads any row order `rq` inside the group.
//
//   -DQKB=1   q / k as they are (no QK-norm), -DQKB=2   the per-head RMS norm with weights; QKB=0 (default): nothing changes
#pragma once
#ifndef QKB
#define QKB 0
#endif

// Defines the accumulators of a product right before it, from a value that changes with the tile (the first wgmma overwrites them): ptxas 12.9
// can give two undefined arrays the same registers and drop a product, and an undefined one stays live around the whole loop (see initF,
// sm90_atom/bwd90t.cuh).
template <int K>
__device__ __forceinline__ void def_acc(float (&a)[K], int v) {
#pragma unroll
  for (int i = 0; i < K; ++i) asm volatile("mov.b32 %0, %1;" : "=f"(a[i]) : "r"(v));
}

#if QKB
#include <cuda_bf16.h>
struct QkbArgs {
  const __nv_bfloat16* qkvg;   // [M, 4 D]
  const float* rqk;            // [M, 2 H]
  const float* w[2];           // norm_query / norm_key weights [head width]
  __nv_bfloat16* dqkvg;        // [M, 4 D]
  float* part;                 // allp [M / prpb, 7 D]
  int prpb;                    // 2, 4, 8 or 16 token rows per partial row
};
#define QKB_PARAM , const __grid_constant__ QkbArgs qkb

__device__ __forceinline__ float qkb_quad(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// A thread's own elements of the raw q (t = 0) / k (t = 1) projection and the two rows' 1 / rms. rq: the quad's row (0 .. 7) in its warp's 16.
template <int DH_>
struct QkbRows { uint32_t x[2][DH_ / 8]; float rr[2]; };
template <int DH_, int D_>
__device__ __forceinline__ void qkb_load_rr(float (&rr)[2], int t, size_t tile0, int head, int warp, int rq, const QkbArgs& q) {
  if (QKB != 2) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) rr[h] = q.rqk[(tile0 + warp * 16 + rq + 8 * h) * 2 * (D_ / DH_) + t * (D_ / DH_) + head];
}
template <int DH_, int D_>
__device__ __forceinline__ void qkb_load_x(QkbRows<DH_>& o, int t, size_t tile0, int head, int warp, int lane, int rq, const QkbArgs& q) {
  if (QKB != 2) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* p = q.qkvg + (tile0 + warp * 16 + rq + 8 * h) * 4 * D_ + t * D_ + head * DH_ + 2 * (lane & 3);
#pragma unroll
    for (int j = 0; j < DH_ / 8; ++j) o.x[h][j] = *reinterpret_cast<const uint32_t*>(p + j * 8);
  }
}
template <int DH_, int D_>
__device__ __forceinline__ void qkb_load(QkbRows<DH_>& o, int t, size_t tile0, int head, int warp, int lane, int rq, const QkbArgs& q) {
  qkb_load_x<DH_, D_>(o, t, tile0, head, warp, lane, rq, q);
  qkb_load_rr<DH_, D_>(o.rr, t, tile0, head, warp, rq, q);
}

// One row of a head as bf16: thread c of the lane quad holds the column pairs 8 j + 2 c. They change hands so that it stores the 4 columns
// 16 g + 4 c .. + 3: every store instruction writes whole 32-byte sectors (a half-written sector costs a DRAM read under ECC).
template <int DH_>
__device__ __forceinline__ void qkb_put_row(__nv_bfloat16* p, const uint32_t (&b)[DH_ / 8], int lane) {
  static_assert(DH_ % 16 == 0, "whole sectors");
  const int c = lane & 3, base = lane & ~3, s0 = base + ((2 * c) & 3), s1 = base + ((2 * c + 1) & 3);
#pragma unroll
  for (int g = 0; g < DH_ / 16; ++g) {
    const uint32_t l0 = __shfl_sync(0xffffffffu, b[2 * g], s0), l1 = __shfl_sync(0xffffffffu, b[2 * g], s1);
    const uint32_t h0 = __shfl_sync(0xffffffffu, b[2 * g + 1], s0), h1 = __shfl_sync(0xffffffffu, b[2 * g + 1], s1);
    *reinterpret_cast<uint2*>(p + 16 * g + 4 * c) = c < 2 ? make_uint2(l0, l1) : make_uint2(h0, h1);
  }
}

// One tensor (t = 0: dQ, 1: dK) of a warpgroup's 64-row tile. d: the m64n<DH>k16 accumulator layout, element 4 j + 2 h (+ 1) = row
// tile0 + warp * 16 + rq + 8 h, column 8 j + 2 (lane & 3) (+ 1); `scale` as the fp32 store multiplied it. put(h, out) stores a row's
// bf16 pairs; the partial sums go to global memory here.
template <int DH_, int D_, class Put>
__device__ __forceinline__ void qkb_finish(const float* d, const QkbRows<DH_>& in, float scale, int t, size_t tile0, int head, int warp, int lane, const QkbArgs& q, Put put) {
  constexpr int NJ = DH_ / 8;
  const int cb = 2 * (lane & 3), qcol = head * DH_;
  float sb[2 * NJ], sw[2 * NJ], w[2 * NJ];
#pragma unroll
  for (int i = 0; i < 2 * NJ; ++i) { sb[i] = 0.f; sw[i] = 0.f; }
  if (QKB == 2)
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const float2 f = *reinterpret_cast<const float2*>(q.w[t] + j * 8 + cb);
      w[2 * j] = f.x; w[2 * j + 1] = f.y;
    }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t out[NJ];
    float dx[2 * NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) { dx[2 * j] = d[4 * j + 2 * h] * scale; dx[2 * j + 1] = d[4 * j + 2 * h + 1] * scale; }
    if (QKB == 2) {
      const float rr = in.rr[h];
      float xh[2 * NJ], m = 0.f;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const uint32_t u = in.x[h][j];
        xh[2 * j] = __uint_as_float(u << 16) * rr; xh[2 * j + 1] = __uint_as_float(u & 0xffff0000u) * rr;
      }
#pragma unroll
      for (int i = 0; i < 2 * NJ; ++i) {
        sw[i] += dx[i] * xh[i];
        dx[i] *= w[i];
        m += dx[i] * xh[i];
      }
      m = qkb_quad(m) / DH_;
#pragma unroll
      for (int i = 0; i < 2 * NJ; ++i) dx[i] = rr * (dx[i] - xh[i] * m);
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(dx[2 * j], dx[2 * j + 1]);
      out[j] = *reinterpret_cast<const uint32_t*>(&b);
      if (t == 0) { sb[2 * j] += __low2float(b); sb[2 * j + 1] += __high2float(b); }
    }
    put(h, out);
  }
  if (t == 1 && QKB != 2) return;   // dK without a norm: no column sum
  // the thread holds the sum of its two rows; prpb / 2 lane quads meet per partial row
  int s = 0;
  for (; (2 << s) < q.prpb; ++s) {
#pragma unroll
    for (int i = 0; i < 2 * NJ; ++i) {
      if (t == 0) sb[i] += __shfl_xor_sync(0xffffffffu, sb[i], 4 << s);
      if (QKB == 2) sw[i] += __shfl_xor_sync(0xffffffffu, sw[i], 4 << s);
    }
  }
  const int g = lane >> 2;
  if (g & ((1 << s) - 1)) return;
  float* p = q.part + ((tile0 + warp * 16) / q.prpb + (g >> s)) * 7 * D_ + qcol + cb;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    if (t == 0) *reinterpret_cast<float2*>(p + 4 * D_ + j * 8) = make_float2(sb[2 * j], sb[2 * j + 1]);
    if (QKB == 2) *reinterpret_cast<float2*>(p + (5 + t) * D_ + j * 8) = make_float2(sw[2 * j], sw[2 * j + 1]);
  }
}

// qkb_finish with the rows stored by st.global
template <int DH_, int D_>
__device__ __forceinline__ void qkb_store(const float* d, const QkbRows<DH_>& in, float scale, int t, size_t tile0, int head, int warp, int lane, int rq, const QkbArgs& q) {
  qkb_finish<DH_, D_>(d, in, scale, t, tile0, head, warp, lane, q, [&](int h, const uint32_t (&out)[DH_ / 8]) {
    qkb_put_row<DH_>(q.dqkvg + (tile0 + warp * 16 + rq + 8 * h) * 4 * D_ + t * D_ + head * DH_, out, lane);
  });
}

// dV: rounded into column block 2 of dqkvg (the pass-through of qknorm_bwd_k)
template <int DH_, int D_>
__device__ __forceinline__ void qkb_store_v(const float* d, size_t tile0, int head, int warp, int lane, int rq, const QkbArgs& q) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t out[DH_ / 8];
#pragma unroll
    for (int j = 0; j < DH_ / 8; ++j) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(d[4 * j + 2 * h], d[4 * j + 2 * h + 1]);
      out[j] = *reinterpret_cast<const uint32_t*>(&b);
    }
    qkb_put_row<DH_>(q.dqkvg + (tile0 + warp * 16 + rq + 8 * h) * 4 * D_ + 2 * D_ + head * DH_, out, lane);
  }
}
#else
#define QKB_PARAM
#endif
