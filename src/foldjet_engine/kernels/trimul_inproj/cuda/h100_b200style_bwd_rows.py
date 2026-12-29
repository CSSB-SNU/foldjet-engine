"""Row-owned gate / LN_in backward for the one-direction (pair 384, hidden 256) Hopper TriMul (RFD4-Proteina's flow model).

The shared B200 bodies (``b200_sources/wide_bwd.cu``) give a thread 8 channels: at D384 a row is 48 threads, so the gate backward's per-row
sums straddle warps (segmented shuffles + two same-address atomics per segment, S1 / S2 zeroed first) and the LN_in backward's warp-per-row
leaves half the lanes idle on the second 16-byte pass. Here a warp owns a row and a lane owns 12 channels: one 16-byte vector at channel
8 lane (the first 256) and one 8-byte vector at 256 + 4 lane (the last 128), so every lane loads every pass and the row sums are one warp
reduction written by lane 0 (no atomics, no zero fills). Column partials stay in registers, are combined per block in shared memory into a
row of per-block partials, and ``colsum`` adds the rows in a fixed order: the result does not depend on scheduling. Grids are whole waves
of resident CTAs (the shared kernels launched 148 x k CTAs, B200's SM count). The LN_in statistics are read straight from K1's interleaved
[M, 2] (mean, rstd) save (no strided copies).
"""

import torch

from foldjet_engine.kernels._device import num_sms
from . import _h100_runtime as T

D = 384
GATE_RR, GATE_MINB = 4, 1       # rows in flight per warp, resident CTAs per SM (measured: 2/2 376 us, 4/1 362, 8/1 431, 1/3 400, 2/3 684)
LNIN_RR, LNIN_MINB = 2, 2       # (2/2 276 us; 4/1 275, 8/1 277, 1/3 275, 1/4 320, 2/3 409)
LOUT_CH, LOUT_MINB, LOUT_GX = 4, 2, 0   # channel rows in flight per warp, CTAs per SM, token-group grid (0: one CTA per group)

_SOURCE = r"""
#include <stdint.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
namespace rows {
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float ex2_ftz(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_ftz(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sigmoidf_fast(float g) { return rcp_ftz(1.f + ex2_ftz(-1.4426950408889634f * g)); }
// a row's 12 channels of this lane: [8 lane, 8 lane + 8) and [256 + 4 lane, 256 + 4 lane + 4)
struct V12 { uint4 a; uint2 b; };
__device__ __forceinline__ V12 ld12(const bf* __restrict__ base, size_t row, int lane) {
  const bf* r = base + row * 384;
  V12 v;
  v.a = __ldcs(reinterpret_cast<const uint4*>(r) + lane);
  v.b = __ldcs(reinterpret_cast<const uint2*>(r + 256) + lane);
  return v;
}
__device__ __forceinline__ V12 ld12_keep(const bf* __restrict__ base, size_t row, int lane) {
  const bf* r = base + row * 384;
  V12 v;
  v.a = *(reinterpret_cast<const uint4*>(r) + lane);
  v.b = *(reinterpret_cast<const uint2*>(r + 256) + lane);
  return v;
}
__device__ __forceinline__ void unpack12(const V12& v, float (&f)[12]) {
  const uint32_t w[6] = {v.a.x, v.a.y, v.a.z, v.a.w, v.b.x, v.b.y};
#pragma unroll
  for (int j = 0; j < 6; ++j) { f[2 * j] = bf_lo(w[j]); f[2 * j + 1] = bf_hi(w[j]); }
}
__device__ __forceinline__ void st12(bf* __restrict__ r, int lane, const float (&f)[12]) {
  *(reinterpret_cast<uint4*>(r) + lane) = make_uint4(pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7]));
  *(reinterpret_cast<uint2*>(r + 256) + lane) = make_uint2(pack(f[8], f[9]), pack(f[10], f[11]));
}
__device__ __forceinline__ int chan(int lane, int j) { return j < 8 ? 8 * lane + j : 256 + 4 * lane + (j - 8); }
// column partials of the block's 8 warps -> one row of part [gridDim.x][2 D] (fixed order)
__device__ __forceinline__ void block_partials(float (&c0)[12], float (&c1)[12], float* __restrict__ part) {
  __shared__ float cs[2][8][384];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int j = 0; j < 12; ++j) { cs[0][warp][chan(lane, j)] = c0[j]; cs[1][warp][chan(lane, j)] = c1[j]; }
  __syncthreads();
  for (int c = threadIdx.x; c < 384; c += blockDim.x) {
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { a += cs[0][w][c]; b += cs[1][w][c]; }
    part[(size_t)blockIdx.x * 768 + c] = a;
    part[(size_t)blockIdx.x * 768 + 384 + c] = b;
  }
}
}  // namespace rows

// tok (nullable): the bool token mask [B L] of masked-row skipping (h100_b200style_mskip): a row (token) of a masked pair row (b, i) is
// written without reading its inputs -- gate: dpr = dg = 0, s1 = s2 = 0; LN_in: dx = dy -- and adds no column partial (a row group of RR
// consecutive tokens lies in one pair row: L % RR == 0)
struct GateR { const bf *dy,*pv,*gv,*ds; const float *vec,*mu,*rs; bf *dpr,*dg; float *s1,*s2,*part; int ldg,M,L; const unsigned char* tok; };
struct InR { const bf *dxn,*x,*dy; const float *xs,*gi; bf *dx; float *part; int M; const unsigned char* tok; int L; };
__device__ __forceinline__ bool masked_row(const unsigned char* tok, int row, int L) { return tok != nullptr && __ldg(tok + row / L) == 0; }

// gate backward, warp per row (see wide_bwd.cu gate_bwd_kernel for the algebra; identical per-element products)
extern "C" __global__ void __launch_bounds__(256, GATE_MINB) mw_b200style_gate_rows_384(const GateR p) {
  using namespace rows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float sp[12], ep[12], c0[12], c1[12];
#pragma unroll
  for (int j = 0; j < 12; ++j) { const int c = chan(lane, j); sp[j] = p.vec[c]; ep[j] = p.vec[384 + c]; c0[j] = 0.f; c1[j] = 0.f; }
  const int nw = gridDim.x * 8;
  for (int base = (blockIdx.x * 8 + warp) * GATE_RR; base < p.M; base += nw * GATE_RR) {
    if (masked_row(p.tok, base, p.L)) {
      const float z[12] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int r = 0; r < GATE_RR; ++r) {
        const int row = base + r;
        if (row >= p.M) break;
        st12(p.dpr + (size_t)row * 384, lane, z); st12(p.dg + (size_t)row * p.ldg, lane, z);
        if (lane == 0) { p.s1[row] = 0.f; p.s2[row] = 0.f; }
      }
      continue;
    }
    V12 vy[GATE_RR], vp[GATE_RR], vg[GATE_RR], vd[GATE_RR];
#pragma unroll
    for (int r = 0; r < GATE_RR; ++r) {
      const int row = base + r;
      if (row < p.M) {
        vy[r] = ld12(p.dy, row, lane); vp[r] = ld12(p.pv, row, lane); vg[r] = ld12(p.gv, row, lane);
        if (p.ds) {
          const int dr = p.M > p.L * p.L ? row % p.L + row / (p.L * p.L) * p.L : row % p.L;
          vd[r] = ld12_keep(p.ds, dr, lane);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < GATE_RR; ++r) {
      const int row = base + r;
      if (row >= p.M) break;
      float fy[12], fp[12], fg[12], fd[12];
      unpack12(vy[r], fy); unpack12(vp[r], fp); unpack12(vg[r], fg);
      if (p.ds) unpack12(vd[r], fd);
      else {
#pragma unroll
        for (int j = 0; j < 12; ++j) fd[j] = 1.f;
      }
      const float ro = p.rs[row], rm = ro * p.mu[row];
      float odpr[12], odg[12], s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        const float sg = sigmoidf_fast(fg[j]);
        const float dpv = fy[j] * fd[j] * sg;
        odpr[j] = dpv * ro;
        odg[j] = dpv * fp[j] * (1.f - sg);
        s1 = fmaf(dpv, sp[j], s1);
        s2 = fmaf(dpv, fp[j] - ep[j], s2);
        c0[j] += dpv;
        c1[j] = fmaf(dpv, rm, c1[j]);
      }
      st12(p.dpr + (size_t)row * 384, lane, odpr);
      st12(p.dg + (size_t)row * p.ldg, lane, odg);
      s1 = warp_sum(s1); s2 = warp_sum(s2);
      if (lane == 0) { p.s1[row] = s1; p.s2[row] = s2; }
    }
  }
  block_partials(c0, c1, p.part);
}

// LN_in backward, warp per row (wide_bwd.cu lnin_bwd_kernel's arithmetic); mean / rstd interleaved in xs [M, 2]
extern "C" __global__ void __launch_bounds__(256, LNIN_MINB) mw_b200style_lnin_rows_384(const InR p) {
  using namespace rows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float gg[12], c0[12], c1[12];
#pragma unroll
  for (int j = 0; j < 12; ++j) { gg[j] = p.gi[chan(lane, j)]; c0[j] = 0.f; c1[j] = 0.f; }
  const int nw = gridDim.x * 8;
  for (int base = (blockIdx.x * 8 + warp) * LNIN_RR; base < p.M; base += nw * LNIN_RR) {
    if (masked_row(p.tok, base, p.L)) {
#pragma unroll
      for (int r = 0; r < LNIN_RR; ++r) {
        const int row = base + r;
        if (row >= p.M) break;
        const V12 v = ld12(p.dy, row, lane);
        bf* o = p.dx + (size_t)row * 384;
        *(reinterpret_cast<uint4*>(o) + lane) = v.a; *(reinterpret_cast<uint2*>(o + 256) + lane) = v.b;
      }
      continue;
    }
    V12 vd[LNIN_RR], vx[LNIN_RR], vy[LNIN_RR];
#pragma unroll
    for (int r = 0; r < LNIN_RR; ++r) {
      const int row = base + r;
      if (row < p.M) { vd[r] = ld12(p.dxn, row, lane); vx[r] = ld12(p.x, row, lane); vy[r] = ld12(p.dy, row, lane); }
    }
#pragma unroll
    for (int r = 0; r < LNIN_RR; ++r) {
      const int row = base + r;
      if (row >= p.M) break;
      const float2 st = reinterpret_cast<const float2*>(p.xs)[row];
      const float mu = st.x, rs = st.y;
      float fd[12], fx[12], fy[12], a = 0.f, b = 0.f;
      unpack12(vd[r], fd); unpack12(vx[r], fx);
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        const float xh = (fx[j] - mu) * rs, gd = gg[j] * fd[j];
        a += gd; b = fmaf(gd, xh, b);
        c0[j] = fmaf(fd[j], xh, c0[j]);
        c1[j] += fd[j];
      }
      a = warp_sum(a) * (1.f / 384); b = warp_sum(b) * (1.f / 384);
      unpack12(vy[r], fy);
      float o[12];
#pragma unroll
      for (int j = 0; j < 12; ++j) o[j] = fy[j] + rs * (gg[j] * fd[j] - a - (fx[j] - mu) * rs * b);
      st12(p.dx + (size_t)row * 384, lane, o);
    }
  }
  block_partials(c0, c1, p.part);
}

// LN_out backward (wide_bwd.cu lnout_bwd_kernel's arithmetic, channel-major [H, M]); a block = 64 channel rows x LOUT_TOK tokens per
// group, grid-strided over the groups (fixed grid: per-block partial rows), every channel row of a warp's 8 issued before the math.
struct OutR { const bf *dor,*tri; const float *mu,*rs,*s1,*s2,*go; bf *dt; float *part; int M,H; };
__device__ __forceinline__ void unpack8f(uint4 v, float (&f)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) { f[2 * j] = rows::bf_lo(w[j]); f[2 * j + 1] = rows::bf_hi(w[j]); }
}
extern "C" __global__ void __launch_bounds__(256, LOUT_MINB) mw_b200style_lnout_rows(const OutR p) {
  using namespace rows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c0 = blockIdx.y * 64 + warp * 8;
  float sgs[8], sbs[8], gc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) { sgs[k] = 0.f; sbs[k] = 0.f; gc[k] = p.go[c0 + k]; }
  const float ih = 1.f / p.H;
  for (int grp = blockIdx.x; grp < p.M / 256; grp += gridDim.x) {
    const int tok = grp * 256 + lane * 8;
    uint4 vd[LOUT_CH], vt[LOUT_CH];
#pragma unroll
    for (int k = 0; k < LOUT_CH; ++k) {
      const size_t off = (size_t)(c0 + k) * p.M + tok;
      vd[k] = __ldcs(reinterpret_cast<const uint4*>(p.dor + off));
      vt[k] = __ldcs(reinterpret_cast<const uint4*>(p.tri + off));
    }
    float mu[8], a1[8], a2r[8], irs[8];
    {
      const float4 m0 = *reinterpret_cast<const float4*>(p.mu + tok), m1 = *reinterpret_cast<const float4*>(p.mu + tok + 4);
      const float4 r0 = *reinterpret_cast<const float4*>(p.rs + tok), r1 = *reinterpret_cast<const float4*>(p.rs + tok + 4);
      const float4 q0 = *reinterpret_cast<const float4*>(p.s1 + tok), q1 = *reinterpret_cast<const float4*>(p.s1 + tok + 4);
      const float4 w0 = *reinterpret_cast<const float4*>(p.s2 + tok), w1 = *reinterpret_cast<const float4*>(p.s2 + tok + 4);
      const float mm[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w}, rr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      const float ss1[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}, ss2[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mu[j] = mm[j]; irs[j] = rcp_ftz(rr[j]);
        a1[j] = rr[j] * ss1[j] * ih;
        a2r[j] = rr[j] * rr[j] * ss2[j] * ih;
      }
    }
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += LOUT_CH) {
#pragma unroll
      for (int k = 0; k < LOUT_CH; ++k) {
        if (k0 > 0) {
          const size_t off = (size_t)(c0 + k0 + k) * p.M + tok;
          vd[k] = __ldcs(reinterpret_cast<const uint4*>(p.dor + off));
          vt[k] = __ldcs(reinterpret_cast<const uint4*>(p.tri + off));
        }
      }
#pragma unroll
      for (int k = 0; k < LOUT_CH; ++k) {
        const int c = c0 + k0 + k;
        float dv[8], tv[8], o[8];
        unpack8f(vd[k], dv); unpack8f(vt[k], tv);
        float sg = 0.f, sb = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float tc = tv[j] - mu[j];
          o[j] = gc[k0 + k] * dv[j] - a1[j] - tc * a2r[j];
          sg = fmaf(dv[j], tc, sg);
          sb = fmaf(dv[j], irs[j], sb);
        }
        *reinterpret_cast<uint4*>(p.dt + (size_t)c * p.M + tok) =
            make_uint4(pack(o[0], o[1]), pack(o[2], o[3]), pack(o[4], o[5]), pack(o[6], o[7]));
        sgs[k0 + k] += sg; sbs[k0 + k] += sb;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float sg = warp_sum(sgs[k]), sb = warp_sum(sbs[k]);
    if (lane == 0) { p.part[(size_t)blockIdx.x * 2 * p.H + c0 + k] = sg; p.part[(size_t)blockIdx.x * 2 * p.H + p.H + c0 + k] = sb; }
  }
}

// Backward glue in two launches. pack_cat: wcat [4 h + d, d] = (the K1 weight stream: 32-row gate | projection blocks of wl, wlg, wr, wrg ;
// wg), the operands of the K1 front (rows [0, 4 h)) and of the dxn GEMM (all rows) -- one 16-byte copy per thread.
extern "C" __global__ void mw_b200style_pack_cat(bf* __restrict__ dst, const bf* __restrict__ wl, const bf* __restrict__ wlg,
                                                  const bf* __restrict__ wr, const bf* __restrict__ wrg, const bf* __restrict__ wg,
                                                  int rows, int d) {
  const int cols = d / 8, i = blockIdx.x * 256 + threadIdx.x, packed = 4 * rows * cols;
  if (i >= packed + d * cols) return;
  if (i >= packed) { reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(wg)[i - packed]; return; }
  const int row = i / cols, col = i % cols, source = (row / 64) * 32 + row % 32;
  const int leaf = 2 * (source >= rows) + (row % 64 < 32), r = source % rows;   // as mw_aux_pack: 0 wl, 1 wlg, 2 wr, 3 wrg
  const bf* w = leaf == 0 ? wl : leaf == 1 ? wlg : leaf == 2 ? wr : wrg;
  reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(w)[r * cols + col];
}
// grads_out: every leaf gradient after dx from the fp32 GEMM results and the affine sums, in its own fresh tensor and dtype.
// blockIdx.y = gradient k: 0..3 wl, wlg, wr, wrg (rows of dw: dv / dg interleaved in 32-row blocks), 4 wg (dw rows 4 h ..), 5 wp
// (go (dwp_mm - r1) + r0 bo, torch's operation order, no contraction), 6..9 gi, bi, go, bo (acc slices).
// ldm > 0: mwp is the dwp GEMM's whole [d, ldm >= h + 2] output (r1 = the sum of its two mean columns h, h + 1; r0 = 0), else [d, h]
// contiguous with r0, r1 in acc[0 : 2 d].
struct GradsOut { const float *dw, *mwp, *acc, *go, *bo; void *o0, *o1, *o2, *o3, *o4, *o5, *o6, *o7, *o8, *o9; int f32, h, d, add, ldm; };
__device__ __forceinline__ void put(void* o, size_t i, float v, bool f32) {
  if (f32) static_cast<float*>(o)[i] = v; else static_cast<bf*>(o)[i] = __float2bfloat16_rn(v);
}
extern "C" __global__ void mw_b200style_grads_out(const GradsOut p) {
  const int k = blockIdx.y, h = p.h, d = p.d;
  const bool f32 = (p.f32 >> k) & 1, add = (p.add >> k) & 1;   // add: o += value (fp32 only: a .grad written in place)
  void* o = k == 0 ? p.o0 : k == 1 ? p.o1 : k == 2 ? p.o2 : k == 3 ? p.o3 : k == 4 ? p.o4 : k == 5 ? p.o5 : k == 6 ? p.o6
          : k == 7 ? p.o7 : k == 8 ? p.o8 : p.o9;
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;   // k < 6: four consecutive elements of one row
  if (k < 5) {
    const int rows = k < 4 ? h : d, c4 = d / 4;
    if (i >= (size_t)rows * c4) return;
    const int r = (int)(i / c4), c = (int)(i % c4);
    int srow;
    if (k < 4) { const int rr = (k >= 2 ? h : 0) + r; srow = (rr / 32) * 64 + (k % 2 == 0 ? 32 : 0) + rr % 32; }
    else srow = 4 * h + r;
    float4 v = reinterpret_cast<const float4*>(p.dw)[(size_t)srow * c4 + c];
    if (f32 && add) { const float4 u = reinterpret_cast<float4*>(o)[i]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (f32) reinterpret_cast<float4*>(o)[i] = v;
    else reinterpret_cast<uint2*>(o)[i] = make_uint2(rows::pack(v.x, v.y), rows::pack(v.z, v.w));
  } else if (k == 5) {
    const int c4 = h / 4;
    if (i >= (size_t)d * c4) return;
    const int r = (int)(i / c4), c = (int)(i % c4) * 4;
    float m4[4], r1, r0;
    if (p.ldm > 0) {
      const float* row = p.mwp + (size_t)r * p.ldm;
#pragma unroll
      for (int j = 0; j < 4; ++j) m4[j] = row[c + j];
      r1 = __fadd_rn(row[h], row[h + 1]); r0 = 0.f;
    } else {
      const float4 mv = reinterpret_cast<const float4*>(p.mwp)[i];
      m4[0] = mv.x; m4[1] = mv.y; m4[2] = mv.z; m4[3] = mv.w;
      r1 = p.acc[d + r]; r0 = p.acc[r];
    }
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fadd_rn(__fmul_rn(p.go[c + j], __fsub_rn(m4[j], r1)), __fmul_rn(r0, p.bo[c + j]));
    if (f32 && add) { const float4 u = reinterpret_cast<float4*>(o)[i]; v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w; }
    if (f32) reinterpret_cast<float4*>(o)[i] = make_float4(v[0], v[1], v[2], v[3]);
    else reinterpret_cast<uint2*>(o)[i] = make_uint2(rows::pack(v[0], v[1]), rows::pack(v[2], v[3]));
  } else {
    const int len = k < 8 ? d : h, off = k == 6 ? 2 * d : k == 7 ? 3 * d : k == 8 ? 4 * d : 4 * d + h;
    if (i >= (size_t)len) return;
    put(o, i, p.acc[off + i] + (f32 && add ? static_cast<const float*>(o)[i] : 0.f), f32);
  }
}
"""


@T.device_cache
def _unit(gate_rr, gate_minb, lnin_rr, lnin_minb, lout_ch, lout_minb):
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-DGATE_RR={gate_rr}", f"-DGATE_MINB={gate_minb}",
             f"-DLNIN_RR={lnin_rr}", f"-DLNIN_MINB={lnin_minb}", f"-DLOUT_CH={lout_ch}", f"-DLOUT_MINB={lout_minb}"]
    return T.load_unit(str(T.compile_text(_SOURCE, flags)), "b200style_bwd_rows")


def _launch(name, grid, fields):
    _unit(GATE_RR, GATE_MINB, LNIN_RR, LNIN_MINB, LOUT_CH, LOUT_MINB).kernel(name).launch(grid, (256, 1, 1), [T._launch_module().Struct(fields)])


def gate_bwd(aux, dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, r01, length, tok=None):
    """``DriverAux.gate_bwd`` at D384 (same outputs; r01 [2 D] = (r0 ; r1) written, not accumulated). tok: masked-row skipping (see GateR)."""
    m, d = dy.shape
    assert d == D and dg.stride(1) == 1 and dg.stride(0) % 8 == 0 and (tok is None or length % GATE_RR == 0)
    nb = GATE_MINB * num_sms(dy.device.index)
    part = dy.new_empty((nb * 2 * d,), dtype=r01.dtype)
    _launch("mw_b200style_gate_rows_384", (nb, 1, 1), [dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, part, dg.stride(0), m, length, tok])
    aux.colsum(part, r01, nb, 2 * d)


def lnin_bwd(aux, dxn, x, dy, xs, gi, dx, dgb, tok=None, length=0):
    """``DriverAux.lnin_bwd`` at D384 with the interleaved (mean, rstd) save xs [M, 2]. tok, length: masked-row skipping (see InR)."""
    m, d = x.shape
    assert d == D and xs.is_contiguous() and (tok is None or (length > 0 and length % LNIN_RR == 0))
    nb = LNIN_MINB * num_sms(x.device.index)
    part = x.new_empty((nb * 2 * d,), dtype=torch.float32)
    _launch("mw_b200style_lnin_rows_384", (nb, 1, 1), [dxn, x, dy, xs, gi, dx, part, m, tok, length])
    aux.colsum(part, dgb, nb, 2 * d)

def lnout_bwd(aux, dor, tri, mu, rs, s1, s2, go, dt, dgb):
    """``DriverAux.lnout_bwd`` (dor, t, dt channel-major [H, M]; dgb [2 H] = (dg_o ; db_o))."""
    h, m = tri.shape[0], tri.numel() // tri.shape[0]
    assert m % 256 == 0 and h % 64 == 0
    gx = LOUT_GX or m // 256
    part = tri.new_empty((gx * 2 * h,), dtype=torch.float32)
    _launch("mw_b200style_lnout_rows", (gx, h // 64, 1), [dor, tri, mu, rs, s1, s2, go, dt, part, m, h])
    aux.colsum(part, dgb, gx, 2 * h)


def pack_cat(wl, wlg, wr, wrg, wg):
    """[4 h + d, d] bf16: the packed K1 weight stream (``pack_into_cuda``'s row order) then wg; None unless every leaf is dense bf16."""
    ws = (wl, wlg, wr, wrg, wg)
    if any(w.dtype != torch.bfloat16 or not w.is_contiguous() for w in ws) or wl.shape[1] % 8 or wl.shape[0] % 32:
        return None
    r, d = wl.shape
    out = wl.new_empty((4 * r + d, d))
    _unit(GATE_RR, GATE_MINB, LNIN_RR, LNIN_MINB, LOUT_CH, LOUT_MINB).kernel("mw_b200style_pack_cat").launch(
        (((4 * r + d) * d // 8 + 255) // 256, 1, 1), (256, 1, 1), [out, wl, wlg, wr, wrg, wg, r, d])
    return out


def grads_out(dw, mwp, acc, go, bo, master_mask, h, d, into=(), into_mask=0, add_mask=0, mwp_ld=0):
    """The ten leaf gradients after dx (wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo), fp32 where master_mask has its bit. mwp_ld > 0: mwp is
    the dwp GEMM's whole [d, mwp_ld] output (``h100_b200style_k3gate.dwp_ext``; r1 from its mean columns, r0 = 0), else [d, h] with r0, r1
    in acc[: 2 d].

    Leaves with an ``into_mask`` bit (fp32 only) go into the next tensor of ``into`` (their ``.grad``): written, or added where
    ``add_mask`` has the bit; their slot in the result is an empty placeholder. The others are fresh tensors."""
    shapes = [(h, d)] * 4 + [(d, d), (d, h), (d,), (d,), (h,), (h,)]
    targets = iter(into)
    outs, dst = [], []
    for i, s in enumerate(shapes):
        if into_mask & (1 << i):
            assert master_mask & (1 << i)
            t = next(targets)
            assert t.dtype == torch.float32 and tuple(t.shape) == s and t.is_contiguous()
            dst.append(t)
            outs.append(dw.new_empty(0, dtype=torch.float32))
        else:
            t = dw.new_empty(s, dtype=torch.float32 if master_mask & (1 << i) else torch.bfloat16)
            dst.append(t)
            outs.append(t)
    _launch("mw_b200style_grads_out", ((max(d * d, d * h) // 4 + 255) // 256, 10, 1),
            [dw, mwp, acc, go, bo, *dst, master_mask, h, d, add_mask & into_mask, mwp_ld])
    return outs
