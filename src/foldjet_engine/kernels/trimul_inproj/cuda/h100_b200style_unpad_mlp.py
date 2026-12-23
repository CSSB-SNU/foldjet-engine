"""Memory-level-parallel gate / LN_out / LN_in backward rows of the frozen unpadded D256 TriMul backward (switch ``FJ_TM_MEMBWD``, default on; ``0`` restores the skip unit).

The frozen skip kernels (``h100_b200style_unpad._unit_skip``) ran at 1.5-2.1 TB/s of the ~3 TB/s HBM3 streaming rate: the gate backward kept three
16-byte loads per thread in flight per grid-stride pass, the LN_in backward launched 592 blocks (a 1.1-wave grid) and every kernel still made the weight
gradient partial sums that the frozen route discards. Here (the same per-element arithmetic, element for element; the per-token sums keep the old
shuffle order, so the outputs are bit-identical on the live tokens):

* gate backward: a warp owns a live row (key < R), ``RR`` rows' loads are issued before the first row is computed, S1 / S2 are written by lane 0
  (the old segmented shuffle sum, one segment per row; no atomics, no zeroing), no column sums;
* LN_out backward: the 8 channel rows of a warp are loaded before the first is computed, no channel sums;
* LN_in backward: a warp owns a live row, ``RR`` rows in flight, grid = whole waves of resident CTAs, no column sums.

Dead pad tokens (key >= R) are not touched (their dpr / dg / dt / dx / S1 / S2 are never read, as in the skip unit). A SEPARATE additive unit:
the skip unit and every kernel in it is unchanged.
"""

import torch

from . import _h100_runtime as T
from . import h100_b200style_unpad as UP
from foldjet_engine.kernels._device import num_sms

#: (gate rows in flight, gate CTAs / SM, LN_out CTAs / SM, LN_in rows in flight, LN_in CTAs / SM)
CONFIG = (1, 2, 2, 2, 2)

_TAIL = r"""
#ifndef GM_RR
#define GM_RR 2
#endif
#ifndef GM_MINB
#define GM_MINB 2
#endif
#ifndef LM_MINB
#define LM_MINB 2
#endif
#ifndef LI_RR
#define LI_RR 2
#endif
#ifndef LI_MINB
#define LI_MINB 3
#endif
extern "C" __global__ void __launch_bounds__(256, GM_MINB) mw_unpad_gate_mlp(const GateS p) {
  using namespace wbwd;
  constexpr int RR = GM_RR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float sp[8], ep[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { sp[j] = p.vec[lane * 8 + j]; ep[j] = p.vec[256 + lane * 8 + j]; }
  const int live = (p.M / p.L) * p.Rr;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  for (int k0 = gw * RR; k0 < live; k0 += nw * RR) {
    uint4 vy[RR], vp[RR], vg[RR], vd[RR];
    float ro[RR];
    int rowv[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) {
      const int k = k0 + r;
      rowv[r] = -1;
      if (k < live) {
        const int i = k / p.Rr, j = k - i * p.Rr, row = i * p.L + j;
        rowv[r] = row;
        ro[r] = p.rs[row];
        const size_t e = (size_t)row * 32 + lane;
        vy[r] = (i < p.Lr && j < p.Lr) ? reinterpret_cast<const uint4*>(p.dy)[((size_t)i * p.Lr + j) * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
        vp[r] = reinterpret_cast<const uint4*>(p.pv)[e];
        vg[r] = reinterpret_cast<const uint4*>(p.gv)[e];
        if (p.ds) {
          const int dr = p.M > p.L * p.L ? row % p.L + row / (p.L * p.L) * p.L : row % p.L;
          vd[r] = *reinterpret_cast<const uint4*>(p.ds + (size_t)dr * 256 + lane * 8);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
      const int row = rowv[r];
      if (row < 0) break;
      float fy[8], fp[8], fg[8], fd[8], odpr[8], odg[8];
      unpack8(vy[r], fy); unpack8(vp[r], fp); unpack8(vg[r], fg);
      if (p.ds) unpack8(vd[r], fd);
      else {
#pragma unroll
        for (int j = 0; j < 8; ++j) fd[j] = 1.f;
      }
      const float rr = ro[r];
      float s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float sg = sigmoidf_fast(fg[j]);
        const float dpv = fy[j] * fd[j] * sg;
        odpr[j] = dpv * rr;
        odg[j] = dpv * fp[j] * (1.f - sg);
        s1 = fmaf(dpv, sp[j], s1);
        s2 = fmaf(dpv, fp[j] - ep[j], s2);
      }
      reinterpret_cast<uint4*>(p.dpr)[(size_t)row * 32 + lane] = pack8(odpr);
      *reinterpret_cast<uint4*>(p.dg + (size_t)row * p.ldg + lane * 8) = pack8(odg);
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {   // the segmented shuffle sum of gate_bwd_kernel (one whole-warp segment): same association
        const float w1 = __shfl_down_sync(0xffffffffu, s1, o), w2 = __shfl_down_sync(0xffffffffu, s2, o);
        if (lane + o < 32) { s1 += w1; s2 += w2; }
      }
      if (lane == 0) { p.s1[row] = s1; p.s2[row] = s2; }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, LM_MINB) mw_unpad_lnout_mlp(const OutS p) {
  using namespace wbwd;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c0 = blockIdx.y * 64 + warp * 8;
  for (int grp = blockIdx.x; grp < p.M / 256; grp += gridDim.x) {
    const int tok = grp * 256 + lane * 8;
    if ((tok % p.Lp) >= p.Rr) continue;
    uint4 vd[8], vt[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const size_t off = (size_t)(c0 + k) * p.M + tok;
      vd[k] = *reinterpret_cast<const uint4*>(p.dor + off);
      vt[k] = *reinterpret_cast<const uint4*>(p.tri + off);
    }
    float mu[8], a1[8], a2r[8];
    {
      const float4 m0 = *reinterpret_cast<const float4*>(p.mu + tok), m1 = *reinterpret_cast<const float4*>(p.mu + tok + 4);
      const float4 r0 = *reinterpret_cast<const float4*>(p.rs + tok), r1 = *reinterpret_cast<const float4*>(p.rs + tok + 4);
      const float4 q0 = *reinterpret_cast<const float4*>(p.s1 + tok), q1 = *reinterpret_cast<const float4*>(p.s1 + tok + 4);
      const float4 u0 = *reinterpret_cast<const float4*>(p.s2 + tok), u1 = *reinterpret_cast<const float4*>(p.s2 + tok + 4);
      const float mm[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w}, rr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      const float ss1[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}, ss2[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      const float ih = 1.f / p.H;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mu[j] = mm[j];
        a1[j] = rr[j] * ss1[j] * ih;
        a2r[j] = rr[j] * rr[j] * ss2[j] * ih;
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const size_t off = (size_t)(c0 + k) * p.M + tok;
      float dv[8], tv[8], o[8];
      unpack8(vd[k], dv);
      unpack8(vt[k], tv);
      const float gc = p.go[c0 + k];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float tc = tv[j] - mu[j];
        o[j] = gc * dv[j] - a1[j] - tc * a2r[j];
      }
      *reinterpret_cast<uint4*>(p.dt + off) = pack8(o);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, LI_MINB) mw_unpad_lnin_mlp(const InS p) {
  using namespace wbwd;
  constexpr int RR = LI_RR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float gg[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) gg[j] = p.gi[lane * 8 + j];
  const int live = (p.M / p.L) * p.Rr;
  const int gw = blockIdx.x * 8 + warp, nw = gridDim.x * 8;
  for (int k0 = gw * RR; k0 < live; k0 += nw * RR) {
    uint4 vd[RR], vx[RR], vy[RR];
    float mu[RR], rs[RR];
    int rowv[RR];
#pragma unroll
    for (int r = 0; r < RR; ++r) {
      const int k = k0 + r;
      rowv[r] = -1;
      if (k < live) {
        const int i = k / p.Rr, j = k - i * p.Rr, row = i * p.L + j;
        rowv[r] = row;
        const float2 st = reinterpret_cast<const float2*>(p.mu)[row];   // the saved [M, 2] (mean, rstd) statistics as K1 wrote them
        mu[r] = st.x; rs[r] = st.y;
        vd[r] = reinterpret_cast<const uint4*>(p.dxn)[(size_t)row * 32 + lane];
        const bool in = i < p.Lr && j < p.Lr;
        const size_t u = ((size_t)i * p.Lr + j) * 32 + lane;
        vx[r] = in ? reinterpret_cast<const uint4*>(p.x)[u] : make_uint4(0u, 0u, 0u, 0u);
        vy[r] = in ? reinterpret_cast<const uint4*>(p.dy)[u] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
      const int row = rowv[r];
      if (row < 0) break;
      const int i = row / p.L, j = row - i * p.L;
      float fd[8], fx[8], fy[8], o[8];
      unpack8(vd[r], fd); unpack8(vx[r], fx); unpack8(vy[r], fy);
      const float m_ = mu[r], s_ = rs[r];
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int j2 = 0; j2 < 8; ++j2) {
        const float xh = (fx[j2] - m_) * s_, gd = gg[j2] * fd[j2];
        a += gd; b = fmaf(gd, xh, b);
      }
      a = warp_sum(a) * (1.f / 256); b = warp_sum(b) * (1.f / 256);
#pragma unroll
      for (int j2 = 0; j2 < 8; ++j2) o[j2] = fy[j2] + s_ * (gg[j2] * fd[j2] - a - (fx[j2] - m_) * s_ * b);
      if (i < p.Lr && j < p.Lr) reinterpret_cast<uint4*>(p.dx)[((size_t)i * p.Lr + j) * 32 + lane] = pack8(o);
    }
  }
}
"""


def source():
    return UP.rows_source_skip() + _TAIL


@T.device_cache
def _unit(cfg=CONFIG):
    gm_rr, gm_minb, lm_minb, li_rr, li_minb = cfg
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-DGM_RR={gm_rr}", f"-DGM_MINB={gm_minb}", f"-DLM_MINB={lm_minb}", f"-DLI_RR={li_rr}", f"-DLI_MINB={li_minb}"]
    return T.load_unit(str(T.compile_text("__device__ void mw_unpad_rows_mlp_unit() {}\n" + source(), flags)), "unpad_rows_mlp")


def _launch(cfg, name, grid, fields):
    _unit(cfg).kernel(name).launch(grid, (256, 1, 1), [T._launch_module().Struct(fields)])


def _rows(length):
    return UP._rows(length)


def gate_bwd(dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, n, length, cfg=CONFIG):
    """``gate_bwd_skip`` (live keys only; S1 / S2 written, not accumulated: no zeroing needed)."""
    m, d = dpr.shape
    blocks = num_sms() * cfg[1]
    _launch(cfg, "mw_unpad_gate_mlp", (blocks, 1, 1), [dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, None, dg.stride(0), m, n, length, _rows(length)])


def lnout_bwd(dor, tri, mu, rs, s1, s2, go, dt, n, length, cfg=CONFIG):
    """``lnout_bwd_skip``."""
    h, m = tri.shape[0], tri.numel() // tri.shape[0]
    _launch(cfg, "mw_unpad_lnout_mlp", (m // 256, h // 64, 1), [dor, tri, mu, rs, s1, s2, go, dt, None, m, h, n, _rows(length)])


def lnin_bwd(dxn, x, dy, xs, gi, dx, n, length, cfg=CONFIG):
    """``lnin_bwd_skip`` reading the saved interleaved [M, 2] (mean, rstd) statistics ``xs`` as they are (no strided copy)."""
    assert xs.is_contiguous() and xs.shape == (dxn.shape[0], 2) and xs.dtype == torch.float32
    m, d = dxn.shape
    blocks = num_sms() * cfg[4]
    _launch(cfg, "mw_unpad_lnin_mlp", (blocks, 1, 1), [dxn, x, dy, xs, xs, gi, dx, None, m, n, length, _rows(length)])
