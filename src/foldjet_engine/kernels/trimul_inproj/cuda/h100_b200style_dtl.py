"""dt GEMM with the LN_out backward in its epilogue, for the one-direction (pair 384, hidden 256) Hopper TriMul (RFD4-Proteina).

Unfused: dor [H, M] = wp^T dpr^T (cuBLAS, a bf16 round trip of dor) then ``lnout_bwd`` (reads dor and the contraction output t, writes dt).
Here a persistent wgmma kernel computes [128 channel x 128 token] tiles of dor: one warpgroup per CTA, two CTAs per SM, CTA parity =
channel half (wp^T rows), thread 0 streams A = wp^T (K-major) and B = dpr (token-major) 64-k blocks through a 2-stage TMA ring (no
producer warp: 255 registers), loads the tile's t ([128 ch][128 tok], two SW128 boxes) during the main loop, and the epilogue rounds
the fp32 accumulators to bf16 (the GEMM's output rounding), applies LN_out's backward o = go_c dv - a1_t - (t - mu_t) a2_t in place over
the shared t tile and bulk-stores it to dt (channel-major). The go / bo column partials (sum dv (t - mu), sum dv / rs) stay in registers,
one owner lane per channel per CTA, written as one row of per-block partials and added by ``colsum`` in a fixed order (deterministic).
Same per-element arithmetic as ``lnout_bwd``: dt is bitwise equal to the unfused path; dg_o / db_o differ by fp32 summation order.
(B4 L256: 214 us vs cuBLAS dt 123 + lnout 146 us.)
"""

import torch

from foldjet_engine.kernels._device import num_sms
from . import _h100_runtime as T
from . import h100_uni_wide_inference as I

D, H, BT = 384, 256, 128
NS = 2   # ring stages: [128][64] wp^T block + [128][64] dpr block (32 KB)


def _mma128():
    regs = ",".join(f"%{i}" for i in range(64))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return (
        "DEVI void mma128(float (&d)[64], uint64_t a, uint64_t b, int acc) {\n"
        '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n'
        '    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {' + regs + '}, %64, %65, p, 1, 1, 0, 0;\\n}\\n"\n'
        "    : " + outs + "\n"
        '    : "l"(a), "l"(b), "r"(acc));\n'
        "}\n"
    )


_SOURCE = r"""
#include <cuda.h>
#include <stdint.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
#define DEVI __device__ __forceinline__
#ifndef DTL_PF
#define DTL_PF 0   // L2 prefetch of the next tile (dpr rows + t rows)
#endif
#ifndef DTL_TK
#define DTL_TK 0   // main-loop step at which the t tile load is issued
#endif
#ifndef NS
#define NS 3
#endif
#ifndef DTL_SKIP
#define DTL_SKIP 0   // masked-row skipping (h100_b200style_mskip): tiles over the row order, masked tiles dt = 0 only
#endif
namespace dtl {
DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DEVI uint32_t pack(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI float rnd(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
DEVI float rcp_ftz(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint64_t kdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_f(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
DEVI void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory"); }
DEVI void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
               :: "r"(bar), "r"(phase) : "memory");
}
DEVI void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEVI void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }
__MMA128__
}  // namespace dtl

struct DtlP {
  CUtensorMap tm_w, tm_d, tm_t, tm_o;
  const bf *tri, *dpr; const float *mu, *rs, *s1, *s2, *go; bf* dt; float* part; int M, ntile;
#if DTL_SKIP
  const int* plan; int tpg;
#endif
};

// one CTA = one warpgroup: [128 channel x 128 token] tiles of one channel half (blockIdx.x & 1), 2 CTAs / SM. Thread 0 streams the
// TMA ring (wp^T / dpr blocks), the tile's t (two [128 ch][64 tok] SW128 boxes, loaded during the main loop) and the dt store (the
// epilogue overwrites t in place, then one bulk tensor store per box).
extern "C" __global__ void __launch_bounds__(128, 2) mw_b200style_dtl_384(__grid_constant__ const DtlP p) {
  using namespace dtl;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~static_cast<uintptr_t>(1023));
  constexpr int SA = 16384, SB = 16384, SSTAGE = SA + SB;
  uint8_t* sT = sm + NS * SSTAGE;                                          // [2 box][128 ch][128 B] t / dt
  float4* st = reinterpret_cast<float4*>(sm + NS * SSTAGE + 32768);        // [128 tok] (mu, a1, a2r, 1/rs)
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + NS * SSTAGE + 32768 + 2048);  // full[NS], t
  const uint32_t s_u = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t t_u = static_cast<uint32_t>(__cvta_generic_to_shared(sT));
  const uint32_t b_u = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
  const uint32_t tbar = b_u + 8 * NS;
  const int tid = threadIdx.x, half = blockIdx.x & 1, cta = blockIdx.x >> 1, ncta = gridDim.x >> 1;
#if DTL_SKIP   // live tiles first (each CTA's live items are a prefix of its sequence), mapped through the row order
  const int live = min(p.ntile, __ldg(p.plan) * p.tpg);
  auto tile_of = [&](int k) { return __ldg(p.plan + 2 + k / p.tpg) * p.tpg + k % p.tpg; };
#else
  const int live = p.ntile;
  auto tile_of = [](int k) { return k; };
#endif
  const int nit = max(0, (live - cta + ncta - 1) / ncta) * 6;   // this CTA's ring iterations
  auto issue = [&](int i) {   // thread 0: TMA of ring iteration i into stage i % NS
    if (i >= nit) return;
    const int s = i % NS, tile = tile_of(cta + (i / 6) * ncta), kb = i % 6;
    mbar_expect(b_u + 8 * s, SSTAGE);
    tma_load(s_u + s * SSTAGE, &p.tm_w, b_u + 8 * s, kb * 64, 128 * half);
    tma_load(s_u + s * SSTAGE + SA, &p.tm_d, b_u + 8 * s, kb * 64, tile * 128);
  };
  if (tid == 0) {
    for (int i = 0; i <= NS; ++i) mbar_init(b_u + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_d) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_t) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_o) : "memory");
    for (int i = 0; i < NS; ++i) issue(i);
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, q = lane & 3, ri = lane >> 2;
  float sg[4] = {0.f, 0.f, 0.f, 0.f}, sb[4] = {0.f, 0.f, 0.f, 0.f}, gc[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) gc[i] = p.go[128 * half + 64 * (i >> 1) + 16 * warp + ri + 8 * (i & 1)];
  const float ih = 1.f / 256.f;
  int it = 0, nt = 0;
  for (int k = cta; k < live; k += ncta, ++nt) {
    const int tile = tile_of(k);
    {   // this tile's per-token LN_out terms (one token per thread)
      const int t = tile * 128 + tid;
      const float r = p.rs[t];
#if DTL_PF == 2
      if (tid == 0 && half == 0)   // this tile's dpr rows (96 KB contiguous) -> L2 ahead of the ring
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 98304;\n" :: "l"(p.dpr + (size_t)tile * 128 * 384) : "memory");
#elif DTL_PF == 3
      if (tid == 0 && half == 0 && tile + ncta < p.ntile)   // the next tile's dpr rows only
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 98304;\n" :: "l"(p.dpr + (size_t)(tile + ncta) * 128 * 384) : "memory");
#elif DTL_PF
      if (tile + ncta < p.ntile) {   // next tile -> L2: its dpr rows (96 KB contiguous) and t rows (one 256-byte row per thread)
        if (tid == 0)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], 98304;\n" :: "l"(p.dpr + (size_t)(tile + ncta) * 128 * 384) : "memory");
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], 256;\n"
                     :: "l"(p.tri + (size_t)(128 * half + tid) * p.M + (size_t)(tile + ncta) * 128) : "memory");
      }
#endif
      __syncthreads();   // the previous tile's epilogue reads of st are done
      st[tid] = make_float4(p.mu[t], r * p.s1[t] * ih, r * r * p.s2[t] * ih, rcp_ftz(r));
    }
    float acc[2][64];
#pragma unroll 1
    for (int kb = 0; kb < 6; ++kb, ++it) {
      const int s = it % NS;
      mbar_wait(b_u + 8 * s, (it / NS) & 1);
      const uint32_t a0 = s_u + s * SSTAGE, bb = s_u + s * SSTAGE + SA;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mma128(acc[0], kdesc(a0 + k * 32), kdesc(bb + k * 32), kb > 0 || k > 0);
        mma128(acc[1], kdesc(a0 + 64 * 128 + k * 32), kdesc(bb + k * 32), kb > 0 || k > 0);
      }
      wg_commit();
      if (kb > 0) {
        wg_wait<1>();
        if (tid == 0) issue(it - 1 + NS);   // stage (it - 1) % NS is free
      }
      if (kb == DTL_TK && tid == 0) {   // the t tile: after the previous tile's dt store has read the shared tile
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        mbar_expect(tbar, 32768);
        tma_load(t_u, &p.tm_t, tbar, tile * 128, 128 * half);
        tma_load(t_u + 16384, &p.tm_t, tbar, tile * 128 + 64, 128 * half);
      }
    }
    wg_wait<0>();
    fence_f(acc[0]); fence_f(acc[1]);
    if (tid == 0) issue(it - 1 + NS);
    __syncthreads();   // st written
    mbar_wait(tbar, nt & 1);
    // epilogue: lane owns channel rows r = 64 sl + 16 warp + ri + 8 h of the tile and tokens 8 j + 2 q + {0, 1}
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      float ag[2] = {0.f, 0.f}, abv[2] = {0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float4 s0 = st[8 * j + 2 * q], s1 = st[8 * j + 2 * q + 1];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = 64 * sl + 16 * warp + ri + 8 * h;
          uint32_t* ta = reinterpret_cast<uint32_t*>(sT + (j >> 3) * 16384 + r * 128 + (((j & 7) ^ ri) << 4) + 4 * q);
          const uint32_t tv = *ta;
          const float d0 = rnd(acc[sl][4 * j + 2 * h]), d1 = rnd(acc[sl][4 * j + 2 * h + 1]);
          const float t0 = bf_lo(tv) - s0.x, t1 = bf_hi(tv) - s1.x;
          const float g = gc[2 * sl + h];
          const float o0 = g * d0 - s0.y - t0 * s0.z, o1 = g * d1 - s1.y - t1 * s1.z;
          ag[h] = fmaf(d0, t0, ag[h]); ag[h] = fmaf(d1, t1, ag[h]);
          abv[h] = fmaf(d0, s0.w, abv[h]); abv[h] = fmaf(d1, s1.w, abv[h]);
          *ta = pack(o0, o1);
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) { sg[2 * sl + h] += ag[h]; sb[2 * sl + h] += abv[h]; }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
                   :: "l"(&p.tm_o), "r"(t_u), "r"(tile * 128), "r"(128 * half) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
                   :: "l"(&p.tm_o), "r"(t_u + 16384), "r"(tile * 128 + 64), "r"(128 * half) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
#if DTL_SKIP   // masked tiles: dt = 0 (the live path's value there: dpr = 0, s1 = s2 = 0, t = 0); no partial terms
  for (int k = cta; k < p.ntile; k += ncta) {
    if (k < live) continue;
    const int tile = tile_of(k);
    for (int e = tid; e < 128 * 16; e += 128) {
      const int c = e >> 4, v = e & 15;
      asm volatile("st.global.cs.v4.b32 [%0], {%1,%1,%1,%1};" :: "l"(p.dt + (size_t)(128 * half + c) * p.M + (size_t)tile * 128 + 8 * v), "r"(0u) : "memory");
    }
  }
#endif
  if (tid == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sg[i] += __shfl_xor_sync(0xffffffffu, sg[i], 1); sg[i] += __shfl_xor_sync(0xffffffffu, sg[i], 2);
    sb[i] += __shfl_xor_sync(0xffffffffu, sb[i], 1); sb[i] += __shfl_xor_sync(0xffffffffu, sb[i], 2);
  }
  // one partial row per CTA: this CTA's 128 channels, zeros in the other half
  if (q == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 128 * half + 64 * (i >> 1) + 16 * warp + ri + 8 * (i & 1);
      p.part[(size_t)blockIdx.x * 512 + c] = sg[i];
      p.part[(size_t)blockIdx.x * 512 + 256 + c] = sb[i];
    }
  }
  {
    const int o = 128 * (1 - half) + tid;
    p.part[(size_t)blockIdx.x * 512 + o] = 0.f;
    p.part[(size_t)blockIdx.x * 512 + 256 + o] = 0.f;
  }
}
""".replace("__MMA128__", _mma128())

PF, TK = 0, 0   # next-tile L2 prefetch / main-loop step of the t tile load


def _smem(ns):
    return ns * 32768 + 32768 + 2048 + 256 + 1024


@T.device_cache
def _kernel(ns, tpf, pf=1, skip=False):
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-DNS={ns}"] + [f"-DDTL_TK={tpf}", f"-DDTL_PF={pf}", f"-DDTL_SKIP={int(skip)}"]
    k = T.load_unit(str(T.compile_text(_SOURCE, flags)), "b200style_dtl").kernel("mw_b200style_dtl_384")
    k.set_max_dynamic_smem(_smem(ns))
    return k


def serves(dpr, tri, wp):
    m = dpr.shape[0]
    return (m % BT == 0 and dpr.shape[1] == D and dpr.is_contiguous() and tri.shape[0] == H and tri.is_contiguous()
            and wp.shape == (D, H) and wp.dtype == torch.bfloat16)


def dt_lnout(aux, wp, dpr, tri, mu, rs, s1, s2, go, dt, dgb, plan=None, length=0):
    """dt = LN_out-backward(wp^T dpr^T) (``lnout_bwd`` of the dt GEMM's output) in one kernel; dgb [2 H] = (dg_o ; db_o) written. plan, length: masked-row skipping (``h100_b200style_mskip``): masked token tiles write dt = 0 only (dg_o / db_o: another
    fp32 summation order of the same nonzero terms)."""
    m = dpr.shape[0]
    wpt = wp.t().contiguous()   # [H][D] K-major A
    nb = num_sms(dpr.device.index)
    part = dpr.new_empty((2 * nb * 2 * H,), dtype=torch.float32)
    fields = [
        I._map(wpt, [64, 128], [D, H], [D * 2]),
        I._map(dpr, [64, BT], [D, m], [D * 2]),
        I._map(tri, [64, 128], [m, H], [m * 2]),
        I._map(dt, [64, 128], [m, H], [m * 2]),
        tri, dpr, mu, rs, s1, s2, go, dt, part, m, m // BT,
        *([plan, length // BT] if plan is not None else []),
    ]
    _kernel(NS, TK, PF, plan is not None).launch((2 * nb, 1, 1), (128, 1, 1), [T._launch_module().Struct(fields)], _smem(NS))
    aux.colsum(part, dgb, 2 * nb, 2 * H)
