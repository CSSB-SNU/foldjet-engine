"""dxn GEMM with the LN_in backward in its epilogue, for the frozen unpadded D256 / hidden 256 TriMul backward (switch ``FJ_TM_DXNLN``, default off).

Unfused (``FJ_TM_MEMBWD`` route): ``dxn[tok, 256] = dcat[tok, 1280] @ wcat[1280, 256]`` for the live tokens (cuBLAS, bf16 output, one round trip
through HBM) then ``h100_b200style_unpad_mlp.lnin_bwd`` (reads dxn, x, dy, writes dx). Here one persistent wgmma kernel: tile = 128 live tokens
of one pair row i (the second tile of a row is clipped by the 3D TMA map: dead keys are zero-filled and not stored), 2 consumer warpgroups
(64 tokens x 256 channels each, m64n256k16, fp32 accumulators in registers) + 1 producer warpgroup (one thread issues the 4-stage TMA ring:
A = the dcat tile, B = the cached K-major transposed weight ``wcat^T``). The epilogue rounds the accumulators to bf16 (the unfused dxn's rounding),
then the LN_in backward o = dy + rstd (g d - mean(g d) - xhat mean(g d xhat)) is done from registers (quad shuffle row sums), x / dy read from
global (their tile rows were prefetched to L2 by the producer), dx written. Per-element arithmetic as ``lnin_bwd``; the per-row sums use another fp32
association (so dx is not bitwise equal to the unfused route, rms vs fp64 is checked in the tests).
"""

import torch

from foldjet_engine.kernels._device import num_sms

from . import _h100_runtime as T
from . import h100_uni_wide_inference as I

D, K = 256, 1280
BM, BK, NS = 128, 64, 4
SA, SB = BM * BK * 2, 256 * BK * 2
SSTAGE = SA + SB


def _mma256():
    regs = ",".join(f"%{i}" for i in range(128))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(128))
    return (
        "DEVI void mma256(float (&d)[128], uint64_t a, uint64_t b, int acc) {\n"
        '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %130, 0;\\n"\n'
        '    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {' + regs + '}, %128, %129, p, 1, 1, 0, 0;\\n}\\n"\n'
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
#ifndef NS
#define NS 4
#endif
#ifndef DX_EPI
#define DX_EPI 1   // 0: timing probe, no x / dy / dx traffic
#endif
#ifndef DX_PF
#define DX_PF 1   // L2 prefetch of the next tile's x / dy rows
#endif
namespace dxl {
DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DEVI uint32_t pack(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI float rnd(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
DEVI uint64_t kdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
DEVI void unpack8(uint4 v, float (&f)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) { f[2 * e] = bf_lo(w[e]); f[2 * e + 1] = bf_hi(w[e]); }
}
DEVI uint4 pack8(const float (&f)[8]) {
  uint4 v;
  v.x = pack(f[0], f[1]); v.y = pack(f[2], f[3]); v.z = pack(f[4], f[5]); v.w = pack(f[6], f[7]);
  return v;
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
DEVI void tma2(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEVI void tma3(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__MMA256__
}  // namespace dxl

struct DxP {
  CUtensorMap tm_a, tm_b;
  const bf *x, *dy; const float2* st; const float* gi; bf* dx;
  int R, Lr, L, tpr, ntile;
};

// grid = persistent CTAs; WG0 producer (thread 0: TMA ring, thread 32: L2 prefetch of the next tile's x / dy), WG1 / WG2 consumers.
extern "C" __global__ void __launch_bounds__(384, 1) mw_dxn_lnin(__grid_constant__ const DxP p) {
  using namespace dxl;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~static_cast<uintptr_t>(1023));
  constexpr int SA_ = 128 * 64 * 2, SB_ = 256 * 64 * 2, SST = SA_ + SB_, NKB = 20;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + NS * SST);   // full[NS], empty[NS]
  const uint32_t s_u = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t b_u = static_cast<uint32_t>(__cvta_generic_to_shared(bars));
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) { mbar_init(b_u + 8 * i, 1); mbar_init(b_u + 8 * (NS + i), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_a) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_b) : "memory");
  }
  __syncthreads();
  if (tid < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid == 0) {
      int it = 0;
      for (int t = blockIdx.x; t < p.ntile; t += gridDim.x) {
        const int i = t / p.tpr, jb = t - i * p.tpr;
#if DX_PF
        {   // x / dy rows of this tile (contiguous in the unpadded [Lr, Lr, 256] tensors) -> L2, ~one tile ahead of the epilogue
          const int n = min(128, p.Lr - jb * 128);
          if (i < p.Lr && n > 0) {
            const size_t off = ((size_t)i * p.Lr + jb * 128) * 512;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(reinterpret_cast<const uint8_t*>(p.x) + off), "r"(n * 512) : "memory");
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(reinterpret_cast<const uint8_t*>(p.dy) + off), "r"(n * 512) : "memory");
          }
        }
#endif
        for (int kb = 0; kb < NKB; ++kb, ++it) {
          const int s = it % NS;
          if (it >= NS) mbar_wait(b_u + 8 * (NS + s), ((it / NS) - 1) & 1);
          mbar_expect(b_u + 8 * s, SST);
          tma3(s_u + s * SST, &p.tm_a, b_u + 8 * s, kb * 64, jb * 128, i);
          tma2(s_u + s * SST + SA_, &p.tm_b, b_u + 8 * s, kb * 64, 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int wg = (tid >> 7) - 1, ct = tid & 127, warp = ct >> 5, lane = tid & 31, q = lane & 3, ri = lane >> 2;
  int it = 0;
  for (int t = blockIdx.x; t < p.ntile; t += gridDim.x) {
    const int i = t / p.tpr, jb = t - i * p.tpr;
    float acc[128];
#pragma unroll 1
    for (int kb = 0; kb < NKB; ++kb, ++it) {
      const int s = it % NS;
      mbar_wait(b_u + 8 * s, (it / NS) & 1);
      const uint32_t a0 = s_u + s * SST + wg * 8192, bb = s_u + s * SST + SA_;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) mma256(acc, kdesc(a0 + k * 32), kdesc(bb + k * 32), kb > 0 || k > 0);
      wg_commit();
      if (kb > 0) {
        wg_wait<1>();
        if (ct == 0) mbar_arrive(b_u + 8 * (NS + (it - 1) % NS));
      }
    }
    wg_wait<0>();
    fence_f(acc);
    if (ct == 0) mbar_arrive(b_u + 8 * (NS + (it - 1) % NS));
#if !DX_EPI
    { float sacc = 0.f;
#pragma unroll
      for (int e = 0; e < 128; ++e) sacc += acc[e];
      if (sacc == 1234.5f) p.dx[0] = __float2bfloat16(sacc); }
    continue;
#endif
    // epilogue: the bf16-rounded accumulators (the unfused dxn) go to a padded smem tile [64 token][256 ch + 8], then a warp per token row does
    // the LN_in backward of lnin_bwd (16-byte loads / stores, 2 rows in flight)
    uint8_t* stg = sm + NS * SST + 256 + wg * (64 * 528);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t* rp = reinterpret_cast<uint32_t*>(stg + (16 * warp + ri + 8 * h) * 528) + q;
#pragma unroll
      for (int jj = 0; jj < 32; ++jj) rp[4 * jj] = pack(acc[4 * jj + 2 * h], acc[4 * jj + 2 * h + 1]);
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    float gg[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) gg[e] = __ldg(p.gi + lane * 8 + e);
#pragma unroll 1
    for (int k0 = 0; k0 < 16; k0 += 2) {
      uint4 vd[2], vx[2], vy[2];
      float mu[2], rs[2];
      bool ok[2];
      size_t u[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int rl = warp + 4 * (k0 + r), j = jb * 128 + 64 * wg + rl;
        ok[r] = j < p.Lr && i < p.Lr;
        u[r] = ((size_t)i * p.Lr + j) * 32 + lane;
        if (ok[r]) {
          const float2 st = p.st[(size_t)i * p.L + j];
          mu[r] = st.x; rs[r] = st.y;
          vd[r] = *reinterpret_cast<const uint4*>(stg + rl * 528 + lane * 16);
          vx[r] = reinterpret_cast<const uint4*>(p.x)[u[r]];
          vy[r] = reinterpret_cast<const uint4*>(p.dy)[u[r]];
        }
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if (!ok[r]) continue;
        float fd[8], fx[8], fy[8], o[8];
        unpack8(vd[r], fd); unpack8(vx[r], fx); unpack8(vy[r], fy);
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float xh = (fx[e] - mu[r]) * rs[r], gd = gg[e] * fd[e];
          a += gd; b = fmaf(gd, xh, b);
        }
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o2); b += __shfl_xor_sync(0xffffffffu, b, o2); }
        a *= (1.f / 256); b *= (1.f / 256);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = fy[e] + rs[r] * (gg[e] * fd[e] - a - (fx[e] - mu[r]) * rs[r] * b);
        reinterpret_cast<uint4*>(p.dx)[u[r]] = pack8(o);
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // the staging tile is rewritten by the next tile
  }
}
""".replace("__MMA256__", _mma256())


def _smem(ns=None):
    return (ns or NSTAGE) * SSTAGE + 256 + 2 * 64 * 528 + 1024


NSTAGE, PF, EPI = 3, True, True   # ring stages, L2 prefetch of x / dy, epilogue (False: timing probe)


@T.device_cache
def _kernel(ns, pf, epi):
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-DNS={ns}", f"-DDX_PF={int(pf)}", f"-DDX_EPI={int(epi)}"]
    k = T.load_unit(str(T.compile_text(_SOURCE, flags)), "unpad_dxnln").kernel("mw_dxn_lnin")
    k.set_max_dynamic_smem(_smem(ns))
    return k


def serves(dcat, wcat_t, x, rows):
    """The shape this kernel is written for: pair 256, K = 1280."""
    return (dcat.shape[1] == K and wcat_t.shape == (D, K) and wcat_t.dtype == torch.bfloat16 and x.shape[-1] == D and x.is_contiguous()
            and dcat.is_contiguous() and rows >= 1)


def dxn_lnin(dcat, wcat_t, x, dy, xs, gi, dx, length, lp, rows):
    """dx = LN_in-backward(dcat[live tokens] @ wcat) in one kernel. dcat [R * Lp, 1280] (padded rows), wcat_t [256, 1280] (K-major weight), x / dy / dx the
    unpadded [Lr, Lr, 256] tensors, xs the saved [R * Lp, 2] (mean, rstd), gi [256] fp32, rows = R (live keys per row = pair rows)."""
    tpr = (rows + BM - 1) // BM
    fields = [
        I._map(dcat, [64, BM, 1], [K, rows, rows], [K * 2, lp * K * 2]),
        I._map(wcat_t, [64, 256], [K, D], [K * 2]),
        x, dy, xs, gi, dx, rows, length, lp, tpr, rows * tpr,
    ]
    nb = min(num_sms(dcat.device.index), rows * tpr)
    _kernel(NSTAGE, PF, EPI).launch((nb, 1, 1), (384, 1, 1), [T._launch_module().Struct(fields)], _smem(NSTAGE))
