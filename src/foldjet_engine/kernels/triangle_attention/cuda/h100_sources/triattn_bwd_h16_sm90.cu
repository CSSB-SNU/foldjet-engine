// Triangle-attention core backward for H100 (sm_90a), D = 32, FP16 operands (q/k/v/dout/sbias), FP16 score accumulator
// (zero bias unpack, ex2.approx.f16x2 = 2x SFU throughput, P^T directly in FP16 A-fragment layout), FP32 dP/dK/dV/dQ/dbias
// accumulation, BF16 dK/dV/dQ outputs and FP32 dbias output.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include "sm90.cuh"
#include "../../../_pdl.cuh"
using namespace sm90;

namespace {
constexpr int D = 32;
inline bool bwd_pdl_on(long S = 128) {
  const char* v = std::getenv("FJE_TRIATTN_BWD_PDL");
  if (v) return !(v[0] == '0' && v[1] == '\0');
  return S <= 768;
}

#define H16_U8(b) "+r"(d[b]), "+r"(d[b + 1]), "+r"(d[b + 2]), "+r"(d[b + 3]), "+r"(d[b + 4]), "+r"(d[b + 5]), "+r"(d[b + 6]), "+r"(d[b + 7])
#define H16_L16 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}"

template <int TB>
__device__ __forceinline__ void mma_h16_rs_n64(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " H16_L16 ", {%16, %17, %18, %19}, %20, p, 1, 1, %22;\n}\n"
               : H16_U8(0), H16_U8(8) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_h16_ss_n64(uint32_t (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " H16_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
               : H16_U8(0), H16_U8(8) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_f16_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 " SM90_L16 ", {%16, %17, %18, %19}, %20, p, 1, 1, %22;\n}\n"
               : SM90_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}

__device__ __forceinline__ uint32_t pack2_h16(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ float2 h2f(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hex2(uint32_t a) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a));
  return r;
}
#ifndef TB_H16_POLY
#define TB_H16_POLY 8
#endif
__device__ __forceinline__ uint32_t hex2_poly(uint32_t x) {
  uint32_t t, jf, f, p, s, r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));                 // -15
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(x), "r"(0x660F660Fu));              // + 1551: rounds x to an integer
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(jf) : "r"(t), "r"(0xE60FE60Fu));             // - 1551 (exact)
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(jf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(0x2B1B2B1Bu), "r"(f), "r"(0x33C433C4u));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x398C398Cu));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
  s = (t << 10) & 0x7C007C00u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(p), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t hex2_hyb(int idx, uint32_t x) {
  if constexpr (TB_H16_POLY == 0) return hex2(x);
  else if constexpr (TB_H16_POLY >= 16) return hex2_poly(x);
  else if constexpr (TB_H16_POLY == 8) return (idx & 1) ? hex2(x) : hex2_poly(x);
  else return (idx < TB_H16_POLY) ? hex2_poly(x) : hex2(x);
}

__device__ __forceinline__ uint64_t l2_pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t l2_pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p)); return p; }
__device__ __forceinline__ void load_2d_h(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void reduce_add_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void reduce_add_3d_h(const void* map, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void store_3d_h(const void* map, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#define LDQ(m, d, bar, c0, c1) do { if (l2h & 1) load_2d_h(m, d, bar, c0, c1, pf_); else load_2d(m, d, bar, c0, c1); } while (0)
}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// dK, dV (FP16 operands, FP16 score accumulator + ex2.approx.f16x2, FP32 dP/dK/dV accumulators, BF16 dK/dV outputs)
namespace kv {
constexpr int BK = 128, BQ = 64, KR = 2, NS = 4, NKV = 2;
constexpr int BTQ = BQ * BK;
constexpr int QT = BQ * D;
constexpr int KT = BK * D;
constexpr int STG = BTQ * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + NS * STG + NKV * KR * 2 * KT * 2 + 256;
static_assert(SMEM <= 232448, "smem");
}  // namespace kv

__global__ void __launch_bounds__(kv::THREADS, 1) triattn_bwd_kv_h16_sm90(
    int N, int H, int S, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DK, __nv_bfloat16* __restrict__ DV, long ldo) {
  using namespace kv;
  const int KTILES = S / BK, QS = S / BQ, NG = (N + KR - 1) / KR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sS = sa(smb), sKV = sS + NS * STG, bar0 = sKV + NKV * KR * 2 * KT * 2;
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BTQ * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sK = [&](int ks, int r) { return sKV + (ks * KR + r) * 2 * KT * 2; };
  auto sV = [&](int ks, int r) { return sK(ks, r) + KT * 2; };
  auto kvf = [&](int ks) { return bar0 + 8 * ks; };
  auto kve = [&](int ks) { return bar0 + 8 * (NKV + ks); };
  auto sf = [&](int s) { return bar0 + 8 * (2 * NKV + s); };
  auto se = [&](int s) { return bar0 + 8 * (2 * NKV + NS + s); };
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sS));
    for (int k = 0; k < NKV; ++k) { bar_init(bars + k, 1); bar_init(bars + NKV + k, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 * NKV + k, 1); bar_init(bars + 2 * NKV + NS + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int t, int& b, int& h, int& kt, int& g) {
    kt = t % KTILES; int r = t / KTILES; h = r % H; r /= H; g = r % NG; b = r / NG;
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
    }
    fjepdl::wait();
    if (tid == 0) {
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
        int b, h, kt, g; decode(t, b, h, kt, g);
        const int ks = lt & 1;
        wait(kve(ks), ((lt >> 1) & 1) ^ 1);
        expect_tx(kvf(ks), KR * 2 * KT * 2);
        for (int r = 0; r < KR; ++r) {
          load_2d(&kmap, sK(ks, r), kvf(ks), h * D, row0(b, g * KR + r) + kt * BK);
          load_2d(&vmap, sV(ks, r), kvf(ks), h * D, row0(b, g * KR + r) + kt * BK);
        }
        for (int s = 0; s < QS; ++s) {
          wait(se(st), ph ^ 1);
          expect_tx(sf(st), STG);
          for (int hh = 0; hh < 2; ++hh) load_2d(&bmap, sBias(st) + hh * BQ * 128, sf(st), kt * BK + hh * 64, (b * H + h) * S + s * BQ);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, N - 1), rw = row0(b, n) + s * BQ;
            load_2d(&qmap, sQr(st, r), sf(st), h * D, rw);
            load_2d(&dmap, sDr(st, r), sf(st), h * D, rw);
            const long li = ((long)(b * N + n) * H + h) * S + s * BQ;
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         :: "r"(sLr(st, r)), "l"(LSE + li), "r"(BQ * 4), "r"(sf(st)) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         :: "r"(sLr(st, r) + BQ * 4), "l"(DELTA + li), "r"(BQ * 4), "r"(sf(st)) : "memory");
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
      fjepdl::trigger();
    }
    return;
  }

  reg_alloc<232>();
  fjepdl::wait();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const uint32_t scl_h2 = pack2_h16(scl, scl);
  float dk[KR][16], dv[KR][16];
  uint32_t st_h[16], dp_h[16];                           // S^T->P^T, dP^T->dS^T (fp16x2)
  uint32_t pa[16], sa_[16];                              // pending sub-step's P^T / dS^T (fp16x2 A fragments)
  int st = 0, ph = 0, mst = 0, kcur = 0;
  int pp_left = 0;
  {
    const int mytasks = (int)blockIdx.x < ntasks ? (ntasks - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    pp_left = mytasks * (QS * KR - 1);
  }
  if (w == 1 && pp_left > 0) named_arrive(1, 256);
#define PPS() named_sync(1 + w, 256)
#define PPA() do { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } while (0)
  auto G = [&](int r) {
    if (r == 0) wait(sf(st), ph);
    const uint32_t bt = sBias(st) + w * BQ * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      const int qr = 16 * i2 + tq;
      uint32_t r4[4];
      ldsm_x4_t(bt + qr * 128 + (((tch) ^ (qr & 7)) << 4), r4);
      st_h[4 * i2 + 0] = r4[0]; st_h[4 * i2 + 1] = r4[1];
      st_h[4 * i2 + 2] = r4[2]; st_h[4 * i2 + 3] = r4[3];
    }
    const uint32_t ak = sK(kcur, r) + (uint32_t)(64 * w * D * 2), av = sV(kcur, r) + (uint32_t)(64 * w * D * 2);
    const uint32_t qo = sQr(st, r);
    wg_fence();
    mma_h16_ss_n64<0, 0>(st_h, desc_k64(ak), desc_k64(qo), 1u);
    mma_h16_ss_n64<0, 0>(st_h, desc_k64(ak + 32), desc_k64(qo + 32), 1u);
    mma_h16_ss_n64<0, 0>(dp_h, desc_k64(av), desc_k64(qo + QT * 2), 0u);
    mma_h16_ss_n64<0, 0>(dp_h, desc_k64(av + 32), desc_k64(qo + QT * 2 + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r) {
    const uint32_t mo = sQr(mst, r);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BQ / 16; ++kk) {
      const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
      mma_f16_rs_n32<1>(dv[r], a, desc_mn64(mo + QT * 2 + kk * 1024, QT * 2), 1u);
    }
    wg_commit();
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BQ / 16; ++kk) {
      const uint32_t c[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
      mma_f16_rs_n32<1>(dk[r], c, desc_mn64(mo + kk * 1024, QT * 2), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const uint32_t lb = sLr(st, r);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 ls = lds64f(lb + (8 * i + 2 * t4) * 4), dl = lds64f(lb + BQ * 4 + (8 * i + 2 * t4) * 4);
      const uint32_t nl = pack2_h16(-ls.x, -ls.y);
      const uint32_t nd = pack2_h16(-dl.x, -dl.y);
      const uint32_t p0 = hex2_hyb(2 * i + 0, hfma2(st_h[2 * i + 0], scl_h2, nl));
      const uint32_t p1 = hex2_hyb(2 * i + 1, hfma2(st_h[2 * i + 1], scl_h2, nl));
      st_h[2 * i + 0] = p0;
      st_h[2 * i + 1] = p1;
      dp_h[2 * i + 0] = hmul2(p0, hadd2(dp_h[2 * i + 0], nd));
      dp_h[2 * i + 1] = hmul2(p1, hadd2(dp_h[2 * i + 1], nd));
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      asm volatile("mov.b32 %0, %1;" : "=r"(pa[i]) : "r"(st_h[i]));
      asm volatile("mov.b32 %0, %1;" : "=r"(sa_[i]) : "r"(dp_h[i]));
    }
  };
  auto release = [&](bool last_row) {
    if (last_row) {
      __syncwarp();
      if (lane == 0) arrive(se(mst));
      if (++mst == NS) mst = 0;
    }
  };
  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
    int b, h, kt, g; decode(t, b, h, kt, g);
    kcur = lt & 1;
    wait(kvf(kcur), (lt >> 1) & 1);
#pragma unroll
    for (int r = 0; r < KR; ++r)
#pragma unroll
      for (int i = 0; i < 16; ++i) { dk[r][i] = 0.f; dv[r][i] = 0.f; }
    G(0);
    wg_wait<0>();
    fence_regs(st_h); fence_regs(dp_h);
    X(0);
    pack();
    for (int s = 0; s < QS; ++s) {
      PPS(); G(1);
      M(0); PPA();
      wg_wait<1>();
      fence_regs(st_h); fence_regs(dp_h);
      if (s == QS - 1) {
        __syncwarp();
        if (lane == 0) arrive(kve(kcur));
      }
      X(1);
      if (++st == NS) { st = 0; ph ^= 1; }
      wg_wait<0>();
      fence_regs(dk[0]); fence_regs(dv[0]);
      release(false);
      pack();
      if (s + 1 < QS) {
        PPS(); G(0);
        M(1); PPA();
        wg_wait<1>();
        fence_regs(st_h); fence_regs(dp_h);
        X(0);
        wg_wait<0>();
        fence_regs(dk[1]); fence_regs(dv[1]);
        release(true);
        pack();
      }
    }
    M(1);
    wg_wait<0>();
    fence_regs(dk[1]); fence_regs(dv[1]); fence_regs(dk[0]); fence_regs(dv[0]);
    release(true);
#pragma unroll
    for (int r = 0; r < KR; ++r) {
      const int n = g * KR + r;
      if (n >= N) continue;
      const long rbase = (long)row0(b, n) + kt * BK + 64 * w + 16 * wi + g8;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t ink[4], inv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ink[i] = pack2(dk[r][4 * i + 2 * hf] * scale, dk[r][4 * i + 2 * hf + 1] * scale);
          inv[i] = pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]);
        }
        const uint4 vk = quad_transpose(ink, lane), vv = quad_transpose(inv, lane);
        const long off = (rbase + 8 * hf) * ldo + h * D + 8 * t4;
        *reinterpret_cast<uint4*>(DK + off) = vk;
        *reinterpret_cast<uint4*>(DV + off) = vv;
      }
    }
  }
}
#undef PPS
#undef PPA

// ---------------------------------------------------------------------------------------------------------------------------------
// dQ and dbias, window kernel (S = 256 .. 512), FP16 operands + FP16 score + ex2.approx.f16x2
namespace qw {
constexpr int BQ = 64, BK = 64, NB = 2, RW = 2, QR = 2 * RW, MAXK = 8;
constexpr int QT = BQ * D * 2, KT = BK * D * 2, BT = BQ * BK * 2, WT = 64 * 64 * 4;
constexpr int THREADS = 384, HEAD = 1024;
constexpr int smem_bytes(int ks, int rn) { return 1024 + HEAD + QR * 2 * QT + NB * BT + 2 * rn * 2 * KT + ks * WT; }
constexpr int ring(int ks) { return ks <= 6 ? 5 : 3; }
static_assert(smem_bytes(6, 5) <= 232448 && smem_bytes(MAXK, 3) <= 232448, "smem");
}  // namespace qw

template <int RN>
__global__ void __launch_bounds__(qw::THREADS, 1) triattn_bwd_qw_h16_sm90(
    int N, int H, int S, int ntasks, int P, int fresh, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DQ, long ldo) {
  using namespace qw;
  const int QTILES = S / BQ, KS = S / BK, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = (sa(raw) + 1023u) & ~1023u;
  constexpr uint32_t OQ = HEAD, OB = OQ + QR * 2 * QT, OKV = OB + NB * BT, OW = OKV + 2 * RN * 2 * KT;
  auto sWin = [&](int j) { return base + OW + j * WT; };
  auto sQ = [&](int w, int r) { return base + OQ + (w * RW + r) * 2 * QT; };
  auto sK = [&](int w, int s) { return base + OKV + (w * RN + s) * 2 * KT; };
  auto bar = [&](int k) { return base + 8 * k; };
  auto qf = [&](int w, int r) { return bar(w * RW + r); };
  auto qe = [&](int w, int r) { return bar(8 + w * RW + r); };
  auto kf = [&](int w, int s) { return bar(16 + w * RN + s); };
  auto ke = [&](int w, int s) { return bar(32 + w * RN + s); };
  auto bf = [&](int s) { return bar(48 + s); };
  auto be = [&](int s) { return bar(50 + s); };
  auto wx = [&](int j) { return bar(56 + j); };
  auto wf = [&](int j) { return bar(64 + j); };
  auto we = [&](int j) { return bar(72 + j); };
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    auto init = [&](uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory"); };
    for (int w = 0; w < 2; ++w) {
      for (int r = 0; r < RW; ++r) { init(qf(w, r), 1); init(qe(w, r), 4); }
      for (int s = 0; s < RN; ++s) { init(kf(w, s), 1); init(ke(w, s), 4); }
    }
    for (int s = 0; s < NB; ++s) { init(bf(s), 1); init(be(s), 8); }
    for (int j = 0; j < KS; ++j) { init(wx(j), 4); init(wf(j), 4); init(we(j), 1); }
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int c, int& b, int& h, int& qt, int& g0, int& g1, int& p) {
    const int tile = c / P; p = c % P;
    qt = tile % QTILES; int r = tile / QTILES; h = r % H; b = r / H;
    g0 = (int)((long)p * NG / P); g1 = (int)((long)(p + 1) * NG / P);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
    }
    fjepdl::wait();
    if (tid == 0) {
      int lg = 0, bs = 0, bph = 0, ks = 0, kph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g, ++lg)
          for (int j = 0; j < KS; ++j) {
            wait(be(bs), bph ^ 1);
            expect_tx(bf(bs), BT);
            load_2d(&bmap, base + OB + bs * BT, bf(bs), j * BK, (b * H + h) * S + qt * BQ);
            if (++bs == NB) { bs = 0; bph ^= 1; }
            for (int r = 0; r < RW; ++r) {
              for (int w = 0; w < 2; ++w) {
                const int rw = row0(b, g * QR + RW * w + r);
                if (j == 0) {
                  wait(qe(w, r), (lg & 1) ^ 1);
                  expect_tx(qf(w, r), 2 * QT);
                  load_2d(&qmap, sQ(w, r), qf(w, r), h * D, rw + qt * BQ);
                  load_2d(&dmap, sQ(w, r) + QT, qf(w, r), h * D, rw + qt * BQ);
                }
                wait(ke(w, ks), kph ^ 1);
                expect_tx(kf(w, ks), 2 * KT);
                load_2d(&kmap, sK(w, ks), kf(w, ks), h * D, rw + j * BK);
                load_2d(&vmap, sK(w, ks) + KT, kf(w, ks), h * D, rw + j * BK);
              }
              if (++ks == RN) { ks = 0; kph ^= 1; }
            }
          }
      }
    } else if (tid == 32) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++u) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        const int rw = (int)((long)p * slabrows + (b * H + h) * S + qt * BQ);
        for (int j = 0; j < KS; ++j) {
          wait(wf(j), u & 1);
          for (int half = 0; half < 2; ++half) {
            const uint32_t src = sWin(j) + half * (WT / 2);
            const int c2 = (j * BK + half * 32) >> 3;
            if (P > 1 || fresh) store_3d(&dbmap, src, 0, rw, c2);
            else reduce_add_3d(&dbmap, src, 0, rw, c2);
          }
          bulk_commit();
          bulk_wait_read<0>();
          arrive(we(j));
        }
      }
      bulk_wait<0>();
      fjepdl::trigger();
    }
    return;
  }

  reg_alloc<232>();
  fjepdl::wait();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t scl_h2 = pack2_h16(scl, scl);
  float dq[RW][16];
  uint32_t nlse_h2[RW][2], ndlt_h2[RW][2], s_h[16], dp_h[16], db_h[16], da[16];
  int y = 0, t = blockIdx.x, u = 0, g = 0, gend = 0, lg = 0;
  bool first = true;
  int lim = 0, plim = 0;
  int off_r = 0, poff_r = 0;
  auto coords = [&]() {
    int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
    const int n = g * QR + RW * w, q0 = qt * BQ + 16 * wi + g8;
    lim = N - n;
    const long li = ((long)(b * N + n) * H + h) * S + q0;
    off_r = (b * N + n) * S + q0;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const long i = li + (long)min(r, lim - 1) * H * S;
      const float l0 = LSE[i], l1 = LSE[i + 8], d0 = DELTA[i], d1 = DELTA[i + 8];
      nlse_h2[r][0] = pack2_h16(-l0, -l0);
      nlse_h2[r][1] = pack2_h16(-l1, -l1);
      ndlt_h2[r][0] = pack2_h16(-d0, -d0);
      ndlt_h2[r][1] = pack2_h16(-d1, -d1);
    }
  };
  auto G = [&](int r) {
    const int yy = y + r, ks = yy % RN, sc = y / RW;
    if (r == 0) wait(bf(sc % NB), (sc / NB) & 1);
    wait(kf(w, ks), (yy / RN) & 1);
    const uint32_t bt = base + OB + (sc % NB) * BT + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      s_h[4 * i2 + 0] = r4[0]; s_h[4 * i2 + 1] = r4[1];
      s_h[4 * i2 + 2] = r4[2]; s_h[4 * i2 + 3] = r4[3];
    }
    const uint32_t aq = sQ(w, r), ak = sK(w, ks);
    wg_fence();
    mma_h16_ss_n64<0, 0>(s_h, desc_k64(aq), desc_k64(ak), 1u);
    mma_h16_ss_n64<0, 0>(s_h, desc_k64(aq + 32), desc_k64(ak + 32), 1u);
    mma_h16_ss_n64<0, 0>(dp_h, desc_k64(aq + QT), desc_k64(ak + KT), 0u);
    mma_h16_ss_n64<0, 0>(dp_h, desc_k64(aq + QT + 32), desc_k64(ak + KT + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r, int ym) {
    const uint32_t ak = sK(w, ym % RN);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_f16_rs_n32<1>(dq[r], a, desc_mn64(ak + kk * 1024, KT), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const uint32_t live_h2 = r < lim ? 0x3C003C00u : 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int hf = i & 1;
      const uint32_t p2 = hex2(hfma2(s_h[i], scl_h2, nlse_h2[r][hf]));
      const uint32_t d2 = hmul2(p2, hadd2(dp_h[i], ndlt_h2[r][hf]));
      dp_h[i] = d2;
      db_h[i] = hfma2(d2, live_h2, db_h[i]);
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(da[i]) : "r"(dp_h[i]));
  };
  auto signal = [&](uint32_t b) { if (lane == 0) arrive(b); };
  auto flush = [&](int j) {
    if (w == 0) wait(wx(j), lg & 1);
    else if (first) wait(we(j), (u & 1) ^ 1);
    const int add = w == 0 || !first;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint32_t addr = sWin(j) + i * 64 * 32 + (16 * wi + g8 + 8 * hf) * 32 + 8 * t4;
        float x0 = 0.f, x1 = 0.f;
        asm volatile("{ .reg .pred p; setp.ne.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n" : "+f"(x0), "+f"(x1) : "r"(addr), "r"(add) : "memory");
        const float2 df = h2f(db_h[2 * i + hf]);
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(x0 + df.x), "f"(x1 + df.y) : "memory");
      }
    const bool done = w == 0 && g + 1 == gend;
    if (done) fence_proxy_async();
    __syncwarp();
    if (w == 1) signal(wx(j));
    else if (done) signal(wf(j));
#pragma unroll
    for (int i = 0; i < 16; ++i) db_h[i] = 0u;
  };
  auto finish = [&](int r, int orow, int hd, bool live) {
    if (live) {
      __nv_bfloat16* dst = DQ + (long)(orow + r * S) * ldo + hd + 8 * t4;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t in[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) in[i] = pack2(dq[r][4 * i + 2 * hf] * scale, dq[r][4 * i + 2 * hf + 1] * scale);
        *reinterpret_cast<uint4*>(dst + 8 * hf * ldo) = quad_transpose(in, lane);
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
  };
  int cur_hd = 0, prev_hd = 0;
  auto set_hd = [&]() { int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p); cur_hd = h * D; };
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) db_h[i] = 0u;
  int left = 0;
  for (int c = t; c < ntasks; c += gridDim.x) { int b, h, qt, g0, g1, p; decode(c, b, h, qt, g0, g1, p); left += g1 - g0; }
  { int b, h, qt, p; decode(t, b, h, qt, g, gend, p); }
  coords(); set_hd();
  wait(qf(w, 0), 0);
  G(0);
  wg_wait<0>();
  fence_regs(s_h); fence_regs(dp_h);
  X(0);
  pack();
  for (; left > 0; --left) {
    for (int j = 0; j < KS; ++j) {
      const bool jl = j == KS - 1;
      if (j == 0) wait(qf(w, 1), lg & 1);
      G(1);
      M(0, y);
      if (j == 0 && lg > 0) finish(1, poff_r, prev_hd, 1 < plim);
      wg_wait<1>();
      fence_regs(s_h); fence_regs(dp_h);
      X(1);
      wg_wait<0>();
      fence_regs(dq[0]);
      __syncwarp();
      signal(ke(w, y % RN));
      if (jl) signal(qe(w, 1));
      pack();
      signal(be((y / RW) % NB));
      flush(j);
      if (jl) {
        if (left == 1) break;
        poff_r = off_r; prev_hd = cur_hd; plim = lim; ++lg; first = false;
        if (++g == gend) { t += gridDim.x; ++u; first = true; int b, h, qt, p; decode(t, b, h, qt, g, gend, p); set_hd(); }
        coords();
        wait(qf(w, 0), lg & 1);
      }
      y += RW;
      G(0);
      M(1, y - 1);
      if (jl) finish(0, poff_r, prev_hd, 0 < plim);
      wg_wait<1>();
      fence_regs(s_h); fence_regs(dp_h);
      X(0);
      wg_wait<0>();
      fence_regs(dq[1]);
      __syncwarp();
      signal(ke(w, (y - 1) % RN));
      if ((jl ? 0 : j + 1) == KS - 1) signal(qe(w, 0));
      pack();
    }
  }
  M(1, y + 1);
  finish(0, off_r, cur_hd, 0 < lim);
  wg_wait<0>();
  fence_regs(dq[1]);
  finish(1, off_r, cur_hd, 1 < lim);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// dQ and dbias for S > 512 (L = 768, 1024, ...), FP16 operands + FP16 score + ex2.approx.f16x2
// QR=8 (keeps dBias TMA reduce-add traffic minimal), NB=4 bias ring, RN=4 KV ring (power-of-2, 0B spill),
// 4-warp decoupled TMA producer (b / w0 / w1 / db), per-(w,r) Q/dO barriers overlapping next-g loads with j=KS-1,
// p-outer CTA order (keeps active dBias slabs <= 26 MB in L2 for L=768) + selective L2 evict_first on Q/dO only (K/V reuse 12x in L2).
namespace q8r {
constexpr int BQ = 64, BK = 64, NB = 4, RW = 4, QR = 2 * RW, RN = 4, NDB = 2;
constexpr int QT = BQ * D * 2, KT = BK * D * 2, BT = BQ * BK * 2, DBT = 64 * 64 * 4;
constexpr int THREADS = 384, HEAD = 1024;
constexpr uint32_t OQ = HEAD, OB = OQ + QR * 2 * QT, OKV = OB + NB * BT, ODB = OKV + 2 * RN * 2 * KT;
constexpr int SMEM = 1024 + (int)(ODB + NDB * DBT);
static_assert(SMEM <= 232448, "q8r smem");
}  // namespace q8r

__global__ void __launch_bounds__(q8r::THREADS, 1) triattn_bwd_q8r_h16_sm90(
    int N, int H, int S, int ntasks, int P, int tiles_per_p, int fresh, int l2h, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DQ, long ldo) {
  using namespace q8r;
  const int QTILES = S / BQ, KS = S / BK, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = (sa(raw) + 1023u) & ~1023u;
  auto sQ = [&](int w, int r) { return base + OQ + (w * RW + r) * 2 * QT; };
  auto sK = [&](int w, int ks) { return base + OKV + (w * RN + ks) * 2 * KT; };
  auto sDB = [&](int sl) { return base + ODB + sl * DBT; };
  auto bar = [&](int k) { return base + 8 * k; };
  auto qf = [&](int w) { return bar(2 + w); };                              // 2..3 (base + 8 + 8*wg, non-negative offset)
  auto qe = [&](int w) { return bar(4 + w); };                              // 4..5
  auto kf = [&](int w, int ks) { return bar(6 + w * RN + ks); };            // 6..13
  auto ke = [&](int w, int ks) { return bar(14 + w * RN + ks); };           // 14..21
  auto bf = [&](int st) { return bar(22 + st); };                           // 22..25
  auto be = [&](int st) { return bar(26 + st); };                           // 26..29
  auto dbx = [&](int sl) { return bar(30 + sl); };                          // 30..31
  auto dbf = [&](int sl) { return bar(32 + sl); };                          // 32..33
  auto dbe = [&](int sl) { return bar(34 + sl); };                          // 34..35
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (base - sa(raw)));
    for (int w = 0; w < 2; ++w) {
      bar_init(bars + 2 + w, 1);
      bar_init(bars + 4 + w, 4);
      for (int s = 0; s < RN; ++s) { bar_init(bars + 6 + w * RN + s, 1); bar_init(bars + 14 + w * RN + s, 4); }
    }
    for (int s = 0; s < NB; ++s) { bar_init(bars + 22 + s, 1); bar_init(bars + 26 + s, 8); }
    for (int s = 0; s < NDB; ++s) { bar_init(bars + 30 + s, 4); bar_init(bars + 32 + s, 4); bar_init(bars + 34 + s, 1); }
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int c, int& b, int& h, int& qt, int& g0, int& g1, int& p) {
    p = c / tiles_per_p;
    const int tile = c - p * tiles_per_p;
    qt = tile % QTILES; int r = tile / QTILES; h = r % H; b = r / H;
    g0 = (int)((long)p * NG / P); g1 = (int)((long)(p + 1) * NG / P);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<48>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
    }
    fjepdl::wait();
    if (tid == 0 || tid == 64) {
      const int pw = tid == 64 ? 1 : 0;
      const uint64_t pf_ = l2_pol_first(); (void)pf_;
      int lt = 0, ks = 0, kph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g, ++lt) {
          wait(qe(pw), (lt & 1) ^ 1);
          expect_tx(qf(pw), RW * 2 * QT);
          for (int r = 0; r < RW; ++r) {
            const int rw = row0(b, g * QR + RW * pw + r);
            LDQ(&qmap, sQ(pw, r), qf(pw), h * D, rw + qt * BQ);
            LDQ(&dmap, sQ(pw, r) + QT, qf(pw), h * D, rw + qt * BQ);
          }
          for (int j = 0; j < KS; ++j) {
            for (int r = 0; r < RW; ++r) {
              const int rw = row0(b, g * QR + RW * pw + r);
              wait(ke(pw, ks), kph ^ 1);
              expect_tx(kf(pw, ks), 2 * KT);
              LDQ(&kmap, sK(pw, ks), kf(pw, ks), h * D, rw + j * BK);
              LDQ(&vmap, sK(pw, ks) + KT, kf(pw, ks), h * D, rw + j * BK);
              if (++ks == RN) { ks = 0; kph ^= 1; }
            }
          }
        }
      }
    } else if (tid == 96) {
      const uint64_t pf_ = l2_pol_first(); (void)pf_;
      int bs = 0, bph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g) {
          for (int j = 0; j < KS; ++j) {
            wait(be(bs), bph ^ 1);
            expect_tx(bf(bs), BT);
            LDQ(&bmap, base + OB + bs * BT, bf(bs), j * BK, (b * H + h) * S + qt * BQ);
            if (++bs == NB) { bs = 0; bph ^= 1; }
          }
        }
      }
    } else if (tid == 32) {
      const uint64_t pl_ = l2_pol_last(); (void)pl_;
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g) {
          for (int j = 0; j < KS; ++j, ++u) {
            const int sl = u & 1;
            wait(dbf(sl), (u >> 1) & 1);
            for (int half = 0; half < 2; ++half) {
              const int c1 = (int)((long)p * slabrows + (b * H + h) * S + qt * BQ), c2 = (j * BK + half * 32) >> 3;
              const uint32_t src = sDB(sl) + half * 64 * 128;
              if ((P > 1 || fresh) && g == g0) {
                if (l2h & 2) store_3d_h(&dbmap, src, 0, c1, c2, pl_);
                else store_3d(&dbmap, src, 0, c1, c2);
              } else {
                if (l2h & 2) reduce_add_3d_h(&dbmap, src, 0, c1, c2, pl_);
                else reduce_add_3d(&dbmap, src, 0, c1, c2);
              }
            }
            bulk_commit();
            bulk_wait_read<0>();
            arrive(dbe(sl));
          }
          if (g == g0) bulk_wait<0>();
        }
      }
      bulk_wait<0>();
      fjepdl::trigger();
    }
    return;
  }

  reg_alloc<224>();
  fjepdl::wait();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t scl_h2 = pack2_h16(scl, scl);
  int dbu = 0, lim = 0;
  float dq[RW][16];
  uint32_t nlse_h2[RW][2], ndlt_h2[RW][2], s_h[16], dp_h[16], db_h[16], da[16];
  int bs = 0, bph = 0, y = 0;
  auto G = [&](int r) {
    const int yy = y + r, ks = yy & (RN - 1);
    if (r == 0) wait(bf(bs), bph);
    wait(kf(w, ks), (yy / RN) & 1);
    const uint32_t bt = base + OB + bs * BT + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      s_h[4 * i2 + 0] = r4[0]; s_h[4 * i2 + 1] = r4[1];
      s_h[4 * i2 + 2] = r4[2]; s_h[4 * i2 + 3] = r4[3];
    }
    const uint32_t aq = sQ(w, r), ak = sK(w, ks);
    wg_fence();
    mma_h16_ss_n64<0, 0>(s_h, desc_k64(aq), desc_k64(ak), 1u);
    mma_h16_ss_n64<0, 0>(s_h, desc_k64(aq + 32), desc_k64(ak + 32), 1u);
    mma_h16_ss_n64<0, 0>(dp_h, desc_k64(aq + QT), desc_k64(ak + KT), 0u);
    mma_h16_ss_n64<0, 0>(dp_h, desc_k64(aq + QT + 32), desc_k64(ak + KT + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r, int ym) {
    const uint32_t ak = sK(w, ym & (RN - 1));
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_f16_rs_n32<1>(dq[r], a, desc_mn64(ak + kk * 1024, KT), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const uint32_t live_h2 = r < lim ? 0x3C003C00u : 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int hf = i & 1;
      const uint32_t p2 = hex2(hfma2(s_h[i], scl_h2, nlse_h2[r][hf]));
      const uint32_t d2 = hmul2(p2, hadd2(dp_h[i], ndlt_h2[r][hf]));
      dp_h[i] = d2;
      db_h[i] = hfma2(d2, live_h2, db_h[i]);
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(da[i]) : "r"(dp_h[i]));
  };
  auto flush = [&]() {
    const int sl = dbu & 1;
    if (w == 1) wait(dbe(sl), ((dbu >> 1) & 1) ^ 1);
    else wait(dbx(sl), (dbu >> 1) & 1);
    const uint32_t sdb = sDB(sl);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * wi + g8 + 8 * hf;
        const uint32_t addr = sdb + (i >> 2) * 64 * 128 + (i & 3) * 64 * 32 + row * 32 + 8 * t4;
        float x = 0.f, y = 0.f;
        asm volatile("{ .reg .pred p; setp.eq.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n" : "+f"(x), "+f"(y) : "r"(addr), "r"(w) : "memory");
        const float2 df = h2f(db_h[2 * i + hf]);
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(x + df.x), "f"(y + df.y) : "memory");
      }
    if (w == 0) fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(w == 1 ? dbx(sl) : dbf(sl));
    ++dbu;
#pragma unroll
    for (int i = 0; i < 16; ++i) db_h[i] = 0u;
  };
  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
    for (int g = g0; g < g1; ++g, ++lt) {
      lim = N - (g * QR + RW * w);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int n = g * QR + RW * w + r;
        const long li = ((long)(b * N + min(n, N - 1)) * H + h) * S + qt * BQ + 16 * wi + g8;
        const float l0 = LSE[li], l1 = LSE[li + 8], d0 = DELTA[li], d1 = DELTA[li + 8];
        nlse_h2[r][0] = pack2_h16(-l0, -l0);
        nlse_h2[r][1] = pack2_h16(-l1, -l1);
        ndlt_h2[r][0] = pack2_h16(-d0, -d0);
        ndlt_h2[r][1] = pack2_h16(-d1, -d1);
#pragma unroll
        for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) db_h[i] = 0u;
      wait(qf(w), lt & 1);
      G(0);
      wg_wait<0>();
      fence_regs(s_h); fence_regs(dp_h);
      X(0);
      pack();
      for (int j = 0; j < KS; ++j) {
#pragma unroll
        for (int r = 1; r < RW; ++r) {
          G(r);
          M(r - 1, y + r - 1);
          wg_wait<1>();
          fence_regs(s_h); fence_regs(dp_h);
          if (j == KS - 1 && r == RW - 1) {
            __syncwarp();
            if (lane == 0) arrive(qe(w));
          }
          X(r);
          wg_wait<0>();
          fence_regs(dq[r - 1]);
          __syncwarp();
          if (lane == 0) arrive(ke(w, (y + r - 1) & (RN - 1)));
          pack();
        }
        if (lane == 0) arrive(be(bs));
        if (++bs == NB) { bs = 0; bph ^= 1; }
        y += RW;
        if (j + 1 < KS) {
          G(0);
          M(RW - 1, y - 1);
          flush();
          wg_wait<1>();
          fence_regs(s_h); fence_regs(dp_h);
          X(0);
          wg_wait<0>();
          fence_regs(dq[RW - 1]);
          __syncwarp();
          if (lane == 0) arrive(ke(w, (y - 1) & (RN - 1)));
          pack();
        }
      }
      M(RW - 1, y - 1);
      flush();
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < RW; ++r) fence_regs(dq[r]);
      __syncwarp();
      if (lane == 0) arrive(ke(w, (y - 1) & (RN - 1)));
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int n = g * QR + RW * w + r;
        if (n >= N) continue;
        const long rbase = (long)row0(b, n) + qt * BQ + 16 * wi + g8;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t in[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) in[i] = pack2(dq[r][4 * i + 2 * hf] * scale, dq[r][4 * i + 2 * hf + 1] * scale);
          const uint4 v = quad_transpose(in, lane);
          *reinterpret_cast<uint4*>(DQ + (rbase + 8 * hf) * ldo + h * D + 8 * t4) = v;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Slab reductions (same exact deterministic kernels as triattn_bwd_sm90.cu)
#define SLAB_LD(p) (l4 ? __ldcs(p) : *(p))
__global__ void __launch_bounds__(256) triattn_slab_sum_h16_kernel(const float4* __restrict__ slab, float4* __restrict__ out, int P, long n4, int l4) {
  fjepdl::wait();
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= n4) { fjepdl::trigger(); return; }
  float4 a = SLAB_LD(&slab[i]);
  int p = 1;
  for (; p + 1 < P; p += 2) {
    const float4 b0 = SLAB_LD(&slab[(long)p * n4 + i]), b1 = SLAB_LD(&slab[(long)(p + 1) * n4 + i]);
    a.x += b0.x; a.y += b0.y; a.z += b0.z; a.w += b0.w;
    a.x += b1.x; a.y += b1.y; a.z += b1.z; a.w += b1.w;
  }
  for (; p < P; ++p) { const float4 b = SLAB_LD(&slab[(long)p * n4 + i]); a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
  out[i] = a;
  fjepdl::trigger();
}

__global__ void __launch_bounds__(256) triattn_slab_sum_add_h16_kernel(const float4* __restrict__ slab, float4* __restrict__ dst, long n4, int P) {
  fjepdl::wait();
  for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < n4; i += (long)gridDim.x * 256) {
    float4 a = slab[i];
    for (int p = 1; p < P; ++p) { const float4 v = slab[p * n4 + i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
    const float4 d = dst[i];
    dst[i] = make_float4(d.x + a.x, d.y + a.y, d.z + a.z, d.w + a.w);
  }
  fjepdl::trigger();
}

__global__ void __launch_bounds__(256) triattn_slab_sum_flip_h16_kernel(const float* __restrict__ slab, float* __restrict__ dst,
                                                                        int P, int BH, int S, int l4, int fresh) {
  fjepdl::wait();
  __shared__ float tile[32][33];
  const int bh = blockIdx.z;
  const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  const long slab_stride = (long)BH * S * S;
  const long base_off = ((long)bh * S + r0) * S + c0;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const long off = base_off + (ty + j) * S + tx;
    float s = l4 ? __ldcs(&slab[off]) : slab[off];
    for (int p = 1; p < P; ++p) s += l4 ? __ldcs(&slab[p * slab_stride + off]) : slab[p * slab_stride + off];
    tile[ty + j][tx] = s;
  }
  __syncthreads();
  float* dp = dst + ((long)bh * S + c0) * S + r0;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const float v = tile[tx][ty + j];
    if (fresh) dp[(ty + j) * S + tx] = v;
    else dp[(ty + j) * S + tx] += v;
  }
  fjepdl::trigger();
}

namespace {
auto bf16p(const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
void check_proj_h16(const torch::Tensor& t, const torch::Tensor& q, const char* what) {
  const long S = q.size(2), N = q.size(1), ld = t.stride(2);
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kHalf && t.sizes() == q.sizes() && t.stride(4) == 1 && t.stride(3) == D &&
              t.stride(1) == S * ld && t.stride(0) == N * S * ld && ld % 8 == 0, what, ": [B, N, S, H, 32] fp16 projection layout");
}
void check_proj_bf16(const torch::Tensor& t, const torch::Tensor& q, const char* what) {
  const long S = q.size(2), N = q.size(1), ld = t.stride(2);
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.sizes() == q.sizes() && t.stride(4) == 1 && t.stride(3) == D &&
              t.stride(1) == S * ld && t.stride(0) == N * S * ld && ld % 8 == 0, what, ": [B, N, S, H, 32] bf16 projection layout");
}
CUtensorMap proj_map_h16(const torch::Tensor& t, uint32_t rows_box, const char* what) {
  const long B = t.size(0), N = t.size(1), S = t.size(2), H = t.size(3);
  return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), (uint64_t)(B * N * S)}, {(uint64_t)t.stride(2)}, {32, rows_box},
                     CU_TENSOR_MAP_SWIZZLE_64B, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2);
}
static long pick_l2h(long want, long P, long B, long H, long S) {
  if (want >= 0) return want;
  return (double)P * B * H * S * S * 4.0 <= 48e6 ? 3 : 0;
}
static void slab_sum(const torch::Tensor& slab, torch::Tensor& dbias, long P, int l4, bool fresh, int sms) {
  const long n4 = dbias.numel() / 4;
  if (fresh) {
    C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(), triattn_slab_sum_h16_kernel, dim3((int)((n4 + 255) / 256)), dim3(256), 0,
                                  at::cuda::getCurrentCUDAStream(),
                                  reinterpret_cast<const float4*>(slab.data_ptr<float>()),
                                  reinterpret_cast<float4*>(dbias.data_ptr<float>()), (int)P, n4, l4));
  } else {
    C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(), triattn_slab_sum_add_h16_kernel, dim3((int)std::min<long>((n4 + 255) / 256, sms * 8)), dim3(256), 0,
                                  at::cuda::getCurrentCUDAStream(),
                                  reinterpret_cast<const float4*>(slab.data_ptr<float>()),
                                  reinterpret_cast<float4*>(dbias.data_ptr<float>()), n4, (int)P));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
static void slab_sum_flip(const torch::Tensor& slab, torch::Tensor& dbias, long P, long B, long H, long S, int l4, bool fresh) {
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(), triattn_slab_sum_flip_h16_kernel,
                                dim3((int)(S / 32), (int)(S / 32), (int)(B * H)), dim3(256), 0,
                                at::cuda::getCurrentCUDAStream(),
                                slab.data_ptr<float>(), dbias.data_ptr<float>(), (int)P, (int)(B * H), (int)S, l4, fresh ? 1 : 0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

std::vector<torch::Tensor> triattn_bwd_kv_h16(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, torch::Tensor dout,
                                              torch::Tensor lse, torch::Tensor delta, double scale, c10::optional<torch::Tensor> dk_dst,
                                              c10::optional<torch::Tensor> dv_dst) {
  check_proj_h16(q, q, "q"); check_proj_h16(k, q, "k"); check_proj_h16(v, q, "v"); check_proj_h16(dout, q, "dout");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % kv::BK == 0, "S % 128 == 0");
  TORCH_CHECK(sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.numel() == B * H * S * S, "sbias fp16 [B, H, S, S]");
  for (const auto* t : {&lse, &delta})
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == B * N * H * S, "lse / delta fp32 [B, N, H, S]");
  auto bf = q.options().dtype(torch::kBFloat16);
  auto dk = dk_dst.has_value() ? *dk_dst : torch::empty({B, N, S, H, D}, bf);
  auto dv = dv_dst.has_value() ? *dv_dst : torch::empty({B, N, S, H, D}, bf);
  check_proj_bf16(dk, q, "dk"); check_proj_bf16(dv, q, "dv");
  TORCH_CHECK(dk.stride(2) == dv.stride(2), "dk / dv: one row stride");
  CUtensorMap qm = proj_map_h16(q, kv::BQ, "q"), dm = proj_map_h16(dout, kv::BQ, "dout"), km = proj_map_h16(k, kv::BK, "k"), vm = proj_map_h16(v, kv::BK, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64},
                               CU_TENSOR_MAP_SWIZZLE_128B, "sbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2);
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_kv_h16_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, kv::SMEM)); attr = true; }
  const long ntasks = B * H * ((N + kv::KR - 1) / kv::KR) * (S / kv::BK);
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), triattn_bwd_kv_h16_sm90, dim3(grid), dim3(kv::THREADS), kv::SMEM,
                                at::cuda::getCurrentCUDAStream(),
                                (int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), (float)scale,
                                qm, dm, km, vm, bm, lse.data_ptr<float>(), delta.data_ptr<float>(),
                                bf16p(dk), bf16p(dv), (long)dk.stride(2)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dk, dv};
}

torch::Tensor triattn_bwd_q_h16(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, torch::Tensor dout, torch::Tensor lse,
                                torch::Tensor delta, double scale, torch::Tensor dbias, c10::optional<torch::Tensor> dq_dst, int64_t slabs,
                                bool fresh, int64_t l2h, bool flip) {
  check_proj_h16(q, q, "q"); check_proj_h16(k, q, "k"); check_proj_h16(v, q, "v"); check_proj_h16(dout, q, "dout");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S >= 256 && S % 128 == 0, "S >= 256, S % 128 == 0");
  TORCH_CHECK(sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.numel() == B * H * S * S, "sbias fp16 [B, H, S, S]");
  TORCH_CHECK(dbias.scalar_type() == torch::kFloat32 && dbias.is_contiguous() && dbias.numel() == B * H * S * S, "dbias fp32 [B, H, S, S]");
  for (const auto* t : {&lse, &delta})
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == B * N * H * S, "lse / delta fp32 [B, N, H, S]");
  auto bf = q.options().dtype(torch::kBFloat16);
  auto dq = dq_dst.has_value() ? *dq_dst : torch::empty({B, N, S, H, D}, bf);
  check_proj_bf16(dq, q, "dq");
  const int sms0 = num_sms(q.device().index());
  if (S / qw::BK <= qw::MAXK) {
    const int KSw = (int)(S / qw::BK), rn = qw::ring(KSw), smem = qw::smem_bytes(KSw, rn);
    const long tiles = B * H * KSw, NGw = (N + qw::QR - 1) / qw::QR;
    long Pw = 1;
    if (slabs > 0) Pw = std::min<long>(slabs, NGw);
    else {
      double best = 1e30;
      for (long pc = 1; pc <= std::min<long>(12, NGw); ++pc) {
        const double span = (double)((tiles * pc + sms0 - 1) / sms0) * (double)((NGw + pc - 1) / pc);
        if (span < 0.97 * best) { best = span; Pw = pc; }
      }
    }
    CUtensorMap qmw = proj_map_h16(q, qw::BQ, "q"), dmw = proj_map_h16(dout, qw::BQ, "dout"), kmw = proj_map_h16(k, qw::BK, "k"), vmw = proj_map_h16(v, qw::BK, "v");
    CUtensorMap bmw = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64},
                                  CU_TENSOR_MAP_SWIZZLE_128B, "sbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2);
    torch::Tensor slabw = (Pw > 1 || flip) ? torch::empty({Pw, B, H, S, S}, dbias.options()) : dbias;
    CUtensorMap dbw = make_map<3>(slabw.data_ptr(), {8, (uint64_t)(Pw * B * H * S), (uint64_t)(S / 8)}, {(uint64_t)S, 8}, {8, 64, 4},
                                  CU_TENSOR_MAP_SWIZZLE_NONE, "dbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
    const long ntw = tiles * Pw;
    auto launch = [&](auto kern) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), kern, dim3((int)std::min<long>(ntw, sms0)), dim3(qw::THREADS), smem,
                                    at::cuda::getCurrentCUDAStream(),
                                    (int)N, (int)H, (int)S, (int)ntw, (int)Pw, (fresh || flip) ? 1 : 0, (long)(B * H * S),
                                    (float)(scale * 1.4426950408889634), (float)scale, qmw, dmw, kmw, vmw, bmw, dbw,
                                    lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2)));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (rn == 5) launch(triattn_bwd_qw_h16_sm90<5>); else launch(triattn_bwd_qw_h16_sm90<3>);
    if (flip) slab_sum_flip(slabw, dbias, Pw, B, H, S, 0, fresh);
    else if (Pw > 1) slab_sum(slabw, dbias, Pw, 0, fresh, sms0);
    return dq;
  }
  CUtensorMap qm8 = proj_map_h16(q, q8r::BQ, "q"), dm8 = proj_map_h16(dout, q8r::BQ, "dout"), km8 = proj_map_h16(k, q8r::BK, "k"), vm8 = proj_map_h16(v, q8r::BK, "v");
  CUtensorMap bm8 = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64},
                                CU_TENSOR_MAP_SWIZZLE_128B, "sbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2);
  const long tiles8 = B * H * (S / q8r::BQ), NG8 = (N + q8r::QR - 1) / q8r::QR;
  long P8 = 1;
  if (slabs > 0) P8 = std::min<long>(slabs, NG8);
  else {
    double best = -1;
    for (long pc = 1; pc <= std::min<long>(8, NG8); ++pc) {
      const long nt = tiles8 * pc, waves = (nt + sms0 - 1) / sms0;
      const double util = (double)nt / (double)(waves * sms0);
      if (util > 1.07 * best) { best = util; P8 = pc; }
    }
  }
  l2h = pick_l2h(l2h, P8, B, H, S);
  torch::Tensor slab8 = (P8 > 1 || flip) ? torch::empty({P8, B, H, S, S}, dbias.options()) : dbias;
  CUtensorMap dbm8 = make_map<3>(slab8.data_ptr(), {8, (uint64_t)(P8 * B * H * S), (uint64_t)(S / 8)}, {(uint64_t)S, 8}, {8, 64, 4},
                                 CU_TENSOR_MAP_SWIZZLE_NONE, "dbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  const long nt8 = tiles8 * P8;
  static bool attr8r = false;
  if (!attr8r) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_q8r_h16_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, q8r::SMEM)); attr8r = true; }
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), triattn_bwd_q8r_h16_sm90, dim3((int)std::min<long>(nt8, sms0)), dim3(q8r::THREADS), q8r::SMEM,
                                at::cuda::getCurrentCUDAStream(),
                                (int)N, (int)H, (int)S, (int)nt8, (int)P8, (int)tiles8, (fresh || flip) ? 1 : 0, (int)l2h, (long)(B * H * S),
                                (float)(scale * 1.4426950408889634), (float)scale, qm8, dm8, km8, vm8, bm8, dbm8,
                                lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (flip) slab_sum_flip(slab8, dbias, P8, B, H, S, (l2h >> 2) & 1, fresh);
  else if (P8 > 1) slab_sum(slab8, dbias, P8, (l2h >> 2) & 1, fresh, sms0);
  return dq;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_bwd_kv_h16", &triattn_bwd_kv_h16, "sm90 FP16-operand triangle-attention backward (key side)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("dout"), py::arg("lse"), py::arg("delta"), py::arg("scale"),
        py::arg("dk_dst") = py::none(), py::arg("dv_dst") = py::none());
  m.def("triattn_bwd_q_h16", &triattn_bwd_q_h16, "sm90 FP16-operand triangle-attention backward (query side)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("dout"), py::arg("lse"), py::arg("delta"), py::arg("scale"),
        py::arg("dbias"), py::arg("dq_dst") = py::none(), py::arg("slabs") = 0, py::arg("fresh") = false, py::arg("l2h") = -1, py::arg("flip") = false);
}
