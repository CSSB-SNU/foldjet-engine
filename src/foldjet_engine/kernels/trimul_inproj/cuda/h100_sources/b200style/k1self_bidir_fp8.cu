// SPDX-License-Identifier: Apache-2.0
// Self-paced Hopper (sm_90a) Direct-FP8 Bidirectional TriMul Forward K1 (D=128, H=256, C_ab=512)
// + TMA 64x64 64B-Swizzled e4m3 Batched Transpose Kernel.
//
// K1 Architecture (exact 1x64 tile geometry of k1self_bidir.cu, 127 regs/thr, 0B spill):
//   - 4 self-paced compute warpgroups per CTA (512 threads), 24 KB SMEM/WG + 128 KB cooperative weight ring.
//   - Emits e4m3 ab8 [512, rows, N] directly via 64B-swizzled [64, 1, 64] TMA stores (4 KB/block = HALF of BF16!).
//   - Total HBM3 write traffic = 302 MB at L=768 (HALF of BF16 K1's 604 MB!).
//   - Per-direction delayed FP32 scaling (lo, li, ro, ri) with in-kernel unscaled amax tracking (4 scalar regs).
#include "tmn_kernels.cuh"
using namespace tmn;
using namespace tmn::sm90;

TMN_DEVI void dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
TMN_DEVI void dep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

#ifndef K1SB_NWG
#define K1SB_NWG 4
#endif
#ifndef K1SB_NST
#define K1SB_NST 3
#endif
#ifndef K1SB_BW128
#define K1SB_BW128 1
#endif
#ifndef K1SB_BAL
#define K1SB_BAL 1
#endif
#ifndef K1SB_NRING
#define K1SB_NRING 4
#endif
#ifndef K1SB_SAVE_XN
#define K1SB_SAVE_XN 1
#endif
#ifndef K1SB_SAVE_STATS
#define K1SB_SAVE_STATS 0
#endif
#ifndef K1SB_MT
#define K1SB_MT 0
#endif

struct K1ParamsBidirFP8 : K1ParamsQ {
  CUtensorMap tm_x;        // 3D x_n store map: dims [128, N, rows], box [64, 64, 1], SW128
  const float* inv_scale;  // [4] fp32: 1/scale for (lo=0, li=1, ro=2, ri=3)
  float* amax;             // [4] fp32: unscaled max |v| per direction (nullable)
};
namespace tmn {
template <> struct k1_has_wq<K1ParamsBidirFP8> { static constexpr bool value = true; };
}

constexpr int NWG = K1SB_NWG, NST_MODE = K1SB_NST, STG = 16384, D = 128, H = 256, KS = 8;
constexpr int WG_BYTES = (NST_MODE == 3) ? 24576 : (NST_MODE * STG);
constexpr int NBAR_X = (NST_MODE == 3) ? 1 : NST_MODE;
constexpr int BW = K1SB_BW128 ? 128 : 64;
constexpr int BLK_BYTES = BW * D * 2;
constexpr int NBLK = 4 * H / BW;
constexpr int NRING = K1SB_NRING;

constexpr int W_O = NWG * WG_BYTES;
constexpr int GB_O = W_O + NRING * BLK_BYTES;
constexpr int BAR_O = GB_O + 2 * D * 4;
constexpr int NBAR_TOTAL = NWG * NBAR_X + 2 * NRING;
static_assert(BAR_O + NBAR_TOTAL * 8 <= 232448, "SMEM exceeds sm_90 limit");

TMN_DEVI void load_wblk128(const K1ParamsBidirFP8& p, uint8_t* dst, uint64_t* bar, int b) {
  const int side = (b >= 4) ? 1 : 0;
  const int row = (b & 3) * 64;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kk * 64;
    tma_load_2d(dst + kk * 16384,        &p.tm_wq[2 * side + 1], bar, k0, row);
    tma_load_2d(dst + kk * 16384 + 8192, &p.tm_wq[2 * side],     bar, k0, row);
  }
}

extern "C" __global__ void __launch_bounds__(NWG * 128, 1)
mw_b200style_k1_self_bidir_fp8(__grid_constant__ const K1ParamsBidirFP8 p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* const sW = sm + W_O;
  float* const sGamma = reinterpret_cast<float*>(sm + GB_O);
  float* const sBeta = sGamma + D;
  uint64_t* const full = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* const wfull = full + NWG * NBAR_X;
  uint64_t* const wempty = wfull + NRING;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), wiw = warp & 3;
  const bool elect = (wiw == 0 && lane == 0);

  const int bid = (int)blockIdx.x, gdim = (int)gridDim.x;
  const int stride = NWG * gdim;
  const int full_waves = p.num_tiles / stride;
  const int full_tiles = full_waves * stride;
  const int rem_tiles = p.num_tiles - full_tiles;
  const int rem_rounds = (rem_tiles + NWG - 1) / NWG;

  int split = 1;
  if constexpr (K1SB_BAL) {
    if (rem_rounds > 0) {
      if (4 * rem_rounds <= gdim) split = 4;
      else if (2 * rem_rounds <= gdim) split = 2;
    }
  }
  const bool has_rem = (rem_rounds > 0) && (bid < split * rem_rounds);
  const int rem_sub = has_rem ? (bid / rem_rounds) : 0;
  const int rem_r = has_rem ? (bid % rem_rounds) : 0;
  const int rem_bper = NBLK / split;
  const int rem_b0 = rem_sub * rem_bper;
  const int max_iter = full_waves + (has_rem ? 1 : 0);
  const int full_str = full_waves * NBLK;
  const int total_str = full_str + (has_rem ? rem_bper : 0);

  auto block_of = [&](int seq) -> int {
    if constexpr (K1SB_BAL) {
      return (seq < full_str) ? (seq & (NBLK - 1)) : (rem_b0 + (seq - full_str));
    } else {
      return seq & (NBLK - 1);
    }
  };

  auto tile_of = [&](int k) -> int {
    if (k < full_waves) return bid + wg * gdim + k * stride;
    return full_tiles + rem_r + wg * rem_rounds;
  };

  if (tid == 0) {
    for (int s = 0; s < NWG * NBAR_X; ++s) mbar_init(full + s, 1);
    for (int s = 0; s < NRING; ++s) {
      mbar_init(wfull + s, 1);
      mbar_init(wempty + s, NWG);
    }
    fence_barrier_init();
    tma_prefetch_desc(&p.tm_z);
    tma_prefetch_desc(&p.tm_ab);
    if constexpr (K1SB_SAVE_XN) tma_prefetch_desc(&p.tm_x);
    k1_prefetch_weights(p);
    const int init_str = total_str < NRING ? total_str : NRING;
    for (int seq = 0; seq < init_str; ++seq) {
      mbar_arrive_expect_tx(wfull + seq, BLK_BYTES);
      load_wblk128(p, sW + seq * BLK_BYTES, wfull + seq, block_of(seq));
    }
  }
  if (tid < D) {
    sGamma[tid] = p.gamma[tid];
    sBeta[tid] = p.beta[tid];
  }
  __syncthreads();

  dep_wait();

  const int NI = k_rows(p.rows, p.N);
  uint8_t* const mine = sm + wg * WG_BYTES;
  uint64_t* const bar = full + wg * NBAR_X;

  auto issue_x = [&](int k) {
    const int t = tile_of(k);
    const int s = k % NBAR_X;
    if (t < p.num_tiles) {
      const int i = t / p.tiles_j, j = (t % p.tiles_j) * 64;
      mbar_arrive_expect_tx(bar + s, STG);
      tma_load_3d(mine + s * STG,        &p.tm_z, bar + s, 0,  j, i);
      tma_load_3d(mine + s * STG + 8192, &p.tm_z, bar + s, 64, j, i);
    } else {
      mbar_arrive(bar + s);
    }
  };
  if (elect) {
    for (int k = 0; k < NBAR_X && k < max_iter; ++k) issue_x(k);
  }

  const uint32_t sW_u = smem_u32(sW);
  const int rowA = 16 * wiw + (lane >> 2), rowB = rowA + 8;
  const int idx = lane >> 3, rr = lane & 7;
  const bool odd = (lane & 4) != 0;
  const int cq = lane & 3;
  const int tpl = 16 * wiw + 2 * (lane >> 3);
  const uint32_t selsend = odd ? 0x6420u : 0x7531u, selkeep = odd ? 0x7531u : 0x6420u;
  const uint32_t selfin0 = odd ? 0x1504u : 0x5140u, selfin1 = odd ? 0x3726u : 0x7362u;
  const uint64_t dw = smem_desc(sW_u, 16, 1024, 1);
  const uint32_t dwlo = (uint32_t)dw, dwhi = (uint32_t)(dw >> 32);

  auto release_and_refill = [&](int seq) {
    if (elect) {
      const int slot = seq % NRING;
      mbar_arrive(wempty + slot);
      if (wg == 0) {
        const int nxt = seq + NRING;
        if (nxt < total_str) {
          mbar_wait(wempty + slot, (seq / NRING) & 1);
          mbar_arrive_expect_tx(wfull + slot, BLK_BYTES);
          load_wblk128(p, sW + slot * BLK_BYTES, wfull + slot, block_of(nxt));
        }
      }
    }
  };

  float f8m0 = 0.f, f8m1 = 0.f, f8m2 = 0.f, f8m3 = 0.f;

  auto store_ab8_64b = [&](float (&acc)[64], uint32_t sbuf, int b, float mA, float mB, bool vA, bool vB) {
    const int dir = b >> 1;
    const float isc = __ldg(p.inv_scale + dir);
    float bmax = 0.f;
    uint32_t px[8];
#pragma unroll
    for (int gq = 0; gq < 8; ++gq) {
      float vA0 = acc[4 * gq + 0], vA1 = acc[4 * gq + 1], vB0 = acc[4 * gq + 2], vB1 = acc[4 * gq + 3];
      vA0 = math::gate(vA0, acc[4 * (gq + 8) + 0], mA);
      vA1 = math::gate(vA1, acc[4 * (gq + 8) + 1], mA);
      vB0 = math::gate(vB0, acc[4 * (gq + 8) + 2], mB);
      vB1 = math::gate(vB1, acc[4 * (gq + 8) + 3], mB);
      if (!vA) { vA0 = 0.f; vA1 = 0.f; }
      if (!vB) { vB0 = 0.f; vB1 = 0.f; }
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(vA0), fabsf(vA1)), fmaxf(fabsf(vB0), fabsf(vB1))));
      unsigned short uA, uB;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(uA) : "f"(vA1 * isc), "f"(vA0 * isc));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(uB) : "f"(vB1 * isc), "f"(vB0 * isc));
      px[gq] = (uint32_t)uA | ((uint32_t)uB << 16);
    }
    if (dir == 0) f8m0 = fmaxf(f8m0, bmax);
    else if (dir == 1) f8m1 = fmaxf(f8m1, bmax);
    else if (dir == 2) f8m2 = fmaxf(f8m2, bmax);
    else f8m3 = fmaxf(f8m3, bmax);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t hbuf = sbuf + (uint32_t)half * 2048u;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t p0 = px[4 * half + 2 * k];
        const uint32_t p1 = px[4 * half + 2 * k + 1];
        const uint32_t snd = __byte_perm(p0, p1, selsend);
        const uint32_t own = __byte_perm(p0, p1, selkeep);
        const uint32_t rcv = __shfl_xor_sync(0xffffffffu, snd, 4);
        const uint32_t f0 = __byte_perm(own, rcv, selfin0);
        const uint32_t f1 = __byte_perm(own, rcv, selfin1);
        const int c0 = 8 * (2 * k) + 2 * cq + (odd ? 1 : 0), c1 = c0 + 8;
        const uint32_t r0 = hbuf + (uint32_t)(c0 * 64 + ((wiw ^ ((c0 >> 1) & 3)) << 4) + (tpl & 15));
        const uint32_t r1 = hbuf + (uint32_t)(c1 * 64 + ((wiw ^ ((c1 >> 1) & 3)) << 4) + (tpl & 15));
        asm volatile("st.shared.b16 [%0], %1;" :: "r"(r0),     "h"((unsigned short)(f0 & 0xffffu)) : "memory");
        asm volatile("st.shared.b16 [%0], %1;" :: "r"(r0 + 8), "h"((unsigned short)(f0 >> 16))     : "memory");
        asm volatile("st.shared.b16 [%0], %1;" :: "r"(r1),     "h"((unsigned short)(f1 & 0xffffu)) : "memory");
        asm volatile("st.shared.b16 [%0], %1;" :: "r"(r1 + 8), "h"((unsigned short)(f1 >> 16))     : "memory");
      }
    }
  };

  float acc[64];

  // Phase 1: Full waves
  for (int k = 0; k < full_waves; ++k) {
    const int t = bid + wg * gdim + k * stride;
    const int s = k % NBAR_X;
    const int i = t / p.tiles_j, j0 = (t % p.tiles_j) * 64;
    uint8_t* const stg = mine + s * STG;
    const uint32_t st_u = smem_u32(stg);
    const int jA = j0 + rowA, jB = j0 + rowB;
    const bool vA = i < NI && jA < p.N, vB = i < NI && jB < p.N;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if (p.mask) k1_mask_rows<K1SB_MT>(p, vA, i, jA, vB, i, jB, mA, mB);

    mbar_wait(bar + s, (k / NBAR_X) & 1);
    uint32_t fa[KS][4];
    load_frag_bf16<KS, 8192>(fa, st_u, 16 * wiw, lane);
    const LnStats st = ln_fragment<KS, false>(fa, sGamma, sBeta, lane, p.eps);

    if constexpr (K1SB_SAVE_STATS) {
      if ((lane & 3) == 0 && p.stats) {
        if (vA) stg64f(p.stats + 2 * ((size_t)i * p.N + jA), st.mA, st.rA);
        if (vB) stg64f(p.stats + 2 * ((size_t)i * p.N + jB), st.mB, st.rB);
      }
    }

    if constexpr (K1SB_SAVE_XN) {
      const int xrow = 16 * wiw + rr + ((idx & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int kc = ks >> 2, kin = (ks & 3) * 16 + ((idx & 2) ? 8 : 0);
        stsm_x4(st_u + kc * 8192 + swz128((uint32_t)xrow, (uint32_t)(kin * 2)),
                fa[ks][0], fa[ks][1], fa[ks][2], fa[ks][3]);
      }
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);
      if (elect) {
        tma_store_3d(&p.tm_x, stg,        0,  j0, i);
        tma_store_3d(&p.tm_x, stg + 8192, 64, j0, i);
        tma_store_commit();
      }
    }

#pragma unroll 1
    for (int b = 0; b < NBLK; ++b) {
      const int seq = k * NBLK + b;
      const int slot = seq % NRING;
      mbar_wait(wfull + slot, (seq / NRING) & 1);
#pragma unroll
      for (int q = 0; q < 64; ++q) asm volatile("" : "=f"(acc[q]));
      fence_regs(acc);
      wgmma_fence();
      mma_group128<2, KS, 0>(acc, fa, dwlo + (uint32_t)slot * (32768u >> 4), dwhi);
      wgmma_commit();
      wgmma_wait<0>();
      fence_regs(acc);
      release_and_refill(seq);

      // 8 KB ab staging at mine+16384 holds TWO 4 KB buffers (mine+16384 and mine+20480)!
      // Completely decoupled from mine+0 (16 KB x/x_n buffer), so x prefetch starts at b=1!
      if (b == 0) {
        if (elect && k > 0) tma_store_wait_read<1>();
        named_bar_sync(1 + wg, 128);
      } else if (b == 1) {
        if (elect) {
          if constexpr (K1SB_SAVE_XN) tma_store_wait_read<1>();
          else if (k > 0) tma_store_wait_read<1>();
          if (k + 1 < max_iter) issue_x(k + 1);
        }
        named_bar_sync(1 + wg, 128);
      } else {
        if (elect) tma_store_wait_read<1>();
        named_bar_sync(1 + wg, 128);
      }
      uint8_t* const dst_ptr = mine + 16384 + (b & 1) * 4096;
      store_ab8_64b(acc, smem_u32(dst_ptr), b, mA, mB, vA, vB);
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);
      if (elect) {
        tma_store_3d(&p.tm_ab, dst_ptr, j0, i, 64 * b);
        tma_store_commit();
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  }

  // Phase 2: Optional wave-balanced remainder round
  if (has_rem) {
    const int k = full_waves;
    const int t = full_tiles + rem_r + wg * rem_rounds;
    const int s = k % NBAR_X;
    const bool emit_side = (rem_sub == 0);
    const int i = t < p.num_tiles ? (t / p.tiles_j) : 0;
    const int j0 = t < p.num_tiles ? ((t % p.tiles_j) * 64) : 0;
    const int jA = j0 + rowA, jB = j0 + rowB;
    const bool vA = t < p.num_tiles && i < NI && jA < p.N;
    const bool vB = t < p.num_tiles && i < NI && jB < p.N;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if (p.mask && t < p.num_tiles) k1_mask_rows<K1SB_MT>(p, vA, i, jA, vB, i, jB, mA, mB);

    mbar_wait(bar + s, (k / NBAR_X) & 1);
    if (t >= p.num_tiles) {
      for (int lb = 0; lb < rem_bper; ++lb) {
        const int seq = full_str + lb;
        mbar_wait(wfull + (seq % NRING), (seq / NRING) & 1);
        release_and_refill(seq);
      }
    } else {
      uint8_t* const stg = mine + s * STG;
      const uint32_t st_u = smem_u32(stg);
      uint32_t fa[KS][4];
      load_frag_bf16<KS, 8192>(fa, st_u, 16 * wiw, lane);
      const LnStats st = ln_fragment<KS, false>(fa, sGamma, sBeta, lane, p.eps);

      if constexpr (K1SB_SAVE_STATS) {
        if (emit_side && (lane & 3) == 0 && p.stats) {
          if (vA) stg64f(p.stats + 2 * ((size_t)i * p.N + jA), st.mA, st.rA);
          if (vB) stg64f(p.stats + 2 * ((size_t)i * p.N + jB), st.mB, st.rB);
        }
      }
      if constexpr (K1SB_SAVE_XN) {
        if (emit_side) {
          const int xrow = 16 * wiw + rr + ((idx & 1) ? 8 : 0);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const int kc = ks >> 2, kin = (ks & 3) * 16 + ((idx & 2) ? 8 : 0);
            stsm_x4(st_u + kc * 8192 + swz128((uint32_t)xrow, (uint32_t)(kin * 2)),
                    fa[ks][0], fa[ks][1], fa[ks][2], fa[ks][3]);
          }
          fence_proxy_async();
          named_bar_sync(1 + wg, 128);
          if (elect) {
            tma_store_3d(&p.tm_x, stg,        0,  j0, i);
            tma_store_3d(&p.tm_x, stg + 8192, 64, j0, i);
            tma_store_commit();
          }
        }
      }

#pragma unroll 1
      for (int lb = 0; lb < rem_bper; ++lb) {
        const int b = rem_b0 + lb;
        const int seq = full_str + lb;
        const int slot = seq % NRING;
        mbar_wait(wfull + slot, (seq / NRING) & 1);
#pragma unroll
        for (int q = 0; q < 64; ++q) asm volatile("" : "=f"(acc[q]));
        fence_regs(acc);
        wgmma_fence();
        mma_group128<2, KS, 0>(acc, fa, dwlo + (uint32_t)slot * (32768u >> 4), dwhi);
        wgmma_commit();
        wgmma_wait<0>();
        fence_regs(acc);
        release_and_refill(seq);

        if (lb == 0) {
          if (elect && k > 0) tma_store_wait_read<1>();
          named_bar_sync(1 + wg, 128);
        } else {
          if (elect) tma_store_wait_read<1>();
          named_bar_sync(1 + wg, 128);
        }
        uint8_t* const dst_ptr = mine + 16384 + (lb & 1) * 4096;
        store_ab8_64b(acc, smem_u32(dst_ptr), b, mA, mB, vA, vB);
        fence_proxy_async();
        named_bar_sync(1 + wg, 128);
        if (elect) {
          tma_store_3d(&p.tm_ab, dst_ptr, j0, i, 64 * b);
          tma_store_commit();
        }
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
    }
  }

  if (p.amax != nullptr) {
    const uint32_t mx0 = __reduce_max_sync(0xffffffffu, __float_as_uint(f8m0));
    const uint32_t mx1 = __reduce_max_sync(0xffffffffu, __float_as_uint(f8m1));
    const uint32_t mx2 = __reduce_max_sync(0xffffffffu, __float_as_uint(f8m2));
    const uint32_t mx3 = __reduce_max_sync(0xffffffffu, __float_as_uint(f8m3));
    if (lane == 0) {
      if (mx0 > 0u) atomicMax(reinterpret_cast<unsigned int*>(p.amax + 0), mx0);
      if (mx1 > 0u) atomicMax(reinterpret_cast<unsigned int*>(p.amax + 1), mx1);
      if (mx2 > 0u) atomicMax(reinterpret_cast<unsigned int*>(p.amax + 2), mx2);
      if (mx3 > 0u) atomicMax(reinterpret_cast<unsigned int*>(p.amax + 3), mx3);
    }
  }
  if (elect) tma_store_wait_all();
  dep_trigger();
}

// =========================================================================
// TMA 64x64 64B-Swizzled Batched e4m3 Transpose (SOL ~3.1 TB/s on H100!)
// Transposes up to 2 disjoint 128-channel slabs (src_c0, src_c1) in 1 launch!
// =========================================================================
struct TransposeTmaParams {
  CUtensorMap tm_src;  // 3D [L, L, C_src] uint8, box [64, 64, 1], SW64B
  CUtensorMap tm_dst;  // 3D [L, L, C_dst] uint8, box [64, 64, 1], SW64B
  int src_c0;          // source channel base for dst_c < 128
  int src_c1;          // source channel base for dst_c >= 128
};

TMN_DEVI uint32_t swz64_u8(int row, int col) {
  return (uint32_t)(row * 64 + (((col >> 4) ^ ((row >> 1) & 3)) << 4) + (col & 15));
}

extern "C" __global__ void __launch_bounds__(128)
transpose_e4m3_tma_kernel(__grid_constant__ const TransposeTmaParams p) {
  __shared__ __align__(128) uint8_t s_in[4096];
  __shared__ __align__(128) uint8_t s_out[4096];
  __shared__ uint64_t bar;

  const int tid = threadIdx.x;
  const int j0 = (int)blockIdx.x * 64;
  const int i0 = (int)blockIdx.y * 64;
  const int dst_c = (int)blockIdx.z;
  const int src_c = (dst_c < 128) ? (p.src_c0 + dst_c) : (p.src_c1 + (dst_c - 128));

  if (tid == 0) {
    mbar_init(&bar, 1);
    fence_barrier_init();
    mbar_arrive_expect_tx(&bar, 4096);
    tma_load_3d(s_in, &p.tm_src, &bar, j0, i0, src_c);
  }
  __syncthreads();
  mbar_wait(&bar, 0);

  const uint32_t in_u = smem_u32(s_in);
  const uint32_t out_u = smem_u32(s_out);

#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int blk = tid + rep * 128;
    const int br = (blk >> 4) * 4;
    const int bc = (blk & 15) * 4;
    uint32_t w0, w1, w2, w3;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w0) : "r"(in_u + swz64_u8(br + 0, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w1) : "r"(in_u + swz64_u8(br + 1, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w2) : "r"(in_u + swz64_u8(br + 2, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w3) : "r"(in_u + swz64_u8(br + 3, bc)));
    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    const uint32_t t0 = __byte_perm(a0, a1, 0x5410u);
    const uint32_t t1 = __byte_perm(a0, a1, 0x7632u);
    const uint32_t t2 = __byte_perm(b0, b1, 0x5410u);
    const uint32_t t3 = __byte_perm(b0, b1, 0x7632u);
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + 0, br)), "r"(t0) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + 1, br)), "r"(t1) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + 2, br)), "r"(t2) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + 3, br)), "r"(t3) : "memory");
  }

  fence_proxy_async();
  __syncthreads();
  if (tid == 0) {
    constexpr uint64_t policy = 0x12F0000000000000ull; // evict_first
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0,{%2,%3,%4}],[%1],%5;"
        :: "l"(&p.tm_dst), "r"(out_u), "r"(i0), "r"(j0), "r"(dst_c), "l"(policy) : "memory");
    tma_store_commit();
    tma_store_wait_all();
  }
}
