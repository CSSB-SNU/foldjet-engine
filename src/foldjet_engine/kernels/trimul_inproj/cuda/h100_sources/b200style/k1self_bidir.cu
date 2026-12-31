// SPDX-License-Identifier: Apache-2.0
// Self-paced Hopper (sm_90a) bidirectional TriMul Forward K1 (D=128, H=256, C_ab=512).
// Built on tmn_kernels.cuh / tmn_ptx.cuh (Anthropic, uplifting-biomolecular-modeling, Apache-2.0; see licenses/THIRD_PARTY_NOTICES.md).
//
// Default schedule (K1SB_NWG=4, K1SB_NST=3, K1SB_BW128=1, K1SB_BAL=1):
//   - 4 self-paced compute warpgroups per CTA (512 threads, 127 regs/thr, 0B spill, no dedicated producer warpgroup).
//   - 24 KB SMEM per warpgroup (96 KB total): 16 KB x stage + 8 KB ab stage -> double-buffered 8 KB [64, 1, 64] TMA ab
//     stores + overlapped x prefetch for the next tile during b=6..7.
//   - 128 KB cooperative weight ring (4 x 32 KB blocks, wgmma m64n128k16, 8 blocks total) reading the 4 row-major weights
//     (wl, wlg, wr, wrg) directly in place (eliminates the weight-pack kernel!).
//   - Wave-balanced tail splitting (K1SB_BAL=1): splits the partial last wave's CTA-rounds across idle SMs (2x or 4x fewer
//     weight blocks on the tail wave) while keeping the full-wave main loop completely branch-free (compile-time NBLK=8).
//   - Hopper PDL (griddepcontrol.wait after prologue weight/affine loads, launch_dependents on last tile) and optional
//     TMA x_n = LN_in(x) save.
#include "tmn_kernels.cuh"
using namespace tmn;
using namespace tmn::sm90;

TMN_DEVI void dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
TMN_DEVI void dep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

#ifndef K1SB_NWG
#define K1SB_NWG 4
#endif
#ifndef K1SB_NST
#define K1SB_NST 3   // 3 = 24 KB/WG (16 KB x + 8 KB ab), 2 = 32 KB/WG (2 x 16 KB), 1 = 16 KB/WG
#endif
#ifndef K1SB_BW128
#define K1SB_BW128 1
#endif
#ifndef K1SB_BAL
#define K1SB_BAL 1
#endif
#ifndef K1SB_NRES
#define K1SB_NRES 0
#endif
#ifndef K1SB_NRING
#define K1SB_NRING 4
#endif
#ifndef K1SB_SAVE_XN
#define K1SB_SAVE_XN 0
#endif
#ifndef K1SB_SAVE_STATS
#define K1SB_SAVE_STATS 0
#endif
#ifndef K1SB_MT
#define K1SB_MT 0   // 0 = fp32 mask (or token mask via pad1==1), 1 = bf16 mask, 2 = bool/uint8 mask
#endif

struct K1ParamsBidir : K1ParamsQ {
  CUtensorMap tm_x;   // 3D x_n store map: dims [128, N, rows], box [64, 64, 1], SW128
};
namespace tmn {
template <> struct k1_has_wq<K1ParamsBidir> { static constexpr bool value = true; };
}

constexpr int NWG = K1SB_NWG, NST_MODE = K1SB_NST, STG = 16384, D = 128, H = 256, KS = 8;
constexpr int WG_BYTES = (NST_MODE == 3) ? 24576 : (NST_MODE * STG);
constexpr int NBAR_X = (NST_MODE == 3) ? 1 : NST_MODE;
constexpr int BW = K1SB_BW128 ? 128 : 64;
constexpr int BLK_BYTES = BW * D * 2;                                    // 16384 (BW=64) or 32768 (BW=128)
constexpr int NBLK = 4 * H / BW;                                         // 16 (BW=64) or 8 (BW=128)
constexpr int NRES = K1SB_NRES, NRING = K1SB_NRING, NSTR = NBLK - NRES;
static_assert(NRES == 0 && NRING >= 2 && NSTR == NBLK, "cooperative ring");

constexpr int W_O = NWG * WG_BYTES;
constexpr int GB_O = W_O + NRING * BLK_BYTES;
constexpr int BAR_O = GB_O + 2 * D * 4;
constexpr int NBAR_TOTAL = NWG * NBAR_X + 2 * NRING;
static_assert(BAR_O + NBAR_TOTAL * 8 <= 232448, "SMEM exceeds sm_90 limit");

TMN_DEVI void load_wblk128(const K1ParamsBidir& p, uint8_t* dst, uint64_t* bar, int b) {
  const int side = (b >= 4) ? 1 : 0;
  const int row = (b & 3) * 64;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kk * 64;
    tma_load_2d(dst + kk * 16384, &p.tm_wq[2 * side + 1], bar, k0, row);
    tma_load_2d(dst + kk * 16384 + 8192, &p.tm_wq[2 * side], bar, k0, row);
  }
}

extern "C" __global__ void __launch_bounds__(NWG * 128, 1)
mw_b200style_k1_self_bidir(__grid_constant__ const K1ParamsBidir p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* const sW = sm + W_O;
  float* const sGamma = reinterpret_cast<float*>(sm + GB_O);
  float* const sBeta = sGamma + D;
  uint64_t* const full = reinterpret_cast<uint64_t*>(sm + BAR_O);        // [NWG * NBAR_X]
  uint64_t* const wfull = full + NWG * NBAR_X;                           // [NRING]
  uint64_t* const wempty = wfull + NRING;                                // [NRING]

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

  // Full waves use the exact strided mapping (bid + wg * gdim + k * NWG * gdim) for optimal L2/HBM bank spreading.
  // Remainder wave (if any) maps cleanly to full_tiles + rem_r + wg * rem_rounds.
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

  // PDL: above, only weights and LayerNorm affine were read.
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
      tma_load_3d(mine + s * STG, &p.tm_z, bar + s, 0, j, i);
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
  const int idx = lane >> 3, rr = lane & 7, chq = 8 * (idx >> 1) + rr;
  const uint32_t sts0 = (uint32_t)chq * 128 + (uint32_t)(((2 * wiw + (idx & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts1 = sts0 + 16 * 128;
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

  float acc[64];

  // =========================================================================
  // Phase 1: Full waves (all NWG warpgroups active, compile-time NBLK = 8)
  // =========================================================================
  for (int k = 0; k < full_waves; ++k) {
    const int t = bid + wg * gdim + k * stride;
    const int s = k % NBAR_X;
    const int i = t / p.tiles_j, j0 = (t % p.tiles_j) * 64;
    uint8_t* const stg = mine + s * STG;
    const uint32_t st_u = smem_u32(stg);
    const int jA = j0 + rowA, jB = j0 + rowB;
    const bool vA = i < NI && jA < p.N, vB = i < NI && jB < p.N;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    // Issue mask load BEFORE mbar_wait so global mask latency overlaps x TMA arrival!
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
        stsm_x4(st_u + kc * 8192 + swz128((uint32_t)xrow, (uint32_t)(kin * 2)), fa[ks][0], fa[ks][1], fa[ks][2], fa[ks][3]);
      }
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);
      if (elect) {
        tma_store_3d(&p.tm_x, stg, 0, j0, i);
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

      uint8_t* dst_ptr;
      if constexpr (NST_MODE == 3) {
        if (b == 0) {
          if (elect && k > 0) tma_store_wait_read<0>();
          named_bar_sync(1 + wg, 128);
          dst_ptr = mine + 16384;
        } else if (b == 1) {
          if (elect && K1SB_SAVE_XN) tma_store_wait_read<1>();
          named_bar_sync(1 + wg, 128);
          dst_ptr = mine;
        } else if (b < 6) {
          if (elect) tma_store_wait_read<1>();
          named_bar_sync(1 + wg, 128);
          dst_ptr = (b & 1) ? mine : (mine + 16384);
        } else if (b == 6) {
          if (elect) {
            tma_store_wait_read<0>();
            if (k + 1 < max_iter) issue_x(k + 1);
          }
          named_bar_sync(1 + wg, 128);
          dst_ptr = mine + 16384;
        } else {
          if (elect) tma_store_wait_read<0>();
          named_bar_sync(1 + wg, 128);
          dst_ptr = mine + 16384;
        }
      } else {
        if (b == 0) {
          if (elect && K1SB_SAVE_XN) tma_store_wait_read<0>();
          named_bar_sync(1 + wg, 128);
        } else if (b >= 2) {
          if (elect) tma_store_wait_read<1>();
          named_bar_sync(1 + wg, 128);
        }
        dst_ptr = stg + (b & 1) * 8192;
      }
      const uint32_t sbuf = smem_u32(dst_ptr);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t pk[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int gq = 4 * h + q;
          float vA0 = acc[4 * gq + 0], vA1 = acc[4 * gq + 1], vB0 = acc[4 * gq + 2], vB1 = acc[4 * gq + 3];
          vA0 = math::gate(vA0, acc[4 * (gq + 8) + 0], mA);
          vA1 = math::gate(vA1, acc[4 * (gq + 8) + 1], mA);
          vB0 = math::gate(vB0, acc[4 * (gq + 8) + 2], mB);
          vB1 = math::gate(vB1, acc[4 * (gq + 8) + 3], mB);
          if (!vA) { vA0 = 0.f; vA1 = 0.f; }
          if (!vB) { vB0 = 0.f; vB1 = 0.f; }
          pk[q][0] = pack_bf16(vA0, vA1);
          pk[q][1] = pack_bf16(vB0, vB1);
        }
        stsm_x4_t(sbuf + (uint32_t)h * 4096u + sts0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
        stsm_x4_t(sbuf + (uint32_t)h * 4096u + sts1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
      }
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);
      if (elect) {
        tma_store_3d(&p.tm_ab, dst_ptr, j0, i, 64 * b);
        tma_store_commit();
      }
      if constexpr (NST_MODE == 2) {
        if (b == 1 && k + 1 < max_iter && k > 0 && elect) {
          tma_store_wait_read<1>();
          issue_x(k + 1);
        }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
    if constexpr (NST_MODE == 1) {
      if (k + 1 < max_iter && elect) {
        tma_store_wait_read<0>();
        issue_x(k + 1);
      }
    }
  }

  // =========================================================================
  // Phase 2: Optional wave-balanced remainder round (split across idle SMs)
  // =========================================================================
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
            stsm_x4(st_u + kc * 8192 + swz128((uint32_t)xrow, (uint32_t)(kin * 2)), fa[ks][0], fa[ks][1], fa[ks][2], fa[ks][3]);
          }
          fence_proxy_async();
          named_bar_sync(1 + wg, 128);
          if (elect) {
            tma_store_3d(&p.tm_x, stg, 0, j0, i);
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

        uint8_t* dst_ptr;
        if constexpr (NST_MODE == 3) {
          if (lb == 0) {
            if (elect && k > 0) tma_store_wait_read<0>();
            named_bar_sync(1 + wg, 128);
            dst_ptr = mine + 16384;
          } else if (lb == 1) {
            if (elect && K1SB_SAVE_XN && emit_side) tma_store_wait_read<1>();
            named_bar_sync(1 + wg, 128);
            dst_ptr = mine;
          } else {
            if (elect) tma_store_wait_read<1>();
            named_bar_sync(1 + wg, 128);
            dst_ptr = (lb & 1) ? mine : (mine + 16384);
          }
        } else {
          if (lb == 0) {
            if (elect && K1SB_SAVE_XN && emit_side) tma_store_wait_read<0>();
            named_bar_sync(1 + wg, 128);
          } else if (lb >= 2) {
            if (elect) tma_store_wait_read<1>();
            named_bar_sync(1 + wg, 128);
          }
          dst_ptr = stg + (lb & 1) * 8192;
        }
        const uint32_t sbuf = smem_u32(dst_ptr);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t pk[4][2];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int gq = 4 * h + q;
            float vA0 = acc[4 * gq + 0], vA1 = acc[4 * gq + 1], vB0 = acc[4 * gq + 2], vB1 = acc[4 * gq + 3];
            vA0 = math::gate(vA0, acc[4 * (gq + 8) + 0], mA);
            vA1 = math::gate(vA1, acc[4 * (gq + 8) + 1], mA);
            vB0 = math::gate(vB0, acc[4 * (gq + 8) + 2], mB);
            vB1 = math::gate(vB1, acc[4 * (gq + 8) + 3], mB);
            if (!vA) { vA0 = 0.f; vA1 = 0.f; }
            if (!vB) { vB0 = 0.f; vB1 = 0.f; }
            pk[q][0] = pack_bf16(vA0, vA1);
            pk[q][1] = pack_bf16(vB0, vB1);
          }
          stsm_x4_t(sbuf + (uint32_t)h * 4096u + sts0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
          stsm_x4_t(sbuf + (uint32_t)h * 4096u + sts1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        }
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
  if (elect) tma_store_wait_all();
  dep_trigger();
}
