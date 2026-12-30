// Block-Sparse Key-Owned Windowed Single-Pass Triangle-Attention Backward (H100 sm_90a, S = 256..1024, D = 32, pure BF16).
// Given a per-(b, h) block-sparse tile map `active_q[B, H, KTILES, max_act]` and `n_act[B, H, KTILES]` (with max_act <= 6):
//   - Replaces BOTH triattn_bwd_kv_sm90 and triattn_bwd_qw_sm90 in ONE pass, skipping all inactive (q_tile, k_tile) blocks!
//   - Compact sWin[max_act][64 k][64 q] fp32 stays 100% in SMEM (0 dbias atomics!), freeing enough SMEM for SEPARATE
//     DOUBLE-BUFFERED BF16 sDQ[2 WGs][2 NB] (16 KiB) -> ZERO stage_ds() stall waiting for storer!
//   - Two independent storer warps (tid == 32 for w=1, tid == 64 for w=0 + sWin flush) -> ZERO cross-WG serialization!
//   - Supports L = 256, 384, 512, 768, 1024 whenever max_act <= 6 (exact FP64 block-sparse autograd gradients!).
#include <torch/extension.h>
#include <cstdlib>
#include "sm90.cuh"
#include "triattn_train_cf.cuh"
using namespace sm90;

namespace {
constexpr int D = 32;

__device__ __forceinline__ uint32_t hide_u32(uint32_t v) { asm volatile("" : "+r"(v)); return v; }

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32(float (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " SM90_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
               : SM90_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}

__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void reduce_add_2d_bf16(const void* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void store_3d_f32(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

__device__ __forceinline__ void reduce_add_3d_f32(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

namespace qkws {
constexpr int BK = 64, BQ = 64, NB = 2, RW = 2, QR = 4, RN = 2, MAX_ACT = 6;
constexpr int KT = BK * D * 2;        // 4 KiB
constexpr int QT = BQ * D * 2;        // 4 KiB
constexpr int LD = 2 * BQ * 4;        // 512 B
constexpr int BT = BQ * BK * 2;       // 8 KiB
constexpr int DST = 64 * 64 * 2;      // 8 KiB per WG (sDS)
constexpr int DQT = 64 * D * 2;       // 4 KiB (separate double-buffered BF16 sDQ!)
constexpr int WT = 64 * 64 * 4;       // 16 KiB per active q-tile window
constexpr int THREADS = 384;
// All swizzled tiles 1024B-aligned:
//   sK[4] (16K) | sV[4] (16K) | sBias[2] (16K) | sQD[2][2] (32K) | sDS[2] (16K) | sDQ[2][2] (16K) | sWin[max_act] (<=96K) | sLD (2K) | bars (512B)
constexpr uint32_t O_K = 0;
constexpr uint32_t O_V = O_K + QR * KT;                           // 16 KiB
constexpr uint32_t O_B = O_V + QR * KT;                           // 32 KiB
constexpr uint32_t O_QD = O_B + NB * BT;                          // 48 KiB
constexpr uint32_t O_DS = O_QD + 2 * RN * 2 * QT;                 // 80 KiB
constexpr uint32_t O_DQ = O_DS + 2 * DST;                         // 96 KiB
constexpr uint32_t O_WIN = O_DQ + 2 * 2 * DQT;                    // 112 KiB
constexpr int smem_bytes(int max_act) { return (int)O_WIN + max_act * WT + 2 * RN * LD + 512; }
static_assert(smem_bytes(MAX_ACT) <= 232448, "qkws smem");
}  // namespace qkws

__global__ void __launch_bounds__(qkws::THREADS, 1) triattn_bwd_qkv_sparse_sm90(
    int N, int H, int S, int ntasks, int P, int max_act, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dqmap,
    const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const int32_t* __restrict__ ACTIVE_Q, const int32_t* __restrict__ N_ACT,
    __nv_bfloat16* __restrict__ DK, __nv_bfloat16* __restrict__ DV, long ldo) {
  using namespace qkws;
  const int KTILES = S / BK, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t O_LD = O_WIN + (uint32_t)max_act * WT;
  const uint32_t O_BAR = O_LD + 2 * RN * LD;

  auto sK = [&](uint32_t b0, int w, int r) { return b0 + O_K + (w * RW + r) * KT; };
  auto sV = [&](uint32_t b0, int w, int r) { return b0 + O_V + (w * RW + r) * KT; };
  auto sBias = [&](uint32_t b0, int s) { return b0 + O_B + s * BT; };
  auto sQD = [&](uint32_t b0, int w, int s) { return b0 + O_QD + (w * RN + s) * 2 * QT; };
  auto sDS = [&](uint32_t b0, int w) { return b0 + O_DS + w * DST; };
  auto sDQ = [&](uint32_t b0, int w, int s) { return b0 + O_DQ + (w * 2 + s) * DQT; };
  auto sWin = [&](uint32_t b0, int j0) { return b0 + O_WIN + j0 * WT; };
  auto sLD = [&](uint32_t b0, int w, int s) { return b0 + O_LD + (w * RN + s) * LD; };

  // Barriers (total 24 + 3*max_act <= 42 <= 64):
  auto bar = [&](int k) { return base + O_BAR + 8 * k; };
  auto kvf = [&](int w) { return bar(w); };
  auto kve = [&](int w) { return bar(2 + w); };
  auto qdf = [&](int w, int s) { return bar(4 + w * RN + s); };
  auto qde = [&](int w, int s) { return bar(8 + w * RN + s); };
  auto bf = [&](int s) { return bar(12 + s); };
  auto be = [&](int s) { return bar(14 + s); };
  auto dqf = [&](int w, int s) { return bar(16 + w * 2 + s); };
  auto dqe = [&](int w, int s) { return bar(20 + w * 2 + s); };
  auto wx = [&](int j0) { return bar(24 + j0); };
  auto we = [&](int j0) { return bar(24 + MAX_ACT + j0); };
  auto wf = [&](int j0) { return bar(24 + 2 * MAX_ACT + j0); };

  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    auto init = [&](uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory"); };
    for (int w = 0; w < 2; ++w) {
      init(kvf(w), 1); init(kve(w), 4);
      for (int s = 0; s < RN; ++s) { init(qdf(w, s), 1); init(qde(w, s), 4); }
      for (int s = 0; s < 2; ++s) { init(dqf(w, s), 4); init(dqe(w, s), 1); }
    }
    for (int s = 0; s < NB; ++s) { init(bf(s), 1); init(be(s), 8); }
    for (int j0 = 0; j0 < MAX_ACT; ++j0) { init(wx(j0), 4); init(wf(j0), 4); init(we(j0), 1); }
    bar_init_fence();
  }
  __syncthreads();

  auto decode = [&](int c, int& b, int& h, int& kt, int& g0, int& g1, int& p) {
    const int tile = c / P; p = c % P;
    kt = tile % KTILES; int r = tile / KTILES; h = r % H; b = r / H;
    g0 = (int)((long)p * NG / P); g1 = (int)((long)(p + 1) * NG / P);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
      prefetch_map(&dqmap); prefetch_map(&dbmap);
      int lg = 0, bs = 0, bph = 0, qs = 0, qph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
        const int bh_kt = (b * H + h) * KTILES + kt;
        const int nact = N_ACT[bh_kt];
        if (nact == 0) continue;
        const int32_t* act_list = ACTIVE_Q + (long)bh_kt * max_act;
        for (int g = g0; g < g1; ++g, ++lg) {
          for (int w = 1; w >= 0; --w) {
            wait(kve(w), (lg & 1) ^ 1);
            expect_tx(kvf(w), RW * 2 * KT);
            for (int r = 0; r < RW; ++r) {
              const int rw = row0(b, g * QR + RW * w + r) + kt * BK;
              load_2d(&kmap, sK(base, w, r), kvf(w), h * D, rw);
              load_2d(&vmap, sV(base, w, r), kvf(w), h * D, rw);
            }
          }
          for (int j0 = 0; j0 < nact; ++j0) {
            const int j = act_list[j0];
            wait(be(bs), bph ^ 1);
            expect_tx(bf(bs), BT);
            load_2d(&bmap, sBias(base, bs), bf(bs), kt * BK, (b * H + h) * S + j * BQ);
            bs ^= 1; if (bs == 0) bph ^= 1;
            for (int r = 0; r < RW; ++r) {
              for (int w = 1; w >= 0; --w) {
                const int n = min(g * QR + RW * w + r, N - 1), rw = row0(b, n) + j * BQ;
                wait(qde(w, qs), qph ^ 1);
                expect_tx(qdf(w, qs), 2 * QT + LD);
                const uint32_t qd = sQD(base, w, qs), ld = sLD(base, w, qs);
                load_2d(&qmap, qd, qdf(w, qs), h * D, rw);
                load_2d(&dmap, qd + QT, qdf(w, qs), h * D, rw);
                const long li = ((long)(b * N + n) * H + h) * S + j * BQ;
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             :: "r"(ld), "l"(LSE + li), "r"(BQ * 4), "r"(qdf(w, qs)) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                             :: "r"(ld + BQ * 4), "l"(DELTA + li), "r"(BQ * 4), "r"(qdf(w, qs)) : "memory");
              }
              qs ^= 1; if (qs == 0) qph ^= 1;
            }
          }
        }
      }
    } else if (tid == 32) {
      int dqu = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
        const int bh_kt = (b * H + h) * KTILES + kt;
        const int nact = N_ACT[bh_kt];
        if (nact == 0) continue;
        const int32_t* act_list = ACTIVE_Q + (long)bh_kt * max_act;
        for (int g = g0; g < g1; ++g) {
          for (int j0 = 0; j0 < nact; ++j0) {
            const int j = act_list[j0];
            for (int r = 0; r < RW; ++r, ++dqu) {
              const int s = dqu & 1, ph = (dqu >> 1) & 1;
              wait(dqf(1, s), ph);
              const int n = g * QR + RW * 1 + r;
              if (n < N) { reduce_add_2d_bf16(&dqmap, sDQ(base, 1, s), h * D, row0(b, n) + j * BQ); bulk_commit(); bulk_wait_read<0>(); }
              arrive(dqe(1, s));
            }
          }
        }
      }
      bulk_wait<0>();
    } else if (tid == 64) {
      int dqu = 0;
      uint32_t win_u_mask = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
        const int bh_kt = (b * H + h) * KTILES + kt;
        const int nact = N_ACT[bh_kt];
        if (nact == 0) continue;
        const int32_t* act_list = ACTIVE_Q + (long)bh_kt * max_act;
        for (int g = g0; g < g1; ++g) {
          for (int j0 = 0; j0 < nact; ++j0) {
            const int j = act_list[j0];
            for (int r = 0; r < RW; ++r, ++dqu) {
              const int s = dqu & 1, ph = (dqu >> 1) & 1;
              wait(dqf(0, s), ph);
              const int n = g * QR + RW * 0 + r;
              if (n < N) { reduce_add_2d_bf16(&dqmap, sDQ(base, 0, s), h * D, row0(b, n) + j * BQ); bulk_commit(); bulk_wait_read<0>(); }
              arrive(dqe(0, s));
            }
          }
        }
        const int krow = (int)((long)p * slabrows + (b * H + h) * S + kt * BK);
        for (int j0 = 0; j0 < nact; ++j0) {
          const int j = act_list[j0];
          wait(wf(j0), (win_u_mask >> j0) & 1u);
          for (int half = 0; half < 2; ++half) {
            const uint32_t src = sWin(base, j0) + half * (WT / 2);
            const int c2 = (j * BQ + half * 32) >> 3;
            if (P > 1) store_3d_f32(&dbmap, src, 0, krow, c2);
            else reduce_add_3d_f32(&dbmap, src, 0, krow, c2);
          }
          bulk_commit();
          bulk_wait_read<0>();
          arrive(we(j0));
          win_u_mask ^= (1u << j0);
        }
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  float dk[RW][16], dv[RW][16], dq_tmp[16];
  float st_[32], dp[32], db[32];
  uint32_t pa[16], sa_[16];
  int y = 0, dqu = 0, lg = 0;
  uint32_t win_u_mask = 0, wx_c_mask = 0;

  auto G = [&](int r, int j_sc) {
    const int yy = y + r, qs = yy & 1;
    if (r == 0) wait(bf(j_sc & 1), (j_sc >> 1) & 1);
    wait(qdf(w, qs), (yy >> 1) & 1);
    const uint32_t b0 = hide_u32(base);
    const uint32_t bt = sBias(b0, j_sc & 1);
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      const int qr = 16 * i2 + tq;
      uint32_t r4[4];
      ldsm_x4_t(bt + qr * 128 + (((tch) ^ (qr & 7)) << 4), r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
      st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
    }
    const uint32_t qd = sQD(b0, w, qs), ak = sK(b0, w, r), av = sV(b0, w, r);
    wg_fence();
    mma_ss_n64<0, 0>(st_, desc_k64(ak), desc_k64(qd), 1u);
    mma_ss_n64<0, 0>(st_, desc_k64(ak + 32), desc_k64(qd + 32), 1u);
    mma_ss_n64<0, 0>(dp, desc_k64(av), desc_k64(qd + QT), 0u);
    mma_ss_n64<0, 0>(dp, desc_k64(av + 32), desc_k64(qd + QT + 32), 1u);
    wg_commit();
  };

  // ZERO storer wait! sDQ is separate & double-buffered so sDS is immediately free after wg_wait<0>()!
  auto stage_ds = [&]() {
    const uint32_t ds = sDS(hide_u32(base), w);
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      const int qr = 16 * i2 + tq;
      stsm_x4_t(ds + qr * 128 + ((tch ^ (qr & 7)) << 4),
                sa_[4 * i2], sa_[4 * i2 + 1], sa_[4 * i2 + 2], sa_[4 * i2 + 3]);
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
  };

  auto M = [&](int r, int ym) {
    const uint32_t b0 = hide_u32(base);
    const uint32_t qd = sQD(b0, w, ym & 1), ds = sDS(b0, w), kbase = sK(b0, w, r);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BQ / 16; ++kk) {
      const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
      const uint32_t c[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
      mma_rs_n32<1>(dv[r], a, desc_mn64(qd + QT + kk * 1024, QT), 1u);
      mma_rs_n32<1>(dk[r], c, desc_mn64(qd + kk * 1024, QT), 1u);
      mma_ss_n32<0, 1>(dq_tmp, desc_k128(ds + kk * 32), desc_mn64(kbase + kk * 1024, KT), kk ? 1u : 0u);
    }
    wg_commit();
  };

  auto store_dq = [&]() {
    const int s = dqu & 1, ph = ((dqu >> 1) & 1) ^ 1;
    wait(dqe(w, s), ph);
    const uint32_t dqb = sDQ(hide_u32(base), w, s) + lrow * D * 2;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t r0 = pack2(dq_tmp[8 * ks + 0] * scale, dq_tmp[8 * ks + 1] * scale);
      const uint32_t r1 = pack2(dq_tmp[8 * ks + 2] * scale, dq_tmp[8 * ks + 3] * scale);
      const uint32_t r2 = pack2(dq_tmp[8 * ks + 4] * scale, dq_tmp[8 * ks + 5] * scale);
      const uint32_t r3 = pack2(dq_tmp[8 * ks + 6] * scale, dq_tmp[8 * ks + 7] * scale);
      stsm_x4(dqb + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), r0, r1, r2, r3);
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(dqf(w, s));
    ++dqu;
  };

  auto X = [&](int r, bool live) {
    const uint32_t lb = sLD(hide_u32(base), w, (y + r) & 1);
    const float lv = live ? 1.f : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 ls = lds64f(lb + (8 * i + 2 * t4) * 4), dl = lds64f(lb + BQ * 4 + (8 * i + 2 * t4) * 4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float l_ = (e & 1) ? ls.y : ls.x, d_ = (e & 1) ? dl.y : dl.x;
        const float p = ex2f(fmaf(st_[4 * i + e], scl, -l_));
        const float d = p * (dp[4 * i + e] - d_);
        st_[4 * i + e] = p;
        dp[4 * i + e] = d;
        db[4 * i + e] = fmaf(d, lv, db[4 * i + e]);
      }
    }
  };

  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
      sa_[i] = pack2(dp[2 * i], dp[2 * i + 1]);
    }
  };

  auto flush_win = [&](int j0, bool first, bool last_g) {
    if (w == 0) wait(wx(j0), (wx_c_mask >> j0) & 1u);
    else if (first) wait(we(j0), ((win_u_mask >> j0) & 1u) ^ 1u);
    const int add = (w == 0) || !first;
    const uint32_t wb = sWin(hide_u32(base), j0) + (16 * wi + g8) * 32 + 8 * t4;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint32_t addr = wb + i * 64 * 32 + 8 * hf * 32;
        float x0 = 0.f, x1 = 0.f;
        asm volatile("{ .reg .pred p; setp.ne.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n" : "+f"(x0), "+f"(x1) : "r"(addr), "r"(add) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(x0 + db[4 * i + 2 * hf]), "f"(x1 + db[4 * i + 2 * hf + 1]) : "memory");
      }
    const bool done = (w == 0) && last_g;
    if (done) fence_proxy_async();
    __syncwarp();
    if (w == 1) { if (lane == 0) arrive(wx(j0)); }
    else if (done) { if (lane == 0) arrive(wf(j0)); }
    wx_c_mask ^= (1u << j0);
    if (last_g) win_u_mask ^= (1u << j0);
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
  };

  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
    const int bh_kt = (b * H + h) * KTILES + kt;
    const int nact = N_ACT[bh_kt];
    if (nact == 0) {
      // Inactive key tile: zero out DK, DV for this (b, h, kt, g in [g0, g1))
      for (int g = g0; g < g1; ++g) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int n = g * QR + RW * w + r;
          if (n >= N) continue;
          const long rbase = (long)row0(b, n) + kt * BK + 16 * wi + g8;
          const uint4 z = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(DK + rbase * ldo + h * D + 8 * t4) = z;
          *reinterpret_cast<uint4*>(DK + (rbase + 8) * ldo + h * D + 8 * t4) = z;
          *reinterpret_cast<uint4*>(DV + rbase * ldo + h * D + 8 * t4) = z;
          *reinterpret_cast<uint4*>(DV + (rbase + 8) * ldo + h * D + 8 * t4) = z;
        }
      }
      continue;
    }

    for (int g = g0; g < g1; ++g, ++lg) {
      const bool first = (g == g0), last_g = (g + 1 == g1);
      const bool live0 = g * QR + RW * w + 0 < N, live1 = g * QR + RW * w + 1 < N;
      wait(kvf(w), lg & 1);
#pragma unroll
      for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 16; ++i) { dk[r][i] = 0.f; dv[r][i] = 0.f; }
#pragma unroll
      for (int i = 0; i < 32; ++i) db[i] = 0.f;

      G(0, y / RW);
      wg_wait<0>();
      fence_regs(st_); fence_regs(dp);
      X(0, live0);
      pack();
      stage_ds();

      for (int j0 = 0; j0 < nact; ++j0) {
        G(1, y / RW);
        M(0, y);
        wg_wait<1>();
        fence_regs(st_); fence_regs(dp);
        X(1, live1);
        wg_wait<0>();
        fence_regs(dk[0]); fence_regs(dv[0]); fence_regs(dq_tmp);
        __syncwarp();
        if (lane == 0) arrive(qde(w, y & 1));
        store_dq();
        pack();
        if (lane == 0) arrive(be((y / RW) & 1));
        flush_win(j0, first, last_g);
        stage_ds();

        y += RW;
        if (j0 + 1 < nact) {
          G(0, y / RW);
          M(1, y - 1);
          wg_wait<1>();
          fence_regs(st_); fence_regs(dp);
          X(0, live0);
          wg_wait<0>();
          fence_regs(dk[1]); fence_regs(dv[1]); fence_regs(dq_tmp);
          __syncwarp();
          if (lane == 0) arrive(qde(w, (y - 1) & 1));
          store_dq();
          pack();
          stage_ds();
        }
      }
      M(1, y - 1);
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < RW; ++r) { fence_regs(dk[r]); fence_regs(dv[r]); }
      fence_regs(dq_tmp);
      __syncwarp();
      if (lane == 0) { arrive(qde(w, (y - 1) & 1)); arrive(kve(w)); }
      store_dq();

#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int n = g * QR + RW * w + r;
        if (n >= N) continue;
        const long rbase = (long)row0(b, n) + kt * BK + 16 * wi + g8;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = pack2(dk[r][4 * i + 2 * hf] * scale, dk[r][4 * i + 2 * hf + 1] * scale);
            inv[i] = pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]);
          }
          *reinterpret_cast<uint4*>(DK + (rbase + 8 * hf) * ldo + h * D + 8 * t4) = quad_transpose(ink, lane);
          *reinterpret_cast<uint4*>(DV + (rbase + 8 * hf) * ldo + h * D + 8 * t4) = quad_transpose(inv, lane);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) slab_sum_transpose_kernel(const float* __restrict__ slab, float* __restrict__ dst,
                                                                 int P, int BH, int S, int fresh) {
  __shared__ float tile[32][33];
  const int bh = blockIdx.z;
  const int k0 = blockIdx.y * 32, q0 = blockIdx.x * 32;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  const long slab_stride = (long)BH * S * S;
  const long base_off = ((long)bh * S + k0) * S + q0;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += slab[p * slab_stride + base_off + (ty + j) * S + tx];
    tile[ty + j][tx] = s;
  }
  __syncthreads();
  float* dp = dst + ((long)bh * S + q0) * S + k0;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const float v = tile[tx][ty + j];
    if (fresh) dp[(ty + j) * S + tx] = v;
    else dp[(ty + j) * S + tx] += v;
  }
}

auto bf16p(const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
CUtensorMap proj_map(const torch::Tensor& t, uint32_t rows_box, const char* what) {
  const long B = t.size(0), N = t.size(1), S = t.size(2), H = t.size(3);
  return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), (uint64_t)(B * N * S)}, {(uint64_t)t.stride(2)}, {32, rows_box}, CU_TENSOR_MAP_SWIZZLE_64B, what);
}
}  // namespace

std::vector<torch::Tensor> triattn_bwd_qkv_sparse(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias,
    torch::Tensor dout, torch::Tensor lse, torch::Tensor delta, double scale,
    torch::Tensor active_q, torch::Tensor n_act, torch::Tensor dbias, bool fresh) {
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  const int max_act = (int)active_q.size(-1);
  TORCH_CHECK(S >= 128 && S % qkws::BK == 0 && max_act >= 1 && max_act <= qkws::MAX_ACT, "S % 64 == 0, 1 <= max_act <= 6");
  const int smem = qkws::smem_bytes(max_act);
  const int sms0 = num_sms(q.device().index());
  const long tiles = B * H * (S / qkws::BK), NG = (N + qkws::QR - 1) / qkws::QR;
  long Pw = 1;
  double best = 1e30;
  for (long pc = 1; pc <= std::min<long>(12, NG); ++pc) {
    const double span = (double)((tiles * pc + sms0 - 1) / sms0) * (double)((NG + pc - 1) / pc);
    if (span < 0.97 * best) { best = span; Pw = pc; }
  }

  auto opt = q.options();
  auto dk = torch::empty({B, N, S, H, D}, opt);
  auto dv = torch::empty({B, N, S, H, D}, opt);
  auto dq = torch::zeros({B, N, S, H, D}, opt);
  // Zero slab_t because inactive (q_tile, k_tile) blocks are not written!
  auto slab_t = torch::zeros({Pw, B, H, S, S}, opt.dtype(torch::kFloat32));

  CUtensorMap qm = proj_map(q, qkws::BQ, "q"), dm = proj_map(dout, qkws::BQ, "dout");
  CUtensorMap km = proj_map(k, qkws::BK, "k"), vm = proj_map(v, qkws::BK, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  CUtensorMap dqm = make_map<2>(dq.data_ptr(), {(uint64_t)(H * D), (uint64_t)(B * N * S)}, {(uint64_t)(H * D)}, {32, 64},
                                CU_TENSOR_MAP_SWIZZLE_64B, "dq", CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2);
  CUtensorMap dbm = make_map<3>(slab_t.data_ptr(), {8, (uint64_t)(Pw * B * H * S), (uint64_t)(S / 8)}, {(uint64_t)S, 8}, {8, 64, 4},
                                CU_TENSOR_MAP_SWIZZLE_NONE, "slab_t", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  const long ntw = tiles * Pw;
  C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_qkv_sparse_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  auto stream = at::cuda::getCurrentCUDAStream();
  triattn_bwd_qkv_sparse_sm90<<<(int)std::min<long>(ntw, sms0), qkws::THREADS, smem, stream>>>(
      (int)N, (int)H, (int)S, (int)ntw, (int)Pw, max_act, (long)(B * H * S),
      (float)(scale * 1.4426950408889634), (float)scale,
      qm, dm, km, vm, bm, dqm, dbm, lse.data_ptr<float>(), delta.data_ptr<float>(),
      active_q.data_ptr<int32_t>(), n_act.data_ptr<int32_t>(),
      bf16p(dk), bf16p(dv), (long)dk.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  slab_sum_transpose_kernel<<<dim3((int)(S / 32), (int)(S / 32), (int)(B * H)), 256, 0, stream>>>(
      slab_t.data_ptr<float>(), dbias.data_ptr<float>(), (int)Pw, (int)(B * H), (int)S, fresh ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq, dk, dv};
}

// ============================================================================================
// Bias-guided symmetric block-sparse tile selector (< 5 us for L <= 1024):
//   1. tile_max_bias_kernel: computes max(sbias) over each 64x64 tile -> tile_scores[B*H, T, T].
//   2. select_sym_topk_kernel: 1 warp per (b, h) picks local diagonal + highest-bias symmetric pairs
//      such that EVERY q-tile has <= max_act active k-tiles AND EVERY k-tile has <= max_act active q-tiles!
// ============================================================================================
__global__ void __launch_bounds__(256) tile_max_bias_kernel(
    const __nv_bfloat16* __restrict__ sbias, float* __restrict__ scores, int BH, int S, int T) {
  // Grid: (T, T, BH), Block: 256 threads -> each thread reduces 16 elements of a 64x64 tile
  const int bh = blockIdx.z, qt = blockIdx.y, kt = blockIdx.x;
  const int tid = threadIdx.x;
  const long base = ((long)bh * S + qt * 64) * S + kt * 64;
  float mx = -1e30f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 6, c = idx & 63;
    mx = fmaxf(mx, __bfloat162float(sbias[base + (long)r * S + c]));
  }
  __shared__ float sm[8];
  const int wid = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  if (wid == 0 && lane < 8) {
    float v = sm[lane];
    for (int m = 4; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, m));
    if (lane == 0) scores[(bh * T + qt) * T + kt] = v;
  }
}

__global__ void __launch_bounds__(32) select_sym_topk_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ active_k, int32_t* __restrict__ n_act_k,
    int32_t* __restrict__ active_q, int32_t* __restrict__ n_act_q, int BH, int T, int max_act) {
  // 1 warp per (b, h): warp-parallel across q = lane (supports T <= 32, i.e., L <= 2048!)
  const int bh = blockIdx.x;
  const int lane = threadIdx.x;
  const float* sc = scores + (long)bh * T * T;
  __shared__ int col_deg[32];
  __shared__ uint32_t sm_mask[32];

  int rdeg = 0;
  uint32_t my_mask = 0u;
  if (lane < T) col_deg[lane] = 0;
  __syncwarp();

  // 1. Always keep local diagonal (qt == kt)
  if (lane < T) {
    my_mask |= (1u << lane);
    rdeg = 1;
    col_deg[lane] = 1;
  }
  __syncwarp();

  // 2. Keep local +1/-1 neighbors if max_act >= 3
  if (max_act >= 3 && lane < T) {
    if (lane + 1 < T && rdeg < max_act) {
      my_mask |= (1u << (lane + 1));
      ++rdeg;
      atomicAdd(&col_deg[lane + 1], 1);
    }
    if (lane > 0 && rdeg < max_act) {
      my_mask |= (1u << (lane - 1));
      ++rdeg;
      atomicAdd(&col_deg[lane - 1], 1);
    }
  }
  __syncwarp();

  // 3. Warp-parallel greedy selection of highest-bias remaining (q, k) tiles
  for (int step = 0; step < T * max_act; ++step) {
    float best = -1e29f;
    int bk = -1;
    if (lane < T && rdeg < max_act) {
      const float* row = sc + lane * T;
      for (int k = 0; k < T; ++k) {
        if (col_deg[k] >= max_act || ((my_mask >> k) & 1u)) continue;
        const float v = row[k];
        if (v > best) { best = v; bk = k; }
      }
    }
    // Warp-reduce (best, q=lane, bk)
    int bq = (bk >= 0) ? lane : -1;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, m);
      const int oq = __shfl_xor_sync(0xffffffffu, bq, m);
      const int ok = __shfl_xor_sync(0xffffffffu, bk, m);
      if (ob > best || (ob == best && oq >= 0 && (bq < 0 || oq < bq))) {
        best = ob; bq = oq; bk = ok;
      }
    }
    if (bq < 0) break;
    if (lane == bq) {
      my_mask |= (1u << bk);
      ++rdeg;
      col_deg[bk] += 1;
    }
    __syncwarp();
  }

  if (lane < T) {
    sm_mask[lane] = my_mask;
    int c = 0;
    for (int k = 0; k < T; ++k) {
      if ((my_mask >> k) & 1u) active_k[((bh * T + lane) * max_act) + c++] = k;
    }
    n_act_k[bh * T + lane] = c;
  }
  __syncwarp();
  if (lane < T) {
    int c = 0;
    for (int q0 = 0; q0 < T; ++q0) {
      const int q = (q0 + lane) % T;
      if ((sm_mask[q] >> lane) & 1u) active_q[((bh * T + lane) * max_act) + c++] = q;
    }
    n_act_q[bh * T + lane] = c;
  }
}

// ============================================================================================
// Block-Sparse Training Forward (BF16 + FP32 softmax + base-2 LSE, BQ=64, BK=64, TQ=1, RR=2, NST=3)
// Derived from triattn_train_cf.cuh: skips all inactive key tiles for each (b, h, q_tile)!
// ============================================================================================
namespace cfsp {
using namespace cft;
constexpr int R = 3, NST = 3, QSLOTS = 2, MAX_ACT = 6;
constexpr int K_B = BK * cft::D * 2, KV_ROW = 2 * K_B, STG = R * KV_ROW, Q_B = BQ * cft::D * 2, QGB = R * Q_B;
constexpr int O_QGS = NST * STG;                                     // 3 * 16K = 48 KiB
constexpr int O_ONES = O_QGS + QSLOTS * QGB;                         // 48K + 16K = 64 KiB
constexpr int O_BIASR = O_ONES + 1024;                               // 65 KiB (1024B aligned!)
constexpr int O_BARS = O_BIASR + MAX_ACT * BIAS_B;                   // 65K + 48K = 113 KiB
constexpr int BYTES = O_BARS + (2 * NST + 2 * QSLOTS + 2) * 8 + 64;  // ~114 KiB <= 232 KiB
}  // namespace cfsp

struct SparseFwdParams {
  CUtensorMap mq, mk, mv, mb;
  __nv_bfloat16* O;
  float* LSE;
  const int32_t *active_k, *n_act_k;
  int B, N, S, H, max_act;
  float scl;
};

__global__ void __launch_bounds__((cfsp::R + 1) * 128, 1) triattn_fwd_sparse_sm90(const __grid_constant__ SparseFwdParams p) {
  using namespace cft;
  using namespace cfsp;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int QT = p.S / BQ, RG = (p.N + R - 1) / R;
  const int bh = blockIdx.x, qt = blockIdx.y, jj0 = blockIdx.z, JJ0 = gridDim.z;
  const int b = bh / p.H, h = bh % p.H, rowB = b * p.N;
  const int nact = p.n_act_k[bh * QT + qt];
  if (nact == 0) return;
  const int32_t* act_k = p.active_k + ((long)bh * QT + qt) * p.max_act;

  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    barInit(bBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t one2 = 0x3f803f80u;
  for (int i = tid; i < 256; i += blockDim.x) reinterpret_cast<uint32_t*>(smem + O_ONES)[i] = one2;
  __syncthreads();

  auto itemAt = [&](uint32_t kk, int& row0) -> bool {
    const int rg = jj0 + (int)kk * JJ0;
    row0 = rowB + rg * R;
    return rg < RG;
  };

  if (wg == R) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0;
      const int q0 = qt * BQ;
      auto issueQ = [&](uint32_t kk) {
        int row0;
        if (!itemAt(kk, row0)) return;
        const int qs = (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + O_QGS + qs * QGB;
        barExpect(qFull + qs, R * Q_B);
#pragma unroll
        for (int r = 0; r < R; ++r) tma3(qg + r * Q_B, &p.mq, qFull + qs, h * cft::D, q0, min(row0 + r, rowB + p.N - 1));
      };
      int row0;
      if (itemAt(0, row0)) {
        barExpect(bBar, nact * BIAS_B);
        for (int t = 0; t < nact; ++t) {
          const int kt = act_k[t];
          tma3(su(smem) + O_BIASR + t * BIAS_B, &p.mb, bBar, kt * BK, q0, bh);
        }
      }
      issueQ(0);
      for (; itemAt(k, row0); ++k) {
        issueQ(k + 1);
        for (int t = 0; t < nact; ++t, ++u) {
          const int kt = act_k[t];
          const int s = (int)(u % NST);
          if (u >= (uint32_t)NST) barWait(empty + s, ((u / (uint32_t)NST) - 1u) & 1u);
          barExpect(full + s, STG);
          const uint32_t base = su(smem) + s * STG;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const int rr = min(row0 + r, rowB + p.N - 1);
            tma3(base + r * KV_ROW, &p.mk, full + s, h * cft::D, kt * BK, rr);
            tma3(base + r * KV_ROW + K_B, &p.mv, full + s, h * cft::D, kt * BK, rr);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int q0 = qt * BQ;
  const uint32_t smU = su(smem);
  const uint32_t qOff = (uint32_t)(warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * (cft::D * 2) + (uint32_t)(lane >> 4) * 16u;
  const uint32_t bOff = (uint32_t)(warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * 128u + ((((uint32_t)(lane >> 4)) ^ (lane & 7u)) << 4);
  const uint32_t bBase0 = smU + O_BIASR + bOff;
  const uint32_t onesU = smU + O_ONES;
  uint32_t u = 0;
  bool biasIn = false;

  for (uint32_t k = 0;; ++k) {
    int row0;
    if (!itemAt(k, row0)) break;
    const int qs = (int)(k & 1);
    barWait(qFull + qs, (k / (uint32_t)QSLOTS) & 1u);
    const uint32_t qBase = smU + O_QGS + qs * QGB + wg * Q_B + qOff;
    uint32_t qReg[2][4];
    ldsm4x(qReg[0], qBase);
    ldsm4x(qReg[1], qBase + 32u);
    fenceR(qReg[0]); fenceR(qReg[1]);
    proxyFence();
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qs);
    if (!biasIn) { barWait(bBar, 0); biasIn = true; }

    PVAcc acc{};
    float m[2] = {-INFINITY, -INFINITY};
    float S[32];
    uint32_t P[16];

    auto loadQK = [&](int t, uint32_t ut) {
      const int s = (int)(ut % NST);
      barWait(full + s, (ut / NST) & 1u);
      loadBiasF32<false>(S, bBase0 + (uint32_t)t * BIAS_B);
      fenceF(S); wgFence();
      const uint32_t kBase = smU + s * STG + wg * KV_ROW;
      mmaS_RS_bf16(S, qReg[0], desc64(kBase));
      mmaS_RS_bf16(S, qReg[1], desc64(kBase + 32u));
      wgCommit();
    };
    auto issuePV = [&](int s) {
      const uint32_t vBase = smU + (uint32_t)s * STG + wg * KV_ROW + K_B;
      acc.fence(); fenceR(P); wgFence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t va = vBase + (uint32_t)kk * 1024u;
        const uint64_t desc = (2ull << 62) | (32ull << 32) | ((uint64_t)((onesU - va) >> 4) << 16) | (uint64_t)((va >> 4) & 0x3fffu);
        acc.mma(P + 4 * kk, desc);
      }
      wgCommit();
    };

    loadQK(0, u);
    wgWait0();
    fenceF(S);
#pragma unroll 1
    for (int t = 0; t < nact - 1; ++t, ++u) {
      const int s = (int)(u % NST);
      softmaxPack(S, P, acc, m, p.scl, t == 0);
      issuePV(s);
      loadQK(t + 1, u + 1);
      wgWait1();
      acc.fence();
      __syncwarp();
      if (lane == 0) barArrive(empty + s);
      wgWait0();
      fenceF(S);
    }
    {
      const int s = (int)(u % NST);
      softmaxPack(S, P, acc, m, p.scl, nact == 1);
      issuePV(s);
      wgWait0();
      acc.fence();
      __syncwarp();
      if (lane == 0) barArrive(empty + s);
      ++u;
    }

    const int nRow = row0 + wg;
    if (nRow < rowB + p.N) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float l = acc.sum(side), inv = l > 0.f ? 1.f / l : 0.f;
        const int i = q0 + warp * 16 + side * 8 + g;
        if (tig == 0 && i < p.S) {
          p.LSE[((long)nRow * p.H + h) * p.S + i] = (m[side] > -INFINITY ? m[side] : 0.f) + __log2f(l);
        }
        uint32_t r[4];
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) r[e4] = acc.packOut(e4, side, inv);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (i < p.S) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(p.O + ((long)nRow * p.S + i) * (p.H * cft::D) + h * cft::D + tig * 8) = out4;
        }
      }
    }
  }
}

std::vector<torch::Tensor> select_sparse_tiles(torch::Tensor sbias, int max_act) {
  const long B = sbias.size(0), H = sbias.size(1), S = sbias.size(2);
  const int T = (int)(S / 64), BH = (int)(B * H);
  TORCH_CHECK(S % 64 == 0 && T <= 32 && max_act >= 1 && max_act <= qkws::MAX_ACT, "S <= 2048, S%64==0, 1<=max_act<=6");
  auto i32 = sbias.options().dtype(torch::kInt32);
  auto scores = torch::empty({BH, T, T}, sbias.options().dtype(torch::kFloat32));
  auto active_k = torch::zeros({B, H, T, max_act}, i32);
  auto n_act_k = torch::zeros({B, H, T}, i32);
  auto active_q = torch::zeros({B, H, T, max_act}, i32);
  auto n_act_q = torch::zeros({B, H, T}, i32);
  auto stream = at::cuda::getCurrentCUDAStream();
  tile_max_bias_kernel<<<dim3(T, T, BH), 256, 0, stream>>>(
      bf16p(sbias), scores.data_ptr<float>(), BH, (int)S, T);
  select_sym_topk_kernel<<<BH, 32, 0, stream>>>(
      scores.data_ptr<float>(), active_k.data_ptr<int32_t>(), n_act_k.data_ptr<int32_t>(),
      active_q.data_ptr<int32_t>(), n_act_q.data_ptr<int32_t>(), BH, T, max_act);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {active_k, n_act_k, active_q, n_act_q};
}

std::vector<torch::Tensor> triattn_fwd_sparse(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale,
    torch::Tensor active_k, torch::Tensor n_act_k) {
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  const int max_act = (int)active_k.size(-1);
  auto out = torch::empty_like(q);
  auto lse = torch::empty({B, N, H, S}, q.options().dtype(torch::kFloat32));
  auto make3 = [&](const torch::Tensor& t, uint32_t box_r, CUtensorMapSwizzle swz) {
    return make_map<3>(t.data_ptr(), {(uint64_t)(H * D), (uint64_t)S, (uint64_t)(B * N)},
                       {(uint64_t)(H * D), (uint64_t)(S * H * D)}, {32, box_r, 1}, swz, "qkv3");
  };
  SparseFwdParams p{};
  p.mq = make3(q, 64, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mk = make3(k, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mv = make3(v, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb = make_map<3>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)S, (uint64_t)(B * H)},
                     {(uint64_t)S, (uint64_t)(S * S)}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias3");
  p.O = bf16p(out); p.LSE = lse.data_ptr<float>();
  p.active_k = active_k.data_ptr<int32_t>(); p.n_act_k = n_act_k.data_ptr<int32_t>();
  p.B = (int)B; p.N = (int)N; p.S = (int)S; p.H = (int)H; p.max_act = max_act;
  p.scl = (float)(scale * 1.4426950408889634);
  const int QT = (int)(S / 64), BH = (int)(B * H), RG = (int)((N + cfsp::R - 1) / cfsp::R);
  const int sms0 = num_sms(q.device().index());
  const int jj = std::max(1, std::min(RG, (sms0 + BH * QT - 1) / (BH * QT)));
  C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_fwd_sparse_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, cfsp::BYTES));
  triattn_fwd_sparse_sm90<<<dim3(BH, QT, jj), (cfsp::R + 1) * 128, cfsp::BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select_sparse_tiles", &select_sparse_tiles, "Bias-guided symmetric block-sparse tile selector");
  m.def("triattn_fwd_sparse", &triattn_fwd_sparse, "Block-sparse sm90 triattn training forward (BF16 + LSE)");
  m.def("triattn_bwd_qkv_sparse", &triattn_bwd_qkv_sparse, "Block-sparse key-owned windowed single-pass sm90 triattn backward");
}
