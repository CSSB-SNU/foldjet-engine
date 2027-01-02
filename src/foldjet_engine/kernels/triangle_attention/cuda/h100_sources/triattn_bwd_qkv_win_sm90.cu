// Key-owned Windowed Single-Pass Triangle-Attention Backward (H100 sm_90a, S = 256..512, D = 32, pure BF16).
// Replaces BOTH triattn_bwd_kv_sm90 and triattn_bwd_qw_sm90 with ONE kernel:
//   - Task = (b, h, 64-key tile kt, slab p of pair-row groups g in [g0, g1)), QR = 4 (RW = 2 rows per consumer WG).
//   - dK, dV accumulate in registers (0 atomics, ddk=0, ddv=0).
//   - dbias^T window sWin[S/64][64 k][64 q] fp32 stays 100% in SMEM across all groups of the task (0 dbias TMA reduce_adds, ddb=0).
//   - dQ = dS K computed via stsm_x4_t + mma_ss_n32 (overlapped inside M(r)!) -> BF16 sDQ -> 2 independent storer warps
//     (tid==32 for w=1, tid==64 for w=0) + j_eff = (j0 + kt) % QS staggering (zero cross-WG storer serialization & zero 8-way L2 contention!).
#include <torch/extension.h>
#include <cstdlib>
#include "sm90.cuh"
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

namespace qkww {
constexpr int BK = 64, BQ = 64, NB = 2, RW = 2, QR = 4, RN = 2, MAXS = 8;
constexpr int KT = BK * D * 2;
constexpr int QT = BQ * D * 2;
constexpr int LD = 2 * BQ * 4;
constexpr int BT = BQ * BK * 2;
constexpr int DST = 64 * 64 * 2;
constexpr int WT = 64 * 64 * 4;
constexpr int THREADS = 384;
constexpr uint32_t O_K = 0;
constexpr uint32_t O_V = O_K + QR * KT;
constexpr uint32_t O_B = O_V + QR * KT;
constexpr uint32_t O_QD = O_B + NB * BT;
constexpr uint32_t O_DS = O_QD + 2 * RN * 2 * QT;
constexpr uint32_t O_WIN = O_DS + 2 * DST;
constexpr int smem_bytes(int qs) { return (int)O_WIN + qs * WT + 2 * RN * LD + 512; }
static_assert(smem_bytes(MAXS) <= 232448, "qkww smem");
}  // namespace qkww

__global__ void __launch_bounds__(qkww::THREADS, 1) triattn_bwd_qkv_win_sm90(
    int N, int H, int S, int ntasks, int P, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dqmap,
    const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DK, __nv_bfloat16* __restrict__ DV, long ldo) {
  using namespace qkww;
  const int KTILES = S / BK, QS = S / BQ, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t O_LD = O_WIN + (uint32_t)QS * WT;
  const uint32_t O_BAR = O_LD + 2 * RN * LD;

  auto sK = [&](uint32_t b0, int w, int r) { return b0 + O_K + (w * RW + r) * KT; };
  auto sV = [&](uint32_t b0, int w, int r) { return b0 + O_V + (w * RW + r) * KT; };
  auto sDS = [&](uint32_t b0, int w) { return b0 + O_DS + w * DST; };
  auto sBias = [&](uint32_t b0, int s) { return b0 + O_B + s * BT; };
  auto sQD = [&](uint32_t b0, int w, int s) { return b0 + O_QD + (w * RN + s) * 2 * QT; };
  auto sLD = [&](uint32_t b0, int w, int s) { return b0 + O_LD + (w * RN + s) * LD; };
  auto sDQ = [&](uint32_t b0, int w) { return b0 + O_DS + w * DST; };
  auto sWin = [&](uint32_t b0, int j) { return b0 + O_WIN + j * WT; };

  auto bar = [&](int k) { return base + O_BAR + 8 * k; };
  auto kvf = [&](int w) { return bar(w); };
  auto kve = [&](int w) { return bar(2 + w); };
  auto qdf = [&](int w, int s) { return bar(4 + w * RN + s); };
  auto qde = [&](int w, int s) { return bar(8 + w * RN + s); };
  auto bf = [&](int s) { return bar(12 + s); };
  auto be = [&](int s) { return bar(14 + s); };
  auto dqf = [&](int w) { return bar(16 + w); };
  auto dqe = [&](int w) { return bar(18 + w); };
  auto wx = [&](int j) { return bar(20 + j); };
  auto wf = [&](int j) { return bar(28 + j); };
  auto we = [&](int j) { return bar(36 + j); };

  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    auto init = [&](uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory"); };
    for (int w = 0; w < 2; ++w) {
      init(kvf(w), 1); init(kve(w), 4);
      for (int s = 0; s < RN; ++s) { init(qdf(w, s), 1); init(qde(w, s), 4); }
      init(dqf(w), 4); init(dqe(w), 1);
    }
    for (int s = 0; s < NB; ++s) { init(bf(s), 1); init(be(s), 8); }
    for (int j = 0; j < QS; ++j) { init(wx(j), 4); init(wf(j), 4); init(we(j), 1); }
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
    reg_dealloc<56>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
      prefetch_map(&dqmap); prefetch_map(&dbmap);
      int lg = 0, bs = 0, bph = 0, qs = 0, qph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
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
          for (int j0 = 0; j0 < QS; ++j0) {
            const int j = (j0 + kt) % QS;  // Staggered j: eliminates 8-way L2 DQ atomic contention!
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
      // Independent storer warp for w = 1 (zero cross-WG serialization!)
      int dqu = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
        for (int g = g0; g < g1; ++g) {
          for (int j0 = 0; j0 < QS; ++j0) {
            const int j = (j0 + kt) % QS;
            for (int r = 0; r < RW; ++r, ++dqu) {
              wait(dqf(1), dqu & 1);
              const int n = g * QR + RW * 1 + r;
              if (n < N) { reduce_add_2d_bf16(&dqmap, sDQ(base, 1), h * D, row0(b, n) + j * BQ); bulk_commit(); bulk_wait_read<0>(); }
              arrive(dqe(1));
            }
          }
        }
      }
      bulk_wait<0>();
    } else if (tid == 64) {
      // Independent storer warp for w = 0 + sWin flush!
      int dqu = 0, u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++u) {
        int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
        for (int g = g0; g < g1; ++g) {
          for (int j0 = 0; j0 < QS; ++j0) {
            const int j = (j0 + kt) % QS;
            for (int r = 0; r < RW; ++r, ++dqu) {
              wait(dqf(0), dqu & 1);
              const int n = g * QR + RW * 0 + r;
              if (n < N) { reduce_add_2d_bf16(&dqmap, sDQ(base, 0), h * D, row0(b, n) + j * BQ); bulk_commit(); bulk_wait_read<0>(); }
              arrive(dqe(0));
            }
          }
        }
        const int krow = (int)((long)p * slabrows + (b * H + h) * S + kt * BK);
        for (int j0 = 0; j0 < QS; ++j0) {
          const int j = (j0 + kt) % QS;
          wait(wf(j), u & 1);
          for (int half = 0; half < 2; ++half) {
            const uint32_t src = sWin(base, j) + half * (WT / 2);
            const int c2 = (j * BQ + half * 32) >> 3;
            if (P > 1) store_3d_f32(&dbmap, src, 0, krow, c2);
            else reduce_add_3d_f32(&dbmap, src, 0, krow, c2);
          }
          bulk_commit();
          bulk_wait_read<0>();
          arrive(we(j));
        }
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<224>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  float dk[RW][16], dv[RW][16], dq_tmp[16];
  float st_[32], dp[32], db[32];
  uint32_t pa[16], sa_[16];
  int y = 0, dqu = 0, lg = 0;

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

  auto stage_ds = [&]() {
    wait(dqe(w), (dqu & 1) ^ 1);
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
    const uint32_t dqb = sDQ(hide_u32(base), w) + lrow * D * 2;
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
    if (lane == 0) arrive(dqf(w));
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

  auto flush_win = [&](int j, bool first, bool last_g, int u) {
    if (w == 0) wait(wx(j), lg & 1);
    else if (first) wait(we(j), (u & 1) ^ 1);
    const int add = (w == 0) || !first;
    const uint32_t wb = sWin(hide_u32(base), j) + (16 * wi + g8) * 32 + 8 * t4;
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
    if (w == 1) { if (lane == 0) arrive(wx(j)); }
    else if (done) { if (lane == 0) arrive(wf(j)); }
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
  };

  int u = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++u) {
    int b, h, kt, g0, g1, p; decode(t, b, h, kt, g0, g1, p);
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

      for (int j0 = 0; j0 < QS; ++j0) {
        const int j = (j0 + kt) % QS;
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
        flush_win(j, first, last_g, u);
        stage_ds();

        y += RW;
        if (j0 + 1 < QS) {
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

std::vector<torch::Tensor> triattn_bwd_qkv_win(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias,
                                               torch::Tensor dout, torch::Tensor lse, torch::Tensor delta, double scale,
                                               torch::Tensor dbias, bool fresh) {
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S >= 256 && S <= 512 && S % qkww::BK == 0, "S in {256, 384, 512}");
  const int QS = (int)(S / qkww::BQ), smem = qkww::smem_bytes(QS);
  const int sms0 = num_sms(q.device().index());
  const long tiles = B * H * (S / qkww::BK), NG = (N + qkww::QR - 1) / qkww::QR;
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
  auto slab_t = Pw > 1 ? torch::empty({Pw, B, H, S, S}, opt.dtype(torch::kFloat32))
                       : torch::zeros({1, B, H, S, S}, opt.dtype(torch::kFloat32));

  CUtensorMap qm = proj_map(q, qkww::BQ, "q"), dm = proj_map(dout, qkww::BQ, "dout");
  CUtensorMap km = proj_map(k, qkww::BK, "k"), vm = proj_map(v, qkww::BK, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  CUtensorMap dqm = make_map<2>(dq.data_ptr(), {(uint64_t)(H * D), (uint64_t)(B * N * S)}, {(uint64_t)(H * D)}, {32, 64},
                                CU_TENSOR_MAP_SWIZZLE_64B, "dq", CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2);
  CUtensorMap dbm = make_map<3>(slab_t.data_ptr(), {8, (uint64_t)(Pw * B * H * S), (uint64_t)(S / 8)}, {(uint64_t)S, 8}, {8, 64, 4},
                                CU_TENSOR_MAP_SWIZZLE_NONE, "slab_t", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);

  const long ntw = tiles * Pw;
  C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_qkv_win_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  auto stream = at::cuda::getCurrentCUDAStream();
  triattn_bwd_qkv_win_sm90<<<(int)std::min<long>(ntw, sms0), qkww::THREADS, smem, stream>>>(
      (int)N, (int)H, (int)S, (int)ntw, (int)Pw, (long)(B * H * S),
      (float)(scale * 1.4426950408889634), (float)scale,
      qm, dm, km, vm, bm, dqm, dbm, lse.data_ptr<float>(), delta.data_ptr<float>(),
      bf16p(dk), bf16p(dv), (long)dk.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  slab_sum_transpose_kernel<<<dim3((int)(S / 32), (int)(S / 32), (int)(B * H)), 256, 0, stream>>>(
      slab_t.data_ptr<float>(), dbias.data_ptr<float>(), (int)Pw, (int)(B * H), (int)S, fresh ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dq, dk, dv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_bwd_qkv_win", &triattn_bwd_qkv_win, "Key-owned windowed single-pass sm90 triangle-attention backward");
}
