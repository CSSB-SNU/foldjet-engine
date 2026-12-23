// GRANULE-16 copy of triattn_bwd_up_sm90.cu: any S % 16 == 0.  Key side: ceil(S % 128 / 64) tail key tiles of 64 (dk / dv stores of keys past S dropped), ceil(S / 64) query steps; query side:
// ceil(S / 64) query tiles, dq stores of rows past S dropped, the dbias slabs a 4-D map (rows past S clipped).  lse / delta rows are padded to a multiple of 64 (lse +inf, delta 0):
// the queries past S of the last step have P = dS = 0 with no masking code in the kernels.
// LEN64 copy of triattn_bwd_sm90.cu (the bf16 core backward) for an S that is a multiple of 64, not of 128.  The key side (dK / dV) walks the S / 128
// full 128-key tiles as tasks of 2 pair rows; for S % 128 == 64 the last 64 keys are tail tasks of 4 pair rows (2 a warpgroup, the same 64 keys) in
// the same persistent launch, so no warpgroup computes dead keys (bit-identical to a half-empty 128-key tile: every dK / dV row is the same
// ordered sum; the tail tasks need their own box-64 K / V tensor maps and share the stage ring, whose slots are sized for the larger kind).  The query
// side is the row-split kernel (64-query tiles) at every S, which needs no tail.  The bias rows are padded to Sp columns (the columns past S -inf),
// as the len64 forward writes them.
// Triangle-attention core backward for H100 (sm_90a), D = 32, bf16 operands, fp32 accumulation.  With the forward's base-2 LSE,
// P = 2^(x - lse) (x = scale log2e q.k + log2e bias, the forward's logit), dP = dO V^T, Delta = rowsum(dO o O), dS = P o (dP - Delta):
//   dV = P^T dO,  dK = scale dS^T Q,  dQ = scale dS K,  dbias[b, h] = sum_n dS[b, n, h].
// The B200 kernel boundaries (b200_sources/triattn_sm100.cu): a key-owned dK / dV kernel and a query-owned dQ / dbias kernel, both
// recomputing P from the LSE (dS never reaches HBM).  Operands as the forward: q / k / v / dO [B, N, S, H, 32] (the projection
// layout), sbias = bf16(bias / scale) [B, H, S, S] -- the score accumulators start from it (bias^T for the key-owned kernel: the
// same tile through ldmatrix.trans), lse / delta fp32 [B, N, H, S].
#include <torch/extension.h>
#include "sm90.cuh"
using namespace sm90;

namespace {
constexpr int D = 32;
}  // namespace

// ---- delta[b, n, h, s] = sum_d dout . out (fp32): one thread per (row (b, n, s), h), 64 B of each
__global__ void __launch_bounds__(256) triattn_delta_kernel(const __nv_bfloat16* __restrict__ dout, const __nv_bfloat16* __restrict__ out,
                                                           float* __restrict__ delta, long rows, int S, int H, long ld_do, long ld_o) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= rows * H) return;
  const long row = i / H;
  const int h = (int)(i - row * H);
  const uint4* a = reinterpret_cast<const uint4*>(dout + row * ld_do + h * D);
  const uint4* b = reinterpret_cast<const uint4*>(out + row * ld_o + h * D);
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 x = a[c], y = b[c];
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 p = bf2f(xs[e]), q = bf2f(ys[e]); s = fmaf(p.x, q.x, fmaf(p.y, q.y, s)); }
  }
  const long bn = row / S, sidx = row - bn * S;
  delta[(bn * H + h) * S + sidx] = s;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// dK, dV.  Task = (b, h, 128-key tile) x KR = 2 pair rows; the persistent grid walks tasks with the key tile fastest, then the head.
// 384 threads: warpgroup 0 = TMA producer; warpgroups 1 / 2 own keys 0-63 / 64-127 of the tile, both rows.  The rows' K / V land once
// per task and live in registers as wgmma A fragments.  The queries stream in 64-wide steps (a stage = the bias^T tile shared by the
// rows, and per row Q, dO, lse, Delta); a sub-step (step s, row r):
//   G:  S^T = bias^T (ldmatrix.trans of the bias tile) + K_r Q^T,  dP^T = V_r dO^T       (RS wgmma, m64 keys x n64 queries)
//   X:  P^T = 2^(S^T scale log2e - lse),  dS^T = P^T o (dP^T - Delta)                     (lse / Delta per query = accumulator column)
//   M:  dV_r += P^T dO,  dK_r += dS^T Q                                                  (RS wgmma, dO / Q MN-major from shared)
// in FlashAttention-3 order: G(y), M(y - 1), wait for G(y), X(y), wait for M(y - 1) -- nothing left in flight at a loop back edge.
#ifndef TB_DESCOFF
#define TB_DESCOFF 0      // 1: descriptors built once and moved by offsets -- measured 7 % slower (bwd_kv, L768, clock-locked)
#endif
#ifndef TB_PP
#define TB_PP 1           // the consumer warpgroups take turns issuing their GEMMs (key side: -8 % at L384, -2 % at L768)
#endif
#ifndef TB_PPQ
#define TB_PPQ 0
#endif
#ifndef TB_Q8
#define TB_Q8 1           // query side: 0 = off, 1 = the row-split kernel from S = 512 on, 2 = always (two
                          // warpgroups sum their dbias partials in shared memory: S / 8 reduce-adds per element)
#endif
#ifndef TB_ABL
#define TB_ABL 0          // experiments (time only, wrong results): bit 8 drops the dbias
                          // TMA reduce-adds, bit 32 every other one, bit 64 three of four
#endif
#ifndef TB_TRACE
#define TB_TRACE 0        // experiments: phase timestamps of CTA 0, warp 0 of each consumer warpgroup (key-side kernel)
#endif
#if TB_TRACE
__device__ unsigned g_tkv[2][256][8];
#define TRK(k) do { if (blockIdx.x == 0 && (T >> 5) == 0 && lane == 0 && ys < 256) g_tkv[w][ys][k] = (unsigned)clock(); } while (0)
#else
#define TRK(k) do {} while (0)
#endif
namespace kv {
constexpr int BK = 128, BQ = 64, KR = 2, NS = 4;
constexpr int BTQ = BQ * BK;                              // bias tile [2 key halves][64 q][64 k], 128B swizzle (16 KiB)
constexpr int QT = BQ * D;                                // Q / dO step tile [64 q][32], 64B swizzle (4 KiB)
constexpr int KT = BK * D;                                // K / V tile [128 k][32] (8 KiB)
constexpr int ROWB = 2 * QT * 2 + 2 * BQ * 4;           // bytes of one pair row of a stage: Q | dO | lse | Delta
constexpr int KRT = 4, BIAST = BQ * 128;                  // tail task (S % 128 == 64): 4 pair rows, 2 a warpgroup, of the last 64 keys; one bias half
constexpr int STGN = BTQ * 2 + KR * ROWB, STGT = BIAST + KRT * ROWB;
constexpr int STG = STGN > STGT ? STGN : STGT;           // bytes of a stage (a full task uses STGN of it: bias | per row, a tail task STGT)
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + NS * STG + KR * 2 * KT * 2 + 256;   // K / V: 2 rows of 128 keys, or 4 rows of 64 (the same bytes)
static_assert(SMEM <= 232448, "smem");
}  // namespace kv

// a 16-byte global store under a predicate: no branch around it (a divergent branch there made ptxas serialize the wgmma chains)
__device__ uint4 g_dead_sink;   // the store target of the rows past S: an unconditional store to a select of two addresses (a branch or a predicated store there made ptxas serialize the wgmma chains)
__device__ __forceinline__ void st_if(__nv_bfloat16* p, const uint4 v, bool c) {
  asm volatile("{ .reg .pred q; setp.ne.s32 q, %5, 0; @q st.global.v4.u32 [%0], {%1, %2, %3, %4}; }\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"((int)c) : "memory");
}

__global__ void __launch_bounds__(kv::THREADS, 1) triattn_bwd_kv_sm90(
    int N, int H, int S, int ntasks, int nfull, int ntk, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,             // q / dO [B*N*S][H*32] bf16, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,             // k / v [B*N*S][H*32] bf16, box (32, 128), 64B swizzle
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap kmapt,            // the same with a box of 64 rows (the tail tasks)
    const __grid_constant__ CUtensorMap vmapt,
    const __grid_constant__ CUtensorMap bmap,             // sbias [B*H*S][S] bf16, box (64, 64), 128B swizzle
    const float* __restrict__ LSE, const float* __restrict__ DELTA,   // [B, N, H, S]
    __nv_bfloat16* __restrict__ DK, __nv_bfloat16* __restrict__ DV, long ldo) {  // rows at stride ldo (H*32 when contiguous)
  using namespace kv;
  const int KTILES = (S + BK - 1) / BK, KTF = ntasks > nfull ? S / BK : KTILES, QS = (S + BQ - 1) / BQ, QF = S / BQ, NG = (N + KR - 1) / KR, NG4 = (N + KRT - 1) / KRT;     // tasks >= nfull are 64-key tasks (ntk key tiles: 1 = the tail of S % 128 == 64, S / 64 = every key tile)
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sS = sa(smb), sKV = sS + NS * STG, bar0 = sKV + KR * 2 * KT * 2;
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r, bool tl) { return sS + s * STG + (tl ? BIAST : BTQ * 2) + r * ROWB; };
  auto sDr = [&](int s, int r, bool tl) { return sQr(s, r, tl) + QT * 2; };
  auto sLr = [&](int s, int r, bool tl) { return sQr(s, r, tl) + 2 * QT * 2; };   // lse [64] | Delta [64]
  auto sK = [&](int r, bool tl) { return sKV + (tl ? r * 2 * 64 * D * 2 : r * 2 * KT * 2); };   // tail: K / V of 64 keys a row slot
  auto sV = [&](int r, bool tl) { return sK(r, tl) + (tl ? 64 * D * 2 : KT * 2); };
  const uint32_t kvf = bar0, kve = bar0 + 8;                                     // K / V landed / count 8: fragments taken
  auto sf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 + 8 * (NS + s); };                    // count 8
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sS));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NS + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int t, int& b, int& h, int& kt, int& g, bool& tl) {   // tl: a tail task (kt = the last key tile, g = a group of 4 pair rows)
    tl = t >= nfull;
    if (tl) { t -= nfull; kt = ((S + 63) / 64 - ntk + t % ntk) * 64; t /= ntk; h = t % H; int r = t / H; g = r % NG4; b = r / NG4; return; }   // kt = the first key
    kt = t % KTF; int r = t / KTF; h = r % H; r /= H; g = r % NG; b = r / NG;
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid < KRT) {                                       // lane r of the producer warp loads pair rows r, r + 4 (lane 0 also the bias tile and the byte counts)
      if (tid == 0) {
        prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
        if (ntasks > nfull) { prefetch_map(&kmapt); prefetch_map(&vmapt); }
      }
      int lt = 0, st = 0, ph = 0;
      auto prod = [&](auto TLc, int lt, int b, int h, int kt, int g) {
        constexpr bool tl = decltype(TLc)::value;
        constexpr int KRA = tl ? KRT : KR;                 // pair rows resident in the task
        wait(kve, (lt & 1) ^ 1);
        if (tid == 0) expect_tx(kvf, KR * 2 * KT * 2);
        for (int r = tid; r < KRA; r += KRT) {
          load_2d(tl ? &kmapt : &kmap, sK(r, tl), kvf, h * D, row0(b, g * KRA + r) + (tl ? kt : kt * BK));
          load_2d(tl ? &vmapt : &vmap, sV(r, tl), kvf, h * D, row0(b, g * KRA + r) + (tl ? kt : kt * BK));
        }
        for (int s = 0; s < QS; ++s) {
          wait(se(st), ph ^ 1);
          if (tid == 0) expect_tx(sf(st), tl ? STGT : STGN);
          if (tid == 0) for (int hh = 0; hh < (tl ? 1 : 2); ++hh) load_2d(&bmap, sBias(st) + hh * BQ * 128, sf(st), (tl ? kt : kt * BK) + hh * 64, (b * H + h) * S + s * BQ);
          for (int r = tid; r < KRA; r += KRT) {
            const int n = min(g * KRA + r, N - 1), rw = row0(b, n) + s * BQ;
            load_2d(&qmap, sQr(st, r, tl), sf(st), h * D, rw);
            load_2d(&dmap, sDr(st, r, tl), sf(st), h * D, rw);
            const long li = ((long)(b * N + n) * H + h) * ((S + 63) / 64 * 64) + s * BQ;   // lse / delta rows are padded to 64 (lse +inf, delta 0 there: P = dS = 0 for the queries past S)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         :: "r"(sLr(st, r, tl)), "l"(LSE + li), "r"(BQ * 4), "r"(sf(st)) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         :: "r"(sLr(st, r, tl) + BQ * 4), "l"(DELTA + li), "r"(BQ * 4), "r"(sf(st)) : "memory");
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      };
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
        int b, h, kt, g; bool tl; decode(t, b, h, kt, g, tl);
        if (tl) prod(std::true_type{}, lt, b, h, kt, g); else prod(std::false_type{}, lt, b, h, kt, g);
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow0 = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;   // ldmatrix: this lane's key row (in its 64 keys)
  // ldmatrix.trans of the bias tile: lane -> (q row within an 8-block pair, key chunk)
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  // descriptors of the first stage's row-0 Q tile, moved by offsets (desc_off) for every stage / row / tile
#if TB_DESCOFF
  #error "TB_DESCOFF is not supported in the len64 backward"
#else
#define KDESC(addr) desc_k64(addr)
#define MDESC(addr) desc_mn64(addr, QT * 2)
#endif
  uint32_t ka[KR][2][4], va[KR][2][4];                   // K_r / V_r A fragments (the warp's 16 keys x 32 channels)
  float dk[KR][16], dv[KR][16];
  float st_[32], dp[32];                                 // S^T, then P^T; dP^T, then dS^T (fp32)
  uint32_t pa[16], sa_[16];                              // the previous sub-step's P^T / dS^T (bf16 A fragments)
  int st = 0, ph = 0, mst = 0;                           // stage cursor of the G phase; stage of the pending M phase
  int ys = 0;
#if TB_PP                                                // the two warpgroups take turns issuing their GEMMs
  int pp_left = 0;
  {
    const int mytasks = (int)blockIdx.x < ntasks ? (ntasks - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    pp_left = mytasks * (QS * KR - 1);       // every task keeps the ping-pong (the dead keys' warpgroup runs the tail tile too)
  }
  if (w == 1 && pp_left > 0) named_arrive(1, 256);
#define PPS() named_sync(1 + w, 256)
#define PPA() do { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } while (0)
#else
#define PPS() do {} while (0)
#define PPA() do {} while (0)
#endif
  auto G = [&](auto TLc, int r) {
    constexpr bool tl = decltype(TLc)::value;
    const int rb = tl ? 2 * w : 0;
    if (r == 0) wait(sf(st), ph);
    const uint32_t bt = sBias(st) + (tl ? 0 : w) * BQ * 128;   // this warpgroup's key half of the bias tile (a tail task: the one half)
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {                      // query blocks 2 i2, 2 i2 + 1
      const int qr = 16 * i2 + tq;
      uint32_t r4[4];
      ldsm_x4_t(bt + qr * 128 + (((tch) ^ (qr & 7)) << 4), r4);
      // r4 = (key g, block 2 i2), (key g + 8, block 2 i2), (key g, block 2 i2 + 1), (key g + 8, block 2 i2 + 1)
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
      st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
    }
    wg_fence();
    const uint32_t qo = sQr(st, rb + r, tl);
    mma_rs_n64<0>(st_, ka[r][0], KDESC(qo), 1u);
    mma_rs_n64<0>(st_, ka[r][1], KDESC(qo + 32), 1u);
    mma_rs_n64<0>(dp, va[r][0], KDESC(qo + QT * 2), 0u);
    mma_rs_n64<0>(dp, va[r][1], KDESC(qo + QT * 2 + 32), 1u);
    wg_commit();
  };
  auto M = [&](auto TLc, int r) {                                   // dV_r += P^T dO, dK_r += dS^T Q (the pending sub-step's stage mst)
    constexpr bool tl = decltype(TLc)::value;
    const int rb = tl ? 2 * w : 0;
    const uint32_t mo = sQr(mst, rb + r, tl);
#pragma unroll
    for (int kk = 0; kk < BQ / 16; ++kk) {
      const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
      const uint32_t c[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
      mma_rs_n32<1>(dv[r], a, MDESC(mo + QT * 2 + kk * 1024), 1u);
      mma_rs_n32<1>(dk[r], c, MDESC(mo + kk * 1024), 1u);
    }
    wg_commit();
  };
  auto X = [&](auto TLc, int r) {
    constexpr bool tl = decltype(TLc)::value;
    const int rb = tl ? 2 * w : 0;
    const uint32_t lb = sLr(st, rb + r, tl);
#pragma unroll
    for (int i = 0; i < 8; ++i) {                         // query columns 8i + 2 t4, +1
      const float2 ls = lds64f(lb + (8 * i + 2 * t4) * 4), dl = lds64f(lb + BQ * 4 + (8 * i + 2 * t4) * 4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float l_ = (e & 1) ? ls.y : ls.x, d_ = (e & 1) ? dl.y : dl.x;
        const float p = ex2f(fmaf(st_[4 * i + e], scl, -l_));
        st_[4 * i + e] = p;
        dp[4 * i + e] = p * (dp[4 * i + e] - d_);
      }
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) { pa[i] = PACKP(st_[2 * i], st_[2 * i + 1]); sa_[i] = PACKP(dp[2 * i], dp[2 * i + 1]); }
  };
  auto release = [&](bool last_row) {                     // the pending M retired: its stage is free after the last row
    if (last_row) {
      __syncwarp();
      if (lane == 0) arrive(se(mst));
      if (++mst == NS) mst = 0;
    }
  };
  auto run = [&](auto TLc, int b, int h, int kt, int g) {   // one task, compiled once for the full and once for the tail kind
    constexpr bool tl = decltype(TLc)::value;
    const int rb = tl ? 2 * w : 0;
    constexpr int KRA = tl ? KRT : KR;
    const int lrow = (tl ? 0 : 64 * w) + lrow0;
#pragma unroll
    for (int r = 0; r < KR; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t off = lrow * D * 2 + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4);
        ldsm_x4(sK(rb + r, tl) + off, ka[r][ks]);
        ldsm_x4(sV(rb + r, tl) + off, va[r][ks]);
      }
#pragma unroll
    for (int r = 0; r < KR; ++r) { fence_regs(ka[r][0]); fence_regs(ka[r][1]); fence_regs(va[r][0]); fence_regs(va[r][1]); }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(kve);
#pragma unroll
    for (int r = 0; r < KR; ++r)
#pragma unroll
      for (int i = 0; i < 16; ++i) { dk[r][i] = 0.f; dv[r][i] = 0.f; }
    // sub-step (0, 0): no pending M
    G(TLc, 0);
    wg_wait<0>();
    fence_regs(st_); fence_regs(dp);
    X(TLc, 0);
    pack();
    for (int s = 0; s < QF; ++s) {
      // (s, 1): M(s, 0)
      TRK(0); PPS(); G(TLc, 1); TRK(1);
      M(TLc, 0); PPA(); TRK(2);
      wg_wait<1>(); TRK(3);
      fence_regs(st_); fence_regs(dp);
      X(TLc, 1); TRK(4);
      if (++st == NS) { st = 0; ph ^= 1; }                // the G cursor moves to the next step
      wg_wait<0>(); TRK(5);
      fence_regs(dk[0]); fence_regs(dv[0]);
      release(false);
      pack(); TRK(6); ++ys;
      if (s + 1 < QS) {                                   // (s + 1, 0): M(s, 1)
        TRK(0); PPS(); G(TLc, 0); TRK(1);
        M(TLc, 1); PPA(); TRK(2);
        wg_wait<1>(); TRK(3);
        fence_regs(st_); fence_regs(dp);
        X(TLc, 0); TRK(4);
        wg_wait<0>(); TRK(5);
        fence_regs(dk[1]); fence_regs(dv[1]);
        release(true);
        pack(); TRK(6); ++ys;
      }
    }
    if (QS > QF) {                                             // the ragged last query step (s = QF): the first half only (no (s + 1, 0) follows)
      TRK(0); PPS(); G(TLc, 1); TRK(1);
      M(TLc, 0); PPA(); TRK(2);
      wg_wait<1>(); TRK(3);
      fence_regs(st_); fence_regs(dp);
      X(TLc, 1); TRK(4);
      if (++st == NS) { st = 0; ph ^= 1; }
      wg_wait<0>(); TRK(5);
      fence_regs(dk[0]); fence_regs(dv[0]);
      release(false);
      pack(); TRK(6); ++ys;
    }
    M(TLc, 1);                                                 // the last sub-step's M
    wg_wait<0>();
    fence_regs(dk[1]); fence_regs(dv[1]); fence_regs(dk[0]); fence_regs(dv[0]);
    release(true);
    // ---- epilogue: dK_r (x scale), dV_r -> bf16 -> [rows][H*32] (a quad transposes its words: 16 contiguous bytes a lane)
#pragma unroll
    for (int r = 0; r < KR; ++r) {
      const int n = g * KRA + rb + r;
      if (n >= N) continue;                      // a padding row: nothing stored
      const int kbase = (tl ? kt : kt * BK) + (tl ? 0 : 64 * w) + 16 * wi + g8;
      const long rbase = (long)row0(b, n) + kbase;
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
        st_if(DK + off, vk, kbase + 8 * hf < S);   // a key past S (the tail tile of an S off the 64 granule): nothing stored (predicated, no branch)
        st_if(DV + off, vv, kbase + 8 * hf < S);
      }
    }
  };
  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
    int b, h, kt, g; bool tl; decode(t, b, h, kt, g, tl);
    wait(kvf, lt & 1);
    if (tl) run(std::true_type{}, b, h, kt, g); else run(std::false_type{}, b, h, kt, g);
  }
}


// ---------------------------------------------------------------------------------------------------------------------------------
// dQ and dbias, row-split variant (TB_Q8): task = (b, h, 64-query tile) x 8 pair rows; warpgroup 1 / 2 own rows 0-3 / 4-7 (all 64 queries).
// Per step the two warpgroups' 64 x 64 dbias partials are summed through shared memory (warpgroup 2 stages its tile, warpgroup 1 adds its
// own to it in place) and ONE TMA reduce-add leaves per step: S / 8 partials per element instead of S / 4.  The sum order is fixed
// (rows 4-7, then rows 0-3 added), the slabs as before: deterministic.
#ifndef TB_RW
#define TB_RW 4           // pair rows a consumer warpgroup owns (a task group = 2 TB_RW rows): 4 = the original 8-row group, 3 = 6 rows (finer tasks: the 12 / 16 (b, h, tile)
                          // units of a short S fill the 132 SMs; the Q / dO buffers are doubled: the next group's rows load while this one computes)
#endif
namespace q8 {
constexpr int BQ = 64, BK = 64, RW = TB_RW, QR = 2 * TB_RW, NS = 2;
constexpr int QDB = TB_RW == 4 ? 1 : 2;                   // Q / dO buffers (rows of a group); 2: the next group's load overlaps this group's last steps
constexpr int QT = BQ * D;                                // Q / dO row tile [64 q][32] (4 KiB), 64B swizzle
constexpr int KT = BK * D;                                // K / V step tile [64 k][32] (4 KiB)
constexpr int BT = BQ * BK;                               // bias step tile [64 q][64 k], 128B swizzle (8 KiB)
constexpr int STG = BT * 2 + QR * 2 * KT * 2;             // bias | per row (K | V)
constexpr int DBT = 64 * 64 * 4;                          // fp32 staging tile [2 halves][64 q][32 k] (16 KiB)
constexpr int QDS = QR * 2 * QT * 2;                      // bytes of one Q / dO buffer
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + QDB * QDS + NS * STG + DBT + 256;
static_assert(SMEM <= 232448, "smem");
}  // namespace q8

__global__ void __launch_bounds__(q8::THREADS, 1) triattn_bwd_q8_sm90(
    int N, int H, int S, int ntasks, int P, int sk, int fresh, long slabbh, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,             // q / dO [B*N*S][H*32] bf16, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,             // k / v, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,             // sbias [B*H*S][S] bf16, box (64, 64), 128B swizzle
    const __grid_constant__ CUtensorMap dbmap,            // dbias slabs [P*B*H*S][S] fp32, box (32, 64), 128B swizzle (TMA reduce-add)
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DQ, long ldo) {
  using namespace q8;
  const int QTILES = (S + BQ - 1) / BQ, KS = (S + BK - 1) / BK, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sQD = sa(smb), sS = sQD + QDB * QDS, sDB = sS + NS * STG, bar0 = sDB + DBT;
  auto sQ = [&](int r, int qb) { return sQD + qb * QDS + r * 2 * QT * 2; };
  auto sD = [&](int r, int qb) { return sQ(r, qb) + QT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sKr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * 2 * KT * 2; };
  auto sVr = [&](int s, int r) { return sKr(s, r) + KT * 2; };
  auto qf = [&](int b) { return bar0 + 16 * b; };
  auto qe = [&](int b) { return bar0 + 16 * b + 8; };                           // count 8
  auto sf = [&](int s) { return bar0 + 16 * QDB + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 * QDB + 8 * (NS + s); };              // count 8
  const uint32_t dbx = bar0 + 16 * QDB + 8 * 2 * NS;    // warpgroup 2's partial staged (count 4)
  const uint32_t dbf = dbx + 8;                          // the sum is complete (count 4: warpgroup 1's warps)
  const uint32_t dbe = dbx + 16;                         // the reduce has read the buffer (count 1: the storer)
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sQD));
    for (int b = 0; b < QDB; ++b) { bar_init(bars + 2 * b, 1); bar_init(bars + 2 * b + 1, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 * QDB + k, 1); bar_init(bars + 2 * QDB + NS + k, 8); }
    bar_init(bars + 2 * QDB + 2 * NS, 4); bar_init(bars + 2 * QDB + 1 + 2 * NS, 4); bar_init(bars + 2 * QDB + 2 + 2 * NS, 1);
    bar_init_fence();
  }
  __syncthreads();
  // sk = 0: task c = (tile, slab p), the CTAs take c = blockIdx.x, + gridDim.x, ... (group range [p NG / P, (p + 1) NG / P)).
  // sk = 1 (stream-K): ntasks = tiles * NG units (a unit = one group of QR pair rows of a (b, h, query tile)); CTA i owns the contiguous units
  //  [i U / C, (i + 1) U / C), cut at the tile boundaries into segments; segment k of the CTA = (tile, group range) and its slab is the CTA's ordinal among the
  //  CTAs that touch the tile (a fixed function of the launch: every slab is added to in one order, deterministic).  Every CTA gets the same number of units +-1.
  const int C_ = gridDim.x;
  const int u0 = sk ? (int)((long)blockIdx.x * ntasks / C_) : 0, u1 = sk ? (int)((long)(blockIdx.x + 1) * ntasks / C_) : 0;
  const int nseg = sk ? (u1 > u0 ? (u1 - 1) / NG - u0 / NG + 1 : 0) : ((int)blockIdx.x < ntasks ? (ntasks - 1 - (int)blockIdx.x) / C_ + 1 : 0);
  auto decode = [&](int k, int& b, int& h, int& qt, int& g0, int& g1, int& p) {
    int tile;
    if (!sk) { const int c = (int)blockIdx.x + k * C_; tile = c / P; p = c % P; g0 = (int)((long)p * NG / P); g1 = (int)((long)(p + 1) * NG / P); }
    else {
      tile = u0 / NG + k; g0 = k == 0 ? u0 % NG : 0; g1 = min(NG, u1 - tile * NG);
      p = (int)blockIdx.x - (int)(((long)(tile * NG + 1) * C_ - 1) / ntasks);   // minus the CTA that holds the tile's first unit
    }
    qt = tile % QTILES; int r = tile / QTILES; h = r % H; b = r / H;
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
      int lt = 0, st = 0, ph = 0, ql = 0;                  // lt: the group being fed; ql: the next group whose Q / dO has not been issued
      auto loadq = [&](int t, int g) {                     // Q / dO rows of the group into buffer ql % QDB
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        const int qb = ql % QDB;
        wait(qe(qb), ((ql / QDB) & 1) ^ 1);
        expect_tx(qf(qb), QR * 2 * QT * 2);
        for (int r = 0; r < QR; ++r) {
          load_2d(&qmap, sQ(r, qb), qf(qb), h * D, row0(b, g * QR + r) + qt * BQ);
          load_2d(&dmap, sD(r, qb), qf(qb), h * D, row0(b, g * QR + r) + qt * BQ);
        }
        ++ql;
      };
      if (nseg > 0) { int b, h, qt, g0, g1, p; decode(0, b, h, qt, g0, g1, p); if (g1 > g0) loadq(0, g0); }
      for (int t = 0; t < nseg; ++t) {
       int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
       for (int g = g0; g < g1; ++g, ++lt) {
        for (int j = 0; j < KS; ++j) {
          wait(se(st), ph ^ 1);
          expect_tx(sf(st), STG);
          load_2d(&bmap, sBias(st), sf(st), j * BK, (b * H + h) * S + qt * BQ);
          for (int r = 0; r < QR; ++r) {
            load_2d(&kmap, sKr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
            load_2d(&vmap, sVr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
        if (g + 1 < g1) loadq(t, g + 1);                  // the next group's Q / dO rows (with two buffers they load during this group's last steps)
        else if (t + 1 < nseg) { int b2, h2, qt2, g02, g12, p2; decode(t + 1, b2, h2, qt2, g02, g12, p2); if (g12 > g02) loadq(t + 1, g02); }
       }
      }
    } else if (tid == 32) {                               // the storer: each step's summed dbias -> TMA reduce-adds
      int u = 0;
      for (int t = 0; t < nseg; ++t) {
       int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
       for (int g = g0; g < g1; ++g) {
        for (int j = 0; j < KS; ++j, ++u) {
          wait(dbf, u & 1);
          for (int half = 0; half < 2; ++half)
            if (!(TB_ABL & 8)) {                          // fresh (uninitialised slabs): the slab's first group stores, the later groups add (a slab belongs to one task)
              if (fresh && g == g0) store_4d(&dbmap, sDB + half * 64 * 128, j * BK + half * 32, qt * BQ, (int)(p * slabbh + b * H + h), 0);
              else reduce_add_4d(&dbmap, sDB + half * 64 * 128, j * BK + half * 32, qt * BQ, (int)(p * slabbh + b * H + h), 0);
            }
          bulk_commit();
          bulk_wait_read<0>();
          arrive(dbe);
        }
        bulk_wait<0>();                                   // this task's reduces have landed before the next task's reach the same elements
       }
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  int dbu = 0;
  const uint32_t qoff = lrow * D * 2;
  float dq[RW][16], lse[RW][2], dlt[RW][2];
  float rlive[RW];
  float s_[32], dp[32], db[32];
  uint32_t da[16];
  int st = 0, ph = 0, mst = 0, qb = 0;
  auto frag = [&](uint32_t tile, int ks, uint32_t (&a)[4]) { ldsm_x4(tile + qoff + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), a); };
  auto G = [&](int r) {                                   // r: this warpgroup's row 0..3 (stage row 4 w + r)
    if (r == 0) wait(sf(st), ph);
    const int rr = RW * w + r;
    const uint32_t bt = sBias(st) + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s_[8 * i2 + 0] = a0.x; s_[8 * i2 + 1] = a0.y; s_[8 * i2 + 2] = a1.x; s_[8 * i2 + 3] = a1.y;
      s_[8 * i2 + 4] = a2.x; s_[8 * i2 + 5] = a2.y; s_[8 * i2 + 6] = a3.x; s_[8 * i2 + 7] = a3.y;
    }
    uint32_t qa[2][4], oa[2][4];
    frag(sQ(rr, qb), 0, qa[0]); frag(sQ(rr, qb), 1, qa[1]); frag(sD(rr, qb), 0, oa[0]); frag(sD(rr, qb), 1, oa[1]);
    wg_fence();
    mma_rs_n64<0>(s_, qa[0], desc_k64(sKr(st, rr)), 1u);
    mma_rs_n64<0>(s_, qa[1], desc_k64(sKr(st, rr) + 32), 1u);
    mma_rs_n64<0>(dp, oa[0], desc_k64(sVr(st, rr)), 0u);
    mma_rs_n64<0>(dp, oa[1], desc_k64(sVr(st, rr) + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r) {
    const int rr = RW * w + r;
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_rs_n32<1>(dq[r], a, desc_mn64(sKr(mst, rr) + kk * 1024, KT * 2), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const float live = rlive[r];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int hf = (i >> 1) & 1;
      const float p = ex2f(fmaf(s_[i], scl, -lse[r][hf]));
      const float d = p * (dp[i] - dlt[r][hf]);
      dp[i] = d;
      db[i] = fmaf(d, live, db[i]);
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) da[i] = PACKP(dp[2 * i], dp[2 * i + 1]);
  };
  // the step's partial: warpgroup 2 writes its tile to the staging buffer (128B swizzle: 16-byte chunk c of a row at c ^ (row & 7)),
  // warpgroup 1 adds its own to it in place and hands the sum to the storer (one TMA reduce-add per half)
  auto flush = [&]() {
    if (w == 1) wait(dbe, (dbu & 1) ^ 1);
    else wait(dbx, dbu & 1);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * wi + g8 + 8 * hf, col = 8 * i + 2 * t4, half = col >> 5, c = (col & 31) >> 2;
        const uint32_t addr = sDB + half * 64 * 128 + row * 128 + ((c ^ (row & 7)) << 4) + (col & 3) * 4;
        float x = 0.f, y = 0.f;                          // warpgroup 2 stores its tile (x = y = 0), warpgroup 1 adds its own to it
        asm volatile("{ .reg .pred p; setp.eq.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n" : "+f"(x), "+f"(y) : "r"(addr), "r"(w) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(x + db[4 * i + 2 * hf]), "f"(y + db[4 * i + 2 * hf + 1]) : "memory");
      }
    if (w == 0) fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(w == 1 ? dbx : dbf);
    ++dbu;
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
  };
  auto release = [&]() { __syncwarp(); if (lane == 0) arrive(se(mst)); if (++mst == NS) mst = 0; };
  int lt = 0;
  for (int t = 0; t < nseg; ++t) {
   int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
   for (int g = g0; g < g1; ++g, ++lt) {
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int n = g * QR + RW * w + r;
      const long li = ((long)(b * N + min(n, N - 1)) * H + h) * ((S + 63) / 64 * 64) + qt * BQ + 16 * wi + g8;   // (lse / delta rows padded to 64: +inf / 0 past S)
      lse[r][0] = LSE[li]; lse[r][1] = LSE[li + 8]; dlt[r][0] = DELTA[li]; dlt[r][1] = DELTA[li + 8];
      rlive[r] = n < N ? 1.f : 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
    qb = lt % QDB;
    wait(qf(qb), (lt / QDB) & 1);
    G(0);
    wg_wait<0>();
    fence_regs(s_); fence_regs(dp);
    X(0);
    pack();
    for (int j = 0; j < KS; ++j) {
#pragma unroll
      for (int r = 1; r < RW; ++r) {
        G(r);
        M(r - 1);
        wg_wait<1>();
        fence_regs(s_); fence_regs(dp);
        X(r);
        wg_wait<0>();
        fence_regs(dq[r - 1]);
        pack();
      }
      flush();
      if (++st == NS) { st = 0; ph ^= 1; }
      if (j + 1 < KS) {
        G(0);
        M(RW - 1);
        wg_wait<1>();
        fence_regs(s_); fence_regs(dp);
        X(0);
        wg_wait<0>();
        fence_regs(dq[RW - 1]);
        release();
        pack();
      }
    }
    M(RW - 1);
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < RW; ++r) fence_regs(dq[r]);
    release();
    __syncwarp();
    if (lane == 0) arrive(qe(qb));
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
        { uint4* dq_dst = (qt * BQ + 16 * wi + g8 + 8 * hf < S) ? reinterpret_cast<uint4*>(DQ + (rbase + 8 * hf) * ldo + h * D + 8 * t4) : &g_dead_sink; *dq_dst = v; }   // a query past S: nothing stored
      }
    }
   }
  }
}

namespace {
auto bf16p(const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
void check_proj(const torch::Tensor& t, const torch::Tensor& q, const char* what) {
  const long S = q.size(2), N = q.size(1), ld = t.stride(2);
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.sizes() == q.sizes() && t.stride(4) == 1 && t.stride(3) == D &&
              t.stride(1) == S * ld && t.stride(0) == N * S * ld && ld % 8 == 0, what, ": [B, N, S, H, 32] bf16 projection layout");
}
CUtensorMap proj_map(const torch::Tensor& t, uint32_t rows_box, const char* what) {
  const long B = t.size(0), N = t.size(1), S = t.size(2), H = t.size(3);
  return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), (uint64_t)(B * N * S)}, {(uint64_t)t.stride(2)}, {32, rows_box}, CU_TENSOR_MAP_SWIZZLE_64B, what);
}
}  // namespace

// out[i] = sum_p slab[p][i] (p in order: deterministic), fp32, n4 float4 per slab
__global__ void __launch_bounds__(256) triattn_slab_sum_kernel(const float4* __restrict__ slab, float4* __restrict__ out, int P, long n4) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= n4) return;
  float4 a = slab[i];
  int p = 1;
  for (; p + 3 < P; p += 4) {                              // four loads in flight, added in slab order
    const float4 b0 = slab[(long)p * n4 + i], b1 = slab[(long)(p + 1) * n4 + i], b2 = slab[(long)(p + 2) * n4 + i], b3 = slab[(long)(p + 3) * n4 + i];
    a.x += b0.x; a.y += b0.y; a.z += b0.z; a.w += b0.w;
    a.x += b1.x; a.y += b1.y; a.z += b1.z; a.w += b1.w;
    a.x += b2.x; a.y += b2.y; a.z += b2.z; a.w += b2.w;
    a.x += b3.x; a.y += b3.y; a.z += b3.z; a.w += b3.w;
  }
  for (; p < P; ++p) { const float4 b = slab[(long)p * n4 + i]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
  out[i] = a;
}

// delta = rowsum(dout o out) fp32 [B, N, H, S]; dout / out [B, N, S, H, 32] bf16 (projection layout)
torch::Tensor triattn_delta(torch::Tensor dout, torch::Tensor out) {
  check_proj(dout, dout, "dout"); check_proj(out, dout, "out");
  const long B = dout.size(0), N = dout.size(1), S = dout.size(2), H = dout.size(3);
  auto delta = torch::empty({B, N, H, S}, dout.options().dtype(torch::kFloat32));
  const long rows = B * N * S;
  triattn_delta_kernel<<<(int)((rows * H + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf16p(dout), bf16p(out), delta.data_ptr<float>(), rows, (int)S, (int)H, dout.stride(2), out.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return delta;
}

// dK, dV of the core: q, k, v, dout [B, N, S, H, 32] bf16; sbias bf16 [B, H, S, S] (bias / scale); lse, delta fp32 [B, N, H, S]
std::vector<torch::Tensor> triattn_bwd_kv(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, torch::Tensor dout,
                                          torch::Tensor lse, torch::Tensor delta, double scale, c10::optional<torch::Tensor> dk_dst,
                                          c10::optional<torch::Tensor> dv_dst, bool native) {
  check_proj(q, q, "q"); check_proj(k, q, "k"); check_proj(v, q, "v"); check_proj(dout, q, "dout");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % 16 == 0, "S % 16 == 0");
  const long Sp = (S + kv::BK - 1) / kv::BK * kv::BK;   // the bias row length (the columns past S are -inf)
  TORCH_CHECK(sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.numel() == B * H * S * Sp, "sbias bf16 [B, H, S, Sp]");
  for (const auto* t : {&lse, &delta})
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == B * N * H * ((S + 63) / 64 * 64), "lse / delta fp32 [B, N, H, ceil64(S)]");
  auto dk = dk_dst.has_value() ? *dk_dst : torch::empty({B, N, S, H, D}, q.options());
  auto dv = dv_dst.has_value() ? *dv_dst : torch::empty({B, N, S, H, D}, q.options());
  check_proj(dk, q, "dk"); check_proj(dv, q, "dv");
  TORCH_CHECK(dk.stride(2) == dv.stride(2), "dk / dv: one row stride");
  CUtensorMap qm = proj_map(q, kv::BQ, "q"), dm = proj_map(dout, kv::BQ, "dout"), km = proj_map(k, kv::BK, "k"), vm = proj_map(v, kv::BK, "v");
  CUtensorMap kmt = proj_map(k, 64, "k"), vmt = proj_map(v, 64, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)Sp, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_kv_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, kv::SMEM)); attr = true; }
  // S % 128 == 64: the last 64-key tile is not a half-empty 128-key task but a task of 4 pair rows (2 a warpgroup) of the 64 live keys, in the same launch
  // native: every key tile is a 64-key task of 4 pair rows (the same kernel path at every S % 64 == 0)
  const bool tail = native || (S % kv::BK) != 0;   // the keys past the last whole 128-key tile: 64-key tail tasks (ceil(S % 128 / 64) of them)
  const long ntk = native ? (S + 63) / 64 : ((S % kv::BK) + 63) / 64;
  const long nfull = native ? 0 : B * H * ((N + kv::KR - 1) / kv::KR) * (tail ? S / kv::BK : (S + kv::BK - 1) / kv::BK);
  const long ntasks = nfull + (tail ? B * H * ((N + kv::KRT - 1) / kv::KRT) * ntk : 0);
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  triattn_bwd_kv_sm90<<<grid, kv::THREADS, kv::SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (int)N, (int)H, (int)S, (int)ntasks, (int)nfull, (int)ntk, (float)(scale * 1.4426950408889634), (float)scale, qm, dm, km, vm, kmt, vmt, bm,
      lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dk), bf16p(dv), (long)dk.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dk, dv};
}

// dQ and dbias of the core: q, k, v, dout [B, N, S, H, 32] bf16; sbias bf16 [B, H, S, S]; lse, delta fp32 [B, N, H, S];
// dbias: a zeroed fp32 [B, H, S, S] the partials are added into -> dq [B, N, S, H, 32] bf16
// dQ and dbias of the core (the row-split kernel: 64-query tiles, so any S % 64 == 0 has no tail): q, k, v, dout [B, N, S, H, 32] bf16;
// sbias bf16 [B, H, S, Sp]; lse, delta fp32 [B, N, H, S]; dbias: a zeroed fp32 [B, H, S, S] the partials are added into -> dq
torch::Tensor triattn_bwd_q(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, torch::Tensor dout, torch::Tensor lse,
                            torch::Tensor delta, double scale, torch::Tensor dbias, c10::optional<torch::Tensor> dq_dst, int64_t slabs, bool fresh) {
  check_proj(q, q, "q"); check_proj(k, q, "k"); check_proj(v, q, "v"); check_proj(dout, q, "dout");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % 16 == 0, "S % 16 == 0");
  const long Sp = (S + 127) / 128 * 128;
  TORCH_CHECK(sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.numel() == B * H * S * Sp, "sbias bf16 [B, H, S, Sp]");
  TORCH_CHECK(dbias.scalar_type() == torch::kFloat32 && dbias.is_contiguous() && dbias.numel() == B * H * S * S, "dbias fp32 [B, H, S, S]");
  for (const auto* t : {&lse, &delta})
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == B * N * H * ((S + 63) / 64 * 64), "lse / delta fp32 [B, N, H, ceil64(S)]");
  auto dq = dq_dst.has_value() ? *dq_dst : torch::empty({B, N, S, H, D}, q.options());
  check_proj(dq, q, "dq");
  CUtensorMap qm8 = proj_map(q, q8::BQ, "q"), dm8 = proj_map(dout, q8::BQ, "dout"), km8 = proj_map(k, q8::BK, "k"), vm8 = proj_map(v, q8::BK, "v");
  CUtensorMap bm8 = make_map<2>(sbias.data_ptr(), {(uint64_t)Sp, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  const long tiles8 = B * H * ((S + q8::BQ - 1) / q8::BQ), NG8 = (N + q8::QR - 1) / q8::QR;
  const long sms = num_sms(q.device().index());
  long want = slabs;
  if (want <= 0 && getenv("TB_SLABS")) want = atol(getenv("TB_SLABS"));
  long P8 = 1;
  if (want > 0) P8 = std::min<long>(want, NG8);
  else {   // the slab count (<= 16) with the shortest critical path: waves of the SMs x the groups of a task (x rows of a group), plus the reduce traffic (the model of h100_up64.q8_plan)
    double best = 1e30;
    for (long pc = 1; pc <= std::min<long>(16, NG8); ++pc) {
      const long nt = tiles8 * pc, waves = (nt + sms - 1) / sms, groups = (NG8 + pc - 1) / pc;
      const double cost = (double)(waves * groups * q8::QR) + 0.5 * (double)pc;
      if (cost < best - 1e-9) { best = cost; P8 = pc; }
    }
  }
  const bool sk = want <= 0 && getenv("TB_SK") != nullptr && atoi(getenv("TB_SK")) != 0;   // stream-K partition (see the kernel)
  long grid8 = 0;
  if (sk) {
    const long U = tiles8 * NG8, C = std::min<long>(sms, U);
    P8 = 1;
    for (long tile = 0; tile < tiles8; ++tile) {   // the most CTAs that touch one tile = the slabs
      const long x0 = tile * NG8, x1 = x0 + NG8 - 1;
      P8 = std::max(P8, ((x1 + 1) * C - 1) / U - ((x0 + 1) * C - 1) / U + 1);
    }
    grid8 = C;
  }
  fresh = fresh && !sk;                                    // stream-K slabs are added to from several CTAs: they need their zeros
  torch::Tensor slab8 = P8 > 1 ? (fresh ? torch::empty({P8, B, H, S, S}, dbias.options()) : torch::zeros({P8, B, H, S, S}, dbias.options())) : dbias;
  // [slabs, B, H, S, S] as a 4-D map (col, q, slab * B * H + b * H + h, 1): the rows of a tail query tile past S are clipped by the map, not written into the next head's rows
  CUtensorMap dbm8 = make_map<4>(slab8.data_ptr(), {(uint64_t)S, (uint64_t)S, (uint64_t)(P8 * B * H), 1}, {(uint64_t)S, (uint64_t)S * S, (uint64_t)(P8 * B * H) * S * S},
                                 {32, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "dbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  static bool attr8 = false;
  if (!attr8) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_q8_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, q8::SMEM)); attr8 = true; }
  const long nt8 = sk ? tiles8 * NG8 : tiles8 * P8;
  triattn_bwd_q8_sm90<<<sk ? (int)grid8 : (int)std::min<long>(nt8, sms), q8::THREADS, q8::SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (int)N, (int)H, (int)S, (int)nt8, (int)P8, sk ? 1 : 0, fresh ? 1 : 0, (long)(B * H), (float)(scale * 1.4426950408889634), (float)scale, qm8, dm8, km8, vm8, bm8, dbm8,
      lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (P8 > 1) {
    if (fresh) {                                           // dbias := the slabs' sum (overwritten: no zero fill, no add)
      const long n4 = dbias.numel() / 4;
      TORCH_CHECK(dbias.numel() % 4 == 0, "dbias elements % 4");
      triattn_slab_sum_kernel<<<(int)((n4 + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const float4*>(slab8.data_ptr<float>()), reinterpret_cast<float4*>(dbias.data_ptr<float>()), (int)P8, n4);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else dbias.add_(slab8.sum(0));
  }
  return dq;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_bwd_q", &triattn_bwd_q, "sm90 triangle-attention backward, query side (len64): dq [B, N, S, H, 32] bf16; dbias partials added into a fp32 [B, H, S, S]",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("dout"), py::arg("lse"), py::arg("delta"), py::arg("scale"), py::arg("dbias"),
        py::arg("dq_dst") = py::none(), py::arg("slabs") = 0, py::arg("fresh") = false);
  m.def("triattn_delta", &triattn_delta, "rowsum(dout o out) fp32 [B, N, H, S]");
  m.def("triattn_bwd_kv", &triattn_bwd_kv, "sm90 triangle-attention backward, key side (len64): (dk, dv) [B, N, S, H, 32] bf16",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("dout"), py::arg("lse"), py::arg("delta"), py::arg("scale"),
        py::arg("dk_dst") = py::none(), py::arg("dv_dst") = py::none(), py::arg("native") = false);
}
