// Triangle-attention core backward for H100 (sm_90a), D = 32, bf16 operands, fp32 accumulation.  With the forward's base-2 LSE,
// P = 2^(x - lse) (x = scale log2e q.k + log2e bias, the forward's logit), dP = dO V^T, Delta = rowsum(dO o O), dS = P o (dP - Delta):
//   dV = P^T dO,  dK = scale dS^T Q,  dQ = scale dS K,  dbias[b, h] = sum_n dS[b, n, h].
// The B200 kernel boundaries (b200_sources/triattn_sm100.cu): a key-owned dK / dV kernel and a query-owned dQ / dbias kernel, both
// recomputing P from the LSE (dS never reaches HBM).  Operands as the forward: q / k / v / dO [B, N, S, H, 32] (the projection
// layout), sbias = bf16(bias / scale) [B, H, S, S] -- the score accumulators start from it (bias^T for the key-owned kernel: the
// same tile through ldmatrix.trans), lse / delta fp32 [B, N, H, S].
#include <torch/extension.h>
#include <cstdlib>
#include "sm90.cuh"
#include "../../../_pdl.cuh"
using namespace sm90;

#ifndef TA_QWB
#define TA_QWB 1          // dQ (qw) kernel: 0 = each row reads the step's bias tile; 1 = row 1 reuses row 0's words; 2 = + the next step's words read under M(0)  (1 measured best: 2 is no better)
#endif
#ifndef TA_KVB
#define TA_KVB 0          // dK / dV kernel: 1 = row 1 of a step reuses the bias words row 0 read (the same tile; bit-identical, but measured 1.03 - 1.045x slower); 0 = it reads them again
#endif

namespace {
constexpr int D = 32;
inline bool bwd_pdl_on(long S = 128) {
  const char* v = std::getenv("FJE_TRIATTN_BWD_PDL");
  if (v) return !(v[0] == '0' && v[1] == '\0');
  return S <= 768;
}
}  // namespace
// Task decode without integer division (the host-precomputed-reciprocal identity of colabfold-cuda #1213, flash90.cuh @ 560f103a72d552ab5fd9cfd0aa9da2a266d7ce83):
// floor(x / d) = umulhi(x + 1, floor((2^32 - 1) / d)), exact while (x + 1) d <= 2^32 (udiv_domain checks it on the host).  The reciprocals are
// taken once per thread at kernel start; the decode runs once per task (dQ kernels: also over all the CTA's tasks).  The same tasks.
__device__ __forceinline__ uint32_t rcp_u(int d) { return 0xffffffffu / (uint32_t)d; }
__device__ __forceinline__ int udv(long x, uint32_t inv) { return (int)__umulhi((uint32_t)x + 1u, inv); }
inline void udiv_domain(long ntasks, long maxd, long P, long NG) {
  TORCH_CHECK((uint64_t)(ntasks + 1) * (uint64_t)maxd <= (1ull << 32) && (uint64_t)(P * NG + 1) * (uint64_t)P <= (1ull << 32),
              "triattn backward: too many tasks for the reciprocal decode");
}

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
#define TB_Q8 1           // query side: 0 = the one-warpgroup-per-query-block kernel, 1 = the window kernel at S = 256 .. 512 and the row-split
                          // kernel above, 2 = the row-split kernel always (two
                          // warpgroups sum their dbias partials in shared memory: S / 8 reduce-adds per element)
#endif
#ifndef TB_ABL
#define TB_ABL 0          // experiments (time only, wrong results): bit 8 drops the dbias
                          // TMA reduce-adds, bit 32 every other one, bit 64 three of four
#endif
#ifndef TB_L2H
#define TB_L2H -1         // L2 eviction hints of the query side (runtime flag l2h): bit 1 = Q / dO / K / V / bias loads evict_first, bit 2 = the dbias reduce-adds / stores evict_last,
                          // bit 4 = the slab sum reads evict_first.  -1: by the slab footprint (the slabs live in L2 only while they are <= 27 MB: measured), else the number itself
#endif
__device__ __forceinline__ uint64_t l2_pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t l2_pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p)); return p; }
__device__ __forceinline__ void load_2d_h(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void reduce_add_2d_h(const void* map, uint32_t src, int c0, int c1, uint64_t pol) {
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void store_2d_h(const void* map, uint32_t src, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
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
#define RDQ(m, s, c0, c1) do { if (l2h & 2) reduce_add_2d_h(m, s, c0, c1, pl_); else reduce_add_2d(m, s, c0, c1); } while (0)
#define STQ(m, s, c0, c1) do { if (l2h & 2) store_2d_h(m, s, c0, c1, pl_); else store_2d(m, s, c0, c1); } while (0)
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
constexpr int STG = BTQ * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);   // bytes of a stage: bias | per row (Q | dO | lse | Delta)
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + NS * STG + KR * 2 * KT * 2 + 256;
static_assert(SMEM <= 232448, "smem");
}  // namespace kv

__global__ void __launch_bounds__(kv::THREADS, 1) triattn_bwd_kv_sm90(
    int N, int H, int S, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,             // q / dO [B*N*S][H*32] bf16, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,             // k / v [B*N*S][H*32] bf16, box (32, 128), 64B swizzle
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,             // sbias [B*H*S][S] bf16, box (64, 64), 128B swizzle
    const float* __restrict__ LSE, const float* __restrict__ DELTA,   // [B, N, H, S]
    __nv_bfloat16* __restrict__ DK, __nv_bfloat16* __restrict__ DV, long ldo) {  // rows at stride ldo (H*32 when contiguous)
  using namespace kv;
  const int KTILES = S / BK, QS = S / BQ, NG = (N + KR - 1) / KR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sS = sa(smb), sKV = sS + NS * STG, bar0 = sKV + KR * 2 * KT * 2;
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BTQ * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };               // lse [64] | Delta [64]
  auto sK = [&](int r) { return sKV + r * 2 * KT * 2; };
  auto sV = [&](int r) { return sK(r) + KT * 2; };
  const uint32_t kvf = bar0, kve = bar0 + 8;                                     // K / V landed / count 8: fragments taken
  auto sf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 + 8 * (NS + s); };                    // count 8
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sS));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NS + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  const uint32_t iKT = rcp_u(KTILES), iH = rcp_u(H), iNG = rcp_u(NG);
  auto decode = [&](int t, int& b, int& h, int& kt, int& g) {   // (#1213: t % KTILES, then H, then NG, by reciprocals)
    int r = udv(t, iKT); kt = t - r * KTILES; const int r2 = udv(r, iH); h = r - r2 * H; b = udv(r2, iNG); g = r2 - b * NG;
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
        wait(kve, (lt & 1) ^ 1);
        expect_tx(kvf, KR * 2 * KT * 2);
        for (int r = 0; r < KR; ++r) {
          load_2d(&kmap, sK(r), kvf, h * D, row0(b, g * KR + r) + kt * BK);
          load_2d(&vmap, sV(r), kvf, h * D, row0(b, g * KR + r) + kt * BK);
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
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;   // ldmatrix: this lane's key row
  // ldmatrix.trans of the bias tile: lane -> (q row within an 8-block pair, key chunk)
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  // descriptors of the first stage's row-0 Q tile, moved by offsets (desc_off) for every stage / row / tile
#if TB_DESCOFF
  const uint64_t dK64 = desc_k64(sQr(0, 0)), dMN64 = desc_mn64(sQr(0, 0), QT * 2);
#define KDESC(off) desc_off(dK64, (off))
#define MDESC(off) desc_off(dMN64, (off))
#else
#define KDESC(off) desc_k64(sQr(0, 0) + (off))
#define MDESC(off) desc_mn64(sQr(0, 0) + (off), QT * 2)
#endif
  uint32_t ka[KR][2][4], va[KR][2][4];                   // K_r / V_r A fragments (the warp's 16 keys x 32 channels)
  float dk[KR][16], dv[KR][16];
  float st_[32], dp[32];                                 // S^T, then P^T; dP^T, then dS^T (fp32)
  uint32_t pa[16], sa_[16];                              // the previous sub-step's P^T / dS^T (bf16 A fragments)
  uint32_t kb[4][4];                                     // TA_KVB: row 0's bias words, reused by row 1 (the same tile)
  int st = 0, ph = 0, mst = 0;                           // stage cursor of the G phase; stage of the pending M phase
  int ys = 0;
#if TB_PP                                                // the two warpgroups take turns issuing their GEMMs
  int pp_left = 0;
  {
    const int mytasks = (int)blockIdx.x < ntasks ? (ntasks - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    pp_left = mytasks * (QS * KR - 1);
  }
  if (w == 1 && pp_left > 0) named_arrive(1, 256);
#define PPS() named_sync(1 + w, 256)
#define PPA() do { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } while (0)
#else
#define PPS() do {} while (0)
#define PPA() do {} while (0)
#endif
  auto G = [&](int r) {
    if (r == 0) wait(sf(st), ph);
    const uint32_t bt = sBias(st) + w * BQ * 128;        // this warpgroup's key half of the bias tile
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {                      // query blocks 2 i2, 2 i2 + 1
      const int qr = 16 * i2 + tq;
      uint32_t r4[4];
      if (!TA_KVB || r == 0) ldsm_x4_t(bt + qr * 128 + (((tch) ^ (qr & 7)) << 4), r4);
      else { r4[0] = kb[i2][0]; r4[1] = kb[i2][1]; r4[2] = kb[i2][2]; r4[3] = kb[i2][3]; }
      if (TA_KVB && r == 0 && KR > 1) { kb[i2][0] = r4[0]; kb[i2][1] = r4[1]; kb[i2][2] = r4[2]; kb[i2][3] = r4[3]; }
      // r4 = (key g, block 2 i2), (key g + 8, block 2 i2), (key g, block 2 i2 + 1), (key g + 8, block 2 i2 + 1)
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
      st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
    }
    wg_fence();
    const uint32_t qo = sQr(st, r) - sQr(0, 0);
    mma_rs_n64<0>(st_, ka[r][0], KDESC(qo), 1u);
    mma_rs_n64<0>(st_, ka[r][1], KDESC(qo + 32), 1u);
    mma_rs_n64<0>(dp, va[r][0], KDESC(qo + QT * 2), 0u);
    mma_rs_n64<0>(dp, va[r][1], KDESC(qo + QT * 2 + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r) {                                   // dV_r += P^T dO, dK_r += dS^T Q (the pending sub-step's stage mst)
    const uint32_t mo = sQr(mst, r) - sQr(0, 0);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BQ / 16; ++kk) {
      const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
      const uint32_t c[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
      mma_rs_n32<1>(dv[r], a, MDESC(mo + QT * 2 + kk * 1024), 1u);
      mma_rs_n32<1>(dk[r], c, MDESC(mo + kk * 1024), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const uint32_t lb = sLr(st, r);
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
  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
    int b, h, kt, g; decode(t, b, h, kt, g);
    wait(kvf, lt & 1);
#pragma unroll
    for (int r = 0; r < KR; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t off = lrow * D * 2 + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4);
        ldsm_x4(sK(r) + off, ka[r][ks]);
        ldsm_x4(sV(r) + off, va[r][ks]);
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
    G(0);
    wg_wait<0>();
    fence_regs(st_); fence_regs(dp);
    X(0);
    pack();
    for (int s = 0; s < QS; ++s) {
      // (s, 1): M(s, 0)
      TRK(0); PPS(); G(1); TRK(1);
      M(0); PPA(); TRK(2);
      wg_wait<1>(); TRK(3);
      fence_regs(st_); fence_regs(dp);
      X(1); TRK(4);
      if (++st == NS) { st = 0; ph ^= 1; }                // the G cursor moves to the next step
      wg_wait<0>(); TRK(5);
      fence_regs(dk[0]); fence_regs(dv[0]);
      release(false);
      pack(); TRK(6); ++ys;
      if (s + 1 < QS) {                                   // (s + 1, 0): M(s, 1)
        TRK(0); PPS(); G(0); TRK(1);
        M(1); PPA(); TRK(2);
        wg_wait<1>(); TRK(3);
        fence_regs(st_); fence_regs(dp);
        X(0); TRK(4);
        wg_wait<0>(); TRK(5);
        fence_regs(dk[1]); fence_regs(dv[1]);
        release(true);
        pack(); TRK(6); ++ys;
      }
    }
    M(1);                                                 // the last sub-step's M
    wg_wait<0>();
    fence_regs(dk[1]); fence_regs(dv[1]); fence_regs(dk[0]); fence_regs(dv[0]);
    release(true);
    // ---- epilogue: dK_r (x scale), dV_r -> bf16 -> [rows][H*32] (a quad transposes its words: 16 contiguous bytes a lane)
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

// ---------------------------------------------------------------------------------------------------------------------------------
// dQ and dbias.  Task = (b, h, 128-query tile) x QR = 4 pair rows; warpgroups 1 / 2 own queries 0-63 / 64-127.  The rows' Q / dO stay
// in shared memory for the task (ldmatrix'd per use); lse / Delta of the lane's two query rows in registers.  The keys stream in
// 64-wide steps (a stage = the bias tile shared by the rows, and per row K, V); a sub-step (step j, row r):
//   G:  S = bias + Q_r K^T,  dP = dO_r V^T               (RS wgmma, m64 queries x n64 keys; the same accumulator layout as the forward)
//   X:  P = 2^(S scale log2e - lse),  dS = P o (dP - Delta),  dbias += dS  (fp32, summed over the QR rows in registers)
//   M:  dQ_r += dS K                                     (RS wgmma, K MN-major from shared)
// with the rows innermost, so after a step's last row the warpgroup's 64 x 64 dbias partial is complete: it goes through a fp32 staging
// tile (128B swizzle) and one TMA reduce-add into dbias [B, H, S, S] (fp32, L2-resident) -- S / QR partials per element in all.
namespace qk {
constexpr int BQ = 128, BK = 64, QR = 4, NS = 2;
constexpr int QT = BQ * D;                                // Q / dO task tile [128 q][32], 64B swizzle (8 KiB)
constexpr int KT = BK * D;                                // K / V step tile [64 k][32] (4 KiB)
constexpr int BT = BQ * BK;                               // bias step tile [128 q][64 k], 128B swizzle (16 KiB)
constexpr int STG = BT * 2 + QR * 2 * KT * 2;             // bytes of a stage: bias | per row (K | V)
constexpr int DBT = 64 * 64 * 4;                          // a warpgroup's dbias staging tile, fp32 [2 halves][64 q][32 k] (16 KiB)
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + QR * 2 * QT * 2 + NS * STG + 2 * 2 * DBT + 256;
static_assert(SMEM <= 232448, "smem");
}  // namespace qk

__global__ void __launch_bounds__(qk::THREADS, 1) triattn_bwd_q_sm90(
    int N, int H, int S, int ntasks, int P, int fresh, int l2h, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,             // q / dO [B*N*S][H*32] bf16, box (32, 128), 64B swizzle
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,             // k / v, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,             // sbias [B*H*S][S] bf16, box (64, 128), 128B swizzle
    const __grid_constant__ CUtensorMap dbmap,            // dbias [B*H*S][S] fp32, box (32, 64), 128B swizzle (TMA reduce-add)
    const float* __restrict__ LSE, const float* __restrict__ DELTA,   // [B, N, H, S]
    __nv_bfloat16* __restrict__ DQ, long ldo) {           // rows at stride ldo (H*32 when contiguous)
  using namespace qk;
  const int QTILES = S / BQ, KS = S / BK, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sQD = sa(smb), sS = sQD + QR * 2 * QT * 2, sDB = sS + NS * STG, bar0 = sDB + 2 * 2 * DBT;
  auto sQ = [&](int r) { return sQD + r * 2 * QT * 2; };
  auto sD = [&](int r) { return sQ(r) + QT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sKr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * 2 * KT * 2; };
  auto sVr = [&](int s, int r) { return sKr(s, r) + KT * 2; };
  const uint32_t qf = bar0, qe = bar0 + 8;                                       // Q / dO landed / count 8: the task is done with them
  auto sf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 + 8 * (NS + s); };                    // count 8
  // dbias staging buffer (warpgroup w, buffer k): staged (count 4: the warpgroup's warps) / read by the reduce (the storer warp)
  auto dbf = [&](int w_, int k) { return bar0 + 16 + 8 * (2 * NS + 2 * w_ + k); };
  auto dbe = [&](int w_, int k) { return bar0 + 16 + 8 * (2 * NS + 4 + 2 * w_ + k); };
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sQD));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NS + k, 8); }
    for (int k = 0; k < 4; ++k) { bar_init(bars + 2 + 2 * NS + k, 4); bar_init(bars + 2 + 2 * NS + 4 + k, 1); }
    bar_init_fence();
  }
  __syncthreads();
  // Deterministic dbias: a chunk c = (tile (b, h, qt), slab p) owns the pair-row groups [g0, g1) of that tile and is run by ONE CTA, in
  // order; its TMA reduce-adds go to slab p of dbias [P][B*H*S][S].  Every element then receives its adds from one thread in a fixed
  // order (the storer drains each task's reduces before the next), and the slabs are summed in a fixed order afterwards.
  const uint32_t iP = rcp_u(P), iQT = rcp_u(QTILES), iH = rcp_u(H);
  auto decode = [&](int c, int& b, int& h, int& qt, int& g0, int& g1, int& p) {   // (#1213: the quotients by reciprocals; p NG <= P NG fits 32 bits)
    const int tile = udv(c, iP); p = c - tile * P;
    const int r = udv(tile, iQT); qt = tile - r * QTILES; b = udv(r, iH); h = r - b * H;
    g0 = udv((long)p * NG, iP); g1 = udv((long)(p + 1) * NG, iP);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
    }
    fjepdl::wait();
    if (tid == 0) {
      const uint64_t pf_ = l2_pol_first(); (void)pf_;
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
       int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
       for (int g = g0; g < g1; ++g, ++lt) {
        wait(qe, (lt & 1) ^ 1);
        expect_tx(qf, QR * 2 * QT * 2);
        for (int r = 0; r < QR; ++r) {
          LDQ(&qmap, sQ(r), qf, h * D, row0(b, g * QR + r) + qt * BQ);
          LDQ(&dmap, sD(r), qf, h * D, row0(b, g * QR + r) + qt * BQ);
        }
        for (int j = 0; j < KS; ++j) {
          wait(se(st), ph ^ 1);
          expect_tx(sf(st), STG);
          LDQ(&bmap, sBias(st), sf(st), j * BK, (b * H + h) * S + qt * BQ);
          for (int r = 0; r < QR; ++r) {
            LDQ(&kmap, sKr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
            LDQ(&vmap, sVr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
       }
      }
    } else if (tid == 32) {                               // the storer: each step's dbias partials -> TMA reduce-adds
      const uint64_t pl_ = l2_pol_last(); (void)pl_;
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
       int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
       for (int g = g0; g < g1; ++g) {
        for (int j = 0; j < KS; ++j, ++u) {
          const int k = u & 1;
          for (int w_ = 0; w_ < 2; ++w_) {
            wait(dbf(w_, k), (u >> 1) & 1);
            const uint32_t buf = sDB + (w_ * 2 + k) * DBT;
            for (int half = 0; half < 2; ++half)
              if (!(TB_ABL & 8) && !((TB_ABL & 32) && (j & 1)) && !((TB_ABL & 64) && (j & 3)))
              {   // fresh (uninitialised slabs): the slab's first group stores, the later groups add (a slab belongs to one task)
                if (fresh && g == g0) STQ(&dbmap, buf + half * 64 * 128, j * BK + half * 32, (long)p * slabrows + (b * H + h) * S + qt * BQ + 64 * w_);
                else RDQ(&dbmap, buf + half * 64 * 128, j * BK + half * 32, (long)p * slabrows + (b * H + h) * S + qt * BQ + 64 * w_);
              }
          }
          bulk_commit();
          bulk_wait_read<0>();
          for (int w_ = 0; w_ < 2; ++w_) arrive(dbe(w_, k));
        }
        bulk_wait<0>();                                   // this task's reduces have landed before the next task's reach the same elements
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
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  int dbu = 0;                                            // this warpgroup's flushes so far (buffer dbu & 1)
  const uint32_t qoff = lrow * D * 2;                     // this lane's ldmatrix row of the Q / dO tiles
  float dq[QR][16], lse[QR][2], dlt[QR][2];
  float rlive[QR];
  float s_[32], dp[32], db[32];                           // S then P; dP then dS; the step's dbias partial
  uint32_t da[16];                                        // the pending sub-step's dS (bf16 A fragments)
  int st = 0, ph = 0, mst = 0;                            // G stage cursor; pending M's stage
  auto frag = [&](uint32_t tile, int ks, uint32_t (&a)[4]) { ldsm_x4(tile + qoff + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), a); };
  auto G = [&](int r) {
    if (r == 0) wait(sf(st), ph);
    const uint32_t bt = sBias(st) + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {                      // key blocks 2 i2, 2 i2 + 1
      uint32_t r4[4];
      ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s_[8 * i2 + 0] = a0.x; s_[8 * i2 + 1] = a0.y; s_[8 * i2 + 2] = a1.x; s_[8 * i2 + 3] = a1.y;
      s_[8 * i2 + 4] = a2.x; s_[8 * i2 + 5] = a2.y; s_[8 * i2 + 6] = a3.x; s_[8 * i2 + 7] = a3.y;
    }
    const uint32_t aq = sQ(r) + (uint32_t)(64 * w * D * 2), ad = sD(r) + (uint32_t)(64 * w * D * 2);
    wg_fence();
    mma_ss_n64<0, 0>(s_, desc_k64(aq), desc_k64(sKr(st, r)), 1u);
    mma_ss_n64<0, 0>(s_, desc_k64(aq + 32), desc_k64(sKr(st, r) + 32), 1u);
    mma_ss_n64<0, 0>(dp, desc_k64(ad), desc_k64(sVr(st, r)), 0u);
    mma_ss_n64<0, 0>(dp, desc_k64(ad + 32), desc_k64(sVr(st, r) + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r) {                                   // dQ_r += dS K (the pending sub-step, stage mst)
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_rs_n32<1>(dq[r], a, desc_mn64(sKr(mst, r) + kk * 1024, KT * 2), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const float live = rlive[r];                          // 0 for a padding row (computed on row N - 1): not part of dbias
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int hf = (i >> 1) & 1;                        // accumulator rows g (words 0, 1 of a block) / g + 8 (words 2, 3)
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
  // the step's dbias partial -> fp32 staging [2 halves][64 q][32 k] (128B swizzle: 16-byte chunk c of a row at c ^ (row & 7)) ->
  // one TMA reduce-add per half, issued by one thread; the staging buffer is double-buffered across steps
  auto flush = [&](int b, int h, int qt, int j) {
    const int k = dbu & 1;
    const uint32_t buf = sDB + (w * 2 + k) * DBT;
    wait(dbe(w, k), ((dbu >> 1) & 1) ^ 1);                // the reduce issued from this buffer two steps ago has read it
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * wi + g8 + 8 * hf, col = 8 * i + 2 * t4, half = col >> 5, c = (col & 31) >> 2;
        const uint32_t addr = buf + half * 64 * 128 + row * 128 + ((c ^ (row & 7)) << 4) + (col & 3) * 4;
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(db[4 * i + 2 * hf]), "f"(db[4 * i + 2 * hf + 1]) : "memory");
      }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(dbf(w, k));                    // the storer warp issues the reduce-add
    ++dbu;
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
  };
  auto release = [&]() { __syncwarp(); if (lane == 0) arrive(se(mst)); if (++mst == NS) mst = 0; };
#if TB_PPQ                                               // ping-pong on the query side: measured 11-13 % slower, off
  int pp_left = 0;
  {
    const int mytasks = (int)blockIdx.x < ntasks ? (ntasks - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    pp_left = mytasks * (KS * QR - 1);
  }
  if (w == 1 && pp_left > 0) named_arrive(1, 256);
#define PQS() named_sync(1 + w, 256)
#define PQA() do { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } while (0)
#else
#define PQS() do {} while (0)
#define PQA() do {} while (0)
#endif
  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
   int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
   for (int g = g0; g < g1; ++g, ++lt) {
#pragma unroll
    for (int r = 0; r < QR; ++r) {
      const long li = ((long)(b * N + min(g * QR + r, N - 1)) * H + h) * S + qt * BQ + 64 * w + 16 * wi + g8;
      lse[r][0] = LSE[li]; lse[r][1] = LSE[li + 8]; dlt[r][0] = DELTA[li]; dlt[r][1] = DELTA[li + 8];
      rlive[r] = g * QR + r < N ? 1.f : 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
    wait(qf, lt & 1);
    G(0);                                                 // sub-step (0, 0): no pending M
    wg_wait<0>();
    fence_regs(s_); fence_regs(dp);
    X(0);
    pack();
    for (int j = 0; j < KS; ++j) {
#pragma unroll
      for (int r = 1; r < QR; ++r) {                      // (j, r): M(j, r - 1)
        PQS(); G(r);
        M(r - 1); PQA();
        wg_wait<1>();
        fence_regs(s_); fence_regs(dp);
        X(r);
        wg_wait<0>();
        fence_regs(dq[r - 1]);
        pack();
      }
      flush(b, h, qt, j);                                 // the step's dbias is complete
      if (++st == NS) { st = 0; ph ^= 1; }
      if (j + 1 < KS) {                                   // (j + 1, 0): M(j, QR - 1)
        PQS(); G(0);
        M(QR - 1); PQA();
        wg_wait<1>();
        fence_regs(s_); fence_regs(dp);
        X(0);
        wg_wait<0>();
        fence_regs(dq[QR - 1]);
        release();
        pack();
      }
    }
    M(QR - 1);
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < QR; ++r) fence_regs(dq[r]);
    release();
    __syncwarp();
    if (lane == 0) arrive(qe);                            // Q / dO of the task are no longer read (G phases done)
    // ---- epilogue: dQ_r x scale -> bf16 -> [rows][H*32]
#pragma unroll
    for (int r = 0; r < QR; ++r) {
      const int n = g * QR + r;
      if (n >= N) continue;
      const long rbase = (long)row0(b, n) + qt * BQ + 64 * w + 16 * wi + g8;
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
// dQ and dbias, row-split variant (TB_Q8): task = (b, h, 64-query tile) x 8 pair rows; warpgroup 1 / 2 own rows 0-3 / 4-7 (all 64 queries).
// Per step the two warpgroups' 64 x 64 dbias partials are summed through shared memory (warpgroup 2 stages its tile, warpgroup 1 adds its
// own to it in place) and ONE TMA reduce-add leaves per step: S / 8 partials per element instead of S / 4.  The sum order is fixed
// (rows 4-7, then rows 0-3 added), the slabs as before: deterministic.
// 3-D bulk reduce-add (no swizzle): the dbias staging tile of the row-split kernel is stored as [4 column blocks of 8][64 rows][8 floats]
// (a warp's STS.64 / LDS.64 of 8 rows x 32 B are then 256 contiguous bytes: no bank conflict, which the 128B-swizzled [64][32] layout had)
__device__ __forceinline__ void reduce_add_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
namespace q8 {
constexpr int BQ = 64, BK = 64, RW = 4, QR = 8, NS = 2;
constexpr int QT = BQ * D;                                // Q / dO row tile [64 q][32] (4 KiB), 64B swizzle
constexpr int KT = BK * D;                                // K / V step tile [64 k][32] (4 KiB)
constexpr int BT = BQ * BK;                               // bias step tile [64 q][64 k], 128B swizzle (8 KiB)
constexpr int STG = BT * 2 + QR * 2 * KT * 2;             // bias | per row (K | V)
constexpr int DBT = 64 * 64 * 4;                          // fp32 staging tile [2 halves][64 q][32 k] (16 KiB)
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + QR * 2 * QT * 2 + NS * STG + DBT + 256;
static_assert(SMEM <= 232448, "smem");
}  // namespace q8

__global__ void __launch_bounds__(q8::THREADS, 1) triattn_bwd_q8_sm90(
    int N, int H, int S, int ntasks, int P, int fresh, int l2h, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,             // q / dO [B*N*S][H*32] bf16, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,             // k / v, box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,             // sbias [B*H*S][S] bf16, box (64, 64), 128B swizzle
    const __grid_constant__ CUtensorMap dbmap,            // dbias slabs viewed [S / 8][P*B*H*S][8] fp32, box (8, 64, 4), no swizzle (TMA reduce-add)
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    __nv_bfloat16* __restrict__ DQ, long ldo) {
  using namespace q8;
  const int QTILES = S / BQ, KS = S / BK, NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sQD = sa(smb), sS = sQD + QR * 2 * QT * 2, sDB = sS + NS * STG, bar0 = sDB + DBT;
  auto sQ = [&](int r) { return sQD + r * 2 * QT * 2; };
  auto sD = [&](int r) { return sQ(r) + QT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sKr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * 2 * KT * 2; };
  auto sVr = [&](int s, int r) { return sKr(s, r) + KT * 2; };
  const uint32_t qf = bar0, qe = bar0 + 8;
  auto sf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 + 8 * (NS + s); };                    // count 8
  const uint32_t dbx = bar0 + 16 + 8 * 2 * NS;          // warpgroup 2's partial staged (count 4)
  const uint32_t dbf = dbx + 8;                          // the sum is complete (count 4: warpgroup 1's warps)
  const uint32_t dbe = dbx + 16;                         // the reduce has read the buffer (count 1: the storer)
  // role split, warp-uniform by construction (shfl): only then does ptxas budget the consumer path by its setmaxnreg value (232) instead of
  // the launch allocation (168); triattn_bwd_q8_sm90 spilled 152 B in its sub-step loop without it (16 % of the kernel at L512)
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sQD));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NS + k, 8); }
    bar_init(bars + 2 + 2 * NS, 4); bar_init(bars + 3 + 2 * NS, 4); bar_init(bars + 4 + 2 * NS, 1);
    bar_init_fence();
  }
  __syncthreads();
  const uint32_t iP = rcp_u(P), iQT = rcp_u(QTILES), iH = rcp_u(H);
  auto decode = [&](int c, int& b, int& h, int& qt, int& g0, int& g1, int& p) {   // (#1213: the quotients by reciprocals; p NG <= P NG fits 32 bits)
    const int tile = udv(c, iP); p = c - tile * P;
    const int r = udv(tile, iQT); qt = tile - r * QTILES; b = udv(r, iH); h = r - b * H;
    g0 = udv((long)p * NG, iP); g1 = udv((long)(p + 1) * NG, iP);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
    }
    fjepdl::wait();
    if (tid == 0) {
      const uint64_t pf_ = l2_pol_first(); (void)pf_;
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
       int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
       for (int g = g0; g < g1; ++g, ++lt) {
        wait(qe, (lt & 1) ^ 1);
        expect_tx(qf, QR * 2 * QT * 2);
        for (int r = 0; r < QR; ++r) {
          LDQ(&qmap, sQ(r), qf, h * D, row0(b, g * QR + r) + qt * BQ);
          LDQ(&dmap, sD(r), qf, h * D, row0(b, g * QR + r) + qt * BQ);
        }
        for (int j = 0; j < KS; ++j) {
          wait(se(st), ph ^ 1);
          expect_tx(sf(st), STG);
          LDQ(&bmap, sBias(st), sf(st), j * BK, (b * H + h) * S + qt * BQ);
          for (int r = 0; r < QR; ++r) {
            LDQ(&kmap, sKr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
            LDQ(&vmap, sVr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
       }
      }
    } else if (tid == 32) {                               // the storer: each step's summed dbias -> TMA reduce-adds
      const uint64_t pl_ = l2_pol_last(); (void)pl_;
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
       int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
       for (int g = g0; g < g1; ++g) {
        for (int j = 0; j < KS; ++j, ++u) {
          wait(dbf, u & 1);
          for (int half = 0; half < 2; ++half) {
            const int c1 = (int)((long)p * slabrows + (b * H + h) * S + qt * BQ), c2 = (j * BK + half * 32) >> 3;
            // several slabs, or one uninitialised dbias (`fresh`): the first group writes it, the later groups add
            if ((P > 1 || fresh) && g == g0) store_3d(&dbmap, sDB + half * 64 * 128, 0, c1, c2);
            else if (!(TB_ABL & 8)) reduce_add_3d(&dbmap, sDB + half * 64 * 128, 0, c1, c2);
          }
          bulk_commit();
          bulk_wait_read<0>();
          arrive(dbe);
        }
        // the group's stores / reduces have landed before the next group's (or task's) reach the same elements
        bulk_wait<0>();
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
  int dbu = 0;
  float dq[RW][16], lse[RW][2], dlt[RW][2];
  int lim = 0;                                            // this warpgroup's live rows of the task: row r is live iff r < lim
  float s_[32], dp[32], db[32];
  uint32_t da[16];
  int st = 0, ph = 0, mst = 0;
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
    wg_fence();                                           // Q / dO from shared (SS): no A fragments held in registers across the GEMMs
    mma_ss_n64<0, 0>(s_, desc_k64(sQ(rr)), desc_k64(sKr(st, rr)), 1u);
    mma_ss_n64<0, 0>(s_, desc_k64(sQ(rr) + 32), desc_k64(sKr(st, rr) + 32), 1u);
    mma_ss_n64<0, 0>(dp, desc_k64(sD(rr)), desc_k64(sVr(st, rr)), 0u);
    mma_ss_n64<0, 0>(dp, desc_k64(sD(rr) + 32), desc_k64(sVr(st, rr) + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r) {
    const int rr = RW * w + r;
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_rs_n32<1>(dq[r], a, desc_mn64(sKr(mst, rr) + kk * 1024, KT * 2), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const float live = r < lim ? 1.f : 0.f;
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
  // the step's partial: warpgroup 2 writes its tile to the staging buffer ([half][col block of 8][row][8 floats], no swizzle),
  // warpgroup 1 adds its own to it in place and hands the sum to the storer (one TMA reduce-add per half)
  auto flush = [&]() {
    if (w == 1) wait(dbe, (dbu & 1) ^ 1);
    else wait(dbx, dbu & 1);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * wi + g8 + 8 * hf;
        const uint32_t addr = sDB + (i >> 2) * 64 * 128 + (i & 3) * 64 * 32 + row * 32 + 8 * t4;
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
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
   int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
   for (int g = g0; g < g1; ++g, ++lt) {
    lim = N - (g * QR + RW * w);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int n = g * QR + RW * w + r;
      const long li = ((long)(b * N + min(n, N - 1)) * H + h) * S + qt * BQ + 16 * wi + g8;
      lse[r][0] = LSE[li]; lse[r][1] = LSE[li + 8]; dlt[r][0] = DELTA[li]; dlt[r][1] = DELTA[li + 8];
#pragma unroll
      for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
    wait(qf, lt & 1);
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
    if (lane == 0) arrive(qe);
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
// dQ and dbias with the task's whole dbias partial held in shared memory (S = 256 .. 512).  Task = (b, h, 64-query tile, slab p of the pair
// rows); its CTA keeps db[64 q][S] fp32 -- the window -- over ALL its pair rows and stores it ONCE into slab p: the TMA reduce-adds of the
// kernels above (S / 4 or S / 8 partials per element: 25 % of the time at S = 384) and the zeroing of the slabs are gone.
// Warpgroups 1 / 2 own RW = 2 rows each of a group of 4.  K / V rows stream through a ring of RN row slots per warpgroup, a row's Q / dO slot is
// refilled as soon as its last G is done, and the sub-steps run through group and task boundaries (G of the next group's row 0 overlaps
// M of the last row, a finished row's epilogue runs under the next GEMMs): no pipeline bubble per group.
// Order of the sums (deterministic): groups ascending, in a group warpgroup 2's rows then warpgroup 1's; then the slabs ascending.
// The step order of the two warpgroups needs S / 64 > NB: warpgroup 2 is at most NB steps ahead (the bias ring), so it never meets
// warpgroup 1 of the previous group on a window tile.
namespace qw {
constexpr int BQ = 64, BK = 64, NB = 2, RW = 2, QR = 2 * RW, MAXK = 8;
constexpr int QT = BQ * D * 2, KT = BK * D * 2, BT = BQ * BK * 2, WT = 64 * 64 * 4;   // bytes of a Q / dO row tile, K / V row tile, bias tile, window tile
constexpr int THREADS = 384, HEAD = 1024;                 // HEAD: the mbarriers
constexpr int smem_bytes(int ks, int rn) { return 1024 + HEAD + QR * 2 * QT + NB * BT + 2 * rn * 2 * KT + ks * WT; }
constexpr int ring(int ks) { return ks <= 6 ? 5 : 3; }    // what fits next to the window
static_assert(smem_bytes(6, 5) <= 232448 && smem_bytes(MAXK, 3) <= 232448, "smem");
}  // namespace qw

template <int RN>
__global__ void __launch_bounds__(qw::THREADS, 1) triattn_bwd_qw_sm90(
    int N, int H, int S, int ntasks, int P, long slabrows, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,             // the maps of triattn_bwd_q8_sm90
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
  auto sQ = [&](int w, int r) { return base + OQ + (w * RW + r) * 2 * QT; };    // Q | dO
  auto sK = [&](int w, int s) { return base + OKV + (w * RN + s) * 2 * KT; };   // K | V
  auto bar = [&](int k) { return base + 8 * k; };
  auto qf = [&](int w, int r) { return bar(w * RW + r); };                // landed / count 4: the owner warpgroup is done with it
  auto qe = [&](int w, int r) { return bar(8 + w * RW + r); };
  auto kf = [&](int w, int s) { return bar(16 + w * RN + s); };
  auto ke = [&](int w, int s) { return bar(32 + w * RN + s); };
  auto bf = [&](int s) { return bar(48 + s); };
  auto be = [&](int s) { return bar(50 + s); };                           // count 8
  auto wx = [&](int j) { return bar(56 + j); };                           // window tile j: warpgroup 2 has added its rows of the group (count 4)
  auto wf = [&](int j) { return bar(64 + j); };                           // ... is complete for the task (count 4)
  auto we = [&](int j) { return bar(72 + j); };                           // ... has been read by the storer (count 1)
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;   // warp-uniform role: see triattn_bwd_q8_sm90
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
  const uint32_t iP = rcp_u(P), iQT = rcp_u(QTILES), iH = rcp_u(H);
  auto decode = [&](int c, int& b, int& h, int& qt, int& g0, int& g1, int& p) {   // (#1213: the quotients by reciprocals; p NG <= P NG fits 32 bits)
    const int tile = udv(c, iP); p = c - tile * P;
    const int r = udv(tile, iQT); qt = tile - r * QTILES; b = udv(r, iH); h = r - b * H;
    g0 = udv((long)p * NG, iP); g1 = udv((long)(p + 1) * NG, iP);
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
    } else if (tid == 32) {                               // the storer: a task's finished window tiles -> slab p
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++u) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        const int rw = (int)((long)p * slabrows + (b * H + h) * S + qt * BQ);
        for (int j = 0; j < KS; ++j) {
          wait(wf(j), u & 1);
          for (int half = 0; half < 2; ++half) {
            const uint32_t src = sWin(j) + half * (WT / 2);
            const int c2 = (j * BK + half * 32) >> 3;
            if (P > 1) store_3d(&dbmap, src, 0, rw, c2);
            else reduce_add_3d(&dbmap, src, 0, rw, c2);   // one slab: straight into the caller's dbias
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
  float dq[RW][16], lse[RW][2], dlt[RW][2], s_[32], dp[32], db[32];
  uint32_t da[16];
  // TA_QWB: the step's bias words (16 registers).  1: row 1 reuses the words row 0 read (both rows of a step read the same tile); 2: also the next step's
  // words are read right behind M(0), under the GEMMs (the idea of colabfold-cuda #1226, tok90.cuh @ 4b8dd07f).  The same values: bit-identical
  uint32_t bw[4][4];
  bool bpre = false;                                      // TA_QWB 2: bw holds the next step's words
  int y = 0;                                              // sub-step (of row 0 of the current step) since the start: the ring cursors follow from it
  int t = blockIdx.x, u = 0, g = 0, gend = 0, lg = 0;     // task, tasks so far, group, the task's end, groups so far
  bool first = true;                                      // the task's first group: the window is written, not added to
  int lim = 0, plim = 0;                                  // live rows of the group (row r is live iff r < lim) / of the previous group
  long li = 0, off = 0, poff = 0;                         // LSE / DELTA index and DQ element of the group's row 0 / the previous group's DQ element
  auto coords = [&]() {
    int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
    const int n = g * QR + RW * w, q0 = qt * BQ + 16 * wi + g8;
    lim = N - n;
    li = ((long)(b * N + n) * H + h) * S + q0;
    off = ((long)(b * N + n) * S + q0) * ldo + h * D + 8 * t4;
#pragma unroll
    for (int r = 0; r < RW; ++r) {                        // a padding row runs on row N - 1
      const long i = li + (long)min(r, lim - 1) * H * S;
      lse[r][0] = LSE[i]; lse[r][1] = LSE[i + 8]; dlt[r][0] = DELTA[i]; dlt[r][1] = DELTA[i + 8];
    }
  };
  auto bload = [&](int sc) {                              // the words of step sc's bias tile into bw (waits for the tile)
    wait(bf(sc % NB), (sc / NB) & 1);
    const uint32_t bt = base + OB + (sc % NB) * BT + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), bw[i2]);
  };
  auto G = [&](int r) {
    const int yy = y + r, ks = yy % RN, sc = y / RW;
    if (TA_QWB == 0) { if (r == 0) wait(bf(sc % NB), (sc / NB) & 1); }
    else if (r == 0) { if (!bpre) bload(sc); bpre = false; }
    wait(kf(w, ks), (yy / RN) & 1);
    const uint32_t bt = base + OB + (sc % NB) * BT + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      if (TA_QWB == 0) ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      else { r4[0] = bw[i2][0]; r4[1] = bw[i2][1]; r4[2] = bw[i2][2]; r4[3] = bw[i2][3]; }
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s_[8 * i2 + 0] = a0.x; s_[8 * i2 + 1] = a0.y; s_[8 * i2 + 2] = a1.x; s_[8 * i2 + 3] = a1.y;
      s_[8 * i2 + 4] = a2.x; s_[8 * i2 + 5] = a2.y; s_[8 * i2 + 6] = a3.x; s_[8 * i2 + 7] = a3.y;
    }
    const uint32_t aq = sQ(w, r), ak = sK(w, ks);
    wg_fence();
    mma_ss_n64<0, 0>(s_, desc_k64(aq), desc_k64(ak), 1u);
    mma_ss_n64<0, 0>(s_, desc_k64(aq + 32), desc_k64(ak + 32), 1u);
    mma_ss_n64<0, 0>(dp, desc_k64(aq + QT), desc_k64(ak + KT), 0u);
    mma_ss_n64<0, 0>(dp, desc_k64(aq + QT + 32), desc_k64(ak + KT + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r, int ym) {                           // ym: the sub-step the pending dS belongs to
    const uint32_t ak = sK(w, ym % RN);
    wg_fence();                                           // explicit: the compiler-inserted one serialised the GEMMs (ptxas C7520, 1.3-1.6x slower)
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_rs_n32<1>(dq[r], a, desc_mn64(ak + kk * 1024, KT), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const float live = r < lim ? 1.f : 0.f;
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
  auto signal = [&](uint32_t b) { if (lane == 0) arrive(b); };
  // window tile j += this warpgroup's rows of the step: [8 column blocks of 8][64 rows][8 floats] (no bank conflicts); warpgroup 2 first
  auto flush = [&](int j) {
    if (w == 0) wait(wx(j), lg & 1);
    else if (first) wait(we(j), (u & 1) ^ 1);             // the storer has read the previous task's tile
    const int add = w == 0 || !first;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint32_t addr = sWin(j) + i * 64 * 32 + (16 * wi + g8 + 8 * hf) * 32 + 8 * t4;
        float x0 = 0.f, x1 = 0.f;
        asm volatile("{ .reg .pred p; setp.ne.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n" : "+f"(x0), "+f"(x1) : "r"(addr), "r"(add) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(x0 + db[4 * i + 2 * hf]), "f"(x1 + db[4 * i + 2 * hf + 1]) : "memory");
      }
    const bool done = w == 0 && g + 1 == gend;
    if (done) fence_proxy_async();
    __syncwarp();
    if (w == 1) signal(wx(j));
    else if (done) signal(wf(j));
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
  };
  // row r's dQ is complete: x scale -> bf16 -> DQ (group offset o; a padding row is not stored)
  auto finish = [&](int r, long o, bool live) {
    if (live) {
      __nv_bfloat16* dst = DQ + o + (long)r * S * ldo;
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
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) db[i] = 0.f;
  int left = 0;                                           // groups this CTA still runs
  for (int c = t; c < ntasks; c += gridDim.x) { int b, h, qt, g0, g1, p; decode(c, b, h, qt, g0, g1, p); left += g1 - g0; }
  { int b, h, qt, p; decode(t, b, h, qt, g, gend, p); }
  coords();
  wait(qf(w, 0), 0);
  G(0);                                                   // the only sub-step without a pending M
  wg_wait<0>();
  fence_regs(s_); fence_regs(dp);
  X(0);
  pack();
  for (; left > 0; --left) {
    for (int j = 0; j < KS; ++j) {
      const bool jl = j == KS - 1;
      if (j == 0) wait(qf(w, 1), lg & 1);                 // row 1: M(row 0) pending
      G(1);
      M(0, y);
      if (TA_QWB == 2 && !(jl && left == 1)) { bload(y / RW + 1); bpre = true; }   // the next step's bias words, under G(1) / M(0)
      if (j == 0 && lg > 0) finish(1, poff, 1 < plim);    // the previous group's row 1, under the GEMMs
      wg_wait<1>();
      fence_regs(s_); fence_regs(dp);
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
        poff = off; plim = lim; ++lg; first = false;
        if (++g == gend) { t += gridDim.x; ++u; first = true; int b, h, qt, p; decode(t, b, h, qt, g, gend, p); }
        coords();
        wait(qf(w, 0), lg & 1);
      }
      y += RW;
      G(0);                                               // row 0 of the next step (or group): M(row 1) pending
      M(1, y - 1);
      if (jl) finish(0, poff, 0 < plim);
      wg_wait<1>();
      fence_regs(s_); fence_regs(dp);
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
  finish(0, off, 0 < lim);
  wg_wait<0>();
  fence_regs(dq[1]);
  finish(1, off, 1 < lim);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// dQ and dbias for S > 512 (L = 768, 1024, ...): per-WG 4-slot KV ring + double-buffered sDB[2] + early qe release
// (overlaps next group's Q/dO TMA loads with M(RW-1) and DQ global stores) + L2::evict_last on dbias reduces (0 spills).
namespace q8r {
constexpr int BQ = 64, BK = 64, NB = 2, RW = 4, QR = 2 * RW, RN = 4, NDB = 2;
constexpr int QT = BQ * D * 2, KT = BK * D * 2, BT = BQ * BK * 2, DBT = 64 * 64 * 4;
constexpr int THREADS = 384, HEAD = 1024;
constexpr uint32_t OQ = HEAD, OB = OQ + QR * 2 * QT, OKV = OB + NB * BT, ODB = OKV + 2 * RN * 2 * KT;
constexpr int SMEM = 1024 + (int)(ODB + NDB * DBT);
static_assert(SMEM <= 232448, "q8r smem");
}  // namespace q8r

__global__ void __launch_bounds__(q8r::THREADS, 1) triattn_bwd_q8r_sm90(
    int N, int H, int S, int ntasks, int P, int fresh, int l2h, long slabrows, float scl, float scale,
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
  const uint32_t qf = bar(0), qe = bar(1);
  auto kf = [&](int w, int ks) { return bar(2 + w * RN + ks); };
  auto ke = [&](int w, int ks) { return bar(10 + w * RN + ks); };
  auto bf = [&](int st) { return bar(18 + st); };
  auto be = [&](int st) { return bar(20 + st); };
  auto dbx = [&](int sl) { return bar(22 + sl); };
  auto dbf = [&](int sl) { return bar(24 + sl); };
  auto dbe = [&](int sl) { return bar(26 + sl); };
  const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), lane = tid & 31;
  if (tid == 0) {
    auto init = [&](uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory"); };
    init(qf, 1); init(qe, 8);
    for (int w = 0; w < 2; ++w)
      for (int s = 0; s < RN; ++s) { init(kf(w, s), 1); init(ke(w, s), 4); }
    for (int s = 0; s < NB; ++s) { init(bf(s), 1); init(be(s), 8); }
    for (int s = 0; s < NDB; ++s) { init(dbx(s), 4); init(dbf(s), 4); init(dbe(s), 1); }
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
      const uint64_t pf_ = l2_pol_first(); (void)pf_;
      int lt = 0, bs = 0, bph = 0, ks = 0, kph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g, ++lt) {
          wait(qe, (lt & 1) ^ 1);
          expect_tx(qf, QR * 2 * QT);
          for (int w = 0; w < 2; ++w)
            for (int r = 0; r < RW; ++r) {
              const int rw = row0(b, g * QR + RW * w + r);
              LDQ(&qmap, sQ(w, r), qf, h * D, rw + qt * BQ);
              LDQ(&dmap, sQ(w, r) + QT, qf, h * D, rw + qt * BQ);
            }
          for (int j = 0; j < KS; ++j) {
            wait(be(bs), bph ^ 1);
            expect_tx(bf(bs), BT);
            LDQ(&bmap, base + OB + bs * BT, bf(bs), j * BK, (b * H + h) * S + qt * BQ);
            bs ^= 1; if (bs == 0) bph ^= 1;
            for (int r = 0; r < RW; ++r) {
              for (int w = 0; w < 2; ++w) {
                const int rw = row0(b, g * QR + RW * w + r);
                wait(ke(w, ks), kph ^ 1);
                expect_tx(kf(w, ks), 2 * KT);
                LDQ(&kmap, sK(w, ks), kf(w, ks), h * D, rw + j * BK);
                LDQ(&vmap, sK(w, ks) + KT, kf(w, ks), h * D, rw + j * BK);
              }
              if (++ks == RN) { ks = 0; kph ^= 1; }
            }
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
              } else if (!(TB_ABL & 8)) {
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

  reg_alloc<232>();
  fjepdl::wait();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  int dbu = 0, lim = 0;
  float dq[RW][16], lse[RW][2], dlt[RW][2], s_[32], dp[32], db[32];
  uint32_t da[16];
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
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s_[8 * i2 + 0] = a0.x; s_[8 * i2 + 1] = a0.y; s_[8 * i2 + 2] = a1.x; s_[8 * i2 + 3] = a1.y;
      s_[8 * i2 + 4] = a2.x; s_[8 * i2 + 5] = a2.y; s_[8 * i2 + 6] = a3.x; s_[8 * i2 + 7] = a3.y;
    }
    const uint32_t aq = sQ(w, r), ak = sK(w, ks);
    wg_fence();
    mma_ss_n64<0, 0>(s_, desc_k64(aq), desc_k64(ak), 1u);
    mma_ss_n64<0, 0>(s_, desc_k64(aq + 32), desc_k64(ak + 32), 1u);
    mma_ss_n64<0, 0>(dp, desc_k64(aq + QT), desc_k64(ak + KT), 0u);
    mma_ss_n64<0, 0>(dp, desc_k64(aq + QT + 32), desc_k64(ak + KT + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r, int ym) {
    const uint32_t ak = sK(w, ym & (RN - 1));
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_rs_n32<1>(dq[r], a, desc_mn64(ak + kk * 1024, KT), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r) {
    const float live = r < lim ? 1.f : 0.f;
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
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(x + db[4 * i + 2 * hf]), "f"(y + db[4 * i + 2 * hf + 1]) : "memory");
      }
    if (w == 0) fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(w == 1 ? dbx(sl) : dbf(sl));
    ++dbu;
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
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
        lse[r][0] = LSE[li]; lse[r][1] = LSE[li + 8]; dlt[r][0] = DELTA[li]; dlt[r][1] = DELTA[li + 8];
#pragma unroll
        for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) db[i] = 0.f;
      wait(qf, lt & 1);
      G(0);
      wg_wait<0>();
      fence_regs(s_); fence_regs(dp);
      X(0);
      pack();
      for (int j = 0; j < KS; ++j) {
#pragma unroll
        for (int r = 1; r < RW; ++r) {
          G(r);
          M(r - 1, y + r - 1);
          wg_wait<1>();
          fence_regs(s_); fence_regs(dp);
          if (j == KS - 1 && r == RW - 1) {
            // All G(r) for this group have finished reading sQ: release qe early so producer prefetches next group's Q/dO!
            __syncwarp();
            if (lane == 0) arrive(qe);
          }
          X(r);
          wg_wait<0>();
          fence_regs(dq[r - 1]);
          __syncwarp();
          if (lane == 0) arrive(ke(w, (y + r - 1) & (RN - 1)));
          pack();
        }
        if (lane == 0) arrive(be(bs));
        flush();
        bs ^= 1; if (bs == 0) bph ^= 1;
        y += RW;
        if (j + 1 < KS) {
          G(0);
          M(RW - 1, y - 1);
          wg_wait<1>();
          fence_regs(s_); fence_regs(dp);
          X(0);
          wg_wait<0>();
          fence_regs(dq[RW - 1]);
          __syncwarp();
          if (lane == 0) arrive(ke(w, (y - 1) & (RN - 1)));
          pack();
        }
      }
      M(RW - 1, y - 1);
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

// dbias += slab 0 + slab 1 + ... (fixed order), 4 elements a thread
__global__ void __launch_bounds__(256) triattn_slab_sum_kernel(const float4* __restrict__ slab, float4* __restrict__ dst, long n4, int P) {
  fjepdl::wait();
  for (long i = (long)blockIdx.x * 256 + threadIdx.x; i < n4; i += (long)gridDim.x * 256) {
    float4 a = slab[i];
    for (int p = 1; p < P; ++p) { const float4 v = slab[p * n4 + i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
    const float4 d = dst[i];
    dst[i] = make_float4(d.x + a.x, d.y + a.y, d.z + a.z, d.w + a.w);
  }
  fjepdl::trigger();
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
// dbias += the slabs in ascending order
void sum_slabs(const torch::Tensor& slab, torch::Tensor& dbias, long P, int sms) {
  const long n4 = dbias.numel() / 4;
  using Fn = void (*)(const float4*, float4*, long, int);
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(), static_cast<Fn>(triattn_slab_sum_kernel),
                                dim3((int)std::min<long>((n4 + 255) / 256, sms * 8)), dim3(256), 0,
                                at::cuda::getCurrentCUDAStream(),
                                reinterpret_cast<const float4*>(slab.data_ptr<float>()),
                                reinterpret_cast<float4*>(dbias.data_ptr<float>()), n4, (int)P));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// out[i] = sum_p slab[p][i] (p in order: deterministic), fp32, n4 float4 per slab
// the slabs are read once: with the hints on (l4) evict-first, so the sum does not keep them (evict_last from the reduces) in L2 for the next kernels
#define SLAB_LD(p) (l4 ? __ldcs(p) : *(p))
__global__ void __launch_bounds__(256) triattn_slab_sum_kernel(const float4* __restrict__ slab, float4* __restrict__ out, int P, long n4, int l4) {
  fjepdl::wait();
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= n4) { fjepdl::trigger(); return; }
  float4 a = SLAB_LD(&slab[i]);
  int p = 1;
  for (; p + 3 < P; p += 4) {                              // four loads in flight, added in slab order
    const float4 b0 = SLAB_LD(&slab[(long)p * n4 + i]), b1 = SLAB_LD(&slab[(long)(p + 1) * n4 + i]), b2 = SLAB_LD(&slab[(long)(p + 2) * n4 + i]), b3 = SLAB_LD(&slab[(long)(p + 3) * n4 + i]);
    a.x += b0.x; a.y += b0.y; a.z += b0.z; a.w += b0.w;
    a.x += b1.x; a.y += b1.y; a.z += b1.z; a.w += b1.w;
    a.x += b2.x; a.y += b2.y; a.z += b2.z; a.w += b2.w;
    a.x += b3.x; a.y += b3.y; a.z += b3.z; a.w += b3.w;
  }
  for (; p < P; ++p) { const float4 b = SLAB_LD(&slab[(long)p * n4 + i]); a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
  out[i] = a;
  fjepdl::trigger();
}

// dbias := the sum of the P slabs (overwritten: no zero fill of dbias, no add)
static void slab_sum(const torch::Tensor& slab, torch::Tensor& dbias, long P, int l4) {
  const long n4 = dbias.numel() / 4;
  TORCH_CHECK(dbias.numel() % 4 == 0, "dbias elements % 4");
  using Fn = void (*)(const float4*, float4*, int, long, int);
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(), static_cast<Fn>(triattn_slab_sum_kernel),
                                dim3((int)((n4 + 255) / 256)), dim3(256), 0,
                                at::cuda::getCurrentCUDAStream(),
                                reinterpret_cast<const float4*>(slab.data_ptr<float>()),
                                reinterpret_cast<float4*>(dbias.data_ptr<float>()), (int)P, n4, l4));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256) triattn_slab_sum_flip_kernel(const float* __restrict__ slab, float* __restrict__ dst,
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
    for (int p = 1; p < P; ++p) {
      s += l4 ? __ldcs(&slab[p * slab_stride + off]) : slab[p * slab_stride + off];
    }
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

static void slab_sum_flip(const torch::Tensor& slab, torch::Tensor& dbias, long P, long B, long H, long S, int l4, bool fresh) {
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(), triattn_slab_sum_flip_kernel,
                                dim3((int)(S / 32), (int)(S / 32), (int)(B * H)), dim3(256), 0,
                                at::cuda::getCurrentCUDAStream(),
                                slab.data_ptr<float>(), dbias.data_ptr<float>(), (int)P, (int)(B * H), (int)S, l4, fresh ? 1 : 0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// L2 eviction hints of the query side (TB_L2H bits): the caller's value if >= 0, else the compile-time TB_L2H, else by the slab footprint
// (the slabs' reduce-adds stay in L2 only while the P slabs are <= 27 MB: measured L = 256 .. 384, B 1 - 2)
static long pick_l2h(long want, long P, long B, long H, long S) {
  if (want >= 0) return want;
  if (TB_L2H >= 0) return TB_L2H;
  return (double)P * B * H * S * S * 4.0 <= 48e6 ? 3 : 0;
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
                                          c10::optional<torch::Tensor> dv_dst) {
  check_proj(q, q, "q"); check_proj(k, q, "k"); check_proj(v, q, "v"); check_proj(dout, q, "dout");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % kv::BK == 0, "S % 128 == 0");
  TORCH_CHECK(sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.numel() == B * H * S * S, "sbias bf16 [B, H, S, S]");
  for (const auto* t : {&lse, &delta})
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == B * N * H * S, "lse / delta fp32 [B, N, H, S]");
  auto dk = dk_dst.has_value() ? *dk_dst : torch::empty({B, N, S, H, D}, q.options());
  auto dv = dv_dst.has_value() ? *dv_dst : torch::empty({B, N, S, H, D}, q.options());
  check_proj(dk, q, "dk"); check_proj(dv, q, "dv");
  TORCH_CHECK(dk.stride(2) == dv.stride(2), "dk / dv: one row stride");
  CUtensorMap qm = proj_map(q, kv::BQ, "q"), dm = proj_map(dout, kv::BQ, "dout"), km = proj_map(k, kv::BK, "k"), vm = proj_map(v, kv::BK, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_kv_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, kv::SMEM)); attr = true; }
  const long ntasks = B * H * ((N + kv::KR - 1) / kv::KR) * (S / kv::BK);
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  udiv_domain(ntasks, std::max<long>({S / 64, H, N}), 1, 1);
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), triattn_bwd_kv_sm90, dim3(grid), dim3(kv::THREADS), kv::SMEM,
                                at::cuda::getCurrentCUDAStream(),
                                (int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), (float)scale,
                                qm, dm, km, vm, bm, lse.data_ptr<float>(), delta.data_ptr<float>(),
                                bf16p(dk), bf16p(dv), (long)dk.stride(2)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dk, dv};
}

// dQ and dbias of the core: q, k, v, dout [B, N, S, H, 32] bf16; sbias bf16 [B, H, S, S]; lse, delta fp32 [B, N, H, S];
// dbias: a zeroed fp32 [B, H, S, S] the partials are added into -> dq [B, N, S, H, 32] bf16
torch::Tensor triattn_bwd_q(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, torch::Tensor dout, torch::Tensor lse,
                            torch::Tensor delta, double scale, torch::Tensor dbias, c10::optional<torch::Tensor> dq_dst, int64_t slabs, bool fresh, int64_t l2h, bool flip) {
  check_proj(q, q, "q"); check_proj(k, q, "k"); check_proj(v, q, "v"); check_proj(dout, q, "dout");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % qk::BQ == 0, "S % 128 == 0");
  TORCH_CHECK(sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.numel() == B * H * S * S, "sbias bf16 [B, H, S, S]");
  TORCH_CHECK(dbias.scalar_type() == torch::kFloat32 && dbias.is_contiguous() && dbias.numel() == B * H * S * S, "dbias fp32 [B, H, S, S]");
  for (const auto* t : {&lse, &delta})
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == B * N * H * S, "lse / delta fp32 [B, N, H, S]");
  auto dq = dq_dst.has_value() ? *dq_dst : torch::empty({B, N, S, H, D}, q.options());
  check_proj(dq, q, "dq");
  const int sms0 = num_sms(q.device().index());
  if (TB_Q8 == 1 && S >= 256 && S / qw::BK <= qw::MAXK) {   // the window kernel
    const int KSw = (int)(S / qw::BK), rn = qw::ring(KSw), smem = qw::smem_bytes(KSw, rn);
    const long tiles = B * H * KSw, NGw = (N + qw::QR - 1) / qw::QR;
    // slabs: the count whose busiest CTA runs the fewest groups (one slab more must earn 3 %)
    long Pw = 1;
    if (slabs > 0) Pw = std::min<long>(slabs, NGw);
    else {
      double best = 1e30;
      for (long pc = 1; pc <= std::min<long>(12, NGw); ++pc) {
        const double span = (double)((tiles * pc + sms0 - 1) / sms0) * (double)((NGw + pc - 1) / pc);
        if (span < 0.97 * best) { best = span; Pw = pc; }
      }
    }
    CUtensorMap qmw = proj_map(q, qw::BQ, "q"), dmw = proj_map(dout, qw::BQ, "dout"), kmw = proj_map(k, qw::BK, "k"), vmw = proj_map(v, qw::BK, "v");
    CUtensorMap bmw = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
    torch::Tensor slabw = (Pw > 1 || flip) ? torch::empty({Pw, B, H, S, S}, dbias.options()) : dbias;   // every element is stored once: not zeroed
    if (Pw == 1 && !flip && fresh) dbias.zero_();
    CUtensorMap dbw = make_map<3>(slabw.data_ptr(), {8, (uint64_t)(Pw * B * H * S), (uint64_t)(S / 8)}, {(uint64_t)S, 8}, {8, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE, "dbias",
                                  CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
    const long ntw = tiles * Pw;
    auto launch = [&](auto kern) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      udiv_domain(ntw, std::max<long>({S / 64, H, N, Pw}), Pw, N);
      C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), kern, dim3((int)std::min<long>(ntw, sms0)), dim3(qw::THREADS), smem,
                                    at::cuda::getCurrentCUDAStream(),
                                    (int)N, (int)H, (int)S, (int)ntw, (int)Pw, (long)(B * H * S),
                                    (float)(scale * 1.4426950408889634), (float)scale, qmw, dmw, kmw, vmw, bmw, dbw,
                                    lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2)));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (rn == 5) launch(triattn_bwd_qw_sm90<5>); else launch(triattn_bwd_qw_sm90<3>);
    if (flip) slab_sum_flip(slabw, dbias, Pw, B, H, S, 0, fresh);
    else if (Pw > 1) { if (fresh) slab_sum(slabw, dbias, Pw, 0); else sum_slabs(slabw, dbias, Pw, sms0); }
    return dq;
  }
  if (TB_Q8 >= 2 || (TB_Q8 == 1 && S >= 512)) {
    CUtensorMap qm8 = proj_map(q, q8::BQ, "q"), dm8 = proj_map(dout, q8::BQ, "dout"), km8 = proj_map(k, q8::BK, "k"), vm8 = proj_map(v, q8::BK, "v");
    CUtensorMap bm8 = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
    const long tiles8 = B * H * (S / q8::BQ), NG8 = (N + q8::QR - 1) / q8::QR;
    const long sms = num_sms(q.device().index());
    long want = slabs;
    if (want <= 0 && getenv("TB_SLABS")) want = atol(getenv("TB_SLABS"));
    // slabs: the count (<= 8) whose chunks fill whole waves of the SMs best (tiles x P tasks against ceil(tasks / SMs) waves); measured
    // L512-768, 4-12 heads: the wave fit decides, 5 slabs at 48 tiles beat 4 (1.45 waves) and 6 (2.18 waves) by 15-20 %
    long P8 = 1;
    if (want > 0) P8 = std::min<long>(want, NG8);
    else {
      double best = -1;
      for (long pc = 1; pc <= std::min<long>(8, NG8); ++pc) {
        const long nt = tiles8 * pc, waves = (nt + sms - 1) / sms;
        const double util = (double)nt / (double)(waves * sms);
        if (util > 1.07 * best) { best = util; P8 = pc; }   // more slabs cost L2 / DRAM traffic: 5 beat 8 by 4 % at 48 tiles (L768) for 6 % less fill
      }
    }
    l2h = pick_l2h(l2h, P8, B, H, S);
    torch::Tensor slab8 = (P8 > 1 || flip) ? ((fresh || flip) ? torch::empty({P8, B, H, S, S}, dbias.options()) : torch::zeros({P8, B, H, S, S}, dbias.options())) : dbias;
    CUtensorMap dbm8 = make_map<3>(slab8.data_ptr(), {8, (uint64_t)(P8 * B * H * S), (uint64_t)(S / 8)}, {(uint64_t)S, 8}, {8, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE, "dbias",
                                   CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
    const char* q8r_env = std::getenv("FJE_TRIATTN_BWD_Q8R");
    const bool use_q8r = !(q8r_env && q8r_env[0] == '0' && q8r_env[1] == '\0');
    const long nt8 = tiles8 * P8;
    udiv_domain(nt8, std::max<long>({S / 64, H, N, P8}), P8, N);
    if (use_q8r) {
      static bool attr8r = false;
      if (!attr8r) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_q8r_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, q8r::SMEM)); attr8r = true; }
      C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), triattn_bwd_q8r_sm90, dim3((int)std::min<long>(nt8, sms)), dim3(q8r::THREADS), q8r::SMEM,
                                    at::cuda::getCurrentCUDAStream(),
                                    (int)N, (int)H, (int)S, (int)nt8, (int)P8, (fresh || flip) ? 1 : 0, (int)l2h, (long)(B * H * S),
                                    (float)(scale * 1.4426950408889634), (float)scale, qm8, dm8, km8, vm8, bm8, dbm8,
                                    lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2)));
    } else {
      static bool attr8 = false;
      if (!attr8) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_q8_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, q8::SMEM)); attr8 = true; }
      C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), triattn_bwd_q8_sm90, dim3((int)std::min<long>(nt8, sms)), dim3(q8::THREADS), q8::SMEM,
                                    at::cuda::getCurrentCUDAStream(),
                                    (int)N, (int)H, (int)S, (int)nt8, (int)P8, (fresh || flip) ? 1 : 0, (int)l2h, (long)(B * H * S),
                                    (float)(scale * 1.4426950408889634), (float)scale, qm8, dm8, km8, vm8, bm8, dbm8,
                                    lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2)));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (flip) slab_sum_flip(slab8, dbias, P8, B, H, S, (l2h >> 2) & 1, fresh);
    else if (P8 > 1) { if (fresh) slab_sum(slab8, dbias, P8, (l2h >> 2) & 1); else sum_slabs(slab8, dbias, P8, (int)sms); }
    return dq;
  }
  CUtensorMap qm = proj_map(q, qk::BQ, "q"), dm = proj_map(dout, qk::BQ, "dout"), km = proj_map(k, qk::BK, "k"), vm = proj_map(v, qk::BK, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  const long tiles = B * H * (S / qk::BQ), NG = (N + qk::QR - 1) / qk::QR;
  // slabs: chunks of a tile's pair-row groups, each run by one CTA into its own copy of dbias, enough to fill the SMs once (more
  // were measured slower: 8 tasks per CTA 1.0-1.5x); `slabs` > 0 sets the count
  const long P = slabs > 0 ? std::min<long>(slabs, NG) : std::max<long>(1, std::min<long>(NG, num_sms(q.device().index()) / tiles));
  l2h = pick_l2h(l2h, P, B, H, S);
  torch::Tensor slab_buf = (P > 1 || flip) ? ((fresh || flip) ? torch::empty({P, B, H, S, S}, dbias.options()) : torch::zeros({P, B, H, S, S}, dbias.options())) : dbias;
  CUtensorMap dbm = make_map<2>(slab_buf.data_ptr(), {(uint64_t)S, (uint64_t)(P * B * H * S)}, {(uint64_t)S}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "dbias",
                                CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_q_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, qk::SMEM)); attr = true; }
  const long ntasks = tiles * P;
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  udiv_domain(ntasks, std::max<long>({S / 64, H, N, P}), P, N);
  C10_CUDA_CHECK(fjepdl::launch(bwd_pdl_on(S), triattn_bwd_q_sm90, dim3(grid), dim3(qk::THREADS), qk::SMEM, at::cuda::getCurrentCUDAStream(),
      (int)N, (int)H, (int)S, (int)ntasks, (int)P, (fresh || flip) ? 1 : 0, (int)l2h, (long)(B * H * S), (float)(scale * 1.4426950408889634), (float)scale, qm, dm, km, vm, bm, dbm,
      lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dq), (long)dq.stride(2)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (flip) slab_sum_flip(slab_buf, dbias, P, B, H, S, (l2h >> 2) & 1, fresh);
  else if (P > 1) { if (fresh) slab_sum(slab_buf, dbias, P, (l2h >> 2) & 1); else dbias.add_(slab_buf.sum(0)); }   // fixed-order sum of the slabs (dbias arrives zeroed unless fresh)
  return dq;
}

#if TB_TRACE
torch::Tensor triattn_trace_kv() {
  auto t = torch::empty({2, 256, 8}, torch::TensorOptions().dtype(torch::kInt32));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr<int>(), g_tkv, sizeof(g_tkv)));
  return t;
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if TB_TRACE
  m.def("triattn_trace_kv", &triattn_trace_kv);
#endif
  m.def("triattn_bwd_q", &triattn_bwd_q, "sm90 triangle-attention backward, query side: dq [B, N, S, H, 32] bf16; dbias partials added into a fp32 [B, H, S, S]",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("dout"), py::arg("lse"), py::arg("delta"), py::arg("scale"), py::arg("dbias"),
        py::arg("dq_dst") = py::none(), py::arg("slabs") = 0, py::arg("fresh") = false, py::arg("l2h") = -1, py::arg("flip") = false);
  m.def("triattn_delta", &triattn_delta, "rowsum(dout o out) fp32 [B, N, H, S]");
  m.def("triattn_bwd_kv", &triattn_bwd_kv, "sm90 triangle-attention backward, key side: (dk, dv) [B, N, S, H, 32] bf16",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("dout"), py::arg("lse"), py::arg("delta"), py::arg("scale"),
        py::arg("dk_dst") = py::none(), py::arg("dv_dst") = py::none());
}
