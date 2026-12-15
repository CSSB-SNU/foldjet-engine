// PWA forward (inference) for N % 128 == 64 (N = 192, 320, 448), sm_90a: pwa_fwd3's arithmetic with a tail built for 64 rows.
//   out[s,i,:] = msa[s,i,:] + sum_h (sigmoid(y[s,i,:] Wg_h^T) .* o_h[s,i,:]) Wo_h,   o_h[s,i,:] = sum_j w[h,i,j] v[h][j][s*C + :]
// pwa_fwd3 pads an odd N to the next 128: the last i-pair has one live 64-row tile (its second consumer computes zeros), the last j-stage
// of every head carries a zero chunk, and with one 384-thread CTA per SM (latency-bound tiles) N = 192 costs what N = 256 costs.
// Here:
//   * full tiles (an i-pair, an s-pair; the two consumers own the two 64-row halves) are pwa_fwd3's tile with the zero j-chunk neither
//     loaded nor multiplied (the arithmetic, and so every bit of the output, is unchanged);
//   * the tail tile (the 64 rows i >= N - 64, one s-pair) is split over HEADS: consumer 0 runs heads 0-3, consumer 1 heads 4-7 on the
//     same rows (each with its own W and v chunk), and consumer 1 hands its fp32 partial sums to consumer 0 through shared memory
//     (the sum over heads is (h0..h3) + (h4..h7) instead of one running sum: fp32 reassociation of the tail rows only);
//   * the tiles are dealt out statically so that the CTAs that get the fewest full tiles get the tail tiles (a tail tile costs about half
//     a full one): no atomics, no extra launch.
// Inference only (no o store, no dropout).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include "sm90_ptx.cuh"

#ifndef BISECT_NO_EXCH
#define BISECT_NO_EXCH 0
#endif
#ifndef BISECT_STORE_TRUE
#define BISECT_STORE_TRUE 0
#endif
#ifndef BISECT_FIXED_NQ
#define BISECT_FIXED_NQ 0
#endif
#ifdef PWA_PROF
__device__ long long g_prof[132 * 2 * 8];
#define PROF_DECL long long p_full = 0, p_w1 = 0, p_w0 = 0, p_ep = 0, p_ww = 0, p_t, p_start = clock64()
#define PROF_T() p_t = clock64()
#define PROF_ACC(a) a += clock64() - p_t
#define PROF_DUMP if (wtid == 0) { long long* o = g_prof + (blockIdx.x * 2 + c) * 8; o[0] = p_full; o[1] = p_w1; o[2] = p_w0; o[3] = p_ep; o[4] = p_ww; o[5] = clock64() - p_start; }
#else
#define PROF_DECL
#define PROF_T()
#define PROF_ACC(a)
#define PROF_DUMP
#endif
#ifdef PWA_TUNE
__device__ int g_tune[8];
#define PWA_STAGGER if (c == 1) { const long long t0_ = clock64(); const int dl_ = g_tune[0]; while (clock64() - t0_ < dl_) {} }
#else
#define PWA_STAGGER
#endif
namespace {
constexpr int H = 8, C = 32, D = 64, HC = H * C;
constexpr int BS = 2, BJ = 64, NB = BS * C;
constexpr int TILE = 64 * 64;                            // 8 KiB bf16 tile
constexpr int THREADS = 384;
constexpr int JPS = 2;                                   // j-chunks per stage of a full tile
constexpr int STG = JPS * 3 * TILE;                      // stage: [JPS][W c0 | W c1 | v] = 48 KiB (a tail stage: [W c0 | W c1 | v c0 | v c1], one chunk)

namespace wg {
using csrc_sm90::wg::commit;
using csrc_sm90::wg::fence;
using csrc_sm90::wg::mma_m64n32k16_rs;
using csrc_sm90::wg::mma_m64n64k16_kmn;
using csrc_sm90::wg::mma_m64n64k16_rs;
using csrc_sm90::wg::proxy_fence;
using csrc_sm90::wg::reg_alloc;
using csrc_sm90::wg::reg_dealloc;
using csrc_sm90::wg::wait;
constexpr uint32_t SBO = 64;
__device__ __forceinline__ int off(int r, int kc) { return r * 64 + ((kc ^ (r & 7)) << 3); }
__device__ __forceinline__ uint64_t desc(const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  uint64_t d = static_cast<uint64_t>((a >> 4) & 0x3FFFull);
  d |= (static_cast<uint64_t>(1) << 16);
  d |= (static_cast<uint64_t>(SBO) << 32);
  d |= (static_cast<uint64_t>(1) << 62);
  return d;
}
__device__ __forceinline__ uint64_t desc_mn(const void* p) { return desc(p); }
__device__ __forceinline__ int off64(int r, int kc) { return r * 32 + ((kc ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ uint64_t desc64(const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  uint64_t d = static_cast<uint64_t>((a >> 4) & 0x3FFFull);
  d |= (static_cast<uint64_t>(1) << 16);
  d |= (static_cast<uint64_t>(32) << 32);
  d |= (static_cast<uint64_t>(2) << 62);
  return d;
}
}  // namespace wg

namespace tma {
using csrc_sm90::tma::arrive;
using csrc_sm90::tma::bar_init;
using csrc_sm90::tma::bar_init_fence;
using csrc_sm90::tma::commit;
using csrc_sm90::tma::expect_tx;
using csrc_sm90::tma::load_2d;
using csrc_sm90::tma::sa;
using csrc_sm90::tma::store_2d;
using csrc_sm90::tma::wait;
using csrc_sm90::tma::wait_all;
using csrc_sm90::tma::wait_read;
__device__ __forceinline__ int sw128(int row, int col64) { return row * 64 + (((col64 >> 3) ^ (row & 7)) << 3) + (col64 & 7); }
}  // namespace tma

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// smem (bf16 elements from a 1 KiB-aligned base)
template <int NST> struct SMX {
  static constexpr int SRING = 0;                                   // [NST][STG]
  static constexpr int SWG = SRING + NST * STG;                     // [2 step parity][2 consumers][32*64] Wg_h (a full tile uses consumer slot 0)
  static constexpr int SWO = SWG + 4 * 32 * 64;                     // [2 step parity][2 consumers][64*32] Wo_h (64B swizzle)
  static constexpr int SOUT = SWO + 4 * 64 * 32;                    // [2 consumers][2 s][TILE] output staging (residual in, sum out)
  static constexpr int SEND = SOUT + 4 * TILE;
  static constexpr int NBAR = 2 * NST + 2 + 2 + 2;                  // full, empty, fullW[2], wfree[2], resB[2]
  static constexpr int BYTES = SEND * 2 + NBAR * 8 + 1024 + 64;
};

// work list of a CTA: item m of CTA g of G.  F full tiles (t = sp * NIF + ip), then NSP tail tiles (t = F + sp).
//   sched 0: pwa_fwd3's order (sp-major over NIF + 1 i-pairs, tile u = g + m G)   [the tail tile is the last i-pair]
//   sched 1: full tiles g, g + G, ...; then the tail tiles, the first 2 (G - r) of them dealt to the CTAs with the fewest full tiles
//   sched 2: full tiles then tail tiles, plain round robin
struct Sched {
  int G, F, NIF, NSP, sched;
  __device__ __forceinline__ int tile(int g, int m) const {
    if (sched == 0) {
      const int u = g + m * G;
      if (u >= F + NSP) return -1;
      const int sp = u / (NIF + 1), ip = u - sp * (NIF + 1);
      return ip < NIF ? sp * NIF + ip : F + sp;
    }
    if (sched >= 12) {                                                // timing probes: 12 = full tiles only, 22 = tail tiles only (round robin)
      const int t = sched == 12 ? g + m * G : F + g + m * G;
      return t < (sched == 12 ? F : F + NSP) ? t : -1;
    }
    if (sched == 2) {
      const int t = g + m * G;
      return t < F + NSP ? t : -1;
    }
    const int q = F / G, r = F - q * G;
    const int nf = g < r ? q + 1 : q;
    if (m < nf) return g + m * G;
    int m2 = m - nf;
    const int light = G - r;
    const int early = g >= r ? 2 : 0;
    int k;
    if (m2 < early) k = (g - r) + m2 * light;
    else k = 2 * light + g + (m2 - early) * G;
    return k < NSP ? F + k : -1;
  }
};

template <int NST>
__global__ void __launch_bounds__(THREADS, 1) pwa_fwd_odd_kernel(int N, int S, Sched sch, int skip_zero_unused, int split_tail_unused,
    const __grid_constant__ CUtensorMap wmap,    // w16 [H*N][N]        box (64 j, 128 i)
    const __grid_constant__ CUtensorMap wmap64,  // the same, box (64 j, 64 i)
    const __grid_constant__ CUtensorMap vmap,    // vhm [H*N][S*C]      box (64 (s,c), 64 j)
    const __nv_bfloat16* __restrict__ Yg,        // y   [S*N][D]        (read as RS fragments)
    const __grid_constant__ CUtensorMap rmap,    // msa [S*N][D]        box (64, 64)
    const __grid_constant__ CUtensorMap gmap,    // wg  [HC][D]         box (64, 32)
    const __grid_constant__ CUtensorMap omap_w,  // wo  [D][HC]         box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap outmap) { // out [S*N][D]       box (64, 64)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  unsigned char* smb = smem_raw + ((1024u - (sbase & 1023u)) & 1023u);
  __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(smb);
  using L = SMX<NST>;
  __nv_bfloat16* sRing = sm + L::SRING;
  __nv_bfloat16* sWGb = sm + L::SWG;
  __nv_bfloat16* sWOb = sm + L::SWO;
  __nv_bfloat16* sOUTb = sm + L::SOUT;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smb + L::SEND * 2);
  uint64_t* full = bars;                 // [NST]
  uint64_t* empty = full + NST;          // [NST], count 8 (the consumer warps)
  uint64_t* fullW = empty + NST;         // [2] step parity
  uint64_t* wfree = fullW + 2;           // [2], count 2
  uint64_t* resB = wfree + 2;            // [2] per consumer: residual tiles landed
  float* scratch = reinterpret_cast<float*>(resB + 2);            // a word the discarded stores of consumer 0 land on
  const int tid = threadIdx.x, lane = tid & 31;
  const int NIF = N / 128;                                       // full i-pairs
  const int NCH = N / 64;                                        // j-chunks per head (odd)
  constexpr int skip_zero = 1, split_tail = 1;
  const int NSPH = skip_zero ? (NCH + JPS - 1) / JPS : (NCH + 2) / 2;   // stages per head of a full tile (pwa_fwd3: (NCH + 1) / 2 chunk pairs)
  const int g = blockIdx.x;

  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { tma::bar_init(full + i, 1); tma::bar_init(empty + i, 8); }
    for (int i = 0; i < 2; ++i) { tma::bar_init(fullW + i, 1); tma::bar_init(wfree + i, 2); tma::bar_init(resB + i, 1); }
    tma::bar_init_fence();
    wg::proxy_fence();
  }
  __syncthreads();

  if (tid >= 256) {
    // ===================== producer: one issuing thread per ring SLOT =====================
    static_assert(NST <= 4, "one producer warp per ring slot");
    wg::reg_dealloc();
    const int pw = (tid - 256) >> 5;
    if (lane == 0 && pw < NST) {
      int gs = 0, gh = 0;                                            // global stage / step counters
      for (int m = 0;; ++m) {
        const int t = sch.tile(g, m);
        if (t < 0) break;
        const bool tail = t >= sch.F;
        const bool sp2 = tail && split_tail;                         // heads split over the two consumers
        const int sp = tail ? t - sch.F : t / sch.NIF, i0 = tail ? sch.NIF * 128 : (t - sp * sch.NIF) * 128;
        const int nsteps = sp2 ? H / 2 : H;
        for (int k = 0; k < nsteps; ++k, ++gh) {
          const int hb = gh & 1;
          if (pw == 0) {
            if (gh >= 2) tma::wait(wfree + hb, ((gh >> 1) - 1) & 1);
            const int nw = sp2 ? 2 : 1;
            tma::expect_tx(fullW + hb, nw * (32 * 64 + 64 * 32) * 2);
            for (int c = 0; c < nw; ++c) {
              const int h = k + c * (H / 2);
              tma::load_2d(&gmap, tma::sa(sWGb + (hb * 2 + c) * 32 * 64), fullW + hb, 0, h * C);
              tma::load_2d(&omap_w, tma::sa(sWOb + (hb * 2 + c) * 64 * 32), fullW + hb, h * C, 0);
            }
          }
          if (sp2) {
            for (int jc = 0; jc < NCH; ++jc, ++gs) {                // one chunk per stage: [W h | W h + 4 | v h | v h + 4]
              const int st = gs % NST;
              if (st != pw) continue;
              __nv_bfloat16* stg = sRing + st * STG;
              if (gs >= NST) tma::wait(empty + st, ((gs / NST) - 1) & 1);
              tma::expect_tx(full + st, 4 * TILE * 2);
              for (int c = 0; c < 2; ++c) {
                const int h = k + c * (H / 2);
                tma::load_2d(&wmap64, tma::sa(stg + c * TILE), full + st, jc * BJ, h * N + i0);
                tma::load_2d(&vmap, tma::sa(stg + (2 + c) * TILE), full + st, sp * NB, h * N + jc * BJ);
              }
            }
          } else {
            for (int js = 0; js < NSPH; ++js, ++gs) {               // one stage = up to JPS j-chunks
              const int st = gs % NST;
              if (st != pw) continue;
              __nv_bfloat16* stg = sRing + st * STG;
              if (gs >= NST) tma::wait(empty + st, ((gs / NST) - 1) & 1);
              const int nq = skip_zero ? min(JPS, NCH - js * JPS) : JPS;
              tma::expect_tx(full + st, nq * 3 * TILE * 2);
              for (int q = 0; q < nq; ++q) {
                const int jc = js * JPS + q;
                __nv_bfloat16* chunk = stg + q * 3 * TILE;
                tma::load_2d(&wmap, tma::sa(chunk), full + st, jc * BJ, k * N + i0);
                tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, sp * NB, k * N + jc * BJ);
              }
            }
          }
        }
      }
    }
  } else {

  // ===================== consumer c =====================
  wg::reg_alloc();
  const int c = tid >> 7, wtid = tid & 127, wl = wtid >> 5;
  auto wg_sync = [&]() { asm volatile("bar.sync %0, 128;\n" :: "r"(1 + c) : "memory"); };
  auto cons_sync = [&]() { asm volatile("bar.sync 3, 256;\n" ::: "memory"); };
  const int r_acc = wl * 16 + (lane >> 2);
  auto release = [&](int gg) {
    if (lane == 0) tma::arrive(empty + (gg % NST));
  };
  __nv_bfloat16* sOUT = sOUTb + c * 2 * TILE;
  float oacc[32], gacc0[16], gacc1[16], out0[32], out1[32];
  uint32_t yf[2][16];
  const int cq = (lane & 3) * 2;
  // the rows / s-pair this consumer's y fragments and output belong to, of work item m
  auto geom = [&](int m, int& sp, int& i0, bool& tail) {
    const int t = sch.tile(g, m);
    tail = t >= sch.F;
    sp = tail ? t - sch.F : t / sch.NIF;
    i0 = tail ? sch.NIF * 128 + (split_tail ? 0 : c * 64) : (t - sp * sch.NIF) * 128 + c * 64;
  };
  auto load_y = [&](int m) {
    if (sch.tile(g, m) < 0) return;
    int sp, i0; bool tail;
    geom(m, sp, i0, tail);
    const int s0 = sp * BS;
    i0 = min(i0, N - 64);
#pragma unroll
    for (int si = 0; si < BS; ++si) {
      const uint32_t* base = reinterpret_cast<const uint32_t*>(Yg + ((long)(s0 + si) * N + i0) * D);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        yf[si][ks * 4 + 0] = __ldg(base + (r_acc * D + ks * 16 + cq) / 2);
        yf[si][ks * 4 + 1] = __ldg(base + ((r_acc + 8) * D + ks * 16 + cq) / 2);
        yf[si][ks * 4 + 2] = __ldg(base + (r_acc * D + ks * 16 + 8 + cq) / 2);
        yf[si][ks * 4 + 3] = __ldg(base + ((r_acc + 8) * D + ks * 16 + 8 + cq) / 2);
      }
    }
  };
  int gs = 0, gh = 0, nres = 0, m_next = 0;
  PROF_DECL;
  load_y(0);
  PWA_STAGGER;
  // one tile of work.  TL = the tail tile (its heads split over the two consumers): a compile-time constant, so that each kind of tile is
  // straight-line wgmma code with constant trip counts, as in pwa_fwd3 (a run-time head count made ptxas serialize the wgmma)
  auto run_tile = [&](auto tailc, int sp, int i0) {
    constexpr bool TL = decltype(tailc)::value;
    constexpr int nsteps = TL ? H / 2 : H;
    const bool store = !TL || c == 0;                                // who writes the output rows
    const int s0 = sp * BS;
    const int wset = TL ? c : 0;
    const int bvs = TL ? c * TILE : 0;                               // a tail stage: [W h | W h + 4 | v h | v h + 4]
    const int ns = TL ? NCH : NSPH;
#pragma unroll
    for (int q = 0; q < 32; ++q) { out0[q] = 0.f; out1[q] = 0.f; }
    for (int k = 0; k < nsteps; ++k, ++gh) {
      const int hb = gh & 1;
      if (k == nsteps / 2 && wtid == 0 && store) {                  // residual tiles into the output staging
        tma::wait_read<0>();                                         // the previous tile's out store has read it
        tma::expect_tx(resB + c, 2 * TILE * 2);
        for (int si = 0; si < BS; ++si) tma::load_2d(&rmap, tma::sa(sOUT + si * TILE), resB + c, 0, (s0 + si) * N + i0);
      }
      PROF_T(); tma::wait(fullW + hb, (gh >> 1) & 1); PROF_ACC(p_ww);
      const __nv_bfloat16* wgt = sWGb + (hb * 2 + wset) * 32 * 64;
      const __nv_bfloat16* wot = sWOb + (hb * 2 + wset) * 64 * 32;
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si)
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          wg::mma_m64n32k16_rs(yf[si][ks * 4 + 0], yf[si][ks * 4 + 1], yf[si][ks * 4 + 2], yf[si][ks * 4 + 3], wg::desc(wgt + wg::off(0, ks * 2)), si == 0 ? gacc0 : gacc1, ks == 0 ? 0 : 1);
      wg::commit();
      // ---- contraction ----
      for (int js = 0; js < ns; ++js, ++gs) {
        const int st = gs % NST;
        PROF_T(); tma::wait(full + st, (gs / NST) & 1); PROF_ACC(p_full);
        wg::fence();
        const __nv_bfloat16* base = sRing + st * STG;
        const int nq = TL ? 1 : min(JPS, NCH - js * JPS);              // the last stage of a full tile holds one chunk: no zero chunk is loaded or multiplied
        for (int q = 0; q < nq; ++q) {
          const __nv_bfloat16* a = base + q * 3 * TILE + c * TILE;
          const __nv_bfloat16* bv = base + q * 3 * TILE + 2 * TILE + bvs;
#pragma unroll
          for (int ks = 0; ks < BJ / 16; ++ks)
            wg::mma_m64n64k16_kmn(wg::desc(a + wg::off(0, ks * 2)), wg::desc_mn(bv + ks * 16 * 64), oacc, (js == 0 && q == 0 && ks == 0) ? 0 : 1);
        }
        wg::commit();
        PROF_T(); if (js > 0) { wg::wait<1>(); release(gs - 1); } PROF_ACC(p_w1);
        if (js == 0 && k > 0) {
          wg::wait<1>();
          wg_sync();
          if (wtid == 0) tma::arrive(wfree + ((gh - 1) & 1));
        }
      }
      PROF_T();
      wg::wait<0>();
      release(gs - 1); PROF_ACC(p_w0); PROF_T();
      // ---- gate, out-projection ----
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si) {
        uint32_t af[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* o = oacc + (si * 4 + nt) * 4;
          const float* gg = (si == 0 ? gacc0 : gacc1) + nt * 4;
          const float u0 = o[0] / (1.f + __expf(-gg[0])), u1 = o[1] / (1.f + __expf(-gg[1]));
          const float u2 = o[2] / (1.f + __expf(-gg[2])), u3 = o[3] / (1.f + __expf(-gg[3]));
          af[nt * 2 + 0] = pack2(u0, u1);
          af[nt * 2 + 1] = pack2(u2, u3);
        }
        float* out = si == 0 ? out0 : out1;
        wg::mma_m64n64k16_rs(af[0], af[1], af[2], af[3], wg::desc64(wot + wg::off64(0, 0)), out, 1);
        wg::mma_m64n64k16_rs(af[4], af[5], af[6], af[7], wg::desc64(wot + wg::off64(0, 2)), out, 1);
      }
      wg::commit(); PROF_ACC(p_ep);
      if (k == nsteps - 1) {
        wg::wait<0>();
        wg_sync();
        if (wtid == 0) tma::arrive(wfree + hb);
        load_y(m_next);
      }
    }
    wg::wait<0>();                                                   // (already retired at the last step: tells ptxas the accumulators are final)
    // ---- the tail tile's two head halves meet in consumer 0.  No thread-dependent branch reads or writes an accumulator register:
    //      consumer 0 sends to a scratch word, consumer 1 reads the partner's data and discards it ----
    if (TL) {
      float* px = reinterpret_cast<float*>(sOUTb + 2 * TILE);        // consumer 1's staging: 16 KiB = one s of 64 x 64 fp32
      if (c == 1 && wtid == 0) tma::wait_read<0>();                  // its previous tile's out store has read the staging
      float* dst = c == 1 ? px + wtid : scratch;
      const int dstride = c == 1 ? 128 : 0;
#pragma unroll
      for (int si = 0; si < BS; ++si) {
        float* out = si == 0 ? out0 : out1;
        cons_sync();
#pragma unroll
        for (int q = 0; q < 32; ++q) dst[q * dstride] = out[q];
        cons_sync();
#pragma unroll
        for (int q = 0; q < 32; ++q) out[q] += c == 0 ? px[q * 128 + wtid] : 0.f;
      }
      cons_sync();
    }
    // ---- residual add and the output store (consumer 1 of a tail tile runs the arithmetic on its own staging and stores nothing) ----
    if (store) tma::wait(resB + c, nres & 1);
    nres += store ? 1 : 0;
#pragma unroll
    for (int si = 0; si < BS; ++si) {
      float* out = si == 0 ? out0 : out1;
      __nv_bfloat16* so = sOUT + si * TILE;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int cc = nt * 8 + (lane & 3) * 2;
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(so + tma::sw128(r_acc, cc)));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(so + tma::sw128(r_acc + 8, cc)));
        const float u0 = __bfloat162float(__float2bfloat16(out[nt * 4 + 0])), u1 = __bfloat162float(__float2bfloat16(out[nt * 4 + 1]));
        const float u2 = __bfloat162float(__float2bfloat16(out[nt * 4 + 2])), u3 = __bfloat162float(__float2bfloat16(out[nt * 4 + 3]));
        *reinterpret_cast<uint32_t*>(so + tma::sw128(r_acc, cc)) = pack2(lo.x + u0, lo.y + u1);
        *reinterpret_cast<uint32_t*>(so + tma::sw128(r_acc + 8, cc)) = pack2(hi.x + u2, hi.y + u3);
      }
    }
    wg::proxy_fence();
    wg_sync();
    if (wtid == 0 && store) {
      for (int si = 0; si < BS; ++si) tma::store_2d(&outmap, tma::sa(sOUT + si * TILE), 0, (s0 + si) * N + i0);
      tma::commit();
    }
  };
  for (int m = 0;; ++m) {
    const int t = sch.tile(g, m);
    if (t < 0) break;
    int sp, i0; bool tail;
    geom(m, sp, i0, tail);
    m_next = m + 1;
    if (tail) run_tile(std::true_type{}, sp, i0);
    else run_tile(std::false_type{}, sp, i0);
  }
  PROF_DUMP;
  if (wtid == 0) tma::wait_all();
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tma_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr;
#if CUDART_VERSION >= 12050
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr));
#else
    C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr));
#endif
    TORCH_CHECK(p != nullptr && qr == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap map2d(void* base, long rows, long cols, int box_cols, int box_rows, CUtensorMapSwizzle sw, const char* what) {
  alignas(64) CUtensorMap m{};
  uint64_t gdim[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t gstride[1] = {(uint64_t)cols * 2};
  uint32_t bdim[2] = {(uint32_t)box_cols, (uint32_t)box_rows};
  uint32_t estride[2] = {1, 1};
  CUresult r = tma_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, gdim, gstride, bdim, estride,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(", what, ") failed: ", (int)r);
  return m;
}
}  // namespace

template <int NST>
void launch_odd(int N, int S, const Sched& sch, int skip_zero, int split_tail, int grid, const CUtensorMap& wmap, const CUtensorMap& wmap64, const CUtensorMap& vmap,
                const __nv_bfloat16* ymap, const CUtensorMap& rmap, const CUtensorMap& gmap, const CUtensorMap& omap_w, const CUtensorMap& outmap) {
  constexpr int BYTES = SMX<NST>::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pwa_fwd_odd_kernel<NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));
    attr = true;
  }
  pwa_fwd_odd_kernel<NST><<<grid, THREADS, BYTES, at::cuda::getCurrentCUDAStream()>>>(N, S, sch, skip_zero, split_tail, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// sched: 0 = pwa_fwd3's tile order, 1 = full tiles first, the tail tiles dealt to the CTAs with the fewest full tiles, 2 = plain round robin
torch::Tensor pwa_fwd_odd(torch::Tensor w16, torch::Tensor vhm, torch::Tensor y, torch::Tensor wgw, torch::Tensor wow, torch::Tensor msa, int64_t nst, int64_t sched,
                          bool skip_zero, bool split_tail, int64_t max_ctas) {
  TORCH_CHECK(w16.is_cuda() && w16.scalar_type() == torch::kBFloat16 && w16.is_contiguous() && w16.dim() == 3 && w16.size(0) == H, "w16: [H, N, N] bf16");
  const int N = (int)w16.size(1);
  TORCH_CHECK(N % 128 == 64 && N >= 192, "N must be an odd multiple of 64 (>= 192)");
  TORCH_CHECK(vhm.is_contiguous() && vhm.dim() == 3 && vhm.size(0) == H && vhm.size(1) == N && vhm.size(2) % C == 0, "vhm: [H, N, S*C]");
  const int S = (int)(vhm.size(2) / C);
  TORCH_CHECK(S % BS == 0, "S must be even");
  TORCH_CHECK(y.is_contiguous() && y.sizes() == torch::IntArrayRef({S, N, D}), "y: [S, N, D]");
  TORCH_CHECK(msa.is_contiguous() && msa.sizes() == torch::IntArrayRef({S, N, D}), "msa: [S, N, D]");
  TORCH_CHECK(wgw.is_contiguous() && wgw.sizes() == torch::IntArrayRef({HC, D}), "wg: [HC, D]");
  TORCH_CHECK(wow.is_contiguous() && wow.sizes() == torch::IntArrayRef({D, HC}), "wo: [D, HC]");
  auto out = torch::empty({S, N, D}, y.options());
  CUtensorMap wmap = map2d(w16.data_ptr(), (long)H * N, N, 64, 128, CU_TENSOR_MAP_SWIZZLE_128B, "w");
  CUtensorMap wmap64 = map2d(w16.data_ptr(), (long)H * N, N, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "w64");
  CUtensorMap vmap = map2d(vhm.data_ptr(), (long)H * N, (long)S * C, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "v");
  const __nv_bfloat16* ymap = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  CUtensorMap rmap = map2d(msa.data_ptr(), (long)S * N, D, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "msa");
  CUtensorMap gmap = map2d(wgw.data_ptr(), HC, D, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B, "wg");
  CUtensorMap omap_w = map2d(wow.data_ptr(), D, HC, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B, "wo");
  CUtensorMap outmap = map2d(out.data_ptr(), (long)S * N, D, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "out");
  static int sms = 0;
  if (sms == 0) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, y.device().index());
  Sched sch;
  sch.NIF = N / 128; sch.NSP = S / BS; sch.F = sch.NIF * sch.NSP; sch.sched = (int)sched;
  const int ntile = sch.F + sch.NSP;
  int G = std::min(ntile, sms);
  if (max_ctas > 0 && max_ctas < G) G = (int)max_ctas;
  sch.G = G;
  switch (nst) {
    case 3: launch_odd<3>(N, S, sch, skip_zero, split_tail, G, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap); break;
    case 2: launch_odd<2>(N, S, sch, skip_zero, split_tail, G, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap); break;
    default: TORCH_CHECK(false, "nst must be 2 or 3");
  }
  return out;
}

#ifdef PWA_PROF
torch::Tensor prof_get() {
  auto t = torch::empty({132 * 2 * 8}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_prof, sizeof(long long) * 132 * 2 * 8));
  return t;
}
#endif
#ifdef PWA_TUNE
void tune_set(int64_t i, int64_t v) { int x = (int)v; C10_CUDA_CHECK(cudaMemcpyToSymbol(g_tune, &x, sizeof(int), sizeof(int) * i)); }
#endif
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
#ifdef PWA_TUNE
  mod.def("tune_set", &tune_set);
#endif
#ifdef PWA_PROF
  mod.def("prof_get", &prof_get);
#endif
  mod.def("pwa_fwd_odd", &pwa_fwd_odd, "PWA inference forward for N % 128 == 64", py::arg("w16"), py::arg("vhm"), py::arg("y"), py::arg("wg"), py::arg("wo"), py::arg("msa"),
          py::arg("nst") = 3, py::arg("sched") = 1, py::arg("skip_zero") = true, py::arg("split_tail") = true, py::arg("max_ctas") = 0);
}
