// PWA forward (inference) for N % 128 == 64 (N = 192, 320, 448), sm_90a: pwa_fwd3's arithmetic with a tail built for 64 rows.
//   out[s,i,:] = msa[s,i,:] + sum_h (sigmoid(y[s,i,:] Wg_h^T) .* o_h[s,i,:]) Wo_h,   o_h[s,i,:] = sum_j w[h,i,j] v[h][j][s*C + :]
// pwa_fwd3 pads an odd N to the next 128: the last i-pair has one live 64-row tile (its second consumer computes zeros), the last j-stage
// of every head carries a zero chunk, and with one 384-thread CTA per SM (latency-bound tiles) N = 192 costs what N = 256 costs.
// Here a tile is one of
//   FULL   an i-pair and an s-pair: the two consumers own the two 64-row halves (pwa_fwd3's tile, its zero j-chunk neither loaded nor
//          multiplied: the arithmetic, and so every bit of the output, is unchanged);
//   SPLIT  the 64 tail rows (i >= N - 64), one s-pair: consumer 0 runs heads 0-3, consumer 1 heads 4-7 on the same rows (each with its
//          own W and v chunk) and hands its fp32 partial sums to consumer 0 through shared memory (the sum over heads is
//          (h0..h3) + (h4..h7): fp32 reassociation of the tail rows only);
//   PAIR   the 64 tail rows, TWO s-pairs, one per consumer: the W chunk is shared, each consumer has its own v chunk and runs all eight
//          heads (the same arithmetic as pwa_fwd3, bit-identical).
// A cluster of CS CTAs holds the same i-pair / tail rows and CS consecutive s-pair groups; rank 0 multicasts the W chunk of a FULL / PAIR
// stage into every CTA's ring slot (pwa_fwd3's cluster scheme).  Tiles (full ones first, then the tail ones) are dealt round robin.
// Inference only (no o store, no dropout).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>
#include "sm90_ptx.cuh"

#ifdef ABL_W
#define WX(x) 0
#define WY(y) 0
#else
#define WX(x) (x)
#define WY(y) (y)
#endif
#ifdef ABL_V
#define VX(x) 0
#define VY(y) 0
#else
#define VX(x) (x)
#define VY(y) (y)
#endif
namespace {
constexpr int H = 8, C = 32, D = 64, HC = H * C;
constexpr int BS = 2, BJ = 64, NB = BS * C;
constexpr int TILE = 64 * 64;                            // 8 KiB bf16 tile
constexpr int THREADS = 384;
constexpr int NST = 3;                                   // ring slots
constexpr int JPS = 2;                                   // j-chunks per stage of a FULL / PAIR tile
constexpr int STG = JPS * 3 * TILE;                      // stage: [JPS][W c0 | W c1 | v] (FULL), [JPS][W | v a | v b] (PAIR) = 48 KiB;
                                                         // a SPLIT stage: [W h | W h + 4 | v h | v h + 4], one chunk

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
using csrc_sm90::tma::arrive_remote;
using csrc_sm90::tma::bar_init;
using csrc_sm90::tma::bar_init_fence;
using csrc_sm90::tma::cluster_rank;
using csrc_sm90::tma::cluster_sync;
using csrc_sm90::tma::commit;
using csrc_sm90::tma::expect_tx;
using csrc_sm90::tma::load_2d;
using csrc_sm90::tma::load_2d_mc;
using csrc_sm90::tma::sa;
using csrc_sm90::tma::store_2d;
using csrc_sm90::tma::wait;
using csrc_sm90::tma::wait_all;
using csrc_sm90::tma::wait_cluster;
using csrc_sm90::tma::wait_read;
__device__ __forceinline__ int sw128(int row, int col64) { return row * 64 + (((col64 >> 3) ^ (row & 7)) << 3) + (col64 & 7); }
}  // namespace tma

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void prefetch_2d(const void* map, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\n" :: "l"(map), "r"(c0), "r"(c1) : "memory");
}

enum { K_FULL = 0, K_SPLIT = 1, K_PAIR = 2 };

// smem (bf16 elements from a 1 KiB-aligned base)
struct SMX {
  static constexpr int SRING = 0;                                   // [NST][STG]
  static constexpr int SWG = SRING + NST * STG;                     // [2 step parity][2 consumers][32*64] Wg_h (FULL / PAIR use consumer slot 0)
  static constexpr int SWO = SWG + 4 * 32 * 64;                     // [2 step parity][2 consumers][64*32] Wo_h (64B swizzle)
  static constexpr int SOUT = SWO + 4 * 64 * 32;                    // [2 consumers][2 s][TILE] output staging (residual in, sum out)
  static constexpr int SEND = SOUT + 4 * TILE;
  static constexpr int NBAR = 3 * NST + 2 + 2 + 2;                  // full, empty, emptyW (cluster-wide, rank 0), fullW[2], wfree[2], resB[2]
  static constexpr int BYTES = SEND * 2 + NBAR * 8 + 16 + 1024;
};

// the tiles of a cluster, in order: Fc FULL cluster tiles (sgroup = t / NIF, ip = t % NIF), then Tc tail cluster tiles
struct Sched {
  int NIF, NSPc, Fc, Tc, ncl, tailpair;
  // tile t of a cluster: kind, this CTA's first s-pair (PAIR: the pair sp, sp + 1), the i-pair (FULL)
  __device__ __forceinline__ bool at(int t, uint32_t rank, int cs, int& kind, int& sp, int& ip) const {
    if (t >= Fc + Tc) return false;
#ifdef SCHED_UNIT
    {
      const int per = tailpair ? 2 * NIF + 1 : NIF + 1;
      const int u = t / per, r = t % per;
      const int nf = tailpair ? 2 * NIF : NIF;
      if (r < nf) { kind = K_FULL; const int sg = tailpair ? 2 * u + r / NIF : u; sp = sg * cs + (int)rank; ip = r % NIF; return true; }
      kind = tailpair ? K_PAIR : K_SPLIT;
      sp = tailpair ? 2 * (u * cs + (int)rank) : u * cs + (int)rank;
      ip = NIF;
      return true;
    }
#endif
    if (t < Fc) { kind = K_FULL; sp = (t / NIF) * cs + (int)rank; ip = t % NIF; return true; }
    const int u = t - Fc;
    kind = tailpair ? K_PAIR : K_SPLIT;
    sp = tailpair ? 2 * (u * cs + (int)rank) : u * cs + (int)rank;
    ip = NIF;
    return true;
  }
};

template <int CS>
__global__ void __launch_bounds__(THREADS, 1) pwa_fwd_odd_kernel(int N, int S, Sched sch,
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
  using L = SMX;
  __nv_bfloat16* sRing = sm + L::SRING;
  __nv_bfloat16* sWGb = sm + L::SWG;
  __nv_bfloat16* sWOb = sm + L::SWO;
  __nv_bfloat16* sOUTb = sm + L::SOUT;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smb + L::SEND * 2);
  uint64_t* full = bars;                 // [NST]
  uint64_t* empty = full + NST;          // [NST], count 8 (the local consumer warps)
  uint64_t* emptyW = empty + NST;        // [NST], count 2 * CS (every consumer warpgroup of the cluster), used on rank 0 only
  uint64_t* fullW = emptyW + NST;        // [2] step parity
  uint64_t* wfree = fullW + 2;           // [2], count 2
  uint64_t* resB = wfree + 2;            // [2] per consumer: residual tiles landed
  float* scratch = reinterpret_cast<float*>(resB + 2);            // a word the discarded stores of consumer 0 land on
  const int tid = threadIdx.x, lane = tid & 31;
  const int NCH = N / 64;                                        // j-chunks per head (odd)
  const int NSPH = (NCH + JPS - 1) / JPS;                        // stages per head of a FULL / PAIR tile (the last holds one chunk)
  const uint32_t rank = CS > 1 ? tma::cluster_rank() : 0;
  const int cid = blockIdx.x / CS, ncl = sch.ncl;
  const int tail_row = sch.NIF * 128;

  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { tma::bar_init(full + i, 1); tma::bar_init(empty + i, 8); tma::bar_init(emptyW + i, 2 * CS); }
    for (int i = 0; i < 2; ++i) { tma::bar_init(fullW + i, 1); tma::bar_init(wfree + i, 2); tma::bar_init(resB + i, 1); }
    tma::bar_init_fence();
    wg::proxy_fence();
  }
  __syncthreads();
  if (CS > 1) tma::cluster_sync();                                // every CTA's barriers are initialised before any remote arrive

  if (tid >= 256) {
    // ===================== producer: one issuing thread per ring SLOT =====================
    static_assert(NST <= 4, "one producer warp per ring slot");
    wg::reg_dealloc();
    const int pw = (tid - 256) >> 5;
    if (lane == 0 && pw < NST) {
      int gs = 0, gh = 0;                                            // global stage / step counters
#ifdef PF
      auto pf = [&](int kd, int s, int hh) {      // L2 prefetch of the v chunks of head hh (SPLIT: heads hh and hh + 4) of this CTA s-pair(s)
        for (int jc = 0; jc < NCH; ++jc) {
          if (kd == K_SPLIT) { prefetch_2d(&vmap, s * NB, hh * N + jc * BJ); prefetch_2d(&vmap, s * NB, (hh + H / 2) * N + jc * BJ); }
          else { prefetch_2d(&vmap, s * NB, hh * N + jc * BJ); if (kd == K_PAIR) prefetch_2d(&vmap, (s + 1) * NB, hh * N + jc * BJ); }
        }
      };
      if (pw == 0) {
        int kd, s, ip0;
        if (sch.at(cid, rank, CS, kd, s, ip0)) { for (int hh = 0; hh < PF; ++hh) if (hh < (kd == K_SPLIT ? H / 2 : H)) pf(kd, s, hh); }
      }
#endif
      for (int m = 0;; ++m) {
        int kind, sp, ip;
        if (!sch.at(cid + m * ncl, rank, CS, kind, sp, ip)) break;
        const int i0 = kind == K_FULL ? ip * 128 : tail_row;
        const int nsteps = kind == K_SPLIT ? H / 2 : H;
        for (int k = 0; k < nsteps; ++k, ++gh) {
          const int hb = gh & 1;
#ifdef PF
          if (pw == 0) {
            const int g = k + PF;
            if (g < nsteps) pf(kind, sp, g);
            else {
              int kd2, s2, ip2;
              if (sch.at(cid + (m + 1) * ncl, rank, CS, kd2, s2, ip2) && g - nsteps < (kd2 == K_SPLIT ? H / 2 : H)) pf(kd2, s2, g - nsteps);
            }
          }
#endif
          if (pw == 0) {
            if (gh >= 2) tma::wait(wfree + hb, ((gh >> 1) - 1) & 1);
            const int nw = kind == K_SPLIT ? 2 : 1;
            tma::expect_tx(fullW + hb, nw * (32 * 64 + 64 * 32) * 2);
            for (int c = 0; c < nw; ++c) {
              const int h = k + c * (H / 2);
              tma::load_2d(&gmap, tma::sa(sWGb + (hb * 2 + c) * 32 * 64), fullW + hb, 0, h * C);
              tma::load_2d(&omap_w, tma::sa(sWOb + (hb * 2 + c) * 64 * 32), fullW + hb, h * C, 0);
            }
          }
          if (kind == K_SPLIT) {
            for (int jc = 0; jc < NCH; ++jc, ++gs) {                // one chunk per stage: [W h | W h + 4 | v h | v h + 4]
              const int st = gs % NST;
              if (st != pw) continue;
              __nv_bfloat16* stg = sRing + st * STG;
              if (gs >= NST) tma::wait(empty + st, ((gs / NST) - 1) & 1);
              tma::expect_tx(full + st, 4 * TILE * 2);
              for (int c = 0; c < 2; ++c) {
                const int h = k + c * (H / 2);
                tma::load_2d(&wmap64, tma::sa(stg + c * TILE), full + st, WX(jc * BJ), WY(h * N + i0));
                tma::load_2d(&vmap, tma::sa(stg + (2 + c) * TILE), full + st, VX(sp * NB), VY(h * N + jc * BJ));
              }
            }
          } else {
            for (int js = 0; js < NSPH; ++js, ++gs) {               // one stage = up to JPS j-chunks
              const int st = gs % NST;
              if (st != pw) continue;
              __nv_bfloat16* stg = sRing + st * STG;
              if (gs >= NST) tma::wait(empty + st, ((gs / NST) - 1) & 1);
              const int nq = min(JPS, NCH - js * JPS);
              tma::expect_tx(full + st, nq * 3 * TILE * 2);          // W (multicast from rank 0) + v (local); tx may go transiently negative
              if (CS > 1 && rank == 0 && gs >= NST) tma::wait_cluster(emptyW + st, ((gs / NST) - 1) & 1);   // every CTA released this slot
              for (int q = 0; q < nq; ++q) {
                const int jc = js * JPS + q;
                __nv_bfloat16* chunk = stg + q * 3 * TILE;
                const CUtensorMap* wm = kind == K_FULL ? &wmap : &wmap64;
                if (CS == 1) tma::load_2d(wm, tma::sa(chunk), full + st, WX(jc * BJ), WY(k * N + i0));
                else if (rank == 0) tma::load_2d_mc(wm, tma::sa(chunk), full + st, WX(jc * BJ), WY(k * N + i0), (uint16_t)((1u << CS) - 1));
                if (kind == K_FULL) {
                  tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, VX(sp * NB), VY(k * N + jc * BJ));
                } else {                                             // PAIR: this CTA's two s-pairs
                  tma::load_2d(&vmap, tma::sa(chunk + TILE), full + st, VX(sp * NB), VY(k * N + jc * BJ));
                  tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, VX((sp + 1) * NB), VY(k * N + jc * BJ));
                }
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
    if (CS > 1 && wtid == 0) tma::arrive_remote(emptyW + (gg % NST), 0);
  };
  __nv_bfloat16* sOUT = sOUTb + c * 2 * TILE;
  float oaccB[32];
  float oacc[32], gacc0[16], gacc1[16], out0[32], out1[32];
  uint32_t yf[2][16];
  const int cq = (lane & 3) * 2;
  // this consumer's first MSA row (s0) and first token row (i0) of a tile
  auto geom = [&](int kind, int sp, int ip, int& s0, int& i0) {
    s0 = (kind == K_PAIR ? sp + c : sp) * BS;
    i0 = kind == K_FULL ? ip * 128 + c * 64 : tail_row;
  };
  auto load_y = [&](int m) {
    int kind, sp, ip;
    if (!sch.at(cid + m * ncl, rank, CS, kind, sp, ip)) return;
    int s0, i0;
    geom(kind, sp, ip, s0, i0);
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
  load_y(0);
  // one tile of work.  KIND is a compile-time constant, so that each kind of tile is straight-line wgmma code with constant trip counts, as in
  // pwa_fwd3 (a run-time head count made ptxas serialize the wgmma)
  auto run_tile = [&](auto kindc, int s0, int i0) {
    constexpr int KIND = decltype(kindc)::value;
    constexpr int nsteps = KIND == K_SPLIT ? H / 2 : H;
    const bool store = KIND != K_SPLIT || c == 0;                    // who writes the output rows
    const int wset = KIND == K_SPLIT ? c : 0;
    const int aoff = KIND == K_PAIR ? 0 : c * TILE;                  // this consumer's W tile of a chunk
    const int boff = KIND == K_FULL ? 2 * TILE : (KIND == K_SPLIT ? (2 + c) * TILE : (1 + c) * TILE);   // its v tile
    const int ns = KIND == K_SPLIT ? NCH : NSPH;
#pragma unroll
    for (int q = 0; q < 32; ++q) { out0[q] = 0.f; out1[q] = 0.f; }
#ifdef PIPE
    // software pipeline: the gate / out-projection of head k-1 runs while the tensor cores execute the first contraction stage of head k.
    // Commit groups of head k: [stage 0] [out-proj k-1] [gate k] [stage 1] ... ; the weight buffer of head k-1 is released after stage 1 is issued.
    auto epilogue = [&](const float* oa, const __nv_bfloat16* wot) {
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si) {
        uint32_t af[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* o = oa + (si * 4 + nt) * 4;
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
      wg::commit();
    };
    auto head = [&](auto bc, int k) {
      constexpr int bb = decltype(bc)::value;
      float* oc = bb == 0 ? oacc : oaccB;                            // this head's contraction accumulator
      const float* op = bb == 0 ? oaccB : oacc;                      // the previous head's (waiting for its epilogue)
      const int hb = gh & 1;
      if (k == nsteps / 2 && wtid == 0 && store) {                  // residual tiles into the output staging
        tma::wait_read<0>();
        tma::expect_tx(resB + c, 2 * TILE * 2);
        for (int si = 0; si < BS; ++si) tma::load_2d(&rmap, tma::sa(sOUT + si * TILE), resB + c, 0, (s0 + si) * N + i0);
      }
      const __nv_bfloat16* wgt = sWGb + (hb * 2 + wset) * 32 * 64;
      const __nv_bfloat16* wotp = sWOb + (((gh - 1) & 1) * 2 + wset) * 64 * 32;
      for (int js = 0; js < ns; ++js, ++gs) {
        const int st = gs % NST;
        tma::wait(full + st, (gs / NST) & 1);
        wg::fence();
        const __nv_bfloat16* base = sRing + st * STG;
        const int nq = KIND == K_SPLIT ? 1 : min(JPS, NCH - js * JPS);
        for (int q = 0; q < nq; ++q) {
          const __nv_bfloat16* a = base + q * 3 * TILE + aoff;
          const __nv_bfloat16* bv = base + q * 3 * TILE + boff;
#pragma unroll
          for (int ks = 0; ks < BJ / 16; ++ks)
            wg::mma_m64n64k16_kmn(wg::desc(a + wg::off(0, ks * 2)), wg::desc_mn(bv + ks * 16 * 64), oc, (js == 0 && q == 0 && ks == 0) ? 0 : 1);
        }
        wg::commit();
        if (js == 0) {
          if (k > 0) epilogue(op, wotp);
          tma::wait(fullW + hb, (gh >> 1) & 1);
          wg::fence();
#pragma unroll
          for (int si = 0; si < BS; ++si)
#pragma unroll
            for (int ks = 0; ks < D / 16; ++ks)
              wg::mma_m64n32k16_rs(yf[si][ks * 4 + 0], yf[si][ks * 4 + 1], yf[si][ks * 4 + 2], yf[si][ks * 4 + 3], wg::desc(wgt + wg::off(0, ks * 2)), si == 0 ? gacc0 : gacc1, ks == 0 ? 0 : 1);
          wg::commit();
        } else {
          wg::wait<1>();
          release(gs - 1);
          if (js == 1 && k > 0) {
            wg_sync();
            if (wtid == 0) tma::arrive(wfree + ((gh - 1) & 1));
          }
        }
      }
      wg::wait<0>();
      release(gs - 1);
      ++gh;
    };
    for (int k = 0; k < nsteps; k += 2) {
      head(std::integral_constant<int, 0>{}, k);
      head(std::integral_constant<int, 1>{}, k + 1);
    }
    // the last head's epilogue (its contraction sits in the accumulator of parity (nsteps - 1) & 1 = 1)
    epilogue(oaccB, sWOb + (((gh - 1) & 1) * 2 + wset) * 64 * 32);
    wg::wait<0>();
    wg_sync();
    if (wtid == 0) tma::arrive(wfree + ((gh - 1) & 1));
    load_y(m_next);
#else
    for (int k = 0; k < nsteps; ++k, ++gh) {
      const int hb = gh & 1;
      if (k == nsteps / 2 && wtid == 0 && store) {                  // residual tiles into the output staging
        tma::wait_read<0>();                                         // the previous tile's out store has read it
        tma::expect_tx(resB + c, 2 * TILE * 2);
        for (int si = 0; si < BS; ++si) tma::load_2d(&rmap, tma::sa(sOUT + si * TILE), resB + c, 0, (s0 + si) * N + i0);
      }
      tma::wait(fullW + hb, (gh >> 1) & 1);
      const __nv_bfloat16* wgt = sWGb + (hb * 2 + wset) * 32 * 64;
      const __nv_bfloat16* wot = sWOb + (hb * 2 + wset) * 64 * 32;
      wg::fence();
#ifndef ABL_EPI
#pragma unroll
      for (int si = 0; si < BS; ++si)
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          wg::mma_m64n32k16_rs(yf[si][ks * 4 + 0], yf[si][ks * 4 + 1], yf[si][ks * 4 + 2], yf[si][ks * 4 + 3], wg::desc(wgt + wg::off(0, ks * 2)), si == 0 ? gacc0 : gacc1, ks == 0 ? 0 : 1);
#else
      for (int q = 0; q < 16; ++q) { gacc0[q] = 0.f; gacc1[q] = 0.f; }
#endif
      wg::commit();
      // ---- contraction ----
      for (int js = 0; js < ns; ++js, ++gs) {
        const int st = gs % NST;
        tma::wait(full + st, (gs / NST) & 1);
        wg::fence();
        const __nv_bfloat16* base = sRing + st * STG;
        const int nq = KIND == K_SPLIT ? 1 : min(JPS, NCH - js * JPS);   // the last stage of a FULL / PAIR tile holds one chunk: no zero chunk is loaded or multiplied
        for (int q = 0; q < nq; ++q) {
          const __nv_bfloat16* a = base + q * 3 * TILE + aoff;
          const __nv_bfloat16* bv = base + q * 3 * TILE + boff;
#pragma unroll
          for (int ks = 0; ks < BJ / 16; ++ks)
            wg::mma_m64n64k16_kmn(wg::desc(a + wg::off(0, ks * 2)), wg::desc_mn(bv + ks * 16 * 64), oacc, (js == 0 && q == 0 && ks == 0) ? 0 : 1);
        }
        wg::commit();
        if (js > 0) { wg::wait<1>(); release(gs - 1); }
        if (js == 0 && k > 0) {
          wg::wait<1>();
          wg_sync();
          if (wtid == 0) tma::arrive(wfree + ((gh - 1) & 1));
        }
      }
      wg::wait<0>();
      release(gs - 1);
      // ---- gate, out-projection ----
#if defined(ABL_EPI) && ABL_EPI == 2
      for (int q = 0; q < 32; ++q) { out0[q] += oacc[q]; out1[q] += oacc[q]; }
#else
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
#endif
      wg::commit();
      if (k == nsteps - 1) {
        wg::wait<0>();
        wg_sync();
        if (wtid == 0) tma::arrive(wfree + hb);
        load_y(m_next);
      }
    }
#endif
    wg::wait<0>();                                                   // (already retired at the last step: tells ptxas the accumulators are final)
    // ---- SPLIT: the two head halves meet in consumer 0.  No thread-dependent branch reads or writes an accumulator register:
    //      consumer 0 sends to a scratch word, consumer 1 reads the partner's data and discards it ----
    if (KIND == K_SPLIT) {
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
    // ---- residual add and the output store (consumer 1 of a SPLIT tile runs the arithmetic on its own staging and stores nothing) ----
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
    int kind, sp, ip;
    if (!sch.at(cid + m * ncl, rank, CS, kind, sp, ip)) break;
    int s0, i0;
    geom(kind, sp, ip, s0, i0);
    m_next = m + 1;
    if (kind == K_FULL) run_tile(std::integral_constant<int, K_FULL>{}, s0, i0);
    else if (kind == K_SPLIT) run_tile(std::integral_constant<int, K_SPLIT>{}, s0, i0);
    else run_tile(std::integral_constant<int, K_PAIR>{}, s0, i0);
  }
  if (wtid == 0) tma::wait_all();
  }
  if (CS > 1) tma::cluster_sync();                                // no CTA leaves while a peer may still arrive on its barriers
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

template <int CS>
void launch_odd(int N, int S, const Sched& sch, int grid, const CUtensorMap& wmap, const CUtensorMap& wmap64, const CUtensorMap& vmap,
                const __nv_bfloat16* ymap, const CUtensorMap& rmap, const CUtensorMap& gmap, const CUtensorMap& omap_w, const CUtensorMap& outmap) {
  constexpr int BYTES = SMX::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pwa_fwd_odd_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = BYTES; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pwa_fwd_odd_kernel<CS>, N, S, sch, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// cs: cluster size (1 or 2; S / 2 must be a multiple of cs, and of 2 cs when tailpair); tailpair: the tail rows as PAIR tiles (else SPLIT)
torch::Tensor pwa_fwd_odd(torch::Tensor w16, torch::Tensor vhm, torch::Tensor y, torch::Tensor wgw, torch::Tensor wow, torch::Tensor msa, int64_t cs, bool tailpair, int64_t max_clusters) {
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
  const int NSP = S / BS;
  TORCH_CHECK((cs == 1 || cs == 2) && NSP % (tailpair ? 2 * cs : cs) == 0, "cluster size 1 or 2; S / 2 a multiple of cs (of 2 cs for paired tail tiles)");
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
  sch.NIF = N / 128; sch.NSPc = NSP / (int)cs; sch.Fc = sch.NIF * sch.NSPc; sch.tailpair = tailpair ? 1 : 0;
  sch.Tc = tailpair ? sch.NSPc / 2 : sch.NSPc;
#if defined(ABL_KIND) && ABL_KIND == 1
  sch.Fc = 0;
#elif defined(ABL_KIND) && ABL_KIND == 2
  sch.Tc = 0;
#endif
  const int ntile = sch.Fc + sch.Tc;
  int ncl = std::min(ntile, sms / (int)cs);
  if (max_clusters > 0 && max_clusters < ncl) ncl = (int)max_clusters;
  sch.ncl = ncl;
  const int grid = ncl * (int)cs;
  if (cs == 1) launch_odd<1>(N, S, sch, grid, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap);
  else launch_odd<2>(N, S, sch, grid, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("pwa_fwd_odd", &pwa_fwd_odd, "PWA inference forward for N % 128 == 64", py::arg("w16"), py::arg("vhm"), py::arg("y"), py::arg("wg"), py::arg("wo"), py::arg("msa"),
          py::arg("cs") = 1, py::arg("tailpair") = false, py::arg("max_clusters") = 0);
}
