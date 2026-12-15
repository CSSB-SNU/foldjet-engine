// PWA forward for N % 128 == 64 (N = 192, 320, 448), sm_90a: the pwa_fwd3 arithmetic, scheduled per HEAD.
//   out[s,i,:] = msa[s,i,:] + sum_h (sigmoid(y[s,i,:] Wg_h^T) .* o_h[s,i,:]) Wo_h,   o_h[s,i,:] = sum_j w[h,i,j] v[h][j][s*C + :]
// (v head-major; o optionally saved, natural [S][N][HC].)  pwa_fwd3 pads an odd N to the next 128: the last i-pair has one live 64-row
// tile, the last j-stage of every head carries a zero chunk, and with one 384-thread CTA per SM the time is (tiles / SMs, rounded up)
// times the (latency-bound) time of a tile, so N = 192 costs what N = 256 costs.  The block is pwa_fwd3's (two consumer warpgroups with
// m64 tiles, a producer warpgroup with one issuing thread per ring slot, 48 KB TMA stages).  Here the CTAs get equal numbers of HEADS
// (not of tiles) and the 64 tail rows are paired over two s-pairs so that both consumers work: see `Sched`.  Per element the arithmetic
// is pwa_fwd3's; a tile cut between two CTAs adds its heads in two groups, so those rows differ from pwa_fwd3 by fp32 rounding.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include "sm90_ptx.cuh"

namespace {
constexpr int H = 8, C = 32, D = 64, HC = H * C;
constexpr int BS = 2, BJ = 64, NB = BS * C;
constexpr int TILE = 64 * 64;                            // 8 KiB bf16 tile
constexpr int THREADS = 384;
constexpr int JPS = 2;                                   // j-chunks per stage (the last stage of a head holds one when N / 64 is odd)
constexpr int STG = JPS * 3 * TILE;                      // stage: [JPS][W c0 | W c1 | v] = 48 KiB
constexpr int ROW_OOB = 1 << 30;                         // a TMA row coordinate past every tensor: the store is dropped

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
using csrc_sm90::tma::store_3d;
using csrc_sm90::tma::wait;
using csrc_sm90::tma::wait_all;
using csrc_sm90::tma::wait_read;
__device__ __forceinline__ int sw128(int row, int col64) { return row * 64 + (((col64 >> 3) ^ (row & 7)) << 3) + (col64 & 7); }
template <int BI>
__device__ __forceinline__ int sw64nat(int tok, int si, int c) {
  const int line = si * BI + tok;
  return line * 32 + ((((c >> 3) ^ ((line >> 1) & 3))) << 3) + (c & 7);
}
}  // namespace tma

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// smem (bf16 elements from a 1 KiB-aligned base)
template <int NST> struct SMX {
  static constexpr int SRING = 0;                                   // [NST][JPS][3][TILE]: per j-chunk W chunk c0, W chunk c1, v chunk
  static constexpr int SWG = SRING + NST * STG;                     // [2 head parity][32*64] Wg_h   (y lives in registers as RS fragments)
  static constexpr int SWO = SWG + 2 * 32 * 64;                     // [2 head parity][64*32] Wo_h (64B swizzle)
  static constexpr int SOUT = SWO + 2 * 64 * 32;                    // [2 consumers][2 s][TILE] output staging (residual in, sum out)
  static constexpr int SO = SOUT + 4 * TILE;                        // [2 consumers][TILE] o staging (natural layout tile, 64B swizzle)
  static constexpr int SEND = SO + 2 * TILE;
  static constexpr int NBAR = 2 * NST + 2 + 2 + 2 + 1;              // full, empty, fullW[2], wfree[2], resB[2], second[2]
  static constexpr int BYTES = SEND * 2 + NBAR * 8 + 1024;
};

// A unit of work is ONE HEAD of one tile; a tile is (two consumers) x 64 rows x one s-pair.  CTA g of G walks the contiguous unit range
// [g U / G, (g + 1) U / G) of U = 8 ntile units, unit u = head u % 8 of tile u / 8, so every CTA carries the same number of heads to
// within one.  Tiles:
//   full   t < NF = (N / 128) S / 2 : the two consumers own the two 64-row halves of one i-pair, one s-pair (pwa_fwd3's tile);
//   paired t >= NF                  : the 64 tail rows (i >= N - 64), the two consumers own them for TWO s-pairs (t - NF = m -> s-pairs
//                                     2 m, 2 m + 1; the W chunk is shared, each consumer has its own v chunk), so no consumer idles.
// A tile cut by a CTA boundary is computed in two parts: each writes its fp32 head sum to `part` (part 0 = the first heads), the
// consumer that arrives second at the tile's counter adds part 0 + part 1 (a fixed order: deterministic), then the residual, and stores.
// Nobody waits for another CTA.  G is bounded so a range holds >= 8 units: a tile is cut at most once.
struct Sched {
  int G, U, NF, NIf, NSP;
  __device__ __forceinline__ int start(int g) const { return (int)((long)g * U / G); }
};

struct Seg {                       // one tile's head range [h0, h1) of this CTA
  int t, h0, h1;
};

struct Tile {                      // tile t as seen by consumer c
  bool full, live;                 // live: false = a consumer of an odd last s-pair (computes a duplicate, stores nothing)
  int ip, sp;                      // i-pair (full) or N / 128 (paired), this consumer's s-pair
  int i0, s0;                      // first row / first MSA row of this consumer's 64 x 2 output tile
};
__device__ __forceinline__ Tile tile_of(const Sched& s, int t, int c) {
  Tile x;
  if (t < s.NF) {
    x.full = true; x.live = true;
    x.sp = t / s.NIf; x.ip = t - x.sp * s.NIf;
    x.i0 = x.ip * 128 + c * 64;
  } else {
    const int sp = 2 * (t - s.NF) + c;
    x.full = false; x.live = sp < s.NSP;
    x.sp = x.live ? sp : sp - 1; x.ip = s.NIf;
    x.i0 = s.NIf * 128;
  }
  x.s0 = x.sp * BS;
  return x;
}
constexpr int PART = 128 * 64;     // fp32 per (split, part, consumer): 128 threads x out0[32], out1[32]
#ifdef PWA_DBG
__device__ long long g_dbg[2][132][16];                       // consumer, CTA: clock64() at kernel start, then (segment end, tile done) pairs
#define PWA_TS(k) do { if (wtid == 0 && g < 132 && (k) < 16) g_dbg[c][g][k] = clock64(); } while (0)
#else
#define PWA_TS(k) do {} while (0)
#endif

template <int NST>
__global__ void __launch_bounds__(THREADS, 1) pwa_fwd4_kernel(int N, int S, int save_o, Sched sch,
    float* __restrict__ part,                    // [G + 1][2 parts][2 consumers][PART]
    int* __restrict__ cnt,                       // [G + 1][2 consumers], zero at launch
    const __grid_constant__ CUtensorMap wmap,    // w16 [H*N][N]        box (64 j, 128 i)
    const __grid_constant__ CUtensorMap wmap64,  // the same, box (64 j, 64 i): the shared W chunk of a paired tile
    const __grid_constant__ CUtensorMap vmap,    // vhm [H*N][S*C]      box (64 (s,c), 64 j)
    const __nv_bfloat16* __restrict__ Yg,        // y   [S*N][D]        (read as RS fragments)
    const __nv_bfloat16* __restrict__ DMASK,     // drop_msa keep-mask [N][D] (0/1, shared over s) or nullptr
    float dscale,                                // 1 / (1 - p)
    const __grid_constant__ CUtensorMap rmap,    // msa [S*N][D]        box (64, 64)
    const __grid_constant__ CUtensorMap gmap,    // wg  [HC][D]         box (64, 32)
    const __grid_constant__ CUtensorMap omap_w,  // wo  [D][HC]         box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap outmap,  // out [S*N][D]        box (64, 64)
    const __grid_constant__ CUtensorMap savemap) { // o   natural [S][N][HC] 3-D box (32 c, 64 tok, 2 s), 64B swizzle
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  unsigned char* smb = smem_raw + ((1024u - (sbase & 1023u)) & 1023u);
  __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(smb);
  using L = SMX<NST>;
  __nv_bfloat16* sRing = sm + L::SRING;
  __nv_bfloat16* sWGb = sm + L::SWG;
  __nv_bfloat16* sWOb = sm + L::SWO;
  __nv_bfloat16* sOUTb = sm + L::SOUT;
  __nv_bfloat16* sOb = sm + L::SO;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smb + L::SEND * 2);
  uint64_t* full = bars;                 // [NST]
  uint64_t* empty = full + NST;          // [NST], count 8 (the consumer warps)
  uint64_t* fullW = empty + NST;         // [2] head parity
  uint64_t* wfree = fullW + 2;           // [2], count 2
  uint64_t* resB = wfree + 2;            // [2] per consumer: residual tiles landed
  int* second = reinterpret_cast<int*>(resB + 2);   // [2] per consumer: this CTA arrived second at a cut tile
  const int tid = threadIdx.x, lane = tid & 31;
  const int NCH = N / 64;                                        // j-chunks per head (odd)
  const int NSPH = (NCH + JPS - 1) / JPS;                        // stages per head (the last holds one chunk)
  const int g = blockIdx.x;
  const int u0 = sch.start(g), u1 = sch.start(g + 1);
  auto seg_at = [&](int u) {                                     // the segment starting at unit u (< u1)
    Seg s;
    s.t = u / H; s.h0 = u - s.t * H; s.h1 = min(H, s.h0 + (u1 - u));
    return s;
  };

  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { tma::bar_init(full + i, 1); tma::bar_init(empty + i, 8); }
    for (int i = 0; i < 2; ++i) { tma::bar_init(fullW + i, 1); tma::bar_init(wfree + i, 2); tma::bar_init(resB + i, 1); }
    tma::bar_init_fence();
    wg::proxy_fence();
  }
  __syncthreads();

  if (tid >= 256) {
    // ===================== producer: one issuing thread per ring SLOT (lane 0 of producer warp p owns slot p) =====================
    static_assert(NST <= 4, "one producer warp per ring slot");
    wg::reg_dealloc();
    const int pw = (tid - 256) >> 5;
    if (lane == 0 && pw < NST) {
      int gs = 0, gh = 0;                                            // stage / head counters of this CTA
      for (int u = u0; u < u1;) {
        const Seg sg = seg_at(u);
        u += sg.h1 - sg.h0;
        const Tile a = tile_of(sch, sg.t, 0), b = tile_of(sch, sg.t, 1);
        for (int h = sg.h0; h < sg.h1; ++h, ++gh) {
          const int hb = gh & 1;
          if (pw == 0) {
            if (gh >= 2) tma::wait(wfree + hb, ((gh >> 1) - 1) & 1);
            tma::expect_tx(fullW + hb, (32 * 64 + 64 * 32) * 2);
            tma::load_2d(&gmap, tma::sa(sWGb + hb * 32 * 64), fullW + hb, 0, h * C);
            tma::load_2d(&omap_w, tma::sa(sWOb + hb * 64 * 32), fullW + hb, h * C, 0);
          }
          for (int js = 0; js < NSPH; ++js, ++gs) {                 // one stage = up to JPS j-chunks
            const int st = gs % NST;
            if (st != pw) continue;
            __nv_bfloat16* stg = sRing + st * STG;
            if (gs >= NST) tma::wait(empty + st, ((gs / NST) - 1) & 1);
            const int nq = min(JPS, NCH - js * JPS);
            tma::expect_tx(full + st, nq * 3 * TILE * 2);
            for (int q = 0; q < nq; ++q) {
              const int jc = js * JPS + q;
              __nv_bfloat16* chunk = stg + q * 3 * TILE;            // full: [W c0 | W c1 | v]; paired: [W | v c0 | v c1]
              if (a.full) {
                tma::load_2d(&wmap, tma::sa(chunk), full + st, jc * BJ, h * N + a.i0);       // one box of 128 i rows
                tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, a.sp * NB, h * N + jc * BJ);
              } else {
                tma::load_2d(&wmap64, tma::sa(chunk), full + st, jc * BJ, h * N + a.i0);
                tma::load_2d(&vmap, tma::sa(chunk + TILE), full + st, a.sp * NB, h * N + jc * BJ);
                tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, b.sp * NB, h * N + jc * BJ);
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
  const int r_acc = wl * 16 + (lane >> 2);
  auto release = [&](int gst) {                                  // this warp is done with stage gst's slot
    if (lane == 0) tma::arrive(empty + (gst % NST));
  };
  __nv_bfloat16* sOUT = sOUTb + c * 2 * TILE;
  __nv_bfloat16* sO = sOb + c * TILE;
  float oacc[32], gacc0[16], gacc1[16], out0[32], out1[32];
  uint32_t yf[2][16];                                            // y tiles of this tile as RS A-fragments:
                                                                 // [s][k-step*4 + {r, r+8, r k+8, r+8 k+8}]
  const int cq = (lane & 3) * 2;
  auto load_y = [&](int u) {                                     // plain global loads straight into the fragment layout
    if (u >= u1) return;
    const Tile x = tile_of(sch, u / H, c);
#pragma unroll
    for (int si = 0; si < BS; ++si) {
      const uint32_t* base = reinterpret_cast<const uint32_t*>(Yg + ((long)(x.s0 + si) * N + x.i0) * D);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        yf[si][ks * 4 + 0] = __ldg(base + (r_acc * D + ks * 16 + cq) / 2);
        yf[si][ks * 4 + 1] = __ldg(base + ((r_acc + 8) * D + ks * 16 + cq) / 2);
        yf[si][ks * 4 + 2] = __ldg(base + (r_acc * D + ks * 16 + 8 + cq) / 2);
        yf[si][ks * 4 + 3] = __ldg(base + ((r_acc + 8) * D + ks * 16 + 8 + cq) / 2);
      }
    }
  };
  int gs = 0, gh = 0, nres = 0, nsg = 0;
  PWA_TS(0);
  load_y(u0);
  for (int u = u0; u < u1;) {
    const Seg sg = seg_at(u);
    u += sg.h1 - sg.h0;
    const Tile x = tile_of(sch, sg.t, c);
    const int i0 = x.i0, s0 = x.s0;
    // the consumer's W rows and v chunk in a stage slot
    const int aoff = x.full ? c * TILE : 0, boff = x.full ? 2 * TILE : (1 + c) * TILE;
    const int hres = sg.h0 + (sg.h1 - sg.h0) / 2;
#pragma unroll
    for (int q = 0; q < 32; ++q) { out0[q] = 0.f; out1[q] = 0.f; }
    for (int h = sg.h0; h < sg.h1; ++h, ++gh) {
      const int hb = gh & 1;
      if (h == hres && wtid == 0) {                                // residual tiles into the output staging
        tma::wait_read<0>();                                       // (the previous out / o stores have read their staging)
        tma::expect_tx(resB + c, 2 * TILE * 2);
        for (int si = 0; si < BS; ++si) tma::load_2d(&rmap, tma::sa(sOUT + si * TILE), resB + c, 0, (s0 + si) * N + i0);
      }
      tma::wait(fullW + hb, (gh >> 1) & 1);
      const __nv_bfloat16* wgt = sWGb + hb * 32 * 64;
      const __nv_bfloat16* wot = sWOb + hb * 64 * 32;
      // gate GEMMs of this head (both s), A = the y fragments in registers: issued ahead of the contraction, they overlap it
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si)
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          wg::mma_m64n32k16_rs(yf[si][ks * 4 + 0], yf[si][ks * 4 + 1], yf[si][ks * 4 + 2], yf[si][ks * 4 + 3], wg::desc(wgt + wg::off(0, ks * 2)), si == 0 ? gacc0 : gacc1, ks == 0 ? 0 : 1);
      wg::commit();
      // ---- contraction: NSPH stages of up to JPS j-chunks ----
      for (int js = 0; js < NSPH; ++js, ++gs) {
        const int st = gs % NST;
        tma::wait(full + st, (gs / NST) & 1);
        wg::fence();
        const int nq = min(JPS, NCH - js * JPS);
#pragma unroll
        for (int q = 0; q < JPS; ++q) {
          if (q < nq) {
            const __nv_bfloat16* a = sRing + st * STG + q * 3 * TILE + aoff;
            const __nv_bfloat16* bv = sRing + st * STG + q * 3 * TILE + boff;
#pragma unroll
            for (int ks = 0; ks < BJ / 16; ++ks)
              wg::mma_m64n64k16_kmn(wg::desc(a + wg::off(0, ks * 2)), wg::desc_mn(bv + ks * 16 * 64), oacc, (js == 0 && q == 0 && ks == 0) ? 0 : 1);
          }
        }
        wg::commit();
        if (js > 0) { wg::wait<1>(); release(gs - 1); }
        if (js == 0 && h > sg.h0) {                                  // the previous head's out-projection group
                                                                     // is retired (older than this stage's
          wg::wait<1>();                                             // group): every warp is past that head's Wo_h / Wg_h tiles
          wg_sync();
          if (wtid == 0) tma::arrive(wfree + ((gh - 1) & 1));
        }
      }
      wg::wait<0>();
      release(gs - 1);
      // ---- o for the backward: natural-layout tile via 3-D TMA from dedicated staging ----
      if (save_o) {
        if (wtid == 0) tma::wait_read<0>();                          // the previous head's o store (and the tile's out store)
        wg_sync();
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int si = nt >> 2, cc = (nt & 3) * 8 + (lane & 3) * 2;
          *reinterpret_cast<uint32_t*>(sO + tma::sw64nat<64>(r_acc, si, cc)) = pack2(oacc[nt * 4 + 0], oacc[nt * 4 + 1]);
          *reinterpret_cast<uint32_t*>(sO + tma::sw64nat<64>(r_acc + 8, si, cc)) = pack2(oacc[nt * 4 + 2], oacc[nt * 4 + 3]);
        }
        wg::proxy_fence();
        wg_sync();
        if (wtid == 0) { tma::store_3d(&savemap, tma::sa(sO), h * C, x.live ? i0 : ROW_OOB, s0); tma::commit(); }
      }
      // ---- multiply by the gate and out-project, one s at a time (the gate accumulators are complete: wait<0> above) ----
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si) {
        uint32_t af[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* o = oacc + (si * 4 + nt) * 4;
          const float* gg = (si == 0 ? gacc0 : gacc1) + nt * 4;
          const float v0 = o[0] / (1.f + __expf(-gg[0])), v1 = o[1] / (1.f + __expf(-gg[1]));   // exactly pwa_fwd3's arithmetic
          const float v2 = o[2] / (1.f + __expf(-gg[2])), v3 = o[3] / (1.f + __expf(-gg[3]));
          af[nt * 2 + 0] = pack2(v0, v1);
          af[nt * 2 + 1] = pack2(v2, v3);
        }
        float* out = si == 0 ? out0 : out1;
        wg::mma_m64n64k16_rs(af[0], af[1], af[2], af[3], wg::desc64(wot + wg::off64(0, 0)), out, 1);
        wg::mma_m64n64k16_rs(af[4], af[5], af[6], af[7], wg::desc64(wot + wg::off64(0, 2)), out, 1);
      }
      wg::commit();                                                  // NOT waited: it retires under the next head's contraction
      if (h == sg.h1 - 1) {
        wg::wait<0>();
        wg_sync();                                                   // every warp is past this head's weight tiles
        if (wtid == 0) tma::arrive(wfree + hb);
        load_y(u);                                                   // the y fragments are free: prefetch the next tile's into them
      }
    }
    PWA_TS(1 + 3 * nsg);
    // ---- a cut tile: publish this part; the second arriver sums part 0 + part 1 and finishes the tile ----
    bool finish = true;
    if (sg.h0 > 0 || sg.h1 < H) {
      finish = false;
      if (x.live) {
        const int split = sg.h0 > 0 ? g : g + 1, pi = sg.h0 > 0 ? 1 : 0;
        float* base = part + (long)split * 4 * PART + c * PART + wtid * 64;
        float* mine = base + pi * 2 * PART;
#pragma unroll
        for (int q = 0; q < 32; ++q) { mine[q] = out0[q]; mine[32 + q] = out1[q]; }
#ifndef PWA_VAR_NOSYNC
        __threadfence();
        wg_sync();
        if (wtid == 0) second[c] = atomicAdd(cnt + split * 2 + c, 1) == 1 ? 1 : 0;
        wg_sync();
        finish = *reinterpret_cast<volatile int*>(second + c) != 0;
#endif
        if (finish) {
          __threadfence();
#pragma unroll
          for (int q = 0; q < 32; ++q) {
            out0[q] = __ldcg(base + q) + __ldcg(base + 2 * PART + q);
            out1[q] = __ldcg(base + 32 + q) + __ldcg(base + 2 * PART + 32 + q);
          }
        }
      }
    }
    PWA_TS(2 + 3 * nsg);
    // ---- (drop_msa) residual add and the output store ----
    tma::wait(resB + c, nres & 1);
    ++nres;
    PWA_TS(3 + 3 * nsg);
    ++nsg;
    if (finish && x.live) {
      // drop_msa: one keep-mask per (token, channel) shared over s: u = bf16(bf16(update) * (mask / (1 - p))) -- the stock bf16(x / (1 - p))
      float dm[16][2];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int cc = nt * 8 + (lane & 3) * 2;
        if (DMASK != nullptr) {
          const float2 m0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(DMASK + (long)(i0 + r_acc) * D + cc));
          const float2 m1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(DMASK + (long)(i0 + r_acc + 8) * D + cc));
          dm[nt * 2][0] = m0.x * dscale; dm[nt * 2][1] = m0.y * dscale; dm[nt * 2 + 1][0] = m1.x * dscale; dm[nt * 2 + 1][1] = m1.y * dscale;
        } else {
          dm[nt * 2][0] = dm[nt * 2][1] = dm[nt * 2 + 1][0] = dm[nt * 2 + 1][1] = 1.f;
        }
      }
#pragma unroll
      for (int si = 0; si < BS; ++si) {
        float* out = si == 0 ? out0 : out1;
        __nv_bfloat16* so = sOUT + si * TILE;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int cc = nt * 8 + (lane & 3) * 2;
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(so + tma::sw128(r_acc, cc)));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(so + tma::sw128(r_acc + 8, cc)));
          // the stock module rounds the update to bf16 before the (dropout and the) residual add
          float w0 = __bfloat162float(__float2bfloat16(out[nt * 4 + 0])), w1 = __bfloat162float(__float2bfloat16(out[nt * 4 + 1]));
          float w2 = __bfloat162float(__float2bfloat16(out[nt * 4 + 2])), w3 = __bfloat162float(__float2bfloat16(out[nt * 4 + 3]));
          if (DMASK != nullptr) {
            w0 = __bfloat162float(__float2bfloat16(w0 * dm[nt * 2][0])); w1 = __bfloat162float(__float2bfloat16(w1 * dm[nt * 2][1]));
            w2 = __bfloat162float(__float2bfloat16(w2 * dm[nt * 2 + 1][0])); w3 = __bfloat162float(__float2bfloat16(w3 * dm[nt * 2 + 1][1]));
          }
          *reinterpret_cast<uint32_t*>(so + tma::sw128(r_acc, cc)) = pack2(lo.x + w0, lo.y + w1);
          *reinterpret_cast<uint32_t*>(so + tma::sw128(r_acc + 8, cc)) = pack2(hi.x + w2, hi.y + w3);
        }
      }
      wg::proxy_fence();
      wg_sync();
      if (wtid == 0) {
        for (int si = 0; si < BS; ++si) tma::store_2d(&outmap, tma::sa(sOUT + si * TILE), 0, (s0 + si) * N + i0);
        tma::commit();
      }
    }
  }
  if (wtid == 0) tma::wait_all();
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tma_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr;
    // CUDA 13 has no unversioned PFN name and deprecates cudaGetDriverEntryPoint: ask for the 12.0 ABI by version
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
CUtensorMap map2d(void* base, long rows, long cols, int box_cols, int box_rows, CUtensorMapSwizzle sw, const char* what, long pitch = 0) {
  alignas(64) CUtensorMap m{};
  uint64_t gdim[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t gstride[1] = {(uint64_t)(pitch > 0 ? pitch : cols) * 2};
  uint32_t bdim[2] = {(uint32_t)box_cols, (uint32_t)box_rows};
  uint32_t estride[2] = {1, 1};
  CUresult r = tma_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, gdim, gstride, bdim, estride,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(", what, ") failed: ", (int)r);
  return m;
}
CUtensorMap map_nat(void* base, long row_stride, int N, int S, int bi) {   // natural [S][N][row_stride] bf16, box
                                                                           // (32 c, bi tok, 2 s), 64B swizzle
  alignas(64) CUtensorMap m{};
  uint64_t gdim[3] = {(uint64_t)HC, (uint64_t)N, (uint64_t)S};
  uint64_t gstride[2] = {(uint64_t)row_stride * 2, (uint64_t)N * row_stride * 2};
  uint32_t bdim[3] = {32, (uint32_t)bi, BS};
  uint32_t estride[3] = {1, 1, 1};
  CUresult r = tma_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, gdim, gstride, bdim, estride,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (natural) failed: ", (int)r);
  return m;
}

}  // namespace

template <int NST>
void launch_fwd4(int N, int S, int save_o, const Sched& sch, float* part, int* cnt, const __nv_bfloat16* dmask, float dscale, const CUtensorMap& wmap, const CUtensorMap& wmap64, const CUtensorMap& vmap,
                 const __nv_bfloat16* ymap, const CUtensorMap& rmap, const CUtensorMap& gmap, const CUtensorMap& omap_w, const CUtensorMap& outmap, const CUtensorMap& savemap) {
  constexpr int BYTES = SMX<NST>::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pwa_fwd4_kernel<NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));
    int nb = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pwa_fwd4_kernel<NST>, THREADS, BYTES));
    TORCH_WARN("pwa_fwd4_kernel<", NST, ">: ", BYTES, " B smem -> ", nb, " blocks/SM");
    attr = true;
  }
  pwa_fwd4_kernel<NST><<<sch.G, THREADS, BYTES, at::cuda::getCurrentCUDAStream()>>>(N, S, save_o, sch, part, cnt, wmap, wmap64, vmap, ymap, dmask, dscale, rmap, gmap, omap_w, outmap, savemap);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> pwa_fwd4(torch::Tensor w16, torch::Tensor vhm, torch::Tensor y, torch::Tensor wgw, torch::Tensor wow, torch::Tensor msa, bool save_o, int64_t nst, int64_t max_ctas,
                                    c10::optional<torch::Tensor> dmask, double dscale) {
  TORCH_CHECK(w16.is_cuda() && w16.scalar_type() == torch::kBFloat16 && w16.is_contiguous() && w16.dim() == 3 && w16.size(0) == H, "w16: [H, N, N] bf16");
  const int N = (int)w16.size(1);
  TORCH_CHECK(vhm.is_contiguous() && vhm.dim() == 3 && vhm.size(0) == H && vhm.size(1) == N && vhm.size(2) % C == 0, "vhm: [H, N, S*C]");
  const int S = (int)(vhm.size(2) / C);
  TORCH_CHECK(N % 128 == 64 && N >= 192 && S % BS == 0, "pwa_fwd4 serves N % 128 == 64, N >= 192 and S even");
  TORCH_CHECK(y.is_contiguous() && y.sizes() == torch::IntArrayRef({S, N, D}), "y: [S, N, D]");
  TORCH_CHECK(msa.is_contiguous() && msa.sizes() == torch::IntArrayRef({S, N, D}), "msa: [S, N, D]");
  TORCH_CHECK(wgw.is_contiguous() && wgw.sizes() == torch::IntArrayRef({HC, D}), "wg: [HC, D]");
  TORCH_CHECK(wow.is_contiguous() && wow.sizes() == torch::IntArrayRef({D, HC}), "wo: [D, HC]");
  auto out = torch::empty({S, N, D}, y.options());
  auto o = save_o ? torch::empty({S, N, HC}, y.options()) : torch::empty({0}, y.options());
  CUtensorMap wmap = map2d(w16.data_ptr(), (long)H * N, N, 64, 128, CU_TENSOR_MAP_SWIZZLE_128B, "w");
  CUtensorMap wmap64 = map2d(w16.data_ptr(), (long)H * N, N, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "w64");
  CUtensorMap vmap = map2d(vhm.data_ptr(), (long)H * N, (long)S * C, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "v");
  const __nv_bfloat16* ymap = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  CUtensorMap rmap = map2d(msa.data_ptr(), (long)S * N, D, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "msa");
  CUtensorMap gmap = map2d(wgw.data_ptr(), HC, D, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B, "wg");
  CUtensorMap omap_w = map2d(wow.data_ptr(), D, HC, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B, "wo");
  CUtensorMap outmap = map2d(out.data_ptr(), (long)S * N, D, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "out");
  CUtensorMap savemap = save_o ? map_nat(o.data_ptr(), HC, N, S, 64) : outmap;
  static int sms = 0;
  if (sms == 0) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, y.device().index());
  Sched sch;
  sch.NSP = S / BS;
  sch.NIf = N / 128;
  sch.NF = sch.NSP * sch.NIf;
  const int ntile = sch.NF + (sch.NSP + 1) / 2;
  sch.U = ntile * H;
  sch.G = std::min(ntile, sms);                                  // a CTA holds >= H head units: a tile is cut at most once
  if (max_ctas > 0 && max_ctas < sch.G) sch.G = (int)max_ctas;
  // a cut tile's two head sums and its arrival counter (fresh per call: the counter starts at zero)
  auto part = torch::empty({(long)(sch.G + 1) * 4 * PART}, y.options().dtype(torch::kFloat32));
  auto cnt = torch::zeros({(long)(sch.G + 1) * 2}, y.options().dtype(torch::kInt32));
  const __nv_bfloat16* dmp = nullptr;
  if (dmask.has_value()) {
    TORCH_CHECK(dmask->scalar_type() == torch::kBFloat16 && dmask->is_contiguous() && dmask->sizes() == torch::IntArrayRef({N, D}), "dmask: [N, D] bf16 keep-mask");
    dmp = reinterpret_cast<const __nv_bfloat16*>(dmask->data_ptr<at::BFloat16>());
  }
  const float dsc = (float)dscale;
  const int so = save_o ? 1 : 0;
  switch (nst) {
    case 3: launch_fwd4<3>(N, S, so, sch, part.data_ptr<float>(), cnt.data_ptr<int>(), dmp, dsc, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap, savemap); break;
    case 2: launch_fwd4<2>(N, S, so, sch, part.data_ptr<float>(), cnt.data_ptr<int>(), dmp, dsc, wmap, wmap64, vmap, ymap, rmap, gmap, omap_w, outmap, savemap); break;
    default: TORCH_CHECK(false, "nst must be 2 or 3");
  }
  return {out, o};
}

#ifdef PWA_DBG
torch::Tensor dbg_get() {
  auto t = torch::empty({2 * 132 * 16}, torch::dtype(torch::kInt64).device(torch::kCPU));
  cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_dbg, sizeof(long long) * 2 * 132 * 16);
  return t;
}
#endif
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
#ifdef PWA_DBG
  mod.def("dbg_get", &dbg_get);
#endif
  mod.def("pwa_fwd4", &pwa_fwd4, "PWA forward for N % 128 == 64: head-granular static ranges, paired tail tiles", py::arg("w16"), py::arg("vhm"), py::arg("y"), py::arg("wg"), py::arg("wo"), py::arg("msa"), py::arg("save_o") = false, py::arg("nst") = 3, py::arg("max_ctas") = 0, py::arg("dmask") = py::none(), py::arg("dscale") = 1.0);
}
