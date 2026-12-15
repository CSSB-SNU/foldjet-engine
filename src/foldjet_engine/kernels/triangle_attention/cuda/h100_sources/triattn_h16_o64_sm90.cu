// Triangle-attention core for H100 (sm_90a), inference, fp16 operands, for S % 128 == 64 (the odd 64-multiples; len64 round 3, "o64").
// The arithmetic, the shared-memory ring and the register budget are those of triattn_h16_t64_sm90.cu (128-query tasks of 2 pair rows, one producer
// warpgroup, two consumer warpgroups of 64 queries each, fp16 score accumulator seeded with the bias, lazy per-row offset raised by a warp vote,
// [O | l] += P [V | 1]); what differs is how the two tails are cut, so that no padded half tile is computed:
//  - the key tail: the 64 keys past the last full key tile are a 64-key sub-pipeline (m64n64 scores, 4 k16 PV steps) run FIRST, then the
//    128-key tiles.  The count of tail tiles is hidden from the compiler (1 + (nk >> 20)): with a straight-line tail ptxas serialises the wgmma stage.
//  - the query tail: the last 64 queries of a pair row do not get a task of their own that leaves a consumer warpgroup idle.  A tail task covers
//    the same 64 queries of FOUR pair rows (consumer warpgroup w takes rows 4 g + 2 w + {0, 1}); the bias tile is the same for both warpgroups
//    and the K | V ring stages are per (tile, row), 4 per tile, released by one warpgroup (two arrivals per warp).
// Tasks 0 .. nfull - 1 are the ordinary 128-query tasks (S / 128 query tiles), then the tail tasks.  The bias is [B, H, S, Sp] (Sp = S rounded
// up to 128, -inf columns past S) as for the base core: the 64-key tail tile reads the first 64 columns of its last tile only.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <type_traits>
#include "sm90.cuh"
using namespace sm90;

#ifndef TA_NKV
#define TA_NKV 4
#endif
#ifndef TA_NB
#define TA_NB 2
#endif
#ifndef TA_ORDER1_MINS
#define TA_ORDER1_MINS 2048
#endif
#ifndef TA_BIAS_L2
#define TA_BIAS_L2 (20 << 20)
#endif
#ifndef TA_TAU
#define TA_TAU 8.f
#endif
#ifndef TA_DYN
#define TA_DYN 1
#endif
#ifndef TA_POLY
#define TA_POLY 8
#endif
#ifndef TA_POLY16
#define TA_POLY16 8
#endif
#ifndef KM_MAXB
#define KM_MAXB 64
#endif
#ifndef O64_NOTAIL
#define O64_NOTAIL 0     // experiments only (wrong results): 1 no key-tail tile, 2 no query-tail tasks
#endif
namespace {
constexpr int D = 32, BM = 128, BN = 128, R = 2, NKV = TA_NKV, NB = TA_NB;
constexpr int QT = BM * D;
constexpr int KVT = BN * D;
constexpr int STG = 3 * KVT;
constexpr int BT = BM * BN;
constexpr int THREADS = 384;
constexpr int NO = 20;
constexpr int SMEM = 1024 + (NB * BT + R * QT + NKV * STG) * 2 + 256;
static_assert(SMEM <= 232448, "one CTA per SM");
static_assert((NKV & (NKV - 1)) == 0 && NKV >= 4, "the ring index is a mask");

#define H16_U8(b) "+r"(d[b]), "+r"(d[b + 1]), "+r"(d[b + 2]), "+r"(d[b + 3]), "+r"(d[b + 4]), "+r"(d[b + 5]), "+r"(d[b + 6]), "+r"(d[b + 7])
// S += Q . K^T with an fp16 accumulator: m64n128k16, A = Q from registers (fp16 pairs), B = K from shared (K-major).  d = 32 fp16 pairs:
// d[2 i + h] = row 8 h + lane / 4 of the warp's 16, columns 8 i + 2 (lane % 4) + {0, 1}.
__device__ __forceinline__ void mma_h16_n128(uint32_t (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : H16_U8(0), H16_U8(8), H16_U8(16), H16_U8(24) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// F8QK: S += Q . K^T on e4m3, fp16 accumulator: m64n128k32, A = Q from registers (4 x 4 e4m3:
// S += Q . K^T over 64 keys: m64n64k16 (fp16 accumulator): d = 16 pairs, d[2 i + h] = row 8 h + lane / 4, columns 8 i + 2 (lane % 4) + {0, 1}
__device__ __forceinline__ void mma_h16_n64(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " SM90_L16 ", {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : H16_U8(0), H16_U8(8) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// [O | l] += P [V | 1]: m64n40k16, fp16 x fp16 -> fp32, A = P from registers, B = [V | ones] from shared (MN-major).
__device__ __forceinline__ void mma_h16_n40(float (&d)[20], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
               "%15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 1;\n}\n"
               : SM90_D16(0), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// [O | l] += P [V | 1] for 16-channel heads: m64n24k16 (columns 0..15 = V, 16..23 = ones).
__device__ __forceinline__ void mma_h16_n24(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 1;\n}\n"
               : SM90_D8(0), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hmin2(uint32_t a, uint32_t b) { uint32_t r; asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint32_t hfma2r(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint32_t hex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
// 2^x on f16x2 pairs without the MUFU (FMA / ALU pipes): x clamped at -15 (results below 2^-14.5 flush to 0), j = round(x) by the 1551
// shift, f = x - j in [-0.5, 0.5], 2^f by a degree-3 polynomial (Chebyshev-economised Taylor, ~1.2e-4 relative before the fp16 roundings),
// times 2^j whose fp16 exponent field is the low bits of the shifted sum (15 + j for j >= -14, 0 for j = -15).
__device__ __forceinline__ uint32_t hex2_poly(uint32_t x) {
  uint32_t t, jf, f, p, s, r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));                 // -15
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(x), "r"(0x660F660Fu));              // + 1551: rounds x to an integer
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(jf) : "r"(t), "r"(0xE60FE60Fu));             // - 1551 (exact)
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(jf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(0x2B1B2B1Bu), "r"(f), "r"(0x33C433C4u));   // c3 f + c2
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x398C398Cu));            // .. f + c1
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));            // .. f + c0
  s = (t << 10) & 0x7C007C00u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(p), "r"(s));
  return r;
}
template <int NP> __device__ __forceinline__ uint32_t hexp(uint32_t a, int i) {   // NP of every 16 pairs on the polynomial (1, 2, 4, 8 or 16; 0: none)
  if (NP > 0 && i % (16 / (NP > 0 ? NP : 1)) == (16 / (NP > 0 ? NP : 1)) - 1) return hex2_poly(a);
  return hex2(a);
}
__device__ __forceinline__ float hlo(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a & 0xffffu))); }
__device__ __forceinline__ float hhi(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a >> 16))); }
__device__ __forceinline__ uint32_t hdup(float x) { const unsigned short h = __half_as_ushort(__float2half_rn(x)); return (uint32_t)h | ((uint32_t)h << 16); }
__device__ __forceinline__ float hround(float x) { return __half2float(__float2half_rn(x)); }
}  // namespace

// ORD1: task order query tile, head in its group of hg, row group, head group; else query tile, head, row group.  DH: channels per head (32, or 16 compact).
template <bool ORD1, int DH>
__global__ void __launch_bounds__(THREADS, 1) triattn_h16_o64_sm90(
    int N, int H, int S, int B, int ntasks, float scl,   // scl = scale * log2(e)
    int hg,
    const __grid_constant__ CUtensorMap qmap,            // q rows, box 128 rows (the full tasks)
    const __grid_constant__ CUtensorMap qmap64,          // q rows, box 64 rows (the tail tasks)
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,            // sbias [B*H*S][Sp] fp16, box (64, 128), 128B swizzle
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int* __restrict__ FLAGS,
    const __nv_bfloat16* __restrict__ GATE,
    int gate_h16,
    __nv_bfloat16* __restrict__ U, long ldg,
    int* __restrict__ SCHED,
    const int* __restrict__ KT,
    const unsigned char* __restrict__ KM) {
  constexpr bool N24 = (DH != D);
  constexpr bool K16 = N24;
  constexpr int OW = N24 ? 12 : 20;
  constexpr int LS = OW - 4;
  constexpr bool POLY = true;
  constexpr int NP = DH == D ? TA_POLY : TA_POLY16;
  const int QF = S / BM, NK = (S + BN - 1) / BN, NG = (N + R - 1) / R;
  const int NG2 = (N + 2 * R - 1) / (2 * R);
  const int nfull = B * H * NG * QF;
  const bool partial = (S & 127) != 0;                 // a 64-key tail tile exists (always true here)
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sB = sa(smb), sQ = sB + NB * BT * 2, sKV = sQ + R * QT * 2, bar0 = sKV + NKV * STG * 2;
  const uint32_t qf = bar0, qe = bar0 + 8;
  auto kvf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto kve = [&](int s) { return bar0 + 16 + 8 * (NKV + s); };                // count 8: the stage's MMAs retired (a tail-task stage: 4 warps, two arrivals each)
  auto bfu = [&](int s) { return bar0 + 16 + 8 * (2 * NKV + s); };
  auto bem = [&](int s) { return bar0 + 16 + 8 * (2 * NKV + NB + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < NKV * KVT / 2; i += THREADS) {     // the ones blocks: fp16 pairs (1, 1)
    const int s = i / (KVT / 2), e = i % (KVT / 2);
    reinterpret_cast<uint32_t*>(smb + (sKV - sB) + (s * STG + 2 * KVT) * 2)[e] = 0x3C003C00u;
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sB));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NKV; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NKV + k, 8); }
    for (int k = 0; k < NB; ++k) { bar_init(bars + 2 + 2 * NKV + k, 1); bar_init(bars + 2 + 2 * NKV + NB + k, 8); }
    bar_init_fence();
  }
  fence_proxy_async();
  __syncthreads();
  // task -> (b, h, qt, g, tail): tasks [0, nfull) the 128-query tasks (qt fastest), then the tail tasks (qt = QF; g = the group of FOUR rows)
  auto decode = [&](int t, int& b, int& h, int& qt, int& g, bool& tail) {
    tail = t >= nfull;
    int r;
    const int ng = tail ? NG2 : NG;
    if (tail) { qt = QF; r = t - nfull; } else { qt = t % QF; r = t / QF; }
    if (ORD1) { const int hl = r % hg; r /= hg; g = r % ng; r /= ng; h = (r % (H / hg)) * hg + hl; b = r / (H / hg); }
    else      { h = r % H; r /= H; g = r % ng; b = r / ng; }
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };
  volatile int* slot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 240);
  volatile int* nkslot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 252);
  auto load_head = [&](const CUtensorMap* map, uint32_t dst, uint32_t bar, int h, int row) {
    if (DH == D) load_2d(map, dst, bar, h * D, row);
    else asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                      :: "r"(dst), "l"(map), "r"(bar), "r"(0), "r"(h), "r"(row) : "memory");
  };
  __shared__ int kts[KM_MAXB];
  if (wg == 0) {
    reg_dealloc<40>();
    int lt = 0, bs = 0, bph = 0;
    uint32_t pa = 0;                                     // the K | V stage cursor, absolute (stage pa % NKV, phase (pa / NKV) & 1)
    // one key tile of a task: its bias tile (half: the 64-key tail tile, its first 64 columns) and the K / V tiles of the task's rows
    auto issue_tile = [&](int b, int h, int qt, int g, int j, bool half, bool tail) {
      wait(bem(bs), bph ^ 1);
      expect_tx(bfu(bs), half ? BT : BT * 2);
      for (int hh = 0; hh < (half ? 1 : 2); ++hh)
        load_2d(&bmap, sB + (bs * BT + hh * BM * 64) * 2, bfu(bs), j * BN + hh * 64, (b * H + h) * S + qt * BM);
      if (++bs == NB) { bs = 0; bph ^= 1; }
      for (int rr = 0; rr < (tail ? 2 * R : R); ++rr) {
        const int st = pa % NKV, ph = (pa / NKV) & 1;
        wait(kve(st), ph ^ 1);
        expect_tx(kvf(st), N24 ? (K16 ? KVT * 2 : KVT * 2 + KVT) : 2 * KVT * 2);
        const int rw = row0(b, (tail ? 2 * R * g : R * g) + rr) + j * BN;
        load_head(&kmap, sKV + st * STG * 2, kvf(st), h, rw);
        load_head(&vmap, sKV + (st * STG + KVT) * 2, kvf(st), h, rw);
        ++pa;
      }
    };
    if (tid == 0) prefetch_map(&qmap), prefetch_map(&qmap64), prefetch_map(&kmap), prefetch_map(&vmap), prefetch_map(&bmap);
    if (KM != nullptr) {
      const int chunks = B * S / 16;
      for (int b = tid; b < B; b += 128) kts[b] = 0;
      named_sync(1, 128);
      for (int c0 = 0; c0 < chunks; c0 += 128) {
        const int c = c0 + tid;
        int last = 0;
        if (c < chunks) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(KM) + c);
          const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (w4[i] != 0u) last = (c * 16) % S + 4 * i + (31 - __clz(w4[i])) / 8 + 1;
        }
        last = max(last, __shfl_xor_sync(0xffffffffu, last, 1));
        last = max(last, __shfl_xor_sync(0xffffffffu, last, 2));
        if ((tid & 3) == 0 && c < chunks && last > 0) atomicMax(&kts[(c * 16) / S], last);
      }
      named_sync(1, 128);
    }
    if (tid == 0) {
      for (int t = blockIdx.x; t < ntasks; t = SCHED ? (int)gridDim.x + atomicAdd(SCHED, 1) : t + (int)gridDim.x, ++lt) {
        int b, h, qt, g; bool tail; decode(t, b, h, qt, g, tail);
        int nk = KM != nullptr ? min(NK, max(1, (kts[b] + BN - 1) / BN))
                     : KT != nullptr ? min(NK, max(1, __ldg(KT + b))) : NK;
        if (O64_NOTAIL & 1) nk = max(1, nk - (partial && nk == NK ? 1 : 0));   // (experiment: no key-tail tile; the consumers read the count from the slot)
        const bool htail = partial && nk == NK;          // the 64-key tail tile is live: streamed first
        wait(qe, (lt & 1) ^ 1);
        if (SCHED) *slot = t;
        *nkslot = nk;
        expect_tx(qf, R * QT * 2);
        if (!tail) {
          for (int r = 0; r < R; ++r) load_head(&qmap, sQ + r * QT * 2, qf, h, row0(b, R * g + r) + qt * BM);
        } else {   // warpgroup w, row r: its 64 queries in the half w of Q slot r (where the 128-query tasks keep them)
          for (int w2 = 0; w2 < 2; ++w2)
            for (int r = 0; r < R; ++r) load_head(&qmap64, sQ + (r * QT + w2 * 64 * D) * 2, qf, h, row0(b, 2 * R * g + 2 * w2 + r) + qt * BM);
        }
        if (htail) issue_tile(b, h, qt, g, NK - 1, true, tail);
        for (int j = 0; j < nk - (htail ? 1 : 0); ++j) issue_tile(b, h, qt, g, j, false, tail);
      }
      if (SCHED) {
        wait(qe, (lt & 1) ^ 1);
        *slot = -1;
        arrive(qf);
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int qrow = 64 * w + 16 * wi;                // this warp's first query row in the Q tile (where its Q fragments sit)
  const int lrow = qrow + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t qlane = sQ + lrow * D * 2;
  const uint64_t kd0 = K16 ? gdesc(sKV, 16, 256, SW32) : desc_k64(sKV);
  const uint64_t vd0 = N24 ? gdesc(sKV + KVT * 2, KVT * 2, 256, SW32) : desc_mn64(sKV + KVT * 2, KVT * 2);
  const uint32_t scl2 = hdup(scl);
  int bs = 0, bph = 0;
  uint32_t ga = 0, xa = 0, abase = 0;                // absolute K | V stage cursors: G's stage, the stage whose PV retires next, the task's first stage
  uint32_t qa[R][2][4];
  float o[R][OW], m[R][2];
  uint32_t scM[R][32];                              // per row: scores of 128 keys (fp16 pairs), then probabilities
  uint32_t scT[R][16];                              // the 64-key tail tile's
  auto scr = [&](auto W, int r) -> auto& { if constexpr (decltype(W)::value == 128) return scM[r]; else return scT[r]; };
  bool tail = false;
  uint32_t blane = 0;
  int STT = 2, xr = 0;
  // G of (tile, row r): bias fragments -> sc (the accumulator's initial value), S += Q_r K^T issued
  auto G = [&](auto W, int r) {
    constexpr int WK = decltype(W)::value;
    auto& sc = scr(W, r);
    if (r == 0) wait(bfu(bs), bph);
    const uint32_t btile = blane + bs * BT * 2;
#pragma unroll
    for (int i2 = 0; i2 < WK / 16; ++i2) {
      uint32_t r4[4];
      ldsm_x4(btile + (i2 >> 2) * BM * 128 + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
#pragma unroll
      for (int e = 0; e < 4; ++e) sc[4 * i2 + e] = r4[e];
    }
    if (r == R - 1) {
      fence_regs(sc);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(bem(bs));
      if (++bs == NB) { bs = 0; bph ^= 1; }
    }
    const uint32_t st = ga % NKV;
    wait(kvf(st), (ga / NKV) & 1);
    wg_fence();
    if constexpr (WK == 128) {
      mma_h16_n128(sc, qa[r][0], desc_off(kd0, st * STG * 2));
      if (DH == D) mma_h16_n128(sc, qa[r][1], desc_off(kd0, st * STG * 2 + 32));
    } else {
      mma_h16_n64(sc, qa[r][0], desc_off(kd0, st * STG * 2));
      if (DH == D) mma_h16_n64(sc, qa[r][1], desc_off(kd0, st * STG * 2 + 32));
    }
    wg_commit();
    ga += (r == R - 1) ? (uint32_t)(STT - 1) : 1u;
  };
  auto PV = [&](auto W, int r) {
    constexpr int WK = decltype(W)::value;
    auto& sc = scr(W, r);
    const uint32_t st = xa % NKV;
#pragma unroll
    for (int kk = 0; kk < WK / 16; ++kk) {
      const uint32_t a[4] = {sc[4 * kk], sc[4 * kk + 1], sc[4 * kk + 2], sc[4 * kk + 3]};
      if constexpr (N24) mma_h16_n24(o[r], a, desc_off(vd0, st * STG * 2 + kk * 512));
      else mma_h16_n40(o[r], a, desc_off(vd0, st * STG * 2 + kk * 1024));
    }
    wg_commit();
  };
  auto release = [&](int rr) {
    __syncwarp();
    const uint32_t st = xa % NKV;
    if (lane == 0) { arrive(kve(st)); if (tail) arrive(kve(st)); }
    xa += (rr == R - 1) ? (uint32_t)(STT - 1) : 1u;
  };
  // row r's scores -> probabilities in place: the offset is raised (o and l rescaled) when a lane of the warp sees a logit past it + TAU
  auto X = [&](auto W, int r) {
    constexpr int WK = decltype(W)::value;
    constexpr int NR = WK / 4;
    auto& sc = scr(W, r);
    uint32_t t0, t1;
    {
      uint32_t a[NR / 4], b2[NR / 4];
#pragma unroll
      for (int i = 0; i < NR / 4; ++i) { a[i] = hmax2(sc[4 * i], sc[4 * i + 2]); b2[i] = hmax2(sc[4 * i + 1], sc[4 * i + 3]); }
#pragma unroll
      for (int n = NR / 8; n >= 1; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; ++i) { a[i] = hmax2(a[i], a[i + n]); b2[i] = hmax2(b2[i], b2[i + n]); }
      t0 = a[0]; t1 = b2[0];
    }
    const float p0 = fmaxf(hlo(t0), hhi(t0)) * scl, p1 = fmaxf(hlo(t1), hhi(t1)) * scl;
    float f0 = 1.f, f1 = 1.f;
    if (__any_sync(0xffffffffu, !(m[r][0] > -INFINITY) | !(m[r][1] > -INFINITY) | (p0 > m[r][0] + TA_TAU) | (p1 > m[r][1] + TA_TAU))) {
      float m0 = fmaxf(hlo(t0), hhi(t0)), m1 = fmaxf(hlo(t1), hhi(t1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
      m0 *= scl; m1 *= scl;
      const bool u0 = m0 > m[r][0] + TA_TAU, u1 = m1 > m[r][1] + TA_TAU;
      if (__any_sync(0xffffffffu, u0 | u1)) {
        const float n0 = u0 ? hround(m0) : m[r][0], n1 = u1 ? hround(m1) : m[r][1];
        f0 = u0 ? ex2f(m[r][0] - n0) : 1.f; f1 = u1 ? ex2f(m[r][1] - n1) : 1.f;
        if constexpr (WK == 128) {   // (the base's form: the rescale inside the branch)
#pragma unroll
          for (int i = 0; i < OW / 4; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
        }
        m[r][0] = n0; m[r][1] = n1;
      }
    }
    // the rescale of [O | l] outside the divergent branch (ptxas serialises the wgmma stage, C7520, when the accumulators are written inside it
    // in the straight-line tail); the 128-key pipeline keeps the base's conditional form
    if constexpr (WK == 64) {
#pragma unroll
      for (int i = 0; i < OW / 4; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
    }
    const uint32_t nm0 = hdup(m[r][0] > -INFINITY ? -m[r][0] : 0.f), nm1 = hdup(m[r][1] > -INFINITY ? -m[r][1] : 0.f);
#pragma unroll
    for (int i = 0; i < NR / 2; ++i) {
      sc[2 * i] = hexp<POLY ? NP : 0>(hfma2(sc[2 * i], scl2, nm0), i);
      sc[2 * i + 1] = hexp<POLY ? NP : 0>(hfma2(sc[2 * i + 1], scl2, nm1), i);
    }
  };
  auto step = [&](auto W, int r) {
    G(W, r);
    PV(W, 1 - r);
    wg_wait<1>();
    fence_regs(scr(W, r));
    X(W, r);
    wg_wait<0>();
    fence_regs(o[0]); fence_regs(o[1]);
    release(1 - r);
  };
  using W128 = std::integral_constant<int, 128>;
  using W64 = std::integral_constant<int, 64>;
  int lt = 0;
  for (int t = blockIdx.x;; t += SCHED ? 0 : (int)gridDim.x, ++lt) {
    if (SCHED == nullptr && t >= ntasks) break;
    wait(qf, lt & 1);
    if (SCHED) {
      t = *slot;
      if (t < 0) break;
    }
    int b, h, qt, g; decode(t, b, h, qt, g, tail);
    const int nk = *nkslot;
    const bool htail = partial && nk == NK;
    const int nm = nk - (htail ? 1 : 0);
    STT = tail ? 2 * R : R;
    const int qd = tail ? 16 * wi : qrow;            // the warp's first query row of the task's 64 / 128 queries (bias, output)
    blane = sB + (qd + (lane & 7) + 8 * ((lane >> 3) & 1)) * 128;
    ga = xa = abase + (tail ? R * w : 0);
    // Q fragments of the warp's 16 rows
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qlane + r * QT * 2 + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[r][ks]);
#pragma unroll
    for (int r = 0; r < R; ++r) { fence_regs(qa[r][0]); fence_regs(qa[r][1]); }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(qe);
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int i = 0; i < OW; ++i) o[r][i] = 0.f;
      m[r][0] = m[r][1] = -INFINITY;
    }
    uint4 gpre[R][2];
    auto gate_pre = [&]() {
      if (GATE != nullptr) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int n = min(tail ? 2 * R * g + R * w + r : R * g + r, N - 1);
#pragma unroll
          for (int half = 0; half < 2; ++half)
            gpre[r][half] = (8 * t4 < DH && qt * BM + qd + g8 + 8 * half < S) ? __ldg(reinterpret_cast<const uint4*>(GATE + ((size_t)row0(b, n) + qt * BM + qd + g8 + 8 * half) * ldg + h * DH + 8 * t4)) : make_uint4(0, 0, 0, 0);
        }
      }
    };
    // `cnt` tiles of width W, the last one peeled: the same pipeline for the 64-key tail tile (cnt 1) and the 128-key main tiles
    auto run = [&](auto W, int cnt, bool gate) {
      G(W, 0);
      wg_wait<0>();
      fence_regs(scr(W, 0));
      X(W, 0);
      for (int j = 0; j + 1 < cnt; ++j) { step(W, 1); step(W, 0); }
      if (gate) gate_pre();
      step(W, 1);
      wg_fence();
      PV(W, 1);
      wg_wait<0>();
      fence_regs(o[0]); fence_regs(o[1]);
      release(1);
    };
    // (the tail's tile count is 1 in every call, written so that the compiler cannot see it: with the loop of `run` removed the straight-line pipeline
    // of one tile makes ptxas serialise every wgmma)
    if (htail) run(W64{}, 1 + (nk >> 20), nm == 0);
    if (nm > 0) run(W128{}, nm, true);
    abase += (uint32_t)(STT * nk);
    // ---- epilogue: O_r / l_r -> bf16 -> out (a quad transposes its 4 x 4 words so each lane stores 16 contiguous bytes); LSE
    bool bad = false;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int n = tail ? 2 * R * g + R * w + r : R * g + r;
      if (n >= N) continue;
      const float l0 = o[r][LS], l1 = o[r][LS + 2];
      const int q0 = qt * BM + qd + g8;
      const bool qv0 = q0 < S, qv1 = q0 + 8 < S;
      bad |= (qv0 && (!(l0 > 0.f) || !(l0 < 3.0e38f))) || (qv1 && (!(l1 > 0.f) || !(l1 < 3.0e38f)));
      const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
      if (LSE != nullptr && t4 == 0) {
        float* lp = LSE + ((size_t)(b * N + n) * H + h) * S + q0;
        if (qv0) lp[0] = (m[r][0] > -INFINITY ? m[r][0] : 0.f) + __log2f(l0);
        if (qv1) lp[8] = (m[r][1] > -INFINITY ? m[r][1] : 0.f) + __log2f(l1);
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float inv = half ? inv1 : inv0;
        uint32_t in[4], outw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) in[i] = 4 * i < LS ? pack2(o[r][4 * i + 2 * half] * inv, o[r][4 * i + 2 * half + 1] * inv) : 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int sidx = (t4 - k) & 3, didx = (t4 + k) & 3;
          uint32_t send = in[0];
#pragma unroll
          for (int i = 1; i < 4; ++i) send = sidx == i ? in[i] : send;
          const uint32_t recv = __shfl_sync(0xffffffffu, send, (lane & ~3) | didx);
#pragma unroll
          for (int i = 0; i < 4; ++i) if (didx == i) outw[i] = recv;
        }
        const size_t orow = (size_t)row0(b, n) + q0 + 8 * half;
        if (OUT != nullptr && 8 * t4 < DH && (half ? qv1 : qv0)) *reinterpret_cast<uint4*>(OUT + orow * (H * DH) + h * DH + 8 * t4) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
        if (GATE != nullptr && 8 * t4 < DH && (half ? qv1 : qv0)) {
          const uint4 gv = gpre[r][half];
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t uw[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 gg = gate_h16 ? make_float2(hlo(gw[i]), hhi(gw[i])) : bf2f(gw[i]), oo = bf2f(outw[i]);
            uw[i] = pack2(oo.x / (1.f + __expf(-gg.x)), oo.y / (1.f + __expf(-gg.y)));
          }
          *reinterpret_cast<uint4*>(U + orow * (H * DH) + h * DH + 8 * t4) = make_uint4(uw[0], uw[1], uw[2], uw[3]);
        }
      }
    }
    if (bad) atomicAdd(FLAGS, 1);
  }
}

namespace {
torch::Tensor& flags_for(const torch::Device& dev) {
  static torch::Tensor flags[16];
  auto& f = flags[dev.index()];
  if (!f.defined()) f = torch::zeros({2}, torch::TensorOptions().device(dev).dtype(torch::kInt32));
  return f;
}
}  // namespace

// as triattn_fwd_h16 of triattn_h16_t64_sm90.cu (q, k, v [B, N, S, H, 32 | 16] fp16; sbias fp16 [B, H, S, Sp]; no bias_transposed) for S % 128 == 64.
std::vector<torch::Tensor> triattn_fwd_o64(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale, bool want_lse,
                                           c10::optional<torch::Tensor> gate, bool want_out,
                                           c10::optional<torch::Tensor> key_tiles, c10::optional<torch::Tensor> key_mask) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && (q.size(4) == D || q.size(4) == 16), "q [B, N, S, H, 32 | 16]");
  const long dh = q.size(4);
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % 128 == 64 && S > 0, "S % 128 == 64");
  const long Sp = (S + BN - 1) / BN * BN;
  const long ld = q.stride(2);
  for (const auto* t : {&q, &k, &v}) {
    TORCH_CHECK(t->scalar_type() == torch::kHalf && t->sizes() == q.sizes() && t->stride(4) == 1 && t->stride(3) == dh &&
                t->stride(2) == ld && t->stride(1) == S * ld && t->stride(0) == N * S * ld && ld % 8 == 0 && ld >= H * dh,
                "q / k / v: [B, N, S, H, 32 | 16] fp16 rows at one common stride");
  }
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.numel() == B * H * S * Sp,
              "sbias: fp16 [B, H, S, Sp] contiguous (Sp = S rounded up to 128, the columns past S -inf)");
  const uint64_t rows = (uint64_t)(B * N * S);
  auto m2 = [&](const torch::Tensor& t, const char* what, unsigned box) {
    if (dh != D)
      return make_map<3>(t.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {32, 1, box}, CU_TENSOR_MAP_SWIZZLE_64B,
                         what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
    return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), rows}, {(uint64_t)ld}, {32, box}, CU_TENSOR_MAP_SWIZZLE_64B, what,
                       CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  CUtensorMap qm = m2(q, "q", 128), qm64 = m2(q, "q64", 64), km = m2(k, "k", 128), vm = m2(v, "v", 128);
  if (dh != D)
    km = make_map<3>(k.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {16, 1, 128}, CU_TENSOR_MAP_SWIZZLE_32B, "k",
                     CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  if (dh != D)
    vm = make_map<3>(v.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {16, 1, 128}, CU_TENSOR_MAP_SWIZZLE_32B, "v",
                     CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)Sp, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B,
                               "sbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  TORCH_CHECK(!key_tiles.has_value() || (key_tiles->is_cuda() && key_tiles->scalar_type() == torch::kInt32 && key_tiles->is_contiguous() &&
              key_tiles->numel() == B), "key_tiles: int32 [B] contiguous");
  const int* kt = key_tiles.has_value() ? key_tiles->data_ptr<int>() : nullptr;
  TORCH_CHECK(!key_mask.has_value() || (!key_tiles.has_value() && key_mask->is_cuda() && key_mask->scalar_type() == torch::kBool &&
              key_mask->is_contiguous() && key_mask->numel() == B * S && B <= KM_MAXB && reinterpret_cast<uintptr_t>(key_mask->data_ptr()) % 16 == 0),
              "key_mask: bool [B, S] contiguous, 16-byte aligned, B <= KM_MAXB (else key_tiles)");
  const unsigned char* km_ptr = key_mask.has_value() ? reinterpret_cast<const unsigned char*>(key_mask->data_ptr()) : nullptr;
  const bool has_gate = gate.has_value();
  const bool store_out = want_out || !has_gate;
  TORCH_CHECK(!has_gate || ((gate->scalar_type() == torch::kBFloat16 || gate->scalar_type() == torch::kHalf) && gate->is_cuda() && gate->sizes() == q.sizes() && gate->stride(4) == 1 &&
              gate->stride(3) == dh && gate->stride(2) % 8 == 0 && gate->stride(1) == S * gate->stride(2) && gate->stride(0) == N * S * gate->stride(2)),
              "gate: [B, N, S, H, 32 | 16] bf16 or fp16, rows at one stride");
  const auto bf = q.options().dtype(torch::kBFloat16);
  auto out = torch::empty({store_out ? B : 0, N, S, H, dh}, bf);
  auto u = torch::empty({has_gate ? B : 0, N, S, H, dh}, bf);
  auto lse = torch::empty({want_lse ? B : 0, N, H, S}, q.options().dtype(torch::kFloat32));
  auto& flags = flags_for(q.device());
  const long ng = (N + R - 1) / R, ng2 = (N + 2 * R - 1) / (2 * R);
  const long ntasks = B * H * (ng * (S / BM) + ((O64_NOTAIL & 2) ? 0 : ng2));
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  const bool dyn = TA_DYN && ntasks >= 16L * grid;
  auto sched = torch::zeros({dyn ? 1 : 0}, q.options().dtype(torch::kInt32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int hg = (int)H;
  if (S >= TA_ORDER1_MINS) hg = 1;
  else while (hg > 1 && (H % hg != 0 || (double)hg * S * S * 2 > (double)(TA_BIAS_L2))) --hg;
  const bool ord1 = hg < H;
  auto run = [&](auto dhc) {
    constexpr int DH = decltype(dhc)::value;
    static bool attr = false;
    if (!attr) {
      for (auto kk : {triattn_h16_o64_sm90<false, DH>, triattn_h16_o64_sm90<true, DH>})
        C10_CUDA_CHECK(cudaFuncSetAttribute(kk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
      attr = true;
    }
    auto kernel = ord1 ? triattn_h16_o64_sm90<true, DH> : triattn_h16_o64_sm90<false, DH>;
    kernel<<<grid, THREADS, SMEM, stream>>>(
      (int)N, (int)H, (int)S, (int)B, (int)ntasks, (float)(scale * 1.4426950408889634), hg, qm, qm64, km, vm, bm,
      store_out ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()) : nullptr, want_lse ? lse.data_ptr<float>() : nullptr, flags.data_ptr<int>(),
      has_gate ? reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr()) : nullptr, (int)(has_gate && gate->scalar_type() == torch::kHalf),
      has_gate ? reinterpret_cast<__nv_bfloat16*>(u.data_ptr<at::BFloat16>()) : nullptr, has_gate ? (long)gate->stride(2) : 0L,
      dyn ? sched.data_ptr<int>() : nullptr, kt, km_ptr);
  };
  if (dh == D) run(std::integral_constant<int, D>{});
  else run(std::integral_constant<int, 16>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse, flags, u};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_fwd_o64", &triattn_fwd_o64, "TriangleAttention core for S % 128 == 64 (key tail 64-key pipeline, query tail four-row tasks)",
        pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("sbias"), pybind11::arg("scale"), pybind11::arg("want_lse"),
        pybind11::arg("gate") = pybind11::none(), pybind11::arg("want_out") = true, pybind11::arg("key_tiles") = pybind11::none(),
        pybind11::arg("key_mask") = pybind11::none());
}
