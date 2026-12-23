// Triangle-attention core for H100 (sm_90a), inference, fp16 operands, NATIVE 64-granular tiles, "n64d": two consumer warpgroups share ONE K | V | ones stage.
// Task kinds (every tile is 64 queries x 64 keys of one pair row; no dead half, no tail tile):
//  A (pair): the two 64-query blocks 2p, 2p + 1 of the same RW = 3 pair rows: warpgroup w owns block 2p + w; K | V | ones of the 3 rows is staged ONCE per key
//     block and read by both warpgroups (K / V bytes per query-key-row halve: 1.0 instead of 2.0); each warpgroup has its own bias ring (its own query block).
//  B (single): when the number of 64-query blocks is odd, the last block: the two warpgroups take rows 3g, 3g + 1, 3g + 2 and 3g + 3 .. 3g + 5 of it, each with
//     its own K | V | ones stage (the layout of the first n64 core).
// Tasks of kind A come first (dynamic schedule), then kind B.  The remaining lines below are the first n64 core notes.
// by the tile design itself:
//  - a consumer warpgroup owns 64 queries and RW = 3 pair rows; its sub-steps are the (key block, row) tiles in key-block-major order, and a three-stage
//    software pipeline runs over them: while the exponentials of tile s run on the CUDA cores, the QK^T of tile s + 1 and the PV of tile s - 1 are in
//    flight on the tensor cores (three score buffers, one per row: the buffer being written by the next QK^T, the one being exponentiated and the
//    one the previous PV still reads are always three different ones).  The base core (two rows, 128-key tiles) overlaps one PV with one
//    exponential phase only.
//  - Q is the A operand from shared memory (no Q fragments in registers: 24 registers for the third row);
//  - the bias tile (64 x 64) is read by both consumer warpgroups and all six rows of the task; one K | V | ones stage per (warpgroup, tile).
// Arithmetic as in triattn_h16_t64_sm90.cu (fp16 score accumulator seeded with the bias fragment, lazy per-row offset raised by a warp vote,
// p = 2^(s scale log2 e - m) on f16x2 pairs, [O | l] += P [V | 1] in fp32).
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <type_traits>
#include "sm90.cuh"
using namespace sm90;

#ifndef N64_NKV
#define N64_NKV 3         // K | V | ones stages per consumer warpgroup (one per key block: the three rows of the block)
#endif
#ifndef N64_NB
#define N64_NB 2          // bias ring stages per warpgroup (one per key block)
#endif
#ifndef N64_RW
#define N64_RW 3          // pair rows per consumer warpgroup
#endif
#ifndef N64_RESC
#define N64_RESC 0        // 1: the [O | l] rescale after the offset branch, unconditional (f = 1 when the offset stays)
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
namespace {
constexpr int D = 32, T = 64, RW = N64_RW, CW = 2, NKV = N64_NKV, NB = N64_NB;
constexpr int QT = T * D;                                  // Q tile [64 q][32], 64B swizzle (4 KiB)
constexpr int KVT = T * D;                                 // K or V tile [64 k][32] (4 KiB)
constexpr int STB = 7 * KVT * 2;                            // a stage in bytes: K of the 3 rows, V of the 3 rows, one ones block
constexpr int BT = T * T;                                  // bias tile fp16 [64 q][64 k], 128B swizzle (8 KiB)
constexpr int THREADS = 128 * (CW + 1);
constexpr int NBAR = 4 + 2 * CW * NKV + 2 * CW * NB;
constexpr int SMEM = 1024 + (CW * NB * BT + CW * RW * QT) * 2 + CW * NKV * STB + 8 * NBAR + 64;
static_assert(SMEM <= 232448, "one CTA per SM");
static_assert(RW == 3, "RW: the three-stage pipeline needs three rows");

#define H16_U8(b) "+r"(d[b]), "+r"(d[b + 1]), "+r"(d[b + 2]), "+r"(d[b + 3]), "+r"(d[b + 4]), "+r"(d[b + 5]), "+r"(d[b + 6]), "+r"(d[b + 7])
// S += Q K^T over 64 keys, fp16 accumulator, A = Q and B = K both from shared memory (K-major): m64n64k16; d[2 i + h] = row 8 h + lane / 4, columns 8 i + 2 (lane % 4) + {0, 1}
__device__ __forceinline__ void mma_qk_ss(uint32_t (&d)[16], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " SM90_L16 ", %16, %17, p, 1, 1, 0, 0;\n}\n"
               : H16_U8(0), H16_U8(8) : "l"(a), "l"(b));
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

#ifndef N64_QDB
#define N64_QDB 1         // 1: S % 128 == 0 launches double-buffer the Q tiles (the second buffer in the idle ring 1)
#endif
#ifndef N64_DYNMIN
#define N64_DYNMIN 4      // the dynamic task schedule from this many tasks per CTA
#endif
#ifndef N64_C3
#define N64_C3 1          // 1: odd block counts >= 3 end with kind C tasks (two rows x three blocks, six tiles) instead of single-block kind B tasks (twice the K / V traffic a tile)
#endif
#ifndef N64_MIXQ
#define N64_MIXQ 1        // 1: odd 64-query block counts too: kind A tasks run double-buffered, ring 1 is handed to the kind B tasks after the last one
#endif
#ifndef N64_STSM
#define N64_STSM 1        // 1: ALLA launches transpose the output by stmatrix through a private shared tile (no quad shuffles)
#endif
#ifndef N64_NOEPI
#define N64_NOEPI 0       // experiment only (wrong results): skip the output transpose / stores (measures the epilogue's share of a task)
#endif
#ifndef N64_TRACE
#define N64_TRACE 0       // 1: per-task clock64 timestamps of consumer warpgroup 0 into g_trace (6 per task, 16 tasks per CTA; read by triattn_trace)
#endif
__device__ unsigned long long g_trace[256 * 16 * 6];

// ORD1: task order query block, head in its group of hg, row group, head group; else query block, head, row group.  ALLA: every task is a pair task (an even number of
// 64-query blocks): ring 1 of the K / V stages is idle, its memory holds a second Q buffer, the next task's Q tiles load while this task runs.  DH: channels per head (32, or 16 compact).
// C3 (odd block counts >= 3, with ALLA): the last three 64-query blocks form kind C tasks, two rows x three blocks (six tiles, as a pair task), not a single-block kind B task
template <bool ORD1, bool ALLA, int DH, bool MIXB = false, bool C3 = false>
__global__ void __launch_bounds__(THREADS, 1) triattn_h16_n64d_sm90(
    int N, int H, int S, int B, int ntasks, float scl,   // scl = scale * log2(e)
    int hg,
    const __grid_constant__ CUtensorMap qmap,            // q rows, box 64 rows, 64B swizzle (DH 16: 3-D, box (32, 1, 64): the channels past 16 read as zeros)
    const __grid_constant__ CUtensorMap kmap,            // k rows, box 64 rows (DH 16: 16 channels, 32B swizzle)
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,            // sbias [B*H*S][Sp] fp16, box (64, 64), 128B swizzle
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
  constexpr int NP = DH == D ? TA_POLY : TA_POLY16;
  const int NBQ = S / T, NBK = S / T;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  // shared layout: bias ring [NB][BT] | Q [CW * RW][QT] | K | V | ones rings [CW][NKV][STG] | barriers
  const uint32_t sB = sa(smb), sQ = sB + CW * NB * BT * 2, sKV = sQ + CW * RW * QT * 2, bar0 = sKV + CW * NKV * STB;
  auto qf = [&](int i) { return bar0 + 8 * i; };
  auto qe = [&](int i) { return bar0 + 16 + 8 * i; };
  const uint32_t sQ2 = sKV + NKV * STB;                  // ALLA: the second Q buffer (ring 1 is idle)
  const uint32_t sBx = sQ2 + 2 * STB;                    // C3: the third bias tile ring (ring 1, stage 2: idle without kind B tasks)
  const int q2off = (int)(sQ2 - sQ);
  auto kvf = [&](int w, int s) { return bar0 + 32 + 8 * (w * NKV + s); };
  auto kve = [&](int w, int s) { return bar0 + 32 + 8 * (CW * NKV + w * NKV + s); };      // count 4: the stage's MMAs retired in the warpgroup's 4 warps
  auto bfu = [&](int w, int s) { return bar0 + 32 + 8 * (2 * CW * NKV + w * NB + s); };
  auto bem = [&](int w, int s) { return bar0 + 32 + 8 * (2 * CW * NKV + CW * NB + w * NB + s); };   // count 4: the warpgroup read its bias fragments
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < CW * NKV * KVT / 2; i += THREADS) {     // the ones blocks: fp16 pairs (1, 1)
    const int s = i / (KVT / 2), e = i % (KVT / 2);
    reinterpret_cast<uint32_t*>(smb + (sKV - sB) + s * STB + 6 * KVT * 2)[e] = 0x3C003C00u;
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sB));
    bar_init(bars, 1); bar_init(bars + 1, 1); bar_init(bars + 2, 2 * 128); bar_init(bars + 3, 2 * 128);
    for (int k = 0; k < CW * NKV; ++k) { bar_init(bars + 4 + k, 1); bar_init(bars + 4 + CW * NKV + k, 128); }
    for (int k = 0; k < CW * NB; ++k) { bar_init(bars + 4 + 2 * CW * NKV + k, 1); bar_init(bars + 4 + 2 * CW * NKV + CW * NB + k, 128); }
    bar_init_fence();
  }
  fence_proxy_async();
  __syncthreads();
  const int NG2 = (N + 1) / 2;
  const int NP2 = (C3 ? (NBQ - 3) : NBQ) / 2, NG3 = (N + 2) / 3, NG6 = (N + 5) / 6;
  const int TA = B * H * NP2 * NG3;                    // kind A tasks (pairs of 64-query blocks) first, then the kind C tasks (the last three blocks, C3) or the kind B tasks (the last, single block)
  const int TC = C3 ? B * H * NG2 : 0;
  struct TaskInfo { bool a, c; int b, h, qb0, qb1, rb0, rb1; };   // per warpgroup: its query block and its first pair row; kind C: three blocks from qb0, rows rb0, rb0 + 1
  auto decode = [&](int t, TaskInfo& k) {
    int nq, ng, ti, g, r;
    k.c = false;
    if (t < TA) { k.a = true; nq = NP2; ng = NG3; ti = t; }
    else if (t < TA + TC) { k.a = true; k.c = true; nq = 1; ng = NG2; ti = t - TA; }
    else { k.a = false; nq = 1; ng = NG6; ti = t - TA - TC; }
    const int qb = ti % nq; r = ti / nq;
    if (ORD1) { const int hl = r % hg; r /= hg; g = r % ng; r /= ng; k.h = (r % (H / hg)) * hg + hl; k.b = r / (H / hg); }
    else      { k.h = r % H; r /= H; g = r % ng; k.b = r / ng; }
    if (k.c) { k.qb0 = k.qb1 = NBQ - 3; k.rb0 = k.rb1 = 2 * g; }
    else if (k.a) { k.qb0 = 2 * qb; k.qb1 = 2 * qb + 1; k.rb0 = k.rb1 = 3 * g; }
    else     { k.qb0 = k.qb1 = NBQ - 1; k.rb0 = 6 * g; k.rb1 = 6 * g + 3; }
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };
  volatile int* slot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 8 * NBAR);                // [2]: per Q buffer
  volatile int* nkslot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 8 * NBAR + 8);
  auto load_head = [&](const CUtensorMap* map, uint32_t dst, uint32_t bar, int h, int row) {
    if (DH == D) load_2d(map, dst, bar, h * D, row);
    else asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                      :: "r"(dst), "l"(map), "r"(bar), "r"(0), "r"(h), "r"(row) : "memory");
  };
  __shared__ int kts[KM_MAXB];
  if (wg == 0) {
    reg_dealloc<40>();
    int lt = 0, bs = 0, bph = 0;
    int uq0 = 0, uq1 = 0;                                // uses of each Q buffer so far (the barriers' phases)
    bool inB = false;                                    // the kind B tasks have begun (they all use buffer 0)
    uint32_t pa = 0;                                    // the stage cursor, absolute (stage pa % NKV, phase (pa / NKV) & 1); both rings advance together
    if (tid == 0) prefetch_map(&qmap), prefetch_map(&kmap), prefetch_map(&vmap), prefetch_map(&bmap);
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
        TaskInfo k; decode(t, k);
        const int b = k.b, h = k.h;
        const int nk = KM != nullptr ? min(NBK, max(1, (kts[b] + T - 1) / T))
                     : KT != nullptr ? min(NBK, max(1, 2 * __ldg(KT + b))) : NBK;
        int qbuf = 0;
        if (ALLA) {
          if (MIXB && !k.a && !inB) {                            // the first kind B task: ring 1 gets K / V stages, so the second Q buffer and the staging tiles must be retired
            inB = true;
            wait(qe(1), (uq1 & 1) ^ 1);
            if (SCHED && (lt & 1)) { slot[1] = -2; arrive(qf(1)); ++uq1; ++lt; }   // a skipped slot: the B tasks sit on buffer 0 (an even index)
          }
          qbuf = (MIXB && inB) ? 0 : (lt & 1);
          { const int up = qbuf ? uq1++ : uq0++; wait(qe(qbuf), (up & 1) ^ 1); }
        } else {
          wait(qe(0), (lt & 1) ^ 1);
        }
        if (SCHED) slot[qbuf] = t;
        nkslot[qbuf] = nk;
        expect_tx(qf(qbuf), CW * RW * QT * 2);
        for (int w = 0; w < CW; ++w)
          for (int r = 0; r < RW; ++r) {
            const int ti = w * RW + r;                   // kind C: tile ti is (row ti & 1, block ti >> 1)
            const int tn = k.c ? k.rb0 + (ti & 1) : (w ? k.rb1 : k.rb0) + r, tq = k.c ? k.qb0 + (ti >> 1) : (w ? k.qb1 : k.qb0);
            load_head(&qmap, sQ + (qbuf ? q2off : 0) + ti * QT * 2, qf(qbuf), h, row0(b, tn) + tq * T);
          }
        for (int j = 0; j < nk; ++j) {
          if (C3 && k.c) {                               // kind C: three bias tiles (blocks qb0 .. qb0 + 2) in one stage, read by both warpgroups; the second slot's barrier only keeps its phase
            wait(bem(0, bs), bph ^ 1);
            wait(bem(1, bs), bph ^ 1);
            expect_tx(bfu(0, bs), 3 * BT * 2);
#pragma unroll
            for (int s3 = 0; s3 < 3; ++s3)
              load_2d(&bmap, s3 < 2 ? sB + (s3 * NB + bs) * BT * 2 : sBx + bs * BT * 2, bfu(0, bs), j * T, (b * H + h) * S + (k.qb0 + s3) * T);
            arrive(bfu(1, bs));
          } else if (k.a) {
#pragma unroll
            for (int w = 0; w < CW; ++w) {               // each warpgroup's bias tile (its own query block)
              wait(bem(w, bs), bph ^ 1);
              expect_tx(bfu(w, bs), BT * 2);
              load_2d(&bmap, sB + (w * NB + bs) * BT * 2, bfu(w, bs), j * T, (b * H + h) * S + (w ? k.qb1 : k.qb0) * T);
            }
          } else {                                       // kind B: one query block, one bias tile in the first warpgroup's slot, read by both; the second slot's barrier only keeps its phase
            wait(bem(0, bs), bph ^ 1);
            wait(bem(1, bs), bph ^ 1);
            expect_tx(bfu(0, bs), BT * 2);
            load_2d(&bmap, sB + bs * BT * 2, bfu(0, bs), j * T, (b * H + h) * S + k.qb0 * T);
            arrive(bfu(1, bs));
          }
          if (++bs == NB) { bs = 0; bph ^= 1; }
          const int st = pa % NKV, ph = (pa / NKV) & 1;
          const int nrows = (C3 && k.c) ? 2 : RW;
          const uint32_t stbytes = nrows * (N24 ? (K16 ? KVT * 2 : KVT * 2 + KVT) : 2 * KVT * 2);
          if (k.a) {                                     // one stage for both warpgroups (ring 0); ring 1's barriers keep their phase
            wait(kve(0, st), ph ^ 1);
            wait(kve(1, st), ph ^ 1);
            expect_tx(kvf(0, st), stbytes);
            arrive(kvf(1, st));
            for (int r = 0; r < nrows; ++r) {
              const int rw = row0(b, k.rb0 + r) + j * T;
              load_head(&kmap, sKV + st * STB + r * KVT * 2, kvf(0, st), h, rw);
              load_head(&vmap, sKV + st * STB + (RW + r) * KVT * 2, kvf(0, st), h, rw);
            }
          } else {
#pragma unroll
            for (int w = 0; w < CW; ++w) {
              wait(kve(w, st), ph ^ 1);
              expect_tx(kvf(w, st), stbytes);
#pragma unroll
              for (int r = 0; r < RW; ++r) {
                const int rw = row0(b, (w ? k.rb1 : k.rb0) + r) + j * T;
                load_head(&kmap, sKV + (w * NKV + st) * STB + r * KVT * 2, kvf(w, st), h, rw);
                load_head(&vmap, sKV + (w * NKV + st) * STB + (RW + r) * KVT * 2, kvf(w, st), h, rw);
              }
            }
          }
          ++pa;
        }
      }
      if (SCHED) {
        const int qbuf = ALLA ? ((MIXB && inB) ? 0 : (lt & 1)) : 0;
        wait(qe(qbuf), ALLA ? ((((qbuf ? uq1 : uq0)) & 1) ^ 1) : ((lt & 1) ^ 1));
        slot[qbuf] = -1;
        arrive(qf(qbuf));
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = __shfl_sync(0xffffffffu, wg, 0) - 1, T4 = tid - 128 * wg, wi = T4 >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  uint32_t blane = sB + w * NB * BT * 2 + lrow * 128;     // the bias tile rows of this lane (kind B: the first warpgroup's slot)
  uint32_t bb[RW] = {blane, blane, blane};               // per tile slot: the bias tile it reads (kind C: three tiles of the stage)
  int krow[RW] = {0, 1, 2};                              // per tile slot: the pair row (of the stage) it reads
  auto kr = [&](int r) { return C3 ? krow[r] : r; };
  int bsrc = w;                                          // the slot whose full barriers the warpgroup waits on
  uint32_t sKVw = sKV + w * NKV * STB;                  // the warpgroup's stage ring (kind A tasks: ring 0, shared)
  int ksrc = w;                                          // the ring whose full barriers the warpgroup waits on
  uint64_t kd0 = K16 ? gdesc(sKVw, 16, 256, SW32) : desc_k64(sKVw);
  auto vdesc = [&](int r) { return N24 ? gdesc(sKVw + (RW + r) * KVT * 2, (RW - r) * KVT * 2, 256, SW32) : desc_mn64(sKVw + (RW + r) * KVT * 2, (RW - r) * KVT * 2); };   // V of row r; the stage's one ones block follows the three V blocks
  const uint64_t qd0 = desc_k64(sQ + w * RW * QT * 2);
  const uint32_t scl2 = hdup(scl);
  int bs = 0, bph = 0;
  int gst = 0, gph = 0, pst = 0, xst = 0;   // block stage cursors: the stage (and phase) of the next QK^T, of the next PV, the oldest unreleased stage
  int qoff = 0;                                      // byte offset of the current task's Q buffer (ALLA: buffer 1 lies in the idle ring 1)
  float o[RW][OW];
  uint32_t nmr[RW][2], thr[RW][2];                  // per row half: -offset and (offset + TAU) / scale, fp16 pairs (see X)
  const float rscl = 1.f / scl;
  uint32_t sc[RW][16];                              // per row: the scores of 64 keys (fp16 pairs), then its probabilities (the PV's A fragments)
  // the QK^T of the sub-step (row r, the current key block): bias fragments -> sc[r] (the accumulator's initial value), S += Q_r K^T issued
  auto G = [&](int r) {
    if (r == 0) wait(bfu(bsrc, bs), bph);
    const uint32_t btile = (C3 ? bb[r] : blane) + bs * BT * 2;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
#pragma unroll
      for (int e = 0; e < 4; ++e) sc[r][4 * i2 + e] = r4[e];
    }
    if (r == RW - 1) {
      fence_regs(sc[r]);
      fence_proxy_async();
      arrive(bem(w, bs));
      if (++bs == NB) { bs = 0; bph ^= 1; }
    }
    const int st = gst;
    if (r == 0) wait(kvf(ksrc, st), gph);
    wg_fence();
    mma_qk_ss(sc[r], desc_off(qd0, r * QT * 2 + qoff), desc_off(kd0, st * STB + kr(r) * KVT * 2));
    if (DH == D) mma_qk_ss(sc[r], desc_off(qd0, r * QT * 2 + 32 + qoff), desc_off(kd0, st * STB + kr(r) * KVT * 2 + 32));
    wg_commit();
    if (r == RW - 1 && ++gst == NKV) { gst = 0; gph ^= 1; }
  };
  auto PV = [&](int r, bool fence) {
    const int st = pst;
    if (fence) wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a[4] = {sc[r][4 * kk], sc[r][4 * kk + 1], sc[r][4 * kk + 2], sc[r][4 * kk + 3]};
      if constexpr (N24) mma_h16_n24(o[r], a, desc_off(vdesc(kr(r)), st * STB + kk * 512));
      else mma_h16_n40(o[r], a, desc_off(vdesc(kr(r)), st * STB + kk * 1024));
    }
    wg_commit();
    if (r == RW - 1 && ++pst == NKV) pst = 0;
  };
  auto release = [&]() {
    arrive(kve(w, xst));
    if (++xst == NKV) xst = 0;
  };
  // row r's scores -> probabilities in place.  The row's offset m is kept as nm = -m (fp16 pair, what the exponentials add) and a threshold th = (m + TAU) /
  // scale (fp16 pair): the lanes' own maxima are compared in fp16 against th (one setp.f16x2 per row half), no float work on the common path; the offset is
  // raised (o and l rescaled) when a lane of the warp sees a logit past it.  A row without a finite logit yet has th = -inf, nm = 0.
  auto X = [&](int r) {
    auto& s = sc[r];
    uint32_t t0, t1;
    {
      uint32_t a[4], b2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { a[i] = hmax2(s[4 * i], s[4 * i + 2]); b2[i] = hmax2(s[4 * i + 1], s[4 * i + 3]); }
#pragma unroll
      for (int n = 2; n >= 1; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; ++i) { a[i] = hmax2(a[i], a[i + n]); b2[i] = hmax2(b2[i], b2[i + n]); }
      t0 = a[0]; t1 = b2[0];
    }
    uint32_t over;
    asm("{\n.reg .pred p, q, r, s;\nsetp.gt.f16x2 p|q, %1, %3;\nsetp.gt.f16x2 r|s, %2, %4;\nor.pred p, p, q;\nor.pred r, r, s;\nor.pred p, p, r;\nselp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(over) : "r"(t0), "r"(t1), "r"(thr[r][0]), "r"(thr[r][1]));
    if (__any_sync(0xffffffffu, over != 0u)) {
      const float c0 = thr[r][0] == 0xFC00FC00u ? -INFINITY : -hlo(nmr[r][0]), c1 = thr[r][1] == 0xFC00FC00u ? -INFINITY : -hlo(nmr[r][1]);
      float m0 = fmaxf(hlo(t0), hhi(t0)), m1 = fmaxf(hlo(t1), hhi(t1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
      m0 *= scl; m1 *= scl;
      const bool u0 = m0 > c0 + TA_TAU, u1 = m1 > c1 + TA_TAU;
      if (__any_sync(0xffffffffu, u0 | u1)) {
        const float n0 = u0 ? hround(m0) : c0, n1 = u1 ? hround(m1) : c1;
        const float f0 = u0 ? ex2f(c0 - n0) : 1.f, f1 = u1 ? ex2f(c1 - n1) : 1.f;     // 2^(-inf) = 0 scales an empty sum
#pragma unroll
        for (int i = 0; i < OW / 4; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
        if (u0) { nmr[r][0] = hdup(-n0); thr[r][0] = hdup((n0 + TA_TAU) * rscl); }
        if (u1) { nmr[r][1] = hdup(-n1); thr[r][1] = hdup((n1 + TA_TAU) * rscl); }
      }
    }
    const uint32_t nm0 = nmr[r][0], nm1 = nmr[r][1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[2 * i] = hexp<NP>(hfma2(s[2 * i], scl2, nm0), i);
      s[2 * i + 1] = hexp<NP>(hfma2(s[2 * i + 1], scl2, nm1), i);
    }
  };
  // sub-step s = (key block j, row r): in ONE wgmma stage the QK^T of sub-step s + 1 and the PV of sub-step s - 1 are issued (their inputs -- the
  // bias fragments, the probabilities of s - 1 -- were defined before the stage began: ptxas serialises the wgmma otherwise, C7513), the
  // exponentials of s run under them, then both retire and the stage of s - 1 is released.  LAST: the final sub-step (no next QK^T; its own PV
  // follows).  The first sub-step of a task has no previous PV (peeled in the task loop).
  auto sub = [&](auto R_, auto LAST) {
    constexpr int r = decltype(R_)::value;
    constexpr int rn = (r + 1) % RW, rp = (r + RW - 1) % RW;
    constexpr bool last = decltype(LAST)::value;
    if constexpr (!last) G(rn);
    PV(rp, last);
    X(r);
    wg_wait<0>();
    if constexpr (!last) fence_regs(sc[rn]);
    fence_regs(o[0]); fence_regs(o[1]); fence_regs(o[2]);
    if constexpr (rp == RW - 1) release();
    if constexpr (last) {
      PV(r, true);
      wg_wait<0>();
      fence_regs(o[0]); fence_regs(o[1]); fence_regs(o[2]);
      release();
    }
  };
  int lt = 0;
  int cu0 = 0, cu1 = 0;                                // uses of each Q buffer so far
  bool inB = false;
  unsigned long long tt[6] = {0, 0, 0, 0, 0, 0};

  for (int t = blockIdx.x;; t += SCHED ? 0 : (int)gridDim.x, ++lt) {
    if (SCHED == nullptr && t >= ntasks) break;
    if (N64_TRACE) tt[0] = clock64();
    if (!SCHED) inB = t >= TA;
    const int cb = ALLA ? ((!MIXB || !inB) ? (lt & 1) : 0) : 0;
    int cph; if (cb) cph = cu1++; else cph = cu0++;
    wait(qf(cb), ALLA ? (cph & 1) : (lt & 1));
    if (N64_TRACE) tt[1] = clock64();
    if (SCHED) {
      t = slot[cb];
      if (t < 0) {
        if (t == -1) break;
        arrive(qe(cb)); inB = true; continue;               // the skipped slot before the first kind B task
      }
    }
    TaskInfo tk; decode(t, tk);
    inB = !tk.a;
    const int b = tk.b, h = tk.h, qb = w ? tk.qb1 : tk.qb0, rbw = w ? tk.rb1 : tk.rb0;
    {                                                     // kind A: both warpgroups read the stage of ring 0 (the broadcast keeps the descriptor math uniform)
      ksrc = __shfl_sync(0xffffffffu, tk.a ? 0 : w, 0);
      bsrc = __shfl_sync(0xffffffffu, (tk.a && !tk.c) ? w : 0, 0);
      blane = sB + bsrc * NB * BT * 2 + lrow * 128;
      if (C3) {                                           // kind C: tile slot r is (row ti & 1, block ti >> 1), ti = 3 w + r: its K / V row of the stage and its bias tile
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int ti = w * RW + r, s3 = ti >> 1;
          krow[r] = tk.c ? (ti & 1) : r;
          bb[r] = tk.c ? (s3 < 2 ? sB + s3 * NB * BT * 2 : sBx) + lrow * 128 : blane;
        }
      }
      sKVw = sKV + ksrc * NKV * STB;
      kd0 = K16 ? gdesc(sKVw, 16, 256, SW32) : desc_k64(sKVw);
    }
    const int nk = nkslot[cb];
    qoff = cb ? q2off : 0;
    // the Q tiles are read from shared by the wgmma: they are released (all consumers' qe arrivals) once the task's last QK^T has retired
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
      for (int i = 0; i < OW; ++i) o[r][i] = 0.f;
      nmr[r][0] = nmr[r][1] = 0u; thr[r][0] = thr[r][1] = 0xFC00FC00u;
    }
    G(0);
    wg_wait<0>();
    if (N64_TRACE) tt[2] = clock64();
    fence_regs(sc[0]);
    G(1);                                    // sub-step 0 (peeled: no previous PV, nothing to release)
    X(0);
    wg_wait<0>();
    if (N64_TRACE) tt[3] = clock64();
    fence_regs(sc[1]);
    for (int j = 0; j + 1 < nk; ++j) {
      sub(std::integral_constant<int, 1>{}, std::false_type{});
      sub(std::integral_constant<int, 2>{}, std::false_type{});
      sub(std::integral_constant<int, 0>{}, std::false_type{});
    }
    sub(std::integral_constant<int, 1>{}, std::false_type{});
    sub(std::integral_constant<int, 2>{}, std::true_type{});
    if (N64_TRACE) tt[4] = clock64();
    const bool stsm = ALLA && N64_STSM && (MIXB ? tk.a : true);       // kind A: the staging tiles (ring 1) are in use until the epilogue ends, so the Q buffer is released then
    const bool late = stsm && MIXB;                 // with kind B tasks the second Q buffer and the staging share ring 1 with their stages: the buffer is released after the epilogue
    if (!late) arrive(qe(cb));
    // ---- epilogue: O_r / l_r -> bf16 -> out (a quad transposes its 4 x 4 words so each lane stores 16 contiguous bytes); LSE; the gate
    uint4 gpre[RW][2];
    if (GATE != nullptr) {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int n = min(rbw + kr(r), N - 1), qbr = (C3 && tk.c) ? tk.qb0 + ((w * RW + r) >> 1) : qb;
#pragma unroll
        for (int half = 0; half < 2; ++half)
          gpre[r][half] = 8 * t4 < DH ? __ldg(reinterpret_cast<const uint4*>(GATE + ((size_t)row0(b, n) + qbr * T + 16 * wi + g8 + 8 * half) * ldg + h * DH + 8 * t4)) : make_uint4(0, 0, 0, 0);
      }
    }
    bool bad = false;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int n = rbw + kr(r), qbr = (C3 && tk.c) ? tk.qb0 + ((w * RW + r) >> 1) : qb;
      if (n >= N) continue;
      const float l0 = o[r][LS], l1 = o[r][LS + 2];
      const int q0 = qbr * T + 16 * wi + g8;
      bad |= !(l0 > 0.f) || !(l0 < 3.0e38f) || !(l1 > 0.f) || !(l1 < 3.0e38f);
      const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
      if (N64_NOEPI && inv0 + inv1 != 12345.f) continue;
      if (LSE != nullptr && t4 == 0) {
        float* lp = LSE + ((size_t)(b * N + n) * H + h) * S + q0;
        lp[0] = -hlo(nmr[r][0]) + __log2f(l0);
        lp[8] = -hlo(nmr[r][1]) + __log2f(l1);
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float inv = half ? inv1 : inv0;
        uint32_t in[4], outw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) in[i] = 4 * i < LS ? pack2(o[r][4 * i + 2 * half] * inv, o[r][4 * i + 2 * half + 1] * inv) : 0u;
        if (stsm) {   // the accumulator pairs to the warp's private staging tile by stmatrix, read back as 16 contiguous bytes a lane (swizzled: conflict free)
          const uint32_t sOutW = sQ2 + STB + ((w * 4 + wi) * RW + r) * 1024 + half * 512;   // stage 1 of ring 1 (K / V blocks only: the ones blocks must survive for the kind B tasks)
          stsm_x4(sOutW + (lane & 7) * 64 + ((((lane >> 3) ^ ((lane >> 1) & 3))) << 4), in[0], in[1], in[2], in[3]);
          __syncwarp();
          const float4 sv = lds128(sOutW + (lane >> 2) * 64 + (((lane & 3) ^ ((lane >> 3) & 3)) << 4));
          __syncwarp();
          outw[0] = __float_as_uint(sv.x); outw[1] = __float_as_uint(sv.y); outw[2] = __float_as_uint(sv.z); outw[3] = __float_as_uint(sv.w);
        } else {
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
        }
        const size_t orow = (size_t)row0(b, n) + q0 + 8 * half;
        if (OUT != nullptr && 8 * t4 < DH) *reinterpret_cast<uint4*>(OUT + orow * (H * DH) + h * DH + 8 * t4) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
        if (GATE != nullptr && 8 * t4 < DH) {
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
    if (late) { fence_proxy_async(); arrive(qe(cb)); }   // generic-proxy staging writes are done before a later TMA writes this memory
    if (bad) atomicAdd(FLAGS, 1);
    if (N64_TRACE) {
      tt[5] = clock64();
      if (w == 0 && T4 == 0 && lt < 16)
        for (int i = 0; i < 6; ++i) g_trace[((size_t)blockIdx.x * 16 + lt) * 6 + i] = tt[i];
    }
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

// q, k, v [B, N, S, H, 32 | 16] fp16 (rows at one common stride); sbias fp16 [B, H, S, Sp] (Sp >= S, Sp % 8 == 0: only the first S columns are read: the
// padded form of the base core is accepted as is); S % 64 == 0.  -> (out [B, N, S, H, dh] bf16, lse [B, N, H, S] base 2 (empty unless want_lse), flags,
// u = sigmoid(gate) o out when `gate` is given); key_tiles (128-key tiles, int32 [B]) / key_mask (bool [B, S]) as for the base core.
std::vector<torch::Tensor> triattn_fwd_n64(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale, bool want_lse,
                                           c10::optional<torch::Tensor> gate, bool want_out,
                                           c10::optional<torch::Tensor> key_tiles, c10::optional<torch::Tensor> key_mask) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && (q.size(4) == D || q.size(4) == 16), "q [B, N, S, H, 32 | 16]");
  const long dh = q.size(4);
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % T == 0 && S > 0, "S % 64 == 0");
  const long ld = q.stride(2);
  for (const auto* t : {&q, &k, &v}) {
    TORCH_CHECK(t->scalar_type() == torch::kHalf && t->sizes() == q.sizes() && t->stride(4) == 1 && t->stride(3) == dh &&
                t->stride(2) == ld && t->stride(1) == S * ld && t->stride(0) == N * S * ld && ld % 8 == 0 && ld >= H * dh,
                "q / k / v: [B, N, S, H, 32 | 16] fp16 rows at one common stride");
  }
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.dim() == 4 && sbias.size(0) == B && sbias.size(1) == H &&
              sbias.size(2) == S && sbias.size(3) >= S && sbias.size(3) % 8 == 0, "sbias: fp16 [B, H, S, Sp] contiguous, Sp >= S");
  const long Sp = sbias.size(3);
  const uint64_t rows = (uint64_t)(B * N * S);
  auto m2 = [&](const torch::Tensor& t, const char* what) {
    if (dh != D)
      return make_map<3>(t.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {32, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B,
                         what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
    return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), rows}, {(uint64_t)ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, what,
                       CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  CUtensorMap qm = m2(q, "q"), km = m2(k, "k"), vm = m2(v, "v");
  if (dh != D) {
    km = make_map<3>(k.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {16, 1, 64}, CU_TENSOR_MAP_SWIZZLE_32B, "k",
                     CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
    vm = make_map<3>(v.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {16, 1, 64}, CU_TENSOR_MAP_SWIZZLE_32B, "v",
                     CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  }
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B,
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
  const bool c3 = N64_C3 && N64_QDB && (S / T) % 2 == 1 && S / T >= 3;       // odd block counts from 3: kind C tasks (two rows x three blocks) in place of the single-block kind B tasks
  const long nq2 = (c3 ? (S / T - 3) : (S / T)) / 2, nodd = (S / T) % 2;
  const long ntasks = B * H * (nq2 * ((N + 2) / 3) + (c3 ? (N + 1) / 2 : nodd * ((N + 5) / 6)));
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  const bool dyn = TA_DYN && ntasks >= (long)N64_DYNMIN * grid;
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
      for (auto kk : {triattn_h16_n64d_sm90<false, false, DH>, triattn_h16_n64d_sm90<true, false, DH>, triattn_h16_n64d_sm90<false, true, DH>, triattn_h16_n64d_sm90<true, true, DH>,
                         triattn_h16_n64d_sm90<false, true, DH, true>, triattn_h16_n64d_sm90<true, true, DH, true>,
                         triattn_h16_n64d_sm90<false, true, DH, false, true>, triattn_h16_n64d_sm90<true, true, DH, false, true>})
        C10_CUDA_CHECK(cudaFuncSetAttribute(kk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
      attr = true;
    }
    const bool alla = N64_QDB && ((S / T) % 2 == 0 || N64_MIXQ);
    const bool mix = alla && (S / T) % 2 == 1 && !c3;
    auto kernel = c3 ? (ord1 ? triattn_h16_n64d_sm90<true, true, DH, false, true> : triattn_h16_n64d_sm90<false, true, DH, false, true>) : mix ? (ord1 ? triattn_h16_n64d_sm90<true, true, DH, true> : triattn_h16_n64d_sm90<false, true, DH, true>) : alla ? (ord1 ? triattn_h16_n64d_sm90<true, true, DH> : triattn_h16_n64d_sm90<false, true, DH>) : (ord1 ? triattn_h16_n64d_sm90<true, false, DH> : triattn_h16_n64d_sm90<false, false, DH>);
    kernel<<<grid, THREADS, SMEM, stream>>>(
      (int)N, (int)H, (int)S, (int)B, (int)ntasks, (float)(scale * 1.4426950408889634), hg, qm, km, vm, bm,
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

torch::Tensor triattn_trace(int grid) {
  auto t = torch::empty({grid, 16, 6}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_trace, (size_t)grid * 16 * 6 * sizeof(unsigned long long)));
  return t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_trace", &triattn_trace);
  m.def("triattn_fwd_n64", &triattn_fwd_n64, "TriangleAttention core, native 64-granular tiles (any S % 64 == 0)",
        pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("sbias"), pybind11::arg("scale"), pybind11::arg("want_lse"),
        pybind11::arg("gate") = pybind11::none(), pybind11::arg("want_out") = true, pybind11::arg("key_tiles") = pybind11::none(),
        pybind11::arg("key_mask") = pybind11::none());
}
