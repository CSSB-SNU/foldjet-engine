// Triangle-attention core for H100 (sm_90a), inference, fp16 operands, with 64 as the native granularity in BOTH the query and the key
// dimension (S = pair length = queries = keys, any multiple of 64; nothing is padded, no tail tile, no run-time tile branch).
//
//   out[b,n,h,q,:] = softmax_k( scale * q[b,n,h,q,:] . k[b,n,h,k,:] + bias[b,h,q,k] ) @ v[b,n,h,k,:]
//
// Pipeline.  A CTA task = one (b, h, 64-query block) x CW * 2 pair rows.  Warpgroup 0 = TMA producer (one thread); consumer warpgroup
// c = 0 .. CW - 1 handles the task's 64 queries of rows 2c, 2c + 1.  Keys are streamed in 64-key tiles: one bias tile (64 q x 64 k)
// read by every consumer warpgroup (all of them attend the same queries with the same bias), and per consumer warpgroup its own K | V
// ring.  A consumer alternates its two rows (QK^T of one row issued, PV of the other row issued, the exponentials of the first while
// that PV runs, then both retired): every key tile is the same instruction sequence.
//
// The arithmetic is that of triattn_h16_sm90.cu (fp16 score accumulator seeded with the bias fragment, lazy per-row offset raised by a
// warp vote, p = 2^(s scale log2 e - m) on f16x2 pairs, [O | l] += P [V | 1] with fp32 accumulation).  Heads of 16 channels (DH 16):
// q / k / v / gate / out compact [.., H, 16] in global memory.
//
// ptxas serialises the whole wgmma pipeline (DEPBAR after every wgmma, no warning in the log at our flags) when the consumer's control
// flow around the wgmma differs from this form: check a changed build's SASS (tools/len64v4/sass.sh).
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <type_traits>
#include "sm90.cuh"
using namespace sm90;
#ifdef W64_WD   // debug watchdog: a named hang instead of a silent one
__device__ __forceinline__ void wdwait(uint32_t b, uint32_t parity, int line) {
  const long long t0 = clock64();
  uint32_t ok = 0;
  while (true) {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(parity) : "memory");
    if (ok) return;
    if (clock64() - t0 > 1000000000LL) { printf("W64 WD hang: block %d tid %d line %d bar 0x%x parity %u\n", blockIdx.x, threadIdx.x, line, b, parity); __trap(); }
  }
}
#define wait(b, p) wdwait((b), (p), __LINE__)
#endif

#ifndef W64_NKV
#define W64_NKV 4         // K | V ring stages per consumer warpgroup (one per (key tile, row))
#endif
#ifndef W64_NB
#define W64_NB 3          // bias ring stages (one per key tile)
#endif
#ifndef W64_POLY
#define W64_POLY 8        // of every 16 exponential pairs, on the FMA pipes (0, 1, 2, 4, 8 or 16), the rest on the MUFU
#endif
#ifndef W64_TAU
#define W64_TAU 8.f       // a tile raises a row's offset only when its maximum exceeds it by more than this many log2 units
#endif
#ifndef W64_NOTAIL
#define W64_NOTAIL 0      // compile experiments only (wrong results)
#endif
#ifndef W64_NOMAIN
#define W64_NOMAIN 0
#endif
#ifndef W64_EXP
#define W64_EXP 0
#endif
#ifndef W64_V
#define W64_V 0
#endif
#ifndef W64_ONE
#define W64_ONE 0
#endif
#ifndef W64_REGS3
#define W64_REGS3 160     // registers per consumer thread with three consumer warpgroups
#endif
#ifndef W64_ORDER1_MINS
#define W64_ORDER1_MINS 2048
#endif
#ifndef W64_BIAS_L2
#define W64_BIAS_L2 (20 << 20)
#endif
#ifndef W64_KM_MAXB
#define W64_KM_MAXB 64
#endif

namespace {
constexpr int D = 32, T = 64, R = 2;                 // wgmma K-dim operand, the native tile (queries and keys), rows per warpgroup
constexpr int TW = 128;                              // the key width of a main sub-step (two native tiles); a last odd tile of 64 keys is a tail sub-step
constexpr int QTB = T * D * 2;                       // Q tile of one row [64 q][32 ch], 64B swizzle (4 KiB)
constexpr int KVB = TW * D * 2;                      // K or V block of one (row, main tile) (8 KiB); the stage holds K | V, the ones block is shared
constexpr int STGB = 2 * KVB;
constexpr int BTB = T * T * 2;                       // bias tile: fp16 [64 q][64 k], 128B swizzle (8 KiB); a main tile has two (key halves)
constexpr int BSB = 2 * BTB;                         // bias stage
constexpr int NKV = W64_NKV, NB = W64_NB;
template <int CW> constexpr int smem_bytes() { return 1024 + NB * BSB + R * CW * QTB + CW * NKV * STGB + KVB + 512; }

#define W64_U8(b) "+r"(d[b]), "+r"(d[b + 1]), "+r"(d[b + 2]), "+r"(d[b + 3]), "+r"(d[b + 4]), "+r"(d[b + 5]), "+r"(d[b + 6]), "+r"(d[b + 7])
// S += Q . K^T with an fp16 accumulator: m64n64k16, A = Q from registers, B = K from shared (K-major)
__device__ __forceinline__ void mma_qk(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 " SM90_L16 ", {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : W64_U8(0), W64_U8(8) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// [O | l] += P [V | 1]: m64n40k16, fp16 x fp16 -> fp32, A = P from registers, B = [V | ones] from shared (MN-major)
__device__ __forceinline__ void mma_pv40(float (&d)[20], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
               "%15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 1;\n}\n"
               : SM90_D16(0), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void mma_pv24(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 1;\n}\n"
               : SM90_D8(0), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint32_t hex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
// 2^x on f16x2 pairs without the MUFU (as in triattn_h16_sm90.cu)
__device__ __forceinline__ uint32_t hex2_poly(uint32_t x) {
  uint32_t t, jf, f, p, s, r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));                 // -15
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(x), "r"(0x660F660Fu));              // + 1551: rounds x to an integer
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(jf) : "r"(t), "r"(0xE60FE60Fu));             // - 1551 (exact)
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(jf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(0x2B1B2B1Bu), "r"(f), "r"(0x33C433C4u));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x398C398Cu));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
  s = (t << 10) & 0x7C007C00u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(p), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t hexp(uint32_t a, int i) {
  if (W64_POLY > 0 && i % (16 / (W64_POLY > 0 ? W64_POLY : 1)) == (16 / (W64_POLY > 0 ? W64_POLY : 1)) - 1) return hex2_poly(a);
  return hex2(a);
}
__device__ __forceinline__ float hlo(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a & 0xffffu))); }
__device__ __forceinline__ float hhi(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a >> 16))); }
__device__ __forceinline__ uint32_t hdup(float x) { const unsigned short h = __half_as_ushort(__float2half_rn(x)); return (uint32_t)h | ((uint32_t)h << 16); }
__device__ __forceinline__ float hround(float x) { return __half2float(__float2half_rn(x)); }
}  // namespace

// CW consumer warpgroups; DH channels per head (32 or 16); BTR: the bias stored [B, H, key, query], read transposed
// m64n128k16 fp16-accumulator S += Q K^T (main sub-steps: 128 keys)
__device__ __forceinline__ void mma_qk128(uint32_t (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : W64_U8(0), W64_U8(8), W64_U8(16), W64_U8(24) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

// CW consumer warpgroups; DH channels per head (32 or 16); BTR: the bias stored [B, H, key, query], read transposed
template <int CW, int DH, bool BTR>
__global__ void __launch_bounds__(128 * (CW + 1), 1) triattn_w64_sm90(
    int N, int H, int S, int ntasks, float scl,          // scl = scale * log2(e)
    int hg,                                              // heads per scheduling group (a divisor of H; H: one group)
    const __grid_constant__ CUtensorMap qmap,            // q [B*N*S][H*32] fp16, box (32, 64), 64B swizzle (DH 16: 3-D, box (32, 1, 64))
    const __grid_constant__ CUtensorMap kmap,            // box of 128 key rows (the rows past a 64-key tail tile are loaded and never used)
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,            // sbias [B*H*S][S] fp16, box (64, 64), 128B swizzle
    __nv_bfloat16* __restrict__ OUT,                     // [B*N*S][H*DH] contiguous, or nullptr (only U is wanted)
    float* __restrict__ LSE,                             // [B, N, H, S] base-2 log-sum-exp, or nullptr
    int* __restrict__ FLAGS,
    const __nv_bfloat16* __restrict__ GATE,              // optional gate g (rows at stride ldg): U = sigmoid(g) o bf16(O), or nullptr
    int gate_h16,
    __nv_bfloat16* __restrict__ U, long ldg,
    int* __restrict__ SCHED,                             // zeroed task counter (dynamic schedule), or nullptr: static
    const int* __restrict__ KT,                          // live 64-key tiles of each batch element [B], or nullptr: all
    const unsigned char* __restrict__ KM) {              // or the key mask itself (bool [B][S]): counted by the producer warpgroup
  constexpr int THREADS = 128 * (CW + 1);
  constexpr int RT = R * CW;                              // pair rows per task
  constexpr bool N24 = DH != D;                           // 16-channel heads: K / V as the 16 channels (32-byte swizzle), PV as m64n24
  constexpr int OW = N24 ? 12 : 20;                       // accumulator floats per row: [O | l]
  constexpr int LS = OW - 4;                              // o[r][LS] = row g sum, o[r][LS + 2] = row g + 8
  const int NQ = S / T, NK = S / T, NG = (N + RT - 1) / RT;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  // shared layout: bias ring [NB][2 key halves] | Q [RT] | K | V rings [CW][NKV] | the ones block | barriers
  const uint32_t sB = sa(smb), sQ = sB + NB * BSB, sKV = sQ + RT * QTB, sOn = sKV + CW * NKV * STGB, bar0 = sOn + KVB;
  const uint32_t qf = bar0, qe = bar0 + 8;                                    // the task's Q tiles landed / count 4 CW: Q fragments held
  auto kvf = [&](int s) { return bar0 + 16 + 8 * s; };                        // [CW NKV] (stage s = c NKV + i)
  auto kve = [&](int s) { return bar0 + 16 + 8 * (CW * NKV + s); };           // count 4: the owner's MMAs retired
  auto bfu = [&](int s) { return bar0 + 16 + 8 * (2 * CW * NKV + s); };       // [NB]
  auto bem = [&](int s) { return bar0 + 16 + 8 * (2 * CW * NKV + NB + s); };  // count 4 CW: every consumer warp read its bias fragments
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < KVB / 4; i += THREADS) reinterpret_cast<uint32_t*>(smb + (sOn - sB))[i] = 0x3C003C00u;   // the ones block: fp16 pairs (1, 1)
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sB));
    bar_init(bars, 1); bar_init(bars + 1, 4 * CW);
    for (int k = 0; k < CW * NKV; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + CW * NKV + k, 4); }
    for (int k = 0; k < NB; ++k) { bar_init(bars + 2 + 2 * CW * NKV + k, 1); bar_init(bars + 2 + 2 * CW * NKV + NB + k, 4 * CW); }
    bar_init_fence();
  }
  fence_proxy_async();
  __syncthreads();
  // task order: query block, head in its group of hg, row group, head group, batch element
  auto decode = [&](int t, int& b, int& h, int& qb, int& g) {
    qb = t % NQ; int r = t / NQ;
    const int hl = r % hg; r /= hg; g = r % NG; r /= NG; h = (r % (H / hg)) * hg + hl; b = r / (H / hg);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };   // a padding row reads row N - 1
  volatile int* slot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 496);         // the next task, producer -> consumers
  volatile int* nkslot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 500);
  auto load_head = [&](const CUtensorMap* map, uint32_t dst, uint32_t bar, int h, int row) {
    if (DH == D) load_2d(map, dst, bar, h * D, row);
    else asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                      :: "r"(dst), "l"(map), "r"(bar), "r"(0), "r"(h), "r"(row) : "memory");
  };
  __shared__ int kts[W64_KM_MAXB];
  if (wg == 0) {
    reg_dealloc<(CW > 2 ? 24 : 40)>();
    if (tid == 0) prefetch_map(&qmap), prefetch_map(&kmap), prefetch_map(&vmap), prefetch_map(&bmap);
    if (KM != nullptr) {   // 1 + the last attended key of each batch element (S % 64 == 0: a 64-key group of 4 chunks is one element's)
      const int nb = ntasks / (H * NG * NQ), chunks = nb * S / 16;
      for (int b = tid; b < nb; b += 128) kts[b] = 0;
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
      int lt = 0, bs = 0, bph = 0;
      int st[CW], ph[CW];
#pragma unroll
      for (int c = 0; c < CW; ++c) st[c] = 0, ph[c] = 0;
      for (int t = blockIdx.x; t < ntasks; t = SCHED ? (int)gridDim.x + atomicAdd(SCHED, 1) : t + (int)gridDim.x, ++lt) {
        int b, h, qb, g; decode(t, b, h, qb, g);
        const int nk = KM != nullptr ? min(NK, max(1, (kts[b] + T - 1) / T))
                     : KT != nullptr ? min(NK, max(1, __ldg(KT + b))) : NK;          // the dead trailing key tiles are not streamed
        wait(qe, (lt & 1) ^ 1);
        if (SCHED) *slot = t;
        *nkslot = nk;
        expect_tx(qf, RT * QTB);
#pragma unroll
        for (int r = 0; r < RT; ++r) load_head(&qmap, sQ + r * QTB, qf, h, row0(b, g * RT + r) + qb * T);
        // the key tiles in the consumers' order: the odd 64-key tile (the last one) first, then the 128-key main tiles from key 0
        const int nm = nk >> 1;
        for (int j = 0; j < nm + (nk & 1); ++j) {
          const bool tail = (nk & 1) && j == 0;
          const int key0 = tail ? (nk - 1) * T : (j - (nk & 1)) * TW;
          wait(bem(bs), bph ^ 1);
          expect_tx(bfu(bs), tail ? BTB : BSB);
          for (int hh = 0; hh < (tail ? 1 : 2); ++hh) {
            if (BTR) load_2d(&bmap, sB + bs * BSB + hh * BTB, bfu(bs), qb * T, (b * H + h) * S + key0 + hh * T);
            else load_2d(&bmap, sB + bs * BSB + hh * BTB, bfu(bs), key0 + hh * T, (b * H + h) * S + qb * T);
          }
          if (++bs == NB) { bs = 0; bph ^= 1; }
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            const int c = r / R, s = c * NKV + st[c];
            wait(kve(s), ph[c] ^ 1);
            expect_tx(kvf(s), N24 ? 2 * KVB / 2 : 2 * KVB);
            const int rw = row0(b, g * RT + r) + key0;
            load_head(&kmap, sKV + s * STGB, kvf(s), h, rw);
            load_head(&vmap, sKV + s * STGB + KVB, kvf(s), h, rw);
            if (++st[c] == NKV) { st[c] = 0; ph[c] ^= 1; }
          }
        }
      }
      if (SCHED) {                                   // the end: once the consumers took the last task's Q, a task-free phase of qf
        wait(qe, (lt & 1) ^ 1);
        *slot = -1;
        arrive(qf);
      }
    }
    return;
  }

  if constexpr (CW > 2) reg_alloc<W64_REGS3>(); else reg_alloc<232>();
  const int c = wg - 1, Tl = tid - 128 * wg, wi = Tl >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int qrow = 16 * wi;                                          // this warp's first query row in the 64-query block
  const int lrow = qrow + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t qlane = sQ + c * R * QTB + lrow * D * 2, blane = sB + lrow * 128;
  const uint32_t tlane = sB + (8 * lcol8 + x7) * 128 + (((2 * wi + ((lane >> 3) & 1)) ^ x7) << 4);
  const uint32_t ring = sKV + c * NKV * STGB;
  const uint64_t kd0 = N24 ? gdesc(ring, 16, 256, SW32) : desc_k64(ring);
  // V: the ones block is shared by every stage, so the leading byte offset (V -> ones) is the stage's: a stage moves the start up, the offset down
  const uint64_t vd0 = N24 ? gdesc(ring + KVB, sOn - (ring + KVB), 256, SW32) : desc_mn64(ring + KVB, sOn - (ring + KVB));
  auto vdesc = [&](int stage, int kstep) -> uint64_t {
    const uint32_t off = stage * STGB, lo = (kstep * (N24 ? 512 : 1024) + off) >> 4, lb = off >> 4;
    return vd0 + (uint64_t)lo - ((uint64_t)lb << 16);
  };
  const uint32_t scl2 = hdup(scl);
  int gst = 0, gph = 0, bs = 0, bph = 0, xst = 0, bad = 0;           // cursors: next QK^T stage, bias stage, the stage in PV
  uint32_t qa[R][2][4];
  float o[R][OW], m[R][2];
  uint32_t scM[R][32];                                               // per row: scores of 128 keys (fp16 pairs), then probabilities
  uint32_t scT[R][16];                                               // the 64-key tail tile's
  auto scr = [&](auto W, int r) -> auto& { if constexpr (decltype(W)::value == 128) return scM[r]; else return scT[r]; };
  auto G = [&](auto W, int r) {
    constexpr int WK = decltype(W)::value;
    auto& sc = scr(W, r);
    if (r == 0) wait(bfu(bs), bph);
    const uint32_t btile = blane + bs * BSB, ttile = tlane + bs * BSB;
#pragma unroll
    for (int i2 = 0; i2 < WK / 16; ++i2) {
      uint32_t r4[4];
      if (BTR) ldsm_x4_t(ttile + (i2 >> 2) * BTB + (i2 & 3) * 16 * 128, r4);
      else ldsm_x4(btile + (i2 >> 2) * BTB + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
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
    wait(kvf(c * NKV + gst), gph);
    wg_fence();
    if constexpr (WK == 128) {
      mma_qk128(sc, qa[r][0], desc_off(kd0, gst * STGB));
      if (DH == D) mma_qk128(sc, qa[r][1], desc_off(kd0, gst * STGB + 32));
    } else {
      mma_qk(sc, qa[r][0], desc_off(kd0, gst * STGB));
      if (DH == D) mma_qk(sc, qa[r][1], desc_off(kd0, gst * STGB + 32));
    }
    wg_commit();
    if (++gst == NKV) { gst = 0; gph ^= 1; }
  };
  auto PV = [&](auto W, int r) {
    constexpr int WK = decltype(W)::value;
    auto& sc = scr(W, r);
#pragma unroll
    for (int kk = 0; kk < WK / 16; ++kk) {
      const uint32_t a[4] = {sc[4 * kk], sc[4 * kk + 1], sc[4 * kk + 2], sc[4 * kk + 3]};
#if W64_EXP == 3
      if constexpr (N24) mma_pv24(o[r], a, desc_off(vd0, xst * STGB + kk * 512));
      else mma_pv40(o[r], a, desc_off(vd0, xst * STGB + kk * 1024));
#else
      if constexpr (N24) mma_pv24(o[r], a, vdesc(xst, kk));
      else mma_pv40(o[r], a, vdesc(xst, kk));
#endif
    }
    wg_commit();
  };
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) arrive(kve(c * NKV + xst));
    if (++xst == NKV) xst = 0;
  };
  // row r's scores -> probabilities in place: the offset is raised (o and l rescaled) when a lane of the warp sees a logit past it + TAU
  auto X = [&](auto W, int r) {
    constexpr int WK = decltype(W)::value;
    constexpr int NR = WK / 4;                                       // registers of the row's scores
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
    float f0 = 1.f, f1 = 1.f;   // the factors the row's o and l are rescaled by (1: the offset stays)
    if (__any_sync(0xffffffffu, !(m[r][0] > -INFINITY) | !(m[r][1] > -INFINITY) | (p0 > m[r][0] + W64_TAU) | (p1 > m[r][1] + W64_TAU))) {
      float m0 = fmaxf(hlo(t0), hhi(t0)), m1 = fmaxf(hlo(t1), hhi(t1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
      m0 *= scl; m1 *= scl;
      const bool u0 = m0 > m[r][0] + W64_TAU, u1 = m1 > m[r][1] + W64_TAU;
      if (__any_sync(0xffffffffu, u0 | u1)) {
        const float n0 = u0 ? hround(m0) : m[r][0], n1 = u1 ? hround(m1) : m[r][1];
        f0 = u0 ? ex2f(m[r][0] - n0) : 1.f; f1 = u1 ? ex2f(m[r][1] - n1) : 1.f;
        m[r][0] = n0; m[r][1] = n1;
      }
    }
    // the rescale of [O | l] outside the divergent branch: ptxas serialises every wgmma (C7520) when the accumulator registers are written inside it in the straight-line tail
    if constexpr (WK == 64) {
#pragma unroll
      for (int i = 0; i < OW / 4; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
    } else {
      if (__any_sync(0xffffffffu, f0 != 1.f | f1 != 1.f))
#pragma unroll
        for (int i = 0; i < OW / 4; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
    }
    const uint32_t nm0 = hdup(m[r][0] > -INFINITY ? -m[r][0] : 0.f), nm1 = hdup(m[r][1] > -INFINITY ? -m[r][1] : 0.f);
#pragma unroll
    for (int i = 0; i < NR / 2; ++i) {
      sc[2 * i] = hexp(hfma2(sc[2 * i], scl2, nm0), i);
      sc[2 * i + 1] = hexp(hfma2(sc[2 * i + 1], scl2, nm1), i);
    }
  };
  // one pipelined sub-step (row r, key width W): QK^T of row r and the PV of the previous sub-step (row 1 - r, width WP) issued, the
  // exponentials of row r run while that PV executes
  auto step = [&](auto W, auto WP, int r) {
    G(W, r);
    PV(WP, 1 - r);
    wg_wait<1>();
    fence_regs(scr(W, r));
    X(W, r);
    wg_wait<0>();
    fence_regs(o[0]); fence_regs(o[1]);
    release();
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
    int b, h, qb, g; decode(t, b, h, qb, g);
    const int nk = *nkslot, nm = nk >> 1;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qlane + r * QTB + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[r][ks]);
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
    const int rbase = g * RT + c * R;                               // this warpgroup's first row
    uint4 gpre[R][2];
    auto gate_pre = [&]() {
      if (GATE != nullptr) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
          for (int half = 0; half < 2; ++half)
            gpre[r][half] = 8 * t4 < DH ? __ldg(reinterpret_cast<const uint4*>(GATE + ((size_t)row0(b, rbase + r) + qb * T + qrow + g8 + 8 * half) * ldg + h * DH + 8 * t4))
                                        : make_uint4(0, 0, 0, 0);
      }
    };
    // `cnt` tiles of width W, the last one peeled: the same pipeline for the 64-key tail tile (cnt 1) and the 128-key main tiles
    auto run = [&](auto W, int cnt, bool gate) {
      G(W, 0);
      wg_wait<0>();
      fence_regs(scr(W, 0));
      X(W, 0);
      for (int j = 0; j + 1 < cnt; ++j) { step(W, W, 1); step(W, W, 0); }
      if (gate && W64_V != 1) gate_pre();
      step(W, W, 1);
      if (W64_V != 3) wg_fence();
      PV(W, 1);
      wg_wait<0>();
      fence_regs(o[0]); fence_regs(o[1]);
      release();
    };
#if W64_EXP == 1 || W64_EXP == 3
    run(W64{}, 1, true);
#elif W64_EXP == 4
    for (int it = 0; it < (nk & 1); ++it) run(W64{}, 1, nm == 0);
    if (nm > 0) run(W128{}, nm, true);
#elif W64_EXP == 5
    run(W64{}, nk, true);
#elif W64_EXP == 2
    if (nk & 1) run(W64{}, 1, nm == 0);
    if (nm > 0) run(W64{}, nm, true);
#else
    // (the tail's tile count is 1 in every call, written so that the compiler cannot see it: with the loop of `run` removed the straight-line pipeline of one
    // tile is serialised by ptxas (C7520), with its loop kept it is not)
    if (nk & 1) run(W64{}, 1 + (nk >> 20), nm == 0);
    if (nm > 0) run(W128{}, nm, true);
#endif
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int n = rbase + r;
      if (n >= N) continue;
      const float l0 = o[r][LS], l1 = o[r][LS + 2];
      const int q0 = qb * T + qrow + g8;
      bad |= !(l0 > 0.f) || !(l0 < 3.0e38f) || !(l1 > 0.f) || !(l1 < 3.0e38f);
      const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;   // a fully masked row: 0, not NaN
      if (LSE != nullptr && t4 == 0) {
        float* lp = LSE + ((size_t)(b * N + n) * H + h) * S + q0;
        lp[0] = (m[r][0] > -INFINITY ? m[r][0] : 0.f) + __log2f(l0);
        lp[8] = (m[r][1] > -INFINITY ? m[r][1] : 0.f) + __log2f(l1);
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float inv = half ? inv1 : inv0;
        uint32_t in[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) in[i] = 4 * i < LS ? pack2(o[r][4 * i + 2 * half] * inv, o[r][4 * i + 2 * half + 1] * inv) : 0u;
        const uint4 ow = quad_transpose(in, lane);
        const size_t orow = (size_t)row0(b, n) + q0 + 8 * half;
        if (OUT != nullptr && 8 * t4 < DH) *reinterpret_cast<uint4*>(OUT + orow * (H * DH) + h * DH + 8 * t4) = ow;
        if (GATE != nullptr && 8 * t4 < DH) {
          const uint4 gv = gpre[r][half];
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w}, outw[4] = {ow.x, ow.y, ow.z, ow.w};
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
  }
  if (bad) atomicAdd(FLAGS, 1);
}

namespace {
torch::Tensor& flags_for(const torch::Device& dev) {
  static torch::Tensor flags[16];
  auto& f = flags[dev.index()];
  if (!f.defined()) f = torch::zeros({2}, torch::TensorOptions().device(dev).dtype(torch::kInt32));
  return f;
}
}  // namespace

// The signature of triattn_fwd_h16 with sbias fp16 [B, H, S, S] (nothing padded), any S % 64 == 0; key_tiles counts 64-key tiles.
// cw: consumer warpgroups per CTA (2 or 3).
std::vector<torch::Tensor> triattn_fwd_w64(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale, bool want_lse,
                                           c10::optional<torch::Tensor> gate, bool want_out, c10::optional<torch::Tensor> key_tiles,
                                           c10::optional<torch::Tensor> key_mask, bool bias_transposed, int cw) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && (q.size(4) == D || q.size(4) == 16), "q [B, N, S, H, 32 | 16]");
  const long dh = q.size(4);
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % T == 0 && S > 0, "S % 64 == 0");
  TORCH_CHECK(cw == 2, "cw 2");
  const long ld = q.stride(2);
  for (const auto* t : {&q, &k, &v}) {
    TORCH_CHECK(t->scalar_type() == torch::kHalf && t->sizes() == q.sizes() && t->stride(4) == 1 && t->stride(3) == dh &&
                t->stride(2) == ld && t->stride(1) == S * ld && t->stride(0) == N * S * ld && ld % 8 == 0 && ld >= H * dh,
                "q / k / v: [B, N, S, H, 32 | 16] fp16 rows at one common stride");
  }
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kHalf && sbias.is_contiguous() && sbias.numel() == B * H * S * S,
              "sbias: fp16 [B, H, S, S] contiguous (bias / scale)");
  const uint64_t rows = (uint64_t)(B * N * S);
  auto m2 = [&](const torch::Tensor& t, const char* what, uint32_t brows = 64) {
    if (dh != D)
      return make_map<3>(t.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {32, 1, brows}, CU_TENSOR_MAP_SWIZZLE_64B,
                         what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
    return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), rows}, {(uint64_t)ld}, {32, brows}, CU_TENSOR_MAP_SWIZZLE_64B, what,
                       CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  auto m16 = [&](const torch::Tensor& t, const char* what) {   // the 16 channels of a compact head, 32-byte swizzle
    return make_map<3>(t.data_ptr(), {(uint64_t)dh, (uint64_t)H, rows}, {(uint64_t)dh, (uint64_t)ld}, {16, 1, 128}, CU_TENSOR_MAP_SWIZZLE_32B, what,
                       CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  CUtensorMap qm = m2(q, "q"), km = dh != D ? m16(k, "k") : m2(k, "k", 128), vm = dh != D ? m16(v, "v") : m2(v, "v", 128);
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B,
                               "sbias", CU_TENSOR_MAP_DATA_TYPE_FLOAT16);
  TORCH_CHECK(!key_tiles.has_value() || (key_tiles->is_cuda() && key_tiles->scalar_type() == torch::kInt32 && key_tiles->is_contiguous() &&
              key_tiles->numel() == B), "key_tiles: int32 [B] contiguous (64-key tiles)");
  const int* kt = key_tiles.has_value() ? key_tiles->data_ptr<int>() : nullptr;
  TORCH_CHECK(!key_mask.has_value() || (!key_tiles.has_value() && key_mask->is_cuda() && key_mask->scalar_type() == torch::kBool &&
              key_mask->is_contiguous() && key_mask->numel() == B * S && B <= W64_KM_MAXB && reinterpret_cast<uintptr_t>(key_mask->data_ptr()) % 16 == 0),
              "key_mask: bool [B, S] contiguous, 16-byte aligned, B <= 64");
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
  const long rt = R * cw;
  const long ntasks = B * H * ((N + rt - 1) / rt) * (S / T);
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  const bool dyn = ntasks >= 4L * grid;
  auto sched = torch::zeros({dyn ? 1 : 0}, q.options().dtype(torch::kInt32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int hg = (int)H;
  if (S >= W64_ORDER1_MINS) hg = 1;
  else while (hg > 1 && (H % hg != 0 || (double)hg * S * S * 2 > (double)(W64_BIAS_L2))) --hg;
  auto run = [&](auto cwc, auto dhc, auto btc) {
    constexpr int CW = decltype(cwc)::value;
    constexpr int DH = decltype(dhc)::value;
    constexpr bool BT = decltype(btc)::value;
    constexpr int SMEM = smem_bytes<CW>();
    static_assert(SMEM <= 232448, "one CTA per SM");
    auto kernel = triattn_w64_sm90<CW, DH, BT>;
    static bool attr = false;
    if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); attr = true; }
    kernel<<<grid, 128 * (CW + 1), SMEM, stream>>>(
        (int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), hg, qm, km, vm, bm,
        store_out ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()) : nullptr, want_lse ? lse.data_ptr<float>() : nullptr,
        flags.data_ptr<int>(), has_gate ? reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr()) : nullptr,
        (int)(has_gate && gate->scalar_type() == torch::kHalf), has_gate ? reinterpret_cast<__nv_bfloat16*>(u.data_ptr<at::BFloat16>()) : nullptr,
        has_gate ? (long)gate->stride(2) : 0L, dyn ? sched.data_ptr<int>() : nullptr, kt, km_ptr);
  };
  auto run_dh = [&](auto cwc) {
    if (W64_ONE) { run(cwc, std::integral_constant<int, 32>{}, std::false_type{}); return; }
    if (dh == D) bias_transposed ? run(cwc, std::integral_constant<int, 32>{}, std::true_type{}) : run(cwc, std::integral_constant<int, 32>{}, std::false_type{});
    else bias_transposed ? run(cwc, std::integral_constant<int, 16>{}, std::true_type{}) : run(cwc, std::integral_constant<int, 16>{}, std::false_type{});
  };
  run_dh(std::integral_constant<int, 2>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse, flags, u};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_fwd_w64", &triattn_fwd_w64);
}
