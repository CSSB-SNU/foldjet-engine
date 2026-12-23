// triattn_d64_n64_sm90.cu -- triangle-attention core for heads of 64 channels at an ODD number (>= 3) of 64-query blocks (S = 192, 320, ..., 1984),
// inference, sm_90a, wgmma + TMA, fp16 operands.  Operands, result and arithmetic as triattn_d64_sm90.cu (the core of the 128-multiples):
//   u[b,n,s,h,:] = sigmoid(g (+ gb[h,:])) * softmax_k( scale q . k + bias[b,h,s,k] ) @ v
// Native 64-granular tiles: every tile is 64 queries x 64 keys of one pair row, every key step is 64 keys wide, one launch, no single-block task.
// A task is six tiles on one K | V stage per key step; each of the two consumer warpgroups owns three of them (slots 0 .. 2):
//  A (pair): the 64-query blocks 2p, 2p + 1 of three pair rows.  Warpgroup w owns block 2p + w of rows 3g .. 3g + 2; two bias tiles a key step.
//  C: the last three 64-query blocks of two pair rows.  Tile ti = 3w + r is (row 2g + (ti & 1), block NBQ - 3 + (ti >> 1)); three bias tiles a key step.
// Tasks are ordered by super-groups of six pair rows (two row groups of kind A, three of kind C), so both kinds read a row's K | V while it is in L2.
// Per warpgroup a three-slot software pipeline over the (key step, slot) sub-steps: the QK^T of sub-step s + 1 and the PV of sub-step s - 1 are in
// flight while the exponentials of s run on the CUDA cores.  The registers hold [O | l] of the three slots (108), their scores / probabilities (48)
// and their Q fragments (48); a task's Q tiles travel through one stage of the K | V ring.
// Both warpgroups wait for and release every barrier stage (task, bias, K | V): no stage's phase belongs to one of them alone.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <type_traits>
#include "sm90.cuh"
using namespace sm90;

#ifndef TN_TAU
#define TN_TAU 8.f        // a tile raises a row's offset only when its maximum exceeds it by more than this many log2 units
#endif
#ifndef TN_POLY
#define TN_POLY 8         // exponential pairs of every 16 on the FMA-pipe polynomial, the rest on the MUFU
#endif
#ifndef TN_BIAS_L2
#define TN_BIAS_L2 (20 << 20)
#endif
#ifndef TN_DYN
#define TN_DYN 1
#endif
#ifndef TN_NKV
#define TN_NKV 3
#endif
#ifndef TN_NB
#define TN_NB 2
#endif
namespace {
typedef __nv_bfloat16 bf16;
constexpr int D = 64, T = 64, RW = 3, NKV = TN_NKV, NB = TN_NB;
constexpr int QT = T * D, KVT = T * D;                     // a Q tile, a K or V tile [64][64] fp16, 128B swizzle (8 KiB)
constexpr int STG = 2 * RW * KVT;                          // a K | V stage (elements): K of the rows, then V of the rows (48 KiB)
constexpr int BT = T * T, BSTG = 3 * BT;                   // a bias tile, a bias stage of three tiles (24 KiB)
constexpr int ONES = 16 * 64;                              // the ones block: the PV's columns 64..71
constexpr int THREADS = 384;
static_assert(STG == 2 * RW * QT, "the Q tiles of a task take one stage");
constexpr int SMEM = 1024 + (NB * BSTG + NKV * STG + ONES) * 2 + 256;
static_assert(SMEM <= 232448, "one CTA per SM");
static_assert(8 * (2 * NKV + 2 * NB) + 8 * NKV <= 256, "barriers + task slot");
#define H16_U8(b) "+r"(d[b]), "+r"(d[b + 1]), "+r"(d[b + 2]), "+r"(d[b + 3]), "+r"(d[b + 4]), "+r"(d[b + 5]), "+r"(d[b + 6]), "+r"(d[b + 7])
// S += Q K^T over 64 keys and 16 channels, fp16 accumulator, A = Q from registers, B = K from shared memory (K-major)
__device__ __forceinline__ void mma_qk(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
               "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : H16_U8(0), H16_U8(8) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// [O | l] += P [V | 1]: m64n72k16, fp16 x fp16 -> fp32, A = P from registers, B = V (MN-major) with the ones block as columns 64..71
__device__ __forceinline__ void mma_pv(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
               "%15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
               "{%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
               : SM90_D32(0), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// a descriptor moved by `bytes` with its leading-byte offset shortened by as much: the block at start + LBO (the ones) stays put
__device__ __forceinline__ uint64_t desc_mv(uint64_t d, uint32_t bytes) {
  uint64_t r;
  const uint32_t u = bytes >> 4;
  asm("{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, %1;\nadd.u32 lo, lo, %2;\nmov.b64 %0, {lo, hi};\n}\n" : "=l"(r) : "l"(d), "r"(u - (u << 16)));
  return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hmin2(uint32_t a, uint32_t b) { uint32_t r; asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint32_t hex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
// 2^x on f16x2 pairs on the FMA / ALU pipes (triattn_h16_sm90.cu's hex2_poly): x clamped at -15 (2^-15 flushes to 0), j = round(x),
// 2^(x - j) by a degree-3 polynomial (~1.2e-4 relative), times 2^j through the exponent field
__device__ __forceinline__ uint32_t hex2_poly(uint32_t x) {
  uint32_t t, jf, f, p, s, r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(x), "r"(0x660F660Fu));
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(jf) : "r"(t), "r"(0xE60FE60Fu));
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(jf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(0x2B1B2B1Bu), "r"(f), "r"(0x33C433C4u));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x398C398Cu));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
  s = (t << 10) & 0x7C007C00u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(p), "r"(s));
  return r;
}
template <int NP> __device__ __forceinline__ uint32_t hexp(uint32_t a, int i) {   // NP of every 16 pairs on the polynomial
  if (NP > 0 && i % (16 / (NP > 0 ? NP : 1)) == (16 / (NP > 0 ? NP : 1)) - 1) return hex2_poly(a);
  return hex2(a);
}
__device__ __forceinline__ float hlo(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a & 0xffffu))); }
__device__ __forceinline__ float hhi(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a >> 16))); }
__device__ __forceinline__ uint32_t hdup(float x) { const unsigned short h = __half_as_ushort(__float2half_rn(x)); return (uint32_t)h | ((uint32_t)h << 16); }
__device__ __forceinline__ float hround(float x) { return __half2float(__float2half_rn(x)); }
}  // namespace

template <bool ORD1>      // ORD1: task order (task of the super-group, head in its group of hg, super-group, head group); else (task, head, super-group)
__global__ void __launch_bounds__(THREADS, 1) triattn_d64_n64_sm90(
    int N, int H, int S, int ntasks, float scl,          // scl = scale log2(e)
    int hg,
    const __grid_constant__ CUtensorMap qmap,            // proj [B N S][4 H 64] fp16, box (64, 64), 128B swizzle: Q, K and V tiles
    const __grid_constant__ CUtensorMap bmap,            // sbias [B H S][S] fp16, box (64, 64), 128B swizzle
    const __half* __restrict__ P, long ld,               // proj (the gate's columns), its row stride
    const float* __restrict__ GB,                        // gate bias fp32 [H 64], or nullptr
    bf16* __restrict__ U,                                // [B N S][H 64]
    const int* __restrict__ KT,                          // [B] live 64-key tiles per sample, or nullptr (S / 64)
    int* __restrict__ SCHED) {                           // zeroed task counter (dynamic schedule), or nullptr: static
  const int NBQ = S / T, NP2 = (NBQ - 3) / 2, PER = 2 * NP2 + 3, NSG = (N + 5) / 6, HD = H * D;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  // shared layout: bias ring [NB][3][BT] | K | V ring (a task's Q tiles travel through one stage) [NKV][K rows | V rows] | ones | barriers + task slot
  const uint32_t sB = sa(smb), sKV = sB + NB * BSTG * 2, sOnes = sKV + NKV * STG * 2, bar0 = sOnes + ONES * 2;
  auto kvf = [&](int s) { return bar0 + 8 * s; };
  auto kve = [&](int s) { return bar0 + 8 * (NKV + s); };                    // count 8: the stage's reads retired in every consumer warp
  auto bfu = [&](int s) { return bar0 + 8 * (2 * NKV + s); };
  auto bem = [&](int s) { return bar0 + 8 * (2 * NKV + NB + s); };           // count 8: every consumer warp read its bias fragments
  volatile int2* info = reinterpret_cast<volatile int2*>(smb + (bar0 - sB) + 8 * (2 * NKV + 2 * NB));   // [NKV]: (task, key tiles) of a Q stage
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < ONES / 2; i += THREADS) reinterpret_cast<uint32_t*>(smb + (sOnes - sB))[i] = 0x3C003C00u;   // fp16 pairs (1, 1)
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sB));
    for (int k = 0; k < NKV; ++k) { bar_init(bars + k, 1); bar_init(bars + NKV + k, 8); }
    for (int k = 0; k < NB; ++k) { bar_init(bars + 2 * NKV + k, 1); bar_init(bars + 2 * NKV + NB + k, 8); }
    bar_init_fence();
  }
  fence_proxy_async();                                      // the ones are read by the tensor core (async proxy)
  __syncthreads();
  struct Task { int b, h, qb0, rb0; bool c; };
  auto decode = [&](int t, Task& k) {
    const int i = t % PER; int r = t / PER, G;
    if (ORD1) { const int hl = r % hg; r /= hg; G = r % NSG; r /= NSG; k.h = (r % (H / hg)) * hg + hl; k.b = r / (H / hg); }
    else      { k.h = r % H; r /= H; G = r % NSG; k.b = r / NSG; }
    k.c = i >= 2 * NP2;
    if (k.c) { k.qb0 = NBQ - 3; k.rb0 = 2 * (3 * G + i - 2 * NP2); }
    else     { const int a = i >= NP2 ? 1 : 0; k.qb0 = 2 * (i - a * NP2); k.rb0 = 3 * (2 * G + a); }
    return k.rb0 < N;                                  // false: a task of pair rows past the last one
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&bmap);
      int st = 0, kph = 0, bs = 0, bph = 0;
      for (int t = blockIdx.x; t < ntasks; t = SCHED ? (int)gridDim.x + atomicAdd(SCHED, 1) : t + (int)gridDim.x) {
        Task k;
        if (!decode(t, k)) continue;
        const int b = k.b, h = k.h;
        const int nk = KT != nullptr ? min(NBQ, max(1, __ldg(KT + b))) : NBQ;
        wait(kve(st), kph ^ 1);
        info[st].x = t; info[st].y = nk;
        expect_tx(kvf(st), 2 * RW * QT * 2);
        for (int ti = 0; ti < 2 * RW; ++ti) {
          const int n = k.c ? k.rb0 + (ti & 1) : k.rb0 + ti % 3, qb = k.qb0 + (k.c ? ti >> 1 : ti / 3);
          load_2d(&qmap, sKV + (st * STG + ti * QT) * 2, kvf(st), h * D, row0(b, n) + qb * T);
        }
        if (++st == NKV) { st = 0; kph ^= 1; }
        const int nrows = k.c ? 2 : 3, nb = k.c ? 3 : 2;
        for (int j = 0; j < nk; ++j) {
          wait(bem(bs), bph ^ 1);
          expect_tx(bfu(bs), nb * BT * 2);
          for (int s = 0; s < nb; ++s) load_2d(&bmap, sB + (bs * BSTG + s * BT) * 2, bfu(bs), j * T, (b * H + h) * S + (k.qb0 + s) * T);
          if (++bs == NB) { bs = 0; bph ^= 1; }
          wait(kve(st), kph ^ 1);
          expect_tx(kvf(st), nrows * 2 * KVT * 2);
          for (int r = 0; r < nrows; ++r) {
            const int rw = row0(b, k.rb0 + r) + j * T;
            load_2d(&qmap, sKV + (st * STG + r * KVT) * 2, kvf(st), HD + h * D, rw);
            load_2d(&qmap, sKV + (st * STG + (RW + r) * KVT) * 2, kvf(st), 2 * HD + h * D, rw);
          }
          if (++st == NKV) { st = 0; kph ^= 1; }
        }
      }
      wait(kve(st), kph ^ 1);                          // the end: a task-free stage
      info[st].x = -1;
      arrive(kvf(st));
    }
    return;
  }

  reg_alloc<232>();
  const int w = __shfl_sync(0xffffffffu, wg, 0) - 1, T4 = tid - 128 * wg, wi = T4 >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t blane = sB + lrow * 128;
  const uint64_t kd0 = desc_k128(sKV);
  const uint64_t vd0 = gdesc(sKV + RW * KVT * 2, sOnes - (sKV + RW * KVT * 2), 1024, SW128);   // V of row 0, stage 0; its columns 64..71 the ones block
  const uint32_t scl2 = hdup(scl);
  int gst = 0, gph = 0, bs = 0, bph = 0, xst = 0, pst = 0;   // cursors: the stage of the next QK^T, the oldest unreleased stage, the stage of the next PV
  int krow[RW], btile[RW];                                   // per slot: the pair row of the stage and the bias tile it reads
  uint32_t qa[RW][4][4];
  float o[RW][36], m[RW][2];
  uint32_t sc[RW][16];
  auto G = [&](int r) {
    if (r == 0) wait(bfu(bs), bph);
    const uint32_t ba = blane + (bs * BSTG + btile[r] * BT) * 2;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(ba + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
#pragma unroll
      for (int e = 0; e < 4; ++e) sc[r][4 * i2 + e] = r4[e];
    }
    if (r == RW - 1) {
      fence_regs(sc[r]);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(bem(bs));
      if (++bs == NB) { bs = 0; bph ^= 1; }
    }
    if (r == 0) wait(kvf(gst), gph);
    wg_fence();
    const uint32_t ko = (gst * STG + krow[r] * KVT) * 2;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma_qk(sc[r], qa[r][ks], desc_off(kd0, ko + 32 * ks));
    wg_commit();
    if (r == RW - 1 && ++gst == NKV) { gst = 0; gph ^= 1; }
  };
  auto PV = [&](int r, bool fence) {
    if (fence) wg_fence();
    const uint32_t vo = (pst * STG + krow[r] * KVT) * 2;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a[4] = {sc[r][4 * kk], sc[r][4 * kk + 1], sc[r][4 * kk + 2], sc[r][4 * kk + 3]};
      mma_pv(o[r], a, desc_mv(vd0, vo + kk * 2048));
    }
    wg_commit();
    if (r == RW - 1 && ++pst == NKV) pst = 0;
  };
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) arrive(kve(xst));
    if (++xst == NKV) xst = 0;
  };
  auto X = [&](int r) {
    uint32_t t0[4], t1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { t0[i] = hmax2(sc[r][4 * i], sc[r][4 * i + 2]); t1[i] = hmax2(sc[r][4 * i + 1], sc[r][4 * i + 3]); }
#pragma unroll
    for (int n = 2; n >= 1; n >>= 1)
#pragma unroll
      for (int i = 0; i < n; ++i) { t0[i] = hmax2(t0[i], t0[i + n]); t1[i] = hmax2(t1[i], t1[i + n]); }
    const float p0 = fmaxf(hlo(t0[0]), hhi(t0[0])) * scl, p1 = fmaxf(hlo(t1[0]), hhi(t1[0])) * scl;
    if (__any_sync(0xffffffffu, !(m[r][0] > -INFINITY) | !(m[r][1] > -INFINITY) | (p0 > m[r][0] + TN_TAU) | (p1 > m[r][1] + TN_TAU))) {
      float m0 = fmaxf(hlo(t0[0]), hhi(t0[0])), m1 = fmaxf(hlo(t1[0]), hhi(t1[0]));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
      m0 *= scl; m1 *= scl;                         // -inf when the tile's keys are all masked
      const bool u0 = m0 > m[r][0] + TN_TAU, u1 = m1 > m[r][1] + TN_TAU;     // m = -inf until a finite logit was seen
      if (__any_sync(0xffffffffu, u0 | u1)) {
        const float n0 = u0 ? hround(m0) : m[r][0], n1 = u1 ? hround(m1) : m[r][1];
        const float f0 = u0 ? ex2f(m[r][0] - n0) : 1.f, f1 = u1 ? ex2f(m[r][1] - n1) : 1.f;     // 2^(-inf) = 0 scales an empty sum
#pragma unroll
        for (int i = 0; i < 9; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
        m[r][0] = n0; m[r][1] = n1;
      }
    }
    const uint32_t nm0 = hdup(m[r][0] > -INFINITY ? -m[r][0] : 0.f), nm1 = hdup(m[r][1] > -INFINITY ? -m[r][1] : 0.f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sc[r][2 * i] = hexp<TN_POLY>(hfma2(sc[r][2 * i], scl2, nm0), i);
      sc[r][2 * i + 1] = hexp<TN_POLY>(hfma2(sc[r][2 * i + 1], scl2, nm1), i);
    }
  };
  // one sub-step of slot r: the QK^T of the next slot and the PV of the previous one are issued, the exponentials of r run under them
  auto sub = [&](auto R_) {
    constexpr int r = decltype(R_)::value;
    constexpr int rn = (r + 1) % RW, rp = (r + RW - 1) % RW;
    G(rn);
    PV(rp, false);
    X(r);
    wg_wait<0>();
    fence_regs(sc[rn]);
    fence_regs(o[0]); fence_regs(o[1]); fence_regs(o[2]);
    if constexpr (rp == RW - 1) release();
  };
  for (;;) {
    wait(kvf(gst), gph);
    const int t = info[gst].x, nk = info[gst].y;
    if (t < 0) break;
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        ldsm_x4(sKV + lrow * 128 + (gst * STG + (w * RW + r) * QT) * 2 + (((2 * ks + lcol8) ^ x7) << 4), qa[r][ks]);
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) fence_regs(qa[r][ks]);
    fence_proxy_async();
    release();
    gst = xst; pst = xst;
    if (gst == 0) gph ^= 1;
    Task k; decode(t, k);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int ti = w * RW + r;
      krow[r] = k.c ? ti & 1 : r;
      btile[r] = k.c ? ti >> 1 : w;
#pragma unroll
      for (int i = 0; i < 36; ++i) o[r][i] = 0.f;
      m[r][0] = m[r][1] = -INFINITY;
    }
    G(0);                                          // the task's first sub-step: no previous PV
    wg_wait<0>();
    fence_regs(sc[0]);
    G(1);
    X(0);
    wg_wait<0>();
    fence_regs(sc[1]);
    sub(std::integral_constant<int, 1>{});
    for (int j = 1; j < nk; ++j) {
      sub(std::integral_constant<int, 2>{});
      sub(std::integral_constant<int, 0>{});
      sub(std::integral_constant<int, 1>{});
    }
    {   // the gate rows of the epilogue into L1 under the last sub-step
      const int HDo = HD;
      if (lane < 16) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int ti = w * RW + r, n = k.c ? k.rb0 + (ti & 1) : k.rb0 + r, qb = k.qb0 + (k.c ? ti >> 1 : w);
          asm volatile("prefetch.global.L1 [%0];\n" :: "l"(P + (long)(row0(k.b, n) + qb * T + 16 * wi + lane) * ld + 3 * HDo + k.h * D));
        }
      }
    }
    PV(1, true);
    X(2);
    wg_wait<0>();
    fence_regs(o[0]); fence_regs(o[1]); fence_regs(o[2]);
    PV(2, true);
    wg_wait<0>();
    fence_regs(o[0]); fence_regs(o[1]); fence_regs(o[2]);
    release();
    // ---- epilogue: u = sigmoid(g (+ gb)) O / l in fp32, bf16; a quad transposes its words so each lane stores 16 contiguous bytes
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int ti = w * RW + r, n = k.c ? k.rb0 + (ti & 1) : k.rb0 + r, qb = k.qb0 + (k.c ? ti >> 1 : w);
      if (n >= N) continue;                      // a padding row: computed on row N - 1, not stored
      const int h = k.h;
      const float l0 = o[r][32], l1 = o[r][34];  // accumulator columns 64..71 = P 1: the row sums
      const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float inv = half ? inv1 : inv0;
        const long row = (long)row0(k.b, n) + qb * T + 16 * wi + g8 + 8 * half;
        const __half* gp = P + row * ld + 3 * HD + h * D;
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          uint32_t in[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int blk = 4 * grp + i, col = 8 * blk + 2 * t4;
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(gp + col);
            float ga = hlo(gw), gb = hhi(gw);
            if (GB != nullptr) { ga += GB[h * D + col]; gb += GB[h * D + col + 1]; }
            in[i] = pack2(o[r][4 * blk + 2 * half] * inv / (1.f + __expf(-ga)), o[r][4 * blk + 2 * half + 1] * inv / (1.f + __expf(-gb)));
          }
          *reinterpret_cast<uint4*>(U + row * HD + h * D + 32 * grp + 8 * t4) = quad_transpose(in, lane);
        }
      }
    }
  }
}

// proj [B S S, 4 H 64] fp16 contiguous (q | k | v | g), sbias [B, H, S, S] fp16 contiguous (= bias / scale, masked keys -inf), S / 64 odd and
// >= 3; gate_bias fp32 [H 64] or empty; key_tiles int32 [B] (64-key tiles, h100_sm90.key_tiles(mask, S, 64)) or None -> u [B S S, H 64] bf16
at::Tensor triattn_d64_forward(at::Tensor proj, at::Tensor sbias, at::Tensor gate_bias, int64_t H, double scale,
                               std::optional<at::Tensor> key_tiles) {
  TORCH_CHECK(proj.is_cuda() && proj.scalar_type() == at::kHalf && proj.is_contiguous() && proj.dim() == 2 && proj.size(1) == 4 * H * D,
              "proj: contiguous fp16 [B S S, 4 H 64]");
  TORCH_CHECK(sbias.scalar_type() == at::kHalf && sbias.is_contiguous() && sbias.dim() == 4 && sbias.size(1) == H && sbias.size(2) == sbias.size(3),
              "sbias: contiguous fp16 [B, H, S, S]");
  const long B = sbias.size(0), S = sbias.size(2), N = S;
  TORCH_CHECK(S % T == 0 && (S / T) % 2 == 1 && S / T >= 3 && proj.size(0) == B * N * S, "S an odd multiple (>= 3) of 64, proj rows B S S");
  const int* kt = nullptr;
  if (key_tiles.has_value()) {
    TORCH_CHECK(key_tiles->scalar_type() == at::kInt && key_tiles->is_contiguous() && key_tiles->numel() == B && key_tiles->is_cuda(),
                "key_tiles: int32 [B] on the device");
    kt = key_tiles->data_ptr<int>();
  }
  const c10::cuda::OptionalCUDAGuard guard(proj.device());
  const long ld = 4 * H * D;
  const uint64_t rows = (uint64_t)(B * N * S);
  TORCH_CHECK(rows < (1ull << 31) && (uint64_t)(B * H * S) < (1ull << 31), "row coordinates beyond int32");
  const auto f16 = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  CUtensorMap qm = make_map<2>(proj.data_ptr(), {(uint64_t)ld, rows}, {(uint64_t)ld}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "q | k | v", f16);
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias", f16);
  auto u = at::empty({proj.size(0), H * D}, proj.options().dtype(at::kBFloat16));
  static bool attr[16] = {};
  if (!attr[proj.device().index()]) {
    for (auto k : {triattn_d64_n64_sm90<false>, triattn_d64_n64_sm90<true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr[proj.device().index()] = true;
  }
  const long ntasks = B * H * ((N + 5) / 6) * (S / T);      // 2 NP2 + 3 = S / 64 tasks a super-group of six pair rows
  TORCH_CHECK(ntasks < (1L << 31), "too many tasks");
  const int grid = (int)std::min<long>(ntasks, num_sms(proj.device().index()));
  const bool dyn = TN_DYN && ntasks >= 16L * grid;
  auto sched = at::zeros({dyn ? 1 : 0}, proj.options().dtype(at::kInt));
  int hg = (int)H;
  while (hg > 1 && (H % hg != 0 || (double)hg * S * S * 2 > (double)(TN_BIAS_L2))) --hg;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto kernel = hg < H ? triattn_d64_n64_sm90<true> : triattn_d64_n64_sm90<false>;
  kernel<<<grid, THREADS, SMEM, stream>>>((int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), hg, qm, bm,
                                          reinterpret_cast<const __half*>(proj.data_ptr()), ld,
                                          gate_bias.numel() ? gate_bias.data_ptr<float>() : nullptr, reinterpret_cast<bf16*>(u.data_ptr()), kt,
                                          dyn ? sched.data_ptr<int>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return u;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_d64_forward", &triattn_d64_forward, "sm90 triangle-attention inference core for heads of 64 channels, native 64-granular tiles "
        "(odd numbers of 64-query blocks): proj [B S S, 4 H 64] fp16 (q | k | v | g), sbias = bias / scale [B, H, S, S] fp16 -> u [B S S, H 64] bf16",
        py::arg("proj"), py::arg("sbias"), py::arg("gate_bias"), py::arg("H"), py::arg("scale"), py::arg("key_tiles") = py::none());
  m.attr("KEY_TILE") = T;
}
