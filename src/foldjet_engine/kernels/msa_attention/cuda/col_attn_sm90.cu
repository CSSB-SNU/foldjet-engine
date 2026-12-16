// col_attn_sm90.cu -- AlphaFold 2's MSA COLUMN attention on H100 (sm_90a): its own kernel, written for the shape the module actually
// has, with NO bias term anywhere in it.
//
//   o[a, i, h, :] = softmax_k( scl q[a, i, h, :] . k[a, k, h, :] + kpen[a, k] ) @ v[a, k, h, :]        (base 2)
//
// a = an independent attention row (a RESIDUE column of the MSA: 215 of them at the design length), i / k = MSA rows (the queries and the
// keys are the same axis, L = the MSA depth), h = head.  ``kpen`` is AlphaFold 2's additive key mask, per row, in log2 units: 0 for a real
// key and -1e4 log2(e) for a padded one (never -inf -- see docs/h100/msa_attention.md, "AlphaFold 2's -1e9 and a row with no real key": a
// finite penalty cancels, so a row with no real key keeps the softmax of its raw logits, which is what AlphaFold 2 means).
//
// WHY A KERNEL OF ITS OWN.  The engine's sm_90a pair-bias core (kernels/augmented_attention/cuda) is a 288-thread CTA holding ~100 KB of
// shared memory at two CTAs an SM, built for the token DiT's L 768-2048 where one CTA streams 12-32 key blocks and its TMA pipeline runs in
// steady state.  A column attention hands it L = the MSA depth (2 to 8 key blocks) over hundreds of independent rows: a latency-bound
// shape, where that CTA spends its life in a prologue.  Measured, it loses to a portable Triton core there, which on an H100 is a rule
// violation.  This kernel is the other design point -- a 128-thread CTA, ~37 KB of shared memory, cp.async + ldmatrix + mma.sync m16n8k16,
// 16 queries a warp -- so that many light CTAs cover the machine.
//
// STRUCTURE (FlashAttention-2, the engine's own A100 attention family's structure with the bias machinery removed; the PTX helpers below
// are a copy of kernels/augmented_attention/cuda/sm80/sm80_common.cuh, which itself says every kernel family owns its own copy):
//
//   col_fwd    one CTA = (row a, head h, BQ-query tile); warp w owns queries [16w, 16w+16).  K | V stream through an NKV-stage cp.async
//              ring with the key tile's penalties; per key tile: S = Q K^T (mma), online softmax in base 2, O += P V (mma).  Writes O bf16
//              and the row log-sum-exp (base 2).
//   col_delta  delta[a, h, i] = sum_d o do, fp32 accumulation over bf16 operands (what the backward's dS needs).
//   col_dkv    one CTA = (row a, head h, BK-key tile); K and V live in registers as the A operands, the query tiles stream.  Per query
//              tile: S^T = K Q^T, P^T, dP^T = V dO^T, dS^T = P^T (dP^T - delta), dv += P^T dO, dk += dS^T Q.  A masked key's dk / dv are
//              exactly zero, so the penalty is applied once in the epilogue instead of inside the loop.
//   col_dq     one CTA = (row a, head h, BQ-query tile); the key tiles stream as in the forward.  Per key tile: S, P (from the forward's
//              log-sum-exp and the key penalties -- here they MUST be inside the loop, dq sums over the keys), dP = dO V^T, dS, dq += dS K.
//
// Operands are the module's own layout, taken as they are: q | k | v | o | dq | dk | dv are [A, L, H, D] bf16 contiguous (token-major
// [A L][H D], head h at columns [D h, D h + D)), lse | delta are [A, H, L] fp32, kpen is [A, L] fp32.  Nothing is reshaped, nothing is
// pre-scaled: ``scl`` = log2(e) / sqrt(D) is applied inside.
//
// The entry points check every layout they rely on.  They read raw pointers, so a transposed view would silently be read as its own
// transpose: that is a bug this family has already paid for once (the column attention's mask is a transposed view of the MSA mask).
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace msacol {

// ------------------------------------------------------------------------------------------------ PTX helpers
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// D = A B + D, A 16x16 bf16 (row), B 16x8 bf16 (col), D 16x8 fp32
DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
DEVI void stg32(void* p, uint32_t v) { asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
DEVI float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// ------------------------------------------------------------------------------------------------ wgmma (sm_90a warpgroup MMA)
// Why this path exists: Triton's kernel for this exact op was dumped (docs/h100/msa_attention.md, "What the competitor does") and it runs
// the SAME tile, the same 128 threads and the same cp.async data path as this file -- and issues `wgmma.mma_async` exclusively, no
// `mma.sync` at all, at 95 registers a thread and 20.5 KB of shared memory against this kernel's 121-123 and ~37 KB. The gain wgmma
// brings here is NOT throughput (neither kernel is anywhere near its tensor-core ceiling): it is that the B operand is read straight out
// of shared memory through a descriptor, so the registers `ldmatrix` needs to stage it, and the padded pitch it needs to avoid bank
// conflicts, both go away. That is the residency a `__launch_bounds__` hint could not buy (COL_OCC's sweep: the allocator simply spilled).
//
// A stays in REGISTERS, in exactly the fragment layout `ldmatrix.x4` already produces -- wgmma's A-from-registers layout for m64nNk16 is
// the m16n8k16 A fragment tiled over the warpgroup's four warps, which is this kernel's existing "warp owns 16 rows" mapping. So the Q
// staging, the online softmax and the epilogue are untouched; only the B side and the issue change.
struct Desc {
  uint64_t v;
};

// The descriptor layout is NOT guessed. It is read out of Triton's own compiled kernel for this op, which is in
// ~/.triton/cache/<hash>/_fwd_kernel.ptx on this machine; the decode is in docs/h100/msa_attention.md. What its PTX does:
//
//   bfe.u32 %r159, %r157, 4, 14          -> start address = (smem >> 4), 14 bits, in bits 0-13
//   or.b64  %rd33, %rd46, 0x8000002000000000
//            bit 63 set, bit 62 clear    -> swizzle field (bits 62-63) = 2 = 64-BYTE SWIZZLE
//            bit 37 set                  -> stride byte offset >> 4 = 32, i.e. SBO = 512 B = 8 rows x 64 B
//            bits 16-29 zero             -> leading byte offset = 0
//   add.s64 %rd35, %rd46, <same + 2>     -> the next k = 16 step just adds 2 to the start field, i.e. +32 bytes
//
// So the tile is [rows][32] bf16 with a pitch of exactly 64 BYTES -- no padding, unlike this file's ldmatrix Tile<HD> -- held in
// 64-byte-swizzled order, and a k-step walks the descriptor's base forward by 32 B.
DEVI Desc make_desc_sw64(uint32_t addr) {
  uint64_t d = (uint64_t)((addr >> 4) & 0x3FFFu);
  d |= ((uint64_t)(512u >> 4)) << 32;  // SBO = 512 B
  d |= (uint64_t)2 << 62;              // 64-byte swizzle
  return Desc{d};
}
// One k = 16 step is an increment of the START field, and how big depends on which axis the contraction runs along. Both values are read
// off Triton's PTX rather than reasoned about:
//   Q, K (contraction over CHANNELS, trans 0): the descriptors step by +2  -> 32 bytes, 16 bf16 along a row.
//     `add.s64 %rd35, %rd46, <base + 2>`
//   V    (contraction over KEYS,     trans_b 1): the descriptors step by +64 -> 1024 bytes, 16 rows x 64 B.
//     `%rd38 = base`, `%rd39 = base + 64`, `%rd40 = base + 128`, `%rd41 = base + 192`
DEVI Desc desc_add(Desc d, int units) { return Desc{d.v + (uint64_t)units}; }
[[maybe_unused]] constexpr int DESC_K_CHAN = 2;  // a k-step when the contraction is the channel axis
[[maybe_unused]] constexpr int DESC_K_ROW = 64;  // a k-step when the contraction is the row (key) axis, for a 64-byte pitch

// The 64-byte swizzle Triton writes with, decoded from the same PTX (%r2 is the thread id, 128 of them, 16 B a thread):
//
//   %r51 = tid << 4 ; %r52 = %r51 & 2032      -> linear byte offset inside a 2048 B block (32 rows x 64 B)
//   %r9  = tid & 24 ; %r53 = %r9 << 1         -> ((tid >> 3) & 3) * 16
//   %r10 = %r52 ^ %r53                        -> the granule index is XORed
//
// With tid = 4 r + g (row r, 16-byte granule g in [0, 4)), tid >> 3 = r >> 1, so the rule is simply:
//
//     physical granule = g ^ ((r >> 1) & 3)
//
// which is what makes the 8 rows of a core matrix land in 8 different bank groups without any padding.
template <int HD>
struct TileSw {
  static constexpr int HG = HD / 8;        // 16-byte granules a row
  static constexpr int PITCH = HD * 2;     // bytes: NO padding, the descriptor cannot express any
  static DEVI uint32_t off(uint32_t row, uint32_t g) { return row * PITCH + ((g ^ ((row >> 1) & 3)) * 16); }
};

DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
// Everything a warpgroup wrote to shared memory before its wgmma reads it needs this between the write and the fence.
DEVI void wg_fence_operand() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// D = A B + (SCALE_D ? D : 0), A from registers (4 x b16x2 a thread), B from a shared-memory descriptor, n = 32, k = 16.
// TRANS_B selects whether the descriptor's tile is read K-major or N-major. Both flags are template parameters, not runtime values: the
// instruction wants them as immediates, and making SCALE_D one removes the predicate register a runtime flag would need.
//
// Operand numbering, because getting it wrong here is silent: %0-%15 are the accumulators (in AND out), %16-%19 the A fragment,
// %20 the descriptor. imm-scale-a and imm-scale-b are literal 1; there is no imm-trans-a in the A-from-registers form.
template <int TRANS_B, int SCALE_D>
DEVI void wgmma_m64n32k16_rs(float (&d)[16], const uint32_t (&a)[4], Desc b) {
  asm volatile("{\n"
               ".reg .pred p;\n"
               "setp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
               "{%16,%17,%18,%19}, %20, p, 1, 1, %22;\n"
               "}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.v), "n"(SCALE_D), "n"(TRANS_B));
}

// D = A B + (SCALE_D ? D : 0) with BOTH operands from shared-memory descriptors, n = 64, k = 16 -> 32 accumulators a thread.
// This is the form Triton uses for S = Q K^T (its PTX: `..., %rd32, %rd33, 0, 1, 1, 0, 0`), with trans_a = trans_b = 0.
//
// Why both operands are k-contiguous with trans 0: wgmma's default wants A as M x K and B as N x K, both with K contiguous. For
// S = Q K^T the contraction is over channels, and Q is [query][chan] and K is [key][chan] -- both already channel-contiguous, so neither
// needs a transpose. For O += P V the contraction is over keys while V is [key][chan], i.e. N-contiguous, which is why that one takes
// trans_b = 1.
template <int SCALE_D>
DEVI void wgmma_m64n64k16_ss(float (&d)[32], Desc a, Desc b) {
  asm volatile("{\n"
               ".reg .pred p;\n"
               "setp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "%32, %33, p, 1, 1, 0, 0;\n"
               "}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                 "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a.v), "l"(b.v), "n"(SCALE_D));
}

// D = A B + (SCALE_D ? D : 0) with BOTH operands from descriptors, n = 32 -> 16 accumulators a thread. The n = 64 form above and this one
// differ only in the accumulator count; the operand numbering shifts with it, which is why they are written out rather than generated.
template <int SCALE_D>
DEVI void wgmma_m64n32k16_ss(float (&d)[16], Desc a, Desc b) {
  asm volatile("{\n"
               ".reg .pred p;\n"
               "setp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
               "%16, %17, p, 1, 1, 0, 0;\n"
               "}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(a.v), "l"(b.v), "n"(SCALE_D));
}

// How many CTAs a multiprocessor must be able to hold, as a hint to the register allocator. It is not a cap on residency, it is a floor
// on it: the compiler keeps registers low enough that this many of these CTAs fit. At 2 it may spend ~128 registers a thread, which
// leaves 8 warps an SM -- 12.5 % occupancy on kernels the roofline says are LATENCY bound (col_dq sits at 24 % of its memory roofline
// and 45 % of its compute roofline, so neither pipe is the constraint and what is missing is work in flight). Shared memory does not
// stand in the way: col_dq's 26 KB would let eight CTAs sit on an SM's 228 KB.
#ifndef COL_OCC
#define COL_OCC 2
#endif

// Which kernels issue their GEMMs with sm_90a's warpgroup MMA instead of per-warp mma.sync. A BITMASK, one bit a kernel, so that each
// port can be measured against the mma.sync build of the other two rather than all three at once:
//
//   bit 0 (1) = col_fwd    bit 1 (2) = col_dq    bit 2 (4) = col_dkv
//
// 0 by default: the mma.sync path is the one every measured cell was taken on, and it stays the fallback for any shape or card the wgmma
// path does not serve (it serves HD 32 with the 64 / 32-key tiles only -- the swizzle is written for a 64-byte row).
#ifndef COL_WGMMA
#define COL_WGMMA 0
#endif
#define COL_WG_FWD (COL_WGMMA & 1)
#define COL_WG_DQ (COL_WGMMA & 2)
#define COL_WG_DKV (COL_WGMMA & 4)

// [rows][HD] bf16 tile: HD / 8 granules of 16 B in a row of an ODD number of granules, so the 8 rows of an ldmatrix matrix fall into 8
// different bank groups with no swizzle.
template <int HD>
struct Tile {
  static constexpr int HG = HD / 8;
  static constexpr int PITCH = (HG % 2 ? HG : HG + 1) * 16;
  static DEVI uint32_t off(uint32_t row, uint32_t g) { return row * PITCH + g * 16; }
};

// ------------------------------------------------------------------------------------------------ forward
// grid (L / BQ, A, H), NW warps; smem: Q tile, then an NKV-stage ring of (K | V | the key tile's penalties)
template <int HD_, int BN_, int NW_, int NKV_>
struct FwdCfg {
  static constexpr int HD = HD_, BN = BN_, NW = NW_, NKV = NKV_;
  static constexpr int NTHR = 32 * NW, BQ = 16 * NW;
  static constexpr int NT = BN / 8, KB = BN / 16, KS = HD / 16, NO = HD / 8, HG = HD / 8;
  using T = Tile<HD>;
  static constexpr int Q_BYTES = BQ * T::PITCH;
  static constexpr int KV_BYTES = 2 * BN * T::PITCH;
  static constexpr int PEN_BYTES = BN * 4;
  static constexpr int STAGE = KV_BYTES + PEN_BYTES;
  static constexpr int SMEM = Q_BYTES + NKV * STAGE;
  static constexpr int NC = 2 * BN * HG;            // K | V chunks of 16 B
  static constexpr int KVN = (NC + NTHR - 1) / NTHR;
};

// ------------------------------------------------------------------------------------------------ forward, warpgroup MMA
// The same op, the same 64 x 64 tile and the same cp.async stream as col_fwd below, with the two GEMMs issued as wgmma. What changes:
//   * the tiles are TileSw (64-byte pitch, 64-byte swizzle) instead of Tile (80-byte padded pitch), because a descriptor cannot express
//     padding -- this is also 4 KB a stage less shared memory;
//   * S = Q K^T takes BOTH operands from shared memory, so the Q fragment registers that ldmatrix needed are gone;
//   * O += P V keeps A in registers, because P has just been computed there, and `pa` is ALREADY in wgmma's A-from-registers layout
//     (a[0] = (row, c..c+1), a[1] = (row+8, c..c+1), a[2] = (row, c+8..c+9), a[3] = (row+8, c+8..c+9)) -- the same packing the mma.sync
//     path builds, unchanged;
//   * the accumulator fragment of wgmma.m64nNk16 is the m16n8k16 D fragment tiled over the warpgroup's four warps, which is exactly this
//     kernel's existing "warp owns 16 rows, lane>>2 picks the row, lane&3 picks the column pair" mapping, so the online softmax and the
//     epilogue are reused verbatim.
template <int HD_, int BN_, int NKV_>
struct FwdWgCfg {
  static constexpr int HD = HD_, BN = BN_, NKV = NKV_;
  static constexpr int NW = 4, NTHR = 128, BQ = 64;  // one warpgroup, and wgmma's m is 64
  static constexpr int NT = BN / 8;                  // column groups of S
  static constexpr int KS = HD / 16;                 // k-steps of S (over channels)
  static constexpr int KV = BN / 16;                 // k-steps of O (over keys)
  static constexpr int NO = HD / 8;                  // column groups of O
  static constexpr int KB = BN / 16;
  using T = TileSw<HD>;
  static constexpr int HG = T::HG;
  static constexpr int Q_BYTES = BQ * T::PITCH;
  static constexpr int KV_BYTES = 2 * BN * T::PITCH;
  static constexpr int PEN_BYTES = BN * 4;
  // The stage is rounded to 1024 B so that every stage's K and V tile starts on the swizzle period. The descriptor has a base-offset
  // field for starts that do not, but Triton leaves it zero and so does this: it is cheaper to pad 768 bytes a stage than to get that
  // field wrong. Q_BYTES is already a multiple of 1024.
  static constexpr int STAGE = ((KV_BYTES + PEN_BYTES + 1023) / 1024) * 1024;
  //: + 1024 so the kernel can round the dynamic base up to the swizzle period and still have room for the whole ring.
  static constexpr int SMEM = Q_BYTES + NKV * STAGE + 1024;
  static constexpr int NC = 2 * BN * HG;
  static constexpr int KVN = (NC + NTHR - 1) / NTHR;
};

struct FwdParams {
  const __nv_bfloat16 *q, *k, *v;
  const float* kpen;      // [A][L] log2 units (0 / -MASK), or null
  __nv_bfloat16* o;
  float* lse;             // [A][H][L] base 2
  long long ld, ss;       // ld = H * D (row stride), ss = L (tokens between rows)
  int L, H;
  float scl;              // log2(e) / sqrt(D)
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_fwd(const FwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KB = G::KB, KS = G::KS, HG = G::HG, BN = G::BN, NKV = G::NKV;
  using T = typename G::T;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;

  // ---- the cp.async work of key tile j
  auto issue = [&](int j) {
    if (j < NJ) {
      const uint32_t st = sbase + G::Q_BYTES + (j % NKV) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::KVN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.v : p.k) + (rowtok + j * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * (G::KV_BYTES / 2) + T::off(token, g), src);
        }
      }
      if (p.kpen != nullptr && tid < BN / 4) cp_async16(st + G::KV_BYTES + tid * 16, p.kpen + (long long)a * p.L + j * BN + tid * 4);
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BQ * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + T::off(token, g), p.q + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue(j);

  float acc[NO][4], m[2], l[2];
#pragma unroll
  for (int i = 0; i < NO; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  m[0] = m[1] = -INFINITY;
  l[0] = l[1] = 0.f;

  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa[KS][4];
  bool qloaded = false;

  for (int j = 0; j < NJ; ++j) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue(j + NKV - 1);
    if (!qloaded) {  // Q landed with the first stage and stays in registers
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(qa[ks], sbase + T::off(qrow, 2 * ks + (lane >> 4)));
      qloaded = true;
    }
    const uint32_t kbase = sbase + G::Q_BYTES + (j % NKV) * G::STAGE, vbase = kbase + G::KV_BYTES / 2;
    // ---- S = Q K^T
    float sacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
        mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
      }
    // ---- scale into log2 units, add the key penalties, online softmax
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float p0 = 0.f, p1 = 0.f;
      if (p.kpen != nullptr) {
        const uint2 pu = lds64(kbase + G::KV_BYTES + (8 * nt + 2 * (lane & 3)) * 4);
        p0 = __uint_as_float(pu.x);
        p1 = __uint_as_float(pu.y);
      }
      sacc[nt][0] = fmaf(sacc[nt][0], p.scl, p0);
      sacc[nt][1] = fmaf(sacc[nt][1], p.scl, p1);
      sacc[nt][2] = fmaf(sacc[nt][2], p.scl, p0);
      sacc[nt][3] = fmaf(sacc[nt][3], p.scl, p1);
      mx[0] = fmaxf(mx[0], fmaxf(sacc[nt][0], sacc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sacc[nt][2], sacc[nt][3]));
    }
    float mu[2], alpha[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      mx[hh] = quad_max(mx[hh]);
      const float mnew = fmaxf(m[hh], mx[hh]);
      mu[hh] = mnew == -INFINITY ? 0.f : mnew;
      alpha[hh] = ex2f(m[hh] - mu[hh]);
      m[hh] = mnew;
    }
    uint32_t pa[KB][4];
    float rs[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const float q0 = ex2f(sacc[nt][0] - mu[0]), q1 = ex2f(sacc[nt][1] - mu[0]);
      const float q2 = ex2f(sacc[nt][2] - mu[1]), q3 = ex2f(sacc[nt][3] - mu[1]);
      rs[0] += q0 + q1;
      rs[1] += q2 + q3;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(q0, q1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(q2, q3);
    }
    l[0] = fmaf(l[0], alpha[0], rs[0]);
    l[1] = fmaf(l[1], alpha[1], rs[1]);
#pragma unroll
    for (int nt = 0; nt < NO; ++nt) {
      acc[nt][0] *= alpha[0];
      acc[nt][1] *= alpha[0];
      acc[nt][2] *= alpha[1];
      acc[nt][3] *= alpha[1];
    }
    // ---- O += P V
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t vb[4];
        ldsm_x4_t(vb, vbase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(acc[2 * np], pa[c], vb[0], vb[1]);
        mma16816(acc[2 * np + 1], pa[c], vb[2], vb[3]);
      }
  }
  // ---- epilogue
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const float lt = quad_sum(l[hh]);
    const float inv = lt > 0.f ? 1.f / lt : 1.f;
    const int query = qt * G::BQ + warp * 16 + (lane >> 2) + 8 * hh;
    const long long tok = rowtok + query;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt)
      stg32(p.o + tok * p.ld + h * HD + 8 * nt + 2 * (lane & 3), pack_bf16(acc[nt][2 * hh] * inv, acc[nt][2 * hh + 1] * inv));
    if ((lane & 3) == 0 && p.lse != nullptr)
      p.lse[((long long)a * p.H + h) * p.L + query] = lt > 0.f ? m[hh] + __log2f(lt) : -1e38f;
  }
}

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_fwd_wg(const FwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KS = G::KS, KV = G::KV, HG = G::HG, BN = G::BN, NKV = G::NKV, KB = G::KB;
  using T = typename G::T;
  static_assert(HD == 32, "the swizzle here is written for a 64-byte row, i.e. HD 32");
  static_assert(BN == 64, "S is issued as n = 64, so the key tile is 64");
  static_assert(G::NTHR == 128, "wgmma is a warpgroup instruction: one CTA is one warpgroup");
  // One `extern __shared__` array is shared by every kernel in the translation unit, so an __align__ here does not win: the other
  // kernels declare 16 and 16 is what all of them get (nvcc prints both declarations and takes the first). The swizzle needs the tile
  // base on a 1024-byte boundary, so it is rounded up HERE and SMEM carries 1024 bytes of slack for the rounding.
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int qt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;

  auto issue = [&](int j) {
    if (j < NJ) {
      const uint32_t st = sbase + G::Q_BYTES + (j % NKV) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::KVN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.v : p.k) + (rowtok + j * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * (G::KV_BYTES / 2) + T::off(token, g), src);
        }
      }
      if (p.kpen != nullptr && tid < BN / 4) cp_async16(st + G::KV_BYTES + tid * 16, p.kpen + (long long)a * p.L + j * BN + tid * 4);
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BQ * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + T::off(token, g), p.q + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue(j);

  float acc[NO][4], m[2], l[2];
#pragma unroll
  for (int i = 0; i < NO; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  m[0] = m[1] = -INFINITY;
  l[0] = l[1] = 0.f;

  const Desc dq0 = make_desc_sw64(sbase);  // Q stays put for the whole kernel

  for (int j = 0; j < NJ; ++j) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue(j + NKV - 1);
    const uint32_t kbase = sbase + G::Q_BYTES + (j % NKV) * G::STAGE, vbase = kbase + G::KV_BYTES / 2;

    // ---- S = Q K^T, both operands straight out of shared memory
    float sacc[NT][4];
    wg_fence_operand();  // the cp.async writes become visible to the async proxy wgmma reads through
    wg_fence();
    {
      const Desc dk0 = make_desc_sw64(kbase);
      float(&s32)[32] = reinterpret_cast<float(&)[32]>(sacc);
      wgmma_m64n64k16_ss<0>(s32, dq0, dk0);
#pragma unroll
      for (int ks = 1; ks < KS; ++ks)
        wgmma_m64n64k16_ss<1>(s32, desc_add(dq0, ks * DESC_K_CHAN), desc_add(dk0, ks * DESC_K_CHAN));
    }
    wg_commit();
    wg_wait<0>();

    // ---- the online softmax, the key penalties and the P packing: identical to the mma.sync path above
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float p0 = 0.f, p1 = 0.f;
      if (p.kpen != nullptr) {
        const uint2 pu = lds64(kbase + G::KV_BYTES + (8 * nt + 2 * (lane & 3)) * 4);
        p0 = __uint_as_float(pu.x);
        p1 = __uint_as_float(pu.y);
      }
      sacc[nt][0] = fmaf(sacc[nt][0], p.scl, p0);
      sacc[nt][1] = fmaf(sacc[nt][1], p.scl, p1);
      sacc[nt][2] = fmaf(sacc[nt][2], p.scl, p0);
      sacc[nt][3] = fmaf(sacc[nt][3], p.scl, p1);
      mx[0] = fmaxf(mx[0], fmaxf(sacc[nt][0], sacc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sacc[nt][2], sacc[nt][3]));
    }
    float mu[2], alpha[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      mx[hh] = quad_max(mx[hh]);
      const float mnew = fmaxf(m[hh], mx[hh]);
      mu[hh] = mnew == -INFINITY ? 0.f : mnew;
      alpha[hh] = ex2f(m[hh] - mu[hh]);
      m[hh] = mnew;
    }
    uint32_t pa[KB][4];
    float rs[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const float q0 = ex2f(sacc[nt][0] - mu[0]), q1 = ex2f(sacc[nt][1] - mu[0]);
      const float q2 = ex2f(sacc[nt][2] - mu[1]), q3 = ex2f(sacc[nt][3] - mu[1]);
      rs[0] += q0 + q1;
      rs[1] += q2 + q3;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(q0, q1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(q2, q3);
    }
    l[0] = fmaf(l[0], alpha[0], rs[0]);
    l[1] = fmaf(l[1], alpha[1], rs[1]);
#pragma unroll
    for (int nt = 0; nt < NO; ++nt) {
      acc[nt][0] *= alpha[0];
      acc[nt][1] *= alpha[0];
      acc[nt][2] *= alpha[1];
      acc[nt][3] *= alpha[1];
    }

    // ---- O += P V. A is P, already in registers and already in wgmma's A layout; V comes from the descriptor, transposed (the
    //      contraction is the key axis while V is [key][chan]), so the k-step walks whole rows.
    wg_fence();  // the accumulators were just scaled by alpha with ordinary instructions
    {
      const Desc dv0 = make_desc_sw64(vbase);
      float(&o16)[16] = reinterpret_cast<float(&)[16]>(acc);
#pragma unroll
      for (int c = 0; c < KV; ++c) wgmma_m64n32k16_rs<1, 1>(o16, pa[c], desc_add(dv0, c * DESC_K_ROW));
    }
    wg_commit();
    wg_wait<0>();
  }

  // ---- epilogue: identical to the mma.sync path
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const float lt = quad_sum(l[hh]);
    const float inv = lt > 0.f ? 1.f / lt : 1.f;
    const int query = qt * G::BQ + warp * 16 + (lane >> 2) + 8 * hh;
    const long long tok = rowtok + query;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt)
      stg32(p.o + tok * p.ld + h * HD + 8 * nt + 2 * (lane & 3), pack_bf16(acc[nt][2 * hh] * inv, acc[nt][2 * hh + 1] * inv));
    if ((lane & 3) == 0 && p.lse != nullptr)
      p.lse[((long long)a * p.H + h) * p.L + query] = lt > 0.f ? m[hh] + __log2f(lt) : -1e38f;
  }
}

// ------------------------------------------------------------------------------------------------ delta = rowsum(dO o)
// This is a pure streaming kernel -- it reads o and dO once and writes one float a row -- so it belongs AT the memory roofline, and the
// only thing that decides whether it gets there is how many bytes each thread has in flight. The shape of the operand decides the shape
// of the kernel: in [A, L, H, D] the channels of one (row, head, query) are contiguous and 2 D bytes long, while consecutive queries are
// a whole `ld` apart, so a coalesced access can only be built along D. D / 8 lanes, each with ONE 16-byte load, cover a row exactly;
// a warp then covers 32 / (D / 8) rows, and the dot product is reduced over the D / 8 lanes that share a row. That is 8 bf16 a thread an
// operand instead of one, which is what the first version got wrong (a 2-byte load a thread cannot keep the memory system busy: measured
// 134.6 us against a portable Triton kernel's 42.6 and a 39 us roofline at 113 MB and 3.0 TB/s).
template <int D_>
__global__ void __launch_bounds__(128) col_delta_vec(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ dov,
                                                     float* __restrict__ delta, int L, int H, long long ld, long long ss) {
  constexpr int LPR = D_ / 8;          // lanes a row: one 16-byte load each
  constexpr int RPW = 32 / LPR;        // rows a warp
  constexpr int RPB = 4 * RPW;         // rows a block (4 warps)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int a = blockIdx.y, h = blockIdx.z;
  const int query = blockIdx.x * RPB + warp * RPW + lane / LPR;
  if (query >= L) return;
  const int chunk = lane % LPR;
  const long long base = ((long long)a * ss + query) * ld + (long long)h * D_ + chunk * 8;
  const uint4 ov = *reinterpret_cast<const uint4*>(o + base);
  const uint4 dv = *reinterpret_cast<const uint4*>(dov + base);
  const __nv_bfloat16* ob = reinterpret_cast<const __nv_bfloat16*>(&ov);
  const __nv_bfloat16* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < 8; ++c) s += __bfloat162float(ob[c]) * __bfloat162float(db[c]);
  // the LPR lanes of one row are consecutive and LPR-aligned, so a shuffle down inside the group stays inside the row
#pragma unroll
  for (int off = LPR / 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if (chunk == 0) delta[((long long)a * H + h) * L + query] = s;
}

// The general fallback (any D <= 64, a head width of 48 included): one warp a query, a lane a channel.
__global__ void __launch_bounds__(128) col_delta(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ dov, float* __restrict__ delta, int L,
                                                 int H, int D, long long ld, long long ss) {
  const int lane = threadIdx.x & 31;
  const int a = blockIdx.y, h = blockIdx.z;
  const int query = (threadIdx.x >> 5) + (blockIdx.x << 2);
  if (query >= L) return;
  const long long tok = (long long)a * ss + query;
  const __nv_bfloat16* op = o + tok * ld + h * D;
  const __nv_bfloat16* dp = dov + tok * ld + h * D;
  float s = 0.f;
  for (int c = lane; c < D; c += 32) s += __bfloat162float(op[c]) * __bfloat162float(dp[c]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if (lane == 0) delta[((long long)a * H + h) * L + query] = s;
}

// ------------------------------------------------------------------------------------------------ backward, key side
template <int HD_, int BN_, int NW_, int NST_>
struct DkvCfg {
  static constexpr int HD = HD_, BN = BN_, NW = NW_, NST = NST_;
  static constexpr int NTHR = 32 * NW, BK = 16 * NW;
  static constexpr int NT = BN / 8, KB = BN / 16, KS = HD / 16, NO = HD / 8, HG = HD / 8;
  using T = Tile<HD>;
  static constexpr int KV_BYTES = BK * T::PITCH;
  static constexpr int QD_BYTES = BN * T::PITCH;
  static constexpr int ROWT_BYTES = 2 * BN * 4;
  static constexpr int STAGE = 2 * QD_BYTES + ROWT_BYTES;
  static constexpr int OFF_K = 0, OFF_V = KV_BYTES, OFF_STAGE = 2 * KV_BYTES;
  static constexpr int SMEM = OFF_STAGE + NST * STAGE;
  static constexpr int NC = 2 * BN * HG;
  static constexpr int QDN = (NC + NTHR - 1) / NTHR;
};

struct BwdParams {
  const __nv_bfloat16 *q, *k, *v, *dov;
  const float *lse, *delta, *kpen;
  __nv_bfloat16 *dq, *dk, *dv;
  long long ld, ss;
  int L, H;
  float scl;      // log2(e) / sqrt(D): q . k -> log2 units
  float sm_scale; // 1 / sqrt(D): the gradient's own scale
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_dkv(const BwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KB = G::KB, KS = G::KS, HG = G::HG, BN = G::BN, NST = G::NST;
  using T = typename G::T;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;
  const int g8 = lane >> 2, q4 = lane & 3;

  auto issue = [&](int s) {
    if (s < NJ) {
      const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::QDN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.dov : p.q) + (rowtok + s * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * G::QD_BYTES + T::off(token, g), src);
        }
      }
      if (tid < BN / 4) {
        const long long ri = ((long long)a * p.H + h) * p.L + s * BN + tid * 4;
        cp_async16(st + 2 * G::QD_BYTES + tid * 16, p.lse + ri);
        cp_async16(st + 2 * G::QD_BYTES + BN * 4 + tid * 16, p.delta + ri);
      }
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BK * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + G::OFF_K + T::off(token, g), p.k + (rowtok + kt * G::BK + token) * p.ld + h * HD + g * 8);
    cp_async16(sbase + G::OFF_V + T::off(token, g), p.v + (rowtok + kt * G::BK + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) issue(s);

  float dkacc[NO][4], dvacc[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }
  const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t kf[KS][4], vf[KS][4];
  cp_async_wait<NST - 2>();
  __syncthreads();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm_x4(kf[ks], sbase + G::OFF_K + T::off(krow, 2 * ks + (lane >> 4)));
    ldsm_x4(vf[ks], sbase + G::OFF_V + T::off(krow, 2 * ks + (lane >> 4)));
  }

  for (int s = 0; s < NJ; ++s) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    issue(s + NST - 1);
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    const uint32_t qbase = st, dobase = st + G::QD_BYTES, rowt = st + 2 * G::QD_BYTES;
    float sacc[NT][4], dpacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t qb[4], ob[4];
        ldsm_x4(qb, qbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        ldsm_x4(ob, dobase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], kf[ks], qb[0], qb[1]);
        mma16816(sacc[2 * pp + 1], kf[ks], qb[2], qb[3]);
        mma16816(dpacc[2 * pp], vf[ks], ob[0], ob[1]);
        mma16816(dpacc[2 * pp + 1], vf[ks], ob[2], ob[3]);
      }
    // P^T = 2^(scl k.q - lse[q]); the key penalty is NOT needed here (a masked key's dk / dv are zeroed in the epilogue)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint2 lu = lds64(rowt + (8 * nt + 2 * q4) * 4);
      const float l0 = __uint_as_float(lu.x), l1 = __uint_as_float(lu.y);
      sacc[nt][0] = ex2f(fmaf(sacc[nt][0], p.scl, -l0));
      sacc[nt][1] = ex2f(fmaf(sacc[nt][1], p.scl, -l1));
      sacc[nt][2] = ex2f(fmaf(sacc[nt][2], p.scl, -l0));
      sacc[nt][3] = ex2f(fmaf(sacc[nt][3], p.scl, -l1));
    }
    uint32_t pa[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t ob[4];
        ldsm_x4_t(ob, dobase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np], pa[c], ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa[c], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint2 du = lds64(rowt + BN * 4 + (8 * nt + 2 * q4) * 4);
      const float d0 = __uint_as_float(du.x), d1 = __uint_as_float(du.y);
      sacc[nt][0] *= dpacc[nt][0] - d0;
      sacc[nt][1] *= dpacc[nt][1] - d1;
      sacc[nt][2] *= dpacc[nt][2] - d0;
      sacc[nt][3] *= dpacc[nt][3] - d1;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t qb[4];
        ldsm_x4_t(qb, qbase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dkacc[2 * np], pa[c], qb[0], qb[1]);
        mma16816(dkacc[2 * np + 1], pa[c], qb[2], qb[3]);
      }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int key = kt * G::BK + warp * 16 + g8 + 8 * hh;
    const long long tok = rowtok + key;
    const bool ok = p.kpen == nullptr || __ldg(p.kpen + (long long)a * p.L + key) == 0.f;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt) {
      const float k0 = ok ? dkacc[nt][2 * hh] * p.sm_scale : 0.f, k1 = ok ? dkacc[nt][2 * hh + 1] * p.sm_scale : 0.f;
      const float v0 = ok ? dvacc[nt][2 * hh] : 0.f, v1 = ok ? dvacc[nt][2 * hh + 1] : 0.f;
      stg32(p.dk + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(k0, k1));
      stg32(p.dv + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(v0, v1));
    }
  }
}

// ------------------------------------------------------------------------------------------------ dK / dV, warpgroup MMA
// The same pass as col_dkv above with its FOUR GEMMs issued as wgmma, all of them m64n32k16 at HD 32 with a 32-query tile:
//
//   S^T  = K  Q^T    both from shared memory, contraction over CHANNELS -> trans 0, k-step +2
//   dP^T = V  dO^T   both from shared memory, contraction over CHANNELS -> trans 0, k-step +2
//   dV  += P^T dO    A = P^T  from registers, B = dO, contraction over QUERIES -> trans_b 1, k-step +64
//   dK  += dS^T Q    A = dS^T from registers, B = Q,  contraction over QUERIES -> trans_b 1, k-step +64
//
// This is the kernel the port should help most: the mma.sync version holds the K and V tiles as `kf[KS][4]` and `vf[KS][4]` for its whole
// life -- 16 registers that exist only because mma.sync cannot read A out of shared memory -- and it was already the kernel nearest its
// register ceiling (150 a thread at COL_OCC 2). With both tiles addressed by a descriptor those registers are simply gone.
//
// dV and dK are issued in ONE group off two register sets, which costs 8 registers for the second packing and saves a round trip: the
// mma.sync path has to finish dV before it may overwrite `pa` with dS, and here the two GEMMs are in flight together.
template <int HD_, int BN_, int NST_>
struct DkvWgCfg {
  static constexpr int HD = HD_, BN = BN_, NST = NST_;
  static constexpr int NW = 4, NTHR = 128, BK = 64;  // one warpgroup; wgmma's m is 64 keys
  static constexpr int NT = BN / 8;                  // column groups of S^T and dP^T (the columns are QUERIES here)
  static constexpr int KS = HD / 16;                 // k-steps over channels
  static constexpr int KQ = BN / 16;                 // k-steps over queries
  static constexpr int NO = HD / 8;                  // column groups of dK / dV
  static constexpr int KB = BN / 16;
  using T = TileSw<HD>;
  static constexpr int HG = T::HG;
  static constexpr int KV_BYTES = BK * T::PITCH;  // the K tile; the V tile is the same size
  static constexpr int QD_BYTES = BN * T::PITCH;
  static constexpr int ROWT_BYTES = 2 * BN * 4;  // lse | delta for the query tile
  static constexpr int OFF_K = 0, OFF_V = KV_BYTES, OFF_STAGE = 2 * KV_BYTES;
  static constexpr int STAGE = ((2 * QD_BYTES + ROWT_BYTES + 1023) / 1024) * 1024;
  static constexpr int SMEM = OFF_STAGE + NST * STAGE + 1024;  //: slack to round the dynamic base up
  static constexpr int NC = 2 * BN * HG;
  static constexpr int QDN = (NC + NTHR - 1) / NTHR;
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_dkv_wg(const BwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KS = G::KS, KQ = G::KQ, HG = G::HG, BN = G::BN, NST = G::NST, KB = G::KB;
  using T = typename G::T;
  static_assert(HD == 32, "the swizzle here is written for a 64-byte row, i.e. HD 32");
  static_assert(BN == 32, "S^T and dP^T are issued as n = 32, so the query tile is 32");
  static_assert(G::NTHR == 128 && G::BK == 64, "wgmma is a warpgroup instruction: one CTA is one warpgroup of 64 keys");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;
  const int g8 = lane >> 2, q4 = lane & 3;

  auto issue = [&](int s) {
    if (s < NJ) {
      const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::QDN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.dov : p.q) + (rowtok + s * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * G::QD_BYTES + T::off(token, g), src);
        }
      }
      if (tid < BN / 4) {
        const long long ri = ((long long)a * p.H + h) * p.L + s * BN + tid * 4;
        cp_async16(st + 2 * G::QD_BYTES + tid * 16, p.lse + ri);
        cp_async16(st + 2 * G::QD_BYTES + BN * 4 + tid * 16, p.delta + ri);
      }
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BK * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + G::OFF_K + T::off(token, g), p.k + (rowtok + kt * G::BK + token) * p.ld + h * HD + g * 8);
    cp_async16(sbase + G::OFF_V + T::off(token, g), p.v + (rowtok + kt * G::BK + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) issue(s);

  float dkacc[NO][4], dvacc[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }
  // The K and V tiles are the A operand of every GEMM and they never move -- in the mma.sync path they are 16 registers of ldmatrix
  // fragments, here two descriptors.
  const Desc dkd = make_desc_sw64(sbase + G::OFF_K), dvd = make_desc_sw64(sbase + G::OFF_V);

  for (int s = 0; s < NJ; ++s) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    issue(s + NST - 1);
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    const uint32_t qbase = st, dobase = st + G::QD_BYTES, rowt = st + 2 * G::QD_BYTES;
    const Desc dqd = make_desc_sw64(qbase), ddod = make_desc_sw64(dobase);

    float sacc[NT][4], dpacc[NT][4];
    wg_fence_operand();
    wg_fence();
    {
      float(&s16)[16] = reinterpret_cast<float(&)[16]>(sacc);
      float(&d16)[16] = reinterpret_cast<float(&)[16]>(dpacc);
      wgmma_m64n32k16_ss<0>(s16, dkd, dqd);
      wgmma_m64n32k16_ss<0>(d16, dvd, ddod);
#pragma unroll
      for (int ks = 1; ks < KS; ++ks) {
        wgmma_m64n32k16_ss<1>(s16, desc_add(dkd, ks * DESC_K_CHAN), desc_add(dqd, ks * DESC_K_CHAN));
        wgmma_m64n32k16_ss<1>(d16, desc_add(dvd, ks * DESC_K_CHAN), desc_add(ddod, ks * DESC_K_CHAN));
      }
    }
    wg_commit();
    wg_wait<0>();

    // P^T = 2^(scl k.q - lse[q]); the key penalty is NOT needed here (a masked key's dk / dv are zeroed in the epilogue)
    uint32_t pv[KB][4], pk[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint2 lu = lds64(rowt + (8 * nt + 2 * q4) * 4);
      const float l0 = __uint_as_float(lu.x), l1 = __uint_as_float(lu.y);
      sacc[nt][0] = ex2f(fmaf(sacc[nt][0], p.scl, -l0));
      sacc[nt][1] = ex2f(fmaf(sacc[nt][1], p.scl, -l1));
      sacc[nt][2] = ex2f(fmaf(sacc[nt][2], p.scl, -l0));
      sacc[nt][3] = ex2f(fmaf(sacc[nt][3], p.scl, -l1));
      pv[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pv[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint2 du = lds64(rowt + BN * 4 + (8 * nt + 2 * q4) * 4);
      const float d0 = __uint_as_float(du.x), d1 = __uint_as_float(du.y);
      pk[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0] * (dpacc[nt][0] - d0), sacc[nt][1] * (dpacc[nt][1] - d1));
      pk[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2] * (dpacc[nt][2] - d0), sacc[nt][3] * (dpacc[nt][3] - d1));
    }

    wg_fence();  // `pv` and `pk` were written by ordinary instructions and are about to be read as A operands
    {
      float(&v16)[16] = reinterpret_cast<float(&)[16]>(dvacc);
      float(&k16)[16] = reinterpret_cast<float(&)[16]>(dkacc);
#pragma unroll
      for (int c = 0; c < KQ; ++c) {
        wgmma_m64n32k16_rs<1, 1>(v16, pv[c], desc_add(ddod, c * DESC_K_ROW));
        wgmma_m64n32k16_rs<1, 1>(k16, pk[c], desc_add(dqd, c * DESC_K_ROW));
      }
    }
    wg_commit();
    wg_wait<0>();
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int key = kt * G::BK + warp * 16 + g8 + 8 * hh;
    const long long tok = rowtok + key;
    const bool ok = p.kpen == nullptr || __ldg(p.kpen + (long long)a * p.L + key) == 0.f;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt) {
      const float k0 = ok ? dkacc[nt][2 * hh] * p.sm_scale : 0.f, k1 = ok ? dkacc[nt][2 * hh + 1] * p.sm_scale : 0.f;
      const float v0 = ok ? dvacc[nt][2 * hh] : 0.f, v1 = ok ? dvacc[nt][2 * hh + 1] : 0.f;
      stg32(p.dk + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(k0, k1));
      stg32(p.dv + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(v0, v1));
    }
  }
}

// ------------------------------------------------------------------------------------------------ backward, query side
template <int HD_, int BN_, int NW_, int NKV_>
struct DqCfg {
  static constexpr int HD = HD_, BN = BN_, NW = NW_, NKV = NKV_;
  static constexpr int NTHR = 32 * NW, BQ = 16 * NW;
  static constexpr int NT = BN / 8, KB = BN / 16, KS = HD / 16, NO = HD / 8, HG = HD / 8;
  using T = Tile<HD>;
  static constexpr int Q_BYTES = BQ * T::PITCH;
  static constexpr int KV_BYTES = 2 * BN * T::PITCH;
  static constexpr int PEN_BYTES = BN * 4;
  static constexpr int STAGE = KV_BYTES + PEN_BYTES;
  static constexpr int OFF_Q = 0, OFF_DO = Q_BYTES, OFF_KV = 2 * Q_BYTES;
  static constexpr int SMEM = OFF_KV + NKV * STAGE;
  static constexpr int NC = 2 * BN * HG;
  static constexpr int KVN = (NC + NTHR - 1) / NTHR;
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_dq(const BwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KB = G::KB, KS = G::KS, HG = G::HG, BN = G::BN, NKV = G::NKV;
  using T = typename G::T;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;
  const int g8 = lane >> 2, q4 = lane & 3;

  auto issue = [&](int j) {
    if (j < NJ) {
      const uint32_t st = sbase + G::OFF_KV + (j % NKV) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::KVN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.v : p.k) + (rowtok + j * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * (G::KV_BYTES / 2) + T::off(token, g), src);
        }
      }
      if (p.kpen != nullptr && tid < BN / 4) cp_async16(st + G::KV_BYTES + tid * 16, p.kpen + (long long)a * p.L + j * BN + tid * 4);
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BQ * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + G::OFF_Q + T::off(token, g), p.q + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
    cp_async16(sbase + G::OFF_DO + T::off(token, g), p.dov + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue(j);

  float acc[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float lsev[2], dlt[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const long long ri = ((long long)a * p.H + h) * p.L + qt * G::BQ + warp * 16 + g8 + 8 * hh;
    lsev[hh] = __ldg(p.lse + ri);
    dlt[hh] = __ldg(p.delta + ri);
  }

  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa[KS][4], da[KS][4];
  bool loaded = false;

  for (int j = 0; j < NJ; ++j) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue(j + NKV - 1);
    if (!loaded) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        ldsm_x4(qa[ks], sbase + G::OFF_Q + T::off(qrow, 2 * ks + (lane >> 4)));
        ldsm_x4(da[ks], sbase + G::OFF_DO + T::off(qrow, 2 * ks + (lane >> 4)));
      }
      loaded = true;
    }
    const uint32_t kbase = sbase + G::OFF_KV + (j % NKV) * G::STAGE, vbase = kbase + G::KV_BYTES / 2;
    float sacc[NT][4], dpacc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < KB; ++pp)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t kb[4], vb[4];
        ldsm_x4(kb, kbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        ldsm_x4(vb, vbase + T::off(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
        mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
        mma16816(dpacc[2 * pp], da[ks], vb[0], vb[1]);
        mma16816(dpacc[2 * pp + 1], da[ks], vb[2], vb[3]);
      }
    uint32_t pa[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float p0 = 0.f, p1 = 0.f;
      if (p.kpen != nullptr) {
        const uint2 pu = lds64(kbase + G::KV_BYTES + (8 * nt + 2 * q4) * 4);
        p0 = __uint_as_float(pu.x);
        p1 = __uint_as_float(pu.y);
      }
      const float s0 = ex2f(fmaf(sacc[nt][0], p.scl, p0) - lsev[0]), s1 = ex2f(fmaf(sacc[nt][1], p.scl, p1) - lsev[0]);
      const float s2 = ex2f(fmaf(sacc[nt][2], p.scl, p0) - lsev[1]), s3 = ex2f(fmaf(sacc[nt][3], p.scl, p1) - lsev[1]);
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(s0 * (dpacc[nt][0] - dlt[0]), s1 * (dpacc[nt][1] - dlt[0]));
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(s2 * (dpacc[nt][2] - dlt[1]), s3 * (dpacc[nt][3] - dlt[1]));
    }
#pragma unroll
    for (int c = 0; c < KB; ++c)
#pragma unroll
      for (int np = 0; np < NO / 2; ++np) {
        uint32_t kb[4];
        ldsm_x4_t(kb, kbase + T::off(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(acc[2 * np], pa[c], kb[0], kb[1]);
        mma16816(acc[2 * np + 1], pa[c], kb[2], kb[3]);
      }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const long long tok = rowtok + qt * G::BQ + warp * 16 + g8 + 8 * hh;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt)
      stg32(p.dq + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(acc[nt][2 * hh] * p.sm_scale, acc[nt][2 * hh + 1] * p.sm_scale));
  }
}

// ------------------------------------------------------------------------------------------------ dQ, warpgroup MMA
// The same pass as col_dq above, with its THREE GEMMs issued as wgmma. All three are m64n32k16 at HD 32 with a 32-key tile, which is the
// shape the dQ tile sweep already picked (64 and 128 keys both lost; docs/h100/msa_attention.md), so n = 32 is not a restriction this port
// introduces:
//
//   S  = Q  K^T   both operands from shared memory, contraction over CHANNELS  -> trans 0, k-step +2
//   dP = dO V^T   both operands from shared memory, contraction over CHANNELS  -> trans 0, k-step +2
//   dQ += dS K    A = dS from REGISTERS (it was just computed there), B = K,   contraction over KEYS while K is [key][chan]
//                 -> trans_b 1, k-step +64 (a whole 16 rows of a 64-byte pitch)
//
// What the port removes is the ldmatrix staging of Q and dO -- in the mma.sync path those are `qa[KS][4]` and `da[KS][4]`, 16 registers
// held for the kernel's whole life, plus the two K / V `ldsm_x4` pairs every inner step. The accumulators, the online softmax inputs
// (lse, delta), the key penalties and the epilogue are untouched: wgmma's accumulator fragment for m64nNk16 IS the m16n8k16 D fragment
// tiled over the warpgroup's four warps, so "warp owns 16 rows, lane>>2 the row, lane&3 the column pair" still holds.
template <int HD_, int BN_, int NKV_>
struct DqWgCfg {
  static constexpr int HD = HD_, BN = BN_, NKV = NKV_;
  static constexpr int NW = 4, NTHR = 128, BQ = 64;  // one warpgroup; wgmma's m is 64
  static constexpr int NT = BN / 8;                  // column groups of S and dP
  static constexpr int KS = HD / 16;                 // k-steps over channels
  static constexpr int KV = BN / 16;                 // k-steps over keys
  static constexpr int NO = HD / 8;                  // column groups of dQ
  static constexpr int KB = BN / 16;
  using T = TileSw<HD>;
  static constexpr int HG = T::HG;
  static constexpr int Q_BYTES = BQ * T::PITCH;
  static constexpr int KV_BYTES = 2 * BN * T::PITCH;
  static constexpr int PEN_BYTES = BN * 4;
  static constexpr int OFF_Q = 0, OFF_DO = Q_BYTES, OFF_KV = 2 * Q_BYTES;
  // Every tile base has to sit on the swizzle period (8 rows x 64 B = 512 B). Q_BYTES is 4096 and the stage is rounded to 1024, so Q, dO,
  // each stage, and the V tile inside a stage (at + KV_BYTES / 2) are all on it.
  static constexpr int STAGE = ((KV_BYTES + PEN_BYTES + 1023) / 1024) * 1024;
  static constexpr int SMEM = OFF_KV + NKV * STAGE + 1024;  //: slack to round the dynamic base up
  static constexpr int NC = 2 * BN * HG;
  static constexpr int KVN = (NC + NTHR - 1) / NTHR;
};

template <class G>
__global__ void __launch_bounds__(G::NTHR, COL_OCC) col_dq_wg(const BwdParams p) {
  constexpr int HD = G::HD, NO = G::NO, NT = G::NT, KS = G::KS, KV = G::KV, HG = G::HG, BN = G::BN, NKV = G::NKV, KB = G::KB;
  using T = typename G::T;
  static_assert(HD == 32, "the swizzle here is written for a 64-byte row, i.e. HD 32");
  static_assert(BN == 32, "S and dP are issued as n = 32, so the key tile is 32");
  static_assert(G::NTHR == 128, "wgmma is a warpgroup instruction: one CTA is one warpgroup");
  // The translation unit's one `extern __shared__` array is declared 16-byte aligned by the other kernels and 16 is what every
  // declaration gets, so the swizzle's alignment is taken HERE and SMEM carries the slack for it.
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qt = blockIdx.x, a = blockIdx.y, h = blockIdx.z;
  const int L = p.L, NJ = L / BN;
  const long long rowtok = (long long)a * p.ss;
  const int g8 = lane >> 2, q4 = lane & 3;

  auto issue = [&](int j) {
    if (j < NJ) {
      const uint32_t st = sbase + G::OFF_KV + (j % NKV) * G::STAGE;
#pragma unroll
      for (int it = 0; it < G::KVN; ++it) {
        const int c = tid + it * G::NTHR;
        if (G::NC % G::NTHR == 0 || c < G::NC) {
          const int which = c / (BN * HG), w = c - which * BN * HG, token = w / HG, g = w - token * HG;
          const __nv_bfloat16* src = (which ? p.v : p.k) + (rowtok + j * BN + token) * p.ld + h * HD + g * 8;
          cp_async16(st + which * (G::KV_BYTES / 2) + T::off(token, g), src);
        }
      }
      if (p.kpen != nullptr && tid < BN / 4) cp_async16(st + G::KV_BYTES + tid * 16, p.kpen + (long long)a * p.L + j * BN + tid * 4);
    }
    cp_async_commit();
  };

  for (int c = tid; c < G::BQ * HG; c += G::NTHR) {
    const int token = c / HG, g = c - token * HG;
    cp_async16(sbase + G::OFF_Q + T::off(token, g), p.q + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
    cp_async16(sbase + G::OFF_DO + T::off(token, g), p.dov + (rowtok + qt * G::BQ + token) * p.ld + h * HD + g * 8);
  }
#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue(j);

  float acc[NO][4];
#pragma unroll
  for (int i = 0; i < NO; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float lsev[2], dlt[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const long long ri = ((long long)a * p.H + h) * p.L + qt * G::BQ + warp * 16 + g8 + 8 * hh;
    lsev[hh] = __ldg(p.lse + ri);
    dlt[hh] = __ldg(p.delta + ri);
  }

  const Desc dqd = make_desc_sw64(sbase + G::OFF_Q);    // Q and dO stay put for the whole kernel
  const Desc ddod = make_desc_sw64(sbase + G::OFF_DO);

  for (int j = 0; j < NJ; ++j) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue(j + NKV - 1);
    const uint32_t kbase = sbase + G::OFF_KV + (j % NKV) * G::STAGE, vbase = kbase + G::KV_BYTES / 2;
    const Desc dkd = make_desc_sw64(kbase), dvd = make_desc_sw64(vbase);

    // ---- S = Q K^T and dP = dO V^T, in ONE group: four independent wgmma into two accumulator sets, so the warpgroup has both GEMMs in
    //      flight at once instead of one at a time.
    float sacc[NT][4], dpacc[NT][4];
    wg_fence_operand();  // the cp.async writes become visible to the async proxy wgmma reads through
    wg_fence();
    {
      float(&s16)[16] = reinterpret_cast<float(&)[16]>(sacc);
      float(&d16)[16] = reinterpret_cast<float(&)[16]>(dpacc);
      wgmma_m64n32k16_ss<0>(s16, dqd, dkd);
      wgmma_m64n32k16_ss<0>(d16, ddod, dvd);
#pragma unroll
      for (int ks = 1; ks < KS; ++ks) {
        wgmma_m64n32k16_ss<1>(s16, desc_add(dqd, ks * DESC_K_CHAN), desc_add(dkd, ks * DESC_K_CHAN));
        wgmma_m64n32k16_ss<1>(d16, desc_add(ddod, ks * DESC_K_CHAN), desc_add(dvd, ks * DESC_K_CHAN));
      }
    }
    wg_commit();
    wg_wait<0>();

    // ---- dS = P (dP - delta), the key penalties and the packing: identical to the mma.sync path above
    uint32_t pa[KB][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float p0 = 0.f, p1 = 0.f;
      if (p.kpen != nullptr) {
        const uint2 pu = lds64(kbase + G::KV_BYTES + (8 * nt + 2 * q4) * 4);
        p0 = __uint_as_float(pu.x);
        p1 = __uint_as_float(pu.y);
      }
      const float s0 = ex2f(fmaf(sacc[nt][0], p.scl, p0) - lsev[0]), s1 = ex2f(fmaf(sacc[nt][1], p.scl, p1) - lsev[0]);
      const float s2 = ex2f(fmaf(sacc[nt][2], p.scl, p0) - lsev[1]), s3 = ex2f(fmaf(sacc[nt][3], p.scl, p1) - lsev[1]);
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(s0 * (dpacc[nt][0] - dlt[0]), s1 * (dpacc[nt][1] - dlt[0]));
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(s2 * (dpacc[nt][2] - dlt[1]), s3 * (dpacc[nt][3] - dlt[1]));
    }

    // ---- dQ += dS K. A is dS, in registers and already in wgmma's A-from-registers layout; K comes from the descriptor, transposed,
    //      because the contraction is the key axis while K is [key][chan].
    wg_fence();  // `pa` was written by ordinary instructions and is about to be read as an A operand
    {
      float(&o16)[16] = reinterpret_cast<float(&)[16]>(acc);
#pragma unroll
      for (int c = 0; c < KV; ++c) wgmma_m64n32k16_rs<1, 1>(o16, pa[c], desc_add(dkd, c * DESC_K_ROW));
    }
    wg_commit();
    wg_wait<0>();
  }

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const long long tok = rowtok + qt * G::BQ + warp * 16 + g8 + 8 * hh;
#pragma unroll
    for (int nt = 0; nt < NO; ++nt)
      stg32(p.dq + tok * p.ld + h * HD + 8 * nt + 2 * q4, pack_bf16(acc[nt][2 * hh] * p.sm_scale, acc[nt][2 * hh + 1] * p.sm_scale));
  }
}

}  // namespace msacol

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#ifndef COL_HD
#define COL_HD 32  // head width this build serves
#endif
#ifndef COL_NW
#define COL_NW 4  // warps a CTA: 16 queries (or keys) each
#endif
#ifndef COL_BN_F
#define COL_BN_F 64  // forward: keys a tile
#endif
#ifndef COL_BN_B
#define COL_BN_B 32  // dK / dV: the streamed QUERY tile
#endif
// dQ streams KEY tiles, and it is a different kernel with a different reuse pattern, so it gets its own knob: the first sweep moved the
// two together and 32 won on their SUM, which says nothing about either alone. The timeline ranks dQ at +68 us against Triton's, the
// largest remaining cell, and 16 iterations of a 32-key tile is the first thing to suspect.
#ifndef COL_BN_DQ
#define COL_BN_DQ COL_BN_B
#endif

namespace {
using FwdG = msacol::FwdCfg<COL_HD, COL_BN_F, COL_NW, 3>;
// Two stages, not three: with a 64-byte pitch instead of the padded 80 the ring is 4 KB a stage cheaper, and Triton reaches 307 us on
// this op with two. 4096 + 2 * 9216 = 22 528 B against the mma.sync path's 36 608.
using FwdWgG = msacol::FwdWgCfg<COL_HD, COL_BN_F, 2>;
using DkvG = msacol::DkvCfg<COL_HD, COL_BN_B, COL_NW, 3>;
using DqG = msacol::DqCfg<COL_HD, COL_BN_DQ, COL_NW, 3>;
// THREE stages, as the mma.sync dQ has, deliberately: the forward's wgmma port changed the pipeline depth at the same time as the MMA and
// that confounds the two, which a 5 120-byte stage makes unnecessary here (8 192 + 3 x 5 120 = 24 576 B, against the mma.sync 25 984).
using DqWgG = msacol::DqWgCfg<COL_HD, COL_BN_DQ, 3>;
using DkvWgG = msacol::DkvWgCfg<COL_HD, COL_BN_B, 3>;

constexpr float LOG2E = 1.4426950408889634f;

// [A, L, H, D] bf16, contiguous. The kernels take raw pointers and check nothing themselves, so every layout they rely on is checked
// HERE -- a transposed or sliced view would otherwise be read as its own transpose, silently.
void check_bf16(const torch::Tensor& t, const char* name, int A, int L, int H, int D) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16, name, ": CUDA bf16 expected");
  TORCH_CHECK(t.dim() == 4 && t.size(0) == A && t.size(1) == L && t.size(2) == H && t.size(3) == D, name, ": [A, L, H, D] = [", A, ", ", L,
              ", ", H, ", ", D, "] expected, got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), name, ": contiguous expected (the kernel reads it as a raw row-major plane)");
}
void check_rows(const torch::Tensor& t, const char* name, int A, int H, int L) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, name, ": CUDA float32 expected");
  TORCH_CHECK(t.dim() == 3 && t.size(0) == A && t.size(1) == H && t.size(2) == L, name, ": [A, H, L] expected, got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), name, ": contiguous expected");
}
const float* check_pen(const c10::optional<torch::Tensor>& kpen, int A, int L) {
  if (!kpen.has_value() || !kpen->defined()) return nullptr;
  const torch::Tensor& t = *kpen;
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32, "kpen: CUDA float32 expected");
  TORCH_CHECK(t.dim() == 2 && t.size(0) == A && t.size(1) == L, "kpen: [A, L] expected, got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), "kpen: contiguous expected (the column attention's mask is a transposed view: it must be made "
                                 "contiguous before it gets here, or the kernel reads its transpose)");
  return t.data_ptr<float>();
}
}  // namespace

// o = softmax_k(q . k / sqrt(D) + kmask) v over A independent rows of L queries = L keys, H heads of COL_HD.
// q / k / v / o [A, L, H, D] bf16; kpen [A, L] fp32 in LOG2 units (0 / -1e4 log2 e) or none; lse [A, H, L] fp32 (base 2).
void col_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> kpen, torch::Tensor o, torch::Tensor lse) {
  const int A = q.size(0), L = q.size(1), H = q.size(2), D = q.size(3);
  TORCH_CHECK(D == COL_HD, "head width ", D, ": this build serves ", COL_HD);
  TORCH_CHECK(L % FwdG::BQ == 0 && L % FwdG::BN == 0, "L ", L, ": a multiple of ", FwdG::BQ, " and ", FwdG::BN, " expected");
  check_bf16(q, "q", A, L, H, D);
  check_bf16(k, "k", A, L, H, D);
  check_bf16(v, "v", A, L, H, D);
  check_bf16(o, "o", A, L, H, D);
  check_rows(lse, "lse", A, H, L);
  msacol::FwdParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
                      check_pen(kpen, A, L),
                      reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                      lse.data_ptr<float>(),
                      (long long)H * D,
                      (long long)L,
                      L,
                      H,
                      LOG2E / sqrtf((float)D)};
#if COL_WG_FWD
  TORCH_CHECK(L % FwdWgG::BQ == 0 && L % FwdWgG::BN == 0, "L ", L, ": a multiple of ", FwdWgG::BQ, " and ", FwdWgG::BN, " expected");
  if (FwdWgG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_fwd_wg<FwdWgG>, cudaFuncAttributeMaxDynamicSharedMemorySize, FwdWgG::SMEM);
  msacol::col_fwd_wg<FwdWgG><<<dim3(L / FwdWgG::BQ, A, H), FwdWgG::NTHR, FwdWgG::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_fwd_wg launch failed");
#else
  if (FwdG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_fwd<FwdG>, cudaFuncAttributeMaxDynamicSharedMemorySize, FwdG::SMEM);
  msacol::col_fwd<FwdG><<<dim3(L / FwdG::BQ, A, H), FwdG::NTHR, FwdG::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_fwd launch failed");
#endif
}

// delta[a, h, i] = sum_d o do, fp32 accumulation over bf16 operands.
void col_delta(torch::Tensor o, torch::Tensor dov, torch::Tensor delta) {
  const int A = o.size(0), L = o.size(1), H = o.size(2), D = o.size(3);
  check_bf16(o, "o", A, L, H, D);
  check_bf16(dov, "dO", A, L, H, D);
  check_rows(delta, "delta", A, H, L);
  const auto* op = reinterpret_cast<const __nv_bfloat16*>(o.data_ptr());
  const auto* dp = reinterpret_cast<const __nv_bfloat16*>(dov.data_ptr());
  float* dl = delta.data_ptr<float>();
  const long long ld = (long long)H * D, ss = (long long)L;
  auto stream = at::cuda::getCurrentCUDAStream();
  // The vectorised build where D / 8 is a power of two (the widths these modules actually run: 32 for the Evoformer, 16 for the
  // extra-MSA stack's 8-wide heads padded up, 64 at the top of the range). D = 48 keeps the scalar fallback: its 6 lanes a row do not
  // reduce by shuffle.
  const int rpb = 4 * (32 / (D / 8));
#define COL_DELTA_VEC(DD)                                                                                                                  \
  msacol::col_delta_vec<DD><<<dim3((L + rpb - 1) / rpb, A, H), 128, 0, stream>>>(op, dp, dl, L, H, ld, ss)
  if (D == 16)
    COL_DELTA_VEC(16);
  else if (D == 32)
    COL_DELTA_VEC(32);
  else if (D == 64)
    COL_DELTA_VEC(64);
  else
    msacol::col_delta<<<dim3((L + 3) / 4, A, H), 128, 0, stream>>>(op, dp, dl, L, H, D, ld, ss);
#undef COL_DELTA_VEC
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_delta launch failed");
}

// dq, dk, dv (all bf16 [A, L, H, D]) from the forward's lse and delta.
void col_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dov, torch::Tensor lse, torch::Tensor delta,
             c10::optional<torch::Tensor> kpen, torch::Tensor dq, torch::Tensor dk, torch::Tensor dv) {
  const int A = q.size(0), L = q.size(1), H = q.size(2), D = q.size(3);
  TORCH_CHECK(D == COL_HD, "head width ", D, ": this build serves ", COL_HD);
  TORCH_CHECK(L % DkvG::BK == 0 && L % DkvG::BN == 0 && L % DqG::BQ == 0 && L % DqG::BN == 0, "L ", L, ": not a multiple of the tiles");
  check_bf16(q, "q", A, L, H, D);
  check_bf16(k, "k", A, L, H, D);
  check_bf16(v, "v", A, L, H, D);
  check_bf16(dov, "dO", A, L, H, D);
  check_bf16(dq, "dq", A, L, H, D);
  check_bf16(dk, "dk", A, L, H, D);
  check_bf16(dv, "dv", A, L, H, D);
  check_rows(lse, "lse", A, H, L);
  check_rows(delta, "delta", A, H, L);
  msacol::BwdParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(dov.data_ptr()),
                      lse.data_ptr<float>(),
                      delta.data_ptr<float>(),
                      check_pen(kpen, A, L),
                      reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()),
                      reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
                      reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
                      (long long)H * D,
                      (long long)L,
                      L,
                      H,
                      LOG2E / sqrtf((float)D),
                      1.0f / sqrtf((float)D)};
  auto stream = at::cuda::getCurrentCUDAStream();
#if COL_WG_DKV
  TORCH_CHECK(L % DkvWgG::BK == 0 && L % DkvWgG::BN == 0, "L ", L, ": a multiple of ", DkvWgG::BK, " and ", DkvWgG::BN, " expected");
  if (DkvWgG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_dkv_wg<DkvWgG>, cudaFuncAttributeMaxDynamicSharedMemorySize, DkvWgG::SMEM);
  msacol::col_dkv_wg<DkvWgG><<<dim3(L / DkvWgG::BK, A, H), DkvWgG::NTHR, DkvWgG::SMEM, stream>>>(p);
#else
  if (DkvG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_dkv<DkvG>, cudaFuncAttributeMaxDynamicSharedMemorySize, DkvG::SMEM);
  msacol::col_dkv<DkvG><<<dim3(L / DkvG::BK, A, H), DkvG::NTHR, DkvG::SMEM, stream>>>(p);
#endif
#if COL_WG_DQ
  TORCH_CHECK(L % DqWgG::BQ == 0 && L % DqWgG::BN == 0, "L ", L, ": a multiple of ", DqWgG::BQ, " and ", DqWgG::BN, " expected");
  if (DqWgG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_dq_wg<DqWgG>, cudaFuncAttributeMaxDynamicSharedMemorySize, DqWgG::SMEM);
  msacol::col_dq_wg<DqWgG><<<dim3(L / DqWgG::BQ, A, H), DqWgG::NTHR, DqWgG::SMEM, stream>>>(p);
#else
  if (DqG::SMEM > 48 * 1024)
    cudaFuncSetAttribute(msacol::col_dq<DqG>, cudaFuncAttributeMaxDynamicSharedMemorySize, DqG::SMEM);
  msacol::col_dq<DqG><<<dim3(L / DqG::BQ, A, H), DqG::NTHR, DqG::SMEM, stream>>>(p);
#endif
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "col_bwd launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("col_fwd", &col_fwd, "MSA column attention forward (sm_90a, no bias)");
  m.def("col_delta", &col_delta, "rowsum(dO o)");
  m.def("col_bwd", &col_bwd, "MSA column attention backward (sm_90a, no bias)");
}
