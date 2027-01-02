// attn_dkv.cu -- the backward's dK / dV / dbias pass (K1), bf16 operands with fp32 accumulation.
//
// A job per (sample, head, 64 NWG keys), walked by persistent CTAs; warpgroup w owns 64 keys (the M dimension) and streams every query block:
//   S^T  = K Q^T + (bias - LSE)^T   (log2 units, K and V held in registers as the A operands)
//   dP^T = V dO^T                   P^T = 2^S^T      dS^T = P^T (dP^T - D)
//   dV += P^T dO      dK += dS^T Q / log2 e         dbias += dS (summed over the samples with L2 atomics)
// dbias is accumulated TRANSPOSED, [H, L(key), L(query)], so a thread's two adjacent queries are one v2 red.
#include "tmn_kernels.cuh"
#include "attn_qkb.cuh"
using namespace tmn; using namespace tmn::sm90;

#ifndef TOKEN_EMPTY_UNIFORM
#define TOKEN_EMPTY_UNIFORM 0
#endif

#ifndef STAGES
#define STAGES 4
#endif
#ifndef NWG
#define NWG 2                    // consumer warpgroups: query rows per CTA = 64 NWG
#endif
#ifndef APB_KS
#define APB_KS 1                     // key-block splits... query-block splits here: APB_KS warpgroups per 64 keys, each walking every
#endif                           // APB_KS-th query block with its own dK / dV (summed in shared memory at the end)
#ifndef BLKSM
#define BLKSM 1
#endif
#ifndef NISS
#define NISS 3
#endif
#ifndef RSPLIT
#define RSPLIT 1                 // setmaxnreg split: the producer is a whole warpgroup that gives its registers to the consumers (0: one producer
#endif                           // warp, every thread keeps the launch allocation: C7512 + spills in the backward kernels)
#ifndef PRODREG
#define PRODREG 32               // RSPLIT: registers of the producer warpgroup after setmaxnreg.dec (a TMA issuer needs few; 24 spills with the job loop)
#endif
constexpr int PTHR = RSPLIT ? 128 : 32;   // producer threads: RSPLIT needs a whole warpgroup (setmaxnreg is per warpgroup)
// RSPLIT: consumers raise to what the CTA owns beyond the producer warpgroup (the launch allocation is what ptxas reports as Used)
constexpr int LAUNCH_REGS = (65536 / ((128 * NWG * APB_KS + PTHR) * BLKSM)) / 8 * 8;
constexpr int CONS_RAW = ((128 * NWG * APB_KS + PTHR) * LAUNCH_REGS - PTHR * PRODREG) / (128 * NWG * APB_KS) / 8 * 8;
constexpr int CONS_REGS = CONS_RAW > 232 ? 232 : CONS_RAW;
#ifndef FCLS
#define FCLS 1                    // samples per cluster: the bias tile is multicast to the FCLS CTAs that share it
#endif
#ifndef BIAS_FREE
#define BIAS_FREE 0              // 1: the attention has NO bias term -- the bias tiles are neither loaded nor read and S^T is seeded
#endif                           // with (key mask - LSE)^T alone (AlphaFold 2's MSA column attention:
                                 // kernels/msa_attention/cuda/h100.py). There is no bias gradient, so DBIAS must be 0. The caller
                                 // still passes a bias tensor, for the shapes and a valid tensor map; not one of its bytes is read,
                                 // and its per-stage shared-memory tiles are not allocated. The biased build (0) is untouched: every
                                 // difference is inside `if constexpr (BIAS_FREE)` or an offset the build fixes.
#ifndef LAZY
#define LAZY 8.0f                // running-max slack in log2 units (0: exact running max)
#endif
#ifndef QROT
#define QROT 1                   // start each CTA's query loop at a sample-dependent block, so the CTAs of different
#endif                           // samples do not hit the same dbias addresses at the same time
#ifndef HFIRST
#define HFIRST (DBC == 1 && !DBIAS)   // 1: heads fastest in the job order; 0: samples fastest (faster where the pass also writes dbias)
#endif
#ifndef KVSS
#define KVSS (DHP > 48)          // 1: K and V are read from shared memory by the products (two slots, one a job), 0: held in registers. With 64-wide
#endif                           // heads the overlapped loop needs more than the 232 registers there are, and ptxas then puts P / dS on top of the
                                 // K / V registers without a word (wrong dK / dV from the second block on)
#ifndef DIRECT
#define DIRECT (APB_NATURAL || DHP * NWG > 96)   // 1: dK / dV by st.global: AttentionPairBias (a job or two a CTA, nothing to hide a TMA store
#endif                           // under) and 64-wide heads (their staging tiles do not fit beside four stages)
#ifndef PERSIST
#define PERSIST 1                // one CTA per SM (BLKSM) walks the jobs (0: a CTA a job)
#endif
#ifndef PDLW
#define PDLW 0                   // 1: a programmatic dependent launch right after attn_dqb (cf 9c4de55c #1217 idea: everything independent
#endif                           // of the kernel before runs before griddepcontrol.wait). This pass reads only what attn_dqb's own
                                 // predecessors wrote and writes nothing attn_dqb touches, so its one wait is before it exits
                                 // (the chain stays transitive); attn_dqb lets it launch at its start (attn_dqb PDLT)
#ifndef RV4
#define RV4 0                    // 1: v4 reds (a quad shuffle gives each thread 4 adjacent queries), 0: v2 (faster)
#endif
#ifndef DBC
#define DBC 1                    // samples per cluster that pre-sum dbias on chip: query block n is owned by rank n % DBC,
#endif                           // the others st.async their bf16 dS tile to it, and only the owner issues the L2 reds
#ifndef PSB
#define PSB 0                    // 1: one bias per sample, bias [H, A, L, L]; 0: one bias per head shared by the A samples, [H, L, L]
#endif
#ifndef DBIAS
#define DBIAS 1                  // 0: skip the dbias atomics (to price them)
#endif
#ifndef DB_PER_SAMPLE
#define DB_PER_SAMPLE 0          // own [sample, head, key, query] slice; caller reduces samples in fixed order
#endif
static_assert(!DB_PER_SAMPLE || (DBIAS && DBC == 1 && !RV4), "per-sample dBias requires the direct one-sample writer");
static_assert(!BIAS_FREE || (!DBIAS && !PSB && DBC == 1), "a bias-free build has no bias and no bias gradient");
#ifndef DHP
#define DHP 48
#endif
#ifndef ROW_WIDTH
#define ROW_WIDTH 768
#endif
#ifndef BWD_ROW_STRIDE
#define BWD_ROW_STRIDE ROW_WIDTH
#endif
#ifndef APB_NATURAL
#define APB_NATURAL 0
#endif
#ifndef BWD_BF16
#define BWD_BF16 0
#endif
#ifndef RSQDV
#define RSQDV 0.14433756729740643f
#endif
#ifndef QWID
#define QWID DHP                  // TMA box width for q / k / v / dO: 48 loads exactly the head (the 128-B swizzled smem
#endif                           // image keeps its 128-B row pitch), 64 also pulls 16 columns of the next head
constexpr int BN = 64, DH = DHP, QW = QWID, QM = 64 * NWG, DM = ROW_WIDTH;
constexpr int NCW = NWG * APB_KS;                // consumer warpgroups
static_assert(APB_KS == 1 || (DBC == 1 && !RV4), "query-block splits need the plain dbias writer");
static_assert(!PERSIST || (APB_KS == 1 && DBC == 1), "the split sums and the dbias cluster exchange are per CTA");
static_assert(!PDLW || (APB_KS == 1 && DBC == 1 && !DBIAS), "PDLW: the attn_dqb partner build (no dbias here, one split)");
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2F = 0.6931471805599453f;
constexpr float IRSQDV = 1.0f / RSQDV;      // natural-unit builds multiply by this: a float
                                            // division by a constant is a ~10-instruction routine

TMN_DEVI uint64_t dsw(uint32_t addr) { return smem_desc(addr, 16, 1024, 1); }          // K-major, 128-B swizzle
TMN_DEVI uint64_t dmn(uint32_t base, int ks) { return smem_desc(base + ks * 2048, 16, 1024, 1); }   // MN-major, k-step = 16 rows
TMN_DEVI uint32_t sw128(int row, int byte) { return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15); }
TMN_DEVI float ex2(float a) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }

TMN_DEVI void mma_s_rs(float* d, const uint32_t (&a)[4], uint64_t b, int accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(accumulate));
}
// the same product with A (K or V, K-major) read from shared memory instead of registers
TMN_DEVI void mma_s_ss(float* d, uint64_t a, uint64_t b, int accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(a), "l"(b), "r"(accumulate));
}
TMN_DEVI void mma_o(float (&d)[DH / 2], const uint32_t (&a)[4], uint64_t b) {
#if DHP == 48
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 1; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#elif DHP == 64
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#elif DHP == 32
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#else
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}
TMN_DEVI void tma_load_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  constexpr uint64_t policy = 0x14F0000000000000ull;  // L2::evict_last: keep shared bias resident in L2 across A samples
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(policy) : "memory");
}
TMN_DEVI void tma_load_mc(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
TMN_DEVI void sts32(uint32_t a, __nv_bfloat162 v) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(*reinterpret_cast<const uint32_t*>(&v)) : "memory"); }
TMN_DEVI void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
TMN_DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
TMN_DEVI void mbar_arrive_remote(uint64_t* bar, uint32_t rank) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(mapa(smem_u32(bar), rank)) : "memory");
}
TMN_DEVI void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
TMN_DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
TMN_DEVI float2 bf2f(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
TMN_DEVI float qmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
TMN_DEVI float qsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

TMN_DEVI void red_v2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}
TMN_DEVI void st_async_v4(uint32_t caddr, uint4 v, uint32_t cbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(caddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(cbar) : "memory");
}
TMN_DEVI void arrive_remote(uint64_t* bar, uint32_t rank) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(smem_u32(bar), rank)) : "memory");
}
TMN_DEVI void wait_acq_cl(uint64_t* bar, uint32_t phase) {
  uint32_t ok;
  do {
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  } while (!ok);
}
TMN_DEVI void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// stage: Q (64 queries, 64 wide), dO (same), the bias tile of each warpgroup (64 queries x 64 keys), LSE and D (64 each)
constexpr int QB = 64, SQT = QB * 128, SBT = QB * 128;
// BIAS_FREE: the warpgroups' bias tiles are not allocated, so a stage is 16 KB narrower and two CTAs of this kernel fit one SM's
// shared memory where one did before.
constexpr int OFF_QT = 0, OFF_DOT = SQT, OFF_BT = 2 * SQT, OFF_LD = OFF_BT + (BIAS_FREE ? 0 : NWG * SBT);
constexpr int ST_BYTES = (OFF_LD + 2 * QB * 4 + 1023) / 1024 * 1024;   // 128-B swizzled tiles need 1 KB slots
constexpr int OFF_KV = STAGES * ST_BYTES, KVS = KVSS ? 2 : 1;       // K and V tiles (64 NWG keys each) of KVS jobs
constexpr int SKV = 64 * NWG * 128;
constexpr int SRX = 128 * NWG * 16 * 4;                              // one sender's bf16 dS tile: 16 words a thread
// QKB = 2: the job's raw k projection for the QK-norm backward at the end of the job, two slots: slot t % 2 is refilled for job t once every warp
// holds the K / V of job t - 1 in registers, and by then it is past the epilogue of job t - 2
constexpr bool QX = QKB == 2 && !DIRECT, OBF = BWD_BF16 || QKB;      // OBF: dK / dV leave as bf16
static_assert(!QX || !KVSS, "the raw k slots are recycled with the K / V registers");
constexpr int OFF_KX = OFF_KV + KVS * 2 * SKV, OFF_RX = OFF_KX + (QX ? 2 * SKV : 0), OFF_BARS = OFF_RX + (DBC - 1) * SRX;
constexpr int OFF_OUT = OFF_BARS + 256, OUT_BYTES = DIRECT ? 0 : 2 * NWG * 64 * DH * (OBF ? 2 : 4);   // the dK / dV staging tiles

// what a CTA works on: job = (sample, key tile, head), heads fastest: the 16 heads of a dK / dV row are written together, so whole rows leave L2
// for DRAM, and a sample's q / dO rows are read once for all its key tiles (samples fastest under DBC: a cluster holds DBC samples)
struct Job {
  int samp, head, k0, qcol, rot;
  TMN_DEVI static Job at(int j, int H, int A, int nt) {
    if (HFIRST) {
      const int s = j / (H * nt), h = j % H;
      return Job{s, h, j / H % nt * 64 * NWG, h * DH, s};
    }
    const int cid = j / A, s = j % A;
    return Job{s, cid / nt, cid % nt * 64 * NWG, cid / nt * DH, DBC > 1 ? s / DBC : s};   // (the ranks of a cluster walk the same block order)
  }
};

// The CTAs are persistent: CTA i runs the jobs i, i + grid, i + 2 grid, ... and the producer's ring runs on across the job boundaries, so
// a job's K / V and first query blocks land under the previous job's last blocks. dK / dV leave by TMA from a staging tile, under the next
// job. Inside a job, block n's dV / dK products run under block n + 1's seeding and S / dP products. None of this changes the order of a
// dK / dV accumulation: the bits are those of one CTA a job with every step waited for.
#if QKB == 2
#define QKB_KX_PARAM , const __grid_constant__ CUtensorMap mkx   // the raw k projection
#define QKB_KX_ARG , mkx
#else
#define QKB_KX_PARAM
#define QKB_KX_ARG
#endif
template <bool B> struct OutElem { using type = float; };
template <> struct OutElem<true> { using type = __nv_bfloat16; };

template <bool HASM>
__global__ void __launch_bounds__(128 * NCW + PTHR, BLKSM)
attn_dkv_kernel(const __grid_constant__ CUtensorMap mq, const __grid_constant__ CUtensorMap mk,
                const __grid_constant__ CUtensorMap mv, const __grid_constant__ CUtensorMap mdo,
                const __grid_constant__ CUtensorMap mbias, const __grid_constant__ CUtensorMap mdk,
                const __grid_constant__ CUtensorMap mdv, const float* __restrict__ KM, const float* __restrict__ LSE,
                const float* __restrict__ DD, float* __restrict__ DK, float* __restrict__ DV, float* __restrict__ DBT,
                int L, int H, int A, int nt QKB_PARAM QKB_KX_PARAM) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + OFF_BARS);
  uint64_t* empty = full + STAGES;
  uint64_t* kvbar = empty + STAGES;
  uint64_t* rfull = kvbar + KVS;                                      // the other ranks' tiles of my owned block are in
  uint64_t* bfree = rfull + 1;                                      // [DBC]: owner r has read what I sent it
  uint64_t* kvfree = bfree + DBC;                                   // [KVS]: the consumers are done with the slot's K and V

  const int tid = threadIdx.x;
  // role split, warp-uniform by construction (shfl): ptxas budgets the registers of each side by its setmaxnreg value only if the
  // producer branch ends the path (dec .. return) and the consumer path starts at the inc
  const bool is_prod = RSPLIT ? __shfl_sync(0xffffffffu, tid >> 7, 0) >= NCW : tid >= 128 * NCW;
  const int wgi = tid >> 7;                                         // consumer warpgroup index
  const int wg = wgi % NWG, kspl = wgi / NWG;                       // its 64 keys, and its query-block split
  const int nblocks = L / QB;
  const int ngrid = gridDim.x, njobs = (A * H * nt - (int)blockIdx.x + ngrid - 1) / ngrid;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4 * NWG); }
    for (int s = 0; s < KVS; ++s) { mbar_init(&kvbar[s], 1); mbar_init(&kvfree[s], 4 * NCW); }
    mbar_init(rfull, 1);
    for (int r = 0; r < DBC; ++r) mbar_init(&bfree[r], 4 * NWG);
    fence_barrier_init();
  }
  __syncthreads();
  if (DBC > 1) cluster_sync_all();
  const uint32_t rank = DBC > 1 ? cluster_rank() : 0;

  if (is_prod) {                                           // producer: one thread issues everything
    if (RSPLIT) setmaxnreg_dec<PRODREG>();
    if (tid == 128 * NCW) {
      tma_prefetch_desc(&mq); tma_prefetch_desc(&mk); tma_prefetch_desc(&mv); tma_prefetch_desc(&mdo);
      tma_prefetch_desc(&mbias);
      uint32_t g = 0;                                                  // the ring's block count, across the jobs
      for (int t = 0; t < njobs; ++t) {
        const Job jb = Job::at((int)blockIdx.x + t * ngrid, H, A, nt);
        const int ks = t % KVS;
        if (t >= KVS) mbar_wait(&kvfree[ks], (t / KVS - 1) & 1);
        mbar_arrive_expect_tx(&kvbar[ks], (QX ? 3 : 2) * 64 * NWG * QW * 2);
#if QKB == 2
        if (QX) tma_load_2d(sm + OFF_KX + t % 2 * SKV, &mkx, &kvbar[ks], jb.qcol, jb.samp * L + jb.k0);
#endif
        tma_load_2d(sm + OFF_KV + ks * 2 * SKV, &mk, &kvbar[ks], jb.qcol, jb.samp * L + jb.k0);
        tma_load_2d(sm + OFF_KV + (2 * ks + 1) * SKV, &mv, &kvbar[ks], jb.qcol, jb.samp * L + jb.k0);
        for (int n = 0; n < nblocks; ++n, ++g) {
          const uint32_t s = g % STAGES;
          const int nb = QROT ? (n + jb.rot) % nblocks : n;          // the query block this stage carries
          mbar_wait(&empty[s], ((g / STAGES) & 1) ^ 1);
          uint8_t* slot = sm + s * ST_BYTES;
          mbar_arrive_expect_tx(&full[s], 2 * QB * QW * 2 + (BIAS_FREE ? 0 : NWG * SBT) + 2 * QB * 4);
          tma_load_2d(slot + OFF_QT, &mq, &full[s], jb.qcol, jb.samp * L + nb * QB);
          tma_load_2d(slot + OFF_DOT, &mdo, &full[s], jb.qcol, jb.samp * L + nb * QB);
          if constexpr (!BIAS_FREE)
            for (int w = 0; w < NWG; ++w) {
              if constexpr (!PSB)
                tma_load_2d_el(slot + OFF_BT + w * SBT, &mbias, &full[s], jb.k0 + 64 * w, jb.head * L + nb * QB);
              else
                tma_load_2d(slot + OFF_BT + w * SBT, &mbias, &full[s], jb.k0 + 64 * w, (jb.head * A + jb.samp) * L + nb * QB);
            }
          const size_t li = ((size_t)jb.samp * H + jb.head) * L + nb * QB;
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(smem_u32(slot + OFF_LD)), "l"(LSE + li), "r"(QB * 4), "r"(smem_u32(&full[s])) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(smem_u32(slot + OFF_LD + QB * 4)), "l"(DD + li), "r"(QB * 4), "r"(smem_u32(&full[s])) : "memory");
        }
      }
    }
    __syncwarp();
    if (DBC > 1) cluster_sync_all();
    if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }

  if (RSPLIT) setmaxnreg_inc<CONS_REGS>();

  const int lane = tid & 31, warp = (tid >> 5) & 3, wt = tid & 127;
  const int r0 = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);
  const uint32_t sbase = smem_u32(sm);
  const uint64_t dK0 = dsw(sbase), dM0 = dmn(sbase, 0);          // descriptors: base + (offset >> 4)
  float dk[DH / 2], dv[DH / 2];
#pragma unroll
  for (int i = 0; i < DH / 2; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
  uint32_t kr[DH / 16][4], vr[DH / 16][4];
  float sc[32], dp[32];
  float dsv[2][16];
  uint32_t pp[QB / 16][4], dsr[QB / 16][4];
  Job jb = Job::at((int)blockIdx.x, H, A, nt);
  float kmv[2] = {0.f, 0.f}, kmn[2] = {0.f, 0.f};                    // the key mask of this thread's two key rows: this job's, the next job's
  auto load_mask = [&](float (&m)[2], const Job& j) {
    if (HASM) { m[0] = KM[(size_t)j.samp * L + j.k0 + wg * 64 + r0]; m[1] = KM[(size_t)j.samp * L + j.k0 + wg * 64 + r0 + 8]; }
  };
  load_mask(kmn, jb);
#if QKB
  float rrc[2] = {0.f, 0.f}, rrn[2] = {0.f, 0.f};                    // QKB = 2: 1 / rms of the two rows, this job's and the next job's
  auto load_rr = [&](const Job& j) { qkb_load_rr<DH, DM>(rrn, 1, (size_t)j.samp * L + j.k0 + wg * 64, j.head, warp, lane >> 2, qkb); };
  if (QX) load_rr(jb);
#endif

  const uint32_t nring = njobs * nblocks;
  // give block g's stage back to the producer: every consumer warp arrives, each after its own wgmma_wait and its own shared reads, so the
  // refill starts only when all of them have retired. (No bar.sync across the warpgroups: it locked their phases, 7 % of the kernel.)
  auto release = [&](uint32_t g) {
    fence_proxy_async();                                          // generic (ldmatrix) reads of this TMA stage before its release
    __syncwarp();
    if (lane == 0 && g + STAGES < nring) mbar_arrive(&empty[g % STAGES]);
  };
  constexpr float RL2E = APB_NATURAL ? RSQDV : 0.6931471805599453f;

  // dK / dV leave by TMA from a staging tile (64 rows x DH a warpgroup and tensor): scattered 32-byte st.global runs cost more than the
  // whole rest of the kernel. The copy runs under the next job; its staging tile is free once the elected thread's wait_group.read returns.
  using OutT = typename OutElem<OBF>::type;
  constexpr int OPITCH = DH * (int)sizeof(OutT), OTILE = 64 * OPITCH;
  auto stage_out = [&](const Job& j, int t) {
    const uint32_t sk = sbase + OFF_OUT + 2 * wg * OTILE, sv = sk + OTILE;
#if QKB
    const size_t tile0 = (size_t)j.samp * L + j.k0 + wg * 64;        // the finished job's first token row (jb may be it no longer)
#endif
    if constexpr (DIRECT) {
#if QKB
      QkbRows<DH> qx;
      qkb_load<DH, DM>(qx, 1, tile0, j.head, warp, lane, lane >> 2, qkb);
      qkb_store<DH, DM>(dk, qx, RL2E, 1, tile0, j.head, warp, lane, lane >> 2, qkb);   // dK -> the QK-norm backward -> dqkvg
      qkb_store_v<DH, DM>(dv, tile0, j.head, warp, lane, lane >> 2, qkb);
      return;
#endif
      OutT* gk = reinterpret_cast<OutT*>(DK); OutT* gv = reinterpret_cast<OutT*>(DV);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const size_t at = ((size_t)j.samp * L + j.k0 + wg * 64 + r0 + 8 * h) * BWD_ROW_STRIDE + j.qcol + cb;
#pragma unroll
        for (int i = 0; i < DH / 8; ++i) {
          const float k0_ = dk[4 * i + 2 * h] * RL2E, k1_ = dk[4 * i + 2 * h + 1] * RL2E, v0_ = dv[4 * i + 2 * h], v1_ = dv[4 * i + 2 * h + 1];
          if constexpr (BWD_BF16) {
            *reinterpret_cast<__nv_bfloat162*>(gk + at + i * 8) = __floats2bfloat162_rn(k0_, k1_);
            *reinterpret_cast<__nv_bfloat162*>(gv + at + i * 8) = __floats2bfloat162_rn(v0_, v1_);
          } else {
            *reinterpret_cast<float2*>(gk + at + i * 8) = make_float2(k0_, k1_);
            *reinterpret_cast<float2*>(gv + at + i * 8) = make_float2(v0_, v1_);
          }
        }
      }
      return;
    }
    if (wt == 0) tma_store_wait_read<0>();                           // the previous job's tile has been read
    named_bar_sync(2 + wg, 128);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int at = (r0 + 8 * h) * OPITCH + cb * (int)sizeof(OutT);
#pragma unroll
      for (int i = 0; i < DH / 8; ++i) {
        const float k0_ = dk[4 * i + 2 * h] * RL2E, k1_ = dk[4 * i + 2 * h + 1] * RL2E, v0_ = dv[4 * i + 2 * h], v1_ = dv[4 * i + 2 * h + 1];
        const int o = at + i * 8 * (int)sizeof(OutT);
        if constexpr (OBF) {
          if (QKB != 2) sts32(sk + o, __floats2bfloat162_rn(k0_, k1_));
          sts32(sv + o, __floats2bfloat162_rn(v0_, v1_));
        } else {
          sts64f(sk + o, k0_, k1_);
          sts64f(sv + o, v0_, v1_);
        }
      }
    }
#if QKB == 2
    {                                                                // dK -> the QK-norm backward -> the staging tile
      QkbRows<DH> qx;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        qx.rr[h] = rrc[h];
#pragma unroll
        for (int i = 0; i < DH / 8; ++i)
          qx.x[h][i] = *reinterpret_cast<const uint32_t*>(sm + OFF_KX + t % 2 * SKV + wg * 8192 + sw128(r0 + 8 * h, (8 * i + cb) * 2));
      }
      qkb_finish<DH, DM>(dk, qx, RL2E, 1, tile0, j.head, warp, lane, qkb, [&](int h, const uint32_t (&out)[DH / 8]) {
#pragma unroll
        for (int i = 0; i < DH / 8; ++i) *reinterpret_cast<uint32_t*>(sm + OFF_OUT + 2 * wg * OTILE + (r0 + 8 * h) * OPITCH + (8 * i + cb) * 2) = out[i];
      });
    }
#endif
    fence_proxy_async();
    named_bar_sync(2 + wg, 128);
    if (wt == 0) {
      const int row = j.samp * L + j.k0 + wg * 64;
      tma_store_2d(&mdk, sk, j.qcol, row);
      tma_store_2d(&mdv, sv, j.qcol, row);
      tma_store_commit();
    }
  };

  // one query block of job t. The previous block's products still run while this one is seeded; its accumulators are only read after a
  // wait<0> (ptxas serialises every wgmma, C7514, if any accumulator is read while a group is pending, even one that wait<1> covered)
  auto block = [&](int t, int n) {
    const uint32_t g = t * nblocks + n, sn = g % STAGES;
    const uint32_t slot = sbase + sn * ST_BYTES;
    const uint32_t okv = OFF_KV + (t % KVS) * 2 * SKV + wg * 8192;     // KVSS: this warpgroup's K tile (V: + SKV)
    mbar_wait(&full[sn], (g / STAGES) & 1);
    const int nb = QROT ? (n + jb.rot) % nblocks : n;
    const bool empty_uniform = TOKEN_EMPTY_UNIFORM && HASM && kmv[0] == -5e29f;
    float* dbt = DBT + (((DB_PER_SAMPLE ? (size_t)jb.samp * H : 0) + jb.head) * L + jb.k0 + wg * 64 + r0) * L;
    const uint32_t ld = slot + OFF_LD + cb * 4;
    float lse[16], dd[16];
    uint32_t bm[2][2][4];
    if constexpr (!BIAS_FREE) {
      const uint32_t sbt = slot + OFF_BT + wg * SBT;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int half = 0; half < 2; ++half)
          ldsm_x4_t(bm[h][half], sbt + sw128(8 * (4 * half + (lane >> 3)) + (lane & 7), (16 * warp + 8 * h) * 2));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 a = lds64f(ld + j * 32);
      const float2 d = lds64f(ld + (QB + j * 8) * 4);
      lse[2 * j] = a.x; lse[2 * j + 1] = a.y; dd[2 * j] = d.x; dd[2 * j + 1] = d.y;
    }
    // seed S^T with (bias - LSE)^T: ldmatrix.trans of the [query, key] tile gives each thread its (key, query pair)
    if constexpr (BIAS_FREE) {                                       // no bias term: seed (key mask - LSE)^T
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sc[4 * j + 2 * h] = kmv[h] - lse[2 * j];
          sc[4 * j + 2 * h + 1] = kmv[h] - lse[2 * j + 1];
          if constexpr (APB_NATURAL) {
            sc[4 * j + 2 * h] = (-lse[2 * j] * LN2F) * IRSQDV;
            sc[4 * j + 2 * h + 1] = (-lse[2 * j + 1] * LN2F) * IRSQDV;
          }
        }
      }
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 b = bf2f(bm[h][j >> 2][j & 3]);
          sc[4 * j + 2 * h] = b.x + (kmv[h] - lse[2 * j]);
          sc[4 * j + 2 * h + 1] = b.y + (kmv[h] - lse[2 * j + 1]);
          if constexpr (APB_NATURAL) {
            sc[4 * j + 2 * h] = (b.x - lse[2 * j] * LN2F) * IRSQDV;
            sc[4 * j + 2 * h + 1] = (b.y - lse[2 * j + 1] * LN2F) * IRSQDV;
          }
        }
      }
    }
    def_acc(dp, n);
    wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < DH / 16; ++ks) {
      const uint64_t b = dK0 + ((sn * ST_BYTES + OFF_QT + ks * 32) >> 4);
      if constexpr (KVSS) mma_s_ss(sc, dK0 + ((okv + ks * 32) >> 4), b, 1); else mma_s_rs(sc, kr[ks], b, 1);
    }
    wgmma_commit();
#pragma unroll
    for (int ks = 0; ks < DH / 16; ++ks) {
      const uint64_t b = dK0 + ((sn * ST_BYTES + OFF_DOT + ks * 32) >> 4);
      if constexpr (KVSS) mma_s_ss(dp, dK0 + ((okv + SKV + ks * 32) >> 4), b, ks != 0); else mma_s_rs(dp, vr[ks], b, ks != 0);
    }
    wgmma_commit();
    wgmma_wait<1>();                                                 // prev dK/dV and sc are in; dp still runs on Tensor Cores
    if (n >= APB_KS) release(g - APB_KS);
#pragma unroll
    for (int i = 0; i < 32; ++i) fence_reg(sc[i]);
    if constexpr (APB_NATURAL) {
#pragma unroll
      for (int i = 0; i < 32; ++i) sc[i] *= RSQDV * LOG2E;
    }
    if constexpr (TOKEN_EMPTY_UNIFORM && HASM) {
      if (empty_uniform) {
#pragma unroll
        for (int i = 0; i < 32; ++i) sc[i] = 1.f / L;
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) sc[i] = ex2(sc[i]);
      }
    } else if constexpr (APB_NATURAL) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sc[4 * j + 2 * h] = !isfinite(lse[2 * j]) ? 0.f : ex2(sc[4 * j + 2 * h]);
          sc[4 * j + 2 * h + 1] = !isfinite(lse[2 * j + 1]) ? 0.f : ex2(sc[4 * j + 2 * h + 1]);
        }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) sc[i] = ex2(sc[i]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const __nv_bfloat162 pk = __floats2bfloat162_rn(sc[4 * j + 2 * h], sc[4 * j + 2 * h + 1]);
        pp[j >> 1][2 * (j & 1) + h] = *reinterpret_cast<const uint32_t*>(&pk);
      }
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < DH / 2; ++i) fence_reg(dv[i]);
#pragma unroll
    for (int ks = 0; ks < QB / 16; ++ks) mma_o(dv, pp[ks], dM0 + ((sn * ST_BYTES + OFF_DOT + ks * 2048) >> 4));
    wgmma_commit();
    wgmma_wait<1>();                                                 // dp is in; dv runs on Tensor Cores while dS is computed
#pragma unroll
    for (int i = 0; i < 32; ++i) { fence_reg(sc[i]); fence_reg(dp[i]); }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float s0 = empty_uniform ? 0.f : sc[4 * j + 2 * h] * (dp[4 * j + 2 * h] - dd[2 * j]);
        const float s1 = empty_uniform ? 0.f : sc[4 * j + 2 * h + 1] * (dp[4 * j + 2 * h + 1] - dd[2 * j + 1]);
        const __nv_bfloat162 sk = __floats2bfloat162_rn(s0, s1);
        dsr[j >> 1][2 * (j & 1) + h] = *reinterpret_cast<const uint32_t*>(&sk);
        if (DBIAS && !RV4 && DBC == 1) {
          float* dst = dbt + (size_t)(8 * h) * L + nb * QB + j * 8 + cb;
          if constexpr (DB_PER_SAMPLE) *reinterpret_cast<float2*>(dst) = make_float2(s0, s1);
          else red_v2(dst, s0, s1);
        }
        if (DBIAS && (RV4 || DBC > 1)) { dsv[h][2 * j] = s0; dsv[h][2 * j + 1] = s1; }
      }
    if (DBIAS && DBC > 1) {
      const uint32_t own = n % DBC;
      const uint32_t* dw = &dsr[0][0];                            // this thread's 16 bf16 pairs of dS
      if (own != rank) {                                          // send the tile to its owner
        wait_acq_cl(&bfree[own], ((n / DBC) & 1) ^ 1);         // the owner has read my previous tile
        const int idx = (int)((rank - own - 1 + DBC) % DBC);
        const uint32_t dst = mapa(sbase + OFF_RX + idx * SRX + (wg * 4 * 128 + wt) * 16, own);
        const uint32_t cb_ = mapa(smem_u32(rfull), own);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          st_async_v4(dst + k * 128 * 16, make_uint4(dw[4 * k], dw[4 * k + 1], dw[4 * k + 2], dw[4 * k + 3]), cb_);
      } else {                                                    // owner: add the others' tiles, then the L2 reds
        if (tid == 0) mbar_arrive_expect_tx(rfull, (DBC - 1) * SRX);
        mbar_wait(rfull, (n / DBC) & 1);
#pragma unroll
        for (int r = 0; r < DBC - 1; ++r) {
          const uint4* src = reinterpret_cast<const uint4*>(sm + OFF_RX + r * SRX) + wg * 4 * 128 + wt;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const uint4 u = src[k * 128];
            const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int flat = 4 * k + e, jj = 2 * (flat >> 2) + ((flat >> 1) & 1), hh = flat & 1;   // dsr[j>>1][2(j&1)+h]
              const float2 f = bf2f(w4[e]);
              dsv[hh][2 * jj] += f.x; dsv[hh][2 * jj + 1] += f.y;
            }
          }
        }
        __syncwarp();
        if (lane == 0)
          for (int r = 0; r < DBC; ++r) if (r != (int)rank) arrive_remote(&bfree[rank], r);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int j = 0; j < 8; ++j) red_v2(dbt + (size_t)(8 * h) * L + nb * QB + j * 8 + cb, dsv[h][2 * j], dsv[h][2 * j + 1]);
      }
    }
    if (DBIAS && RV4 && DBC == 1) {
      // lanes c and c^1 of a quad hold queries 2c, 2c+1 and 2(c^1), 2(c^1)+1 for key rows r0 and r0 + 8: the even
      // lane keeps row r0 and takes its partner's pair of it, the odd lane keeps row r0 + 8 -> 4 adjacent queries
      const bool odd = lane & 1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float g0 = __shfl_xor_sync(0xffffffffu, odd ? dsv[0][2 * j] : dsv[1][2 * j], 1);
        const float g1 = __shfl_xor_sync(0xffffffffu, odd ? dsv[0][2 * j + 1] : dsv[1][2 * j + 1], 1);
        const int qq = nb * QB + j * 8 + (cb & ~2);                // the quad pair's first query
        if (!odd) red_v4(dbt + qq, dsv[0][2 * j], dsv[0][2 * j + 1], g0, g1);
        else red_v4(dbt + (size_t)8 * L + qq, g0, g1, dsv[1][2 * j], dsv[1][2 * j + 1]);
      }
    }
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < DH / 2; ++i) fence_reg(dk[i]);
#pragma unroll
    for (int ks = 0; ks < QB / 16; ++ks) mma_o(dk, dsr[ks], dM0 + ((sn * ST_BYTES + OFF_QT + ks * 2048) >> 4));
    wgmma_commit();
  };

  for (int t = 0; t < njobs; ++t) {
    jb = Job::at((int)blockIdx.x + t * ngrid, H, A, nt);
    kmv[0] = kmn[0]; kmv[1] = kmn[1];
    if (t + 1 < njobs) load_mask(kmn, Job::at((int)blockIdx.x + (t + 1) * ngrid, H, A, nt));
#if QKB
    rrc[0] = rrn[0]; rrc[1] = rrn[1];
    if (QX && t + 1 < njobs) load_rr(Job::at((int)blockIdx.x + (t + 1) * ngrid, H, A, nt));
#endif
    mbar_wait(&kvbar[t % KVS], (t / KVS) & 1);
    auto free_kv = [&] {
      if (t + KVS < njobs) {
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(&kvfree[t % KVS]);
      }
    };
    if constexpr (!KVSS) {
      const uint32_t sk = sbase + OFF_KV + wg * 8192, sv = sk + SKV;
#pragma unroll
      for (int ks = 0; ks < DH / 16; ++ks) {
        const int rr = warp * 16 + 8 * ((lane >> 3) & 1) + (lane & 7), bb = (16 * ks + 8 * (lane >> 4)) * 2;
        ldsm_x4(kr[ks], sk + sw128(rr, bb));
        ldsm_x4(vr[ks], sv + sw128(rr, bb));
      }
      free_kv();                                                     // K and V are in registers
    }
    for (int n = kspl; n < nblocks; n += APB_KS) block(t, n);
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < DH / 2; ++i) { fence_reg(dk[i]); fence_reg(dv[i]); }
    if (APB_KS == 1) release((t + 1) * nblocks - 1);                 // the job's last stage
    if constexpr (KVSS) free_kv();
    if constexpr (APB_KS > 1) {
      // sum the splits' dK / dV: split k > 0 parks them in shared memory, split 0 adds them in split order
      float* sx = reinterpret_cast<float*>(sm + OFF_OUT + OUT_BYTES);
      constexpr int PW = DH;                                          // floats a thread parks (dk, dv)
      if (kspl > 0) {
        float* mine = sx + ((size_t)((kspl - 1) * NWG + wg) * 128 + (tid & 127)) * PW;
#pragma unroll
        for (int i = 0; i < DH / 2; ++i) { mine[i] = dk[i]; mine[DH / 2 + i] = dv[i]; }
      }
      asm volatile("bar.sync %0, %1;" :: "r"(1 + APB_KS), "r"(128 * NCW) : "memory");
      if (kspl > 0) return;
#pragma unroll
      for (int k = 1; k < APB_KS; ++k) {
        const float* o = sx + ((size_t)((k - 1) * NWG + wg) * 128 + (tid & 127)) * PW;
#pragma unroll
        for (int i = 0; i < DH / 2; ++i) { dk[i] += o[i]; dv[i] += o[DH / 2 + i]; }
      }
    }
    stage_out(jb, t);
#pragma unroll
    for (int i = 0; i < DH / 2; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
  }
  if (wt == 0) tma_store_wait_all();
  if (DBC > 1) { __syncwarp(); cluster_sync_all(); }
  if (PDLW) asm volatile("griddepcontrol.wait;" ::: "memory");
}

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "attn_qkb_host.cuh"
#include <algorithm>
#include <array>
#include <map>
#include <mutex>

namespace {
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p, "no TMA");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}
CUtensorMap tile_map(void* ptr, uint64_t rows, uint64_t cols, uint64_t stride, uint32_t bi, uint32_t bo, bool out = false) {
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {stride * (out && !OBF ? 4 : 2)};
  const cuuint32_t box[2] = {bi, bo}, elem[2] = {1, 1};
  TORCH_CHECK(encoder()(&map, out && !OBF ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, elem,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, out ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "encode failed");
  return map;
}
}  // namespace

// q (pre-scaled), k, v, dO [A*L, 768] bf16; bias [H, L, L] bf16 (log2 units); kmask; LSE, D [A, H, L].
// Writes dK, dV [A*L, 768] fp32 and ADDS dbias^T into DBT [H, L(key), L(query)] fp32 (zero it first).
void attn_dkv(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dO, torch::Tensor bias,
              c10::optional<torch::Tensor> kmask, torch::Tensor LSE, torch::Tensor Dd, torch::Tensor DK, torch::Tensor DV,
              torch::Tensor DBT) {
  const int H = bias.size(0), L = bias.size(PSB ? 2 : 1);
  const int A = q.size(0) / L;
  for (auto* t : {&q, &k, &v, &dO})
    TORCH_CHECK(t->stride(1) == 1 && t->scalar_type() == torch::kBFloat16 && t->size(1) == DM && t->size(0) == A * L, "qkv layout");
  TORCH_CHECK(bias.is_contiguous() && bias.scalar_type() == torch::kBFloat16 && bias.size(PSB ? 3 : 2) == L && H * DH == DM
              && (!PSB || (bias.dim() == 4 && bias.size(1) == A)), "bias layout");
  for (auto* t : {&DK, &DV}) TORCH_CHECK(QKB || t->dim() == 2 && t->size(0) == A * L && t->size(1) == DM &&
      t->stride(0) == BWD_ROW_STRIDE && t->stride(1) == 1 &&
      t->scalar_type() == (BWD_BF16 ? torch::kBFloat16 : torch::kFloat32), "out layout");
  TORCH_CHECK(DBT.is_contiguous() && DBT.scalar_type() == torch::kFloat32, "dbias layout");
  if constexpr (DB_PER_SAMPLE)
    TORCH_CHECK(DBT.dim() == 4 && DBT.size(0) == A && DBT.size(1) == H && DBT.size(2) == L && DBT.size(3) == L,
                "per-sample dbias must be [A,H,L,L]");
  TORCH_CHECK(L % (64 * NWG) == 0 && L % QB == 0, "shape");
  const size_t smem = 1024 + OFF_OUT + OUT_BYTES + (size_t)(APB_KS - 1) * NWG * 128 * DH * 4;   // + the splits' dK / dV scratch
  TORCH_CHECK(A % DBC == 0, "A must be a multiple of the dbias cluster");
  const bool hasm = kmask.has_value() && kmask->defined();
  auto kern = hasm ? attn_dkv_kernel<true> : attn_dkv_kernel<false>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  const int nt = L / (64 * NWG);
  auto mq = tile_map(q.data_ptr(), (uint64_t)A * L, DM, q.stride(0), QW, QB);
  auto mk = tile_map(k.data_ptr(), (uint64_t)A * L, DM, k.stride(0), QW, 64 * NWG);
  auto mv = tile_map(v.data_ptr(), (uint64_t)A * L, DM, v.stride(0), QW, 64 * NWG);
  auto mdo = tile_map(dO.data_ptr(), (uint64_t)A * L, DM, dO.stride(0), QW, QB);
  auto mb = tile_map(bias.data_ptr(), (uint64_t)H * (PSB ? A : 1) * L, L, L, 64, QB);
#if QKB   // the column blocks 1 and 2 of dqkvg
  auto mdk = tile_map(qkb_cur.dqkvg + DM, (uint64_t)A * L, DM, 4 * DM, DH, 64, true);
  auto mdv = tile_map(qkb_cur.dqkvg + 2 * DM, (uint64_t)A * L, DM, 4 * DM, DH, 64, true);
#else
  auto mdk = tile_map(DK.data_ptr(), (uint64_t)A * L, DM, DK.stride(0), DH, 64, true);
  auto mdv = tile_map(DV.data_ptr(), (uint64_t)A * L, DM, DV.stride(0), DH, 64, true);
#endif
#if QKB == 2
  auto mkx = tile_map(const_cast<__nv_bfloat16*>(qkb_cur.qkvg) + DM, (uint64_t)A * L, DM, 4 * DM, QW, 64 * NWG);
#endif
  cudaLaunchConfig_t cfg{};
  int nsm = 0;
  TORCH_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, (int)q.get_device()) == cudaSuccess, "device");
  const bool persist = PERSIST && (!DBIAS || L <= 384);            // with dbias a long pass is bound by its writes: one CTA a job is 2-3 % faster there
  cfg.gridDim = dim3(persist ? std::min(A * H * nt, nsm * BLKSM) : A * H * nt);
  cfg.blockDim = dim3(128 * NCW + PTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = DBC; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = PDLW ? 2 : 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, mq, mk, mv, mdo, mb, mdk, mdv, hasm ? kmask->data_ptr<float>() : nullptr,
                                 LSE.data_ptr<float>(), Dd.data_ptr<float>(), reinterpret_cast<float*>(DK.data_ptr()), reinterpret_cast<float*>(DV.data_ptr()),
                                 DBT.data_ptr<float>(), L, H, A, nt QKB_ARG QKB_KX_ARG) == cudaSuccess, "launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn_dkv", &attn_dkv); QKB_DEF(m); }
