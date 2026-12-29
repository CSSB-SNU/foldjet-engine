// Triangle-attention core for H100 (sm_90a), D = 32, bf16 operands, fp32 softmax and accumulation, bf16 out:
//
//   out[b,n,h,q,:] = softmax_k( scale * q[b,n,h,q,:] . k[b,n,h,k,:] + bias[b,h,q,k] ) @ v[b,n,h,k,:]
//
// q / k / v / out are in the projection layout [B, N, S, H, 32] (row (b, n, s) holds every head), the layout the module's front writes
// and its tail reads; the bias is shared by the N pair rows and arrives PRE-DIVIDED by the scale: sbias = bf16(bias / scale)
// [B, H, S, S] (masked keys -inf), which the module's front writes directly.
//
// Forward.  A CTA task = one (b, h, 128-query tile) x 2 pair rows.  The persistent grid walks tasks with the query tile fastest, then
// the head, so the CTAs running at once read the same pair rows' K / V (whole 256-byte rows, every head) through L2.  384 threads:
// warpgroup 0 = TMA producer (one thread), warpgroups 1 / 2 = consumers, queries 0-63 / 64-127 of the tile, both rows of the task.  Per
// 128-key tile j the producer stages the bias tile once (shared by the rows) and K | V of each row.  A consumer's sub-step (tile j,
// row r) has two phases:
//   G: the warpgroup's 64 x 128 bias fragment (ldmatrix) initialises a score accumulator (the H100 technique of Anthropic's opt_core
//      `triattn_m1`: no per-logit bias add), and S += Q_r K_rj^T is issued (RS wgmma: Q_r lives in registers for the whole task);
//   X: p = 2^(S * scale * log2e - m_r) with the row's running maximum as the offset m_r, raised lazily (only when a tile's maximum
//      exceeds it by more than TA_TAU = 8 log2 units; o_r and l_r are then rescaled, which is safe because they are idle during the X phase
//      of their own row), so p <= 2^8 for any spread of the logits; P rounded to bf16 in registers = the A fragment of
//      [O_r | l_r] += P [V_rj | 1] (one m64n40 RS wgmma per 16 keys: the row sums come from the tensor core, from the same bf16 P),
//      left in flight.  (An earlier version fixed m_r at the maximum of the first 32 keys and overflowed to inf / NaN when a later
//      logit exceeded it by ~126 log2 units, which trained weights do.)
// A sub-step issues its QK^T and the PV of the previous sub-step together, then runs its exponentials; nothing is in flight at a loop back
// edge.  (A second score accumulator, QK^T of y + 1 under the exponentials of y, was tried at S = 512 with Q read from shared memory to
// free the registers: bit-identical, 17-27 % slower.)
// Two forms of the offset (TA_SPEC).  Exact: the maximum of every tile, as above; the next task's first QK^T is issued ahead of this task's
// last PV and the epilogue runs under them.  Speculative (S >= TA_SPEC_MINS): the offset is the maximum of the row's first tile with a
// finite logit and stays there; a task that ends with a row sum above 2^110 is put on its CTA's list, and the CTA recomputes the listed
// tasks with the exact offset after its own tasks (the same launch).  Which tasks are recomputed depends on the data only.
#include <torch/extension.h>
#include "sm90.cuh"
using namespace sm90;

#ifndef TA_NKV
#define TA_NKV 4          // forward: K | V ring stages (one per (key tile, row))
#endif
#ifndef TA_NB
#define TA_NB 2          // forward: bias ring stages (one per key tile)
#endif
#ifndef TA_ORDER
#define TA_ORDER 2       // forward: task order, fastest first: 0 = query tile, head, row group, b; 1
                         // = query tile, row group, head, b (the CTAs running together work on ONE
                         // head: its bias [S, S] stays L2-resident across the row groups; 0 keeps the
                         // four heads of the same K / V rows together); 2 = 1 from S >= TA_ORDER1_MINS
#endif
#ifndef TA_ORDER1_MINS
#define TA_ORDER1_MINS 2048    // the bias of all heads (4 S^2 x 2 bytes) no longer fits the L2 beside the K / V rows
#endif
#ifndef TA_SPEC
#define TA_SPEC 1        // forward: 1 = speculative offset: after a row's first finite tile no maximum is taken before the exponentials;
                         // a task whose row sums end above 2^110 is recomputed exactly by the same CTA.  0 = the exact form always
#endif
#ifndef TA_SPEC_MINS
#define TA_SPEC_MINS 512 // TA_SPEC 1 from this sequence length on.  At 384 the speculative form is 6 % faster than the exact one on logits of
                         // ordinary spread, but a launch that recomputes every task takes 1.8 x the exact form's time
#endif
#ifndef TA_DYN
#define TA_DYN 1         // forward: dynamic task schedule (a global counter; the static round robin lets long launches drift apart)
#endif
namespace {
constexpr int D = 32, BM = 128, BN = 128, R = 2, NKV = TA_NKV, NB = TA_NB;
constexpr int QT = BM * D;                                 // Q tile [128 q][32], 64B swizzle (8 KiB)
constexpr int KVT = BN * D;                                // K or V tile [128 k][32], 64B swizzle (8 KiB)
constexpr int STG = 3 * KVT;                               // a K | V stage: K, V, ones (24 KiB)
constexpr int BT = BM * BN;                                // bias tile: bf16 [2 key halves][128 q][64], 128B swizzle (32 KiB)
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + (NB * BT + R * QT + NKV * STG) * 2 + 256;
static_assert(SMEM <= 232448, "one CTA per SM");
constexpr int SL_EXACT = 1 << 30, SL_END = -1, SL_FLUSH = -2;   // task slot flags (see `slot`)
constexpr float LMAX = 1.2980742146337069e33f;                   // 2^110: a speculative row sum above it is not trusted (O may have overflowed)
}  // namespace

#ifndef TA_TAU
#define TA_TAU 8.f        // forward: a tile raises a row's offset only when its maximum exceeds it by more than this many log2 units
#endif
#ifndef TA_UDIV
#define TA_UDIV 1         // forward: the task decode by host-precomputed reciprocals (see decode)
#endif
#ifndef TA_BPRE
#define TA_BPRE 4         // forward: ldmatrix x4 loads (of the 8 a bias fragment takes) of the NEXT sub-step's bias issued right after this sub-step's PV, while
                          // its QK^T and PV run; the G phase then only widens them to fp32 (the idea of colabfold-cuda #1226, "next-bias prefetch during
                          // PV", tok90.cuh @ 4b8dd07ffc322652c18e340441eca5d3dbca00a5; no code taken).  0 = every load in the G phase.  The same values: bit-identical.
                          // 4: measured best at S 128 - 768 (8: 4 - 9 % slower than none, 2 / 3 / 5 between)
#endif
// ORD1: the task order of TA_ORDER (query tile, row group, head).  SPEC: the speculative offset (the list is linked through FIX), else exact
// GATED: the gate is applied (GATE / U are read / written).  A template form because the prefetched gate rows take 16 registers, which the
// ungated form would pay for (3 % at S = 512)
template <bool SPEC, bool ORD1, bool GATED>
__global__ void __launch_bounds__(THREADS, 1) triattn_fwd_sm90(
    int N, int H, int S, int ntasks, float scl,          // scl = scale * log2(e)
    uint32_t invQT, uint32_t invNG, uint32_t invH,       // floor((2^32 - 1) / d) of S / 128, the row groups, H (see decode)
    const __grid_constant__ CUtensorMap qmap,            // q [B*N*S][H*32] bf16 (rows may sit at a
                                                         // wider stride), box (32, 128), 64B swizzle
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,            // sbias [B*H*S][S] bf16, box (64, 128), 128B swizzle
    __nv_bfloat16* __restrict__ OUT,                     // [B*N*S][H*32] contiguous, or nullptr (only U is wanted)
    float* __restrict__ LSE,                             // [B, N, H, S] base-2 log-sum-exp for the backward, or nullptr
    int* __restrict__ FLAGS,
    const __nv_bfloat16* __restrict__ GATE,              // optional gate g (rows at stride ldg, columns h
                                                         // * 32 + c): U = sigmoid(g) o bf16(O), or nullptr
    __nv_bfloat16* __restrict__ U, long ldg,             // [B*N*S][H*32] contiguous
    int* __restrict__ SCHED,                             // zeroed task counter (dynamic schedule, see TA_DYN), or nullptr: static
    int* __restrict__ FIX) {                             // [ntasks] ints (not initialised) for the fix lists of the speculative form
  const int QTILES = S / BM, NK = S / BN, NG = (N + R - 1) / R;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  // shared layout: bias ring [NB][BT] | Q [R][QT] | K | V ring [NKV][K | V | ones] | barriers
  const uint32_t sB = sa(smb), sQ = sB + NB * BT * 2, sKV = sQ + R * QT * 2, bar0 = sKV + NKV * STG * 2;
  const uint32_t qf = bar0, qe = bar0 + 8;                  // the task's Q tiles landed / count 8:
                                                            // every consumer warp holds its Q fragments
  auto kvf = [&](int s) { return bar0 + 16 + 8 * s; };     // [NKV]
  auto kve = [&](int s) { return bar0 + 16 + 8 * (NKV + s); };                // count 8: the stage's MMAs retired in every consumer warp
  auto bfu = [&](int s) { return bar0 + 16 + 8 * (2 * NKV + s); };            // [NB]
  auto bem = [&](int s) { return bar0 + 16 + 8 * (2 * NKV + NB + s); };       // count 8: every consumer warp read its bias fragments
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < NKV * KVT / 2; i += THREADS) {     // the ones blocks: bf16 pairs (1, 1)
    const int s = i / (KVT / 2), e = i % (KVT / 2);
    reinterpret_cast<uint32_t*>(smb + (sKV - sB) + (s * STG + 2 * KVT) * 2)[e] = 0x3F803F80u;
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sB));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NKV; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NKV + k, 8); }
    for (int k = 0; k < NB; ++k) { bar_init(bars + 2 + 2 * NKV + k, 1); bar_init(bars + 2 + 2 * NKV + NB + k, 8); }
    bar_init_fence();
    for (int i = 61; i < 64; ++i) reinterpret_cast<int*>(smb + (bar0 - sB))[i] = -1;                      // the fix list (below)
  }
  fence_proxy_async();                                      // the ones blocks are read by the tensor core (async proxy)
  __syncthreads();
  // task t: q tile fastest, then the head (the CTAs running together share whole K / V rows), then the row group, then b
  // (TA_UDIV: no integer division, the host-precomputed reciprocals of colabfold-cuda #1213, flash90.cuh @ 560f103a72d552ab5fd9cfd0aa9da2a266d7ce83:
  // floor(x / d) = umulhi(x + 1, floor((2^32 - 1) / d)), exact while (x + 1) d <= 2^32, which the host checks; the same tasks)
  auto decode = [&](int t, int& b, int& h, int& qt, int& g) {
#if TA_UDIV
    auto dv = [](int x, uint32_t inv) { return (int)__umulhi((uint32_t)x + 1u, inv); };
    int r = dv(t, invQT); qt = t - r * QTILES;
    if (ORD1) { const int r2 = dv(r, invNG); g = r - r2 * NG; b = dv(r2, invH); h = r2 - b * H; }
    else      { const int r2 = dv(r, invH); h = r - r2 * H; b = dv(r2, invNG); g = r2 - b * NG; }
#else
    qt = t % QTILES; int r = t / QTILES;
    if (ORD1) { g = r % NG; r /= NG; h = r % H; b = r / H; }
    else        { h = r % H; r /= H; g = r % NG; b = r / NG; }
#endif
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };   // first (b, n) row
  // the producer takes each next task (dynamic schedule: from the global counter, in launch order, so the CTAs running together stay on
  // neighbouring tasks however long the launch) and hands it to the consumers in this slot (written before the Q tiles' arrive, read after
  // its completion): a task id, with SL_EXACT when it is to be recomputed exactly, or SL_FLUSH / SL_END
  volatile int* slot = reinterpret_cast<volatile int*>(smb + (bar0 - sB) + 240);
  // the tasks of this CTA to recompute exactly: a list linked through FIX (FIX[t] = the next one), its head here (-1: empty); `pushed`: the
  // last task pushed, per task parity
  int* const pushed = reinterpret_cast<int*>(smb + (bar0 - sB) + 244);
  int* const fixhead = pushed + 2;

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
      int lt = 0, st = 0, kph = 0, bs = 0, bph = 0;
      auto run_task = [&](int t, int flag) {               // stream one task: its Q tiles, then per key tile the bias and both rows' K | V
        int b, h, qt, g; decode(t, b, h, qt, g);
        wait(qe, (lt & 1) ^ 1);
        *slot = t | flag;
        expect_tx(qf, R * QT * 2);
        for (int r = 0; r < R; ++r) load_2d(&qmap, sQ + r * QT * 2, qf, h * D, row0(b, g * R + r) + qt * BM);
        for (int j = 0; j < NK; ++j) {
          wait(bem(bs), bph ^ 1);
          expect_tx(bfu(bs), BT * 2);
          for (int hh = 0; hh < 2; ++hh) load_2d(&bmap, sB + (bs * BT + hh * BM * 64) * 2, bfu(bs), j * BN + hh * 64, (b * H + h) * S + qt * BM);
          if (++bs == NB) { bs = 0; bph ^= 1; }
          for (int r = 0; r < R; ++r) {
            wait(kve(st), kph ^ 1);
            expect_tx(kvf(st), 2 * KVT * 2);
            const int rw = row0(b, g * R + r) + j * BN;
            load_2d(&kmap, sKV + st * STG * 2, kvf(st), h * D, rw);
            load_2d(&vmap, sKV + (st * STG + KVT) * 2, kvf(st), h * D, rw);
            if (++st == NKV) { st = 0; kph ^= 1; }
          }
        }
        ++lt;
      };
      auto signal = [&](int v) {                          // a task-free phase of the Q barriers: v = SL_END or SL_FLUSH
        wait(qe, (lt & 1) ^ 1);
        *slot = v;
        arrive(qf);
        ++lt;
      };
      for (int t = blockIdx.x; t < ntasks; t = SCHED ? (int)gridDim.x + atomicAdd(SCHED, 1) : t + (int)gridDim.x) run_task(t, 0);
      if (SPEC) {                                          // the tasks of this CTA the speculative offset could not absorb: recomputed exactly
        signal(SL_FLUSH);
        wait(qe, (lt & 1) ^ 1);                            // every consumer warp finished its tasks: the list is complete
        int redo = 0;
        for (int t = *fixhead; t >= 0; ++redo) { const int nx = reinterpret_cast<volatile int*>(FIX)[t]; run_task(t, SL_EXACT); t = nx; }
        if (redo) atomicAdd(FLAGS + 1, redo);              // telemetry
      }
      signal(SL_END);
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int qrow = 64 * w + 16 * wi;               // this warp's first query row in the tile
  // ldmatrix lane geometry: matrices (rows +0 / +8) x (columns +0 / +8) of a 16 x 16 block
  const int lrow = qrow + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t qlane = sQ + lrow * D * 2, blane = sB + lrow * 128;
  const uint64_t kd0 = desc_k64(sKV), vd0 = desc_mn64(sKV + KVT * 2, KVT * 2);   // built once: a wgmma operand
                                                                                 // costs one 32-bit add (desc_off)
  // cursors: the K | V stage and bias stage the next G phase reads; the stage whose PV was issued last (released once it retired)
  int gst = 0, gph = 0, bs = 0, bph = 0, xst = 0, bad = 0;
  uint32_t qa[R][2][4];
  float o[R][20], m[R][2], nm[R][2];               // nm: -m, 0 while the row has no finite logit
  bool first[R];                                    // SPEC: a query row of this warp has seen no finite logit yet
  bool ovf = false;                                 // this task: a row sum past LMAX
  bool ex = false;                                  // this task is recomputed exactly (the row maximum of every tile)
  float s[64];                                      // the score accumulator, then the sub-step's probabilities (fp32)
  uint32_t p[32]; // the previous sub-step's P (bf16 pairs): the A fragment of its PV GEMM
  constexpr int NPRE = TA_BPRE;
  static_assert(NPRE >= 0 && NPRE <= 8, "TA_BPRE: 0 - 8");
  uint32_t bn[NPRE > 0 ? NPRE : 1][4];            // the next sub-step's first NPRE bias words (ldmatrix x4 results)
  auto bias_ld = [&](int i2, uint32_t (&r4)[4]) {
    // r4 = (row g, block 2 i2), (row g + 8, block 2 i2), (row g, block 2 i2 + 1), (row g + 8, block 2 i2 + 1)
    ldsm_x4(blane + bs * BT * 2 + (i2 >> 2) * BM * 128 + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
  };
  auto bias_release = [&]() {                    // after the last pair row read the stage
    fence_proxy_async();
    __syncwarp();                                // (an arrive does not wait for this thread's loads: the next TMA would race them)
    if (lane == 0) arrive(bem(bs));
    if (++bs == NB) { bs = 0; bph ^= 1; }
  };
  // the next sub-step's (row r) first NPRE bias loads, issued under this sub-step's products; with all 8, row R - 1 releases the stage here
  auto bias_pre = [&](int r) {
    if constexpr (NPRE > 0) {
      if (r == 0) wait(bfu(bs), bph);
#pragma unroll
      for (int i2 = 0; i2 < NPRE; ++i2) bias_ld(i2, bn[i2]);
      if (NPRE == 8 && r == R - 1) {
#pragma unroll
        for (int i2 = 0; i2 < NPRE; ++i2) fence_regs(bn[i2]);
        bias_release();
      }
    }
  };
  // G phase of (tile j, row r): bias fragment -> s, S += Q_r K^T issued and committed.  HAD: bias_pre(r) ran for it (every sub-step but a task's first)
  auto G = [&](int j, int r, auto hadTag) {
    constexpr bool had = decltype(hadTag)::value && NPRE > 0;
    if (!had && r == 0) wait(bfu(bs), bph);
#pragma unroll
    for (int i2 = 0; i2 < 8; ++i2) {
      uint32_t r4[4];
      if (had && i2 < NPRE) { const int i = i2 < NPRE ? i2 : 0; r4[0] = bn[i][0]; r4[1] = bn[i][1]; r4[2] = bn[i][2]; r4[3] = bn[i][3]; }
      else bias_ld(i2, r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s[8 * i2 + 0] = a0.x; s[8 * i2 + 1] = a0.y; s[8 * i2 + 2] = a1.x; s[8 * i2 + 3] = a1.y;
      s[8 * i2 + 4] = a2.x; s[8 * i2 + 5] = a2.y; s[8 * i2 + 6] = a3.x; s[8 * i2 + 7] = a3.y;
    }
    if (r == R - 1 && !(NPRE == 8 && had)) {
      fence_regs(s);                             // the ldmatrix data is in registers before the stage is released
      bias_release();
    }
    wait(kvf(gst), gph);
    wg_fence();
    mma_rs_n128<0>(s, qa[r][0], desc_off(kd0, gst * STG * 2), 1u);
    mma_rs_n128<0>(s, qa[r][1], desc_off(kd0, gst * STG * 2 + 32), 1u);
    wg_commit();
    if (++gst == NKV) { gst = 0; gph ^= 1; }
  };
  // PV of the previous sub-step (row r, stage xst): [O_r | l_r] += P [V | 1], issued and committed
  auto PV = [&](int r) {
#pragma unroll
    for (int kk = 0; kk < BN / 16; ++kk) {
      const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
      mma_rs_n40<1>(o[r], a, desc_off(vd0, xst * STG * 2 + kk * 1024), 1u);
    }
    wg_commit();
  };
  // after a wait that retired the PV of stage xst: release it
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) arrive(kve(xst));
    if (++xst == NKV) xst = 0;
  };
  // X phase of (tile j, row r) on s (its QK^T retired): the row offset and the exponentials, in place.  The offset is the running
  // maximum of the row, raised only when a tile's maximum exceeds it by more than TA_TAU log2 units (the lazy rescale of
  // FlashAttention-4): every p is then <= 2^TA_TAU, whatever the spread of the logits, and the first tile fixes the offset exactly.  The
  // accumulators o[r] are idle here (the PV in flight belongs to the other pair row), so a rescale is a plain multiply of o[r] and l_r.
  auto X = [&](int j, int r) {
    if (!SPEC || ex || first[r])                 // speculative form: the tile's maximum only while a row of this warp has no finite logit
    {
    float m0 = fmaxf(s[0], s[1]), m1 = fmaxf(s[2], s[3]);
#pragma unroll
    for (int i = 1; i < 16; ++i) { m0 = fmaxf(m0, fmaxf(s[4 * i], s[4 * i + 1])); m1 = fmaxf(m1, fmaxf(s[4 * i + 2], s[4 * i + 3])); }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    m0 *= scl; m1 *= scl;                         // -inf when the tile's 128 keys are all masked
    const bool u0 = m0 > m[r][0] + TA_TAU, u1 = m1 > m[r][1] + TA_TAU;     // m = -inf until a finite logit was seen
    if (__any_sync(0xffffffffu, u0 | u1)) {
      const float n0 = u0 ? m0 : m[r][0], n1 = u1 ? m1 : m[r][1];
      const float f0 = u0 ? ex2f(m[r][0] - n0) : 1.f, f1 = u1 ? ex2f(m[r][1] - n1) : 1.f;     // 2^(-inf) = 0 scales an empty sum
#pragma unroll
      for (int i = 0; i < 5; ++i) { o[r][4 * i] *= f0; o[r][4 * i + 1] *= f0; o[r][4 * i + 2] *= f1; o[r][4 * i + 3] *= f1; }
      m[r][0] = n0; m[r][1] = n1;
      nm[r][0] = n0 > -INFINITY ? -n0 : 0.f; nm[r][1] = n1 > -INFINITY ? -n1 : 0.f;     // no finite logit so far: -inf - -inf would be NaN
    }
    if (SPEC) first[r] = __any_sync(0xffffffffu, !(m[r][0] > -INFINITY) | !(m[r][1] > -INFINITY));
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float xx = fmaf(s[4 * i + e], scl, nm[r][e >> 1]);
        s[4 * i + e] = ex2f(xx);
      }
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) { p[2 * i] = PACKP(s[4 * i], s[4 * i + 1]); p[2 * i + 1] = PACKP(s[4 * i + 2], s[4 * i + 3]); }
  };
  // one pipelined sub-step (tile j, row r): QK^T of this sub-step and PV of the previous one (row 1 - r) are both issued, the
  // exponentials run while the PV executes, and nothing is left in flight at the end (ptxas cannot follow a wgmma across a loop
  // back edge and serializes them all when one is).  nxt: a next sub-step of this task (row 1 - r): its first bias loads go right behind the PV
  auto step = [&](int j, int r, bool nxt) {
    G(j, r, std::true_type{});
    PV(1 - r);
    if (nxt) bias_pre(1 - r);
    wg_wait<1>();                                // QK(j, r) retired; the PV may still run
    fence_regs(s);
    X(j, r);
    wg_wait<0>();
    fence_regs(o[0]); fence_regs(o[1]);
    release();
    pack();
  };
  // the task the consumers work on, and the next one (taken while the last sub-step of the current one is in flight)
  int lt = 0, b = 0, h = 0, qt = 0, g = 0, tcur = 0;
  // wait for the next task: false at the end of the CTA's tasks.  Its Q fragments (A of the QK^T wgmma) are loaded, two k16 blocks per pair row.
  auto take = [&]() -> bool {
    wait(qf, lt & 1);
    ++lt;
    tcur = *slot;
    if (tcur < 0) return false;
    decode(tcur & ~SL_EXACT, b, h, qt, g);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) ldsm_x4(qlane + r * QT * 2 + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[r][ks]);
#pragma unroll
    for (int r = 0; r < R; ++r) { fence_regs(qa[r][0]); fence_regs(qa[r][1]); }   // loaded before sQ is released
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(qe);
    return true;
  };
  uint4 gpre[R][2];                                 // GATED: the gate at this lane's output words of the current task, loaded under its last key tile
  // one pair row of a finished task (b0, h0, qt0, g0): O_r / l_r -> bf16 -> out (a quad transposes its 4 x 4 words so each lane stores 16
  // contiguous bytes); LSE
  auto epilogue = [&](int r, int b0, int h0, int qt0, int g0, bool exact) {
    const int n = g0 * R + r;
    if (n >= N) return;                          // a padding row: computed on row N - 1, not stored
    const float l0 = o[r][16], l1 = o[r][18];    // accumulator columns 32..39 = P 1: the row sums
    const bool big = !(l0 <= LMAX) | !(l1 <= LMAX);
    ovf |= big;
    bad |= !(l0 > 0.f) || !(l1 > 0.f) || (big && (exact || !SPEC));
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;  // a fully masked row: 0, not NaN
    const int q0 = qt0 * BM + qrow + g8;
    if (LSE != nullptr && t4 == 0) {
      float* lp = LSE + ((size_t)(b0 * N + n) * H + h0) * S + q0;
      lp[0] = (m[r][0] > -INFINITY ? m[r][0] : 0.f) + __log2f(l0);
      lp[8] = (m[r][1] > -INFINITY ? m[r][1] : 0.f) + __log2f(l1);
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float inv = half ? inv1 : inv0;
      uint32_t in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) in[i] = pack2(o[r][4 * i + 2 * half] * inv, o[r][4 * i + 2 * half + 1] * inv);
      // lane t4 holds channels 8i + 2 t4 (i = 0..3); after the transpose it holds channels 8 t4 .. 8 t4 + 7
      const uint4 outw = quad_transpose(in, lane);
      const size_t orow = (size_t)row0(b0, n) + q0 + 8 * half;
      if (OUT != nullptr) *reinterpret_cast<uint4*>(OUT + orow * (H * D) + h0 * D + 8 * t4) = outw;
      if constexpr (GATED) {
        const uint4 gv = gpre[r][half];
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w}, ow[4] = {outw.x, outw.y, outw.z, outw.w};
        uint32_t uw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gg = bf2f(gw[i]), oo = bf2f(ow[i]);
          uw[i] = pack2(oo.x / (1.f + __expf(-gg.x)), oo.y / (1.f + __expf(-gg.y)));
        }
        *reinterpret_cast<uint4*>(U + orow * (H * D) + h0 * D + 8 * t4) = make_uint4(uw[0], uw[1], uw[2], uw[3]);
      }
    }
  };
  // a finished task whose sums the speculative offset let grow past LMAX goes on the CTA's list (once: a cell per task parity holds the last
  // task pushed; the warps are at most a task apart)
  auto push = [&](int t0, int parity) {
    if (SPEC && !(t0 & SL_EXACT) && __any_sync(0xffffffffu, ovf) && lane == 0 && atomicExch(pushed + parity, t0) != t0) FIX[t0] = atomicExch(fixhead, t0);
    ovf = false;
  };
  for (;;) {
    bool have = take();
    if (have) { G(0, 0, std::false_type{}); bias_pre(1); wg_wait<0>(); fence_regs(s); }
    while (have) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int i = 0; i < 20; ++i) o[r][i] = 0.f;
        m[r][0] = m[r][1] = -INFINITY;           // no finite logit seen yet
        nm[r][0] = nm[r][1] = 0.f;
        first[r] = true;
      }
      ex = (tcur & SL_EXACT) != 0;
      X(0, 0);                                   // sub-step (0, 0): no previous PV
      pack();
      for (int j = 0; j < NK; ++j) {
        if (GATED && j == NK - 1) {              // issued here, read in the epilogue: a load there is waited for (+13-44 % on a call)
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const size_t orow = (size_t)row0(b, g * R + r) + qt * BM + qrow + g8;
#pragma unroll
            for (int half = 0; half < 2; ++half) gpre[r][half] = __ldg(reinterpret_cast<const uint4*>(GATE + (orow + 8 * half) * ldg + h * D + 8 * t4));
          }
        }
        step(j, 1, j + 1 < NK);
        if (j + 1 < NK) step(j + 1, 0, true);
      }
      const int b0 = b, h0 = h, qt0 = qt, g0 = g, t0 = tcur, par = lt & 1;
      if constexpr (!SPEC) {
        // the next task's Q fragments, bias and first QK^T are issued ahead of this task's last PV, and the epilogue of row 0 runs under both
        if (take()) {
          G(0, 0, std::false_type{});
          PV(1);
          bias_pre(1);
          wg_wait<1>();
          epilogue(0, b0, h0, qt0, g0, ex);
          wg_wait<0>();
          fence_regs(s); fence_regs(o[1]);
          release();
          epilogue(1, b0, h0, qt0, g0, ex);
          push(t0, par);
        } else {
          PV(1);
          wg_wait<0>();
          fence_regs(o[1]);
          release();
          epilogue(0, b0, h0, qt0, g0, ex);
          epilogue(1, b0, h0, qt0, g0, ex);
          push(t0, par);
          have = false;
        }
      } else {
        PV(1);                                     // the last sub-step's PV
        wg_wait<0>();
        fence_regs(o[0]); fence_regs(o[1]);
        release();
        epilogue(0, b0, h0, qt0, g0, ex);
        epilogue(1, b0, h0, qt0, g0, ex);
        push(t0, par);
        have = take();
        if (have) { G(0, 0, std::false_type{}); bias_pre(1); wg_wait<0>(); fence_regs(s); }
      }
    }
    __syncwarp();
    if (lane == 0) arrive(qe);                   // SL_FLUSH: this warp's tasks are done (SL_END: unused)
    if (tcur == SL_END) break;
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

// q, k, v [B, N, S, H, 32] bf16 (the projection layout: row (b, n, s) holds all heads; rows may sit at a common wider stride);
// sbias bf16 [B, H, S, S] contiguous = bias / scale (masked keys -inf); S % 128 == 0.
// -> (out [B, N, S, H, 32] bf16 contiguous, lse fp32 [B, N, H, S] base 2 (empty
// unless want_lse), flags int32 [2], per-device counters accumulated over
//     every call: [0] rows whose sum left (0, 3e38) -- a row with every key masked --, [1] tasks (128 queries x 2 pair rows of a head) whose row sums left the
//     speculative offset's range and which were recomputed exactly (TA_SPEC)
std::vector<torch::Tensor> triattn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor sbias, double scale, bool want_lse,
                                       c10::optional<torch::Tensor> gate, bool want_out) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && q.size(4) == D, "q [B, N, S, H, 32]");
  const long B = q.size(0), N = q.size(1), S = q.size(2), H = q.size(3);
  TORCH_CHECK(S % BM == 0 && S > 0, "S % 128 == 0");
  const long ld = q.stride(2);
  for (const auto* t : {&q, &k, &v}) {
    TORCH_CHECK(t->scalar_type() == torch::kBFloat16 && t->sizes() == q.sizes() && t->stride(4) == 1 && t->stride(3) == D &&
                t->stride(2) == ld && t->stride(1) == S * ld && t->stride(0) == N * S * ld && ld % 8 == 0 && ld >= H * D,
                "q / k / v: [B, N, S, H, 32] bf16 rows at one common stride");
  }
  TORCH_CHECK(sbias.is_cuda() && sbias.scalar_type() == torch::kBFloat16 && sbias.is_contiguous() && sbias.numel() == B * H * S * S,
              "sbias: bf16 [B, H, S, S] contiguous (bias / scale)");
  const uint64_t rows = (uint64_t)(B * N * S);
  auto m2 = [&](const torch::Tensor& t, const char* what) {
    return make_map<2>(t.data_ptr(), {(uint64_t)(H * D), rows}, {(uint64_t)ld}, {32, 128}, CU_TENSOR_MAP_SWIZZLE_64B, what); };
  CUtensorMap qm = m2(q, "q"), km = m2(k, "k"), vm = m2(v, "v");
  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)S, (uint64_t)(B * H * S)}, {(uint64_t)S}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "sbias");
  const bool has_gate = gate.has_value();
  const bool store_out = want_out || !has_gate;
  TORCH_CHECK(!has_gate || (gate->scalar_type() == torch::kBFloat16 && gate->is_cuda() && gate->sizes() == q.sizes() && gate->stride(4) == 1 &&
              gate->stride(3) == D && gate->stride(2) % 8 == 0 && gate->stride(1) == S * gate->stride(2) && gate->stride(0) == N * S * gate->stride(2)),
              "gate: [B, N, S, H, 32] bf16, rows at one stride");
  auto out = torch::empty({store_out ? B : 0, N, S, H, D}, q.options());
  auto u = torch::empty({has_gate ? B : 0, N, S, H, D}, q.options());
  auto lse = torch::empty({want_lse ? B : 0, N, H, S}, q.options().dtype(torch::kFloat32));
  auto& flags = flags_for(q.device());
  static bool attr = false;
  if (!attr) {
    for (auto k : {triattn_fwd_sm90<false, false, false>, triattn_fwd_sm90<false, true, false>, triattn_fwd_sm90<true, false, false>,
                   triattn_fwd_sm90<true, true, false>, triattn_fwd_sm90<false, false, true>, triattn_fwd_sm90<false, true, true>,
                   triattn_fwd_sm90<true, false, true>, triattn_fwd_sm90<true, true, true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  const long ntasks = B * H * ((N + R - 1) / R) * (S / BM);
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  // the dynamic schedule's counter (a zeroed int per call); a launch of a few tasks per CTA keeps the static one
  const bool dyn = TA_DYN && ntasks >= 16L * grid;
  auto sched = torch::zeros({dyn ? 1 : 0}, q.options().dtype(torch::kInt32));
  // speculative offset (TA_SPEC): the tasks it could not absorb (a logit ~110 log2 units above the row's offset) are recomputed exactly by
  // the CTA that ran them, from a list linked through `fix`
  // (S = 128: one key tile, so both forms use the same offset and nothing is recomputed; the speculative form has no task overlap, which with a
  // gate and at most two tasks per CTA costs 1 % more than it gains)
  const bool spec = TA_SPEC == 1 && (S >= TA_SPEC_MINS || (has_gate && S == BM && ntasks <= 2L * grid));
  auto fix = torch::empty({spec ? ntasks : 0}, q.options().dtype(torch::kInt32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto inv = [](long d) { return (uint32_t)(0xffffffffu / (uint32_t)d); };
  // the decode's quotients t / qtiles <= ntasks, (row groups or heads) x the rest <= ntasks: (x + 1) d <= 2^32 holds when (ntasks + 1) x max(d) does
  TORCH_CHECK((uint64_t)(ntasks + 1) * (uint64_t)std::max({S / BM, (N + R - 1) / R, H}) <= (1ull << 32), "triattn_fwd: too many tasks for the reciprocal decode");
  auto launch = [&](auto kernel, int* sch, int* fx) {
    kernel<<<grid, THREADS, SMEM, stream>>>(
      (int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), inv(S / BM), inv((N + R - 1) / R), inv(H), qm, km, vm, bm,
      store_out ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()) : nullptr, want_lse ? lse.data_ptr<float>() : nullptr, flags.data_ptr<int>(),
      has_gate ? reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr<at::BFloat16>()) : nullptr,
      has_gate ? reinterpret_cast<__nv_bfloat16*>(u.data_ptr<at::BFloat16>()) : nullptr, has_gate ? (long)gate->stride(2) : 0L, sch, fx);
  };
  int* sch = dyn ? sched.data_ptr<int>() : nullptr;
  const bool ord1 = TA_ORDER == 1 || (TA_ORDER == 2 && S >= TA_ORDER1_MINS);
  int* fx = spec ? fix.data_ptr<int>() : nullptr;
  auto pick = [&](auto gated) {
    constexpr bool G = decltype(gated)::value;
    if (spec) launch(ord1 ? triattn_fwd_sm90<true, true, G> : triattn_fwd_sm90<true, false, G>, sch, fx);
    else launch(ord1 ? triattn_fwd_sm90<false, true, G> : triattn_fwd_sm90<false, false, G>, sch, fx);
  };
  if (has_gate) pick(std::true_type{});
  else pick(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse, flags, u};
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("triattn_fwd", &triattn_fwd, "sm90 triangle-attention forward (D = 32, bf16): q/k/v/out [B, N, S, H, 32], sbias = bias / scale "
        "bf16 [B, H, S, S], optional base-2 LSE; with `gate` also u = sigmoid(gate) o out (and `out` only if want_out)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("sbias"), py::arg("scale"), py::arg("want_lse"), py::arg("gate") = py::none(),
        py::arg("want_out") = true);
}
