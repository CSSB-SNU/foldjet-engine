// transition_fused_bwd_wgspec_sm90a_kernel.cu — the Transition backward pass (LayerNorm + SwiGLU expand + squeeze + residual) at D = 128, H = 4D or 2D,
// bf16 activations and weights, as ONE fused sm_90a kernel with specialised warpgroups. Same contract as transition_fused_bwd_sm90a_kernel.cu, which
// `transition_fused_sm90a.cu` keeps for small row counts and which owns the partial reduction and the role-size accessors.
// SPDX-License-Identifier: Apache-2.0
// Built on the Anthropic native v5 device primitives (`vendor/anthropic_v5/csrc/tmn_ptx.cuh` via `tmn_kernels.cuh`: TMA,
// wgmma, ldmatrix / stmatrix, mbarrier, the 128-byte swizzle and the quad reduction).  The schedule follows the two-role split
// of the B1-B4 TriMul training kernel.
//
// Contract (the engine's saved-xn + fused-residual backward, with its rounding points and multiplication order):
//   dh = bf16(dy Ws)      a = xn Wa^T, b = xn Wb^T (fp32)      sig = 1/(1 + 2^(-a log2 e))      silu = a sig
//   h  = bf16(silu b)     dA = bf16((dh b)(sig + silu(1 - sig)))      dB = bf16(dh silu)
//   dWs = dy^T h, dWa = dA^T xn, dWb = dB^T xn (fp32 sums, rounded once)      d_xn = bf16(dA Wa + dB Wb)
//   LayerNorm backward from the saved statistics (rstd, c1 = mean rstd):
//     xhat = (x - mean) rstd, wdy = gamma d_xn, dx = bf16(bf16((wdy - xhat ca - cb) rstd) + dy)
//     dgamma += d_xn xhat, dbeta += d_xn (fp32)
//
// Two CTA roles in one launch, no cluster and no cooperative launch; three warpgroups per CTA, registers split by setmaxnreg:
//   DW CTAs (8 hidden slices x DW_REPL replicas) own a 64-unit hidden slice and keep its Ws / Wa / Wb resident (48 KB).  Warpgroups 0 / 1
//     alternate over 64-row tiles: dh, [a|b], gate -> h, dA, dB in shared memory.  Warpgroup 2 holds the slice's 192 fp32 weight-gradient
//     accumulators and only issues wgmma, so the tensor core works on one tile's gradients while the next is gated.
//   DX CTAs stream all eight 64-unit hidden chunks of their 128-row tile through a two-slot TMA weight ring.  Per chunk warpgroups 0 / 1
//     (64 rows each) compute dh and the packed [a|b], form dA / dB as bf16 directly in the wgmma A-fragment registers (the m64n64 C
//     fragment IS the m64k64 A fragment, so there is no shared-memory round trip), and accumulate d_xn with an RS m64n128 over the same
//     packed [Wa; Wb] operand.  At the end of a tile they put bf16(d_xn) over the dead xn tile and go on; warpgroup 2 runs the epilogue
//     (LayerNorm backward, residual, dgamma / dbeta) behind them, a warp per row; at n = 4 all twelve warps share the last tile's.
//   The kernel is bound by the serial product -> gate -> product chain of a warpgroup, not by the L2 -> SM traffic of the operands
//   (reloading neither the weights nor the rows changes its time by < 1 %): hence the warpgroup that only accumulates and the detached
//   epilogue.  Shuffles and shared-memory loads queue behind the tensor core's operand reads, so a spill or a deep dependent chain in
//   the epilogue shows at once.
//   Only dh, a and b are recomputed (by the DW role), so the kernel executes 22 M D H FLOP against a 16 M D H minimum.  A first
//     design that avoided even that, by splitting the hidden axis over a cluster and reduce-scattering the d_xn partial sums
//     through distributed shared memory, was 2.5x slower: see README.md.
//
// Partials: `partw` is [NDW][3][64 hs][128 d] fp32 (dWa_s, dWb_s, dWs^T_s) and `dgbw` is [NDX][DXW warps][2][128] fp32
// (dgamma, dbeta) - one private row per warp, so no atomic is needed anywhere.  `reduce_partials` sums both.
#include "tmn_kernels.cuh"
#include <stdexcept>
#include <string>
using namespace tmn; using namespace tmn::sm90;

#ifndef DW_REPL
#define DW_REPL 8
#endif
#ifndef NCTA
#define NCTA 132
#endif
#ifndef MW_N
#define MW_N 4              // hidden = MW_N * D (the n of Transition(d, n))
#endif
constexpr int D_ = 128, H_ = MW_N * 128, HS = 64, NCH = H_ / HS, ROWS = 128, WGR = 64;
constexpr int NSL = H_ / HS;                                  // hidden slices (8 at n = 4)
constexpr int NDW = NSL * DW_REPL, NDX = NCTA - NDW;
static_assert(NDX > 0, "no DX CTAs left");

// ---- DW role shared memory
constexpr int W_WS = 0, W_WAB = 16384;                         // 48 KB resident slice weights: Ws_s 16 KB, then [Wa_s; Wb_s] 32 KB
constexpr int V_IN = 49152, V_INB = 32768, V_XN = 16384, V_NIN = 4;   // four 64-row inputs: dy 16 KB at +0, xn 16 KB at +16384 (column blocks of 8 KB)
constexpr int V_HDB = V_IN + V_NIN * V_INB, V_HB = 24576;             // two tiles of h, dA, dB: [64 rows][64 hs] bf16, 8 KB each
constexpr int V_BAR = V_HDB + 2 * V_HB;
// ---- DX role shared memory
constexpr int X_RING = 0, X_SLOT = 49152;                      // 2 slots: Ws_j 16 KB at +0, then [Wa_j; Wb_j] 32 KB at +16384
constexpr int X_IN = 2 * X_SLOT, X_INB = 65536, X_XN = 32768;  // per buffer: dy 32 KB, xn 32 KB (overwritten by bf16(d_xn) for the epilogue)
constexpr int X_ST = X_IN + 2 * X_INB;                         // [2 buffers][rstd, c1][128 rows] fp32
constexpr int X_GAM = X_ST + 2048;                             // gamma, fp32 [128]
constexpr int X_BAR = X_GAM + 512;
constexpr int SMEM_BYTES = 232448;
static_assert(V_BAR + 128 <= SMEM_BYTES && X_BAR + 128 <= SMEM_BYTES, "shared memory budget");
// ---- registers per thread after setmaxnreg (three warpgroups launched with 168 each)
constexpr int GREG = 136, AREG = 232;                          // DW: gate warpgroups, accumulator warpgroup
constexpr int XREG = 224, EREG = 56;                           // DX: product warpgroups (216 serialises their wgmma), epilogue warpgroup
static_assert(2 * GREG + AREG <= 504 && 2 * XREG + EREG <= 504, "register budget");
constexpr bool SHARE = MW_N == 4;                               // the last tile's epilogue over all twelve warps (at n = 2 it costs 2 % at large M)
constexpr int DXW = SHARE ? 12 : 4;                            // dgamma / dbeta partial rows per DX CTA: one per epilogue warp

TMN_DEVI float warp_sum(float x) {
#pragma unroll
  for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(0xffffffffu, x, k);
  return x;
}
#if SIGMOID_TANH                                          // the forward's form (_FWD_TUNING of fused_sm90a.py): one MUFU operation instead of two
TMN_DEVI float sigmoid_kit(float a) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a));
  return fmaf(0.5f, t, 0.5f);
}
#else
TMN_DEVI float sigmoid_kit(float a) {                 // math::sigmoid of the Anthropic kit: rcp.approx.ftz(1 + ex2.approx.ftz(-a log2 e))
  return rcpf(__fadd_rn(1.f, ex2f(__fmul_rn(-1.4426950408889634f, a))));   // (math::sigmoid); div.full is a multi-instruction sequence
}
#endif
TMN_DEVI uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
TMN_DEVI uint64_t dsc_(uint32_t addr, uint32_t lbo, uint32_t sbo) { return smem_desc(addr, lbo, sbo, 1); }
TMN_DEVI uint64_t dk64(uint32_t base, int ks) { return dsc_(base + (ks >> 2) * 8192 + (ks & 3) * 32, 16, 1024); }    // K-major over a 64-row tile
TMN_DEVI uint64_t dk128(uint32_t base, int ks) { return dsc_(base + (ks >> 2) * 16384 + (ks & 3) * 32, 16, 1024); }  // K-major over a 128-row tile
TMN_DEVI uint64_t dmn(uint32_t base, int ks, uint32_t lbo) { return dsc_(base + ks * 2048, lbo, 1024); }             // MN-major, k-step = 16 rows

// Arrivals of a thread that wrote nothing the waiter reads (a TMA issue, a tile whose reads are retired): no release fence.
TMN_DEVI void mbar_arrive_rlx(uint64_t* bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.relaxed.cluster.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(bar)) : "memory");
}
TMN_DEVI void mbar_expect_rlx(uint64_t* bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
#include "transition_wgmma.cuh"
TMN_DEVI void mma128_rs(float (&d)[64], const uint32_t (&a)[4], uint32_t desc_lo, uint32_t desc_hi, uint32_t off16, int accumulate) {
  asm volatile("{\n .reg .pred p;\n .reg .b32 lo;\n .reg .b64 dsc;\n setp.ne.b32 p, %71, 0;\n add.u32 lo, %68, %70;\n mov.b64 dsc, {lo, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, dsc, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(desc_lo), "r"(desc_hi), "r"(off16), "r"(accumulate));
}

struct BwdPar {                                 // the tensor maps stay in the grid-constant
                                                // parameter bank; Par only carries their addresses
  const CUtensorMap *dy, *xn, *ws, *wa, *wb;
  const __nv_bfloat16* x;
  const float *rstd, *c1, *gamma;
  __nv_bfloat16* dx;
  float *dgam, *dbeta, *partw;      // partw: [NDW][3][64 hs][128 d] fp32 (0 = dWa_s, 1 = dWb_s, 2 = dWs^T_s)
  float* dgbw;                      // dgbw:  [NDX][DXW warps][2][128] fp32
  int M, tiles;
};

// ============================================================================================ DW role
// Warpgroups 0 / 1: the gate stage of alternate 64-row tiles. Warpgroup 2: the 192 weight-gradient accumulators and the input refills.
struct DwBars { uint64_t w_full, in_full[V_NIN], hdb_full[2], hdb_free[2]; };
TMN_DEVI void dw_issue_in(const BwdPar& p, uint8_t* sm, DwBars* b, int repl, int i, int part) {   // local 64-row tile i, quarter part (dy, xn x 64 columns)
  const int buf = i % V_NIN, row = (repl + i * DW_REPL) * 64; uint8_t* d = sm + V_IN + buf * V_INB;
  mbar_expect_rlx(&b->in_full[buf], 8192);
  tma_load_2d(d + part * 8192, part < 2 ? p.dy : p.xn, &b->in_full[buf], (part & 1) * 64, row);
}
TMN_DEVI void dw_gate_wg(const BwdPar& p, uint8_t* sm, DwBars* b, int n_local, int wg, int warp, int lane) {
  const uint32_t su = smem_u32(sm);
  mbar_wait(&b->w_full, 0);
  for (int i = wg; i < n_local; i += 2) {
    const uint32_t inu = su + V_IN + (i % V_NIN) * V_INB, hdbu = su + V_HDB + wg * V_HB;
    mbar_wait(&b->in_full[i % V_NIN], (i / V_NIN) & 1);
    float acc[32], AB[64];
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
#pragma unroll
    for (int e = 0; e < 64; ++e) AB[e] = 0.f;
    fence_regs(acc); fence_regs(AB); wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) mma64<0, 1>(acc, dk64(inu, ks), dmn(su + W_WS, ks, 16), ks > 0);
    wgmma_commit();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) mma128<0, 0>(AB, dk64(inu + V_XN, ks), dk128(su + W_WAB, ks), ks > 0);
    wgmma_commit();
    wgmma_wait<1>(); fence_regs(acc);
    uint32_t dhp[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) dhp[e] = pack_bf16(acc[2 * e], acc[2 * e + 1]);
    wgmma_wait<0>(); fence_regs(AB);
    if (i >= 2) mbar_wait(&b->hdb_free[wg], ((i >> 1) - 1) & 1);

    {
      const int m = lane >> 3, row = 16 * warp + 8 * (m & 1) + (lane & 7);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t hp[4], dap[4], dbp[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int e = 4 * j + q;
          const float a0 = AB[4 * (e >> 1) + 2 * (e & 1)], a1 = AB[4 * (e >> 1) + 2 * (e & 1) + 1];
          const float b0 = AB[4 * ((e >> 1) + 8) + 2 * (e & 1)], b1 = AB[4 * ((e >> 1) + 8) + 2 * (e & 1) + 1];
          const float g0 = bf16lo(dhp[e]), g1 = bf16hi(dhp[e]);
          const float s0 = sigmoid_kit(a0), s1 = sigmoid_kit(a1), l0 = a0 * s0, l1 = a1 * s1;
          hp[q] = pack_bf16(l0 * b0, l1 * b1);
          dap[q] = pack_bf16((g0 * b0) * (s0 + l0 * (1.f - s0)), (g1 * b1) * (s1 + l1 * (1.f - s1)));
          dbp[q] = pack_bf16(g0 * l0, g1 * l1);
        }
        const uint32_t off = swz128((uint32_t)row, (uint32_t)((2 * j + (m >> 1)) * 16));
        stsm_x4(hdbu + off, hp[0], hp[1], hp[2], hp[3]);
        stsm_x4(hdbu + 8192 + off, dap[0], dap[1], dap[2], dap[3]);
        stsm_x4(hdbu + 16384 + off, dbp[0], dbp[1], dbp[2], dbp[3]);
      }
    }
    fence_proxy_async(); __syncwarp();
    if (lane == 0) mbar_arrive(&b->hdb_full[wg]);
  }
}
TMN_DEVI void dw_grad_wg(const BwdPar& p, uint8_t* sm, DwBars* b, int n_local, int cta, int wtid, int warp, int lane) {
  const uint32_t su = smem_u32(sm);
  const int slice = cta % NSL, repl = cta / NSL;
  if (wtid == 0) {
    mbar_expect_rlx(&b->w_full, 49152);
    tma_load_2d(sm + W_WS, p.ws, &b->w_full, slice * HS, 0);
#pragma unroll
    for (int c = 0; c < 2; ++c) {                                     // [Wa_s; Wb_s] as [128 n][128 d]: 2 column blocks of 16 KB
      tma_load_2d(sm + W_WAB + c * 16384, p.wa, &b->w_full, c * 64, slice * HS);
      tma_load_2d(sm + W_WAB + c * 16384 + 8192, p.wb, &b->w_full, c * 64, slice * HS);
    }
  }
  if (lane == 0) {
    for (int i = 0; i < V_NIN && i < n_local; ++i) dw_issue_in(p, sm, b, repl, i, warp);
  }
  float dA[64], dB[64], dS[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) { dA[e] = 0.f; dB[e] = 0.f; dS[e] = 0.f; }

  for (int i = 0; i < n_local; ++i) {
    const uint32_t inu = su + V_IN + (i % V_NIN) * V_INB, hdbu = su + V_HDB + (i & 1) * V_HB;
    mbar_wait(&b->hdb_full[i & 1], (i >> 1) & 1);
    fence_regs(dA); fence_regs(dB); fence_regs(dS); wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma128<1, 1>(dA, dmn(hdbu + 8192, ks, 16), dmn(inu + V_XN, ks, 8192), 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma128<1, 1>(dB, dmn(hdbu + 16384, ks, 16), dmn(inu + V_XN, ks, 8192), 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma128<1, 1>(dS, dmn(hdbu, ks, 16), dmn(inu, ks, 8192), 1);
    wgmma_commit();
    if (lane == 0 && i > 0 && i - 1 + V_NIN < n_local) dw_issue_in(p, sm, b, repl, i - 1 + V_NIN, warp);   // into tile i - 1's slot, behind this tile's products

    wgmma_wait<0>();
    if (wtid == 0) mbar_arrive_rlx(&b->hdb_free[i & 1]);                 // tile i's h, dA, dB are free
  }
  wgmma_wait<0>(); fence_regs(dA); fence_regs(dB); fence_regs(dS);
  // ---- fp32 partials of this CTA
  float* base = p.partw + (size_t)cta * 3 * HS * D_;
  const int r0 = 16 * warp + (lane >> 2);
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const int c = 8 * g + 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float* q = base + (r0 + 8 * h) * D_ + c;
      stg64f(q, dA[4 * g + 2 * h], dA[4 * g + 2 * h + 1]);
      stg64f(q + HS * D_, dB[4 * g + 2 * h], dB[4 * g + 2 * h + 1]);
      stg64f(q + 2 * HS * D_, dS[4 * g + 2 * h], dS[4 * g + 2 * h + 1]);
    }
  }
}

// ============================================================================================ DX role
// Warpgroups 0 / 1: the per-chunk products and the gate, the weight ring's refills, bf16(d_xn) at the end of a tile. Warpgroup 2: the epilogue and the
// input refills.
TMN_DEVI void bulk_load(void* dst, const void* src, uint64_t* bar, uint32_t bytes) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
struct DxBars { uint64_t w_full[2], w_free[2], in_full[2], in_free[2], ab_done[2], dn_full[2]; };
TMN_DEVI void dx_issue_in(const BwdPar& p, uint8_t* sm, DxBars* b, int cta, int i) {
  const int buf = i & 1, row = (cta + i * NDX) * ROWS; uint8_t* d = sm + X_IN + buf * X_INB;
  mbar_expect_rlx(&b->in_full[buf], 65536 + 1024);
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p.x + (size_t)row * D_), "r"(ROWS * D_ * 2) : "memory");   // x: read row by row by the epilogue
  bulk_load(sm + X_ST + buf * 1024, p.rstd + row, &b->in_full[buf], 512);
  bulk_load(sm + X_ST + buf * 1024 + 512, p.c1 + row, &b->in_full[buf], 512);
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      tma_load_2d(d + c * 16384 + h * 8192, p.dy, &b->in_full[buf], c * 64, row + h * 64);
      tma_load_2d(d + X_XN + c * 16384 + h * 8192, p.xn, &b->in_full[buf], c * 64, row + h * 64);
    }
}
// Weight chunk seq into slot seq & 1, split over three warps of the issuing warpgroup (w_full counts three arrivals).
TMN_DEVI void dx_issue_w(const BwdPar& p, uint8_t* sm, DxBars* b, uint32_t seq, int part) {
  const int s = seq & 1, j = (int)(seq % NCH); uint8_t* d = sm + X_RING + s * X_SLOT;
  if (part == 3) return;
  mbar_expect_rlx(&b->w_full[s], 16384);
  if (part == 2) { tma_load_2d(d, p.ws, &b->w_full[s], j * HS, 0); return; }
  tma_load_2d(d + 16384 + part * 16384, p.wa, &b->w_full[s], part * 64, j * HS);
  tma_load_2d(d + 16384 + part * 16384 + 8192, p.wb, &b->w_full[s], part * 64, j * HS);
}
// Epilogue of tile i, rows first, first + STRIDE, ..: LayerNorm backward + residual, a warp per row, four columns per lane; dgamma / dbeta add to the
// warp's running sums dg / db.  STRIDE 12 (every warp of the CTA, the last tile) does not divide the tile: rows past the end repeat row 127, count zero.
template <int STRIDE, int NR> TMN_DEVI void dx_epilogue(const BwdPar& p, uint8_t* sm, DxBars* b, int cta, int i, int first, int lane, float (&dg)[4], float (&db)[4]) {
  const int c = 4 * lane, buf = i & 1; const size_t trow = (size_t)(cta + i * NDX) * ROWS;
  const uint32_t su = smem_u32(sm), cb = (uint32_t)(c & 63) * 2, stb = su + X_ST + buf * 1024;
  const uint32_t dyb = su + X_IN + buf * X_INB + (uint32_t)(c >> 6) * 16384, dnb = dyb + X_XN;
  const float* gam = reinterpret_cast<const float*>(sm + X_GAM);
  uint2 q[NR];                                                 // x of the next two rows, loaded one iteration ahead (from L2: prefetched with the tile)
  auto fetch = [&](int r) {
    _Pragma("unroll")
    for (int k = 0; k < NR; ++k) q[k] = *reinterpret_cast<const uint2*>(p.x + (trow + min(r + STRIDE * k, ROWS - 1)) * D_ + c);
  };
  fetch(first);
  mbar_wait(&b->dn_full[buf], (i >> 1) & 1);
  for (int r = first; r < ROWS; r += STRIDE * NR) {
    uint2 xv[NR];
#pragma unroll
    for (int k = 0; k < NR; ++k) xv[k] = q[k];
    fetch(r + STRIDE * NR);
#pragma unroll
    for (int k = 0; k < NR; ++k) {
      const int rr = ROWS % STRIDE ? min(r + STRIDE * k, ROWS - 1) : r + STRIDE * k;
      const float live = ROWS % STRIDE && r + STRIDE * k >= ROWS ? 0.f : 1.f;
      const float R = __uint_as_float(lds32(stb + 4 * rr)), off1 = __uint_as_float(lds32(stb + 512 + 4 * rr));
      const uint32_t off = swz128((uint32_t)rr, cb);
      const float2 dnf = lds64f(dnb + off), dyf = lds64f(dyb + off);
      const uint32_t dn[2] = {__float_as_uint(dnf.x), __float_as_uint(dnf.y)}, dy[2] = {__float_as_uint(dyf.x), __float_as_uint(dyf.y)}, xw[2] = {xv[k].x, xv[k].y};
      float xh[4], w[4], ca = 0.f, cbt = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float n = (e & 1) ? bf16hi(dn[e >> 1]) : bf16lo(dn[e >> 1]), x = (e & 1) ? bf16hi(xw[e >> 1]) : bf16lo(xw[e >> 1]);
        xh[e] = fmaf(x, R, -off1); w[e] = gam[c + e] * n; ca += xh[e] * w[e]; cbt += w[e]; dg[e] += live * n * xh[e]; db[e] += live * n;
      }
      ca = warp_sum(ca) * (1.f / D_); cbt = warp_sum(cbt) * (1.f / D_);
      uint2 o;
      const uint32_t o0 = pack_bf16((w[0] - (xh[0] * ca + cbt)) * R, (w[1] - (xh[1] * ca + cbt)) * R);
      const uint32_t o1 = pack_bf16((w[2] - (xh[2] * ca + cbt)) * R, (w[3] - (xh[3] * ca + cbt)) * R);
      o.x = pack_bf16(bf16lo(o0) + bf16lo(dy[0]), bf16hi(o0) + bf16hi(dy[0]));
      o.y = pack_bf16(bf16lo(o1) + bf16lo(dy[1]), bf16hi(o1) + bf16hi(dy[1]));
      *reinterpret_cast<uint2*>(p.dx + (trow + rr) * D_ + c) = o;
    }
  }
}
TMN_DEVI void dx_store_affine(const BwdPar& p, int cta, int row, int lane, const float (&dg)[4], const float (&db)[4]) {    // this warp's private row
  float* dgw = p.dgbw + ((size_t)cta * DXW + row) * 256 + 4 * lane;
#pragma unroll
  for (int e = 0; e < 4; ++e) { dgw[e] = dg[e]; dgw[128 + e] = db[e]; }
}
TMN_DEVI void dx_mma_wg(const BwdPar& p, uint8_t* sm, DxBars* b, int n_local, int cta, int wg, int wtid, int warp, int lane) {
  const uint32_t su = smem_u32(sm);
  const uint32_t wmax = (uint32_t)n_local * NCH;
  uint32_t wseq = 0;
  // Chunk wseq - 1 is retired by this warpgroup. The warpgroup of the slot's parity refills it once both have retired it: at once if the other
  // one is ahead, else after this chunk's gate.
  bool owe = false;
  auto refill = [&](bool block) {
    if (!owe) return;
    const int s = (int)((wseq - 1) & 1); const uint32_t ph = ((wseq - 1) >> 1) & 1;
    if (block) mbar_wait(&b->w_free[s], ph); else if (!mbar_try_wait(&b->w_free[s], ph)) return;
    dx_issue_w(p, sm, b, wseq + 1, warp); owe = false;
  };
  auto retire = [&]() {
    if (wtid == 0) mbar_arrive_rlx(&b->w_free[(wseq - 1) & 1]);
    owe = lane == 0 && ((wseq - 1) & 1) == (uint32_t)wg && wseq + 1 < wmax;
    refill(false);
  };
  for (int i = 0; i < n_local; ++i) {
    const int buf = i & 1;
    const uint32_t inu = su + X_IN + buf * X_INB;
    mbar_wait(&b->in_full[buf], (i >> 1) & 1);
    float acc2[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc2[e] = 0.f;
    for (int j = 0; j < NCH; ++j, ++wseq) {
      const int s = (int)(wseq & 1);
      const uint32_t slot = su + X_RING + s * X_SLOT;
      mbar_wait(&b->w_full[s], (wseq >> 1) & 1);
      float acc[32], AB[64];
#pragma unroll
      for (int e = 0; e < 32; ++e) acc[e] = 0.f;
#pragma unroll
      for (int e = 0; e < 64; ++e) AB[e] = 0.f;
      fence_regs(acc); fence_regs(AB); fence_regs(acc2); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) mma64<0, 1>(acc, dk128(inu + wg * 8192, ks), dmn(slot, ks, 16), ks > 0);
      wgmma_commit();
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) mma128<0, 0>(AB, dk128(inu + X_XN + wg * 8192, ks), dk128(slot + 16384, ks), ks > 0);
      wgmma_commit();
      wgmma_wait<1>(); fence_regs(acc); fence_regs(acc2);           // also retires the previous chunk's d_xn update
      if (j > 0) retire();
      uint32_t dhp[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) dhp[e] = pack_bf16(acc[2 * e], acc[2 * e + 1]);
      wgmma_wait<0>(); fence_regs(AB);
      refill(false);
      if (j == NCH - 1 && wtid == 0) mbar_arrive_rlx(&b->ab_done[buf]);        // this warpgroup is done with the buffer's xn
      uint32_t fab[8][4];                       // [dA | dB] as one m64k128 A fragment: k-steps 0..3 are dA, 4..7 are dB
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int e0 = 4 * g, ks = g >> 1, o = (g & 1) ? 2 : 0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float a0 = AB[e0 + 2 * r], a1 = AB[e0 + 2 * r + 1];
          const float b0 = AB[e0 + 32 + 2 * r], b1 = AB[e0 + 32 + 2 * r + 1];
          const float g0 = bf16lo(dhp[2 * g + r]), g1 = bf16hi(dhp[2 * g + r]);
          const float s0 = sigmoid_kit(a0), s1 = sigmoid_kit(a1), l0 = a0 * s0, l1 = a1 * s1;
          fab[ks][o + r] = pack_bf16((g0 * b0) * (s0 + l0 * (1.f - s0)), (g1 * b1) * (s1 + l1 * (1.f - s1)));
          fab[ks + 4][o + r] = pack_bf16(g0 * l0, g1 * l1);
        }
      }
      fence_regs(acc2); wgmma_fence();
      {
        const uint64_t bd = dsc_(slot + 16384, 16384, 1024);             // the packed tile is [K = 128][N = 128] for this product
        const uint32_t blo = (uint32_t)bd, bhi = (uint32_t)(bd >> 32);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) mma128_rs(acc2, fab[ks], blo, bhi, (uint32_t)(ks * 2048) >> 4, 1);
      }
      wgmma_commit();
      refill(true);
    }
    wgmma_wait<0>(); fence_regs(acc2);
    retire();
    mbar_wait(&b->ab_done[buf], (i >> 1) & 1);
    {                                                       // bf16(d_xn), rounded once, over the dead xn tile
      const int m = lane >> 3, row = wg * WGR + 16 * warp + 8 * (m & 1) + (lane & 7);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { const int e = 4 * j + q, k = 4 * (e >> 1) + 2 * (e & 1); v[q] = pack_bf16(acc2[k], acc2[k + 1]); }
        stsm_x4(inu + X_XN + (j >> 2) * 16384 + swz128((uint32_t)row, (uint32_t)((2 * (j & 3) + (m >> 1)) * 16)), v[0], v[1], v[2], v[3]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&b->dn_full[buf]);
    refill(true);
  }
  if constexpr (!SHARE) return;
  // ---- the last tile's epilogue is all that is left: these warps take their share of it
  float dg[4], db[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) { dg[e] = 0.f; db[e] = 0.f; }
  if (n_local > 0) dx_epilogue<12, 1>(p, sm, b, cta, n_local - 1, 4 + 4 * wg + warp, lane, dg, db);
  dx_store_affine(p, cta, 4 + 4 * wg + warp, lane, dg, db);
}
TMN_DEVI void dx_tail_wg(const BwdPar& p, uint8_t* sm, DxBars* b, int n_local, int cta, int warp, int lane) {
  if (lane == 0) for (uint32_t q = 0; q < 2 && q < (uint32_t)n_local * NCH; ++q) dx_issue_w(p, sm, b, q, warp);
  if (warp == 0 && lane == 0) for (int i = 0; i < 2 && i < n_local; ++i) dx_issue_in(p, sm, b, cta, i);
  float dg[4], db[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) { dg[e] = 0.f; db[e] = 0.f; }
  for (int i = 0; i < n_local - SHARE; ++i) {
    dx_epilogue<4, 2>(p, sm, b, cta, i, warp, lane, dg, db);
    __syncwarp();
    if (lane == 0) mbar_arrive(&b->in_free[i & 1]);
    if (warp == 0 && lane == 0 && i + 2 < n_local) { mbar_wait(&b->in_free[i & 1], (i >> 1) & 1); dx_issue_in(p, sm, b, cta, i + 2); }
  }
  if (SHARE && n_local > 0) dx_epilogue<12, 1>(p, sm, b, cta, n_local - 1, warp, lane, dg, db);
  dx_store_affine(p, cta, warp, lane, dg, db);
}

extern "C" __global__ void __launch_bounds__(384, 1)
transition_bwd_fused_wgspec(const __grid_constant__ CUtensorMap mdy, const __grid_constant__ CUtensorMap mxn, const __nv_bfloat16* __restrict__ x,
                 const __grid_constant__ CUtensorMap mws, const __grid_constant__ CUtensorMap mwa, const __grid_constant__ CUtensorMap mwb,
                 const float* __restrict__ rstd, const float* __restrict__ c1, const float* __restrict__ gamma,
                 __nv_bfloat16* __restrict__ dx, float* __restrict__ dgam, float* __restrict__ dbeta, float* __restrict__ partw,
                 float* __restrict__ dgbw, int M, int tiles) {
  const BwdPar p{&mdy, &mxn, &mws, &mwa, &mwb, x, rstd, c1, gamma, dx, dgam, dbeta, partw, dgbw, M, tiles};
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);     // warp-uniform by construction: ptxas budgets each side of a setmaxnreg split by its value
  if (blockIdx.x < NDW) {
    DwBars* b = reinterpret_cast<DwBars*>(sm + V_BAR);
    const int cta = blockIdx.x, repl = cta / NSL, t2 = 2 * tiles, n_local = t2 > repl ? (t2 - repl + DW_REPL - 1) / DW_REPL : 0;
    if (tid == 0) {
      mbar_init(&b->w_full, 1);
      for (int k = 0; k < V_NIN; ++k) mbar_init(&b->in_full[k], 4);
      for (int k = 0; k < 2; ++k) { mbar_init(&b->hdb_full[k], 4); mbar_init(&b->hdb_free[k], 1); }
      fence_barrier_init();
    }
    __syncthreads();
    if (wg < 2) { setmaxnreg_dec<GREG>(); dw_gate_wg(p, sm, b, n_local, wg, warp, lane); return; }
    setmaxnreg_inc<AREG>();
    dw_grad_wg(p, sm, b, n_local, cta, wtid, warp, lane);
    return;
  }
  DxBars* b = reinterpret_cast<DxBars*>(sm + X_BAR);
  const int cta = blockIdx.x - NDW, n_local = tiles > cta ? (tiles - cta + NDX - 1) / NDX : 0;
  if (tid == 0) {
    for (int k = 0; k < 2; ++k) {
      mbar_init(&b->w_full[k], 3); mbar_init(&b->w_free[k], 2); mbar_init(&b->in_full[k], 1); mbar_init(&b->in_free[k], 4);
      mbar_init(&b->ab_done[k], 2); mbar_init(&b->dn_full[k], 8);
    }
    fence_barrier_init();
  }
  if (tid < 128) reinterpret_cast<float*>(sm + X_GAM)[tid] = gamma[tid];
  __syncthreads();
  if (wg == 2) { setmaxnreg_dec<EREG>(); dx_tail_wg(p, sm, b, n_local, cta, warp, lane); return; }
  setmaxnreg_inc<XREG>();
  dx_mma_wg(p, sm, b, n_local, cta, wg, wtid, warp, lane);
}

int transition_fused_bwd_wgspec_affine_rows() { return NDX * DXW; }

void transition_fused_bwd_wgspec_launch(
    const CUtensorMap& mdy, const CUtensorMap& mxn, const __nv_bfloat16* x,
    const CUtensorMap& mws, const CUtensorMap& mwa, const CUtensorMap& mwb,
    const float* rstd, const float* c1, const float* gamma,
    __nv_bfloat16* dx, float* dgam, float* dbeta, float* partw, float* dgbw,
    int M, int tiles, cudaStream_t stream) {
  static const bool ready = [] {
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(transition_bwd_fused_wgspec),
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("transition_bwd_fused_wgspec smem opt-in: ") + cudaGetErrorString(e));
    return true;
  }();
  (void)ready;
  transition_bwd_fused_wgspec<<<NCTA, 384, SMEM_BYTES, stream>>>(
      mdy, mxn, x, mws, mwa, mwb, rstd, c1, gamma, dx, dgam, dbeta, partw, dgbw, M, tiles);
}
