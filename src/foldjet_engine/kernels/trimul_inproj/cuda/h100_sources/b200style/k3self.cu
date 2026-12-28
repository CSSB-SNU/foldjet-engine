// SPDX-License-Identifier: Apache-2.0
// The D128 any-L inference K3 with self-paced warpgroups (FoldJet Engine; uses tmn_kernels.cuh / tmn_ptx.cuh, Anthropic,
// uplifting-biomolecular-modeling, Apache-2.0, see licenses/THIRD_PARTY_NOTICES.md). The arithmetic is k3.cu's, operation for operation
// (ROWPAD form, GFOLD): y is bit-identical. The schedule follows an idea of colabfold-cuda's toutg90K / tin90K (af3/src @ 147b299c; no code
// taken): no producer warpgroup, no tile shared between warpgroups.
//
//   y = x + bf16(P) sigmoid(bf16(G)),  P = rs (tri Wpf - mu up) + vp,  G = rsx (x Wgf - mux ug) + vg
//
// A CTA holds both folded weights (64 KB, loaded once) and three warpgroups; each streams 64-token tiles (64 tokens of one pair row) on its
// own: two 16 KB x stages and NTRI 16 KB tri stages. The x tile is loaded ONCE: it is the gate product's A operand, then the residual, then y is written over it
// and leaves by TMA store (k3.cu loads x twice, as operand and as residual).
#include "tmn_kernels.cuh"
#include "wgmma_n.cuh"
using namespace tmn;
using namespace tmn::sm90;
#ifndef K3S_DIAG
#define K3S_DIAG 0   // measurement builds only: 1 = no epilogue arithmetic, 2 = no MMAs, 4 = no stores, 8 = no LN_out statistics
#endif
#ifndef NWG
#define NWG 3
#endif
#ifndef NTRI
#define NTRI 1
#endif
constexpr int D = 128, H = 128, NX = 2, XB = 16384, TB = 16384;
constexpr int WGB = NX * XB + NTRI * TB, W_O = NWG * WGB, V_O = W_O + 65536, R_O = V_O + 4 * D * 4;
constexpr int BAR_O = R_O + NWG * (4 * 64 * 2 + 64 + 64 + 64) * 4;
struct Params {
  CUtensorMap tri, x, wp, wg, y;     // tri [np j][np i][H] box [64, 1, 64]; x, y [D][L j][L i] box [64, 64, 1]; weights box [64, 128]
  const float* uv; const float* xs;  // [4][D] up, vp, ug, vg; [M L][2] (mean, rstd) of LN_in
  int M, L, CJ, tiles;               // pair rows, tokens per row, 64-token chunks per row, M CJ
};
TMN_DEVI void dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }   // no-op in a grid launched without the PDL attribute
TMN_DEVI uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0,[%1];" : "=r"(v) : "r"(a)); return v; }

extern "C" __global__ void __launch_bounds__(NWG * 128, 1) mw_b200style_k3_self(__grid_constant__ const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm + W_O;                                          // [wg k0, wg k1, wp k0, wp k1] [128 n][64 k]
  float* su = reinterpret_cast<float*>(sm + V_O);
  const float* sv = su + D; const float* sug = su + 2 * D; const float* svg = su + 3 * D;
  uint64_t* xfull = reinterpret_cast<uint64_t*>(sm + BAR_O);       // [NWG][NX]
  uint64_t* tfull = xfull + NWG * NX;                              // [NWG][NTRI]
  uint64_t* wbar = tfull + NWG * NTRI;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), wiw = warp & 3;
  for (int i = tid; i < 4 * D; i += NWG * 128) su[i] = p.uv[i];
  if (tid == 0) {
    for (int s = 0; s < NWG * (NX + NTRI) + 1; ++s) mbar_init(xfull + s, 1);
    fence_barrier_init();
    tma_prefetch_desc(&p.tri); tma_prefetch_desc(&p.x); tma_prefetch_desc(&p.y); tma_prefetch_desc(&p.wp); tma_prefetch_desc(&p.wg);
    mbar_arrive_expect_tx(wbar, 65536);
    for (int c = 0; c < 2; ++c) { tma_load_2d(sW + c * 16384, &p.wg, wbar, 64 * c, 0); tma_load_2d(sW + 32768 + c * 16384, &p.wp, wbar, 64 * c, 0); }
  }
  __syncthreads();

  const bool elect = wiw == 0 && lane == 0;
  const int first = (int)blockIdx.x + wg * (int)gridDim.x, stride = NWG * (int)gridDim.x;
  const int n_iter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  uint8_t* const mine = sm + wg * WGB;
  float* const red = reinterpret_cast<float*>(sm + R_O) + wg * (4 * 64 * 2 + 3 * 64);   // [4 grp][64 tok][2] partial sums
  float* const sk = red + 4 * 64 * 2; float* const smu = sk + 64; float* const srs = smu + 64;
  auto issue_x = [&](int k) {
    const int t = first + k * stride, s = k % NX, i = t / p.CJ, j = (t % p.CJ) * 64;
    mbar_arrive_expect_tx(xfull + wg * NX + s, XB);
    tma_load_3d(mine + s * XB, &p.x, xfull + wg * NX + s, 0, j, i); tma_load_3d(mine + s * XB + 8192, &p.x, xfull + wg * NX + s, 64, j, i);
  };
  auto issue_t = [&](int k) {
    const int t = first + k * stride, s = k % NTRI, i = t / p.CJ, j = (t % p.CJ) * 64;
    uint8_t* d = mine + NX * XB + s * TB;
    mbar_arrive_expect_tx(tfull + wg * NTRI + s, TB);
    tma_load_3d(d, &p.tri, tfull + wg * NTRI + s, j, i, 0); tma_load_3d(d + 8192, &p.tri, tfull + wg * NTRI + s, j, i, 64);
  };
  if (elect) {
    for (int k = 0; k < NX && k < n_iter; ++k) issue_x(k);
  }
  const uint32_t sW_u = smem_u32(sW);
  const int rowA = 16 * wiw + (lane >> 2), rowB = rowA + 8, q2 = 2 * (lane & 3), tw = tid & 127;
  auto load_xs = [&](int k, float2& a, float2& b) {
    a = make_float2(0.f, 1.f); b = a;
    if (k >= n_iter) return;
    const int t = first + k * stride, i = t / p.CJ, j = (t % p.CJ) * 64;
    if (i < p.M && j + rowA < p.L) a = ldg64f(p.xs + 2 * ((size_t)i * p.L + j + rowA));
    if (i < p.M && j + rowB < p.L) b = ldg64f(p.xs + 2 * ((size_t)i * p.L + j + rowB));
  };
  float2 nxA, nxB;
  load_xs(0, nxA, nxB);
  // PDL: the launch before this one is the contraction (an ordinary launch: all before it is complete). It writes tri and may still read
  // freed memory y reuses; the folded weights, uv, xs and x are older, so everything above may run under its tail.
  dep_wait();
  if (elect) for (int k = 0; k < NTRI && k < n_iter; ++k) issue_t(k);
  mbar_wait(wbar, 0);
  float acc[64];
  uint32_t gp[32];

  for (int k = 0; k < n_iter; ++k) {
    const int t = first + k * stride, ci = t / p.CJ, cj = (t % p.CJ) * 64;
    const float2 xsA = nxA, xsB = nxB;
    load_xs(k + 1, nxA, nxB);
    uint8_t* const xt = mine + (k % NX) * XB;
    const uint32_t x_u = smem_u32(xt), t_u = smem_u32(mine + NX * XB + (k % NTRI) * TB);
    // ---- gate: x . Wgf^T
    mbar_wait(xfull + wg * NX + k % NX, (k / NX) & 1);
#pragma unroll
    for (int i = 0; i < 64; ++i) asm volatile("" : "=f"(acc[i]));
    fence_regs(acc); wgmma_fence();
    if constexpr ((K3S_DIAG & 2) == 0) {
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        const uint64_t da = smem_desc(x_u + 8192 * kc, 16, 1024, 1), db = smem_desc(sW_u + 16384 * kc, 16, 1024, 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) mw_mma128<0>(acc, da + 2 * q, db + 2 * q, kc > 0 || q > 0);
      }
    }
    wgmma_commit();
    if (k > 0 && k + 1 < n_iter && elect) { tma_store_wait_read<0>(); issue_x(k + 1); }        // y of tile k - 1 has left its stage
    wgmma_wait<0>(); fence_regs(acc);
    {
      const float xrA = xsA.y, xnA = -xsA.y * xsA.x, xrB = xsB.y, xnB = -xsB.y * xsB.x;
#pragma unroll
      for (int g = 0; g < 16; ++g) {
        const int c = 8 * g + q2;
        const float2 uu = *reinterpret_cast<const float2*>(sug + c), vv = *reinterpret_cast<const float2*>(svg + c);
        gp[2 * g] = pack_bf16(fmaf(xrA, acc[4 * g], fmaf(xnA, uu.x, vv.x)), fmaf(xrA, acc[4 * g + 1], fmaf(xnA, uu.y, vv.y)));
        gp[2 * g + 1] = pack_bf16(fmaf(xrB, acc[4 * g + 2], fmaf(xnB, uu.x, vv.x)), fmaf(xrB, acc[4 * g + 3], fmaf(xnB, uu.y, vv.y)));
      }
    }
    // ---- projection: tri (MN-major) . Wpf^T, the output-LN statistics from the same tile meanwhile
    mbar_wait(tfull + wg * NTRI + k % NTRI, (k / NTRI) & 1);
#pragma unroll
    for (int i = 0; i < 64; ++i) asm volatile("" : "=f"(acc[i]));
    fence_regs(acc); fence_regs(gp); wgmma_fence();
    if constexpr ((K3S_DIAG & 2) == 0) {
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        const uint64_t da = smem_desc(t_u + 8192 * kc, 16, 1024, 1), db = smem_desc(sW_u + 32768 + 16384 * kc, 16, 1024, 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) mw_mma128<1>(acc, da + 128 * q, db + 2 * q, kc > 0 || q > 0);
      }
    }
    wgmma_commit();
    float s1a = 0.f, s2a = 0.f, s1b = 0.f, s2b = 0.f, ka = 0.f, kb = 0.f;
    if constexpr ((K3S_DIAG & 8) == 0) {                           // warp wiw: channels 16 wiw .. + 15 of each chunk, tokens 2 lane, 2 lane + 1
      const uint32_t v0 = lds32(t_u + swz128(0, 4 * lane)); ka = bf16lo(v0); kb = bf16hi(v0);
#pragma unroll
      for (int kc = 0; kc < 2; ++kc)
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const uint32_t v = lds32(t_u + 8192 * kc + swz128(16 * wiw + c, 4 * lane));
          const float da = bf16lo(v) - ka, db = bf16hi(v) - kb;
          s1a += da; s2a = fmaf(da, da, s2a); s1b += db; s2b = fmaf(db, db, s2b);
        }
    }
    float* r = red + wiw * 64 * 2;
    r[4 * lane + 0] = s1a; r[4 * lane + 1] = s2a; r[4 * lane + 2] = s1b; r[4 * lane + 3] = s2b;
    if (wiw == 0) { sk[2 * lane] = ka; sk[2 * lane + 1] = kb; }
    wgmma_wait<0>(); fence_regs(acc);
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (elect && k + NTRI < n_iter) issue_t(k + NTRI);             // every warp has read the tri tile
    if (tw < 64) {
      float S1 = 0.f, S2 = 0.f;
#pragma unroll
      for (int g = 0; g < 4; ++g) { S1 += red[(g * 64 + tw) * 2]; S2 += red[(g * 64 + tw) * 2 + 1]; }
      const float m1 = S1 * (1.f / H), var = fmaxf(S2 * (1.f / H) - m1 * m1, 0.f);
      const float rs = rsqrtf(var + 1e-5f), mu = sk[tw] + m1;
      srs[tw] = rs; smu[tw] = -rs * mu;
    }
    named_bar_sync(1 + wg, 128);
    // ---- epilogue: y = x + bf16(P) sigmoid(bf16(G)) over the x tile
    const float rsA = srs[rowA], nmA = smu[rowA], rsB = srs[rowB], nmB = smu[rowB];
    if constexpr ((K3S_DIAG & 1) == 0)
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      const int c = 8 * g + q2;
      const float2 uu = *reinterpret_cast<const float2*>(su + c), vv = *reinterpret_cast<const float2*>(sv + c);
      const uint32_t ad = x_u + (c / 64) * 8192 + swz128(rowA, (c % 64) * 2), bd = x_u + (c / 64) * 8192 + swz128(rowB, (c % 64) * 2);
      const uint32_t xa = lds32(ad), xb = lds32(bd);
      const uint32_t ppa = pack_bf16(fmaf(rsA, acc[4 * g + 0], fmaf(nmA, uu.x, vv.x)), fmaf(rsA, acc[4 * g + 1], fmaf(nmA, uu.y, vv.y)));
      const uint32_t ppb = pack_bf16(fmaf(rsB, acc[4 * g + 2], fmaf(nmB, uu.x, vv.x)), fmaf(rsB, acc[4 * g + 3], fmaf(nmB, uu.y, vv.y)));
      const float ya0 = bf16lo(xa) + bf16lo(ppa) * math::sigmoid(bf16lo(gp[2 * g])), ya1 = bf16hi(xa) + bf16hi(ppa) * math::sigmoid(bf16hi(gp[2 * g]));
      const float yb0 = bf16lo(xb) + bf16lo(ppb) * math::sigmoid(bf16lo(gp[2 * g + 1])), yb1 = bf16hi(xb) + bf16hi(ppb) * math::sigmoid(bf16hi(gp[2 * g + 1]));
      sts32(ad, pack_bf16(ya0, ya1));
      sts32(bd, pack_bf16(yb0, yb1));
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (elect && (K3S_DIAG & 4) == 0) { tma_store_3d(&p.y, xt, 0, cj, ci); tma_store_3d(&p.y, xt + 8192, 64, cj, ci); tma_store_commit(); }
  }
  if (elect) tma_store_wait_all();
}
