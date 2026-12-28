// SPDX-License-Identifier: Apache-2.0
// The D128 one-direction inference K1 with self-paced warpgroups (FoldJet Engine). Built on tmn_kernels.cuh / tmn_ptx.cuh (Anthropic,
// uplifting-biomolecular-modeling, Apache-2.0; see licenses/THIRD_PARTY_NOTICES.md), whose LayerNorm, products and gate it runs in the same
// order: the planes and the LN_in statistics are bit-identical to k1_body's. The schedule follows an idea of colabfold-cuda's tin90K
// (af3/src/tin90.cuh @ 147b299c; no code taken): there is no producer warpgroup and no tile shared between warpgroups.
//
// A CTA holds the four projection weights (128 KB, loaded once) and three warpgroups; each owns two 16 KB stages and streams 64-token
// tiles (one plane row segment) through them on its own: the pair tile arrives by TMA, moves into registers (A fragments, LayerNorm there),
// and the same 16 KB then stage the tile's planes, 128 channels at a time, for one TMA store each. Two n64 accumulators: the next weight
// block multiplies under the epilogue of the current one.
#include "tmn_kernels.cuh"
using namespace tmn;
using namespace tmn::sm90;
TMN_DEVI void dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }   // no-op in a grid launched without the PDL attribute
#ifndef K1S_DIAG
#define K1S_DIAG 0   // measurement builds only: 1 = no gate arithmetic, 2 = no MMAs, 4 = no plane stores, 8 = no LayerNorm
#endif
#ifndef K1S_TRANSPOSED
#define K1S_TRANSPOSED 0   // 1 = tm_z reads the pair transposed (the incoming direction's planes in the outgoing layout)
#endif
constexpr int NWG = 3, NST = 2, STG = 16384, D = 128, H = 128, KS = 8, NBLK = 8;
using G = K1Cfg<D, H, false, 6, 32, 8, 2, 1>;                       // (the weight slot layout of k1_load_weight_slot: block b = 16 KB)
constexpr int W_O = NWG * NST * STG, GB_O = W_O + NBLK * 16384, BAR_O = GB_O + 2 * D * 4;

extern "C" __global__ void __launch_bounds__(NWG * 128, 1) mw_b200style_k1_self(__grid_constant__ const K1ParamsQ p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm + W_O;
  float* sGamma = reinterpret_cast<float*>(sm + GB_O);
  float* sBeta = sGamma + D;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + BAR_O);        // [NWG][NST]
  uint64_t* wbar = full + NWG * NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0), wiw = warp & 3;
  if (tid == 0) {
    for (int s = 0; s < NWG * NST; ++s) mbar_init(full + s, 1);
    mbar_init(wbar, 1);
    fence_barrier_init();
    tma_prefetch_desc(&p.tm_z); tma_prefetch_desc(&p.tm_ab);
    k1_prefetch_weights(p);
    mbar_arrive_expect_tx(wbar, NBLK * 16384);
    for (int b = 0; b < NBLK; ++b) k1_load_weight_slot<G>(p, sW + b * 16384, wbar, 0, b);
  }
  if (tid < D) { sGamma[tid] = p.gamma[tid]; sBeta[tid] = p.beta[tid]; }
  __syncthreads();
  // PDL: above, only the weights and the LayerNorm affine are read. The launch before this one never wrote them: the host makes the folded
  // K3 weights, keyed on all of them, before it launches K1 (h100_b200style._folded), so a write to any of them is followed by an ordinary
  // launch (the fold), which starts after that write is complete.
  dep_wait();

  const bool elect = wiw == 0 && lane == 0;
  const int NI = k_rows(p.rows, p.N);
  // worker (block, warpgroup) = block + wg grid takes tiles worker + k 3 grid: the tiles of the last round spread over all the blocks
  const int first = (int)blockIdx.x + wg * (int)gridDim.x, stride = NWG * (int)gridDim.x;
  const int n_iter = first < p.num_tiles ? (p.num_tiles - first + stride - 1) / stride : 0;
  uint8_t* const mine = sm + wg * NST * STG;
  uint64_t* const bar = full + wg * NST;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = k % NST, i = t / p.tiles_j, j = (t % p.tiles_j) * 64;
    mbar_arrive_expect_tx(bar + s, STG);
    tma_load_3d(mine + s * STG, &p.tm_z, bar + s, 0, j, i);
    tma_load_3d(mine + s * STG + 8192, &p.tm_z, bar + s, 64, j, i);
  };
  if (elect) for (int k = 0; k < NST && k < n_iter; ++k) issue(k);

  const uint32_t sW_u = smem_u32(sW);
  const int rowA = 16 * wiw + (lane >> 2), rowB = rowA + 8;         // this thread's two accumulator rows = tokens of the tile
  const int idx = lane >> 3, rr = lane & 7, chq = 8 * (idx >> 1) + rr;
  const uint32_t sts0 = (uint32_t)chq * 128 + (uint32_t)(((2 * wiw + (idx & 1)) ^ (chq & 7)) * 16), sts1 = sts0 + 16 * 128;
  const uint64_t dw = smem_desc(sW_u, 16, 1024, 1);
  const uint32_t dwlo = (uint32_t)dw, dwhi = (uint32_t)(dw >> 32);
  mbar_wait(wbar, 0);

  for (int k = 0; k < n_iter; ++k) {
    const int t = first + k * stride, s = k % NST, i = t / p.tiles_j, j0 = (t % p.tiles_j) * 64;
    uint8_t* const stg = mine + s * STG;
    const uint32_t st_u = smem_u32(stg);
    const int jA = j0 + rowA, jB = j0 + rowB;
    const bool vA = i < NI && jA < p.N, vB = i < NI && jB < p.N;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    k1_mask_rows<0>(p, vA, i, jA, vB, i, jB, mA, mB);
    mbar_wait(bar + s, (k / NST) & 1);
    uint32_t fa[KS][4];
    load_frag_bf16<KS, 8192>(fa, st_u, 16 * wiw, lane);
    LnStats st{0.f, 1.f, 0.f, 1.f};
    if constexpr ((K1S_DIAG & 8) == 0) st = ln_fragment<KS, false>(fa, sGamma, sBeta, lane, p.eps);
    if ((lane & 3) == 0) {
      if constexpr (K1S_TRANSPOSED) {                              // tile token (i, j) is pair token (j, i): the K3 reads by pair token
        if (vA) stg64f(p.stats + 2 * ((size_t)jA * p.N + i), st.mA, st.rA);
        if (vB) stg64f(p.stats + 2 * ((size_t)jB * p.N + i), st.mB, st.rB);
      } else {
        if (vA) stg64f(p.stats + 2 * ((size_t)i * p.N + jA), st.mA, st.rA);
        if (vB) stg64f(p.stats + 2 * ((size_t)i * p.N + jB), st.mB, st.rB);
      }
    }
    float acc0[32], acc1[32];
    auto product = [&](float (&ac)[32], int b) {
#pragma unroll
      for (int q = 0; q < 32; ++q) asm volatile("" : "=f"(ac[q]));      // (the first product does not read the accumulator)
      fence_regs(ac);
      wgmma_fence();
      if constexpr ((K1S_DIAG & 2) == 0) mma_group<2, KS, 0>(ac, fa, dwlo + (uint32_t)b * (16384u >> 4), dwhi);
      wgmma_commit();
    };
    auto epilogue = [&](float (&ac)[32], int b) {
      fence_regs(ac);
      if (b == 0 || b == 4) {                                      // the stage holds the pair tile (every warp must have it in registers)
        if (elect && b == 4) tma_store_wait_read<0>();             // or the first 128 channels (their store must have read it)
        named_bar_sync(1 + wg, 128);
      }
      uint32_t pk[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float vA0 = ac[4 * q], vA1 = ac[4 * q + 1], vB0 = ac[4 * q + 2], vB1 = ac[4 * q + 3];
        if constexpr ((K1S_DIAG & 1) == 0) {
          vA0 = math::gate(vA0, ac[4 * (q + 4) + 0], mA); vA1 = math::gate(vA1, ac[4 * (q + 4) + 1], mA);
          vB0 = math::gate(vB0, ac[4 * (q + 4) + 2], mB); vB1 = math::gate(vB1, ac[4 * (q + 4) + 3], mB);
          if (!vA) { vA0 = 0.f; vA1 = 0.f; }
          if (!vB) { vB0 = 0.f; vB1 = 0.f; }
        }
        pk[q][0] = pack_bf16(vA0, vA1); pk[q][1] = pack_bf16(vB0, vB1);
      }
      const uint32_t sbuf = st_u + (uint32_t)(b & 3) * 4096;
      stsm_x4_t(sbuf + sts0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
      stsm_x4_t(sbuf + sts1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
      if (b == 1 && k + 1 < n_iter && k > 0 && elect) {            // the previous tile's last store has left its stage: next tile into it
        tma_store_wait_read<0>();
        issue(k + 1);
      }
      if ((b & 3) == 3) {
        fence_proxy_async();
        named_bar_sync(1 + wg, 128);
        if (elect && (K1S_DIAG & 4) == 0) { tma_store_3d(&p.tm_ab, stg, j0, i, 128 * (b >> 2)); tma_store_commit(); }
      }
    };
    product(acc0, 0);
#pragma unroll 1
    for (int b = 0; b < NBLK; b += 2) {
      product(acc1, b + 1); wgmma_wait<1>();
      epilogue(acc0, b);
      if (b + 2 < NBLK) { product(acc0, b + 2); wgmma_wait<1>(); } else wgmma_wait<0>();
      epilogue(acc1, b + 1);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);             // (read asynchronously until the last product retired)
  }
  if (elect) tma_store_wait_all();
}
