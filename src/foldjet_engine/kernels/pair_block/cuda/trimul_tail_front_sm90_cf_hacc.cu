// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/tout90.cuh:toutGin90K (with LayTG,
// ParamsTG and the helpers of cf_helpers.cuh).  Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per
// docs/credits-colabfold-cuda.md.
//
// PairformerBlock boundary kernel for H100 (sm_90a), d_pair 128, 4 heads x 32: the triangle multiplication's TAIL and the starting node's
// TriangleAttention FRONT in one kernel:
//   y         = bf16( x + (LN_out(tri) Wo^T) o sigmoid(LN_in(x) Wg^T) )
//   q | k | v = fp16( LN(y) [Wq; Wk; Wv]^T ),  bias = fp16( LN(y) Wb^T sqrt(32) )
// Every LayerNorm affine is folded into the fp16 weight after it (host side, pair_block/cuda/__init__.py): the output and gate folds leave a bias
// vector, the front's fold is cf's zero-sum one ((z + 1/4) W' = z (g W) + b W, W' = g W + (4 b.W - sum g W) / 128).
//
// Changed against cf's plain 16-bit form (toutGin90K<false, false, 3, false, true>: fp32 accumulation, no FP8, no bit trimming):
//   - specialised to that form by hand; every fp8 / e4m3 / HACC / KVRND / V8T / K8T / Blk32K / edge-tile branch is removed;
//   - y goes to its own buffer (cf updates the pair in place; a module does not write its input); B samples (rows b L + i);
//   - q, k, v are three tensors, not one [.., 512]; the bias carries the engine's scale (sqrt(32), cf: log2 e), its key mask and its clamp;
//   - of cf's two spellings of the gate and the residual, the fp16 gate with the fp32 residual (cf's default, one bf16x2 fma, has the larger error).
// OPT-IN APPROXIMATE FORM (batch 5, agent e4; pair_block.cuda.HACC_TG, environment FOLDJET_ENGINE_CF_HACC_TG, default 0: never built or launched):
// cf's HACC arm of toutGin90K (AF3_TG_HACC, level 2: tout90.cuh:3280 / 3502 / 3517; the kernel body at tout90.cuh:1287): the gate, out-projection,
// Q, K, V and bias products accumulated in fp16 (tgChainRS128h; cf's bias rides in the K chain, m64n136k16.f16, here m64n8k16.f16), and cf's
// residual: u = acc + b_out (f16), d = u o gate (f16), y = bf16(d) + x (bf16x2 add). Everything else as trimul_tail_front_sm90_cf.cu.
#include <torch/extension.h>
#include "sm90.cuh"
#include "_pdl.cuh"
#include "cf_hacc_helpers.cuh"

namespace cfpb {
struct LayTG {
  static constexpr int R = 2, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O = R * STG;              // 65,536
  static constexpr int WG_O = WO_O + 32768;         // 98,304
  static constexpr int WQKV_O = WG_O + 32768;       // 131,072 (96 KB = 2 k-chunks x 3 x 16 KB)
  static constexpr int WB_O = WQKV_O + 98304;       // 229,376 (2 KB = 2 k-chunks x 1 KB, m64n8k16)
  static constexpr int BAR_O = WB_O + 2048;         // 231,424
  static constexpr int FB_O = BAR_O + 64;           // the folded biases: the output's f32 [128], then the gate's 0.5 x bias [64] pairs
  static constexpr int SMEM = FB_O + 768;           // 232,256 <= 232,448
  static constexpr int NTHR = R * 128;
};
static_assert(LayTG::SMEM <= 232448, "toutGin90 shared memory");

struct ParamsTG {
  CUtensorMap mprod, mp, my, mwo, mwg, mwqkv, mwb, mq, mk, mv;
  const float *bc, *bi;                             // the folded output and gate biases [128]
  const bool* mask;                                 // [B][L] or nullptr
  half* bias;                                       // [B][4][L][L]
  int L, bodyCols, tiles;
  float inv_scale;
};

// LayerNorm statistics of rows A (words 0, 2) and B (words 1, 3): mean and 1 / sqrt(var + eps)
TR90_DEVI void lnStats(const uint32_t (&w)[KS][4], float sa, float sb, float va, float vb, float& mA, float& mB, float& rA, float& rB) {
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  mA = sa * (1.f / C); mB = sb * (1.f / C);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / C)), 0.f) + 1e-5f);
  rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / C)), 0.f) + 1e-5f);
}
TR90_DEVI void accStats(const uint32_t (&w)[4], float& sa, float& sb, float& va, float& vb) {
  const float a0 = zs::lo(w[0]), a1 = zs::hi(w[0]), a2 = zs::lo(w[2]), a3 = zs::hi(w[2]);
  const float b0 = zs::lo(w[1]), b1 = zs::hi(w[1]), b2 = zs::lo(w[3]), b3 = zs::hi(w[3]);
  sa += (a0 + a1) + (a2 + a3);
  va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
  sb += (b0 + b1) + (b2 + b3);
  vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
}
// (x - mean) / sd + shift, packed fp16 in place
TR90_DEVI void lnPack(uint32_t (&w)[KS][4], float rA, float mArA, float rB, float mBrB) {
  using tr90::packH;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    w[ks][0] = packH(fmaf(zs::lo(w[ks][0]), rA, mArA), fmaf(zs::hi(w[ks][0]), rA, mArA));
    w[ks][1] = packH(fmaf(zs::lo(w[ks][1]), rB, mBrB), fmaf(zs::hi(w[ks][1]), rB, mBrB));
    w[ks][2] = packH(fmaf(zs::lo(w[ks][2]), rA, mArA), fmaf(zs::hi(w[ks][2]), rA, mArA));
    w[ks][3] = packH(fmaf(zs::lo(w[ks][3]), rB, mBrB), fmaf(zs::hi(w[ks][3]), rB, mBrB));
  }
}
}  // namespace cfpb

__global__ void __launch_bounds__(cfpb::LayTG::NTHR, 1) trimul_tail_front_sm90_cf_hacc(const __grid_constant__ cfpb::ParamsTG p) {
  using namespace cfpb;
  using namespace tr90;
  constexpr int R = 2, WS = 3 * 16384;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LayTG::WO_O;
  uint8_t* sWg = smem + LayTG::WG_O;
  uint8_t* sWqkv = smem + LayTG::WQKV_O;
  uint8_t* sWb = smem + LayTG::WB_O;
  uint64_t* fullP = reinterpret_cast<uint64_t*>(smem + LayTG::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarG = fullProd + R;
  uint64_t* wBarO = wBarG + 1;
  uint64_t* wBarQ = wBarO + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  float* sOb = reinterpret_cast<float*>(smem + LayTG::FB_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(smem + LayTG::FB_O + 512);
  if (tid < C) sOb[tid] = p.bc[tid];
  else if (tid < C + 64) {
    const int c = 2 * (tid - C);
    sGb[c / 2] = packH(0.5f * p.bi[c], 0.5f * p.bi[c + 1]);
  }
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.my, &p.mwo, &p.mwg, &p.mq, &p.mk, &p.mv);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarG, 1); barInit(wBarO, 1); barInit(wBarQ, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarG, 32768);
    tma3(su(sWg), &p.mwg, wBarG, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBarG, 64, 0);
    barExpect(wBarO, 32768);
    tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    barExpect(wBarQ, 98304 + 2048);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < 3; ++b) tma3(su(sWqkv) + kc * WS + b * 16384, &p.mwqkv, wBarQ, 64 * kc, 128 * b);
      tma3(su(sWb) + kc * 1024, &p.mwb, wBarQ, 64 * kc, 0);
    }
  }
  __syncthreads();
  fjepdl::wait();
  fjepdl::trigger();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  auto tileOf = [&](int k) { return first + k * stride; };
  const bool issuer = wiw == 0 && lane == 0;
  const uint32_t st = su(smem) + wg * LayTG::STG;
  uint8_t* sY = smem + wg * LayTG::STG;
  uint8_t* sP = sY + 16384;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = tileOf(k);
    barExpect(fullP + wg, 16384);
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(st + 16384, &p.mp, fullP + wg, 0, j0, i);
    load3(st + 16384 + 8192, &p.mp, fullP + wg, 64, j0, i);
  };
  auto issueProd = [&](int k) {
    const int t = tileOf(k);
    barExpect(fullProd + wg, 16384);
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(st, &p.mprod, fullProd + wg, j0, i, 0);
  };
  if (issuer && nIter > 0) { issueP(0); issueProd(0); }
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwq = desc(su(sWqkv)), dwb = desc(su(sWb));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t wqlo = (uint32_t)dwq, wqhi = (uint32_t)(dwq >> 32);
  const uint32_t wblo = (uint32_t)dwb, wbhi = (uint32_t)(dwb >> 32);
  const uint32_t rl = 16 * wiw + g;

  uint32_t fa[KS][4];
  auto loadFa = [&]() {
    const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                   : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
    }
  };
  for (int k = 0; k < nIter; ++k) {
    const int t = tileOf(k);
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    // 1) Wait sP, run LN_in(sP) -> af, issue Wg WGMMA
    barWait(fullP + wg, k & 1);
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f, mA, mB, rA, rB;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) accStats(af[ks], sa, sb, va, vb);
      lnStats(af, sa, sb, va, vb, mA, mB, rA, rB);
      lnPack(af, rA, -mA * rA, rB, -mB * rB);
    }
    uint32_t accA[32];
    if (k == 0) barWait(wBarG, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    wgFence();
    chainRSh<0, 16384>(accA, af, wglo, wghi);
    wgCommit();
    // 2) Wait sProd (overlapped with LN_in + Wg!), load sProd -> LN_c(prod) -> fa
    if (k == 0) {
      barWait(fullProd + wg, k & 1);
      loadFa();
    }
    // (and on the LAST tile too: the read wait drains the previous tile's V store out of sY (bias goes from registers) before this tile's
    // Q epilogue (epi(0), no wait of its own) writes it - the pair store's barrier below orders the warps after it.)
    if (k > 0 || k + 1 < nIter) {
      if (k == 0) {                                                           // (the buffer free: every warp's fragments read, and
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");      // those generic reads ordered before the TMA's write -
        barSync(1 + wg);                                                      // later the epilogues' last barrier and the issuer's
      }                                                                       // read wait do both)
      if (issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (k + 1 < nIter) issueProd(k + 1);
      }
    }
    {
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f, mA, mB, rA, rB;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) accStats(fa[ks], sa, sb, va, vb);
      lnStats(fa, sa, sb, va, vb, mA, mB, rA, rB);
      lnPack(fa, rA, -mA * rA, rB, -mB * rB);
    }
    // 3) Finish Wg -> g16; run Wo WGMMA
    wgWait0();
    fenceR32(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      g16[2 * nb] = accA[2 * nb];
      g16[2 * nb + 1] = accA[2 * nb + 1];
    }
    if (k == 0) barWait(wBarO, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    chainRSh<0, 16384>(accA, fa, wolo, wohi);
    wgCommit();
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, th;
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u), "r"(sGb[4 * (gi >> 1) + q]));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
      asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(th), "r"(0x38003800u));
    }
    wgWait0();
    fenceR32(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // 4) Residual into sP AND keep rounded bf16 pair_new directly in ax[KS][4] for LN_gin
    uint32_t ax[KS][4];
    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t off0 = (uint32_t)(nb0 >> 3) * 8192u + swz(rl, (uint32_t)((nb0 & 7) * 16)) + 4u * q;
      const uint32_t off1 = (uint32_t)(nb1 >> 3) * 8192u + swz(rl, (uint32_t)((nb1 & 7) * 16)) + 4u * q;
      uint32_t* p0a = reinterpret_cast<uint32_t*>(sP + off0); uint32_t* p0b = p0a + 256;
      uint32_t* p1a = reinterpret_cast<uint32_t*>(sP + off1); uint32_t* p1b = p1a + 256;
      const uint32_t x0a = *p0a, x0b = *p0b, x1a = *p1a, x1b = *p1b;
      uint32_t n0, n1, n2, n3;
      const float2 o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q), o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q);
      // cf (tout90.cuh:1615-1626): u = acc + b_out in f16, d = u o gate in f16, y = bf16(d) + x as a bf16x2 add
      const uint32_t bo0 = packH(o0.x, o0.y), bo1 = packH(o1.x, o1.y);
      uint32_t u[4], d[4];
      asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u[0]) : "r"(accA[2 * nb0]),     "r"(bo0));
      asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u[1]) : "r"(accA[2 * nb0 + 1]), "r"(bo0));
      asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u[2]) : "r"(accA[2 * nb1]),     "r"(bo1));
      asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u[3]) : "r"(accA[2 * nb1 + 1]), "r"(bo1));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d[0]) : "r"(u[0]), "r"(g16[2 * nb0]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d[1]) : "r"(u[1]), "r"(g16[2 * nb0 + 1]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d[2]) : "r"(u[2]), "r"(g16[2 * nb1]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d[3]) : "r"(u[3]), "r"(g16[2 * nb1 + 1]));
      const uint32_t xs[4] = {x0a, x0b, x1a, x1b};
      uint32_t nn[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 df = __half22float2(*reinterpret_cast<const __half2*>(&d[e]));
        const uint32_t bd = zs::pk(df.x, df.y);
        asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(nn[e]) : "r"(bd), "r"(xs[e]));
      }
      n0 = nn[0]; n1 = nn[1]; n2 = nn[2]; n3 = nn[3];
      *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
      ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
      accStats(ax[ks], sa, sb, va, vb);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      store3(&p.my, su(sP), 0, j0, i);
      store3(&p.my, su(sP) + 8192u, 64, j0, i);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    // 5) In-register LN_gin(pair_new) -> ax[KS][4] f16 (exact mmaRS A-fragment layout)
    {
      float mA, mB, rA, rB;
      lnStats(ax, sa, sb, va, vb, mA, mB, rA, rB);
      // (the gin LayerNorm folded zero-sum: (z + 1/4) W' = z (g W) + b W with W' = gW + (4 bW - sum_k gW) / 128 - so no scale, offset or bias here)
      lnPack(ax, rA, fmaf(-mA, rA, 0.25f), rB, fmaf(-mB, rB, 0.25f));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
    }
    // 6) Pipelined Q, K, V, bias WGMMAs (sY = dead sProd 16 KB!), prefetching next tile's sP during K/V
    uint32_t accB[32], abH[2];
    auto epi = [&](const CUtensorMap* mo, uint32_t (&acc)[32], bool needWaitRead) {
      fenceR32(acc);
      uint8_t* Ys = sY;
      if (needWaitRead) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
        *reinterpret_cast<uint32_t*>(Ys + off + rl * 128) = acc[2 * nb];
        *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = acc[2 * nb + 1];
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(mo, su(Ys), 0, j0, i);
        store3(mo, su(Ys) + 8192u, 64, j0, i);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    };
    if (k == 0) barWait(wBarQ, 0);
    wgFence();
    chainRSh<0, WS>(accA, ax, wqlo, wqhi); wgCommit();
    chainRSh<1, WS>(accB, ax, wqlo, wqhi); wgCommit();
    if (k + 1 < nIter) {                                                      // (the next tile's product into registers, its buffer then the epilogues')
      barWait(fullProd + wg, (k + 1) & 1);
      loadFa();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      barSync(1 + wg);
    }
    wgWait1();
    epi(&p.mq, accA, false);
    if (issuer && k + 1 < nIter) {
      asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      issueP(k + 1);
    }
    wgFence();
    chainRSh<2, WS>(accA, ax, wqlo, wqhi); wgCommit();
    wgWait1();
    epi(&p.mk, accB, true);
    wgFence();
    chainRS8h(abH, ax, wblo, wbhi); wgCommit();
    wgWait1();
    epi(&p.mv, accA, true);
    wgWait0();
    asm volatile("" : "+r"(abH[0]), "+r"(abH[1]) :: "memory");
    float ab[4];
    { const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&abH[0])), h1 = __half22float2(*reinterpret_cast<const __half2*>(&abH[1]));
      ab[0] = h0.x; ab[1] = h0.y; ab[2] = h1.x; ab[3] = h1.y; }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
    // Direct bias store
    if (q < 2) {
      const int b = i / p.L, ii = i - b * p.L;
      const int jA = j0 + 16 * wiw + g;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int j = jA + 8 * hf;
        const bool keep = p.mask == nullptr || p.mask[(size_t)b * p.L + j];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float val = keep ? fmaxf(fminf(ab[2 * hf + e] * p.inv_scale, 6.0e4f), -6.0e4f) : -INFINITY;
          p.bias[(((size_t)b * 4 + 2 * q + e) * p.L + ii) * p.L + j] = __float2half(val);
        }
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

// ------------------------------------------------------------------------------------------------------------ host
// x [B, L, L, 128] bf16 (the update's input), tri [128, B L, L] bf16 (the contraction, channels first), the folded weights fp16 (wo, wg [128, 128];
// wqkv [384, 128]; wb [8, 128], heads 4 .. 7 zero) and biases fp32 (bo, bg [128]); mask bool [B, L] or empty.
// Returns {y [B, L, L, 128] bf16, q, k, v [B L L, 128] fp16, sbias [B, 4, L, L] fp16}.
std::vector<torch::Tensor> trimul_tail_front(torch::Tensor x, torch::Tensor tri, torch::Tensor wo, torch::Tensor bo, torch::Tensor wg,
                                             torch::Tensor bg, torch::Tensor wqkv, torch::Tensor wb, torch::Tensor mask, double scale, bool pdl) {
  using namespace cfpb;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 4 && x.size(3) == 128 && x.size(1) == x.size(2),
              "x: contiguous bf16 [B, L, L, 128]");
  const int64_t B = x.size(0), L = x.size(1), R = B * L;
  TORCH_CHECK(L % 64 == 0 && L > 0, "L must be a multiple of 64");
  TORCH_CHECK(tri.is_cuda() && tri.scalar_type() == at::kBFloat16 && tri.is_contiguous() && tri.numel() == x.numel() && tri.size(0) == 128 && tri.size(-1) == L, "tri: contiguous bf16 [128, B L, L]");
  auto w16 = [](const torch::Tensor& t, int64_t n) { TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous() && t.numel() == n * 128, "folded fp16 weight"); };
  w16(wo, 128); w16(wg, 128); w16(wqkv, 384); w16(wb, 8);
  for (const auto* v : {&bo, &bg}) TORCH_CHECK(v->scalar_type() == at::kFloat && v->is_contiguous() && v->numel() == 128, "folded fp32 bias");
  const bool hm = mask.defined() && mask.numel() > 0;
  if (hm) TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == R, "mask: contiguous bool [B, L]");
  const auto h16 = x.options().dtype(at::kHalf);
  auto y = torch::empty_like(x);
  auto q = torch::empty({R * L, 128}, h16), k = torch::empty({R * L, 128}, h16), v = torch::empty({R * L, 128}, h16);
  auto bias = torch::empty({B, 4, L, L}, h16);
  const uint64_t uL = L, uR = R;
  auto pairMap = [&](const torch::Tensor& t, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {128, uL, uR}, {128, uL * 128}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  auto wMap = [&](const torch::Tensor& t, uint64_t n, uint32_t bn, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {128, n, 1}, {128, n * 128}, {64, bn, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  ParamsTG p{};
  p.mprod = sm90::make_map<3>(tri.data_ptr(), {uL, uR, 128}, {uL, uL * uR}, {64, 1, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "tri");
  p.mp = pairMap(x, "x"); p.my = pairMap(y, "y"); p.mq = pairMap(q, "q"); p.mk = pairMap(k, "k"); p.mv = pairMap(v, "v");
  p.mwo = wMap(wo, 128, 128, "wo"); p.mwg = wMap(wg, 128, 128, "wg"); p.mwqkv = wMap(wqkv, 384, 128, "wqkv"); p.mwb = wMap(wb, 8, 8, "wb");
  p.bc = bo.data_ptr<float>(); p.bi = bg.data_ptr<float>();
  p.mask = hm ? mask.data_ptr<bool>() : nullptr;
  p.bias = reinterpret_cast<half*>(bias.data_ptr());
  p.L = (int)L; p.bodyCols = (int)(L / 64); p.tiles = (int)(R * (L / 64)); p.inv_scale = (float)(1.0 / scale);
  const int grid = std::min((p.tiles + 1) / 2, sm90::num_sms((int)x.get_device()));
  C10_CUDA_CHECK(cudaFuncSetAttribute(trimul_tail_front_sm90_cf_hacc, cudaFuncAttributeMaxDynamicSharedMemorySize, LayTG::SMEM));
  C10_CUDA_CHECK(fjepdl::launch(pdl, trimul_tail_front_sm90_cf_hacc, dim3(grid), dim3(LayTG::NTHR), LayTG::SMEM, at::cuda::getCurrentCUDAStream(), p));
  return {y, q, k, v, bias};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("trimul_tail_front", &trimul_tail_front, "sm90 PairformerBlock boundary (colabfold-cuda toutGin90K): TriMul tail + starting-node front, bf16, d_pair 128");
}
