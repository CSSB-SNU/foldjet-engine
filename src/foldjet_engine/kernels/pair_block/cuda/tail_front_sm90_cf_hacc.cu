// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/goutggin90.cuh:goutgGin90K (with
// LayGG_ and the helpers of cf_helpers.cuh).  Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per
// docs/credits-colabfold-cuda.md.
//
// PairformerBlock boundary kernel for H100 (sm_90a), d_pair 128, 4 heads x 32: the starting-node TriangleAttention TAIL and the ending node's
// FRONT in one kernel (the same boundary as tail_front_sm90.cu):
//   y         = bf16( x + (sigmoid(LN1(x) Wg1^T) o O) Wo1^T )
//   q | k | v = fp16( LN2(y) [Wq; Wk; Wv]^T ),  bias = fp16( LN2(y) Wb^T sqrt(32) ),  stored in the ending node's frame
// Both LayerNorm affines are folded into the fp16 weights after them (cf's zero-sum fold, foldZeroSumRowsK; pair_block/cuda/__init__.py).
//
// Changed against cf's plain 16-bit form (goutgGin90K<false, false, ParamsGG, true, true>: fp32 accumulation, no FP8, no bit trimming):
//   - specialised to that form by hand; every fp8 / HACC / QKV8 / K136 / V8T / Blk32K / TT / dynamic / edge-tile branch is removed;
//   - the attention's output O is bf16 (cf: fp16) and y is written over it (cf updates the pair in place); B samples; q, k, v are three
//     tensors behind 4-D maps, not one [.., 512];
//   - the bias is an fp32-accumulated m64n8k16 product (toutGin90K's chainRS8), not cf's fp16-accumulated fma.rn.f16x2 dot product; it
//     carries the engine's scale (sqrt(32), cf: log2 e), key mask and clamp, in the pair's own orientation.
// OPT-IN APPROXIMATE FORM (batch 5, agent e4; pair_block.cuda.HACC_GG, environment FOLDJET_ENGINE_CF_HACC_GG, default 0: never built or launched):
// cf's HACC16 arm of goutgGin90K (AF3_GG_HACC, level 2: goutggin90.cuh:2411 / 2707): the gate, out-projection, Q, K, V products accumulated in
// fp16 (ggChainRS128h), the bias too (cf: in the K chain, m64n136k16.f16; here m64n8k16.f16). Everything else as tail_front_sm90_cf.cu.
#include <torch/extension.h>
#include "sm90.cuh"
#include "_pdl.cuh"
#include "cf_hacc_helpers.cuh"

namespace cfpb {
struct LayGG {
  static constexpr int RW = 2, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WOUT_O = 0;
  static constexpr int WG_O   = 32768;
  static constexpr int WQKV_O = 65536;
  static constexpr int P_O = WQKV_O + 3 * 32768;             // 163,840
  static constexpr int XY_O = P_O + RW * HTILE;              // 196,608
  static constexpr int WB_O = XY_O + RW * HTILE;             // 229,376 (2 k-chunks x 1 KB, m64n8k16)
  static constexpr int BAR_O = WB_O + 2048;                  // 231,424: wBar + pFull[2] + xFull[2] = 40 B
  static constexpr int SMEM = BAR_O + 64;                    // 231,488 <= 232,448
  static_assert(SMEM <= 232448, "goutgGin90K shared memory");
};
struct ParamsGG {
  CUtensorMap mx;       // O bf16 [pairs][C]: dims {C, pairs, 1}, box {64, 64, 1}, 128B swizzle (loaded; then y stored over it)
  CUtensorMap mp;       // pair x bf16 [pairs][C], the same shape
  CUtensorMap mw;       // Wout_row K-major f16 [C][C]: box {64, 128, 1}
  CUtensorMap mwg;      // folded Wg_row [C][C]
  CUtensorMap mwqkv;    // folded Wq_col [384][C]: Q/K/V at rows 0/128/256
  CUtensorMap mwb;      // folded Wb_col [8][C] (4 heads, zeros): box {64, 8, 1}
  CUtensorMap mq, mk, mv;   // f16 4-D (c, j, i, b) with strides (1, L C, C, L L C), box {64, 64, 1, 1}
  const bool* mask;     // [B][L] or nullptr
  half* bias;           // [B][4][L][L], the pair's own orientation
  int L, tilesRow, tiles, mask_row;     // mask_row: keys are the stored rows (i), else j
  float inv_scale;
};
TR90_DEVI void lnStats16(const uint32_t (&x0)[16], const uint32_t (&x1)[16], float s0, float s1, float v0, float v1, float& i0, float& i1, float& mi0, float& mi1) {
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
  i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
  i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
  mi0 = fmaf(-m0, i0, 0.25f); mi1 = fmaf(-m1, i1, 0.25f);
}
}  // namespace cfpb

__global__ void __launch_bounds__(cfpb::LayGG::NTHR, 1) tail_front_sm90_cf_hacc(const __grid_constant__ cfpb::ParamsGG p) {
  using namespace cfpb;
  using namespace tr90;
  using L = LayGG;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  uint8_t* sWqkv = smem + L::WQKV_O;
  uint8_t* sWb   = smem + L::WB_O;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* pFull = wBar + 1;
  uint64_t* xFull = wBar + 1 + L::RW;
  const int tid = threadIdx.x, cw = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool issuer = (wiw == 0 && lane == 0);

  if (tid == 128) {
    pfTmaps(&p.mx, &p.mp, &p.mq, &p.mk, &p.mv);
    barInit(wBar, 1);
    for (int w = 0; w < L::RW; ++w) { barInit(pFull + w, 1); barInit(xFull + w, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 5 * 32768 + 2048);
    tma3(su(sWout), &p.mw, wBar, 0, 0);  tma3(su(sWout) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg),   &p.mwg, wBar, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 0);
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      tma3(su(sWqkv) + b * 32768,         &p.mwqkv, wBar,  0, 128 * b);
      tma3(su(sWqkv) + b * 32768 + 16384, &p.mwqkv, wBar, 64, 128 * b);
    }
    tma3(su(sWb), &p.mwb, wBar, 0, 0); tma3(su(sWb) + 1024, &p.mwb, wBar, 64, 0);
  }
  __syncthreads();
  fjepdl::wait();
  fjepdl::trigger();

  const uint32_t sPu = su(smem + L::P_O) + cw * L::HTILE, sXYu = su(smem + L::XY_O) + cw * L::HTILE;
  // (even deal - launches of at most three rounds start warpgroup cw of block b at tile b + cw * grid, block counts differ by at most one)
  constexpr int EVEN_ROUNDS = 3;
  const int stride = (int)gridDim.x * L::RW;
  const int first = (p.tiles <= EVEN_ROUNDS * stride) ? (int)blockIdx.x + cw * (int)gridDim.x : (int)blockIdx.x * L::RW + cw;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  auto load2 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int t) {
    barExpect(bar, L::HTILE);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) tma3(dst + sl * 8192u, m, bar, 64 * sl, 64 * t);
  };
  auto issueP = [&](int k) { load2(sPu, &p.mp, pFull + cw, first + k * stride); };
  auto issueX = [&](int k) { load2(sXYu, &p.mx, xFull + cw, first + k * stride); };
  if (issuer && nIter > 0) { issueP(0); issueX(0); }
  barWait(wBar, 0);

  const uint64_t dwOut = desc(su(sWout)), dwG = desc(su(sWg));
  const uint64_t dwQ = desc(su(sWqkv)), dwK = desc(su(sWqkv) + 32768u), dwV = desc(su(sWqkv) + 65536u), dwB = desc(su(sWb));
  const uint32_t rl = 16 * wiw + g;

  uint32_t xr0[16], xr1[16];   // the attention output's words, as phase 1b reads them
  auto loadX = [&] { ldTile128(xr0, xr1, sXYu, wiw, lane); };
  auto halveX = [&] {          // bf16 O -> f16 O / 2 (cf: mul.rn.f16x2 of the f16 O by 0.5)
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      xr0[nb] = packH(0.5f * zs::lo(xr0[nb]), 0.5f * zs::hi(xr0[nb]));
      xr1[nb] = packH(0.5f * zs::lo(xr1[nb]), 0.5f * zs::hi(xr1[nb]));
    }
  };
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, rowI = t / p.tilesRow, b0 = (t - rowI * p.tilesRow) * 64, smp = rowI / p.L, ar = rowI - smp * p.L;
    const int ph = k & 1;

    // ---- Phase 1a: wait for sP, quad-lane LN1(pair) -> af[8][4] -> Wg WGMMA (sX still arriving!)
    barWait(pFull + cw, ph);
    uint32_t af[8][4];
    uint32_t x0[16], x1[16];      // (the pair fragments kept across both products for the residual)
    {
      float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
      ldTile128(x0, x1, sPu, wiw, lane);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a0 = zs::lo(x0[nb]), a1 = zs::hi(x0[nb]), b0 = zs::lo(x1[nb]), b1 = zs::hi(x1[nb]);
        s0 += a0 + a1; v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
        s1 += b0 + b1; v1 = fmaf(b0, b0, fmaf(b1, b1, v1));
      }
      float i0, i1, mi0, mi1;
      lnStats16(x0, x1, s0, s1, v0, v1, i0, i1, mi0, mi1);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(zs::lo(x0[nb]), i0, mi0), fmaf(zs::hi(x0[nb]), i0, mi0));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(zs::lo(x1[nb]), i1, mi1), fmaf(zs::hi(x1[nb]), i1, mi1));
      }
    }
    uint32_t accA[32];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    chainRS128h(accA, af, dwG);
    wgCommit();
    if (k > 0) {
      halveX();
      // Pin xr0/xr1 before wgWait0 so ptxas finishes loads/scales inside Wg's empty latency window.
      asm volatile("" :: "r"(xr0[0]), "r"(xr0[1]), "r"(xr0[2]), "r"(xr0[3]), "r"(xr0[4]), "r"(xr0[5]), "r"(xr0[6]), "r"(xr0[7]),
                         "r"(xr0[8]), "r"(xr0[9]), "r"(xr0[10]), "r"(xr0[11]), "r"(xr0[12]), "r"(xr0[13]), "r"(xr0[14]), "r"(xr0[15]),
                         "r"(xr1[0]), "r"(xr1[1]), "r"(xr1[2]), "r"(xr1[3]), "r"(xr1[4]), "r"(xr1[5]), "r"(xr1[6]), "r"(xr1[7]),
                         "r"(xr1[8]), "r"(xr1[9]), "r"(xr1[10]), "r"(xr1[11]), "r"(xr1[12]), "r"(xr1[13]), "r"(xr1[14]), "r"(xr1[15]) : "memory");
    }
    wgWait0();
    fenceR32(accA);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Phase 1b: wait for sX (O), gate into af[8][4], run Wout WGMMA
    if (k == 0) {
      barWait(xFull + cw, ph);
      loadX();
      halveX();
    }
    if (k == 0 && k + 1 < nIter) {                                            // (the buffer free: every warp's words read, and those
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");          // generic reads ordered before the TMA's write - later
      barSync(1 + cw);                                                        // the epilogues' last barrier and the issuer's read
    }                                                                         // wait do both)
    if (issuer) {
      if (k > 0 || k + 1 < nIter) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (k + 1 < nIter) issueX(k + 1);
    }
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t ga, gb, ta, tb, outA, outB;
      const uint32_t g0 = accA[2 * nb];
      const uint32_t g1 = accA[2 * nb + 1];
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ga) : "r"(g0), "r"(0x38003800u));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(gb) : "r"(g1), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(xr0[nb]), "r"(ta));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(xr1[nb]), "r"(tb));
      af[nb >> 1][(nb & 1) * 2]     = outA;
      af[nb >> 1][(nb & 1) * 2 + 1] = outB;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    chainRS128h(accA, af, dwOut);
    wgCommit();
    wgWait0();
    fenceR32(accA);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Update pair in sP + keep exact bf16-rounded values in p0/p1 for col LN2
    uint32_t p0[16], p1[16];
    float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 o0 = __half22float2(*reinterpret_cast<const __half2*>(&accA[2 * nb]));
      const float2 o1 = __half22float2(*reinterpret_cast<const __half2*>(&accA[2 * nb + 1]));
      const uint32_t n0 = zs::pk(zs::lo(x0[nb]) + o0.x, zs::hi(x0[nb]) + o0.y);
      const uint32_t n1 = zs::pk(zs::lo(x1[nb]) + o1.x, zs::hi(x1[nb]) + o1.y);
      p0[nb] = n0; p1[nb] = n1;
      const float a0 = zs::lo(n0), a1 = zs::hi(n0), b0v = zs::lo(n1), b1v = zs::hi(n1);
      s0 += a0 + a1; s1 += b0v + b1v;
      v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
      v1 = fmaf(b0v, b0v, fmaf(b1v, b1v, v1));
    }
    stTile128(sPu, p0, p1, wiw, lane);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mx), "r"(sPu + sl * 8192u), "r"(64 * sl), "r"(64 * t), "r"(0) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // ---- Phase 2a: col LN2 straight from bf16-rounded p0/p1 -> af[8][4] (store overlapped behind Q/K!)
    {
      float i0, i1, mi0, mi1;
      lnStats16(p0, p1, s0, s1, v0, v1, i0, i1, mi0, mi1);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(zs::lo(p0[nb]), i0, mi0), fmaf(zs::hi(p0[nb]), i0, mi0));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(zs::lo(p1[nb]), i1, mi1), fmaf(zs::hi(p1[nb]), i1, mi1));
      }
    }

    // ---- Phase 2b: col Q, K, V WGMMAs, TMA transposed scatter into col q / k / v
    uint32_t abH[2], accB[32];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    chainRS128h(accA, af, dwQ); wgCommit();
    chainRS128h(accB, af, dwK); wgCommit();

    auto epiStore = [&](const CUtensorMap* mo, uint32_t (&acc)[32], bool needWait, bool startNextP) {
      fenceR32(acc);
      if (needWait) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
      }
      uint32_t e0[16], e1[16];
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        e0[nb] = acc[2 * nb];
        e1[nb] = acc[2 * nb + 1];
      }
      stTile128(sXYu, e0, e1, wiw, lane);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (issuer) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                       :: "l"(mo), "r"(sXYu + sl * 8192u), "r"(64 * sl), "r"(b0), "r"(ar), "r"(smp) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (startNextP && k + 1 < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          issueP(k + 1);
        }
      }
    };
    if (k + 1 < nIter) {                   // (the next tile's x into registers, its buffer then the epilogues')
      barWait(xFull + cw, (k + 1) & 1);
      loadX();
      barSync(1 + cw);
    }
    wgWait1();
    epiStore(&p.mq, accA, false, true);

    wgFence();
    chainRS128h(accA, af, dwV); wgCommit();
    chainRS8h(abH, af, (uint32_t)dwB, (uint32_t)(dwB >> 32)); wgCommit();
    asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
    epiStore(&p.mk, accB, true, false);

    wgWait0();
    asm volatile("" : "+r"(abH[0]), "+r"(abH[1]) :: "memory");
    float ab[4];
    { const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&abH[0])), h1 = __half22float2(*reinterpret_cast<const __half2*>(&abH[1]));
      ab[0] = h0.x; ab[1] = h0.y; ab[2] = h1.x; ab[3] = h1.y; }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    epiStore(&p.mv, accA, true, false);
    if (q < 2) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int j = b0 + (int)rl + 8 * hf;
        const bool keep = p.mask == nullptr || p.mask[(size_t)smp * p.L + (p.mask_row ? ar : j)];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float val = keep ? fmaxf(fminf(ab[2 * hf + e] * p.inv_scale, 6.0e4f), -6.0e4f) : -INFINITY;
          p.bias[(((size_t)smp * 4 + 2 * q + e) * p.L + ar) * p.L + j] = __float2half(val);
        }
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

// ------------------------------------------------------------------------------------------------------------ host
// x: the pair [B, L, L, 128] bf16 (the starting node's input); o: the starting node's core output [B L L, 128] bf16, OVERWRITTEN with the new
// pair; fp16 weights: wo [128, 128], wg [128, 128] folded with the starting LayerNorm, wqkv [384, 128] and wb [8, 128] (heads 4 .. 7
// zero) folded with the ending one; mask bool [B, L] or empty; flip: keys j (AlphaFold 3's ending node), else keys i.
// Returns {y (o's storage), q, k, v, sbias} as tail_front_sm90.cu's tail_front.
std::vector<torch::Tensor> tail_front(torch::Tensor x, torch::Tensor o, torch::Tensor wo, torch::Tensor wg, torch::Tensor wqkv, torch::Tensor wb,
                                      torch::Tensor mask, int64_t L, double scale, bool flip, bool pdl) {
  using namespace cfpb;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(-1) == 128, "x: contiguous bf16 [..., 128]");
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.numel() == x.numel(), "o: contiguous bf16 like x");
  TORCH_CHECK(L > 0 && L % 64 == 0 && x.numel() % (L * L * 128) == 0, "L must be a multiple of 64 and x [B, L, L, 128]");
  auto w16 = [](const torch::Tensor& t, int64_t n) { TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous() && t.numel() == n * 128, "folded fp16 weight"); };
  w16(wo, 128); w16(wg, 128); w16(wqkv, 384); w16(wb, 8);
  const int64_t R = x.numel() / 128, B = R / (L * L);
  TORCH_CHECK(R < (1ll << 31), "rows");
  const bool hm = mask.defined() && mask.numel() > 0;
  if (hm) TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == B * L, "mask: contiguous bool [B, L]");
  const auto h16 = x.options().dtype(at::kHalf);
  auto q = torch::empty({R, 128}, h16), k = torch::empty({R, 128}, h16), v = torch::empty({R, 128}, h16);
  auto bias = torch::empty({B, 4, L, L}, h16);
  const uint64_t uL = L;
  auto m3 = [&](const torch::Tensor& t, uint64_t n, uint32_t bn, const char* what) {
    return sm90::make_map<3>(t.data_ptr(), {128, n, 1}, {128, n * 128}, {64, bn, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  auto m4 = [&](const torch::Tensor& t, const char* what) {
    return sm90::make_map<4>(t.data_ptr(), {128, uL, uL, (uint64_t)B}, {uL * 128, 128, uL * uL * 128}, {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what,
                             CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  ParamsGG p{};
  p.mx = m3(o, R, 64, "o"); p.mp = m3(x, R, 64, "x"); p.mw = m3(wo, 128, 128, "wo"); p.mwg = m3(wg, 128, 128, "wg");
  p.mwqkv = m3(wqkv, 384, 128, "wqkv"); p.mwb = m3(wb, 8, 8, "wb"); p.mq = m4(q, "q"); p.mk = m4(k, "k"); p.mv = m4(v, "v");
  p.mask = hm ? mask.data_ptr<bool>() : nullptr;
  p.bias = reinterpret_cast<half*>(bias.data_ptr());
  p.L = (int)L; p.tilesRow = (int)(L / 64); p.tiles = (int)(R / 64); p.mask_row = !flip; p.inv_scale = (float)(1.0 / scale);
  const int grid = std::min((p.tiles + 1) / 2, sm90::num_sms((int)x.get_device()));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tail_front_sm90_cf_hacc, cudaFuncAttributeMaxDynamicSharedMemorySize, LayGG::SMEM));
  C10_CUDA_CHECK(fjepdl::launch(pdl, tail_front_sm90_cf_hacc, dim3(grid), dim3(LayGG::NTHR), LayGG::SMEM, at::cuda::getCurrentCUDAStream(), p));
  return {o.view({B, L, L, 128}), q, k, v, bias};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tail_front", &tail_front, "sm90 PairformerBlock boundary (colabfold-cuda goutgGin90K): starting-node tail + ending-node front, bf16, d_pair 128");
}
