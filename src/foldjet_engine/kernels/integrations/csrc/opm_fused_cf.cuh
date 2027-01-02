// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/opm16fused90.cuh:opm16FusedK (and its
// helpers). Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md.
//
// "THE BEERWARE LICENSE" (Revision 42): Sergey Ovchinnikov wrote this file. As long as you retain this notice you can do whatever you want with
// this stuff. If we meet some day, and you think this stuff is worth it, you can buy me a beer in return.
//
// The plain (fp32-accumulating) fused outer product mean: 16 i x 8 j = 128 pairs a tile, one producer warpgroup, two consumer warpgroups of 64 pairs
// that never wait for each other. Changes against upstream, each marked [fje]: bf16 operands (no power-of-two pre-scale), the left operand read
// from this engine's [i][c][s] layout by a 3-D TMA box with i inside c (the [8 c][8 i] tile rows upstream's front end stores), the pair divisor from
// the mask bit rows, an optional residual and a separate output, the 3-warpgroup form left out (its first product accumulates in fp16).
// Included by opm_epilogue.cu inside namespace opm_fused.
namespace cf16 {
constexpr int O = 32, C = 128, BK_S = 64, BK_W = 64, NST = 3, NST_W = 2, SLABS_P = 2, G_SWZ = 8;

struct Params {
  CUtensorMap mL;      // [fje] A2 bf16 [n][32 c][S] seen as dims {S, n, 32}, box {64, 8, 8}, 128B swizzle: rows [8 c][8 i]
  CUtensorMap mR;      // BT bf16 [n*32][S]:         dims {S, n*32},        box {64, 128},   128B swizzle
  CUtensorMap mW;      // Wout [128][1024] bf16:     dims {1024, 128},      box {64, 128},   128B swizzle
  const float* bias;
  const unsigned* bits;                      // [fje] mask bit rows [n][bw] (or null when norm != nullptr)
  const float* norm;                         // [fje] optional fp32 [n][n] divisor table (training fused forward)
  const __nv_bfloat16* residual;             // [fje] or null
  __nv_bfloat16* z;
  int n, Sp, bw, tilesI, tilesJ, tiles;
  float dmin, doff;                          // [fje] divisor = max(count, dmin) + doff
  bool after;                                // [fje] this engine's sense: (product + bias) / divisor
#if defined(FJE_OPM_F16ACC)
  const unsigned* ovf;                       // [fje] guard form (G): the overflow word of the fp16-accumulating kernel run just before
  float up;                                  // [fje] guard form: 2^shift, the operands are the fp16 A2 / BT scaled by the prologue
#endif
};

struct Lay {
  static constexpr int LB = 128 * BK_S * 2;          // 16 KiB (2 WGs x 64 rows x 64 halfs)
  static constexpr int RB = 256 * BK_S * 2;          // 32 KiB (256 rows x 64 halfs)
  static constexpr int LRB = LB + RB;                // 48 KiB / stage
  static constexpr int WB = C * BK_W * 2;            // 16 KiB / stage
  static constexpr int PB_WG = SLABS_P * 8192;       // 16 KiB / WG (2 slabs of [64][64] half)
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;       // 144 KiB
  static constexpr int W_O = P_O + 2 * PB_WG;        // +32 KiB = 176 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // +32 KiB = 208 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16Fused90 SMEM exceeds H100 227 KiB limit");
};
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(su(dst)), "l"(m), "r"(x), "r"(y), "r"(z), "r"(su(b)) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t addr) {
  return ((uint64_t)((addr >> 4) & 0x3fffu)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgWait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

#define OPM_CF_N256_TAIL \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63," \
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79," \
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95," \
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111," \
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 0;\n" \
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]), \
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]), \
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]), \
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]), \
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]), \
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]), \
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]), \
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]), \
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]), \
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]), \
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]), \
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]), \
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]), \
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]), \
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]), \
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) \
    : "l"(da), "l"(db), "n"(SD)
template <int SD, bool H = false>   // [fje] H: fp16 operands (the guard form of the fp16-accumulating build), else bf16
__device__ __forceinline__ void mmaN256(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (H) asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    OPM_CF_N256_TAIL);
  else asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
    OPM_CF_N256_TAIL);
}
#undef OPM_CF_N256_TAIL

template <int SD>
__device__ __forceinline__ void mmaN128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}

__device__ __forceinline__ void decodeTile(int tile, int tilesI, int tilesJ, int& ti, int& tj) {
  const int tilesPerBand = G_SWZ * tilesJ;
  const int band = tile / tilesPerBand;
  const int rem = tile - band * tilesPerBand;
  const int firstI = band * G_SWZ;
  const int bandI = min(G_SWZ, tilesI - firstI);
  tj = rem / bandI;
  ti = firstI + (rem - tj * bandI);
}

// Omit minBlocks=1 so ptxas honors setmaxnreg 40/232 with 0 spills (168 CTA-avg regs).
// [fje] G (the fp16-accumulating build only): the guard form launched behind opm16Fused3WgK (opm_fused_cf3wg.cuh) on the same stream (PDL); it
// returns at once unless that kernel raised the overflow word, and then recomputes the whole call with fp32 sums on the same fp16 operands
// (scaled by 2^-shift), P scaled back by 2^shift and rounded to bf16 as here, the bf16 weight. Graph-safe: no host sync.
template <bool G = false>
__global__ void __launch_bounds__(384) opm16FusedK(const __grid_constant__ Params p) {
#if defined(FJE_OPM_F16ACC)
  if constexpr (G) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if (*reinterpret_cast<const volatile unsigned*>(p.ovf) == 0u) return;
  }
#endif
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + Lay::LR_O;
  uint8_t* sP  = sm + Lay::P_O;
  uint8_t* sW  = sm + Lay::W_O;
  float* sBias = reinterpret_cast<float*>(sm + Lay::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + Lay::BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST;
  uint64_t *wFull = bars + 2 * NST, *wEmpty = wFull + NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nStepsS = p.Sp >> 6;
  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int lrStep = 0, wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 16, j0 = tj * 8;
    #pragma unroll 1
    for (int cg = 0; cg < 4; ++cg) {
          for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay::LRB;
            barExpect(lrFull + sl, Lay::LRB);
            tma3(dst,         &p.mL, lrFull + sl, ks * 64, i0,     cg * 8);   // [fje] (s, i, c)
            tma3(dst + 8192,  &p.mL, lrFull + sl, ks * 64, i0 + 8, cg * 8);
            tma3(dst + 16384, &p.mR, lrFull + sl, ks * 64, j0 * 32,       0);
            tma3(dst + 32768, &p.mR, lrFull + sl, ks * 64, (j0 + 4) * 32, 0);
            ++lrStep;
          }
          for (int kw = 0; kw < 4; ++kw) {
            const int sl = wStep & 1;
            const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
            if (wStep >= NST_W) barWait(wEmpty + sl, ph);
            uint8_t* dst = sW + sl * Lay::WB;
            barExpect(wFull + sl, Lay::WB);
            tma3(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            ++wStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * Lay::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t aBase0 = su(sLR + cw * 8192);
  const uint32_t bBase0 = su(sLR + 16384);
  const uint32_t wBase0 = su(sW);
  const int sw = g;

  int lrStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 16 + cw * 8, jBase = tj * 8;
    // [fje] the divisors of this lane group's two pairs, from the mask bit rows: each of the group's four lanes counts a quarter of the words, while
    // the ring fills
    float inv0, inv1;
    if (p.norm != nullptr) {
      const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
      inv0 = 1.f / __ldg(p.norm + (size_t)(iBase + (pr0 & 7)) * p.n + jBase + (pr0 >> 3));
      inv1 = 1.f / __ldg(p.norm + (size_t)(iBase + (pr1 & 7)) * p.n + jBase + (pr1 >> 3));
    } else {
      const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
      int c0 = 0, c1 = 0;
      if (p.bw >= 4) {
        const uint4* bi = reinterpret_cast<const uint4*>(p.bits + (size_t)(iBase + (pr0 & 7)) * p.bw);
        const uint4* bj0 = reinterpret_cast<const uint4*>(p.bits + (size_t)(jBase + (pr0 >> 3)) * p.bw);
        const uint4* bj1 = reinterpret_cast<const uint4*>(p.bits + (size_t)(jBase + (pr1 >> 3)) * p.bw);
        for (int k = tig; k < p.bw / 4; k += 4) {
          const uint4 x = __ldg(bi + k), y0 = __ldg(bj0 + k), y1 = __ldg(bj1 + k);
          c0 += __popc(x.x & y0.x) + __popc(x.y & y0.y) + __popc(x.z & y0.z) + __popc(x.w & y0.w);
          c1 += __popc(x.x & y1.x) + __popc(x.y & y1.y) + __popc(x.z & y1.z) + __popc(x.w & y1.w);
        }
      } else {
        const unsigned* bi = p.bits + (size_t)(iBase + (pr0 & 7)) * p.bw;
        const unsigned* bj0 = p.bits + (size_t)(jBase + (pr0 >> 3)) * p.bw;
        const unsigned* bj1 = p.bits + (size_t)(jBase + (pr1 >> 3)) * p.bw;
        for (int k = tig; k < p.bw; k += 4) {
          const unsigned x = __ldg(bi + k);
          c0 += __popc(x & __ldg(bj0 + k));
          c1 += __popc(x & __ldg(bj1 + k));
        }
      }
      c0 += __shfl_xor_sync(~0u, c0, 1); c0 += __shfl_xor_sync(~0u, c0, 2);
      c1 += __shfl_xor_sync(~0u, c1, 1); c1 += __shfl_xor_sync(~0u, c1, 2);
      inv0 = 1.f / (fmaxf((float)c0, p.dmin) + p.doff);
      inv1 = 1.f / (fmaxf((float)c1, p.dmin) + p.doff);
    }
    float accOut[64];   // (claude: zeroed, though the first wgmma ignores it (scale-d 0): undefined accumulators make ptxas 12.8
                        // serialize every wgmma of this kernel - C7515, a DEPBAR 0 after each; 13.0 does not)
#pragma unroll
    for (int i = 0; i < 64; ++i) accOut[i] = 0.f;
#pragma unroll 1
    for (int cg = 0; cg < 4; ++cg) {
      float accP[128];
#pragma unroll
      for (int i = 0; i < 128; ++i) accP[i] = 0.f;
      int prevSl = 0;
      for (int ks = 0; ks < nStepsS; ++ks) {
        const int sl = lrStep % NST;
        const uint32_t ph = (lrStep / NST) & 1;
        barWait(lrFull + sl, ph);
        const uint64_t dA = desc128(aBase0 + (uint32_t)(sl * Lay::LRB));
        const uint64_t dB = desc128(bBase0 + (uint32_t)(sl * Lay::LRB));
        wgFence();
        if (ks == 0) {
          mmaN256<0, G>(accP, dA, dB);
          mmaN256<1, G>(accP, dA + 2ull, dB + 2ull);
          mmaN256<1, G>(accP, dA + 4ull, dB + 4ull);
          mmaN256<1, G>(accP, dA + 6ull, dB + 6ull);
        } else {
          mmaN256<1, G>(accP, dA, dB);
          mmaN256<1, G>(accP, dA + 2ull, dB + 2ull);
          mmaN256<1, G>(accP, dA + 4ull, dB + 4ull);
          mmaN256<1, G>(accP, dA + 6ull, dB + 6ull);
        }
        wgCommit();
        if (ks > 0) {
          wgWait<1>();
          if (wlead) barArrive(lrEmpty + prevSl);
        }
        prevSl = sl;
        ++lrStep;
      }
      wgWait<0>();
      if (wlead) barArrive(lrEmpty + prevSl);

      // Phase 2 + Phase 3 in 2 batches of SLABS_P=2 slabs (16 KiB/WG):
      // L tile rows are [8c][8i] => r0=16*wiw+g -> c0=2*wiw, iLocal=g; r1=r0+8 -> c1=2*wiw+1, iLocal=g.
      // pairRow = 8*jl + g -> swizzle ^= g hits 32/32 banks (0 conflicts).
      // (claude + chatgpt: every warp rounds its P once, here, into 64 packed half2 - lo[jl*8+db] chunk db, hi[jl*8+4+db] chunk
      // db+4 - so 64 registers rather than 128 floats cross the two batch branches)
      float pu = 1.f;   // [fje] G: the operands carry 2^-shift
#if defined(FJE_OPM_F16ACC)
      if constexpr (G) pu = p.up;
#endif
      uint32_t pk[64];
#pragma unroll
      for (int jl = 0; jl < 8; ++jl)
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const int cb = jl * 4 + db;
          const __nv_bfloat162 h0 = __floats2bfloat162_rn(accP[cb * 4 + 0] * pu, accP[cb * 4 + 1] * pu);   // [fje] bf16
          const __nv_bfloat162 h1 = __floats2bfloat162_rn(accP[cb * 4 + 2] * pu, accP[cb * 4 + 3] * pu);   // [fje] bf16
          pk[jl * 8 + db] = *reinterpret_cast<const uint32_t*>(&h0);
          pk[jl * 8 + 4 + db] = *reinterpret_cast<const uint32_t*>(&h1);
        }
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (cg > 0 || b > 0) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        const int sLo = b * SLABS_P, sHi = sLo + SLABS_P;
        if (wiw >= sLo && wiw < sHi) {
          uint8_t* slabBase = myP + (wiw - sLo) * 8192;
          // (claude: the P slab through stmatrix - per jl the 8 [8 rows x 16 B] blocks of the accumulator fragment, chunks 0-3
          // then 4-7, two stmatrix.x4 where there were 8 scalar STS; lane l addresses row l&7 of matrix l>>3 at chunk c ^ row
          // (the swizzle ^= g). Same rounding, same bytes, same places)
          {
            const int r = lane & 7, mq = lane >> 3;
            const uint32_t aLo = su(slabBase) + (uint32_t)(r * 128 + ((mq ^ r) << 4));
            const uint32_t aHi = su(slabBase) + (uint32_t)(r * 128 + (((mq + 4) ^ r) << 4));
#pragma unroll
            for (int jl = 0; jl < 8; ++jl) {
              const uint32_t* lo = pk + jl * 8;
              const uint32_t* hi = pk + jl * 8 + 4;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(aLo + (uint32_t)(jl * 1024)), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(aHi + (uint32_t)(jl * 1024)), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        int prevW = 0;
        for (int kw = 0; kw < SLABS_P; ++kw) {
          const int sl = wStep & 1;
          const uint32_t ph = (wStep >> 1) & 1;
          barWait(wFull + sl, ph);
          const uint64_t dA = desc128(myP_u + (uint32_t)(kw * 8192));
          const uint64_t dB = desc128(wBase0 + (uint32_t)(sl * Lay::WB));
          wgFence();
          if (cg == 0 && b == 0 && kw == 0) {
            mmaN128<0>(accOut, dA, dB);
            mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
            mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
            mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
          } else {
            mmaN128<1>(accOut, dA, dB);
            mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
            mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
            mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
          }
          wgCommit();
          if (kw > 0) {
            wgWait<1>();
            if (wlead) barArrive(wEmpty + prevW);
          }
          prevW = sl;
          ++wStep;
        }
        wgWait<0>();
        if (wlead) barArrive(wEmpty + prevW);
      }
    }

    // Epilogue: inverse pair mapping iLocal = pr & 7, jLocal = pr >> 3. [fje] divisor, bias and residual as opm_fused_kernel (the update is rounded
    // to bf16 before the residual is added); staged in this warpgroup's P slabs (rows of 256 B, 16 B chunks XOR the row), then 16 B stores
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 bv = *reinterpret_cast<const float2*>(sBias + nb * 8 + tig * 2);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float a0 = accOut[nb * 4 + 2 * r], a1 = accOut[nb * 4 + 2 * r + 1], iv = r ? inv1 : inv0;
        *reinterpret_cast<__nv_bfloat162*>(myP + (wiw * 16 + g + 8 * r) * 256 + ((nb ^ g) << 4) + tig * 4) =
            p.after ? __floats2bfloat162_rn((a0 + bv.x) * iv, (a1 + bv.y) * iv) : __floats2bfloat162_rn(fmaf(a0, iv, bv.x), fmaf(a1, iv, bv.y));
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int idx = v * 128 + (tid & 127), pr = idx >> 4, ch = idx & 15;
      const int i = iBase + (pr & 7), j = jBase + (pr >> 3);
      if (i < p.n && j < p.n) {
        uint4 val = *reinterpret_cast<const uint4*>(myP + pr * 256 + ((ch ^ (pr & 7)) << 4));
        const size_t zi = ((size_t)i * p.n + j) * C + ch * 8;
        if (p.residual != nullptr) {
          const uint4 q = *reinterpret_cast<const uint4*>(p.residual + zi);
          __nv_bfloat162* a = reinterpret_cast<__nv_bfloat162*>(&val);
          const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
          for (int e = 0; e < 4; ++e) a[e] = __hadd2(a[e], b[e]);
        }
        *reinterpret_cast<uint4*>(p.z + zi) = val;
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");   // the slabs are free for the next tile's products
  }
}

// 4-slab specialized S == 64 (nStepsS == 1) fused OPM forward:
//   - SLABS_P = 4 (32 KiB/WG): all 4 warps write their 8 KiB P slab simultaneously via stmatrix (no pk[64], 2x faster stmatrix).
//   - Cuts bar.sync per tile from 19 -> 7 and wgWait<0>() drains from 12 -> 4.
//   - Loads R (32 KiB) ONCE per tile instead of 4x across cg=0..3.
//   - Overlaps cg+1's mmaN256 with cg's kw=3 mmaN128, and prefetches p.residual into L2 during cg=3's mmaN128.
struct LayS64 {
  static constexpr int NST_R = 2, NST_L = 2, NST_W = 4, SLABS = 4;
  static constexpr int LB = 128 * BK_S * 2;          // 16 KiB
  static constexpr int RB = 256 * BK_S * 2;          // 32 KiB
  static constexpr int WB = C * BK_W * 2;            // 16 KiB
  static constexpr int PB_WG = SLABS * 8192;         // 32 KiB / WG
  static constexpr int R_O = 0;
  static constexpr int L_O = R_O + NST_R * RB;       // 64 KiB
  static constexpr int P_O = L_O + NST_L * LB;       // 96 KiB
  static constexpr int W_O = P_O + 2 * PB_WG;        // 160 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // 224 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST_R + 2 * NST_L + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16FusedK_s64 SMEM exceeds H100 227 KiB limit");
};

__global__ void __launch_bounds__(384) opm16FusedK_s64(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sR = sm + LayS64::R_O;
  uint8_t* sL = sm + LayS64::L_O;
  uint8_t* sP = sm + LayS64::P_O;
  uint8_t* sW = sm + LayS64::W_O;
  float* sBias = reinterpret_cast<float*>(sm + LayS64::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + LayS64::BAR_O);
  uint64_t *rFull = bars, *rEmpty = bars + LayS64::NST_R;
  uint64_t *lFull = rEmpty + LayS64::NST_R, *lEmpty = lFull + LayS64::NST_L;
  uint64_t *wFull = lEmpty + LayS64::NST_L, *wEmpty = wFull + LayS64::NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < LayS64::NST_R; ++s) { barInit(rFull + s, 1); barInit(rEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < LayS64::NST_L; ++s) { barInit(lFull + s, 1); barInit(lEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < LayS64::NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int rStep = 0, lStep = 0, wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 16, j0 = tj * 8;
        {
          const int sl = rStep & 1;
          const uint32_t ph = ((rStep >> 1) & 1) ^ 1;
          if (rStep >= LayS64::NST_R) barWait(rEmpty + sl, ph);
          uint8_t* dst = sR + sl * LayS64::RB;
          barExpect(rFull + sl, LayS64::RB);
          tma3(dst,         &p.mR, rFull + sl, 0, j0 * 32,       0);
          tma3(dst + 16384, &p.mR, rFull + sl, 0, (j0 + 4) * 32, 0);
          ++rStep;
        }
    #pragma unroll 1
    for (int cg = 0; cg < 4; ++cg) {
          {
            const int sl = lStep & 1;
            const uint32_t ph = ((lStep >> 1) & 1) ^ 1;
            if (lStep >= LayS64::NST_L) barWait(lEmpty + sl, ph);
            uint8_t* dst = sL + sl * LayS64::LB;
            barExpect(lFull + sl, LayS64::LB);
            tma3(dst,        &p.mL, lFull + sl, 0, i0,     cg * 8);
            tma3(dst + 8192, &p.mL, lFull + sl, 0, i0 + 8, cg * 8);
            ++lStep;
          }
          for (int kw = 0; kw < 4; ++kw) {
            const int sl = wStep & 3;
            const uint32_t ph = ((wStep >> 2) & 1) ^ 1;
            if (wStep >= LayS64::NST_W) barWait(wEmpty + sl, ph);
            uint8_t* dst = sW + sl * LayS64::WB;
            barExpect(wFull + sl, LayS64::WB);
            tma3(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            ++wStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * LayS64::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t lBase0 = su(sL + cw * 8192);
  const uint32_t rBase0 = su(sR);
  const uint32_t wBase0 = su(sW);

  int rStep = 0, lStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 16 + cw * 8, jBase = tj * 8;
    float inv0, inv1;
    if (p.norm != nullptr) {
      const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
      inv0 = __frcp_rn(__ldg(p.norm + (size_t)(iBase + (pr0 & 7)) * p.n + jBase + (pr0 >> 3)));
      inv1 = __frcp_rn(__ldg(p.norm + (size_t)(iBase + (pr1 & 7)) * p.n + jBase + (pr1 >> 3)));
    } else {
      const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
      int c0 = 0, c1 = 0;
      if (p.bw >= 4) {
        const uint4* bi = reinterpret_cast<const uint4*>(p.bits + (size_t)(iBase + (pr0 & 7)) * p.bw);
        const uint4* bj0 = reinterpret_cast<const uint4*>(p.bits + (size_t)(jBase + (pr0 >> 3)) * p.bw);
        const uint4* bj1 = reinterpret_cast<const uint4*>(p.bits + (size_t)(jBase + (pr1 >> 3)) * p.bw);
        for (int k = tig; k < p.bw / 4; k += 4) {
          const uint4 x = __ldg(bi + k), y0 = __ldg(bj0 + k), y1 = __ldg(bj1 + k);
          c0 += __popc(x.x & y0.x) + __popc(x.y & y0.y) + __popc(x.z & y0.z) + __popc(x.w & y0.w);
          c1 += __popc(x.x & y1.x) + __popc(x.y & y1.y) + __popc(x.z & y1.z) + __popc(x.w & y1.w);
        }
      } else {
        const unsigned* bi = p.bits + (size_t)(iBase + (pr0 & 7)) * p.bw;
        const unsigned* bj0 = p.bits + (size_t)(jBase + (pr0 >> 3)) * p.bw;
        const unsigned* bj1 = p.bits + (size_t)(jBase + (pr1 >> 3)) * p.bw;
        for (int k = tig; k < p.bw; k += 4) {
          const unsigned x = __ldg(bi + k);
          c0 += __popc(x & __ldg(bj0 + k));
          c1 += __popc(x & __ldg(bj1 + k));
        }
      }
      c0 += __shfl_xor_sync(~0u, c0, 1); c0 += __shfl_xor_sync(~0u, c0, 2);
      c1 += __shfl_xor_sync(~0u, c1, 1); c1 += __shfl_xor_sync(~0u, c1, 2);
      inv0 = __frcp_rn(fmaxf((float)c0, p.dmin) + p.doff);
      inv1 = __frcp_rn(fmaxf((float)c1, p.dmin) + p.doff);
    }

    const int r_sl = rStep & 1;
    const uint32_t r_ph = (rStep >> 1) & 1;
    barWait(rFull + r_sl, r_ph);
    const uint64_t dB = desc128(rBase0 + (uint32_t)(r_sl * LayS64::RB));

    float accOut[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accOut[i] = 0.f;
    int pendingW = -1;

#pragma unroll 1
    for (int cg = 0; cg < 4; ++cg) {
      const int l_sl = lStep & 1;
      const uint32_t l_ph = (lStep >> 1) & 1;
      barWait(lFull + l_sl, l_ph);
      const uint64_t dA = desc128(lBase0 + (uint32_t)(l_sl * LayS64::LB));

      float accP[128];
#pragma unroll
      for (int i = 0; i < 128; ++i) accP[i] = 0.f;
      wgFence();
      mmaN256<0>(accP, dA, dB);
      mmaN256<1>(accP, dA + 2ull, dB + 2ull);
      mmaN256<1>(accP, dA + 4ull, dB + 4ull);
      mmaN256<1>(accP, dA + 6ull, dB + 6ull);
      wgCommit();
      wgWait<0>();
      if (pendingW >= 0) {
        if (wlead) barArrive(wEmpty + pendingW);
        pendingW = -1;
      }
      if (wlead) barArrive(lEmpty + l_sl);
      if (cg == 3 && wlead) barArrive(rEmpty + r_sl);
      ++lStep;

      if (cg > 0) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      // All 4 warps pack & stmatrix directly into their own 8 KiB slab simultaneously!
      {
        const uint32_t slab_u = myP_u + (uint32_t)(wiw * 8192);
        const int st_r = lane & 7, st_mq = lane >> 3;
        const uint32_t aLo = slab_u + (uint32_t)(st_r * 128 + ((st_mq ^ st_r) << 4));
        const uint32_t aHi = slab_u + (uint32_t)(st_r * 128 + (((st_mq + 4) ^ st_r) << 4));
#pragma unroll
        for (int jl = 0; jl < 8; ++jl) {
          uint32_t lo[4], hi[4];
#pragma unroll
          for (int db = 0; db < 4; ++db) {
            const int cb = jl * 4 + db;
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(accP[cb * 4 + 0], accP[cb * 4 + 1]);
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(accP[cb * 4 + 2], accP[cb * 4 + 3]);
            lo[db] = *reinterpret_cast<const uint32_t*>(&h0);
            hi[db] = *reinterpret_cast<const uint32_t*>(&h1);
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(aLo + (uint32_t)(jl * 1024)), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(aHi + (uint32_t)(jl * 1024)), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

      if (cg == 3 && p.residual != nullptr) {
        // Prefetch all 64 pairs x 256B = 128 cache lines of p.residual into L2 while kw=0..3 mmaN128 runs!
        const int pr = (tid & 127) >> 1, ch_half = (tid & 1) * 64;
        const int i = iBase + (pr & 7), j = jBase + (pr >> 3);
        if (i < p.n && j < p.n) {
          const void* rp = p.residual + ((size_t)i * p.n + j) * C + ch_half;
          asm volatile("prefetch.global.L2 [%0];\n" :: "l"(rp));
        }
      }

      int prevW = 0;
#pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int sl = wStep & 3;
        const uint32_t ph = (wStep >> 2) & 1;
        barWait(wFull + sl, ph);
        ++wStep;
        const uint64_t dAk = desc128(myP_u + (uint32_t)(kw * 8192));
        const uint64_t dWk = desc128(wBase0 + (uint32_t)(sl * LayS64::WB));
        wgFence();
        if (cg == 0 && kw == 0) {
          mmaN128<0>(accOut, dAk, dWk);
          mmaN128<1>(accOut, dAk + 2ull, dWk + 2ull);
          mmaN128<1>(accOut, dAk + 4ull, dWk + 4ull);
          mmaN128<1>(accOut, dAk + 6ull, dWk + 6ull);
        } else {
          mmaN128<1>(accOut, dAk, dWk);
          mmaN128<1>(accOut, dAk + 2ull, dWk + 2ull);
          mmaN128<1>(accOut, dAk + 4ull, dWk + 4ull);
          mmaN128<1>(accOut, dAk + 6ull, dWk + 6ull);
        }
        wgCommit();
        if (kw > 0) {
          wgWait<1>();
          if (wlead) barArrive(wEmpty + prevW);
        }
        prevW = sl;
      }
      if (cg == 3) {
        wgWait<0>();
        if (wlead) barArrive(wEmpty + prevW);
      } else {
        pendingW = prevW;
      }
    }
    ++rStep;

    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 bv = *reinterpret_cast<const float2*>(sBias + nb * 8 + tig * 2);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float a0 = accOut[nb * 4 + 2 * r], a1 = accOut[nb * 4 + 2 * r + 1], iv = r ? inv1 : inv0;
        *reinterpret_cast<__nv_bfloat162*>(myP + (wiw * 16 + g + 8 * r) * 256 + ((nb ^ g) << 4) + tig * 4) =
            p.after ? __floats2bfloat162_rn((a0 + bv.x) * iv, (a1 + bv.y) * iv) : __floats2bfloat162_rn(fmaf(a0, iv, bv.x), fmaf(a1, iv, bv.y));
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int idx = v * 128 + (tid & 127), pr = idx >> 4, ch = idx & 15;
      const int i = iBase + (pr & 7), j = jBase + (pr >> 3);
      if (i < p.n && j < p.n) {
        uint4 val = *reinterpret_cast<const uint4*>(myP + pr * 256 + ((ch ^ (pr & 7)) << 4));
        const size_t zi = ((size_t)i * p.n + j) * C + ch * 8;
        if (p.residual != nullptr) {
          const uint4 q = *reinterpret_cast<const uint4*>(p.residual + zi);
          __nv_bfloat162* a = reinterpret_cast<__nv_bfloat162*>(&val);
          const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
          for (int e = 0; e < 4; ++e) a[e] = __hadd2(a[e], b[e]);
        }
        *reinterpret_cast<uint4*>(p.z + zi) = val;
      }
    }
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  }
}
}  // namespace cf16
