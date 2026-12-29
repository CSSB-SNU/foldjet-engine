// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/opm16fused90.cuh:opm16Fused3WgK
// (opm16Fused3WgBody<false>) and its helpers. Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per
// docs/credits-colabfold-cuda.md.
//
// "THE BEERWARE LICENSE" (Revision 42): Sergey Ovchinnikov wrote this file. As long as you retain this notice you can do whatever you want with
// this stuff. If we meet some day, and you think this stuff is worth it, you can buy me a beer in return.
//
// EXPERIMENTAL, opt-in (build define FJE_OPM_F16ACC, env FOLDJET_ENGINE_OPM_F16ACC=1; never the default): upstream's approximation-gated
// (--approx >= 1) 3-warpgroup outer product mean. 24 i x 8 j = 192 pairs a tile, one producer warpgroup + three consumer warpgroups.
// Phase 1 (sum over s of L R) accumulates in fp16 on wgmma m64n256k16.f16.f16.f16 with L / R pre-scaled by 2^-shift (shift = ceil(log2(S / 32)),
// split between the operands by the prologue); its fp16 accumulator is the fp16 A operand of phase 3 (fp32 accumulation with an fp16 weight);
// the epilogue multiplies by 2^shift. Changes against upstream, each marked [fje]: the left operand read from this engine's [i][c][s] layout by a
// 3-D TMA box (as opm_fused_cf.cuh), the pair divisor from the mask bit rows, this engine's normalisation order, a bf16 update rounded before an
// optional bf16 residual is added, a separate bf16 output; the overflow flag (upstream's LF_FL_PVOVF) is a caller-given word, set when an update
// is not finite (upstream then reruns the pass with the exact form).
// Included by opm_epilogue.cu inside namespace opm_fused, after opm_fused_cf.cuh (helpers of namespace cf16 reused).
namespace cf3wg {
using cf16::O; using cf16::C; using cf16::BK_S; using cf16::BK_W; using cf16::NST; using cf16::NST_W;
using cf16::su; using cf16::barInit; using cf16::barArrive; using cf16::barExpect; using cf16::barWait; using cf16::tma3; using cf16::desc128;
using cf16::wgFence; using cf16::wgCommit; using cf16::wgWait; using cf16::decodeTile;

struct Params {
  CUtensorMap mL;      // [fje] A2 f16 [n][32 c][S] seen as dims {S, n, 32}, box {64, 8, 8}, 128B swizzle: rows [8 c][8 i]
  CUtensorMap mR;      // BT f16 [n*32][S]:         dims {S, n*32},        box {64, 128},   128B swizzle
  CUtensorMap mW;      // Wout [128][1024] f16:     dims {1024, 128},      box {64, 128},   128B swizzle
  const float* bias;
  const unsigned* bits;                      // [fje] mask bit rows [n][bw]
  const __nv_bfloat16* residual;             // [fje] or null
  __nv_bfloat16* z;
  unsigned* ovf;                             // [fje] or null: set to 1 where an update is not finite
  int n, Sp, bw, tilesI, tilesJ, tiles;
  float dmin, doff, up;                      // [fje] divisor = max(count, dmin) + doff; up = 2^shift
  bool after;                                // [fje] this engine's sense: (product + bias) / divisor
};

// 3-consumer-WG (24 i x 8 j = 192 pairs/CTA) layout:
// 1 producer WG @ 32 regs + 3 consumer WGs @ 160 regs (128 avg regs, 0 spills, 224 KiB SMEM).
struct Lay3 {
  static constexpr int NC = 3, SLABS_P3 = 1;
  static constexpr int LB = NC * 64 * BK_S * 2;      // 24 KiB (3 WGs x 64 rows x 64 halfs)
  static constexpr int RB = 256 * BK_S * 2;          // 32 KiB
  static constexpr int LRB = LB + RB;                // 56 KiB / stage
  static constexpr int WB = C * BK_W * 2;            // 16 KiB / stage
  static constexpr int PB_WG = SLABS_P3 * 8192;      // 8 KiB / WG
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;       // 168 KiB
  static constexpr int W_O = P_O + NC * PB_WG;       // +24 KiB = 192 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // +32 KiB = 224 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16Fused90 Lay3 SMEM exceeds H100 227 KiB limit");
};

template <int SD>
__device__ __forceinline__ void mmaN256_f16(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
__device__ __forceinline__ void mmaN128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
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

__global__ void __launch_bounds__(512) opm16Fused3WgK(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + Lay3::LR_O;
  uint8_t* sP  = sm + Lay3::P_O;
  uint8_t* sW  = sm + Lay3::W_O;
  float* sBias = reinterpret_cast<float*>(sm + Lay3::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + Lay3::BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST;
  uint64_t *wFull = bars + 2 * NST, *wEmpty = wFull + NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, Lay3::NC * 4); }
#pragma unroll
    for (int s = 0; s < NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, Lay3::NC * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // [fje] the guard (cf16::opm16FusedK<true>) may be scheduled; it waits for this grid

  const int nStepsS = p.Sp >> 6;
  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int lrStep = 0, wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 24, j0 = tj * 8;
        for (int cg = 0; cg < 4; ++cg) {
          for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay3::LRB;
            barExpect(lrFull + sl, Lay3::LRB);
            tma3(dst,          &p.mL, lrFull + sl, ks * 64, i0,      cg * 8);   // [fje] (s, i, c)
            tma3(dst + 8192,   &p.mL, lrFull + sl, ks * 64, i0 + 8,  cg * 8);
            tma3(dst + 16384,  &p.mL, lrFull + sl, ks * 64, i0 + 16, cg * 8);
            tma3(dst + 24576,  &p.mR, lrFull + sl, ks * 64, j0 * 32,       0);
            tma3(dst + 40960,  &p.mR, lrFull + sl, ks * 64, (j0 + 4) * 32, 0);
            ++lrStep;
          }
          for (int kw = 0; kw < 4; ++kw) {
            const int sl = wStep & 1;
            const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
            if (wStep >= NST_W) barWait(wEmpty + sl, ph);
            uint8_t* dst = sW + sl * Lay3::WB;
            barExpect(wFull + sl, Lay3::WB);
            tma3(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            ++wStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * Lay3::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t aBase0 = su(sLR + cw * 8192);
  const uint32_t bBase0 = su(sLR + Lay3::LB);
  const uint32_t wBase0 = su(sW);

  int lrStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 24 + cw * 8, jBase = tj * 8;
    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int i0 = iBase + (pr0 & 7), j0 = jBase + (pr0 >> 3);
    const int i1 = iBase + (pr1 & 7), j1 = jBase + (pr1 >> 3);
    const bool ok0 = (i0 < p.n && j0 < p.n);
    const bool ok1 = (i1 < p.n && j1 < p.n);
    // [fje] the divisors of this lane group's two pairs, from the mask bit rows (rows past n clamped; their pairs are not stored)
    float inv0, inv1;
    {
      const uint4* bi = reinterpret_cast<const uint4*>(p.bits + (size_t)min(i0, p.n - 1) * p.bw);
      const uint4* bj0 = reinterpret_cast<const uint4*>(p.bits + (size_t)min(j0, p.n - 1) * p.bw);
      const uint4* bj1 = reinterpret_cast<const uint4*>(p.bits + (size_t)min(j1, p.n - 1) * p.bw);
      int c0 = 0, c1 = 0;
      for (int k = tig; k < p.bw / 4; k += 4) {
        const uint4 x = __ldg(bi + k), y0 = __ldg(bj0 + k), y1 = __ldg(bj1 + k);
        c0 += __popc(x.x & y0.x) + __popc(x.y & y0.y) + __popc(x.z & y0.z) + __popc(x.w & y0.w);
        c1 += __popc(x.x & y1.x) + __popc(x.y & y1.y) + __popc(x.z & y1.z) + __popc(x.w & y1.w);
      }
      c0 += __shfl_xor_sync(~0u, c0, 1); c0 += __shfl_xor_sync(~0u, c0, 2);
      c1 += __shfl_xor_sync(~0u, c1, 1); c1 += __shfl_xor_sync(~0u, c1, 2);
      inv0 = 1.f / (fmaxf((float)c0, p.dmin) + p.doff);
      inv1 = 1.f / (fmaxf((float)c1, p.dmin) + p.doff);
    }
    float accOut[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accOut[i] = 0.f;
    for (int cg = 0; cg < 4; ++cg) {
      uint32_t accP[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) accP[i] = 0u;
      int prevSl = 0;
      auto stepKs = [&](auto sdTag) {
        constexpr int SD = decltype(sdTag)::value;
        const int sl = lrStep % NST;
        const uint32_t ph = (lrStep / NST) & 1;
        barWait(lrFull + sl, ph);
        const uint64_t dA = desc128(aBase0 + (uint32_t)(sl * Lay3::LRB));
        const uint64_t dB = desc128(bBase0 + (uint32_t)(sl * Lay3::LRB));
        wgFence();
        mmaN256_f16<SD>(accP, dA, dB);
        mmaN256_f16<1>(accP, dA + 2ull, dB + 2ull);
        mmaN256_f16<1>(accP, dA + 4ull, dB + 4ull);
        mmaN256_f16<1>(accP, dA + 6ull, dB + 6ull);
        wgCommit();
        if constexpr (SD == 1) {
          wgWait<1>();
          if (wlead) barArrive(lrEmpty + prevSl);
        }
        prevSl = sl;
        ++lrStep;
      };
      if (nStepsS > 0) {
        stepKs(std::integral_constant<int, 0>{});
        for (int ks = 1; ks < nStepsS; ++ks) stepKs(std::integral_constant<int, 1>{});
        wgWait<0>();
        if (wlead) barArrive(lrEmpty + prevSl);
      }

      uint32_t pk[64];
#pragma unroll
      for (int jl = 0; jl < 8; ++jl)
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const int cb = jl * 4 + db;
          pk[jl * 8 + db]     = accP[cb * 2 + 0];
          pk[jl * 8 + 4 + db] = accP[cb * 2 + 1];
        }

      auto stepB = [&](int b, auto sdTag) {
        constexpr int SD = decltype(sdTag)::value;
        if constexpr (SD == 1) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == b) {
          const int r = lane & 7, mq = lane >> 3;
          const uint32_t aLo = myP_u + (uint32_t)(r * 128 + ((mq ^ r) << 4));
          const uint32_t aHi = myP_u + (uint32_t)(r * 128 + (((mq + 4) ^ r) << 4));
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
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        const int sl = wStep & 1;
        const uint32_t ph = (wStep >> 1) & 1;
        barWait(wFull + sl, ph);
        const uint64_t dA = desc128(myP_u);
        const uint64_t dB = desc128(wBase0 + (uint32_t)(sl * Lay3::WB));
        wgFence();
        mmaN128<SD>(accOut, dA, dB);
        mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
        mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
        mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
        wgCommit();
        wgWait<0>();
        if (wlead) barArrive(wEmpty + sl);
        ++wStep;
      };
      if (cg == 0) {
        stepB(0, std::integral_constant<int, 0>{});
        stepB(1, std::integral_constant<int, 1>{});
        stepB(2, std::integral_constant<int, 1>{});
        stepB(3, std::integral_constant<int, 1>{});
      } else {
        stepB(0, std::integral_constant<int, 1>{});
        stepB(1, std::integral_constant<int, 1>{});
        stepB(2, std::integral_constant<int, 1>{});
        stepB(3, std::integral_constant<int, 1>{});
      }
    }

    // [fje] epilogue: up x product, this engine's divisor / bias order, bf16 update, + bf16 residual, bf16 store; a non-finite update sets p.ovf
    bool bad = false;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const bool ok = r ? ok1 : ok0;
      if (!ok) continue;
      const int i = r ? i1 : i0, j = r ? j1 : j0;
      const float iv = r ? inv1 : inv0;
      const size_t zi = ((size_t)i * p.n + j) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const float a0 = p.up * accOut[nb * 4 + 2 * r], a1 = p.up * accOut[nb * 4 + 2 * r + 1];
        const float v0 = p.after ? (a0 + bv.x) * iv : fmaf(a0, iv, bv.x);
        const float v1 = p.after ? (a1 + bv.y) * iv : fmaf(a1, iv, bv.y);
        bad |= !isfinite(v0) || !isfinite(v1);
        __nv_bfloat162 h = __floats2bfloat162_rn(v0, v1);
        if (p.residual != nullptr) h = __hadd2(h, *reinterpret_cast<const __nv_bfloat162*>(p.residual + zi + col));
        *reinterpret_cast<__nv_bfloat162*>(p.z + zi + col) = h;
      }
    }
    if (bad && p.ovf != nullptr) atomicExch(p.ovf, 1u);
  }
}
}  // namespace cf3wg
