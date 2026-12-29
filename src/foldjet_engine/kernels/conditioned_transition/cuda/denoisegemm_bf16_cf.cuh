// denoisegemm_bf16_cf.cuh -- DEVICE BODIES ONLY of the DiT GEMM forms of colabfold-cuda, re-instantiated in bf16.
//
// Device code derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853 (branch opus-55-opt-h100),
// af3/src/denoisegemm90.cuh: f16ZeroY1WgK (l.1961), f16ZeroY192x96K (l.3380), f16Tile192_3WgWsPersistK (l.4750), the
// mbarrier / TMA / wgmma helpers (l.98-152) and the wgmma f16 atoms n96 / n128 / n192.
// Beerware (Sergey Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md.
//
// What was changed against the cf source (every changed line carries "[fje]"; nothing else was edited):
//   * operand type f16 -> bf16 (the wgmma atoms read .bf16.bf16, accumulation stays f32; stores convert with
//     cvt.rn.bf16x2.f32 instead of cvt.rn.f16x2.f32; half -> __nv_bfloat16); the k16 instruction shapes, descriptors
//     and tile maps are identical for both operand types.
//   * the HACC (f16-accumulate) template arms, dgStoreAndCheck / liveM, the LD / FUSE_RES / QG8 options and the fp8 side
//     paths are removed (plan 6.6: not copied). The accumulators are f32 only.
//   * ZeroYP / F16N256P are replaced by the minimal parameter structs below (the cf structs carry fp8 / HACC / FUSE_RES fields).
//   * the epilogue (store8): cf permutes the weight's output rows (PERM32, one extra weight copy a weight version) so that each lane holds eight
//     consecutive output channels; here the weight keeps its natural order and the four lanes of a quad transpose their packed bf16 pairs
//     (three shfl.xor), so no weight copy is made (a per-replay repack cost under a non-static capture). A bias epilogue (BIAS): the q|k|v|g projection adds its bias row in f32 before the single bf16 rounding, as cuBLAS's
//     bias epilogue does (cf's q bias lives in its q-norm kernel).
//   * PDL_WAIT() / PDL_TRIGGER() are the cf macros; the glue defines them (a `pdl_wait()` hook for the PDL work is
//     the one place to edit; launched without the programmatic attribute both are no-ops).
// What cf's f16 path relied on that bf16 does not have: f16 has 11 mantissa bits and a 6.1e4 range; cf's plain path kept
// its activations inside the f16 range (overflow detection / retry exists only in the HACC arms removed here). bf16 has
// 8 mantissa bits and the fp32 range: no overflow handling is needed, and the output rounding is the same one the engine's
// cuBLAS bf16 GEMMs apply (f32 accumulate, one rn rounding).
#pragma once
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>
#include <type_traits>

#ifndef PDL_WAIT
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif
#ifndef PDL_TRIGGER
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#endif

namespace dgbf {

// [fje] minimal parameter blocks (cf: ZeroYP / F16N256P)
struct ZeroYP {
  CUtensorMap tmX, tmW;
  __nv_bfloat16* out;
  const __nv_bfloat16* bias;   // [fje] N bf16 or nullptr
  int M, N, K;
};
struct F16N256P {
  CUtensorMap tmX, tmW;
  __nv_bfloat16* out;
  const __nv_bfloat16* bias;   // [fje]
  int M, N, K, mTiles;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint64_t* b, uint32_t c) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};\n"
               :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// --- bf16 wgmma atoms (cf: wgmma_bf16_*; operand type f16 -> bf16, f32 accumulate) ---
template <int SD> __device__ __forceinline__ void wgmma_bf16_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_bf16_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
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
template <int SD> __device__ __forceinline__ void wgmma_bf16_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}
__device__ __forceinline__ uint32_t pack_b2(float a, float b) {   // [fje] cf: pack_h2 (cvt.rn.f16x2.f32)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
// [fje] the epilogue of all three kernels. cf stores eight consecutive output channels a lane with one STG.128 and gets them in one
// lane by permuting the weight's output rows (kMajorPerm32K, a per-weight copy). Here the weight keeps its natural order and the quad
// (the four lanes that share a row, lane & 3 = q) transposes its packed bf16 pairs instead: lane q holds, for each 8-channel group
// j of a 32-channel block, the pair of channels 8 j + 2 q, +1; it needs the pairs of group q from the four lanes (channels 8 q + 2 p,
// +1 from lane p). Three shfl.xor of one 32-bit word each. The optional bias is added in f32 before the one rn rounding.
// `dst` = the row's 32-channel group base + 8 q, `bias` = the group's first channel (or unused), `acc` offsets as cf (b = 16 gg, o = 0 / 2).
__device__ __forceinline__ uint32_t sel4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int i) {
  return i == 0 ? a0 : (i == 1 ? a1 : (i == 2 ? a2 : a3));
}
template <bool BIAS, int N>
__device__ __forceinline__ void store8(__nv_bfloat16* dst, const float (&acc)[N], int b, int o, const __nv_bfloat16* bias) {
  const int q = threadIdx.x & 3;
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float x0 = acc[b + o + 4 * j], x1 = acc[b + o + 4 * j + 1];
    if constexpr (BIAS) {
      const uint32_t bw = *reinterpret_cast<const uint32_t*>(bias + 8 * j + 2 * q);
      x0 += __uint_as_float(bw << 16);
      x1 += __uint_as_float(bw & 0xffff0000u);
    }
    w[j] = pack_b2(x0, x1);
  }
  uint32_t r[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t send = sel4(w[0], w[1], w[2], w[3], q ^ s);
    const uint32_t recv = s == 0 ? send : __shfl_xor_sync(0xffffffffu, send, s);
#pragma unroll
    for (int p = 0; p < 4; ++p) r[p] = ((q ^ p) == s) ? recv : r[p];
  }
  *reinterpret_cast<uint4*>(dst) = make_uint4(r[0], r[1], r[2], r[3]);
}
#endif   // __CUDA_ARCH_FEAT_SM90_ALL

// ---- cf f16ZeroY1WgK -> bf16: 1-WG 64x128 tile, PERM32 weights, direct STG.128 epilogue, non-persistent (grid = N/128 x M/64) ----
template <int ST, int KFIX = 0, bool MT_FAST = false, bool BIAS = false>   // [fje] BIAS
__global__ void __launch_bounds__(128, 1)
bf16ZeroY1WgK(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 128, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)(MT_FAST ? blockIdx.y : blockIdx.x) * BN;
  const int m0 = (int)(MT_FAST ? blockIdx.x : blockIdx.y) * BM;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[64];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_bf16_n128<SD>(acc, dA,        dB);
    wgmma_bf16_n128<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_bf16_n128<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_bf16_n128<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.M) {
      __nv_bfloat16* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        store8<BIAS>(dst + gg * 32, acc, gg * 16, o, p.bias + n0 + gg * 32);   // [fje] cf: pack_h2 x4 + STG.128 (here: quad transpose, natural weight order)
      }
    }
  }
#endif
}


// ---- cf f16ZeroY192x96K -> bf16: 3-WG 192x96 tile (384 thr), one tile a CTA, exact one wave at 1536 < M <= 3072 rows ----
// 3-WG FP16 X @ W^T (BM=192, BN=96, BK=64, ST=6, 384 thr, 221 KiB SMEM) with PERM32 weights + ZeroY direct STG.128 + PDL.
// Exact 1 wave (128 CTAs) at L=600 (M=3008) and exact 2 waves (256 CTAs) at L=1200 (M=6000) for N=768 OUT & DOWN!
template <int ST, int KFIX = 0, bool BIAS = false>   // [fje] cf: bool HACC (removed), BIAS added
__global__ void __launch_bounds__(384, 1)
bf16ZeroY192x96K(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 96, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN, m0 = (int)blockIdx.y * BM;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) {
      tma_load_2d(sA,               &p.tmX, bars + 0, 0, m0);
      tma_load_2d(sA + 96 * BK * 2, &p.tmX, bars + 0, 0, m0 + 96);
    }
  }
  __syncthreads();
  if (tid == 32) {
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        tma_load_2d(sA + s * AB,               &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, bars + s, s * BK, m0 + 96);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[48];   // [fje] cf: HACC ? 1 : 48 (the f16-accumulate arm is removed)
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
      wgmma_bf16_n96<SD>(acc, dA,        dB);
      wgmma_bf16_n96<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_bf16_n96<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_bf16_n96<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,               &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB,               &p.tmX, bars + rs, nxtCh * BK, m0);
        tma_load_2d(sA + rs * AB + 96 * BK * 2, &p.tmX, bars + rs, nxtCh * BK, m0 + 96);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      __nv_bfloat16* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      const int o = side ? 2 : 0;
#pragma unroll
      for (int gg = 0; gg < 3; ++gg) {
        store8<BIAS>(dst + gg * 32, acc, gg * 16, o, p.bias + n0 + gg * 32);   // [fje] cf: pack_h2 x4 + STG.128 (here: quad transpose, natural weight order)
      }
    }
  }
#endif
}

// ---- cf f16Tile192_3WgWsPersistK -> bf16: persistent 1 TMA + 3 math WGs, 192x192 tiles, 3-way ping-pong over the ring ----
// Persistent warp-specialized 3-math-WG + 1-TMA-WG FP16 192x192 ZeroY GEMM (512 thr, setmaxnreg 32/160, ST=4 = 192.125 KiB).
// Targets L=600 (256 tiles = 2 rounds): eliminates 2nd-wave launch ramp and per-chunk __syncthreads with 3-way ring ping-pong.
template <int ST, int KFIX = 768, bool BIAS = false>   // [fje] cf: bool HACC, bool LD (removed), BIAS added
__global__ void __launch_bounds__(512, 1)
bf16Tile192_3WgWsPersistK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BK = 64;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int nTilesN = p.N / BN;
  const int totalTiles = p.mTiles * nTilesN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");   // [fje] cf: if constexpr (!HACC)
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          if (nch > 0) {
            mbar_expect(full + 0, SB);
            tma_load_2d(sB,               &p.tmW, full + 0, 0, n0);
            tma_load_2d(sB + 96 * BK * 2, &p.tmW, full + 0, 0, n0 + 96);
          }
          PDL_WAIT();
          PDL_TRIGGER();
          if (nch > 0) {
            tma_load_2d(sA,               &p.tmX, full + 0, 0, m0);
            tma_load_2d(sA + 96 * BK * 2, &p.tmX, full + 0, 0, m0 + 96);
            ++u;
          }
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            if (s < nch) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB,               &p.tmW, full + s, s * BK, n0);
              tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
              tma_load_2d(sA + s * AB,               &p.tmX, full + s, s * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
              ++u;
            }
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,               &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 96);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,               &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 96);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");   // [fje] cf: if constexpr (!HACC)
  if ((int)blockIdx.x >= totalTiles) return;
  const int cw = wg - 1, g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
  auto barSync256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); };
  auto barArr256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); };
  if (cw != 0) barSync256(myBar);

  auto step192 = [&](auto sdTag, auto& acc, int st) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
    const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB));
    wgmma_fence();
      wgmma_bf16_n192<SD>(acc, dA,        dB);
      wgmma_bf16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_bf16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_bf16_n192<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };

  int u = 0;
  const int nPairs = nch >> 1;
  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
    const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
    const int m0 = mt * BM, n0 = nt * BN;
    float acc[96];   // [fje] cf: std::conditional_t<HACC, uint32_t[48], float[96]>
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      step192(sdTag, acc, s0);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      step192(std::integral_constant<int, 1>{}, acc, s1);
      wgmma_wait<1>();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        barArr256(nxtBar);
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        barSync256(myBar);
      } else {
        if (cw < 2 || hasNext) barArr256(nxtBar);
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0;
          if (row < p.M) {
            __nv_bfloat16* dst = p.out + (size_t)row * p.N + n0 + tig * 8;   // [fje] cf: (LD ? p.ld : p.N)
            const int o = side ? 2 : 0;
#pragma unroll
            for (int gg = 0; gg < 6; ++gg)
              store8<BIAS>(dst + gg * 32, acc, gg * 16, o, p.bias + n0 + gg * 32);   // [fje] cf: pack_h2 x4 + STG.128 (here: quad transpose, natural weight order)
          }
        }
        if (hasNext) barSync256(myBar);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
#endif
}



// =====================================================================================================================================
// ---- cf f16Short64xBMK (HACC = false) -> bf16: transposed one-wave tile for short M. The WEIGHT is the wgmma M (64 output channels a
// CTA), the token rows are the wgmma N (BM = 48 or 24 rows a CTA): N = 768 gives 12 x ceil(M / BM) CTAs, one wave of 132 SMs up to
// M = 528 (BM 48) / 264 (BM 24) where a 64-row tile leaves most SMs idle. f32 accumulation, one rn rounding (the same products as cuBLAS's
// bf16 GEMM; only the order of the k sums differs). 128 threads, one warpgroup, ST-stage TMA ring, PRE_W weight stages issued before
// the PDL wait (weights are not written by the predecessor; the rows are loaded after it).
//
// Device code derived from sokrypton/colabfold-cuda @ 3dc910bf (commit 177076c4, PR #870 "exact Hopper SHORT132 1-wave kernels for
// short-M diffusion GEMMs", BIO-RAT), af3/src/toma_short90.cuh: f16Short64xBMK (l.498), wgmma_f16_n24 / n48 atoms. Beerware.
// Changed against cf (marked [fje]):
//   * f16 -> bf16 operands (.bf16.bf16 atoms, cvt.rn.bf16x2.f32 -> here a scalar bf16 store), the HACC arm and the overflow check removed;
//   * cf's weights are PERM32-permuted so that a lane's two accumulator rows unpermute to adjacent channels (storePairSmem); here the weight
//     keeps its natural order and each accumulator is staged as one bf16 into sOut[token][72] (conflict-free: lanes of a quad are 8 banks
//     apart, the 8 g-lanes share 4 words), then 16-byte row stores as cf;
//   * cf's `warm` byte load (a no-op on the result) dropped.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int SD> __device__ __forceinline__ void wgmma_bf16_n24(float (&d)[12], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, %14, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),
      "+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_bf16_n48(float (&d)[24], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, %26, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23])
    : "l"(da), "l"(db), "n"(SD));
}
#endif   // __CUDA_ARCH_FEAT_SM90_ALL

template <int BM, int KFIX, int ST, int PRE_W>
__global__ void __launch_bounds__(128, 1)
bf16Short64xBMK(const __grid_constant__ ZeroYP p) {   // [fje] cf: ShortOutDownP (fp8 alpha / pvOvf / liveM / warm fields unused)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM == 48 || BM == 24, "BM must be 48 or 24");
  constexpr int BW = 64, BK = 64, WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
  constexpr int NCH = KFIX >> 6;
  static_assert(BM * 72 * 2 <= ST * SB, "sOut fits the ring");
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW;
  const int m0 = (int)blockIdx.y * BM;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmX));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dW0 = desc_sw128(smem_u32(sW));
  const uint64_t dX0 = desc_sw128(smem_u32(sX));
  float acc[BM / 2];   // [fje] cf: HACC ? 1 : BM / 2 (the f16-accumulate arm is removed)
  auto mma4 = [&](auto sdTag, uint64_t dW, uint64_t dX) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BM == 48) {
      wgmma_bf16_n48<SD>(acc, dW,        dX);
      wgmma_bf16_n48<1> (acc, dW + 2ull, dX + 2ull);
      wgmma_bf16_n48<1> (acc, dW + 4ull, dX + 4ull);
      wgmma_bf16_n48<1> (acc, dW + 6ull, dX + 6ull);
    } else {
      wgmma_bf16_n24<SD>(acc, dW,        dX);
      wgmma_bf16_n24<1> (acc, dW + 2ull, dX + 2ull);
      wgmma_bf16_n24<1> (acc, dW + 4ull, dX + 4ull);
      wgmma_bf16_n24<1> (acc, dW + 6ull, dX + 6ull);
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dW0, dX0);
#pragma unroll 4
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dW0 + (uint64_t)(cur * (WB >> 4)),
         dX0 + (uint64_t)(cur * (XB >> 4)));
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sW + rs * WB, &p.tmW, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sX + rs * XB, &p.tmX, bars + rs, nxtCh * BK, m0);
        }
      }
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  // [fje] epilogue: cf packs the unpermuted channel pair (storePairSmem); natural weight order -> one bf16 per accumulator.
  __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(sm);
  const int g = lane >> 2, tig = lane & 3;
  const int cLo = wiw * 16 + g, cHi = cLo + 8;
#pragma unroll
  for (int j = 0; j < BM / 8; ++j) {
    const int t0 = j * 8 + tig * 2;
    sOut[t0 * 72 + cLo]       = __float2bfloat16_rn(acc[4 * j + 0]);
    sOut[(t0 + 1) * 72 + cLo] = __float2bfloat16_rn(acc[4 * j + 1]);
    sOut[t0 * 72 + cHi]       = __float2bfloat16_rn(acc[4 * j + 2]);
    sOut[(t0 + 1) * 72 + cHi] = __float2bfloat16_rn(acc[4 * j + 3]);
  }
  __syncthreads();

  const int col8 = (tid & 7) * 8;
  const int r0 = tid >> 3;
  if constexpr (BM == 48) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int r = r0 + k * 16;
      if (m0 + r < p.M)
        *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r) * p.N + n0 + col8) =
            *reinterpret_cast<const uint4*>(sOut + r * 72 + col8);
    }
  } else {
    if (m0 + r0 < p.M)
      *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r0) * p.N + n0 + col8) =
          *reinterpret_cast<const uint4*>(sOut + r0 * 72 + col8);
    if (r0 < 8 && m0 + r0 + 16 < p.M)
      *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r0 + 16) * p.N + n0 + col8) =
          *reinterpret_cast<const uint4*>(sOut + (r0 + 16) * 72 + col8);
  }
#endif
}

// ---- cf f16ShortQkv64K (HACC = false) -> bf16: 1-WG 64 x BN (BN 192, or 96 up to M 256) one-wave tile for the q|k|v|g product at short M
// (N 3072, K 768: 16 x ceil(M / 64) CTAs, 128 at M 512). Device code derived from sokrypton/colabfold-cuda @ 3dc910bf (commit 177076c4,
// PR #870, BIO-RAT), af3/src/toma_short90.cuh: f16ShortQkv64K (l.804). Changed against cf (marked [fje]): bf16 operands, the HACC arm and
// the overflow check removed, `warm` dropped, N a parameter (cf: 3072), and the epilogue is store8 (natural weight order, quad transpose,
// optional bias in f32 before the one rounding) where cf stores PERM32 pairs.
template <int BN, int ST, int PRE_W, bool BIAS>
__global__ void __launch_bounds__(128, 1)
bf16ShortQkv64K(const __grid_constant__ ZeroYP p) {   // [fje] cf: ShortQkvP
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BN == 192 || BN == 96, "BN must be 192 or 96");
  constexpr int BM = 64, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  constexpr int NCH = 12;   // K 768
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM;
  const int n0 = (int)blockIdx.y * BN;

  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 96) {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    } else {
      tma_load_2d(sB + s * BB,               &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, ch * BK, n0 + 96);
    }
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[BN / 2];   // [fje] cf: HACC ? 1 : BN / 2
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BN == 192) {
      wgmma_bf16_n192<SD>(acc, dA,        dB);
      wgmma_bf16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_bf16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_bf16_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_bf16_n96<SD>(acc, dA,        dB);
      wgmma_bf16_n96<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_bf16_n96<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_bf16_n96<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
#pragma unroll 4
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          loadB(rs, nxtCh);
          tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
        }
      }
    }
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.M) {
      __nv_bfloat16* dst = p.out + (size_t)row * p.N + n0 + tig * 8;   // [fje] cf: row * 3072
#pragma unroll
      for (int gg = 0; gg < BN / 32; ++gg)
        store8<BIAS>(dst + gg * 32, acc, gg * 16, o, p.bias + n0 + gg * 32);   // [fje] cf: pack_h2 x4 + STG.128 of PERM32 pairs
    }
  }
#endif
}

}  // namespace dgbf
