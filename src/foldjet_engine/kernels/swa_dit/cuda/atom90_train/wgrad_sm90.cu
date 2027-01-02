// wgrad_sm90.cu — Fused Hopper (sm_90a) multi-GEMM weight-gradient kernels + vectorized split-K finalize for AtomDiT training.
//
//   1. wgrad_bf16_sm90:     2-warpgroup (256-thread) 128x128 Hopper wgmma.m64n128k16 (MN-major 128B swizzle, 3-stage cp.async,
//                           wg_wait<1> software pipelining, B shared across both WGs -> 2x less B HBM traffic, 0 spill, PDL).
//   2. wgrad_cond_f32_sm90: Exact FP32 tiled FMA computing all 5 shared-cond wgrads (dc1, dc2, dckv, dwso, dwst) into
//                           [S_cond, 16, 64, 128] FP32 partials (0 spill, PDL).
//   3. finalize_reduce90:   Compact 39/43-CTA 128-bit vectorized split-K reduction + gamma scaling + in-register gamma_grad partials.
//   4. finalize_gamma90:    3-CTA deterministic reduction of the 4 tile partials per gamma (g1, g2, gkv).
// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace {

DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void cp16_z(uint32_t dst, const void* src, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

DEVI uint64_t make_desc_128b(uint32_t smem_addr, uint32_t lbo_bytes, uint32_t sbo_bytes) {
  return (uint64_t(1) << 62) |
         (uint64_t((sbo_bytes >> 4) & 0x3FFF) << 32) |
         (uint64_t((lbo_bytes >> 4) & 0x3FFF) << 16) |
         uint64_t((smem_addr >> 4) & 0x3FFF);
}

DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

template <int SCALE_D>
DEVI void wgmma_m64n128k16_bf16_mn(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, %66, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
DEVI void wgmma_m64n128k16_f16_mn(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, %66, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "n"(SCALE_D));
}

}  // namespace

// ============================================================================================================
// 1. wgrad_bf16_sm90: 2-Warpgroup (256-thread) 128x128 Fused Multi-GEMM Hopper WGMMA
// ============================================================================================================
// Each CTA computes a 128x128 output tile (WG0: rows 0..63 -> subtile out_sub0, WG1: rows 64..127 -> subtile out_sub1),
// sharing B[64, 128] in SMEM between both warpgroups (2x less B HBM traffic).
// Max 11 GEMMs, max 21 128x128 tiles (11 act + 2 up + 8 cond = 21).
struct Bf16GemmDesc {
  const __nv_bfloat16* A;  // [M, O] row-major (stride lda)
  const __nv_bfloat16* B;  // [M, I] row-major (stride ldb)
  int lda;
  int ldb;
};

struct WgradBf16Args {
  Bf16GemmDesc gemms[11];
  float* partials;          // [split_k, total_subtiles, 64, 128] FP32 (subtile = 64x128)
  uint8_t tile_gemm[24];    // cta_tile_id -> gemm index
  uint8_t tile_tm128[24];   // cta_tile_id -> row tile index in units of 128
  uint8_t tile_tn128[24];   // cta_tile_id -> col tile index in units of 128
  uint8_t tile_sub0[24];    // output 64x128 subtile index for WG 0
  uint8_t tile_sub1[24];    // output 64x128 subtile index for WG 1
  int M;
  int total_subtiles;       // 2 * total_cta_tiles
  int split_k;
};

// Dynamic SMEM: STAGES * (A0[64][64] + A1[64][64] + B[2][64][64]) bf16 = STAGES * 32768 B
//   3 stages = 98,304 B (2 CTAs/SM for serial launch)
//   4 stages = 131,072 B (1 CTA/SM for co-resident overlap with cond_bwd_sh90_v2 + wgrad_cond_f32_sm90!)
static constexpr int WG_A_BYTES = 2 * 64 * 64 * 2;    // 16384 (A0: 8192, A1: 8192)
static constexpr int WG_B_BYTES = 2 * 64 * 64 * 2;    // 16384 (B0: 8192, B1: 8192)
static constexpr int WG_STAGE_BYTES = WG_A_BYTES + WG_B_BYTES;  // 32768

template <int WG_STAGES>
DEVI void wgrad_bf16_body(const WgradBf16Args& args) {
  pdl_wait();
  const int tile_id = blockIdx.x;
  const int sk = blockIdx.y;
  const int gid = args.tile_gemm[tile_id];
  const int tm = args.tile_tm128[tile_id];
  const int tn = args.tile_tn128[tile_id];

  const __nv_bfloat16* __restrict__ A = args.gemms[gid].A + tm * 128;
  const __nv_bfloat16* __restrict__ B = args.gemms[gid].B + tn * 128;
  const int lda = args.gemms[gid].lda;
  const int ldb = args.gemms[gid].ldb;
  const int M = args.M;

  const int n_kb = (M + 63) >> 6;
  const int kb_start = (sk * n_kb) / args.split_k;
  const int kb_end = ((sk + 1) * n_kb) / args.split_k;
  const int num_kb = kb_end - kb_start;

  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t sm_base = su(sm);
  const int tid = threadIdx.x;
  const int wg = tid >> 7;        // 0 or 1
  const int ltid = tid & 127;     // 0..127 within warpgroup

  // WG 0 loads A0 (cols 0..63) + B0 (cols 0..63); WG 1 loads A1 (cols 64..127) + B1 (cols 64..127).
  // Total 8 cp.async per thread per K-block of 64!
  const int c_idx = ltid & 7;     // 0..7 (8 bf16 per chunk)
  const int r0_idx = ltid >> 3;   // 0..15
  const int col_half = wg * 64;

  auto issue_stage = [&](int stage, int kb) {
    const uint32_t s_stage = sm_base + stage * WG_STAGE_BYTES;
    const uint32_t sA_wg = s_stage + wg * 8192;
    const uint32_t sB_wg = s_stage + WG_A_BYTES + wg * 8192;
    const int k0 = kb * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0_idx + i * 16;
      const int gk = k0 + r;
      const bool ok = gk < M;
      const int sw_c = c_idx ^ (r & 7);
      const uint32_t off = (uint32_t)(r * 128 + sw_c * 16);
      const size_t k_idx = ok ? (size_t)gk : 0;
      cp16_z(sA_wg + off, A + k_idx * lda + col_half + c_idx * 8, ok);
      cp16_z(sB_wg + off, B + k_idx * ldb + col_half + c_idx * 8, ok);
    }
    cp_commit();
  };

  float d[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i] = 0.f;

  // Prime pipeline with up to WG_STAGES - 1 stages in flight
  const int preload = num_kb < (WG_STAGES - 1) ? num_kb : (WG_STAGES - 1);
  for (int p = 0; p < preload; ++p) {
    issue_stage(p, kb_start + p);
  }

  for (int idx = 0; idx < num_kb; ++idx) {
    const int stage = idx % WG_STAGES;
    const int next_idx = idx + (WG_STAGES - 1);
    if (next_idx < num_kb) {
      issue_stage(next_idx % WG_STAGES, kb_start + next_idx);
      cp_wait<WG_STAGES - 1>();
    } else {
      const int rem = num_kb - 1 - idx;
      if (rem >= 2) cp_wait<2>();
      else if (rem == 1) cp_wait<1>();
      else cp_wait<0>();
    }
    __syncthreads();

    const uint32_t s_stage = sm_base + stage * WG_STAGE_BYTES;
    const uint32_t sA_wg = s_stage + wg * 8192;
    const uint32_t sB = s_stage + WG_A_BYTES;

    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t k_bytes = ks * 16 * 128;  // 2048 B per 16 rows
      const uint64_t da = make_desc_128b(sA_wg + k_bytes, 0, 1024);
      const uint64_t db = make_desc_128b(sB + k_bytes, 8192, 1024);
      wgmma_m64n128k16_bf16_mn<1>(d, da, db);
    }
    wg_commit();
    // Keep current wgmma in flight while waiting only for the previous stage's wgmma to finish,
    // so stage (idx + WG_STAGES - 1) % WG_STAGES is guaranteed free for next iteration's cp.async!
    wg_wait<1>();
    __syncthreads();
  }
  wg_wait<0>();

  pdl_trigger();

  // Store [64, 128] FP32 partial for this warpgroup's subtile
  const int subtile = (wg == 0) ? args.tile_sub0[tile_id] : args.tile_sub1[tile_id];
  const int warp = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  float* __restrict__ dst = args.partials + ((size_t)sk * args.total_subtiles + subtile) * 8192;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = nt * 8 + t * 2;
    *reinterpret_cast<float2*>(dst + r0 * 128 + col) = make_float2(d[4 * nt + 0], d[4 * nt + 1]);
    *reinterpret_cast<float2*>(dst + r1 * 128 + col) = make_float2(d[4 * nt + 2], d[4 * nt + 3]);
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void wgrad_bf16_sm90(const __grid_constant__ WgradBf16Args args) {
  wgrad_bf16_body<3>(args);
}

// ============================================================================================================
// 1b. wgrad_fp8_sm90: Opt-in FP8 E4M3/E5M2 HBM Transport Weight-Gradient Kernel (FJE_ATOM_DIT_FP8=1)
// ============================================================================================================
struct Fp8GemmDesc {
  const void* A;
  const void* B;
  int lda;
  int ldb;
  uint8_t a_fp8;       // 0: bf16 (dp), 1: e4m3, 2: e5m2 (dt, dab, du)
  uint8_t b_fp8;       // 1: e4m3 (x1, xkv, gated, x2, hh)
  uint8_t a_use_dysc;  // reserved
  uint8_t b_use_dysc;  // reserved
  float a_inv_sc;
  float b_inv_sc;
};

struct WgradFp8Args {
  Fp8GemmDesc gemms[11];
  float* partials;
  const float* dy_sc;
  uint8_t tile_gemm[24];
  uint8_t tile_tm128[24];
  uint8_t tile_tn128[24];
  uint8_t tile_sub0[24];
  uint8_t tile_sub1[24];
  int M;
  int total_subtiles;
  int split_k;
};

DEVI uint32_t e4x2_to_f16x2(uint16_t e) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(e));
  return h;
}

DEVI uint4 e4x8_to_f16x8(uint32_t lo, uint32_t hi) {
  return make_uint4(
      e4x2_to_f16x2((uint16_t)(lo & 0xffffu)),
      e4x2_to_f16x2((uint16_t)(lo >> 16)),
      e4x2_to_f16x2((uint16_t)(hi & 0xffffu)),
      e4x2_to_f16x2((uint16_t)(hi >> 16)));
}

DEVI uint32_t e5x2_to_f16x2(uint16_t e) {
  uint32_t h;
  asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h) : "h"(e));
  return h;
}

DEVI uint4 e5x8_to_f16x8(uint32_t lo, uint32_t hi) {
  return make_uint4(
      e5x2_to_f16x2((uint16_t)(lo & 0xffffu)),
      e5x2_to_f16x2((uint16_t)(lo >> 16)),
      e5x2_to_f16x2((uint16_t)(hi & 0xffffu)),
      e5x2_to_f16x2((uint16_t)(hi >> 16)));
}

DEVI uint4 bf8_to_f16x8(uint4 u) {
  auto cvt2 = [&](uint32_t b2) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  return make_uint4(cvt2(u.x), cvt2(u.y), cvt2(u.z), cvt2(u.w));
}

// 3-stage cp.async.cg raw FP8 ring (3 * 24 KB = 72 KB) + 2-stage FP16 WGMMA compute SMEM (2 * 32 KB = 64 KB) = 136 KB!
// Keeps 2 full K-blocks in flight in hardware DMA + overlaps conversion with previous K-block's WGMMA (wg_wait<1>()),
// AND co-resides on all 132 SMs with cond_bwd_sh90_v2 + wgrad_cond_f32_sm90!
static constexpr int FP8_RAW_STAGE = 24576;
static constexpr int FP8_RAW_STAGES = 3;
static constexpr int FP8_COMP_OFF = FP8_RAW_STAGES * FP8_RAW_STAGE;  // 73,728 B (1024B aligned!)

extern "C" __global__ __launch_bounds__(256, 1) void wgrad_fp8_sm90(const __grid_constant__ WgradFp8Args args) {
  pdl_wait();
  const int tile_id = blockIdx.x;
  const int sk = blockIdx.y;
  const int gid = args.tile_gemm[tile_id];
  const int tm = args.tile_tm128[tile_id];
  const int tn = args.tile_tn128[tile_id];

  const Fp8GemmDesc& g = args.gemms[gid];
  const int lda = g.lda, ldb = g.ldb, M = args.M;
  const int a_fmt = g.a_fp8;  // 0=bf16, 1=e4m3, 2=e5m2
  const bool a_f8 = a_fmt != 0;

  const uint8_t* __restrict__ A8 = reinterpret_cast<const uint8_t*>(g.A) + (size_t)tm * 128 * (a_f8 ? 1 : 2);
  const uint8_t* __restrict__ B8 = reinterpret_cast<const uint8_t*>(g.B) + (size_t)tn * 128;

  const int n_kb = (M + 63) >> 6;
  const int kb_start = (sk * n_kb) / args.split_k;
  const int kb_end = ((sk + 1) * n_kb) / args.split_k;
  const int num_kb = kb_end - kb_start;

  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t sm_base = su(sm);
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;
  const int c4 = ltid & 3;
  const int r0_idx = ltid >> 2;
  const int col_half = wg * 64;

  auto issue_raw = [&](int rstage, int kb) {
    const uint32_t s_raw = sm_base + rstage * FP8_RAW_STAGE;
    const uint32_t sA_raw = s_raw + wg * (a_f8 ? 4096u : 8192u);
    const uint32_t sB_raw = s_raw + 16384u + wg * 4096u;
    const int k0 = kb * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = r0_idx + i * 32;
      const int gk = k0 + r;
      const bool ok = gk < M;
      const size_t k_idx = ok ? (size_t)gk : 0;
      if (a_f8) {
        cp16_z(sA_raw + (uint32_t)(r * 64 + c4 * 16), A8 + k_idx * lda + col_half + c4 * 16, ok);
      } else {
        const uint8_t* pa = A8 + (k_idx * lda + col_half + c4 * 16) * 2;
        cp16_z(sA_raw + (uint32_t)(r * 128 + c4 * 32), pa, ok);
        cp16_z(sA_raw + (uint32_t)(r * 128 + c4 * 32 + 16), pa + 16, ok);
      }
      cp16_z(sB_raw + (uint32_t)(r * 64 + c4 * 16), B8 + k_idx * ldb + col_half + c4 * 16, ok);
    }
    cp_commit();
  };

  auto convert_raw_to_comp = [&](int rstage, int cstage) {
    const uint8_t* s_raw = sm + rstage * FP8_RAW_STAGE;
    const uint8_t* sA_raw = s_raw + wg * (a_f8 ? 4096 : 8192);
    const uint8_t* sB_raw = s_raw + 16384 + wg * 4096;
    uint8_t* s_comp = sm + FP8_COMP_OFF + cstage * WG_STAGE_BYTES;
    uint8_t* sA_c = s_comp + wg * 8192;
    uint8_t* sB_c = s_comp + WG_A_BYTES + wg * 8192;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = r0_idx + i * 32;
      const int sw0 = (2 * c4) ^ (r & 7);
      const int sw1 = (2 * c4 + 1) ^ (r & 7);
      const uint32_t off0 = (uint32_t)(r * 128 + sw0 * 16);
      const uint32_t off1 = (uint32_t)(r * 128 + sw1 * 16);
      if (a_fmt == 2) {
        const uint4 u = *reinterpret_cast<const uint4*>(sA_raw + r * 64 + c4 * 16);
        *reinterpret_cast<uint4*>(sA_c + off0) = e5x8_to_f16x8(u.x, u.y);
        *reinterpret_cast<uint4*>(sA_c + off1) = e5x8_to_f16x8(u.z, u.w);
      } else if (a_fmt == 1) {
        const uint4 u = *reinterpret_cast<const uint4*>(sA_raw + r * 64 + c4 * 16);
        *reinterpret_cast<uint4*>(sA_c + off0) = e4x8_to_f16x8(u.x, u.y);
        *reinterpret_cast<uint4*>(sA_c + off1) = e4x8_to_f16x8(u.z, u.w);
      } else {
        const uint4 u0 = *reinterpret_cast<const uint4*>(sA_raw + r * 128 + c4 * 32);
        const uint4 u1 = *reinterpret_cast<const uint4*>(sA_raw + r * 128 + c4 * 32 + 16);
        *reinterpret_cast<uint4*>(sA_c + off0) = bf8_to_f16x8(u0);
        *reinterpret_cast<uint4*>(sA_c + off1) = bf8_to_f16x8(u1);
      }
      const uint4 ub = *reinterpret_cast<const uint4*>(sB_raw + r * 64 + c4 * 16);
      *reinterpret_cast<uint4*>(sB_c + off0) = e4x8_to_f16x8(ub.x, ub.y);
      *reinterpret_cast<uint4*>(sB_c + off1) = e4x8_to_f16x8(ub.z, ub.w);
    }
  };

  float d[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i] = 0.f;

  const int preload = num_kb < (FP8_RAW_STAGES - 1) ? num_kb : (FP8_RAW_STAGES - 1);
  for (int p = 0; p < preload; ++p) {
    issue_raw(p, kb_start + p);
  }

  for (int idx = 0; idx < num_kb; ++idx) {
    const int rstage = idx % FP8_RAW_STAGES;
    const int cstage = idx & 1;
    const int next_idx = idx + (FP8_RAW_STAGES - 1);
    if (next_idx < num_kb) {
      issue_raw(next_idx % FP8_RAW_STAGES, kb_start + next_idx);
      cp_wait<FP8_RAW_STAGES - 1>();
    } else {
      const int rem = num_kb - 1 - idx;
      if (rem >= 2) cp_wait<2>();
      else if (rem == 1) cp_wait<1>();
      else cp_wait<0>();
    }
    wg_wait<1>();
    __syncthreads();
    convert_raw_to_comp(rstage, cstage);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const uint32_t s_comp = sm_base + FP8_COMP_OFF + cstage * WG_STAGE_BYTES;
    const uint32_t sA_wg = s_comp + wg * 8192;
    const uint32_t sB = s_comp + WG_A_BYTES;

    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t k_bytes = ks * 16 * 128;
      const uint64_t da = make_desc_128b(sA_wg + k_bytes, 0, 1024);
      const uint64_t db = make_desc_128b(sB + k_bytes, 8192, 1024);
      wgmma_m64n128k16_f16_mn<1>(d, da, db);
    }
    wg_commit();
  }
  wg_wait<0>();

  pdl_trigger();

  const float scale = g.a_inv_sc * g.b_inv_sc;

  const int subtile = (wg == 0) ? args.tile_sub0[tile_id] : args.tile_sub1[tile_id];
  const int warp = ltid >> 5;
  const int lane = ltid & 31;
  const int gr = lane >> 2;
  const int t = lane & 3;
  float* __restrict__ dst = args.partials + ((size_t)sk * args.total_subtiles + subtile) * 8192;
  const int r0 = warp * 16 + gr;
  const int r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = nt * 8 + t * 2;
    *reinterpret_cast<float2*>(dst + r0 * 128 + col) = make_float2(d[4 * nt + 0] * scale, d[4 * nt + 1] * scale);
    *reinterpret_cast<float2*>(dst + r1 * 128 + col) = make_float2(d[4 * nt + 2] * scale, d[4 * nt + 3] * scale);
  }
}

// ============================================================================================================
// 2. wgrad_cond_f32_sm90: Fused Exact-FP32 Multi-GEMM for 5 Shared-Conditioning Wgrads (128t, 8x8 tile, 3-stage cp.async)
// ============================================================================================================
// Upgrades over 256t 4x8 synchronous version (which had 25.1% short_scoreboard, 17.5% long_scoreboard, 52% SM SOL):
//   - 128 threads/CTA (8x16 thread grid, 8x8 FP32 register tile/thread -> 64 FMAs per 4 LDS.128, 4 CTAs/SM = 50% Occ).
//   - 3-stage cp.async.ca.shared.global pipeline hiding GMEM/L2 latency.
//   - Register double-buffering across k=0..15 hiding LDS.128 latency.
struct WgradCondF32Args {
  const float* dmod;      // [N, 768] FP32
  const float* dmkv;      // [N, 256] FP32
  const float* nc;        // [N, 128] FP32
  const float* c2g;       // [N, 128] FP32
  float* partials;        // [split_k, 16, 64, 128] FP32
  int N;
  int split_k;
};

static constexpr int F32_BK = 16;
static constexpr int F32_STAGES = 3;
static constexpr int F32_SA_STR = 68;
static constexpr int F32_SB_STR = 132;

DEVI void cp16_ca_z(uint32_t dst, const void* src, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}

extern "C" __global__ __launch_bounds__(128, 4) void wgrad_cond_f32_sm90(const __grid_constant__ WgradCondF32Args args) {
  pdl_wait();
  const int tile_id = blockIdx.x;  // 0..15
  const int sk = blockIdx.y;

  const float* __restrict__ A;
  const float* __restrict__ B;
  int lda;
  if (tile_id < 4) {
    A = args.dmod + tile_id * 64;
    B = args.nc;
    lda = 768;
  } else if (tile_id < 8) {
    A = args.dmod + 384 + (tile_id - 4) * 64;
    B = args.nc;
    lda = 768;
  } else if (tile_id < 12) {
    A = args.dmkv + (tile_id - 8) * 64;
    B = args.nc;
    lda = 256;
  } else if (tile_id < 14) {
    A = args.dmod + 256 + (tile_id - 12) * 64;
    B = args.c2g;
    lda = 768;
  } else {
    A = args.dmod + 640 + (tile_id - 14) * 64;
    B = args.c2g;
    lda = 768;
  }

  const int N = args.N;
  const int n_kb = (N + F32_BK - 1) / F32_BK;
  const int kb_start = (sk * n_kb) / args.split_k;
  const int kb_end = ((sk + 1) * n_kb) / args.split_k;
  const int num_kb = kb_end - kb_start;

  __shared__ __align__(16) float smA[F32_STAGES][F32_BK][F32_SA_STR];
  __shared__ __align__(16) float smB[F32_STAGES][F32_BK][F32_SB_STR];

  const int tid = threadIdx.x;  // 0..127
  const int ty = tid >> 4;      // 0..7  (each computes 8 rows: ty*4 + 0..3 and ty*4 + 32..35)
  const int tx = tid & 15;      // 0..15 (each computes 8 cols: tx*4 + 0..3 and tx*4 + 64..67)

  // Cooperative 16B loads per stage:
  //   smA: 16 rows x 64 floats = 256 float4 -> 2 float4/thread (rows ar0, ar0+8; col ac)
  //   smB: 16 rows x 128 floats = 512 float4 -> 4 float4/thread (rows br0 + 4*i; col bc)
  const int ar0 = tid >> 4;            // 0..7
  const int ac = (tid & 15) * 4;       // 0..60
  const int br0 = tid >> 5;            // 0..3
  const int bc = (tid & 31) * 4;       // 0..124

  auto issue_tile = [&](int stage, int kb) {
    const int k0 = kb * F32_BK;
    const int gka0 = k0 + ar0;
    const int gka1 = gka0 + 8;
    cp16_ca_z(su(&smA[stage][ar0][ac]), A + (size_t)(gka0 < N ? gka0 : 0) * lda + ac, gka0 < N);
    cp16_ca_z(su(&smA[stage][ar0 + 8][ac]), A + (size_t)(gka1 < N ? gka1 : 0) * lda + ac, gka1 < N);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = br0 + i * 4;
      const int gkb = k0 + r;
      cp16_ca_z(su(&smB[stage][r][bc]), B + (size_t)(gkb < N ? gkb : 0) * 128 + bc, gkb < N);
    }
    cp_commit();
  };

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

  const int preload = num_kb < (F32_STAGES - 1) ? num_kb : (F32_STAGES - 1);
  for (int p = 0; p < preload; ++p) {
    issue_tile(p, kb_start + p);
  }

  for (int idx = 0; idx < num_kb; ++idx) {
    const int cur = idx % F32_STAGES;
    const int next_idx = idx + (F32_STAGES - 1);
    if (next_idx < num_kb) {
      issue_tile(next_idx % F32_STAGES, kb_start + next_idx);
      cp_wait<F32_STAGES - 1>();
    } else {
      const int rem = num_kb - 1 - idx;
      if (rem == 1) cp_wait<1>();
      else cp_wait<0>();
    }
    __syncthreads();

    float4 a0_cur = *reinterpret_cast<const float4*>(&smA[cur][0][ty * 4]);
    float4 a1_cur = *reinterpret_cast<const float4*>(&smA[cur][0][ty * 4 + 32]);
    float4 b0_cur = *reinterpret_cast<const float4*>(&smB[cur][0][tx * 4]);
    float4 b1_cur = *reinterpret_cast<const float4*>(&smB[cur][0][tx * 4 + 64]);

#pragma unroll
    for (int k = 0; k < F32_BK; ++k) {
      float4 a0_nxt, a1_nxt, b0_nxt, b1_nxt;
      if (k + 1 < F32_BK) {
        a0_nxt = *reinterpret_cast<const float4*>(&smA[cur][k + 1][ty * 4]);
        a1_nxt = *reinterpret_cast<const float4*>(&smA[cur][k + 1][ty * 4 + 32]);
        b0_nxt = *reinterpret_cast<const float4*>(&smB[cur][k + 1][tx * 4]);
        b1_nxt = *reinterpret_cast<const float4*>(&smB[cur][k + 1][tx * 4 + 64]);
      }
      const float av[8] = {a0_cur.x, a0_cur.y, a0_cur.z, a0_cur.w, a1_cur.x, a1_cur.y, a1_cur.z, a1_cur.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i][0] = fmaf(av[i], b0_cur.x, acc[i][0]);
        acc[i][1] = fmaf(av[i], b0_cur.y, acc[i][1]);
        acc[i][2] = fmaf(av[i], b0_cur.z, acc[i][2]);
        acc[i][3] = fmaf(av[i], b0_cur.w, acc[i][3]);
        acc[i][4] = fmaf(av[i], b1_cur.x, acc[i][4]);
        acc[i][5] = fmaf(av[i], b1_cur.y, acc[i][5]);
        acc[i][6] = fmaf(av[i], b1_cur.z, acc[i][6]);
        acc[i][7] = fmaf(av[i], b1_cur.w, acc[i][7]);
      }
      if (k + 1 < F32_BK) {
        a0_cur = a0_nxt;
        a1_cur = a1_nxt;
        b0_cur = b0_nxt;
        b1_cur = b1_nxt;
      }
    }
    __syncthreads();
  }

  pdl_trigger();

  float* __restrict__ dst = args.partials + ((size_t)sk * 16 + tile_id) * 8192;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r0 = ty * 4 + i;
    const int r1 = r0 + 32;
    *reinterpret_cast<float4*>(dst + r0 * 128 + tx * 4) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    *reinterpret_cast<float4*>(dst + r0 * 128 + tx * 4 + 64) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    *reinterpret_cast<float4*>(dst + r1 * 128 + tx * 4) = make_float4(acc[i + 4][0], acc[i + 4][1], acc[i + 4][2], acc[i + 4][3]);
    *reinterpret_cast<float4*>(dst + r1 * 128 + tx * 4 + 64) = make_float4(acc[i + 4][4], acc[i + 4][5], acc[i + 4][6], acc[i + 4][7]);
  }
}

// ============================================================================================================
// 3. finalize_reduce90 + finalize_gamma90: Zero-Re-Read Vectorized Split-K Reduction & Finalize
// ============================================================================================================
struct FinReduceArgs {
  const float* act_partials;
  const float* cond_partials;
  float* gamma_parts;          // [3, 4, 128] FP32 (tile partial sums for g1, g2, gkv)
  int S_act;
  int act_stride_tiles;
  int S_cond;
  int cond_stride_tiles;
  int cond_tile_off;
  int has_up;

  const float *cs_sc1, *cs_bq, *cs_so, *cs_sc2, *cs_st, *cs_bs, *dgamma_pair, *dwb;
  const void *g1, *g2, *gkv, *sc1_w, *bi1_w, *sc2_w, *bi2_w, *kv_sc_w, *kv_bi_w;
  void* out[27];
  void* out_dwu;
  uint32_t bf;
  uint32_t wbf;
};

namespace {

DEVI float4 ld4_p(const void* p, int idx, bool bf) {
  if (bf) {
    const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(p) + idx);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
  return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + idx);
}

DEVI void st4_p(void* p, int idx, float4 v, bool bf) {
  if (bf) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p) + idx) = u;
  } else {
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + idx) = v;
  }
}

DEVI float4 reduce_tile4(const float* partials, int S, int stride_tiles, int tile_id, int elem_idx) {
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const size_t tile_base = (size_t)tile_id * 8192 + elem_idx;
  const size_t s_step = (size_t)stride_tiles * 8192;
  for (int s = 0; s < S; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(partials + (size_t)s * s_step + tile_base);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  return acc;
}

DEVI void stp1(void* p, int i, float v, bool bf) {
  if (bf) reinterpret_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(v);
  else reinterpret_cast<float*>(p)[i] = v;
}

DEVI void reduce_and_store_tile(const float* partials, int S, int stride_tiles, int tile_id,
                                void* dst, int dst_off, bool dst_bf,
                                bool is_dwd, int dwd_col_off) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int elem = (iter * 256 + tid) * 4;
    const float4 v = reduce_tile4(partials, S, stride_tiles, tile_id, elem);
    if (!is_dwd) {
      st4_p(dst, dst_off + elem, v, dst_bf);
    } else {
      const int r = elem >> 7;
      const int c = elem & 127;
      st4_p(dst, dst_off + r * 256 + dwd_col_off + c, v, dst_bf);
    }
  }
}

// Reduces a 64x128 conditioning tile (dc1/dc2/dckv) once, writes gamma-scaled dW, AND computes the
// 64-row partial of dgamma = sum_r dW'[r, c] * W[r, c] right in registers (ZERO extra reads of cond_partials!).
DEVI void reduce_cond_and_gamma(const float* partials, int S, int stride_tiles, int tile_id,
                                void* dst, int dst_off, bool dst_bf,
                                const void* gamma, bool g_bf,
                                const void* w_orig, bool w_bf,
                                float* gamma_part_out) {
  __shared__ float4 sm[8][32];  // 8 row-groups x 32 float4s (128 cols) = 4 KB
  const int tid = threadIdx.x;
  const int rg = tid >> 5;      // 0..7 (8 rows per thread: rg + 8*iter)
  const int col4 = (tid & 31) * 4;
  const float4 gv = ld4_p(gamma, col4, g_bf);
  float4 gacc = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int r = iter * 8 + rg;
    const int elem = r * 128 + col4;
    const float4 v = reduce_tile4(partials, S, stride_tiles, tile_id, elem);
    const float4 wv = ld4_p(w_orig, dst_off + elem, w_bf);
    gacc.x = fmaf(v.x, wv.x, gacc.x);
    gacc.y = fmaf(v.y, wv.y, gacc.y);
    gacc.z = fmaf(v.z, wv.z, gacc.z);
    gacc.w = fmaf(v.w, wv.w, gacc.w);
    st4_p(dst, dst_off + elem, make_float4(v.x * gv.x, v.y * gv.y, v.z * gv.z, v.w * gv.w), dst_bf);
  }
  sm[rg][tid & 31] = gacc;
  __syncthreads();
  if (tid < 32) {
    float4 tot = sm[0][tid];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      const float4 s = sm[k][tid];
      tot.x += s.x; tot.y += s.y; tot.z += s.z; tot.w += s.w;
    }
    *reinterpret_cast<float4*>(gamma_part_out + tid * 4) = tot;
  }
}

}  // namespace

// Launch with gridDim.x = 39 + (has_up ? 4 : 0), blockDim.x = 256!
//   0..21:  22 activation tiles (dwgq[4], dwkv[4], dwo[2], dwab[8], dwd[4])
//   22..37: 16 cond tiles (dc1[4], dc2[4], dckv[4], dwso[2], dwst[2]) -> tiles 22..33 also write gamma_parts[3, 4, 128]
//   38:     1 CTA for all 8 small vector/pair outputs
//   39..42: 4 optional dwu tiles (when has_up)
extern "C" __global__ __launch_bounds__(256, 2) void finalize_reduce90(const __grid_constant__ FinReduceArgs f) {
  pdl_wait();
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;

  if (bid < 22) {
    int o = 0, dst_off = 0;
    bool is_dwd = false;
    int dwd_col_off = 0;
    if (bid < 2) { o = 10; dst_off = bid * 8192; }
    else if (bid < 4) { o = 4; dst_off = (bid - 2) * 8192; }
    else if (bid < 6) { o = 6; dst_off = (bid - 4) * 8192; }
    else if (bid < 8) { o = 7; dst_off = (bid - 6) * 8192; }
    else if (bid < 10) { o = 11; dst_off = (bid - 8) * 8192; }
    else if (bid < 14) { o = 18; dst_off = (bid - 10) * 8192; }
    else if (bid < 18) { o = 19; dst_off = (bid - 14) * 8192; }
    else {
      o = 20;
      is_dwd = true;
      const int sub = bid - 18;
      dst_off = (sub >> 1) * 64 * 256;
      dwd_col_off = (sub & 1) * 128;
    }
    reduce_and_store_tile(f.act_partials, f.S_act, f.act_stride_tiles, bid,
                          f.out[o], dst_off, (f.bf >> o) & 1, is_dwd, dwd_col_off);
    return;
  }

  if (bid < 34) {
    // 12 gamma-folded cond tiles: dc1[0..3], dc2[4..7], dckv[8..11]
    const int cid = bid - 22;  // 0..11
    int o = 0, dst_off = 0;
    const void* gamma = nullptr;
    const void* w_orig = nullptr;
    bool g_bf = false, w_bf = false;
    if (cid < 2) {
      o = 1; dst_off = cid * 8192;
      gamma = f.g1; g_bf = (f.wbf >> 0) & 1;
      w_orig = f.sc1_w; w_bf = (f.wbf >> 3) & 1;
    } else if (cid < 4) {
      o = 3; dst_off = (cid - 2) * 8192;
      gamma = f.g1; g_bf = (f.wbf >> 0) & 1;
      w_orig = f.bi1_w; w_bf = (f.wbf >> 4) & 1;
    } else if (cid < 6) {
      o = 15; dst_off = (cid - 4) * 8192;
      gamma = f.g2; g_bf = (f.wbf >> 1) & 1;
      w_orig = f.sc2_w; w_bf = (f.wbf >> 5) & 1;
    } else if (cid < 8) {
      o = 17; dst_off = (cid - 6) * 8192;
      gamma = f.g2; g_bf = (f.wbf >> 1) & 1;
      w_orig = f.bi2_w; w_bf = (f.wbf >> 6) & 1;
    } else if (cid < 10) {
      o = 24; dst_off = (cid - 8) * 8192;
      gamma = f.gkv; g_bf = (f.wbf >> 2) & 1;
      w_orig = f.kv_sc_w; w_bf = (f.wbf >> 7) & 1;
    } else {
      o = 26; dst_off = (cid - 10) * 8192;
      gamma = f.gkv; g_bf = (f.wbf >> 2) & 1;
      w_orig = f.kv_bi_w; w_bf = (f.wbf >> 8) & 1;
    }
    reduce_cond_and_gamma(f.cond_partials, f.S_cond, f.cond_stride_tiles, f.cond_tile_off + cid,
                          f.out[o], dst_off, (f.bf >> o) & 1, gamma, g_bf, w_orig, w_bf,
                          f.gamma_parts + cid * 128);
    pdl_trigger();
    return;
  }

  if (bid < 38) {
    const int cid = bid - 22;  // 12..15 -> dwso[12..13], dwst[14..15]
    const int o = (cid < 14) ? 12 : 21;
    const int dst_off = (cid & 1) * 8192;
    reduce_and_store_tile(f.cond_partials, f.S_cond, f.cond_stride_tiles, f.cond_tile_off + cid,
                          f.out[o], dst_off, (f.bf >> o) & 1, false, 0);
    return;
  }

  if (bid == 38) {
    if (tid < 128) {
      stp1(f.out[2], tid, f.cs_sc1[tid], (f.bf >> 2) & 1);
      stp1(f.out[5], tid, f.cs_bq[tid], (f.bf >> 5) & 1);
      stp1(f.out[13], tid, f.cs_so[tid], (f.bf >> 13) & 1);
      stp1(f.out[16], tid, f.cs_sc2[tid], (f.bf >> 16) & 1);
      stp1(f.out[22], tid, f.cs_st[tid], (f.bf >> 22) & 1);
      stp1(f.out[25], tid, f.cs_bs[tid], (f.bf >> 25) & 1);
    } else {
      const int k = tid - 128;
      if (k < 16) stp1(f.out[8], k, f.dgamma_pair[k], (f.bf >> 8) & 1);
      if (k < 64) stp1(f.out[9], k, f.dwb[k], (f.bf >> 9) & 1);
    }
    return;
  }

  if (f.has_up && bid < 43) {
    const int sub = bid - 39;
    reduce_and_store_tile(f.act_partials, f.S_act, f.act_stride_tiles, 22 + sub,
                          f.out_dwu, sub * 8192, (f.bf >> 27) & 1, false, 0);
  }
}

struct GammaFinArgs {
  const float* gamma_parts;  // [3, 4, 128] FP32
  void* out0;                // g1  (o=0)
  void* out14;               // g2  (o=14)
  void* out23;               // gkv (o=23)
  uint32_t bf_mask;          // bit 0: out0 bf16, bit 1: out14 bf16, bit 2: out23 bf16
};

// Launch with gridDim.x = 3, blockDim.x = 128 -> sums 4 tile partials per gamma in ~1.5 us!
extern "C" __global__ __launch_bounds__(128, 4) void finalize_gamma90(const __grid_constant__ GammaFinArgs g) {
  pdl_wait();
  const int gid = blockIdx.x;  // 0, 1, 2
  const int tid = threadIdx.x; // 0..127
  const float* p = g.gamma_parts + gid * 512 + tid;
  const float v = p[0] + p[128] + p[256] + p[384];
  void* out = (gid == 0) ? g.out0 : (gid == 1) ? g.out14 : g.out23;
  stp1(out, tid, v, (g.bf_mask >> gid) & 1);
}
