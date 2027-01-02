// SPDX-License-Identifier: Apache-2.0
// Next-generation H100 (sm_90a) bidirectional TriMul B7 backward kernel (D=128, C_ab=512).
// Improvements over legacy b7_384/b7_768:
//  1. TMA cluster multicast for xn across source CTAs (B7_MULTICAST) and wt/wgate across consumer CTAs (B7_CONS_MULTICAST).
//  2. Non-blocking dx TMA store from sm+98304 (tma_store_wait_read<0> + delayed dg load) ported from single_b7.
//  3. Pipelined input128 WGMMA (wgmma_wait<1> overlap across all 8 batches).
//  4. Prefetching x + wgate into freed slot 0 / ws 0 during batch=7, and res during wide_gate + LN stats.
//  5. Coalesced SMEM-transposed store_pair_dw for all L, single partw accumulation (no splitpoint), non-volatile epilogue.
#include <cooperative_groups.h>
#include "common_recompute.cuh"

#ifndef B7_HW_CLUSTER
#define B7_HW_CLUSTER 2
#endif
#ifndef B7_MULTICAST
#define B7_MULTICAST 1
#endif
#ifndef B7_CONS_MULTICAST
#define B7_CONS_MULTICAST 1
#endif
#ifndef B7_EARLY_FREE
#define B7_EARLY_FREE 1
#endif
#ifndef B7_OVERLAP_WGMMA
#define B7_OVERLAP_WGMMA 0
#endif
#ifndef B7_SRC_SS
#define B7_SRC_SS 1
#endif
#ifndef B7_SRC_OVERLAP_DW
#define B7_SRC_OVERLAP_DW 0
#endif
#ifndef B7_EVICT_FIRST
#define B7_EVICT_FIRST 1
#endif
#ifndef B7_TMA_L2_HINT
#define B7_TMA_L2_HINT 1
#endif
#ifndef B7_CACHE_GAMMA
#define B7_CACHE_GAMMA 0
#endif
#ifndef B7_CONSUMERS
#define B7_CONSUMERS 8
#endif
#ifndef B7_RING_DEPTH
#define B7_RING_DEPTH 12
#endif
#ifndef B7_RING_CHUNK
#define B7_RING_CHUNK 16384
#endif
#ifndef B7_PRODUCER_REGS
#define B7_PRODUCER_REGS 32
#endif
#ifndef B7_TRANSPOSE_PART
#define B7_TRANSPOSE_PART 1
#endif
#ifndef B7_REDUCE_NATIVE
#define B7_REDUCE_NATIVE 1
#endif
#ifndef B7_RING_TENSOR
#define B7_RING_TENSOR 0
#endif
#ifndef B7_WT_MN
#define B7_WT_MN 0
#endif
#ifndef B7_TOKEN_MASK
#define B7_TOKEN_MASK 0
#endif
#ifndef MASTER_FP32
#define MASTER_FP32 0
#endif

constexpr int RING_CHUNK = B7_RING_CHUNK;
constexpr int RING_SLOTS = 32768 / RING_CHUNK;
constexpr int RING_PHASES = 131072 / RING_CHUNK;
constexpr int THREADS = 256;
constexpr int SOURCES = 16;
constexpr int CONSUMERS = B7_CONSUMERS;
constexpr int GROUP = SOURCES + CONSUMERS;
constexpr int RINGS = B7_RING_DEPTH;
constexpr int WGATE_OFF = 32768;

static_assert(SOURCES % B7_HW_CLUSTER == 0, "SOURCES must be divisible by B7_HW_CLUSTER");
static_assert(CONSUMERS % B7_HW_CLUSTER == 0, "CONSUMERS must be divisible by B7_HW_CLUSTER");
static_assert(RING_SLOTS == 2, "b7_bidir_v2 assumes RING_CHUNK=16384 (RING_SLOTS=2)");
static_assert(RINGS % 2 == 0, "B7_RING_DEPTH must be even");

#define allsync() named_bar_sync(1 + threadIdx.x / 128, 128)

#if MASTER_FP32
using MasterDW = float;
TMN_DEVI float master_value(float v) { return v; }
#else
using MasterDW = __nv_bfloat16;
TMN_DEVI __nv_bfloat16 master_value(float v) { return __float2bfloat16_rn(v); }
#endif

struct Params {
  CUtensorMap xn, wp, dl, dr, dg, wgate, x, res, dx, wt[4], ringstore;
  const __nv_bfloat16* mask;
  const float *gamma, *beta;
  __nv_bfloat16* dxptr;
  MasterDW* dw;
  float *dgam, *dbeta, *partw, *partln;
  unsigned int* counts;
  int M, tiles;
  uint8_t *ring, *xring;
  unsigned* flags;
};

TMN_DEVI uint32_t b7_mask_bits(const Params& p, int t) {
#if B7_TOKEN_MASK
  const unsigned char* tk = reinterpret_cast<const unsigned char*>(p.mask);
  return (tk[t / B7_N] & tk[t / (B7_N * B7_N) * B7_N + t % B7_N]) ? 0x3F803F80u : 0u;
#else
  return uint32_t(__bfloat16_as_ushort(p.mask[t])) * 0x10001u;
#endif
}

template <class... M>
TMN_DEVI void pfTmaps(const M*... m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const void* const ms[] = {static_cast<const void*>(m)...};
#pragma unroll
  for (const void* x : ms) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory");
  }
#endif
}

TMN_DEVI float fast_sigmoid(float a) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a));
  return fmaf(0.5f, t, 0.5f);
}

TMN_DEVI void store2d(const CUtensorMap* map, const void* src, int c, int r) {
#if B7_EVICT_FIRST
  asm volatile(
      "{.reg .b64 pol;createpolicy.fractional.L2::evict_first.b64 pol,1.0;"
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0,{%2,%3}],[%1],pol;}"
      ::"l"(map), "r"(smem_u32(src)), "r"(c), "r"(r) : "memory");
#else
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%2,%3}],[%1];"
               ::"l"(map), "r"(smem_u32(src)), "r"(c), "r"(r) : "memory");
#endif
}

TMN_DEVI void tma_load_2d_ef(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int r) {
#if B7_TMA_L2_HINT
  asm volatile(
      "{.reg .b64 pol;createpolicy.fractional.L2::evict_first.b64 pol,1.0;"
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{%3,%4}],[%2],pol;}"
      ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(r) : "memory");
#else
  tma_load_2d(dst, map, bar, c, r);
#endif
}

TMN_DEVI void tma_load_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int r) {
#if B7_TMA_L2_HINT
  asm volatile(
      "{.reg .b64 pol;createpolicy.fractional.L2::evict_last.b64 pol,1.0;"
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{%3,%4}],[%2],pol;}"
      ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(r) : "memory");
#else
  tma_load_2d(dst, map, bar, c, r);
#endif
}

TMN_DEVI void multicast_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int row) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0],[%1,{%3,%4}],[%2],%5;"
      ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(row),
        "h"(uint16_t((1 << B7_HW_CLUSTER) - 1)) : "memory");
}

TMN_DEVI uint32_t remote_addr(const void* ptr, int rank) {
  uint32_t v;
  asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(v) : "r"(smem_u32(ptr)), "r"(rank));
  return v;
}

TMN_DEVI void signal_peer(uint64_t* bar, int peer) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _,[%0];"
               ::"r"(remote_addr(bar, peer)) : "memory");
}

TMN_DEVI void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if B7_EVICT_FIRST
  asm volatile(
      "{.reg .b64 pol;createpolicy.fractional.L2::evict_first.b64 pol,1.0;"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],pol;}"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}

TMN_DEVI void bulk_store(void* dst, const void* src, int bytes) {
  asm volatile(
      "{.reg .b64 pol;createpolicy.fractional.L2::evict_last.b64 pol,1.0;"
      "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0],[%1],%2,pol;}"
      ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}

TMN_DEVI void ring_wait(const unsigned* ptr, unsigned want) {
  unsigned got;
  do {
    asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(got) : "l"(ptr) : "memory");
    if (got < want) __nanosleep(32);
  } while (got < want);
}

TMN_DEVI void publish(unsigned* ptr, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(ptr), "r"(v) : "memory");
}

TMN_DEVI void gp_ss64(float (&d)[32], uint64_t a, uint64_t b, int accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %34, 0; "
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1, 0, 0; }"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b), "r"(accumulate));
}

TMN_DEVI void pair_gp_ss(float (&a)[32], uint8_t* xs, uint8_t* wb) {
  fence_regs(a);
  wgmma_fence();
  static_for<8>([&](auto kk) {
    constexpr int k = decltype(kk)::value;
    gp_ss64(a, smem_desc(smem_u32(xs + (k / 4) * 8192 + (k % 4) * 32), 16, 1024, 1),
            smem_desc(smem_u32(wb + (k / 4) * 8192 + (k % 4) * 32), 16, 1024, 1), k > 0);
  });
  wgmma_commit();
}

TMN_DEVI void pair_gp(float (&a)[32], uint32_t (&xn)[8][4], uint64_t desc) {
  uint32_t lo = desc, hi = desc >> 32;
  fence_regs(a);
  wgmma_fence();
  static_for<8>([&](auto kk) {
    constexpr int k = decltype(kk)::value;
    wgmma_m64n64k16_rs_off<(k / 4) * 8192 + (k % 4) * 32>(a, xn[k], lo, hi, k > 0);
  });
  wgmma_commit();
}

TMN_DEVI void pair_glu(float (&a)[32], uint8_t* s, uint8_t* sg, uint32_t ma, uint32_t mb) {
  int lane = threadIdx.x % 32, w = (threadIdx.x / 32) % 4, mat = lane / 8;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint32_t dy[4], dg[4], dp[4];
    uint32_t addr = swz128(q * 16 + lane % 8 + 8 * (mat >> 1), (w * 16 + 8 * (mat & 1)) * 2);
    ldsm_x4_t(dy, smem_u32(s + 16384) + addr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t masked, m = (j & 1) ? mb : ma;
      asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(masked) : "r"(dy[j]), "r"(m));
      uint32_t gr = pack_bf16(a[q * 8 + j * 2], a[q * 8 + j * 2 + 1]);
      uint32_t pr = pack_bf16(a[(q + 2) * 8 + j * 2], a[(q + 2) * 8 + j * 2 + 1]);
      float ga = fast_sigmoid(bf16lo(gr)), gb = fast_sigmoid(bf16hi(gr));
      float pa = bf16lo(pr), pb = bf16hi(pr);
      float dpa = bf16lo(masked) * ga, dpb = bf16hi(masked) * gb;
      dg[j] = pack_bf16(((bf16lo(masked) * pa) * ga) * (1.f - ga),
                        ((bf16hi(masked) * pb) * gb) * (1.f - gb));
      dp[j] = pack_bf16(dpa, dpb);
    }
    stsm_x4_t(smem_u32(sg) + addr, dg[0], dg[1], dg[2], dg[3]);
    stsm_x4_t(smem_u32(sg + 4096) + addr, dp[0], dp[1], dp[2], dp[3]);
  }
}

TMN_DEVI void publish_tile(const Params& p, uint8_t* src, int cid, int rs, int rank) {
#if B7_RING_TENSOR
  asm volatile(
      "{.reg .b64 pol;createpolicy.fractional.L2::evict_last.b64 pol,1.0;"
      "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0,{%2,%3,%4}],[%1],pol;}"
      ::"l"(&p.ringstore), "r"(smem_u32(src)), "r"(0), "r"((rank % 8) * 8),
        "r"((cid * RINGS + rs) * 4 + (rank / 8) * 2) : "memory");
#else
  uint8_t* dst = p.ring + (cid * RINGS + rs) * 131072 + (rank / 8) * 65536 + (rank % 8) * 4096;
  bulk_store(dst, src, 4096);
  bulk_store(dst + 32768, src + 4096, 4096);
#endif
}

TMN_DEVI void source_producer(const Params& p, uint8_t* sm, uint64_t* bar) {
  if (threadIdx.x >= 64) return;
  int rank = blockIdx.x % GROUP, cid = blockIdx.x / GROUP, groups = gridDim.x / GROUP;
  if (threadIdx.x == 32) {
    int rounds = (p.tiles - 1 - cid) / groups + 1;
    for (int round = 0; round < rounds; round += 2) {
      bool second = round + 1 < rounds;
      mbar_wait(bar + 19, (round / 2) & 1);
      publish_tile(p, sm + 98304, cid, round % RINGS, rank);
      if (second) publish_tile(p, sm + 106496, cid, (round + 1) % RINGS, rank);
#if B7_EARLY_FREE
      tma_store_commit();
      tma_store_wait_read<0>();
      mbar_arrive(bar + 20);
      tma_store_wait_all();
      publish(p.flags + (cid * RINGS + round % RINGS) * (SOURCES + 2) + 1 + rank, round + 1);
#else
      tma_store_commit();
      tma_store_wait_all();
      publish(p.flags + (cid * RINGS + round % RINGS) * (SOURCES + 2) + 1 + rank, round + 1);
      mbar_arrive(bar + 20);
#endif
    }
    return;
  }
  if (threadIdx.x) return;
  for (int round = 0, tile = cid; tile < p.tiles; tile += groups, ++round) {
    int slot = round % 4, rs = round % RINGS;
    if (round >= 4) mbar_wait(bar + 4 + slot, ((round / 4) - 1) & 1);
    if (round >= RINGS) ring_wait(p.flags + (cid * RINGS + rs) * (SOURCES + 2) + SOURCES + 1, round - RINGS + 1);
    uint8_t* dst = sm + slot * 20480;
    mbar_arrive_expect_tx(bar + slot, 20480);
#if B7_MULTICAST
    signal_peer(bar + 32 + slot, 0);
    if (rank % B7_HW_CLUSTER == 0) {
      mbar_wait(bar + 32 + slot, (round / 4) & 1);
      for (int c = 0; c < 2; ++c) multicast_2d(dst + c * 8192, &p.xn, bar + slot, c * 64, tile * 64);
    }
#else
    for (int c = 0; c < 2; ++c) tma_load_2d_el(dst + c * 8192, &p.xn, bar + slot, c * 64, tile * 64);
#endif
    tma_load_2d_ef(dst + 16384, rank < 8 ? &p.dl : &p.dr, bar + slot, tile * 64, (rank % 8) * 32);
  }
}

#if B7_TRANSPOSE_PART
TMN_DEVI void store_pair_dw(const Params& p, float (&v)[64], int part, int rank, uint8_t* sm) {
  int tid = threadIdx.x % 128, lane = threadIdx.x % 32, w = tid / 32;
  float* dst = p.partw + (part * SOURCES + rank) * 8192;
  float* tmp = reinterpret_cast<float*>(sm);
  static_for<16>([&](auto qq) {
    constexpr int q = decltype(qq)::value;
    int row = w * 16 + lane / 4, c = q * 8 + 2 * (lane % 4);
    tmp[(row / 32) * 4096 + c * 32 + row % 32] = v[q * 4];
    tmp[(row / 32) * 4096 + (c + 1) * 32 + row % 32] = v[q * 4 + 1];
    tmp[(row / 32) * 4096 + c * 32 + row % 32 + 8] = v[q * 4 + 2];
    tmp[(row / 32) * 4096 + (c + 1) * 32 + row % 32 + 8] = v[q * 4 + 3];
  });
  allsync();
  float4* dst4 = reinterpret_cast<float4*>(dst);
  const float4* tmp4 = reinterpret_cast<const float4*>(tmp);
  for (int i = tid; i < 2048; i += 128) dst4[i] = tmp4[i];
}
#else
TMN_DEVI void store_pair_dw(const Params& p, float (&v)[64], int part, int rank, uint8_t* sm) {
  int lane = threadIdx.x % 32, w = (threadIdx.x % 128) / 32;
  float* dst = p.partw + (part * SOURCES + rank) * 8192;
  static_for<16>([&](auto qq) {
    constexpr int q = decltype(qq)::value;
    int row = w * 16 + lane / 4, c = q * 8 + 2 * (lane % 4);
    stg64f(dst + row * 128 + c, v[q * 4], v[q * 4 + 1]);
    stg64f(dst + (row + 8) * 128 + c, v[q * 4 + 2], v[q * 4 + 3]);
  });
}
#endif

TMN_DEVI void source_compute(const Params& p, uint8_t* sm, uint64_t* bar) {
  int rank = blockIdx.x % GROUP, cid = blockIdx.x / GROUP, groups = gridDim.x / GROUP;
  int tid = threadIdx.x % 128, lane = tid % 32, w = tid / 32;
  int rounds = (p.tiles - 1 - cid) / groups + 1;
  float dw[64] = {};
#if B7_SRC_SS
  uint8_t* wp = sm + 81920;
  int ra = w * 16 + lane / 4;
#if B7_SRC_OVERLAP_DW
  int prev_slot = -1;
  bool prev_second = false;
#endif
  for (int round = 0; round < rounds; round += 2) {
    int slot = round % 4, tile = cid + round * groups;
    bool second = round + 1 < rounds;
    uint8_t* s0 = sm + slot * 20480;
    uint8_t* s1 = sm + ((slot + 1) % 4) * 20480;
    uint8_t* sg0 = sm + 98304;
    uint8_t* sg1 = sm + 106496;
    float a0[32] = {}, a1[32] = {};
    mbar_wait(bar + slot, (round / 4) & 1);
    pair_gp_ss(a0, s0, wp);
#if B7_SRC_OVERLAP_DW
    if (prev_slot >= 0) {
      // Drain previous round's dW WGMMA while a0 is in flight on Tensor Cores!
      wgmma_wait<1>();
      fence_regs(dw);
      allsync();
      if (tid == 0) {
        mbar_arrive(bar + 4 + prev_slot);
        if (prev_second) mbar_arrive(bar + 4 + prev_slot + 1);
      }
    }
#endif
    uint32_t ma = b7_mask_bits(p, tile * 64 + ra), mb = b7_mask_bits(p, tile * 64 + ra + 8);
    if (second) {
      mbar_wait(bar + slot + 1, (round / 4) & 1);
      pair_gp_ss(a1, s1, wp);
      wgmma_wait<1>();
    } else {
      wgmma_wait<0>();
    }
    fence_regs(a0);
    if (round > 0) mbar_wait(bar + 20, ((round / 2) - 1) & 1);
    pair_glu(a0, s0, sg0, ma, mb);
    if (second) {
      wgmma_wait<0>();
      fence_regs(a1);
      ma = b7_mask_bits(p, (tile + groups) * 64 + ra);
      mb = b7_mask_bits(p, (tile + groups) * 64 + ra + 8);
      pair_glu(a1, s1, sg1, ma, mb);
    }
    fence_proxy_async();
    allsync();
    if (tid == 0) mbar_arrive(bar + 19);
    fence_regs(dw);
    wgmma_fence();
    static_for<4>([&](auto kk) {
      constexpr int k = decltype(kk)::value;
      mma_weight128(dw, smem_desc(smem_u32(sg0 + k * 32), 16, 1024, 1),
                    smem_desc(smem_u32(s0 + k * 2048), 8192, 1024, 1), round > 0 || k > 0);
    });
    if (second) {
      static_for<4>([&](auto kk) {
        constexpr int k = decltype(kk)::value;
        mma_weight128(dw, smem_desc(smem_u32(sg1 + k * 32), 16, 1024, 1),
                      smem_desc(smem_u32(s1 + k * 2048), 8192, 1024, 1), 1);
      });
    }
    wgmma_commit();
#if B7_SRC_OVERLAP_DW
    prev_slot = slot;
    prev_second = second;
#else
    wgmma_wait<0>();
    fence_regs(dw);
    allsync();
    if (tid == 0) {
      mbar_arrive(bar + 4 + slot);
      if (second) mbar_arrive(bar + 4 + slot + 1);
    }
#endif
  }
#if B7_SRC_OVERLAP_DW
  if (prev_slot >= 0) {
    wgmma_wait<0>();
    fence_regs(dw);
    allsync();
    if (tid == 0) {
      mbar_arrive(bar + 4 + prev_slot);
      if (prev_second) mbar_arrive(bar + 4 + prev_slot + 1);
    }
  }
#endif
#else
  uint64_t desc = smem_desc(smem_u32(sm + 81920), 16, 1024, 1);
  for (int round = 0; round < rounds; round += 2) {
    int slot = round % 4, tile = cid + round * groups;
    bool second = round + 1 < rounds;
    uint8_t* s0 = sm + slot * 20480;
    uint8_t* s1 = sm + ((slot + 1) % 4) * 20480;
    uint8_t* sg0 = sm + 98304;
    uint8_t* sg1 = sm + 106496;
    mbar_wait(bar + slot, (round / 4) & 1);
    uint32_t xn[8][4];
    load_frag_bf16<8, 8192>(xn, smem_u32(s0), w * 16, lane);
    int ra = w * 16 + lane / 4;
    uint32_t ma = b7_mask_bits(p, tile * 64 + ra), mb = b7_mask_bits(p, tile * 64 + ra + 8);
    float a0[32] = {}, a1[32] = {};
    pair_gp(a0, xn, desc);
    wgmma_wait<0>();
    fence_regs(a0);
    if (second) {
      mbar_wait(bar + slot + 1, (round / 4) & 1);
      load_frag_bf16<8, 8192>(xn, smem_u32(s1), w * 16, lane);
      pair_gp(a1, xn, desc);
    }
    if (round > 0) mbar_wait(bar + 20, ((round / 2) - 1) & 1);
    pair_glu(a0, s0, sg0, ma, mb);
    if (second) {
      wgmma_wait<0>();
      fence_regs(a1);
      ma = b7_mask_bits(p, (tile + groups) * 64 + ra);
      mb = b7_mask_bits(p, (tile + groups) * 64 + ra + 8);
      pair_glu(a1, s1, sg1, ma, mb);
    }
    fence_proxy_async();
    allsync();
    if (tid == 0) mbar_arrive(bar + 19);
    fence_regs(dw);
    wgmma_fence();
    static_for<4>([&](auto kk) {
      constexpr int k = decltype(kk)::value;
      mma_weight128(dw, smem_desc(smem_u32(sg0 + k * 32), 16, 1024, 1),
                    smem_desc(smem_u32(s0 + k * 2048), 8192, 1024, 1), round > 0 || k > 0);
    });
    if (second) {
      static_for<4>([&](auto kk) {
        constexpr int k = decltype(kk)::value;
        mma_weight128(dw, smem_desc(smem_u32(sg1 + k * 32), 16, 1024, 1),
                      smem_desc(smem_u32(s1 + k * 2048), 8192, 1024, 1), 1);
      });
    }
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(dw);
    allsync();
    if (tid == 0) {
      mbar_arrive(bar + 4 + slot);
      if (second) mbar_arrive(bar + 4 + slot + 1);
    }
  }
#endif
  store_pair_dw(p, dw, cid, rank, sm);
}

#define B7_STR_(x) #x
#define B7_STR(x) B7_STR_(x)

TMN_DEVI void input128(float (&d)[64], uint64_t a, uint64_t b, int acc) {
  asm volatile(
      "{ .reg .pred p;setp.ne.b32 p, %66, 0;"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      "%64,%65,p,1,1,1," B7_STR(B7_WT_MN) "; }"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b), "r"(acc));
}

TMN_DEVI void wide_gate(float (&a)[64], uint8_t* wb, uint8_t* xs) {
  fence_regs(a);
  wgmma_fence();
  static_for<8>([&](auto kk) {
    constexpr int k = decltype(kk)::value;
    uint64_t b = smem_desc(smem_u32(wb + (k / 4) * 16384 + (k % 4) * 32), 16, 1024, 1);
    uint64_t x = smem_desc(smem_u32(xs + (k / 4) * 8192 + (k % 4) * 32), 16, 1024, 1);
    asm volatile(
        "{ .reg .pred p;setp.ne.b32 p,%66,0;"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "%64,%65,p,1,1,0,0; }"
        : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]),
          "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]),
          "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]),
          "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]), "+f"(a[30]), "+f"(a[31]),
          "+f"(a[32]), "+f"(a[33]), "+f"(a[34]), "+f"(a[35]), "+f"(a[36]), "+f"(a[37]), "+f"(a[38]), "+f"(a[39]),
          "+f"(a[40]), "+f"(a[41]), "+f"(a[42]), "+f"(a[43]), "+f"(a[44]), "+f"(a[45]), "+f"(a[46]), "+f"(a[47]),
          "+f"(a[48]), "+f"(a[49]), "+f"(a[50]), "+f"(a[51]), "+f"(a[52]), "+f"(a[53]), "+f"(a[54]), "+f"(a[55]),
          "+f"(a[56]), "+f"(a[57]), "+f"(a[58]), "+f"(a[59]), "+f"(a[60]), "+f"(a[61]), "+f"(a[62]), "+f"(a[63])
        : "l"(x), "l"(b), "r"(int(k > 0)));
  });
  wgmma_commit();
  wgmma_wait<0>();
  fence_regs(a);
}

TMN_DEVI int consumer_max_rounds(const Params& p, int cid, int groups, int rank) {
#if B7_CONS_MULTICAST
  int base_rank = (rank / B7_HW_CLUSTER) * B7_HW_CLUSTER;
  int first_tile = cid + base_rank * groups;
#else
  int first_tile = cid + rank * groups;
#endif
  if (first_tile >= p.tiles) return 0;
  return (p.tiles - 1 - first_tile) / (CONSUMERS * groups) + 1;
}

TMN_DEVI void consumer_producer(const Params& p, uint8_t* sm, uint64_t* bar) {
  int rank = blockIdx.x % GROUP - SOURCES, cid = blockIdx.x / GROUP, groups = gridDim.x / GROUP;
  if (threadIdx.x >= 64) return;
  if (threadIdx.x >= 32) {
    int lane = threadIdx.x % 32;
    int round = 0;
    for (int tile = cid + rank * groups; tile < p.tiles; tile += CONSUMERS * groups, ++round) {
      int sequence = rank + round * CONSUMERS, rs = sequence % RINGS;
      unsigned* flags = p.flags + (cid * RINGS + rs) * (SOURCES + 2);
      if (round > 0) mbar_wait(bar + 17, (round - 1) & 1);
      for (int phase = 0; phase < RING_PHASES; ++phase) {
        int slot = phase % RING_SLOTS;
        int plane = (phase * RING_CHUNK) / 32768;
        int chunk_source = ((phase * RING_CHUNK) % 32768) / 4096;
        if (phase >= RING_SLOTS && lane == 0) mbar_wait(bar + 32 + slot, ((phase / RING_SLOTS) - 1) & 1);
        __syncwarp();
        if ((plane & 1) == 0 && lane < RING_CHUNK / 4096) {
          ring_wait(flags - (sequence & 1) * (SOURCES + 2) + 1 + (plane / 2) * 8 + chunk_source + lane,
                    (sequence & ~1) + 1);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive_expect_tx(bar + 24 + slot, RING_CHUNK);
          bulk_load(sm + slot * RING_CHUNK, p.ring + (cid * RINGS + rs) * 131072 + phase * RING_CHUNK,
                    RING_CHUNK, bar + 24 + slot);
        }
      }
      if (lane == 0) {
        for (int slot = 0; slot < RING_SLOTS; ++slot) {
          mbar_wait(bar + 32 + slot, ((RING_PHASES - 1) / RING_SLOTS) & 1);
        }
        publish(flags + SOURCES + 1, sequence + 1);
      }
      __syncwarp();
    }
    return;
  }
  if (threadIdx.x) return;
  int max_rounds = consumer_max_rounds(p, cid, groups, rank);
  for (int round = 0; round < max_rounds; ++round) {
    int tile = cid + (rank + round * CONSUMERS) * groups;
    bool active = tile < p.tiles;
    int row = tile * 64;
    for (int batch = 0; batch < 8; ++batch) {
      int ws = batch % 2;
      if (batch == 2 && active) {
        if (round > 0) mbar_wait(bar + 13, (round - 1) & 1);
        mbar_arrive_expect_tx(bar + 19, 16384);
        for (int k = 0; k < 2; ++k) tma_load_2d_ef(sm + 98304 + k * 8192, &p.dg, bar + 19, k * 64, row);
      }
      if (batch >= 2) mbar_wait(bar + 6 + ws, ((batch / 2) - 1) & 1);
      mbar_arrive_expect_tx(bar + 2 + ws, 32768);
#if B7_CONS_MULTICAST
      signal_peer(bar + 36 + ws, 0);
      if (rank % B7_HW_CLUSTER == 0) {
        mbar_wait(bar + 36 + ws, (batch / 2) & 1);
#if B7_WT_MN
        for (int sub = 0; sub < 2; ++sub) {
          int stage = batch * 2 + sub;
          uint8_t* dst = sm + 32768 + ws * 32768 + sub * 16384;
          multicast_2d(dst, p.wt + stage / 4, bar + 2 + ws, 0, (stage % 4) * 64);
          multicast_2d(dst + 8192, p.wt + stage / 4, bar + 2 + ws, 64, (stage % 4) * 64);
        }
#else
        for (int sub = 0; sub < 2; ++sub) {
          int stage = batch * 2 + sub;
          multicast_2d(sm + 32768 + ws * 32768 + sub * 16384, p.wt + stage / 4, bar + 2 + ws, (stage % 4) * 64, 0);
        }
#endif
      }
#else
#if B7_WT_MN
      for (int sub = 0; sub < 2; ++sub) {
        int stage = batch * 2 + sub;
        uint8_t* dst = sm + 32768 + ws * 32768 + sub * 16384;
        tma_load_2d_el(dst, p.wt + stage / 4, bar + 2 + ws, 0, (stage % 4) * 64);
        tma_load_2d_el(dst + 8192, p.wt + stage / 4, bar + 2 + ws, 64, (stage % 4) * 64);
      }
#else
      for (int sub = 0; sub < 2; ++sub) {
        int stage = batch * 2 + sub;
        tma_load_2d_el(sm + 32768 + ws * 32768 + sub * 16384, p.wt + stage / 4, bar + 2 + ws, (stage % 4) * 64, 0);
      }
#endif
#endif
    }
    // Wait for batch=6 (ws=0, slot=0) to complete so sm+0..16384 and sm+32768..65536 are free!
    // Overlap x + wgate TMA loads with batch=7 WGMMA!
    mbar_wait(bar + 6 + 0, 1);
    mbar_arrive_expect_tx(bar + 12, active ? 49152 : 32768);
#if B7_CONS_MULTICAST
    signal_peer(bar + 38, 0);
    if (rank % B7_HW_CLUSTER == 0) {
      mbar_wait(bar + 38, round & 1);
      for (int k = 0; k < 2; ++k) multicast_2d(sm + WGATE_OFF + k * 16384, &p.wgate, bar + 12, k * 64, 0);
    }
#else
    for (int k = 0; k < 2; ++k) tma_load_2d_el(sm + WGATE_OFF + k * 16384, &p.wgate, bar + 12, k * 64, 0);
#endif
    if (active) {
      for (int k = 0; k < 2; ++k) tma_load_2d_ef(sm + k * 8192, &p.x, bar + 12, k * 64, row);
    }
    // Wait for batch=7 (ws=1, slot=1) to complete so sm+16384..32768 is free, then load res!
    mbar_wait(bar + 6 + 1, 1);
    if (active) {
      mbar_arrive_expect_tx(bar + 14, 16384);
      for (int k = 0; k < 2; ++k) tma_load_2d_ef(sm + 16384 + k * 8192, &p.res, bar + 14, k * 64, row);
    }
    mbar_wait(bar + 17, round & 1);
  }
}

TMN_DEVI void consumer_compute(const Params& p, uint8_t* sm, uint64_t* bar, const float* gamma, const float* beta) {
  int rank = blockIdx.x % GROUP - SOURCES, cid = blockIdx.x / GROUP, groups = gridDim.x / GROUP;
  int tid = threadIdx.x % 128, lane = tid % 32, w = tid / 32;
  float run_g = 0.f, run_b = 0.f;
#if B7_CACHE_GAMMA
  float2 gcache[16];
  static_for<8>([&](auto qq) {
    constexpr int q = decltype(qq)::value;
    static_for<2>([&](auto pp) {
      constexpr int pair = decltype(pp)::value;
      int c = q * 16 + 2 * (lane % 4) + 8 * pair;
      gcache[q * 2 + pair] = lds64f(smem_u32(gamma) + 4u * c);
    });
  });
#endif
  int max_rounds = consumer_max_rounds(p, cid, groups, rank);
  for (int round = 0; round < max_rounds; ++round) {
    int tile = cid + (rank + round * CONSUMERS) * groups;
    if (tile >= p.tiles) {
      // Dummy tail round for multicast partner parity
      for (int batch = 0; batch < 8; ++batch) {
        int ws = batch % 2;
        mbar_wait(bar + 2 + ws, (batch / 2) & 1);
        allsync();
        if (tid == 0) mbar_arrive(bar + 6 + ws);
      }
      mbar_wait(bar + 12, round & 1);
      allsync();
      if (tid == 0) mbar_arrive(bar + 17);
      continue;
    }
    int row = tile * 64;
    float acc[64] = {};
    fence_regs(acc);
    wgmma_fence();
#if B7_OVERLAP_WGMMA
    for (int batch = 0; batch < 8; ++batch) {
      int slot = batch % 2, ws = batch % 2;
      mbar_wait(bar + 24 + slot, (batch / 2) & 1);
      mbar_wait(bar + 2 + ws, (batch / 2) & 1);
      for (int sub = 0; sub < 2; ++sub) {
        int stage = batch * 2 + sub;
        uint8_t* ds = sm + slot * 16384 + sub * 8192;
        static_for<4>([&](auto kk) {
          constexpr int k = decltype(kk)::value;
#if B7_WT_MN
          input128(acc, smem_desc(smem_u32(ds + k * 2048), 16, 1024, 1),
                   smem_desc(smem_u32(sm + 32768 + ws * 32768 + sub * 16384 + k * 2048), 8192, 1024, 1),
                   stage > 0 || k > 0);
#else
          input128(acc, smem_desc(smem_u32(ds + k * 2048), 16, 1024, 1),
                   smem_desc(smem_u32(sm + 32768 + ws * 32768 + sub * 16384 + k * 32), 16, 1024, 1),
                   stage > 0 || k > 0);
#endif
        });
      }
      wgmma_commit();
      if (batch > 0) {
        wgmma_wait<1>();
        int pslot = (batch - 1) & 1;
        allsync();
        if (tid == 0) {
          mbar_arrive(bar + 6 + pslot);
          mbar_arrive(bar + 32 + pslot);
        }
      }
    }
    wgmma_wait<0>();
    fence_regs(acc);
    allsync();
    if (tid == 0) {
      mbar_arrive(bar + 6 + 1);
      mbar_arrive(bar + 32 + 1);
    }
#else
    for (int batch = 0; batch < 8; ++batch) {
      int slot = batch % 2, ws = batch % 2;
      mbar_wait(bar + 24 + slot, (batch / 2) & 1);
      mbar_wait(bar + 2 + ws, (batch / 2) & 1);
      for (int sub = 0; sub < 2; ++sub) {
        int stage = batch * 2 + sub;
        uint8_t* ds = sm + slot * 16384 + sub * 8192;
        static_for<4>([&](auto kk) {
          constexpr int k = decltype(kk)::value;
#if B7_WT_MN
          input128(acc, smem_desc(smem_u32(ds + k * 2048), 16, 1024, 1),
                   smem_desc(smem_u32(sm + 32768 + ws * 32768 + sub * 16384 + k * 2048), 8192, 1024, 1),
                   stage > 0 || k > 0);
#else
          input128(acc, smem_desc(smem_u32(ds + k * 2048), 16, 1024, 1),
                   smem_desc(smem_u32(sm + 32768 + ws * 32768 + sub * 16384 + k * 32), 16, 1024, 1),
                   stage > 0 || k > 0);
#endif
        });
      }
      wgmma_commit();
      wgmma_wait<0>();
      fence_regs(acc);
      allsync();
      if (tid == 0) {
        mbar_arrive(bar + 6 + ws);
        mbar_arrive(bar + 32 + slot);
      }
    }
#endif
    mbar_wait(bar + 12, round & 1);
    {
      float gate[64] = {};
      mbar_wait(bar + 19, round & 1);
      wide_gate(gate, sm + WGATE_OFF, sm + 98304);
      static_for<64>([&](auto jj) {
        constexpr int j = decltype(jj)::value;
        acc[j] = math::round_bf16(acc[j] + math::round_bf16(gate[j]));
      });
    }
    uint32_t raw[8][4];
    load_frag_bf16<8, 8192>(raw, smem_u32(sm), w * 16, lane);
    LnStats st = ln_stats_only<8>(raw, gamma, beta, lane, 1e-5f);
    float mu[2] = {st.mA, st.mB}, rs[2] = {st.rA, st.rB};
    float s1[2][2] = {}, s2[2][2] = {};
    static_for<8>([&](auto qq) {
      constexpr int q = decltype(qq)::value;
      static_for<4>([&](auto jj) {
        constexpr int j = decltype(jj)::value;
        int rr = j & 1;
        float xa = __fmul_rn(__fsub_rn(bf16lo(raw[q][j]), mu[rr]), rs[rr]);
        float xb = __fmul_rn(__fsub_rn(bf16hi(raw[q][j]), mu[rr]), rs[rr]);
#if B7_CACHE_GAMMA
        float2 g2 = gcache[q * 2 + (j >> 1)];
#else
        int c = q * 16 + 2 * (lane % 4) + 8 * (j >> 1);
        float2 g2 = lds64f(smem_u32(gamma) + 4u * c);
#endif
        float ha = acc[q * 8 + j * 2] * g2.x, hb = acc[q * 8 + j * 2 + 1] * g2.y;
        s1[q / 4][rr] += ha * xa + hb * xb;
        s2[q / 4][rr] += ha + hb;
      });
    });
    float c1[2], c2[2];
    static_for<2>([&](auto ii) {
      constexpr int i = decltype(ii)::value;
      c1[i] = quad_sum(s1[0][i]) / 128.f + quad_sum(s1[1][i]) / 128.f;
      c2[i] = quad_sum(s2[0][i]) / 128.f + quad_sum(s2[1][i]) / 128.f;
    });
    // Wait for res (sm+16384..32768) and ensure wide_gate finished reading sm+98304 & sm+32768 before writing dx & tmp.
    mbar_wait(bar + 14, round & 1);
    allsync();
    float* tmp = reinterpret_cast<float*>(sm + 32768);
    int mat = lane / 8, r8 = lane % 8, lrow = w * 16 + r8 + 8 * (mat & 1);
    static_for<8>([&](auto qq) {
      constexpr int q = decltype(qq)::value;
      uint32_t res_f[4], out_f[4];
      uint32_t addr = swz128(lrow, (2 * (q % 4) + (mat >> 1)) * 16);
      ldsm_x4(res_f, smem_u32(sm + 16384 + (q / 4) * 8192) + addr);
      static_for<2>([&](auto pp) {
        constexpr int pair = decltype(pp)::value;
        int c = q * 16 + 2 * (lane % 4) + 8 * pair;
        float xaa = __fmul_rn(__fsub_rn(bf16lo(raw[q][pair * 2]), mu[0]), rs[0]);
        float xab = __fmul_rn(__fsub_rn(bf16hi(raw[q][pair * 2]), mu[0]), rs[0]);
        float xba = __fmul_rn(__fsub_rn(bf16lo(raw[q][pair * 2 + 1]), mu[1]), rs[1]);
        float xbb = __fmul_rn(__fsub_rn(bf16hi(raw[q][pair * 2 + 1]), mu[1]), rs[1]);
        float da = acc[q * 8 + pair * 4], db = acc[q * 8 + pair * 4 + 1];
        float dc = acc[q * 8 + pair * 4 + 2], dd = acc[q * 8 + pair * 4 + 3];
#if B7_CACHE_GAMMA
        float2 g2 = gcache[q * 2 + pair];
#else
        float2 g2 = lds64f(smem_u32(gamma) + 4u * c);
#endif
        uint32_t oa = pack_bf16((__fmul_rn(da, g2.x) - fmaf(xaa, c1[0], c2[0])) * rs[0],
                                (__fmul_rn(db, g2.y) - fmaf(xab, c1[0], c2[0])) * rs[0]);
        uint32_t ob = pack_bf16((__fmul_rn(dc, g2.x) - fmaf(xba, c1[1], c2[1])) * rs[1],
                                (__fmul_rn(dd, g2.y) - fmaf(xbb, c1[1], c2[1])) * rs[1]);
        asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(out_f[pair * 2]) : "r"(oa), "r"(res_f[pair * 2]));
        asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(out_f[pair * 2 + 1]) : "r"(ob), "r"(res_f[pair * 2 + 1]));
        float dga = da * xaa + dc * xba, dgb = db * xab + dd * xbb;
        float dba = da + dc, dbb = db + dd;
        for (int sh = 4; sh < 32; sh *= 2) {
          dga += __shfl_xor_sync(0xffffffff, dga, sh);
          dgb += __shfl_xor_sync(0xffffffff, dgb, sh);
          dba += __shfl_xor_sync(0xffffffff, dba, sh);
          dbb += __shfl_xor_sync(0xffffffff, dbb, sh);
        }
        if (lane < 4) {
          *reinterpret_cast<float2*>(&tmp[w * 256 + c]) = make_float2(dga, dgb);
          *reinterpret_cast<float2*>(&tmp[w * 256 + 128 + c]) = make_float2(dba, dbb);
        }
      });
      stsm_x4(smem_u32(sm + 98304 + (q / 4) * 8192) + addr, out_f[0], out_f[1], out_f[2], out_f[3]);
    });
    allsync();
    run_g += (tmp[tid] + tmp[256 + tid]) + (tmp[512 + tid] + tmp[768 + tid]);
    run_b += (tmp[128 + tid] + tmp[384 + tid]) + (tmp[640 + tid] + tmp[896 + tid]);
    fence_proxy_async();
    allsync();
    if (tid == 0) {
      mbar_arrive(bar + 17);
      store2d(&p.dx, sm + 98304, 0, row);
      store2d(&p.dx, sm + 98304 + 8192, 64, row);
      tma_store_commit();
      tma_store_wait_read<0>();
      mbar_arrive(bar + 13);
    }
  }
  if (tid == 0) tma_store_wait_all();
  p.partln[(cid * CONSUMERS + rank) * 256 + tid] = run_g;
  p.partln[(cid * CONSUMERS + rank) * 256 + 128 + tid] = run_b;
}

extern "C" __global__ __launch_bounds__(256, 2) __cluster_dims__(B7_HW_CLUSTER, 1, 1)
void b7_joint(__grid_constant__ const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint64_t bar[40];
  __shared__ float gamma[128], beta[128];
  int wi = threadIdx.x / 128, rank = blockIdx.x % GROUP, groups = gridDim.x / GROUP;
  if (threadIdx.x < 128) {
    gamma[threadIdx.x] = p.gamma[threadIdx.x];
    beta[threadIdx.x] = p.beta[threadIdx.x];
  }
  if (threadIdx.x == 0) {
    if (rank < SOURCES) {
      pfTmaps(&p.xn, &p.wp, rank < 8 ? &p.dl : &p.dr);
    } else {
      pfTmaps(&p.dg, &p.wgate, &p.x, &p.res, &p.dx, &p.wt[0], &p.wt[1], &p.wt[2], &p.wt[3]);
    }
    for (int i = 0; i < 40; ++i) {
      int cnt = 1;
      if (B7_MULTICAST && rank < SOURCES && i >= 32 && i < 36) cnt = B7_HW_CLUSTER;
      if (B7_CONS_MULTICAST && rank >= SOURCES && i >= 36 && i < 39) cnt = B7_HW_CLUSTER;
      mbar_init(bar + i, cnt);
    }
    fence_barrier_init();
  }
  __syncthreads();
#if B7_MULTICAST || B7_CONS_MULTICAST
  cooperative_groups::this_cluster().sync();
#endif
  if (rank < SOURCES) {
    if (threadIdx.x == 0) {
      mbar_arrive_expect_tx(bar + 18, 16384);
      for (int k = 0; k < 2; ++k) tma_load_2d_el(sm + 81920 + k * 8192, &p.wp, bar + 18, k * 64, rank * 64);
    }
    mbar_wait(bar + 18, 0);
    __syncthreads();
    if (wi == 0) {
      setmaxnreg_dec<B7_PRODUCER_REGS>();
      source_producer(p, sm, bar);
    } else {
      setmaxnreg_inc<256 - B7_PRODUCER_REGS>();
      source_compute(p, sm, bar);
    }
  } else {
    if (wi == 0) {
      setmaxnreg_dec<B7_PRODUCER_REGS>();
      consumer_producer(p, sm, bar);
    } else {
      setmaxnreg_inc<256 - B7_PRODUCER_REGS>();
      consumer_compute(p, sm, bar, gamma, beta);
    }
  }
  cooperative_groups::this_grid().sync();
  for (int i = blockIdx.x * THREADS + threadIdx.x; i < 131328; i += gridDim.x * THREADS) {
    float v = 0.f;
    if (i < 131072) {
#if B7_REDUCE_NATIVE
      int rk = i / 8192, j = i % 8192;
#if B7_TRANSPOSE_PART
      int half = j / 4096, c = (j % 4096) / 32, h = j % 32;
#else
      int half = j / 4096, c = j % 128, h = (j % 4096) / 128;
#endif
      int kind = (rk / 8) * 2 + (half == 0), out = kind * 32768 + c * 256 + (rk % 8) * 32 + h;
#else
      int kind = i / 32768, c = (i / 256) % 128, h = i % 256, rk = (kind / 2) * 8 + h / 32, out = i;
#if B7_TRANSPOSE_PART
      int j = ((kind & 1) ? 0 : 4096) + c * 32 + h % 32;
#else
      int j = ((kind & 1) ? h % 32 : 32 + h % 32) * 128 + c;
#endif
#endif
      for (int a = 0; a < groups; ++a) v += p.partw[(a * SOURCES + rk) * 8192 + j];
      p.dw[out] = master_value(v);
    } else {
      int c = i - 131072;
      for (int a = 0; a < groups * CONSUMERS; ++a) v += p.partln[a * 256 + c];
      (c < 128 ? p.dgam : p.dbeta)[c % 128] = v;
    }
  }
  int total_flags = groups * RINGS * (SOURCES + 2);
  for (int i = blockIdx.x * THREADS + threadIdx.x; i < total_flags; i += gridDim.x * THREADS) {
    p.flags[i] = 0;
  }
}
