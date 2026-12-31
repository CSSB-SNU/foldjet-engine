// SPDX-License-Identifier: Apache-2.0
// Ringless H100 (sm_90a) Bidirectional TriMul B7 v4 Backward Kernels (D=128, C_ab=512).
//
// Architecture (ZERO global ring, ZERO pack_into w1, ZERO dg / W_g / dxn_buf memset):
//   1. b7_v4_main (132 CTAs = 33 replicas x 4 channel groups, 66 2-CTA clusters, 384 threads/CTA):
//      - WG0 (32 regs): TMA producer with 2-CTA cluster multicast on xn (L2::evict_last) + evict_first dl/dr.
//      - WG1 & WG2 (232 regs each): 2 compute warpgroups, each owning 64 output channels (32 KB resident weights).
//      - Total 64 KB weights (W_val, W_gate) resident directly from row-major [256, 128] weights.
//      - Computes recompute_fwd (m64n64k16), pair_glu (tanh.approx.f32), dW (m64n128k16), dxn_partial (m64n128k16).
//      - Sums WG1 + WG2 dxn_partial in FP32 and issues fire-and-forget Hopper TMA reduce.add.bf16
//        directly on top of dxn_buf (already initialized with dxn_gate = dg @ W_g by b1_dxngate_bidir!).
//   2. b7_v4_ln_only (high-occupancy 8 CTAs/SM = 1056 CTAs, 256 threads/CTA, 16 threads/row):
//      - Reads ONLY dxn_buf + x + dy + gamma, computes LN_in backward + residual dx, writes dx + partln.
//      - 604 MB total HBM traffic @ ~3.0 TB/s -> ~195 us @ L=768.
//   3. b7_v4_reduce (PDL-overlapped with b7_v4_ln_only):
//      - Unrolled U=33 __ldg reduction of partw -> dw [4, 128, 256] and partln -> dgam/dbeta [128].
#include <cooperative_groups.h>
#include "common_recompute.cuh"

#ifndef B7V4_REPS
#define B7V4_REPS 33
#endif
#ifndef B7V4_STAGES
#define B7V4_STAGES 3
#endif
#ifndef B7V4_PROD_REGS
#define B7V4_PROD_REGS 32
#endif
#ifndef B7V4_CONS_REGS
#define B7V4_CONS_REGS 232
#endif
#ifndef B7V4_TOKEN_MASK
#define B7V4_TOKEN_MASK 0
#endif
#ifndef B7V4_N
#define B7V4_N 768
#endif
#ifndef B7V4_LN_CTAS
#define B7V4_LN_CTAS 1056
#endif
#ifndef MASTER_FP32
#define MASTER_FP32 0
#endif

static_assert(B7V4_STAGES == 3, "SMEM layout sized for 3 input stages");
static_assert(128 * B7V4_PROD_REGS + 256 * B7V4_CONS_REGS <= 65536, "CTA register pool exceeded");

#if MASTER_FP32
using MasterDW = float;
TMN_DEVI float master_value(float v) { return v; }
#else
using MasterDW = __nv_bfloat16;
TMN_DEVI __nv_bfloat16 master_value(float v) { return __float2bfloat16_rn(v); }
#endif

// Shared memory layout for b7_v4_main (229,888 B <= 232,448 B opt-in limit on H100):
// Per-WG contiguous [W_val_wg; W_gate_wg] layout (32 KB/WG) enables single m64n128k16 recompute_fwd!
//   cwg=0: sm + 0     (+0: W_val[:,0:64], +8192: W_gate[:,0:64], +16384: W_val[:,64:128], +24576: W_gate[:,64:128])
//   cwg=1: sm + 32768 (same layout for channels +64..127)
constexpr int V4_S_W      = 0;       // 65,536 B: 2 WGs x 32,768 B resident weights
constexpr int V4_S_IN     = 65536;   // 98,304 B: 3 stages x 32,768 B (xn [16K] + d_side [16K])
constexpr int V4_S_DGDP   = 163840;  // 32,768 B: 2 WGs x 16,384 B (dg [8K] + dp [8K] each)
constexpr int V4_S_DXN    = 196608;  // 32,768 B: 2 WGs x 16,384 B (1 private dxn_out [64, 128] per WG -> 0 inter-WG sync!)
constexpr int V4_S_BAR    = 229376;  //    512 B: mbarriers
constexpr int V4_SMEM_BYTES = 229888;

// Mbarrier indices in bar[]
constexpr int BAR_W        = 0;  // 1: resident weights loaded
constexpr int BAR_FULL     = 1;  // 1..3: input stage s full (xn + d_side)
constexpr int BAR_EMPTY    = 4;  // 4..6: input stage s consumed by both WG1 & WG2 (count=2)
constexpr int BAR_MC_READY = 7;  // 7..9: both cluster CTAs ready for xn multicast (count=2)

struct MainParams {
    CUtensorMap xn;
    CUtensorMap dl, dr;
    CUtensorMap w[4]; // W_l, W_lg, W_r, W_rg (row-major [256, 128])
    CUtensorMap dxn_buf;
    const __nv_bfloat16* mask;
    float* partw; // [B7V4_REPS, 4, 2, 2, 128, 64] = [B7V4_REPS, 131072]
    int M, tiles;
};

struct LnParams {
    const __nv_bfloat16* dxn_buf;
    const __nv_bfloat16* x;
    const __nv_bfloat16* dy;
    const float* gamma;
    __nv_bfloat16* dx;
    float* partln; // [B7V4_LN_CTAS, 256]
    int M;
};

struct ReduceParams {
    const float* partw;
    const float* partln;
    MasterDW* dw;   // [4, 128, 256]
    float* dgam;    // [128]
    float* dbeta;   // [128]
    int ln_ctas;
};

TMN_DEVI uint32_t v4_mask_bits(const MainParams& p, int t) {
#if B7V4_TOKEN_MASK
    const unsigned char* tk = reinterpret_cast<const unsigned char*>(p.mask);
    return (tk[t / B7V4_N] & tk[t / (B7V4_N * B7V4_N) * B7V4_N + t % B7V4_N]) ? 0x3F803F80u : 0u;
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

TMN_DEVI void tma_load_2d_ef(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int r) {
    constexpr uint64_t pol = 0x12F0000000000000ull; // evict_first
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0],[%1,{%3,%4}],[%2],%5;"
        :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(r), "l"(pol) : "memory");
}

TMN_DEVI void tma_load_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int r) {
    constexpr uint64_t pol = 0x14F0000000000000ull; // evict_last
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0],[%1,{%3,%4}],[%2],%5;"
        :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(r), "l"(pol) : "memory");
}

TMN_DEVI void multicast_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int row) {
    constexpr uint64_t pol = 0x14F0000000000000ull; // evict_last
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0],[%1,{%3,%4}],[%2],%5,%6;"
        :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(row), "h"(uint16_t(0x3)), "l"(pol)
        : "memory");
}

TMN_DEVI void tma_reduce_add_2d(const CUtensorMap* map, const void* src, int c, int r) {
    asm volatile(
        "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0,{%2,%3}],[%1];"
        :: "l"(map), "r"(smem_u32(src)), "r"(c), "r"(r) : "memory");
}

TMN_DEVI uint32_t remote_addr(const void* ptr, int rank) {
    uint32_t v;
    asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(v) : "r"(smem_u32(ptr)), "r"(rank));
    return v;
}

TMN_DEVI void signal_peer(uint64_t* bar, int peer) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _,[%0];"
                 :: "r"(remote_addr(bar, peer)) : "memory");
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

// m64n128k16 with transA=1 (MN-major A), transB=1 (MN-major B)
TMN_DEVI void input128_mn(float (&d)[64], uint64_t a, uint64_t b, int acc) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %66, 0;"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "%64,%65,p,1,1,1,1; }"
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

// Store [64 out_ch, 128 in_ch] accumulator transposed in SMEM to [128 in_ch, 64 out_ch] for coalesced global write.
TMN_DEVI void store_dw_64x128(float* dst, float (&v)[64], uint8_t* tmp_sm, int cwg) {
    const int tid = threadIdx.x & 127;
    const int lane = tid & 31, w = tid >> 5;
    float* const tmp = reinterpret_cast<float*>(tmp_sm);
    static_for<16>([&](auto qq) {
        constexpr int q = decltype(qq)::value;
        const int row = w * 16 + (lane >> 2);
        const int c = q * 8 + 2 * (lane & 3);
        tmp[c * 64 + row]           = v[q * 4];
        tmp[(c + 1) * 64 + row]     = v[q * 4 + 1];
        tmp[c * 64 + row + 8]       = v[q * 4 + 2];
        tmp[(c + 1) * 64 + row + 8] = v[q * 4 + 3];
    });
    named_bar_sync(1 + cwg, 128);
    float4* const dst4 = reinterpret_cast<float4*>(dst);
    const float4* const tmp4 = reinterpret_cast<const float4*>(tmp);
    for (int i = tid; i < 2048; i += 128) dst4[i] = tmp4[i];
    named_bar_sync(1 + cwg, 128);
}

extern "C" __global__ __launch_bounds__(384, 1) __cluster_dims__(2, 1, 1)
void b7_v4_main(__grid_constant__ const MainParams p) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* const bar = reinterpret_cast<uint64_t*>(sm + V4_S_BAR);

    const int group = blockIdx.x & 3;
    const int rep   = blockIdx.x >> 2;
    const int side  = group >> 1;      // 0 = left (dl, W_l/W_lg), 1 = right (dr, W_r/W_rg)
    const int half  = group & 1;       // 0 = ch 0..127 (cluster rank 0), 1 = ch 128..255 (cluster rank 1)
    const int ch_base = half * 128;
    const int wg    = threadIdx.x >> 7; // 0 = producer, 1 = compute 0 (ch +0..63), 2 = compute 1 (ch +64..127)

    if (threadIdx.x == 0) {
        const CUtensorMap* dmap = side ? &p.dr : &p.dl;
        pfTmaps(&p.xn, dmap, &p.w[side * 2], &p.w[side * 2 + 1], &p.dxn_buf);
        mbar_init(bar + BAR_W, 1);
#pragma unroll
        for (int s = 0; s < B7V4_STAGES; ++s) {
            mbar_init(bar + BAR_FULL + s, 1);
            mbar_init(bar + BAR_EMPTY + s, 2);
            mbar_init(bar + BAR_MC_READY + s, 2);
        }
        fence_barrier_init();
        // Load 64 KB resident weights in per-WG m64n128k16 layout: [W_val_wg; W_gate_wg] per k_tile
        mbar_arrive_expect_tx(bar + BAR_W, 65536);
        const CUtensorMap* wval  = &p.w[side * 2];
        const CUtensorMap* wgate = &p.w[side * 2 + 1];
        for (int sub = 0; sub < 2; ++sub) {
            const int r = ch_base + sub * 64;
            uint8_t* const base = sm + V4_S_W + sub * 32768;
            tma_load_2d_el(base + 0,     wval,  bar + BAR_W, 0,  r);
            tma_load_2d_el(base + 8192,  wgate, bar + BAR_W, 0,  r);
            tma_load_2d_el(base + 16384, wval,  bar + BAR_W, 64, r);
            tma_load_2d_el(base + 24576, wgate, bar + BAR_W, 64, r);
        }
    }
    __syncthreads();
    cooperative_groups::this_cluster().sync();

    const int rounds = (rep < p.tiles) ? ((p.tiles - 1 - rep) / B7V4_REPS + 1) : 0;

    if (wg == 0) {
        setmaxnreg_dec<B7V4_PROD_REGS>();
        if (threadIdx.x == 0) {
            const CUtensorMap* dmap = side ? &p.dr : &p.dl;
            for (int round = 0; round < rounds; ++round) {
                const int s = round % B7V4_STAGES;
                const int turn = round / B7V4_STAGES;
                const int tile = rep + round * B7V4_REPS;
                const int row = tile * 64;
                if (round >= B7V4_STAGES) {
                    mbar_wait(bar + BAR_EMPTY + s, (turn - 1) & 1);
                }
                uint8_t* const dst = sm + V4_S_IN + s * 32768;
                mbar_arrive_expect_tx(bar + BAR_FULL + s, 32768);
                signal_peer(bar + BAR_MC_READY + s, 0);
                if (half == 0) {
                    mbar_wait(bar + BAR_MC_READY + s, turn & 1);
                    multicast_2d_el(dst,        &p.xn, bar + BAR_FULL + s, 0,  row);
                    multicast_2d_el(dst + 8192, &p.xn, bar + BAR_FULL + s, 64, row);
                }
                tma_load_2d_ef(dst + 16384,        dmap, bar + BAR_FULL + s, row, ch_base + 0);
                tma_load_2d_ef(dst + 16384 + 8192, dmap, bar + BAR_FULL + s, row, ch_base + 64);
            }
        }
        return;
    }

    // Compute Warpgroups (wg == 1 -> cwg=0, wg == 2 -> cwg=1)
    setmaxnreg_inc<B7V4_CONS_REGS>();
    const int cwg  = wg - 1;
    const int tid  = threadIdx.x & 127;
    const int lane = tid & 31, w = tid >> 5;
    const int mat  = lane >> 3, r8 = lane & 7;
    const int ra   = w * 16 + (lane >> 2);
    const int lrow = w * 16 + r8 + 8 * (mat & 1);

    uint8_t* const sm_w_wg     = sm + V4_S_W    + cwg * 32768;
    uint8_t* const sm_dg_wg    = sm + V4_S_DGDP + cwg * 16384;
    uint8_t* const sm_dp_wg    = sm_dg_wg + 8192;
    uint8_t* const sm_dxn_wg   = sm + V4_S_DXN  + cwg * 16384;

    mbar_wait(bar + BAR_W, 0);

    float dw_val[64] = {}, dw_gate[64] = {};

    for (int round = 0; round < rounds; ++round) {
        const int s = round % B7V4_STAGES;
        const int turn = round / B7V4_STAGES;
        const int tile = rep + round * B7V4_REPS;
        const int row = tile * 64;
        uint8_t* const stage_base = sm + V4_S_IN + s * 32768;
        uint8_t* const sm_xn = stage_base;
        uint8_t* const sm_ds = stage_base + 16384 + cwg * 8192;

        mbar_wait(bar + BAR_FULL + s, turn & 1);

        // 1. Fused Recompute Forward: single m64n128k16 for [val(0..31) | gate(32..63)]!
        float vg[64];
        fence_regs(vg);
        wgmma_fence();
        static_for<8>([&](auto kk) {
            constexpr int k = decltype(kk)::value;
            mma_gate128(vg,
                        smem_desc(smem_u32(sm_xn   + (k / 4) * 8192  + (k % 4) * 32), 16, 1024, 1),
                        smem_desc(smem_u32(sm_w_wg + (k / 4) * 16384 + (k % 4) * 32), 16, 1024, 1),
                        k > 0);
        });
        wgmma_commit();
        const uint32_t ma = v4_mask_bits(p, row + ra);
        const uint32_t mb = v4_mask_bits(p, row + ra + 8);
        wgmma_wait<0>();
        fence_regs(vg);

        // 2. GLU Backward: read d_side [64 ch, 64 rows] -> write dg [64 ch, 64 rows] & dp [64 ch, 64 rows]
        {
            const uint32_t ds_u = smem_u32(sm_ds);
            const uint32_t dg_u = smem_u32(sm_dg_wg);
            const uint32_t dp_u = smem_u32(sm_dp_wg);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t dy[4], dg[4], dp[4];
                const uint32_t addr = swz128(q * 16 + r8 + 8 * (mat >> 1), (w * 16 + 8 * (mat & 1)) * 2);
                ldsm_x4_t(dy, ds_u + addr);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t masked;
                    const uint32_t m = (j & 1) ? mb : ma;
                    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(masked) : "r"(dy[j]), "r"(m));
                    const uint32_t pr = pack_bf16(vg[q * 8 + j * 2],      vg[q * 8 + j * 2 + 1]);
                    const uint32_t gr = pack_bf16(vg[32 + q * 8 + j * 2], vg[32 + q * 8 + j * 2 + 1]);
                    const float ga = fast_sigmoid(bf16lo(gr)), gb = fast_sigmoid(bf16hi(gr));
                    const float pa = bf16lo(pr), pb = bf16hi(pr);
                    const float dpa = bf16lo(masked) * ga, dpb = bf16hi(masked) * gb;
                    dg[j] = pack_bf16(((bf16lo(masked) * pa) * ga) * (1.f - ga),
                                      ((bf16hi(masked) * pb) * gb) * (1.f - gb));
                    dp[j] = pack_bf16(dpa, dpb);
                }
                stsm_x4_t(dg_u + addr, dg[0], dg[1], dg[2], dg[3]);
                stsm_x4_t(dp_u + addr, dp[0], dp[1], dp[2], dp[3]);
            }
        }
        fence_proxy_async();
        named_bar_sync(1 + cwg, 128);

        // 3. Pipelined dW (group 0) + dxn_partial (group 1): release input stage as soon as dW completes!
        float dxn[64];
        fence_regs(dw_gate);
        fence_regs(dw_val);
        fence_regs(dxn);
        wgmma_fence();
        // Group 0: dw_gate += dg @ xn, dw_val += dp @ xn
        static_for<4>([&](auto kk) {
            constexpr int k = decltype(kk)::value;
            const uint64_t bd = smem_desc(smem_u32(sm_xn + k * 2048), 8192, 1024, 1);
            mma_weight128(dw_gate, smem_desc(smem_u32(sm_dg_wg + k * 32), 16, 1024, 1), bd, round > 0 || k > 0);
            mma_weight128(dw_val,  smem_desc(smem_u32(sm_dp_wg + k * 32), 16, 1024, 1), bd, round > 0 || k > 0);
        });
        wgmma_commit();
        // Group 1: dxn = dg^T @ W_gate_wg + dp^T @ W_val_wg (LBO=16384 spans contiguous [W_val; W_gate]!)
        static_for<4>([&](auto kk) {
            constexpr int k = decltype(kk)::value;
            input128_mn(dxn,
                        smem_desc(smem_u32(sm_dg_wg + k * 2048), 16, 1024, 1),
                        smem_desc(smem_u32(sm_w_wg + 8192 + k * 2048), 16384, 1024, 1),
                        k > 0);
        });
        static_for<4>([&](auto kk) {
            constexpr int k = decltype(kk)::value;
            input128_mn(dxn,
                        smem_desc(smem_u32(sm_dp_wg + k * 2048), 16, 1024, 1),
                        smem_desc(smem_u32(sm_w_wg + 0    + k * 2048), 16384, 1024, 1),
                        1);
        });
        wgmma_commit();

        // Wait for Group 0 (dW) so sm_xn + sm_ds can be released early while Group 1 (dxn) runs!
        wgmma_wait<1>();
        fence_regs(dw_gate);
        fence_regs(dw_val);
        named_bar_sync(1 + cwg, 128);
        if (tid == 0) mbar_arrive(bar + BAR_EMPTY + s);

        // Wait for Group 1 (dxn) AND wait for THIS WG's previous TMA reduce to finish reading sm_dxn_wg!
        wgmma_wait<0>();
        fence_regs(dxn);
        if (round > 0) {
            if (tid == 0) tma_store_wait_read<0>();
            named_bar_sync(1 + cwg, 128);
        }

        // 4. 100% Decoupled per-WG TMA reduce.add.bf16 (ZERO inter-WG barriers!)
        static_for<8>([&](auto qq) {
            constexpr int q = decltype(qq)::value;
            uint32_t f[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f[j] = pack_bf16(dxn[q * 8 + j * 2], dxn[q * 8 + j * 2 + 1]);
            }
            const uint32_t addr = swz128(lrow, (2 * (q % 4) + (mat >> 1)) * 16);
            stsm_x4(smem_u32(sm_dxn_wg + (q / 4) * 8192) + addr, f[0], f[1], f[2], f[3]);
        });
        fence_proxy_async();
        named_bar_sync(1 + cwg, 128);
        if (tid == 0) {
            tma_reduce_add_2d(&p.dxn_buf, sm_dxn_wg,        0,  row);
            tma_reduce_add_2d(&p.dxn_buf, sm_dxn_wg + 8192, 64, row);
            tma_store_commit();
        }
    }

    if (tid == 0) tma_store_wait_all();
    named_bar_sync(3, 256);

    // Store dw_val and dw_gate partials transposed to [128 in_ch, 64 out_ch] using freed V4_S_IN scratch!
    // Each cwg gets its own 32 KB scratch at sm + V4_S_IN + cwg * 32768.
    uint8_t* const tmp_sm = sm + V4_S_IN + cwg * 32768;
    const size_t base_off = ((size_t)rep * 131072) + ((size_t)group * 4 + cwg * 2) * 8192;
    store_dw_64x128(p.partw + base_off,        dw_val,  tmp_sm, cwg);
    store_dw_64x128(p.partw + base_off + 8192, dw_gate, tmp_sm, cwg);
}

// ============================================================================
// b7_v4_ln_only: High-occupancy (4 CTAs/SM -> 64 regs/thread -> 0B spill, 16 threads/row, LDG/STG.E.128)
// Reads ONLY dxn_buf + x + dy + gamma -> 604 MB HBM @ L=768 -> ~195 us!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void b7_v4_ln_only(__grid_constant__ const LnParams p) {
    __shared__ float s_gamma[128];
    __shared__ float s_red[16][256]; // 16 half-warps x (128 dgam + 128 dbeta) = 16 KB

    if (threadIdx.x < 128) s_gamma[threadIdx.x] = p.gamma[threadIdx.x];
    __syncthreads();

    const int hw_id = threadIdx.x >> 4;   // 0..15 half-warps per CTA
    const int hw_lane = threadIdx.x & 15; // 0..15 threads per row (each owns 8 bf16 = 16B = uint4)
    const int c0 = hw_lane * 8;

    float g[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) g[i] = s_gamma[c0 + i];

    float run_g[8] = {}, run_b[8] = {};

    const int total_hw = gridDim.x * 16;
    const int global_hw = blockIdx.x * 16 + hw_id;

    for (int row = global_hw; row < p.M; row += total_hw) {
        const size_t off = (size_t)row * 128 + c0;
        const uint4 x_v   = *reinterpret_cast<const uint4*>(p.x + off);
        const uint4 dxn_v = *reinterpret_cast<const uint4*>(p.dxn_buf + off);
        const uint4 dy_v  = *reinterpret_cast<const uint4*>(p.dy + off);

        const uint32_t* const xu = reinterpret_cast<const uint32_t*>(&x_v);
        const uint32_t* const du = reinterpret_cast<const uint32_t*>(&dxn_v);
        const uint32_t* const ru = reinterpret_cast<const uint32_t*>(&dy_v);

        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += bf16lo(xu[i]) + bf16hi(xu[i]);
#pragma unroll
        for (int sh = 1; sh < 16; sh <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, sh);
        const float mean = sum * (1.f / 128.f);

        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float d0 = bf16lo(xu[i]) - mean;
            const float d1 = bf16hi(xu[i]) - mean;
            var = fmaf(d0, d0, var);
            var = fmaf(d1, d1, var);
        }
#pragma unroll
        for (int sh = 1; sh < 16; sh <<= 1) var += __shfl_xor_sync(0xffffffff, var, sh);
        const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
        const float nms = -mean * rstd;

        float s1 = 0.f, s2 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x0 = fmaf(bf16lo(xu[i]), rstd, nms);
            const float x1 = fmaf(bf16hi(xu[i]), rstd, nms);
            const float d0 = bf16lo(du[i]);
            const float d1 = bf16hi(du[i]);
            const float h0 = d0 * g[2 * i];
            const float h1 = d1 * g[2 * i + 1];
            s1 = fmaf(h0, x0, s1);
            s1 = fmaf(h1, x1, s1);
            s2 += h0 + h1;
            run_g[2 * i]     = fmaf(d0, x0, run_g[2 * i]);
            run_g[2 * i + 1] = fmaf(d1, x1, run_g[2 * i + 1]);
            run_b[2 * i]     += d0;
            run_b[2 * i + 1] += d1;
        }
#pragma unroll
        for (int sh = 1; sh < 16; sh <<= 1) {
            s1 += __shfl_xor_sync(0xffffffff, s1, sh);
            s2 += __shfl_xor_sync(0xffffffff, s2, sh);
        }
        const float c1 = s1 * (1.f / 128.f);
        const float c2 = s2 * (1.f / 128.f);

        uint4 out_v;
        uint32_t* const ou = reinterpret_cast<uint32_t*>(&out_v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x0 = fmaf(bf16lo(xu[i]), rstd, nms);
            const float x1 = fmaf(bf16hi(xu[i]), rstd, nms);
            const float a = (bf16lo(du[i]) * g[2 * i]     - fmaf(x0, c1, c2)) * rstd;
            const float b = (bf16hi(du[i]) * g[2 * i + 1] - fmaf(x1, c1, c2)) * rstd;
            const uint32_t oa = pack_bf16(a, b);
            asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(ou[i]) : "r"(oa), "r"(ru[i]));
        }
        *reinterpret_cast<uint4*>(p.dx + off) = out_v;
    }

    // Reduce across 16 half-warps in SMEM
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[hw_id][c0 + i]       = run_g[i];
        s_red[hw_id][128 + c0 + i] = run_b[i];
    }
    __syncthreads();

    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) tot += s_red[k][threadIdx.x];
    p.partln[(size_t)blockIdx.x * 256 + threadIdx.x] = tot;

    asm volatile("griddepcontrol.launch_dependents;");
}

// ============================================================================
// b7_v4_reduce: High-occupancy (4 CTAs/SM) PDL-overlapped vectorized float4 reduction
// Grid: 516 blocks x 64 threads (blocks 0..511 -> dw via float4, blocks 512..515 -> dgam/dbeta)
// ============================================================================
extern "C" __global__ __launch_bounds__(64)
void b7_v4_reduce(__grid_constant__ const ReduceParams p) {
    if (blockIdx.x < 512) {
        // partw was produced by b7_v4_main (already complete!), so NO griddepcontrol.wait needed!
        const int i4 = blockIdx.x * 64 + threadIdx.x; // 0..32767 (each handles 4 contiguous h elements)
        const int i  = i4 * 4;
        const int h       = i & 63;
        const int c       = (i >> 6) & 127;
        const int is_gate = (i >> 13) & 1;
        const int cwg     = (i >> 14) & 1;
        const int group   = (i >> 15) & 3;
        const int side    = group >> 1;
        const int half    = group & 1;
        const int kind    = side * 2 + is_gate;
        const int out_ch  = half * 128 + cwg * 64 + h;

        const float4* const pw4 = reinterpret_cast<const float4*>(p.partw);
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int U = (B7V4_REPS % 11 == 0) ? 11 : 1;
        int r = 0;
        for (; r + U <= B7V4_REPS; r += U) {
            float4 v[U];
#pragma unroll
            for (int k = 0; k < U; ++k) v[k] = __ldg(pw4 + (size_t)(r + k) * 32768 + i4);
#pragma unroll
            for (int k = 0; k < U; ++k) {
                s.x += v[k].x; s.y += v[k].y; s.z += v[k].z; s.w += v[k].w;
            }
        }
        for (; r < B7V4_REPS; ++r) {
            const float4 v = __ldg(pw4 + (size_t)r * 32768 + i4);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        const int out_base = kind * 32768 + c * 256 + out_ch;
        p.dw[out_base + 0] = master_value(s.x);
        p.dw[out_base + 1] = master_value(s.y);
        p.dw[out_base + 2] = master_value(s.z);
        p.dw[out_base + 3] = master_value(s.w);
    } else if (blockIdx.x < 516) {
        asm volatile("griddepcontrol.wait;");
        const int c = (blockIdx.x - 512) * 64 + threadIdx.x;
        float s = 0.f;
        constexpr int ULN = 16;
        int b = 0;
        for (; b + ULN <= p.ln_ctas; b += ULN) {
            float v[ULN];
#pragma unroll
            for (int k = 0; k < ULN; ++k) v[k] = __ldg(p.partln + (size_t)(b + k) * 256 + c);
#pragma unroll
            for (int k = 0; k < ULN; ++k) s += v[k];
        }
        for (; b < p.ln_ctas; ++b) s += __ldg(p.partln + (size_t)b * 256 + c);
        if (c < 128) p.dgam[c] = s;
        else p.dbeta[c - 128] = s;
    }
}
