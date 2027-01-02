// SPDX-License-Identifier: Apache-2.0
// H100 (sm_90a) Direct-FP8 Bidirectional TriMul B1 Backward Kernel (D=128, C_tri=256).
//
// Exact 1x64 tile geometry of b1_split_bidir.cu (0-spill register-resident 2-phase architecture):
//   - Emits e4m3 dt8 [256, L, L] directly via 64B-swizzled [64, 128] async evict_first TMA stores
//     (8 KB/WG = HALF of BF16 B1's 16 KB/WG -> 151 MB total HBM3 writes at L=768!).
//   - Per-direction delayed exact-FP32 scaling: WG0 owns dto (c<128), WG1 owns dti (c>=128).
//   - Includes 6-thread in-place delayed scale updater kernel (exact FP32 scale, CUDA-Graph safe).
#include "common_recompute.cuh"
#include <cuda_fp16.h>

using bf = __nv_bfloat16;

#ifndef B1B_UCOUNT
#define B1B_UCOUNT 132
#endif
#ifndef B1B_AFFINE_UNROLL
#define B1B_AFFINE_UNROLL 4
#endif
#ifndef B1B_GATE_SLOTS
#define B1B_GATE_SLOTS 4
#endif
#ifndef B1B_L
#define B1B_L 384
#endif
#ifndef B1B_BATCHED
#define B1B_BATCHED 0
#endif
#ifndef B1B_GATE_DEMOTE_X
#define B1B_GATE_DEMOTE_X 0
#endif

#if MASTER_FP32
using MasterDW = float;
TMN_DEVI float master_value(float v) { return v; }
#else
using MasterDW = bf;
TMN_DEVI bf master_value(float v) { return __float2bfloat16_rn(v); }
#endif

// Shared memory layout (219,264 B <= 232,448 B opt-in limit on H100):
constexpr int S_DY      = 0;
constexpr int S_RAW0    = 16384;
constexpr int S_RAW1    = 65536;
constexpr int S_WG      = 114688;
constexpr int S_WP      = 147456;
constexpr int S_GO      = 212992;
constexpr int S_BO      = 214016;
constexpr int S_STAT    = 215040;
constexpr int S_LN_STAT = 216064;
constexpr int S_LN_ACC  = 217088;
constexpr int S_BAR     = 219136;
constexpr int S_F8MAX   = 219264; // 32 B: 8 warp maxes (1 float per warp -> 0B spill!)

constexpr int BRAW = 0;
constexpr int BDY  = 2;
constexpr int BW   = 3;

constexpr int PART_W   = 49152;
constexpr int PART_LN  = 512;
constexpr int PART_ALL = PART_W + PART_LN;

struct Params {
    CUtensorMap dy, x, tri, statsmap, wp, wg, dt8, dgmap;
    const bf* ds;
    const float *go, *bo, *rstd;
    MasterDW *dwg, *dwp;
    float *dgo, *dbo, *partw, *partln;
    unsigned int* counts;
    const float* inv_scale; // [2] fp32: inv_scale[0]=dto (c<128), inv_scale[1]=dti (c>=128)
    float* amax;            // [2] fp32: unscaled max |dTri| per direction (nullable)
    int M, L, tiles;
};

TMN_DEVI void pair_sync() { named_bar_sync(0, 256); }

template<int hint>
TMN_DEVI void tma_load_2d_h(void* dst, const CUtensorMap* map, uint64_t* bar, int c, int r) {
    if constexpr (hint == 0) {
        tma_load_2d(dst, map, bar, c, r);
    } else {
        constexpr uint64_t policy = (hint > 0) ? 0x14F0000000000000ull : 0x12F0000000000000ull;
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[%0],[%1,{%3,%4}],[%2],%5;"
            :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c), "r"(r), "l"(policy) : "memory");
    }
}

TMN_DEVI void stmap_2d(const CUtensorMap* map, const void* src, int c, int r) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%2,%3}],[%1];"
                 :: "l"(map), "r"(smem_u32(src)), "r"(c), "r"(r) : "memory");
}

TMN_DEVI void stmap_2d_evict(const CUtensorMap* map, const void* src, int c, int r) {
    constexpr uint64_t policy = 0x12F0000000000000ull;
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0,{%2,%3}],[%1],%4;"
                 :: "l"(map), "r"(smem_u32(src)), "r"(c), "r"(r), "l"(policy) : "memory");
}

TMN_DEVI void load_raw(const Params& p, uint8_t* sm, uint64_t* bar, int s, int row) {
    if (threadIdx.x != 0) return;
    uint8_t* const dst = sm + (s ? S_RAW1 : S_RAW0);
    uint8_t* const st  = sm + S_STAT + s * 512;
    mbar_arrive_expect_tx(bar + BRAW + s, 49152 + 512);
    tma_load_2d_h< 0>(dst,         &p.x,        bar + BRAW + s, 0,  row);
    tma_load_2d_h< 0>(dst + 8192,  &p.x,        bar + BRAW + s, 64, row);
    tma_load_2d_h<-1>(dst + 16384, &p.tri,      bar + BRAW + s, row, 0);
    tma_load_2d_h< 0>(st,          &p.statsmap, bar + BRAW + s, row, 1);
    tma_load_2d_h< 0>(st + 256,    &p.statsmap, bar + BRAW + s, row, 0);
}

TMN_DEVI void load_dy(const Params& p, uint8_t* sm, uint64_t* bar, int row) {
    if (threadIdx.x != 0) return;
    mbar_arrive_expect_tx(bar + BDY, 16384);
    tma_load_2d_h< 0>(sm + S_DY,        &p.dy, bar + BDY, 0,  row);
    tma_load_2d_h< 0>(sm + S_DY + 8192, &p.dy, bar + BDY, 64, row);
}

struct RegFragMask {
    uint32_t bits[3];
    uint32_t scale;
    int period;
    bool cached;
};

TMN_DEVI RegFragMask build_frag_mask_reg(const Params& p, int first) {
    RegFragMask m = {{0u, 0u, 0u}, 0u, 1, false};
    if constexpr (B1B_BATCHED) return m;
    int a = 64 * B1B_UCOUNT, b = B1B_L;
    while (b) { int r = a % b; a = b; b = r; }
    const int period = B1B_L / a;
    if (period > 3) return m;
    m.period = period;
    m.cached = true;
    const int wi = threadIdx.x >> 7, lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
    uint32_t scale = 0;
    if (first < p.tiles) {
        for (int z = 0; z < period; ++z) {
            const int row = ((first + z * B1B_UCOUNT) * 64) % B1B_L;
            uint32_t bits = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int r = row + w * 16 + (lane >> 2) + 8 * (j & 1);
                    if (r >= B1B_L) r -= B1B_L;
                    const int c = wi * 64 + q * 16 + 2 * (lane & 3) + 8 * (j >> 1);
                    const uint32_t ds = *reinterpret_cast<const uint32_t*>(p.ds + r * 128 + c);
                    bits |= (uint32_t((ds & 65535) != 0) << (q * 8 + j * 2)) |
                            (uint32_t((ds >> 16) != 0)   << (q * 8 + j * 2 + 1));
                    scale |= (ds & 65535) | (ds >> 16);
                }
            }
            m.bits[z] = bits;
        }
    }
    m.scale = scale;
    return m;
}

TMN_DEVI uint32_t param_ptr(uint8_t* sm, int s, int r, int c) {
    return smem_u32(r < 16 ? (sm + S_DY) : (sm + (s ? S_RAW1 : S_RAW0)))
           + (r & 15) * 1024 + (c ^ ((r & 3) * 8)) * 4;
}

TMN_DEVI void param_store(uint8_t* sm, int s, int r, int c, float a, float b) {
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};"
                 :: "r"(param_ptr(sm, s, r, c)), "f"(a), "f"(b));
}

TMN_DEVI float param_reduce(uint8_t* sm, int s, int c) {
    float parts[4];
#pragma unroll 4
    for (int w = 0; w < 4; ++w) {
        float v[8];
        static_for<8>([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            asm volatile("ld.shared.f32 %0, [%1];"
                         : "=f"(v[r]) : "r"(param_ptr(sm, s, w * 8 + r, c)));
        });
        parts[w] = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3])),
                             __fadd_rn(__fadd_rn(v[4], v[5]), __fadd_rn(v[6], v[7])));
    }
    return __fadd_rn(__fadd_rn(parts[0], parts[1]), __fadd_rn(parts[2], parts[3]));
}

TMN_DEVI void store_weight_partial(const Params& p, float (&acc)[64], int kind) {
    const int wi = threadIdx.x >> 7, lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 3;
    float* const out = p.partw + (size_t)blockIdx.x * PART_W + kind * 16384;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int rr = w * 16 + (lane >> 2) + (kind == 0 ? wi * 64 : 0);
        const int c = q * 8 + 2 * (lane & 3) + (kind == 0 ? 0 : wi * 128);
        const int stride = (kind == 0) ? 128 : 256;
        stg64f(out + rr * stride + c, acc[4 * q], acc[4 * q + 1]);
        stg64f(out + (rr + 8) * stride + c, acc[4 * q + 2], acc[4 * q + 3]);
    }
}

TMN_DEVI void gate_phase_lifo(const Params& p, uint8_t* sm, uint64_t* bar, int ntiles) {
    if (ntiles <= 0) {
        float acc[64] = {};
        store_weight_partial(p, acc, 0);
        return;
    }
    constexpr int NS = B1B_GATE_SLOTS;
    constexpr int NS_MASK = NS - 1;
    constexpr int NS_SHIFT = (NS == 4) ? 2 : 1;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < NS; ++i) mbar_init(bar + i, 1);
        fence_barrier_init();
    }
    pair_sync();

    auto issue_load = [&](int k_idx) {
        if (threadIdx.x != 0) return;
        const int slot = k_idx & NS_MASK;
        const int t_idx = ntiles - 1 - k_idx;
        const int row = (blockIdx.x + t_idx * B1B_UCOUNT) * 64;
        uint8_t* const dst = sm + slot * 32768;
        mbar_arrive_expect_tx(bar + slot, 32768);
        tma_load_2d_h<-1>(dst,         &p.dgmap, bar + slot, 0,  row);
        tma_load_2d_h<-1>(dst + 8192,  &p.dgmap, bar + slot, 64, row);
        tma_load_2d_h<B1B_GATE_DEMOTE_X ? -1 : 0>(dst + 16384, &p.x, bar + slot, 0,  row);
        tma_load_2d_h<B1B_GATE_DEMOTE_X ? -1 : 0>(dst + 24576, &p.x, bar + slot, 64, row);
    };

    const int prefetch = (ntiles < NS) ? ntiles : NS;
    for (int k = 0; k < prefetch; ++k) issue_load(k);

    const int wi = threadIdx.x >> 7;
    float acc[64] = {};
    fence_regs(acc);
    for (int k = 0; k < ntiles; ++k) {
        const int slot = k & NS_MASK;
        const int phase = (k >> NS_SHIFT) & 1;
        mbar_wait(bar + slot, phase);
        const uint32_t base_u = smem_u32(sm + slot * 32768);
        wgmma_fence();
        static_for<4>([&](auto ki) {
            constexpr int kk = decltype(ki)::value;
            mma_ss128(acc,
                      smem_desc(base_u + 16384 + wi * 8192 + kk * 2048, 16, 1024, 1),
                      smem_desc(base_u + kk * 2048, 8192, 1024, 1),
                      k > 0 || kk > 0);
        });
        wgmma_commit();
        if (k > 0) {
            wgmma_wait<1>();
            if (k - 1 + NS < ntiles) {
                pair_sync();
                issue_load(k - 1 + NS);
            }
        }
    }
    wgmma_wait<0>();
    fence_regs(acc);
    store_weight_partial(p, acc, 0);
}

TMN_DEVI void reduce_at_unrolled(const Params& p, int i) {
    constexpr int U = (B1B_UCOUNT % 33 == 0) ? 33 : 11;
    float s = 0.f;
    if (i < PART_W) {
        int c = 0;
        for (; c + U <= B1B_UCOUNT; c += U) {
            float v[U];
#pragma unroll
            for (int k = 0; k < U; ++k) v[k] = __ldg(p.partw + (size_t)(c + k) * PART_W + i);
#pragma unroll
            for (int k = 0; k < U; ++k) s += v[k];
        }
        for (; c < B1B_UCOUNT; ++c) s += __ldg(p.partw + (size_t)c * PART_W + i);
        if (i < 16384) p.dwg[i] = master_value(s);
        else p.dwp[i - 16384] = master_value(s);
    } else if (i < PART_ALL) {
        const int j = i - PART_W;
        int c = 0;
        for (; c + U <= B1B_UCOUNT; c += U) {
            float v[U];
#pragma unroll
            for (int k = 0; k < U; ++k) v[k] = __ldg(p.partln + (size_t)(c + k) * PART_LN + j);
#pragma unroll
            for (int k = 0; k < U; ++k) s += v[k];
        }
        for (; c < B1B_UCOUNT; ++c) s += __ldg(p.partln + (size_t)c * PART_LN + j);
        if (j < 256) p.dgo[j] = s;
        else p.dbo[j - 256] = s;
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void b1_split_bidir_fp8(__grid_constant__ const Params p) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* const bar = reinterpret_cast<uint64_t*>(sm + S_BAR);

    if (threadIdx.x == 0) {
        mbar_init(bar + BRAW + 0, 1);
        mbar_init(bar + BRAW + 1, 1);
        mbar_init(bar + BDY, 1);
        mbar_init(bar + BW, 1);
        fence_barrier_init();
        mbar_arrive_expect_tx(bar + BW, 98304);
        for (int c = 0; c < 2; ++c) {
            for (int k = 0; k < 2; ++k) {
                tma_load_2d(sm + S_WG + k * 16384 + c * 8192, &p.wg, bar + BW, c * 64, k * 64);
            }
        }
        for (int c = 0; c < 2; ++c) {
            for (int k = 0; k < 4; ++k) {
                tma_load_2d(sm + S_WP + k * 16384 + c * 8192, &p.wp, bar + BW, c * 64, k * 64);
            }
        }
        if ((int)blockIdx.x < p.tiles) load_raw(p, sm, bar, 0, blockIdx.x * 64);
    }
    reinterpret_cast<float*>(sm + S_GO)[threadIdx.x] = p.go[threadIdx.x];
    reinterpret_cast<float*>(sm + S_BO)[threadIdx.x] = p.bo[threadIdx.x];
    reinterpret_cast<float*>(sm + S_LN_ACC)[threadIdx.x] = 0.f;
    reinterpret_cast<float*>(sm + S_LN_ACC)[256 + threadIdx.x] = 0.f;
    if (threadIdx.x < 8) reinterpret_cast<float*>(sm + S_F8MAX)[threadIdx.x] = 0.f;
    const RegFragMask fmask = build_frag_mask_reg(p, blockIdx.x);
    pair_sync();
    mbar_wait(bar + BW, 0);

    const int wi = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    const int lane = tid & 31, w = tid >> 5;
    const int mat = lane >> 3, r8 = lane & 7;
    const int ra = w * 16 + (lane >> 2), rb = ra + 8;

    float dwp0[64] = {}, dwp1[64] = {};
    int it = 0, mi = 0;
    for (int tile = blockIdx.x; tile < p.tiles; tile += B1B_UCOUNT, ++it) {
        const int s = it & 1;
        const int row = tile * 64;
        uint8_t* const raw = sm + (s ? S_RAW1 : S_RAW0);
        uint8_t* const opp = sm + (s ? S_RAW0 : S_RAW1);

        load_dy(p, sm, bar, row);
        mbar_wait(bar + BRAW + s, (it >> 1) & 1);

        // 1. Gate GEMM FIRST (overlapped with previous tile's async dt8 TMA store!)
        float acc[32];
        uint32_t gate[16];
        {
            const uint32_t x_u  = smem_u32(raw);
            const uint32_t wg_u = smem_u32(sm + S_WG + wi * 8192);
            fence_regs(acc);
            wgmma_fence();
            static_for<8>([&](auto kk) {
                constexpr int k = decltype(kk)::value;
                mma_recompute(acc,
                              smem_desc(x_u + (k / 4) * 8192 + (k % 4) * 32, 16, 1024, 1),
                              smem_desc(wg_u + (k / 4) * 16384 + (k % 4) * 2048, 8192, 1024, 1),
                              k > 0);
            });
            wgmma_commit();
            wgmma_wait<0>();
            fence_regs(acc);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                gate[j] = pack_bf16(math::sigmoid(math::round_bf16(acc[j * 2])),
                                    math::sigmoid(math::round_bf16(acc[j * 2 + 1])));
            }
        }

        if (it > 0) {
            if (tid == 0) tma_store_wait_read<0>();
            pair_sync();
        }

        // 2. 1-pass vectorized LN_out forward (both WGs): tri -> norm (opp + 0)
        {
            const float* const mus = reinterpret_cast<const float*>(sm + S_STAT + s * 512);
            const float ma = mus[ra], mb = mus[rb], rA = mus[64 + ra], rB = mus[64 + rb];
            const uint32_t tri_u = smem_u32(raw + 16384);
            const uint32_t opp_u = smem_u32(opp);
            const float* const go_p = reinterpret_cast<const float*>(sm + S_GO);
            const float* const bo_p = reinterpret_cast<const float*>(sm + S_BO);
            constexpr int affine_unroll = B1B_AFFINE_UNROLL;
#pragma unroll affine_unroll
            for (int k = wi * 8; k < (wi + 1) * 8; ++k) {
                uint32_t f[4];
                ldsm_x4_t(f, tri_u + swz128(k * 16 + r8 + 8 * (mat >> 1), (w * 16 + 8 * (mat & 1)) * 2));
                const int c = 16 * k + 2 * (lane & 3);
                const float g0x = go_p[c], g0y = go_p[c + 1], b0x = bo_p[c], b0y = bo_p[c + 1];
                const float g1x = go_p[c + 8], g1y = go_p[c + 9], b1x = bo_p[c + 8], b1y = bo_p[c + 9];
                f[0] = pack_bf16(math::ln_affine(bf16lo(f[0]), ma, rA, g0x, b0x), math::ln_affine(bf16hi(f[0]), ma, rA, g0y, b0y));
                f[1] = pack_bf16(math::ln_affine(bf16lo(f[1]), mb, rB, g0x, b0x), math::ln_affine(bf16hi(f[1]), mb, rB, g0y, b0y));
                f[2] = pack_bf16(math::ln_affine(bf16lo(f[2]), ma, rA, g1x, b1x), math::ln_affine(bf16hi(f[2]), ma, rA, g1y, b1y));
                f[3] = pack_bf16(math::ln_affine(bf16lo(f[3]), mb, rB, g1x, b1x), math::ln_affine(bf16hi(f[3]), mb, rB, g1y, b1y));
                stsm_x4(opp_u + (k / 4) * 8192 + swz128(w * 16 + r8 + 8 * (mat & 1), (2 * (k % 4) + (mat >> 1)) * 16),
                        f[0], f[1], f[2], f[3]);
            }
        }
        fence_proxy_async();
        pair_sync();

        // 3. Projection GEMM: proj = norm @ Wp^T
        {
            const uint32_t norm_u = smem_u32(opp);
            const uint32_t wp_u   = smem_u32(sm + S_WP + wi * 8192);
            fence_regs(acc);
            wgmma_fence();
            static_for<16>([&](auto kk) {
                constexpr int k = decltype(kk)::value;
                mma_recompute(acc,
                              smem_desc(norm_u + (k / 4) * 8192 + (k % 4) * 32, 16, 1024, 1),
                              smem_desc(wp_u + (k / 4) * 16384 + (k % 4) * 2048, 8192, 1024, 1),
                              k > 0);
            });
            wgmma_commit();
            wgmma_wait<0>();
            fence_regs(acc);
        }

        // 4. Gate epilogue: dy * ds -> dP (opp + 32768) & dGate (S_DY)
        mbar_wait(bar + BDY, it & 1);
        {
            const uint32_t mbits  = fmask.cached ? (mi == 0 ? fmask.bits[0] : (mi == 1 ? fmask.bits[1] : fmask.bits[2])) : 0u;
            const uint32_t mscale = fmask.scale;
#if B1B_BATCHED
            const bf* const ds_rows = p.ds + ((size_t)(row / (B1B_L * B1B_L)) * B1B_L + (row % B1B_L)) * 128;
#else
            const bf* const ds_rows = fmask.cached ? nullptr : (p.ds + (row % B1B_L) * 128);
#endif
            const uint32_t dy_u = smem_u32(sm + S_DY + wi * 8192);
            const uint32_t dp_u = smem_u32(opp + 32768 + wi * 8192);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t dy[4], dg[4], dp[4];
                const uint32_t off = swz128(w * 16 + r8 + 8 * (mat & 1), (2 * q + (mat >> 1)) * 16);
                ldsm_x4(dy, dy_u + off);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t ds;
                    if (fmask.cached) {
                        const int bit = q * 8 + j * 2;
                        ds = (((mbits >> bit) & 1) ? mscale : 0u) |
                             ((((mbits >> (bit + 1)) & 1) ? mscale : 0u) << 16);
                    } else {
                        const int r = w * 16 + (lane >> 2) + 8 * (j & 1);
                        const int c = wi * 64 + q * 16 + 2 * (lane & 3) + 8 * (j >> 1);
                        ds = *reinterpret_cast<const uint32_t*>(ds_rows + r * 128 + c);
                    }
                    const float a = bf16lo(dy[j]) * bf16lo(ds);
                    const float b = bf16hi(dy[j]) * bf16hi(ds);
                    const float ga = bf16lo(gate[q * 4 + j]), gb = bf16hi(gate[q * 4 + j]);
                    dp[j] = pack_bf16(a * ga, b * gb);
                    dg[j] = pack_bf16(((a * math::round_bf16(acc[q * 8 + j * 2])) * ga) * (1.f - ga),
                                      ((b * math::round_bf16(acc[q * 8 + j * 2 + 1])) * gb) * (1.f - gb));
                }
                stsm_x4(dy_u + off, dg[0], dg[1], dg[2], dg[3]);
                stsm_x4(dp_u + off, dp[0], dp[1], dp[2], dp[3]);
            }
        }
        fence_proxy_async();
        pair_sync();

        if (threadIdx.x == 0) {
            stmap_2d(&p.dgmap, sm + S_DY,        0,  row);
            stmap_2d(&p.dgmap, sm + S_DY + 8192, 64, row);
            tma_store_commit();
        }

        // 5. Paired dwp0 + dwp1 WGMMA
        {
            const uint32_t dp_u   = smem_u32(opp + 32768);
            const uint32_t norm_u = smem_u32(opp + wi * 16384);
            fence_regs(dwp0);
            fence_regs(dwp1);
            wgmma_fence();
            static_for<4>([&](auto ki) {
                constexpr int k = decltype(ki)::value;
                const uint64_t bd = smem_desc(norm_u + k * 2048, 8192, 1024, 1);
                mma_ss128(dwp0, smem_desc(dp_u + k * 2048,        16, 1024, 1), bd, it > 0 || k > 0);
                mma_ss128(dwp1, smem_desc(dp_u + 8192 + k * 2048, 16, 1024, 1), bd, it > 0 || k > 0);
            });
            wgmma_commit();
            wgmma_wait<0>();
            fence_regs(dwp0);
            fence_regs(dwp1);
        }

        // 6. Paired dn0 + dn1 WGMMA + Register-Resident LN_out backward + Direct 64B-Swizzled FP8 dt8 TMA store!
        {
            const uint32_t dp_u  = smem_u32(opp + 32768);
            const uint32_t tri_u = smem_u32(raw + 16384);
            const float* const gam = reinterpret_cast<const float*>(sm + S_GO);
            float pair_acc[2][32] = {};
            fence_regs(pair_acc[0]);
            fence_regs(pair_acc[1]);
            wgmma_fence();
            static_for<8>([&](auto ki) {
                constexpr int k = decltype(ki)::value;
                static_for<2>([&](auto ni) {
                    constexpr int nl = decltype(ni)::value;
                    const int n = wi * 2 + nl;
                    const uint32_t wp_u = smem_u32(sm + S_WP + n * 16384);
                    mma_dgrad(pair_acc[nl],
                              smem_desc(dp_u + (k / 4) * 8192 + (k % 4) * 32, 16, 1024, 1),
                              smem_desc(wp_u + (k / 4) * 8192 + (k % 4) * 32, 16, 1024, 1),
                              k > 0);
                });
            });
            wgmma_commit();
            wgmma_wait<0>();
            fence_regs(pair_acc[0]);
            fence_regs(pair_acc[1]);

            if (threadIdx.x == 0) tma_store_wait_read<0>();
            pair_sync();

            if (tile + B1B_UCOUNT < p.tiles) {
                load_raw(p, sm, bar, 1 - s, (tile + B1B_UCOUNT) * 64);
            }

            const float* const mus = reinterpret_cast<const float*>(sm + S_STAT + s * 512);
            const float mu0 = mus[ra], mu1 = mus[rb], rs0 = mus[64 + ra], rs1 = mus[64 + rb];
            const float nms0 = -mu0 * rs0, nms1 = -mu1 * rs1;
            float s1a = 0.f, s1b = 0.f, s2a = 0.f, s2b = 0.f;
            uint32_t dnreg[2][4][4];

            static_for<2>([&](auto ni) {
                constexpr int nl = decltype(ni)::value;
                const int n = wi * 2 + nl;
                auto& pa = pair_acc[nl];
                static_for<4>([&](auto qi) {
                    constexpr int q = decltype(qi)::value;
                    uint32_t fx[4];
                    ldsm_x4_t(fx, tri_u + swz128(n * 64 + q * 16 + r8 + 8 * (mat >> 1), (w * 16 + 8 * (mat & 1)) * 2));
                    static_for<2>([&](auto pi) {
                        constexpr int pair = decltype(pi)::value;
                        constexpr int j = pair * 2;
                        const uint32_t d0 = pack_bf16(pa[q * 8 + j * 2],     pa[q * 8 + j * 2 + 1]);
                        const uint32_t d1 = pack_bf16(pa[q * 8 + j * 2 + 2], pa[q * 8 + j * 2 + 3]);
                        dnreg[nl][q][j]     = d0;
                        dnreg[nl][q][j + 1] = d1;
                        const int c = n * 64 + q * 16 + 2 * (lane & 3) + 8 * pair;
                        const float gx = gam[c], gy = gam[c + 1];
                        const float xaa = __fmaf_rn(bf16lo(fx[j]),     rs0, nms0);
                        const float xab = __fmaf_rn(bf16hi(fx[j]),     rs0, nms0);
                        const float xba = __fmaf_rn(bf16lo(fx[j + 1]), rs1, nms1);
                        const float xbb = __fmaf_rn(bf16hi(fx[j + 1]), rs1, nms1);
                        const float haa = bf16lo(d0) * gx, hab = bf16hi(d0) * gy;
                        const float hba = bf16lo(d1) * gx, hbb = bf16hi(d1) * gy;
                        s1a += haa * xaa + hab * xab;
                        s2a += haa + hab;
                        s1b += hba * xba + hbb * xbb;
                        s2b += hba + hbb;
                    });
                });
            });

            float* const ln_stat = reinterpret_cast<float*>(sm + S_LN_STAT);
            s1a = quad_sum(s1a) * (1.f / 256.f);
            s1b = quad_sum(s1b) * (1.f / 256.f);
            s2a = quad_sum(s2a) * (1.f / 256.f);
            s2b = quad_sum(s2b) * (1.f / 256.f);
            if ((lane & 3) == 0) {
                ln_stat[wi * 128 + ra * 2]     = s1a;
                ln_stat[wi * 128 + ra * 2 + 1] = s2a;
                ln_stat[wi * 128 + rb * 2]     = s1b;
                ln_stat[wi * 128 + rb * 2 + 1] = s2b;
            }
            pair_sync();

            const float c1a = ln_stat[ra * 2] + ln_stat[128 + ra * 2];
            const float c2a = ln_stat[ra * 2 + 1] + ln_stat[128 + ra * 2 + 1];
            const float c1b = ln_stat[rb * 2] + ln_stat[128 + rb * 2];
            const float c2b = ln_stat[rb * 2 + 1] + ln_stat[128 + rb * 2 + 1];

            // Pass 2: compute dTri -> quantize to 64B-swizzled e4m3 in-place into tri_u + wi*16384 (8 KB/WG!)
            float tile_max = 0.f;
            const int cq = lane & 3;
            const uint32_t s_dt_u = tri_u + (uint32_t)wi * 16384u;

            static_for<2>([&](auto ni) {
                constexpr int nl = decltype(ni)::value;
                const int n = wi * 2 + nl;
                static_for<4>([&](auto qi) {
                    constexpr int q = decltype(qi)::value;
                    uint32_t fx[4];
                    ldsm_x4_t(fx, tri_u + swz128(n * 64 + q * 16 + r8 + 8 * (mat >> 1), (w * 16 + 8 * (mat & 1)) * 2));
                    sync_group();
                    uint32_t px[2];
                    const float inv_s = __ldg(p.inv_scale + wi);
                    static_for<2>([&](auto pi) {
                        constexpr int pair = decltype(pi)::value;
                        constexpr int j = pair * 2;
                        const uint32_t d0 = dnreg[nl][q][j], d1 = dnreg[nl][q][j + 1];
                        const int c = n * 64 + q * 16 + 2 * cq + 8 * pair;
                        const float gx = gam[c], gy = gam[c + 1];
                        const float xaa = __fmaf_rn(bf16lo(fx[j]),     rs0, nms0);
                        const float xab = __fmaf_rn(bf16hi(fx[j]),     rs0, nms0);
                        const float xba = __fmaf_rn(bf16lo(fx[j + 1]), rs1, nms1);
                        const float xbb = __fmaf_rn(bf16hi(fx[j + 1]), rs1, nms1);
                        const float daa = bf16lo(d0), dab = bf16hi(d0);
                        const float dba = bf16lo(d1), dbb = bf16hi(d1);

                        const float v_aa = rs0 * ((daa * gx - c2a) - xaa * c1a);
                        const float v_ab = rs0 * ((dab * gy - c2a) - xab * c1a);
                        const float v_ba = rs1 * ((dba * gx - c2b) - xba * c1b);
                        const float v_bb = rs1 * ((dbb * gy - c2b) - xbb * c1b);
                        tile_max = fmaxf(tile_max, fmaxf(fmaxf(fabsf(v_aa), fabsf(v_ab)), fmaxf(fabsf(v_ba), fabsf(v_bb))));

                        unsigned short u0, u1;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(u0) : "f"(v_ab * inv_s), "f"(v_aa * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(u1) : "f"(v_bb * inv_s), "f"(v_ba * inv_s));
                        px[pair] = (uint32_t)u0 | ((uint32_t)u1 << 16);
                        param_store(sm, s, w * 8 + (lane >> 2), c, daa * xaa + dba * xba, dab * xab + dbb * xbb);
                    });
                    const bool odd = (lane & 4) != 0;
                    const uint32_t snd = __byte_perm(px[0], px[1], odd ? 0x6420u : 0x7531u);
                    const uint32_t own = __byte_perm(px[0], px[1], odd ? 0x7531u : 0x6420u);
                    const uint32_t rcv = __shfl_xor_sync(0xffffffffu, snd, 4);
                    const uint32_t f0 = __byte_perm(own, rcv, odd ? 0x1504u : 0x5140u);
                    const uint32_t f1 = __byte_perm(own, rcv, odd ? 0x3726u : 0x7362u);
                    const int c0 = nl * 64 + q * 16 + 2 * cq + (odd ? 1 : 0);
                    const int c1 = c0 + 8;
                    const int tpl15 = (2 * (lane >> 3)) & 15;
                    const uint32_t r0 = s_dt_u + (uint32_t)(c0 * 64 + ((w ^ ((c0 >> 1) & 3)) << 4) + tpl15);
                    const uint32_t r1 = s_dt_u + (uint32_t)(c1 * 64 + ((w ^ ((c1 >> 1) & 3)) << 4) + tpl15);
                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(r0),     "h"((unsigned short)(f0 & 0xffffu)) : "memory");
                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(r0 + 8), "h"((unsigned short)(f0 >> 16))     : "memory");
                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(r1),     "h"((unsigned short)(f1 & 0xffffu)) : "memory");
                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(r1 + 8), "h"((unsigned short)(f1 >> 16))     : "memory");
                });
            });
            fence_proxy_async();
            {
                const float wm = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(tile_max)));
                if (lane == 0) {
                    float* const sm_m = reinterpret_cast<float*>(sm + S_F8MAX) + (wi * 4 + w);
                    *sm_m = fmaxf(*sm_m, wm);
                }
            }
            sync_group();

            // Async per-WG 8 KB 64B-swizzled dt8 TMA store (evict_first) overlapped with param_reduce AND next tile Gate GEMM!
            if (tid == 0) {
                uint8_t* const s_dt = raw + 16384 + wi * 16384;
                stmap_2d_evict(&p.dt8, s_dt, row, wi * 128);
                tma_store_commit();
            }

            float* const red = reinterpret_cast<float*>(sm + S_LN_ACC);
            const int ch = threadIdx.x;
            red[ch] += param_reduce(sm, s, ch);
            sync_group();
            static_for<2>([&](auto ni) {
                constexpr int nl = decltype(ni)::value;
                const int n = wi * 2 + nl;
                static_for<4>([&](auto qi) {
                    constexpr int q = decltype(qi)::value;
                    static_for<2>([&](auto pi) {
                        constexpr int pair = decltype(pi)::value;
                        constexpr int j = pair * 2;
                        const int col = n * 64 + q * 16 + 2 * (lane & 3) + 8 * pair;
                        const uint32_t d0 = dnreg[nl][q][j], d1 = dnreg[nl][q][j + 1];
                        param_store(sm, s, w * 8 + (lane >> 2), col,
                                    bf16lo(d0) + bf16lo(d1), bf16hi(d0) + bf16hi(d1));
                    });
                });
            });
            sync_group();
            red[256 + ch] += param_reduce(sm, s, ch);
            pair_sync();
        }
        if (++mi == fmask.period) mi = 0;
    }

    if (p.amax != nullptr && lane == 0) {
        const float wm = reinterpret_cast<float*>(sm + S_F8MAX)[wi * 4 + w];
        const uint32_t mx = __float_as_uint(wm);
        if (mx > 0u) atomicMax(reinterpret_cast<unsigned int*>(p.amax + wi), mx);
    }

    float* const ln_acc = reinterpret_cast<float*>(sm + S_LN_ACC);
    p.partln[(size_t)blockIdx.x * PART_LN + threadIdx.x]       = ln_acc[threadIdx.x];
    p.partln[(size_t)blockIdx.x * PART_LN + 256 + threadIdx.x] = ln_acc[256 + threadIdx.x];

    if (tid == 0) tma_store_wait_all();
    __threadfence();
    pair_sync();

    gate_phase_lifo(p, sm, bar, it);

    store_weight_partial(p, dwp0, 1);
    store_weight_partial(p, dwp1, 2);

    __threadfence();
    pair_sync();
    if (threadIdx.x == 0) {
        atomicAdd(p.counts, 1u);
        while (atomicAdd(p.counts, 0u) != (unsigned int)B1B_UCOUNT) __nanosleep(32);
    }
    pair_sync();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < PART_ALL; i += B1B_UCOUNT * 256) {
        reduce_at_unrolled(p, i);
    }
    __threadfence();
    pair_sync();
    if (threadIdx.x == 0 && atomicAdd(p.counts + 1, 1u) == (unsigned int)(B1B_UCOUNT - 1)) {
        atomicExch(p.counts, 0u);
        atomicExch(p.counts + 1, 0u);
    }
}

extern "C" __global__ __launch_bounds__(256) void b1_reduce_bidir_fp8(__grid_constant__ const Params p, int count) {
    asm volatile("griddepcontrol.wait;");
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < PART_ALL) reduce_at_unrolled(p, i);
}

struct ScaleUpdateParams {
    float* amax;          // [6] unscaled max |v| for (lo, li, ro, ri, dto, dti)
    float* scale;         // [6, 4] fp32 (stride 4 floats = 16B aligned per scale for cuBLASLt!)
    float* inv_scale;     // [6] fp32
    unsigned int* sat;    // [1] saturation counter (nullable)
    float headroom;       // e.g. 1.25f, 1.5f, 2.0f
    int count;            // number of scales (6)
};

extern "C" __global__ void update_bidir_fp8_scales(__grid_constant__ const ScaleUpdateParams p) {
    const int i = threadIdx.x;
    if (i >= p.count) return;
    const float a = p.amax[i];
    p.amax[i] = 0.f;
    if (a > 0.f) {
        const float old_inv = p.inv_scale[i];
        if (p.sat != nullptr && (a * old_inv) > 448.f) {
            atomicAdd(p.sat, 1u);
        }
        // Exact FP32 scale (avoids pow2's up-to-2x dynamic range waste; natively supported by cuBLASLt!).
        const float s = fmaxf((a * p.headroom) / 448.f, 9.313225746154785e-10f);
        p.scale[i * 4] = s;
        p.inv_scale[i] = 1.f / s;
    }
}
