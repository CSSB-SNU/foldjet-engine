// Neighbour-list attention (atom transformer over K = 32 nearest neighbours), fused forward, one warp per atom. Shapes are fixed to the
// RefineNet / NbrBlock block: 8 heads x 32 channels (256), pair features 64, 16 pair-value channels per head (128).
//
//   logits[j, h] = q[h] . k[nbr_j, h] * scale + Wb[h] . pair[j]        a = softmax over the valid j
//   o[h, :]      = sum_j a[j, h] v[nbr_j, h, :]
//   op[h, c]     = sum_j a[j, h] (Wv pair[j])[h*16 + c]  =  sum_dp (sum_j a[j, h] pair[j, dp]) Wv[h*16 + c, dp]
//
// The last line is reordered: the weighted pair features t[h, dp] come first (8 x 64 per atom), then one small product with Wv, instead of
// forming the 32 x 128 pair values of every atom. All sums are fp32 (the pair features and weights are not rounded to bf16 first).
// Layout per warp (lane = l):
//   q.k      lane l owns columns 8l .. 8l+7 (head l/4); each neighbour row is one coalesced 512 B read; 4 lanes reduce a head
//   pair.Wb  lane j owns neighbour j: its 64 pair features against the 8 head vectors in shared memory
//   softmax  per head across the 32 lanes (shuffles)
//   a.v      same column ownership as q.k;  t = a.pair  lane l owns pair features 2l, 2l+1 of all heads;  op  lane l owns outputs l + 32 m
// An atom without a valid neighbour gets zeros.
#include <ATen/ATen.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace {
constexpr int K = 32, H = 8, HD = 256, DP = 64, PV = 128, WARPS = 8, THREADS = WARPS * 32;
constexpr int WV_STRIDE = 68, T_STRIDE = 68;  // floats per row in shared memory (16 B aligned, bank-conflict free for the access patterns below)

__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ unsigned pack2(float a, float b) {
    __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&r);
}

__device__ __forceinline__ void mma_bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename PT> __device__ __forceinline__ void load_pair8(const PT* p, float* f);
template <> __device__ __forceinline__ void load_pair8<float>(const float* p, float* f) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
template <> __device__ __forceinline__ void load_pair8<__nv_bfloat16>(const __nv_bfloat16* p, float* f) {
    unpack8(*reinterpret_cast<const uint4*>(p), f);
}
template <typename PT> __device__ __forceinline__ void load_pair2(const PT* p, float& x, float& y);
template <> __device__ __forceinline__ void load_pair2<float>(const float* p, float& x, float& y) {
    const float2 a = *reinterpret_cast<const float2*>(p);
    x = a.x; y = a.y;
}
template <> __device__ __forceinline__ void load_pair2<__nv_bfloat16>(const __nv_bfloat16* p, float& x, float& y) {
    const unsigned w = *reinterpret_cast<const unsigned*>(p);
    x = __uint_as_float(w << 16); y = __uint_as_float(w & 0xffff0000u);
}

template <typename WT> __device__ __forceinline__ float to_f(WT v);
template <> __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename PT, typename WT>
__global__ void __launch_bounds__(THREADS) nbr_attn_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const int64_t* __restrict__ nbr, const uint8_t* __restrict__ valid, const PT* __restrict__ pair,
        const WT* __restrict__ wb, const WT* __restrict__ wv, __nv_bfloat16* __restrict__ o, __nv_bfloat16* __restrict__ op,
        int64_t atoms, float scale) {
    extern __shared__ __align__(16) float smem[];
    float* wb_s = smem;                         // [H][DP]
    float* wv_s = wb_s + H * DP;                // [PV][WV_STRIDE]
    float* warp_s = wv_s + PV * WV_STRIDE;      // per warp: logit [K][H], a [K][H], t [H][T_STRIDE]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < H * DP; i += THREADS) wb_s[i] = to_f<WT>(wb[i]);
    for (int i = threadIdx.x; i < PV * DP; i += THREADS) wv_s[(i / DP) * WV_STRIDE + (i % DP)] = to_f<WT>(wv[i]);
    __syncthreads();
    float* logit_s = warp_s + warp * (2 * K * H + H * T_STRIDE);
    float* a_s = logit_s + K * H;
    float* t_s = a_s + K * H;
    const unsigned full = 0xffffffffu;
    // B fragments of Wb^T (k = pair feature, n = head) as hi + lo bf16 parts, constant for the whole kernel
    unsigned wbh[DP / 16][2], wbl[DP / 16][2];
    if constexpr (std::is_same<PT, __nv_bfloat16>::value) {
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int ks = 0; ks < DP / 16; ++ks) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c0 = ks * 16 + half * 8 + 2 * t4;
                const float w0 = to_f<WT>(wb[g * DP + c0]), w1 = to_f<WT>(wb[g * DP + c0 + 1]);
                const __nv_bfloat16 h0 = __float2bfloat16_rn(w0), h1 = __float2bfloat16_rn(w1);
                const __nv_bfloat162 hi = __halves2bfloat162(h0, h1);
                const __nv_bfloat162 lo = __floats2bfloat162_rn(w0 - __bfloat162float(h0), w1 - __bfloat162float(h1));
                wbh[ks][half] = *reinterpret_cast<const unsigned*>(&hi);
                wbl[ks][half] = *reinterpret_cast<const unsigned*>(&lo);
            }
        }
    }


    for (int64_t group = blockIdx.x; group * WARPS < atoms; group += gridDim.x) {
        const int64_t atom = group * WARPS + warp;
        if (atom >= atoms) continue;
        const int hq = lane >> 2;  // head of this lane's columns
        const int nl = static_cast<int>(nbr[atom * K + lane]);
        const bool vl = valid[atom * K + lane] != 0;

        // ---- q . k
        float qf[8];
        unpack8(*reinterpret_cast<const uint4*>(q + atom * HD + 8 * lane), qf);
#pragma unroll 8
        for (int j = 0; j < K; ++j) {
            const int nj = __shfl_sync(full, nl, j);
            float kf[8];
            unpack8(__ldg(reinterpret_cast<const uint4*>(k + static_cast<int64_t>(nj) * HD + 8 * lane)), kf);
            float part = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) part = fmaf(qf[i], kf[i], part);
            part += __shfl_xor_sync(full, part, 1);
            part += __shfl_xor_sync(full, part, 2);
            if ((lane & 3) == 0) logit_s[j * H + hq] = part * scale;
        }
        __syncwarp();

        if constexpr (std::is_same<PT, __nv_bfloat16>::value) {
            // ---- pair bias + softmax on tensor cores: C[j, h] = logit[j, h] + sum_dp pair[j, dp] Wb[h, dp]  (m16n8k16: 2 tiles of 16 neighbours,
            // 4 steps of 16 pair features, 8 heads). The pair features are exact in bf16; Wb is split into hi + lo bf16 parts (fp32 accuracy).
            const int g = lane >> 2, t4 = lane & 3;
            float cc[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int j0 = mt * 16 + g, j1 = j0 + 8;
                cc[mt][0] = logit_s[j0 * H + 2 * t4];     cc[mt][1] = logit_s[j0 * H + 2 * t4 + 1];
                cc[mt][2] = logit_s[j1 * H + 2 * t4];     cc[mt][3] = logit_s[j1 * H + 2 * t4 + 1];
            }
#pragma unroll
            for (int ks = 0; ks < DP / 16; ++ks) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const unsigned* r0 = reinterpret_cast<const unsigned*>(pair + (atom * K + mt * 16 + g) * DP + ks * 16 + 2 * t4);
                    const unsigned* r1 = reinterpret_cast<const unsigned*>(pair + (atom * K + mt * 16 + g + 8) * DP + ks * 16 + 2 * t4);
                    unsigned a[4] = {__ldg(r0), __ldg(r1), __ldg(r0 + 4), __ldg(r1 + 4)};
                    mma_bf16(cc[mt], a, wbh[ks][0], wbh[ks][1]);
                    mma_bf16(cc[mt], a, wbl[ks][0], wbl[ks][1]);
                }
            }
            // rows held by this lane: g, g + 8, 16 + g, 24 + g (tile 0 / 1)
            const int rowj[4] = {g, g + 8, 16 + g, 24 + g};
            bool vr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) vr[i] = __shfl_sync(full, vl, rowj[i]);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float x[4] = {cc[0][hh], cc[0][2 + hh], cc[1][hh], cc[1][2 + hh]};
                float m = -INFINITY;
#pragma unroll
                for (int i = 0; i < 4; ++i) m = fmaxf(m, vr[i] ? x[i] : -INFINITY);
#pragma unroll
                for (int off = 4; off < 32; off <<= 1) m = fmaxf(m, __shfl_xor_sync(full, m, off));
                float e[4], s = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) { e[i] = (vr[i] && m > -INFINITY) ? __expf(x[i] - m) : 0.f; s += e[i]; }
#pragma unroll
                for (int off = 4; off < 32; off <<= 1) s += __shfl_xor_sync(full, s, off);
                const float inv = s > 0.f ? 1.f / s : 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) a_s[rowj[i] * H + 2 * t4 + hh] = e[i] * inv;
            }
        } else {
        // ---- pair bias for neighbour j = lane
        float lg[H];
#pragma unroll
        for (int h = 0; h < H; ++h) lg[h] = logit_s[lane * H + h];
        const PT* prow = pair + (atom * K + lane) * DP;
#pragma unroll
        for (int c = 0; c < DP / 8; ++c) {
            float pf[8];
            load_pair8<PT>(prow + 8 * c, pf);
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const float4 w0 = *reinterpret_cast<const float4*>(wb_s + h * DP + 8 * c);
                const float4 w1 = *reinterpret_cast<const float4*>(wb_s + h * DP + 8 * c + 4);
                lg[h] = fmaf(pf[0], w0.x, lg[h]); lg[h] = fmaf(pf[1], w0.y, lg[h]); lg[h] = fmaf(pf[2], w0.z, lg[h]); lg[h] = fmaf(pf[3], w0.w, lg[h]);
                lg[h] = fmaf(pf[4], w1.x, lg[h]); lg[h] = fmaf(pf[5], w1.y, lg[h]); lg[h] = fmaf(pf[6], w1.z, lg[h]); lg[h] = fmaf(pf[7], w1.w, lg[h]);
            }
        }

        // ---- softmax over the valid neighbours, per head
        float ah[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float m = vl ? lg[h] : -INFINITY;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(full, m, off));
            const float e = (vl && m > -INFINITY) ? __expf(lg[h] - m) : 0.f;
            float s = e;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(full, s, off);
            ah[h] = s > 0.f ? e / s : 0.f;
        }
        *reinterpret_cast<float4*>(a_s + lane * H) = make_float4(ah[0], ah[1], ah[2], ah[3]);
        *reinterpret_cast<float4*>(a_s + lane * H + 4) = make_float4(ah[4], ah[5], ah[6], ah[7]);
        }
        __syncwarp();

        // ---- o = a . v  (columns 8 lane .. 8 lane + 7)
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll 8
        for (int j = 0; j < K; ++j) {
            const int nj = __shfl_sync(full, nl, j);
            float vf[8];
            unpack8(__ldg(reinterpret_cast<const uint4*>(v + static_cast<int64_t>(nj) * HD + 8 * lane)), vf);
            const float aj = a_s[j * H + hq];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(aj, vf[i], acc[i]);
        }
        uint4 ov;
        ov.x = pack2(acc[0], acc[1]); ov.y = pack2(acc[2], acc[3]); ov.z = pack2(acc[4], acc[5]); ov.w = pack2(acc[6], acc[7]);
        *reinterpret_cast<uint4*>(o + atom * HD + 8 * lane) = ov;

        // ---- t[h][dp] = sum_j a[j][h] pair[j][dp]   (dp = 2 lane, 2 lane + 1)
        float t0[H], t1[H];
#pragma unroll
        for (int h = 0; h < H; ++h) { t0[h] = 0.f; t1[h] = 0.f; }
        const PT* pbase = pair + atom * K * DP + 2 * lane;
#pragma unroll 8
        for (int j = 0; j < K; ++j) {
            float p0, p1;
            load_pair2<PT>(pbase + j * DP, p0, p1);
            const float4 a0 = *reinterpret_cast<const float4*>(a_s + j * H), a1 = *reinterpret_cast<const float4*>(a_s + j * H + 4);
            const float aa[H] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int h = 0; h < H; ++h) { t0[h] = fmaf(aa[h], p0, t0[h]); t1[h] = fmaf(aa[h], p1, t1[h]); }
        }
#pragma unroll
        for (int h = 0; h < H; ++h) *reinterpret_cast<float2*>(t_s + h * T_STRIDE + 2 * lane) = make_float2(t0[h], t1[h]);
        __syncwarp();

        // ---- op[r] = sum_dp t[r / 16][dp] Wv[r][dp], r = lane + 32 m
        float out[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d4 = 0; d4 < DP / 4; ++d4) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + 32 * m;
                const float4 tv = *reinterpret_cast<const float4*>(t_s + (r >> 4) * T_STRIDE + 4 * d4);
                const float4 wr = *reinterpret_cast<const float4*>(wv_s + r * WV_STRIDE + 4 * d4);
                out[m] = fmaf(tv.x, wr.x, out[m]); out[m] = fmaf(tv.y, wr.y, out[m]); out[m] = fmaf(tv.z, wr.z, out[m]); out[m] = fmaf(tv.w, wr.w, out[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) op[atom * PV + lane + 32 * m] = __float2bfloat16_rn(out[m]);
        __syncwarp();
    }
}

constexpr int AS = 40;  // bf16 per head row of the hi / lo softmax-weight planes (conflict-free A-fragment reads and scatter writes)
constexpr int TS_HEAD = 66, TS_ATOM = 536;  // bf16 strides of the exchanged t planes (hi, lo): [atom][head][dp]; conflict-free fragment reads + epilogue writes
constexpr int WARP_FLOATS_BF = K * H + H * AS;  // a [K][H] fp32, a_hi + a_lo planes [H][AS] bf16 each
constexpr size_t SMEM_BF = sizeof(float) * WARPS * WARP_FLOATS_BF + 2 * sizeof(__nv_bfloat16) * WARPS * TS_ATOM;

__device__ __forceinline__ unsigned prmt(unsigned x, unsigned y, unsigned sel) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(sel));
    return r;
}

// bf16-pair kernel. q.k, the pair bias and t = a.pair run on tensor cores (mma m16n8k16, fp32 accumulate). The contraction index of every mma is
// permuted so that each fragment register is a plain global load of contiguous bytes (no shared-memory staging of k or pair).
template <typename WT>
__global__ void __launch_bounds__(THREADS, 2) nbr_attn_bf16pair_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const int64_t* __restrict__ nbr, const uint8_t* __restrict__ valid, const __nv_bfloat16* __restrict__ pair,
        const WT* __restrict__ wb, const WT* __restrict__ wv, __nv_bfloat16* __restrict__ o, __nv_bfloat16* __restrict__ op,
        int64_t atoms, float scale) {
    extern __shared__ __align__(16) float smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* a_s = smem + warp * WARP_FLOATS_BF;  // [K][H]
    __nv_bfloat16* ahi_s = reinterpret_cast<__nv_bfloat16*>(a_s + K * H);  // [H][AS]
    __nv_bfloat16* alo_s = ahi_s + H * AS;
    __nv_bfloat16* ts_hi = reinterpret_cast<__nv_bfloat16*>(smem + WARPS * WARP_FLOATS_BF);  // [atom of the group][head][dp]
    __nv_bfloat16* ts_lo = ts_hi + WARPS * TS_ATOM;
    const unsigned full = 0xffffffffu;
    const int g = lane >> 2, t4 = lane & 3;
    const int hq = lane >> 2;

    // Wb as B fragments (k = pair feature, n = head), feature of slot (2 t4 + i) / (8 + 2 t4 + i) in step s of block p: 32 p + 8 t4 + 4 s + {0, 1} / {2, 3}
    unsigned wbh[2][2][2], wbl[2][2][2];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int c0 = 32 * p + 8 * t4 + 4 * s + 2 * bi;
                const float w0 = to_f<WT>(wb[g * DP + c0]), w1 = to_f<WT>(wb[g * DP + c0 + 1]);
                const __nv_bfloat16 h0 = __float2bfloat16_rn(w0), h1 = __float2bfloat16_rn(w1);
                const __nv_bfloat162 hi = __halves2bfloat162(h0, h1);
                const __nv_bfloat162 lo = __floats2bfloat162_rn(w0 - __bfloat162float(h0), w1 - __bfloat162float(h1));
                wbh[p][s][bi] = *reinterpret_cast<const unsigned*>(&hi);
                wbl[p][s][bi] = *reinterpret_cast<const unsigned*>(&lo);
            }

    // Wv rows of head `warp` as A fragments (m = c, k = dp), hi + lo bf16: op stage, one head per warp, the 8 atoms of a group are the 8 columns
    unsigned wvh[4][4], wvl[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            const int row = 16 * warp + g + 8 * (ai & 1), col = 16 * ks + 2 * t4 + 8 * (ai >> 1);
            const float w0 = to_f<WT>(wv[row * DP + col]), w1 = to_f<WT>(wv[row * DP + col + 1]);
            const __nv_bfloat16 h0 = __float2bfloat16_rn(w0), h1 = __float2bfloat16_rn(w1);
            const __nv_bfloat162 hi = __halves2bfloat162(h0, h1);
            const __nv_bfloat162 lo = __floats2bfloat162_rn(w0 - __bfloat162float(h0), w1 - __bfloat162float(h1));
            wvh[ks][ai] = *reinterpret_cast<const unsigned*>(&hi);
            wvl[ks][ai] = *reinterpret_cast<const unsigned*>(&lo);
        }

    for (int64_t group = blockIdx.x; group * WARPS < atoms; group += gridDim.x) {
        const int64_t atom_r = group * WARPS + warp;
        const bool active = atom_r < atoms;
        const int64_t atom = active ? atom_r : atoms - 1;  // idle warps of the last group compute a duplicate (their stores are skipped) and still reach the barriers
        const int64_t abase = atom * K;
        int64_t nr[4];
        bool vr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            nr[i] = nbr[abase + g + 8 * i];
            vr[i] = valid[abase + g + 8 * i] != 0;
        }

        // ---- C[j, h] = q_h . k_j on tensor cores: rows j = g + 8 i, k-slots hold 4 contiguous channels per lane, B = q_h placed in column h only
        const uint4 qr = __ldg(reinterpret_cast<const uint4*>(q + atom * HD + 32 * g + 8 * t4));
        float cc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) cc[mt][i] = 0.f;
            #pragma unroll
            for (int uc = 0; uc < 2; ++uc) {
            uint4 kA[4], kB[4];
#pragma unroll
            for (int ui = 0; ui < 4; ++ui) {
                const int u = uc * 4 + ui;
                kA[ui] = __ldg(reinterpret_cast<const uint4*>(k + nr[2 * mt] * HD + 32 * u + 8 * t4));
                kB[ui] = __ldg(reinterpret_cast<const uint4*>(k + nr[2 * mt + 1] * HD + 32 * u + 8 * t4));
            }
#pragma unroll
            for (int ui = 0; ui < 4; ++ui) {
                const int u = uc * 4 + ui;
                const unsigned msk = (g == u) ? 0xffffffffu : 0u;
                const unsigned a0[4] = {kA[ui].x, kB[ui].x, kA[ui].y, kB[ui].y};
                const unsigned a1[4] = {kA[ui].z, kB[ui].z, kA[ui].w, kB[ui].w};
                mma_bf16(cc[mt], a0, qr.x & msk, qr.y & msk);
                mma_bf16(cc[mt], a1, qr.z & msk, qr.w & msk);
            }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) cc[mt][i] *= scale;
        }

        // ---- + pair . Wb (Wb split hi + lo)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint4 pr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) pr[i] = __ldg(reinterpret_cast<const uint4*>(pair + (abase + g + 8 * i) * DP + 32 * p + 8 * t4));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const unsigned a0[4] = {pr[2 * mt].x, pr[2 * mt + 1].x, pr[2 * mt].y, pr[2 * mt + 1].y};
                const unsigned a1[4] = {pr[2 * mt].z, pr[2 * mt + 1].z, pr[2 * mt].w, pr[2 * mt + 1].w};
                mma_bf16(cc[mt], a0, wbh[p][0][0], wbh[p][0][1]);
                mma_bf16(cc[mt], a0, wbl[p][0][0], wbl[p][0][1]);
                mma_bf16(cc[mt], a1, wbh[p][1][0], wbh[p][1][1]);
                mma_bf16(cc[mt], a1, wbl[p][1][0], wbl[p][1][1]);
            }
        }

        // ---- softmax over the valid neighbours (rows held: g, g + 8, 16 + g, 24 + g; heads 2 t4, 2 t4 + 1)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float x[4] = {cc[0][hh], cc[0][2 + hh], cc[1][hh], cc[1][2 + hh]};
            float m = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) m = fmaxf(m, vr[i] ? x[i] : -INFINITY);
#pragma unroll
            for (int off = 4; off < 32; off <<= 1) m = fmaxf(m, __shfl_xor_sync(full, m, off));
            float e[4], s = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { e[i] = (vr[i] && m > -INFINITY) ? __expf(x[i] - m) : 0.f; s += e[i]; }
#pragma unroll
            for (int off = 4; off < 32; off <<= 1) s += __shfl_xor_sync(full, s, off);
            const float inv = s > 0.f ? 1.f / s : 0.f;
            const int h = 2 * t4 + hh;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float av = e[i] * inv;
                const int j = g + 8 * i;
                a_s[j * H + h] = av;
                const __nv_bfloat16 hi = __float2bfloat16_rn(av);
                ahi_s[h * AS + j] = hi;
                alo_s[h * AS + j] = __float2bfloat16_rn(av - __bfloat162float(hi));
            }
        }
        __syncwarp();

        // ---- o = a . v  (columns 8 lane .. 8 lane + 7)
        const int nl = static_cast<int>(nbr[abase + lane]);
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll 8
        for (int j = 0; j < K; ++j) {
            const int nj = __shfl_sync(full, nl, j);
            float vf[8];
            unpack8(__ldg(reinterpret_cast<const uint4*>(v + static_cast<int64_t>(nj) * HD + 8 * lane)), vf);
            const float aj = a_s[j * H + hq];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(aj, vf[i], acc[i]);
        }
        uint4 ov;
        ov.x = pack2(acc[0], acc[1]); ov.y = pack2(acc[2], acc[3]); ov.z = pack2(acc[4], acc[5]); ov.w = pack2(acc[6], acc[7]);
        if (active) *reinterpret_cast<uint4*>(o + atom * HD + 8 * lane) = ov;

        // ---- t[h][dp] = sum_j a[j][h] pair[j][dp] on tensor cores: A = (a_hi; a_lo) [m = h / 8 + h][k = j], B = pair [k = j][n = column], column n of
        // n-tile nt is feature 8 n + nt (lane g loads features 8 g .. 8 g + 7 of 2 x 2 rows per k step).  Result lane (g, t4): t[g][16 t4 + nt], t[g][16 t4 + 8 + nt]
        float tc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) tc[nt][i] = 0.f;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = 16 * s + 2 * t4;
            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(pair + (abase + r0) * DP + 8 * g));
            const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(pair + (abase + r0 + 1) * DP + 8 * g));
            const uint4 p2 = __ldg(reinterpret_cast<const uint4*>(pair + (abase + r0 + 8) * DP + 8 * g));
            const uint4 p3 = __ldg(reinterpret_cast<const uint4*>(pair + (abase + r0 + 9) * DP + 8 * g));
            const unsigned af[4] = {*reinterpret_cast<const unsigned*>(ahi_s + g * AS + r0), *reinterpret_cast<const unsigned*>(alo_s + g * AS + r0),
                                    *reinterpret_cast<const unsigned*>(ahi_s + g * AS + r0 + 8), *reinterpret_cast<const unsigned*>(alo_s + g * AS + r0 + 8)};
            const unsigned w0[4] = {p0.x, p0.y, p0.z, p0.w}, w1[4] = {p1.x, p1.y, p1.z, p1.w};
            const unsigned w2[4] = {p2.x, p2.y, p2.z, p2.w}, w3[4] = {p3.x, p3.y, p3.z, p3.w};
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned sel = (nt & 1) ? 0x7632u : 0x5410u;
                mma_bf16(tc[nt], af, prmt(w0[nt >> 1], w1[nt >> 1], sel), prmt(w2[nt >> 1], w3[nt >> 1], sel));
            }
        }
        // t -> bf16 hi / lo planes in shared memory: [atom of the group = warp][head = g][dp]
        {
            __nv_bfloat16* dh = ts_hi + warp * TS_ATOM + g * TS_HEAD + 16 * t4;
            __nv_bfloat16* dl = ts_lo + warp * TS_ATOM + g * TS_HEAD + 16 * t4;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const float tv = tc[nt][hf] + tc[nt][2 + hf];
                    const __nv_bfloat16 hi = __float2bfloat16_rn(tv);
                    dh[8 * hf + nt] = hi;
                    dl[8 * hf + nt] = __float2bfloat16_rn(tv - __bfloat162float(hi));
                }
            }
        }
        __syncthreads();

        // ---- op[atom][16 head + c] = sum_dp t[atom][head][dp] Wv[16 head + c][dp] on tensor cores, head = warp, columns = the 8 atoms of the group
        // (Wv hi/lo fragments stay in registers; t hi/lo: 3 products, fp32-grade)
        {
            float oc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const __nv_bfloat16* ph = ts_hi + g * TS_ATOM + warp * TS_HEAD + 16 * ks + 2 * t4;
                const __nv_bfloat16* pl = ts_lo + g * TS_ATOM + warp * TS_HEAD + 16 * ks + 2 * t4;
                const unsigned bh0 = *reinterpret_cast<const unsigned*>(ph), bh1 = *reinterpret_cast<const unsigned*>(ph + 8);
                const unsigned bl0 = *reinterpret_cast<const unsigned*>(pl), bl1 = *reinterpret_cast<const unsigned*>(pl + 8);
                mma_bf16(oc, wvh[ks], bh0, bh1);
                mma_bf16(oc, wvh[ks], bl0, bl1);
                mma_bf16(oc, wvl[ks], bh0, bh1);
            }
            // oc[0] = op[atom 2 t4][c = g], oc[1] = atom 2 t4 + 1, oc[2] = atom 2 t4, c = g + 8, oc[3] = atom 2 t4 + 1, c = g + 8
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t at = group * WARPS + 2 * t4 + (i & 1);
                if (at < atoms) op[at * PV + 16 * warp + g + 8 * (i >> 1)] = __float2bfloat16_rn(oc[i]);
            }
        }
        __syncthreads();
    }
}

template <typename PT, typename WT>
void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& nbr, const at::Tensor& valid, const at::Tensor& pair,
            const at::Tensor& wb, const at::Tensor& wv, at::Tensor& o, at::Tensor& op, float scale) {
    const int64_t atoms = q.size(0);
    constexpr bool BF = std::is_same<PT, __nv_bfloat16>::value;
    const size_t smem = BF ? SMEM_BF
                           : sizeof(float) * (H * DP + PV * WV_STRIDE + WARPS * (2 * K * H + H * T_STRIDE));
    auto kernel = BF ? reinterpret_cast<decltype(&nbr_attn_kernel<PT, WT>)>(nbr_attn_bf16pair_kernel<WT>) : nbr_attn_kernel<PT, WT>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        configured = true;
    }
    int per_sm = 1, sms = 1, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, THREADS, smem);
    const int64_t want = (atoms + WARPS - 1) / WARPS;
    const int grid = static_cast<int>(std::min<int64_t>(want, static_cast<int64_t>(sms) * std::max(per_sm, 1)));
    kernel<<<grid, THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()), nbr.data_ptr<int64_t>(), reinterpret_cast<const uint8_t*>(valid.data_ptr()),
        reinterpret_cast<const PT*>(pair.data_ptr()), reinterpret_cast<const WT*>(wb.data_ptr()), reinterpret_cast<const WT*>(wv.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(o.data_ptr()), reinterpret_cast<__nv_bfloat16*>(op.data_ptr()), atoms, scale);
}

std::vector<at::Tensor> neighbor_attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& nbr, const at::Tensor& valid,
                                           const at::Tensor& pair, const at::Tensor& wb, const at::Tensor& wv, double scale) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 2 && q.size(1) == HD && q.is_contiguous(), "q: bf16 [N, 256]");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && k.is_contiguous() && k.size(1) == HD && v.scalar_type() == at::kBFloat16 && v.is_contiguous() && v.size(1) == HD,
                "k, v: bf16 [rows, 256]");
    const int64_t atoms = q.size(0);
    TORCH_CHECK(nbr.scalar_type() == at::kLong && nbr.is_contiguous() && nbr.numel() == atoms * K, "nbr: int64 [N, 32]");
    TORCH_CHECK((valid.scalar_type() == at::kByte || valid.scalar_type() == at::kBool) && valid.is_contiguous() && valid.numel() == atoms * K, "valid: bool [N, 32]");
    TORCH_CHECK(pair.is_contiguous() && pair.numel() == atoms * K * DP, "pair: [N, 32, 64]");
    TORCH_CHECK(wb.is_contiguous() && wb.numel() == H * DP && wv.is_contiguous() && wv.numel() == PV * DP && wb.scalar_type() == wv.scalar_type(), "w_bias [8, 64], w_value [128, 64]");
    auto o = at::empty({atoms, HD}, q.options());
    auto op = at::empty({atoms, PV}, q.options());
    if (atoms == 0) return {o, op};
    const bool pf32 = pair.scalar_type() == at::kFloat, pbf = pair.scalar_type() == at::kBFloat16;
    const bool wf32 = wb.scalar_type() == at::kFloat, wbf = wb.scalar_type() == at::kBFloat16;
    TORCH_CHECK((pf32 || pbf) && (wf32 || wbf), "pair and weights must be float32 or bfloat16");
    const float s = static_cast<float>(scale);
    if (pf32 && wf32) launch<float, float>(q, k, v, nbr, valid, pair, wb, wv, o, op, s);
    else if (pf32) launch<float, __nv_bfloat16>(q, k, v, nbr, valid, pair, wb, wv, o, op, s);
    else if (wf32) launch<__nv_bfloat16, float>(q, k, v, nbr, valid, pair, wb, wv, o, op, s);
    else launch<__nv_bfloat16, __nv_bfloat16>(q, k, v, nbr, valid, pair, wb, wv, o, op, s);
    return {o, op};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("neighbor_attention", &neighbor_attention); }
