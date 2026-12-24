// Pair features of the K = 32 neighbours of every atom, ending in the pair tensor [atom, 32, 64] (bf16): the CUDA counterpart of
// atom_graph/triton/pair.py, same maths.
//   feats (73) = rbf(d_now)(32) | rbf(d_in) * both (32) | tail (9: clamp(dv / 4, +-3) x3, both, bonded, same_res, same_chain,
//                min(d_now / 10, 3), min(d_in / 10, 3) * both)
//   pair = LN( W2 silu(W1 feats + b1) + b2 + seq_emb[off] + sep_emb[sep] + W_ref [rbf(d_ref) * known] + known * w_ref[:, 32] + b_ref )
// One warp per atom (persistent over atoms), the 32 neighbours are two m16 tiles. The three GEMMs run on the tensor cores
// (mma.sync m16n8k16, bf16 in, fp32 accumulate): the features are produced directly in the A-fragment layout, the hidden layer
// (accumulator layout of GEMM 1) is re-packed into the A fragments of GEMM 2 without leaving the registers, and GEMM 3 (reference
// distances) accumulates into the same accumulators as GEMM 2 after they were initialised with every additive term.
// The weights live in shared memory (bf16, row padded against bank conflicts) for the whole persistent CTA.
#include <ATen/ATen.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int K = 32, DP = 64, NF = 73, WARPS = 4;
constexpr int S1 = 88, S2 = 72, S3 = 40;  // smem row strides (bf16 elements) of W1 (K 80), W2 (K 64), W_ref (K 32)

__device__ __forceinline__ void mma_bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&v);
}
// 32 Gaussians: 24 near (0.8 .. 5 A, width 0.18), 8 far (5 .. 20 A, width 2)
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// Gaussian of column c: exp(-((d - centre) / width)^2) = ex2(-u^2), u = d * s + nc with s = sqrt(log2 e) / width, nc = -centre * s (per-lane constants)
__device__ __forceinline__ void rbf_consts(int col, float& s, float& nc) {
    const bool near = col < 24;
    const float centre = near ? 0.8f + col * (4.2f / 23.f) : 5.0f + (col - 24) * (15.f / 7.f);
    s = (near ? (1.f / 0.18f) : 0.5f) * 1.2011224087864498f;
    nc = -centre * s;
}
__device__ __forceinline__ float rbf(float d, float s, float nc) { const float u = fmaf(d, s, nc); return ex2f(-u * u); }

struct Row {  // everything one neighbour of the atom contributes
    float dnow, din, dref, both, bonded, same_res, same_chain, known;
    float dv[3];
    int off, sep;
};

template <typename I>
__global__ void __launch_bounds__(WARPS * 32) pair_kernel(
    const float* __restrict__ x, const float* __restrict__ xin, const float* __restrict__ refx, const uint8_t* __restrict__ obs,
    const uint8_t* __restrict__ refok, const I* __restrict__ res, const I* __restrict__ chain, const I* __restrict__ seq,
    const int64_t* __restrict__ bnbr, const int64_t* __restrict__ excl, const int64_t* __restrict__ exsep, const int64_t* __restrict__ nbr,
    const float* __restrict__ w1, const float* __restrict__ b1, const float* __restrict__ w2, const float* __restrict__ b2,
    const float* __restrict__ wr, const float* __restrict__ br, const float* __restrict__ seqemb, const float* __restrict__ sepemb,
    const float* __restrict__ lnw, const float* __restrict__ lnb, __nv_bfloat16* __restrict__ out, int64_t atoms, int P, int M, int E, int clip) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* w1s = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* w2s = w1s + DP * S1;
    __nv_bfloat16* wrs = w2s + DP * S2;
    __nv_bfloat16* stage_all = wrs + DP * S3;  // [WARPS][K * (DP + 8)]
    float* pb1 = reinterpret_cast<float*>(stage_all + WARPS * K * (DP + 8));
    float *pb2br = pb1 + DP, *pwrk = pb2br + DP, *plnw = pwrk + DP, *plnb = plnw + DP;
    float (*rowf)[K][12] = reinterpret_cast<float (*)[K][12]>(plnb + DP);
    int (*rowi)[K][2] = reinterpret_cast<int (*)[K][2]>(&rowf[WARPS][0][0]);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    int* tabs = reinterpret_cast<int*>(&rowi[WARPS][0][0]) + warp * (2 * E + M);  // this warp: excl, exsep, bnbr of the atom
    int *ex_s = tabs, *es_s = tabs + E, *bn_s = tabs + 2 * E;

    float rs[8], rnc[8];  // Gaussian constants of the 8 columns of this lane: 16 * (j >> 2) + 2 * t4 + 8 * ((j >> 1) & 1) + (j & 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) rbf_consts(16 * (j >> 2) + 2 * t4 + 8 * ((j >> 1) & 1) + (j & 1), rs[j], rnc[j]);
    for (int i = tid; i < DP * S1; i += WARPS * 32) {
        const int n = i / S1, k = i - n * S1;
        w1s[i] = __float2bfloat16(k < NF ? w1[n * NF + k] : 0.f);
    }
    for (int i = tid; i < DP * S2; i += WARPS * 32) {
        const int n = i / S2, k = i - n * S2;
        w2s[i] = __float2bfloat16(k < DP ? w2[n * DP + k] : 0.f);
    }
    for (int i = tid; i < DP * S3; i += WARPS * 32) {
        const int n = i / S3, k = i - n * S3;
        wrs[i] = __float2bfloat16(k < 32 ? wr[n * 33 + k] : 0.f);
    }
    if (tid < DP) {
        pb1[tid] = b1[tid]; pb2br[tid] = b2[tid] + br[tid]; pwrk[tid] = wr[tid * 33 + 32]; plnw[tid] = lnw[tid]; plnb[tid] = lnb[tid];
    }
    __syncthreads();

    __nv_bfloat16* st = stage_all + warp * K * (DP + 8);
    const unsigned full = 0xffffffffu;
    for (int64_t atom = int64_t(blockIdx.x) * WARPS + warp; atom < atoms; atom += int64_t(gridDim.x) * WARPS) {
        const int64_t base = atom / P * P;
        const float px = x[atom * 3], py = x[atom * 3 + 1], pz = x[atom * 3 + 2];
        const float ix = xin[atom * 3], iy = xin[atom * 3 + 1], iz = xin[atom * 3 + 2];
        const float rx = refx[atom * 3], ry = refx[atom * 3 + 1], rz = refx[atom * 3 + 2];
        const bool my_obs = obs[atom] != 0, my_refok = refok[atom] != 0;
        const I my_res = res[atom], my_chain = chain[atom], my_seq = seq[atom];

        for (int i = lane; i < E; i += 32) { ex_s[i] = int(excl[atom * E + i]); es_s[i] = int(exsep[atom * E + i]); }
        for (int i = lane; i < M; i += 32) bn_s[i] = int(bnbr[atom * M + i]);
        __syncwarp();
        {   // lane = neighbour: the scalar features of the 32 neighbours, once each, into shared memory
            const int64_t local = nbr[atom * K + lane];
            const int64_t other = base + local;
            float d[3];
            d[0] = x[other * 3] - px; d[1] = x[other * 3 + 1] - py; d[2] = x[other * 3 + 2] - pz;
            float* f = rowf[warp][lane];
            f[0] = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const float ax = xin[other * 3] - ix, ay = xin[other * 3 + 1] - iy, az = xin[other * 3 + 2] - iz;
            f[1] = sqrtf(ax * ax + ay * ay + az * az);
            const float cx = refx[other * 3] - rx, cy = refx[other * 3 + 1] - ry, cz = refx[other * 3 + 2] - rz;
            f[2] = sqrtf(cx * cx + cy * cy + cz * cz);
            f[3] = (my_obs && obs[other] != 0) ? 1.f : 0.f;
            bool bonded = false;
            for (int m = 0; m < M; ++m) bonded |= bn_s[m] == int(local);
            f[4] = bonded ? 1.f : 0.f;
            const bool sr = my_res == res[other], sc = my_chain == chain[other];
            f[5] = sr ? 1.f : 0.f;
            f[6] = sc ? 1.f : 0.f;
            f[7] = (sr && my_refok && refok[other] != 0) ? 1.f : 0.f;
#pragma unroll
            for (int c = 0; c < 3; ++c) f[8 + c] = fminf(fmaxf(d[c] * 0.25f, -3.f), 3.f);
            int off = int(seq[other]) - int(my_seq);
            off = min(max(off, -clip), clip) + clip;
            int sep = 0;
            for (int e = 0; e < E; ++e) sep += ex_s[e] == int(local) ? es_s[e] : 0;
            rowi[warp][lane][0] = sc ? off : 2 * clip + 1;
            rowi[warp][lane][1] = sep;
        }
        __syncwarp();

#pragma unroll 1
        for (int mt = 0; mt < 2; ++mt) {
            Row rw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = mt * 16 + g + 8 * h;
                const float* f = rowf[warp][r];
                rw[h].dnow = f[0]; rw[h].din = f[1]; rw[h].dref = f[2]; rw[h].both = f[3]; rw[h].bonded = f[4];
                rw[h].same_res = f[5]; rw[h].same_chain = f[6]; rw[h].known = f[7];
                rw[h].dv[0] = f[8]; rw[h].dv[1] = f[9]; rw[h].dv[2] = f[10];
                rw[h].off = rowi[warp][r][0]; rw[h].sep = rowi[warp][r][1];
            }

            // ---- GEMM 1: features @ W1^T (K = 32 + 32 + 16, N = 64)
            float acc[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f; }
#pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
                unsigned a[4];
                const int c0 = ks * 16 + 2 * t4;  // feature column of a0/a1 (a2/a3: + 8)
                if (ks < 4) {
                    const int cb = (ks & 1) * 4;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const Row& R = rw[q & 1];
                        const int j = cb + 2 * (q >> 1);
                        const float dd = ks < 2 ? R.dnow : R.din;
                        const float mul = ks < 2 ? 1.f : R.both;
                        a[q] = pack2(rbf(dd, rs[j], rnc[j]) * mul, rbf(dd, rs[j + 1], rnc[j + 1]) * mul);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const Row& R = rw[q & 1];
                        const int t0 = 2 * t4 + 8 * (q >> 1);  // tail column t0, t0 + 1
                        float v[2];
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int t = t0 + u;
                            v[u] = t == 0 ? R.dv[0] : t == 1 ? R.dv[1] : t == 2 ? R.dv[2] : t == 3 ? R.both : t == 4 ? R.bonded : t == 5 ? R.same_res
                                   : t == 6 ? R.same_chain : t == 7 ? fminf(R.dnow * 0.1f, 3.f) : t == 8 ? fminf(R.din * 0.1f, 3.f) * R.both : 0.f;
                        }
                        a[q] = pack2(v[0], v[1]);
                    }
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const unsigned* bp = reinterpret_cast<const unsigned*>(w1s + (n * 8 + g) * S1 + ks * 16 + 2 * t4);
                    mma_bf16(acc[n], a, bp[0], bp[4]);
                }
            }

            // ---- GEMM 2 (hidden = silu(acc + b1) from the registers) and GEMM 3 (reference distances) into one accumulator
            float o[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = n * 8 + 2 * t4;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float* se = seqemb + int64_t(rw[h].off) * DP + c;
                    const float* sp = sepemb + int64_t(rw[h].sep) * DP + c;
                    o[n][2 * h]     = pb2br[c]     + se[0] + sp[0] + rw[h].known * pwrk[c];
                    o[n][2 * h + 1] = pb2br[c + 1] + se[1] + sp[1] + rw[h].known * pwrk[c + 1];
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned a[4];
                float hv[2][4];  // two adjacent n8 tiles of the hidden layer
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int n = 2 * ks + u, c = n * 8 + 2 * t4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float hh = acc[n][e] + pb1[c + (e & 1)];
                        hv[u][e] = hh * rcpf(1.f + ex2f(hh * -1.4426950408889634f));
                    }
                }
                a[0] = pack2(hv[0][0], hv[0][1]); a[1] = pack2(hv[0][2], hv[0][3]);
                a[2] = pack2(hv[1][0], hv[1][1]); a[3] = pack2(hv[1][2], hv[1][3]);
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const unsigned* bp = reinterpret_cast<const unsigned*>(w2s + (n * 8 + g) * S2 + ks * 16 + 2 * t4);
                    mma_bf16(o[n], a, bp[0], bp[4]);
                }
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                unsigned a[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const Row& R = rw[q & 1];
                    const int j = ks * 4 + 2 * (q >> 1);
                    a[q] = pack2(rbf(R.dref, rs[j], rnc[j]) * R.known, rbf(R.dref, rs[j + 1], rnc[j + 1]) * R.known);
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const unsigned* bp = reinterpret_cast<const unsigned*>(wrs + (n * 8 + g) * S3 + ks * 16 + 2 * t4);
                    mma_bf16(o[n], a, bp[0], bp[4]);
                }
            }

            // ---- LayerNorm over the 64 columns of every row (held by the 4 lanes of a quad), stage as bf16
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float s = 0.f;
#pragma unroll
                for (int n = 0; n < 8; ++n) s += o[n][2 * h] + o[n][2 * h + 1];
                s += __shfl_xor_sync(full, s, 1); s += __shfl_xor_sync(full, s, 2);
                const float mean = s * (1.f / DP);
                float q2 = 0.f;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const float u0 = o[n][2 * h] - mean, u1 = o[n][2 * h + 1] - mean;
                    q2 += u0 * u0 + u1 * u1;
                }
                q2 += __shfl_xor_sync(full, q2, 1); q2 += __shfl_xor_sync(full, q2, 2);
                const float inv = rsqrtf(q2 * (1.f / DP) + 1e-5f);
                const int r = mt * 16 + g + 8 * h;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int c = n * 8 + 2 * t4;
                    const float y0 = (o[n][2 * h] - mean) * inv * plnw[c] + plnb[c];
                    const float y1 = (o[n][2 * h + 1] - mean) * inv * plnw[c + 1] + plnb[c + 1];
                    *reinterpret_cast<__nv_bfloat162*>(st + r * (DP + 8) + c) = __floats2bfloat162_rn(y0, y1);
                }
            }
        }
        __syncwarp();
        // coalesced 16-byte stores of the 32 x 64 tile
        uint4* dst = reinterpret_cast<uint4*>(out + atom * (K * DP));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 32 + lane;  // 256 chunks of 8 bf16
            const int r = idx >> 3, ch = idx & 7;
            dst[idx] = *reinterpret_cast<const uint4*>(st + r * (DP + 8) + ch * 8);
        }
        __syncwarp();
    }
}

template <typename I>
void launch(const std::vector<at::Tensor>& t, at::Tensor& out, int64_t atoms, int P, int M, int E, int clip) {
    auto f = [&](int i) { return t[i].data_ptr<float>(); };
    auto u8 = [&](int i) { return reinterpret_cast<const uint8_t*>(t[i].data_ptr()); };
    auto ii = [&](int i) { return t[i].data_ptr<I>(); };
    auto l = [&](int i) { return t[i].data_ptr<int64_t>(); };
    static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const size_t smem = DP * (S1 + S2 + S3) * 2 + WARPS * K * (DP + 8) * 2 + 5 * DP * 4 + WARPS * K * 12 * 4 + WARPS * K * 2 * 4 + WARPS * (2 * E + M) * 4;
    cudaFuncSetAttribute(pair_kernel<I>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const int grid = static_cast<int>(std::min<int64_t>((atoms + WARPS - 1) / WARPS, int64_t(sms) * 4));
    // tensor order: x, x_in, ref, obs, refok, res, chain, seq, bnbr, excl, exsep, nbr, w1, b1, w2, b2, wr, br, seqemb, sepemb, lnw, lnb
    pair_kernel<I><<<grid, WARPS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        f(0), f(1), f(2), u8(3), u8(4), ii(5), ii(6), ii(7), l(8), l(9), l(10), l(11), f(12), f(13), f(14), f(15), f(16), f(17), f(18), f(19), f(20),
        f(21), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), atoms, P, M, E, clip);
}

at::Tensor atom_pair(std::vector<at::Tensor> t, int64_t clip) {
    const int64_t B = t[11].size(0), P = t[11].size(1);
    TORCH_CHECK(t[11].size(2) == K && t[12].size(0) == DP && t[12].size(1) == NF, "atom_pair: K = 32, DP = 64, 73 features");
    for (auto& a : t) TORCH_CHECK(a.is_cuda() && a.is_contiguous(), "atom_pair: contiguous CUDA tensors");
    auto out = at::empty({B, P, K, DP}, t[0].options().dtype(at::kBFloat16));
    const int M = t[8].size(2), E = t[9].size(2);
    if (t[5].scalar_type() == at::kLong) launch<int64_t>(t, out, B * P, P, M, E, clip);
    else launch<int32_t>(t, out, B * P, P, M, E, clip);
    return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("atom_pair", &atom_pair); }
