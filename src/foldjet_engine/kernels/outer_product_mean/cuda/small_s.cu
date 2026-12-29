// AlphaFold-2 OuterProductMean for a SHALLOW MSA (S <= 4 rows: a design run has 1-2), forward + backward, sm_80+ (WMMA bf16).
//
//   pair[i, j, z] = ( sum_{s,e} bm[j, s*32+e] * T[i, s*32+e, z]  +  bo[z] ) / ( n_ij + eps ),   n_ij = sum_s mask[s,i] mask[s,j]
//
// T[i, s, e, z] = sum_c a[s,i,c] Wo[z, c*32+e] is the left projection folded through the out-projection (a small GEMM, torch side), so
// the [L, L, 1024] outer product is never formed: the contraction per pair is K = S*32 (64) instead of 1024 + a 1024 x 128 GEMM.
// Three kernels, all fp32 accumulation, bf16 MMA operands:
//   opm_small_fwd   pair update [L, L, 128] fp32 (bias, count division in the epilogue; one pass over the output)
//   opm_small_bwd_a dT[i, K, 128] = sum_j bm[j, K] g[i, j, z]  (+ dbo partial per i), g = dpair / (n + eps)
//   opm_small_bwd_b dbm[j, K] partials over an i split = sum_{i,z} g[i, j, z] T[i, K, z]  (deterministic: partials, summed by torch)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <torch/extension.h>

using namespace nvcuda;
typedef __nv_bfloat16 bf16;

namespace {
constexpr int CZ = 128;
constexpr int JT = 128;   // j rows per CTA of the forward / bwd_a
constexpr int LDZ = CZ + 8;   // bf16 row pitch of a [., 128] tile (bank-conflict pad; multiple of 8)
constexpr int LDO = CZ + 4;   // fp32 row pitch of the staging tile (multiple of 4)
constexpr int JB = 32;        // j rows per CTA of bwd_b

__device__ __forceinline__ float inv_count(const uint8_t* mask, int S, int L, int i, int j, float eps) {
  float n = 0.f;
  if (j < L)
    for (int s = 0; s < S; ++s) n += (float)(mask[s * L + i] & mask[s * L + j]);
  return 1.f / (n + eps);
}

// ------------------------------------------------------------------------------------------------------------------------------ forward
template <int KD>
__global__ void __launch_bounds__(256) opm_small_fwd_k(const bf16* __restrict__ T, const bf16* __restrict__ bm, const float* __restrict__ bo,
                                                       const uint8_t* __restrict__ mask, float* __restrict__ out, int L, float eps) {
  constexpr int S = KD / 32, LDB = KD + 8;
  extern __shared__ __align__(128) unsigned char smem[];
  bf16* sT = (bf16*)smem;                       // [KD][LDZ]
  bf16* sB = sT + KD * LDZ;                     // [JT][LDB]
  float* sO = (float*)(sB + JT * LDB);          // [8 warps][16][LDO]
  float* sInv = sO + 8 * 16 * LDO;              // [JT]
  float* sBo = sInv + JT;                       // [CZ]
  const int i = blockIdx.y, j0 = blockIdx.x * JT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  for (int v = tid; v < KD * (CZ / 8); v += 256) {
    int r = v / (CZ / 8), c = (v % (CZ / 8)) * 8;
    *(uint4*)(sT + r * LDZ + c) = *(const uint4*)(T + ((size_t)i * KD + r) * CZ + c);
  }
  for (int v = tid; v < JT * (KD / 8); v += 256) {
    int r = v / (KD / 8), c = (v % (KD / 8)) * 8;
    uint4 x = make_uint4(0, 0, 0, 0);
    if (j0 + r < L) x = *(const uint4*)(bm + (size_t)(j0 + r) * KD + c);
    *(uint4*)(sB + r * LDB + c) = x;
  }
  if (tid < JT) sInv[tid] = inv_count(mask, S, L, i, j0 + tid, eps);
  if (tid < CZ) sBo[tid] = bo[tid];
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) wmma::fill_fragment(acc[n], 0.f);
#pragma unroll
  for (int kk = 0; kk < KD / 16; ++kk) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
    wmma::load_matrix_sync(fa, sB + (warp * 16) * LDB + kk * 16, LDB);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fb;
      wmma::load_matrix_sync(fb, sT + (kk * 16) * LDZ + n * 16, LDZ);
      wmma::mma_sync(acc[n], fa, fb, acc[n]);
    }
  }
  float* w = sO + warp * 16 * LDO;
#pragma unroll
  for (int n = 0; n < 8; ++n) wmma::store_matrix_sync(w + n * 16, acc[n], LDO, wmma::mem_row_major);
  __syncwarp();
  const float4 bz = *(const float4*)(sBo + lane * 4);
#pragma unroll 4
  for (int r = 0; r < 16; ++r) {
    int j = j0 + warp * 16 + r;
    if (j >= L) break;
    float4 v = *(const float4*)(w + r * LDO + lane * 4);
    float s = sInv[warp * 16 + r];
    v.x = (v.x + bz.x) * s; v.y = (v.y + bz.y) * s; v.z = (v.z + bz.z) * s; v.w = (v.w + bz.w) * s;
    *(float4*)(out + ((size_t)i * L + j) * CZ + lane * 4) = v;
  }
}

// ----------------------------------------------------------------------------------------------------------------------------- backward A
// one CTA per i: dT[i] [KD, 128] = sum_j bm[j, :]^T g[i, j, :]; dbo_part[i, z] = sum_j g[i, j, z]
template <int KD>
__global__ void __launch_bounds__(256) opm_small_bwd_a_k(const float* __restrict__ dout, const bf16* __restrict__ bm, const uint8_t* __restrict__ mask,
                                                         float* __restrict__ dT, float* __restrict__ dbo_part, int L, float eps) {
  constexpr int S = KD / 32, LDB = KD + 8, MT = KD / 16;
  extern __shared__ __align__(128) unsigned char smem[];
  bf16* sG = (bf16*)smem;                       // [JT][LDZ]
  bf16* sB = sG + JT * LDZ;                     // [JT][LDB]
  float* sInv = (float*)(sB + JT * LDB);        // [JT]
  float* sRed = sInv + JT;                      // [8][CZ]
  const int i = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) wmma::fill_fragment(acc[m], 0.f);
  float4 colsum = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int j0 = 0; j0 < L; j0 += JT) {
    __syncthreads();
    if (tid < JT) sInv[tid] = inv_count(mask, S, L, i, j0 + tid, eps);
    for (int v = tid; v < JT * (KD / 8); v += 256) {
      int r = v / (KD / 8), c = (v % (KD / 8)) * 8;
      uint4 x = make_uint4(0, 0, 0, 0);
      if (j0 + r < L) x = *(const uint4*)(bm + (size_t)(j0 + r) * KD + c);
      *(uint4*)(sB + r * LDB + c) = x;
    }
    __syncthreads();
    for (int r = warp; r < JT; r += 8) {
      int j = j0 + r;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (j < L) {
        v = *(const float4*)(dout + ((size_t)i * L + j) * CZ + lane * 4);
        float s = sInv[r];
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
        colsum.x += v.x; colsum.y += v.y; colsum.z += v.z; colsum.w += v.w;
      }
      __nv_bfloat162* p = (__nv_bfloat162*)(sG + r * LDZ + lane * 4);
      p[0] = __floats2bfloat162_rn(v.x, v.y);
      p[1] = __floats2bfloat162_rn(v.z, v.w);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < JT / 16; ++kk) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fb;
      wmma::load_matrix_sync(fb, sG + (kk * 16) * LDZ + warp * 16, LDZ);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> fa;
        wmma::load_matrix_sync(fa, sB + (kk * 16) * LDB + m * 16, LDB);
        wmma::mma_sync(acc[m], fa, fb, acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
    wmma::store_matrix_sync(dT + ((size_t)i * KD + m * 16) * CZ + warp * 16, acc[m], CZ, wmma::mem_row_major);
  *(float4*)(sRed + warp * CZ + lane * 4) = colsum;
  __syncthreads();
  if (tid < CZ) {
    float s = 0.f;
    for (int w = 0; w < 8; ++w) s += sRed[w * CZ + tid];
    dbo_part[(size_t)i * CZ + tid] = s;
  }
}

// ----------------------------------------------------------------------------------------------------------------------------- backward B
// grid (ceil(L / JB), NSPLIT): CTA (jt, sp) sums over the i of its split: dbp[sp, j, :] = sum_i sum_z g[i, j, z] T[i, :, z]
template <int KD>
__global__ void __launch_bounds__(128) opm_small_bwd_b_k(const float* __restrict__ dout, const bf16* __restrict__ T, const uint8_t* __restrict__ mask,
                                                         float* __restrict__ dbp, int L, int Lp, int nsplit, float eps) {
  constexpr int S = KD / 32, NT = KD / 16, TILES = 2 * NT, PER = (TILES + 3) / 4;
  extern __shared__ __align__(128) unsigned char smem[];
  bf16* sG = (bf16*)smem;                       // [JB][LDZ]
  bf16* sT = sG + JB * LDZ;                     // [KD][LDZ]
  const int jt = blockIdx.x, sp = blockIdx.y, j0 = jt * JB, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[PER];
#pragma unroll
  for (int p = 0; p < PER; ++p) wmma::fill_fragment(acc[p], 0.f);

  for (int i = sp; i < L; i += nsplit) {
    __syncthreads();
    for (int v = tid; v < KD * (CZ / 8); v += 128) {
      int r = v / (CZ / 8), c = (v % (CZ / 8)) * 8;
      *(uint4*)(sT + r * LDZ + c) = *(const uint4*)(T + ((size_t)i * KD + r) * CZ + c);
    }
    for (int r = warp; r < JB; r += 4) {
      int j = j0 + r;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (j < L) {
        v = *(const float4*)(dout + ((size_t)i * L + j) * CZ + lane * 4);
        float s = inv_count(mask, S, L, i, j, eps);
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
      }
      __nv_bfloat162* p = (__nv_bfloat162*)(sG + r * LDZ + lane * 4);
      p[0] = __floats2bfloat162_rn(v.x, v.y);
      p[1] = __floats2bfloat162_rn(v.z, v.w);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < CZ / 16; ++kk) {
#pragma unroll
      for (int p = 0; p < PER; ++p) {
        int tile = warp + 4 * p;
        if (tile < TILES) {
          int mt = tile / NT, nt = tile % NT;
          wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
          wmma::load_matrix_sync(fa, sG + (mt * 16) * LDZ + kk * 16, LDZ);
          wmma::load_matrix_sync(fb, sT + (nt * 16) * LDZ + kk * 16, LDZ);
          wmma::mma_sync(acc[p], fa, fb, acc[p]);
        }
      }
    }
  }
#pragma unroll
  for (int p = 0; p < PER; ++p) {
    int tile = warp + 4 * p;
    if (tile < TILES) {
      int mt = tile / NT, nt = tile % NT;
      wmma::store_matrix_sync(dbp + ((size_t)sp * Lp + j0 + mt * 16) * KD + nt * 16, acc[p], KD, wmma::mem_row_major);
    }
  }
}

template <int KD>
size_t fwd_smem() { return (size_t)KD * LDZ * 2 + (size_t)JT * (KD + 8) * 2 + (size_t)8 * 16 * LDO * 4 + (JT + CZ) * 4; }
template <int KD>
size_t bwda_smem() { return (size_t)JT * LDZ * 2 + (size_t)JT * (KD + 8) * 2 + (JT + 8 * CZ) * 4; }
template <int KD>
size_t bwdb_smem() { return (size_t)JB * LDZ * 2 + (size_t)KD * LDZ * 2; }

template <typename K>
void set_smem(K kern, size_t bytes) {
  TORCH_CHECK(bytes <= 227 * 1024, "opm_small: shared memory ", bytes);
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

template <int KD>
void run_fwd(const at::Tensor& T, const at::Tensor& bm, const at::Tensor& bo, const at::Tensor& mask, at::Tensor& out, int L, float eps) {
  auto k = opm_small_fwd_k<KD>;
  size_t sm = fwd_smem<KD>();
  set_smem(k, sm);
  dim3 grid((L + JT - 1) / JT, L);
  k<<<grid, 256, sm, at::cuda::getCurrentCUDAStream()>>>((const bf16*)T.data_ptr(), (const bf16*)bm.data_ptr(), bo.data_ptr<float>(),
                                                          mask.data_ptr<uint8_t>(), out.data_ptr<float>(), L, eps);
}
template <int KD>
void run_bwd_a(const at::Tensor& dout, const at::Tensor& bm, const at::Tensor& mask, at::Tensor& dT, at::Tensor& dbo, int L, float eps) {
  auto k = opm_small_bwd_a_k<KD>;
  size_t sm = bwda_smem<KD>();
  set_smem(k, sm);
  k<<<L, 256, sm, at::cuda::getCurrentCUDAStream()>>>(dout.data_ptr<float>(), (const bf16*)bm.data_ptr(), mask.data_ptr<uint8_t>(),
                                                       dT.data_ptr<float>(), dbo.data_ptr<float>(), L, eps);
}
template <int KD>
void run_bwd_b(const at::Tensor& dout, const at::Tensor& T, const at::Tensor& mask, at::Tensor& dbp, int L, int Lp, int nsplit, float eps) {
  auto k = opm_small_bwd_b_k<KD>;
  size_t sm = bwdb_smem<KD>();
  set_smem(k, sm);
  dim3 grid((L + JB - 1) / JB, nsplit);
  k<<<grid, 128, sm, at::cuda::getCurrentCUDAStream()>>>(dout.data_ptr<float>(), (const bf16*)T.data_ptr(), mask.data_ptr<uint8_t>(),
                                                          dbp.data_ptr<float>(), L, Lp, nsplit, eps);
}

#define DISPATCH_KD(KD, FN, ...)         \
  switch (KD) {                          \
    case 32: FN<32>(__VA_ARGS__); break; \
    case 64: FN<64>(__VA_ARGS__); break; \
    case 96: FN<96>(__VA_ARGS__); break; \
    case 128: FN<128>(__VA_ARGS__); break; \
    default: TORCH_CHECK(false, "opm_small: K = S * 32 must be 32 / 64 / 96 / 128, got ", KD); \
  }
}  // namespace

// T [L, KD, 128] bf16, bm [L, KD] bf16, bo [128] fp32, mask [S, L] uint8 (0/1) -> [L, L, 128] fp32
at::Tensor opm_small_fwd(const at::Tensor& T, const at::Tensor& bm, const at::Tensor& bo, const at::Tensor& mask, double eps) {
  TORCH_CHECK(T.is_cuda() && T.is_contiguous() && T.scalar_type() == at::kBFloat16 && T.dim() == 3 && T.size(2) == CZ, "opm_small_fwd: T");
  const int L = T.size(0), KD = T.size(1);
  TORCH_CHECK(bm.is_contiguous() && bm.scalar_type() == at::kBFloat16 && bm.size(0) == L && bm.size(1) == KD, "opm_small_fwd: bm");
  TORCH_CHECK(bo.is_contiguous() && bo.scalar_type() == at::kFloat && bo.numel() == CZ, "opm_small_fwd: bo");
  TORCH_CHECK(mask.is_contiguous() && mask.scalar_type() == at::kByte && mask.size(0) * 32 == KD && mask.size(1) == L, "opm_small_fwd: mask");
  c10::cuda::CUDAGuard guard(T.device());
  at::Tensor out = at::empty({L, L, CZ}, T.options().dtype(at::kFloat));
  DISPATCH_KD(KD, run_fwd, T, bm, bo, mask, out, L, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// dout [L, L, 128] fp32 -> (dT [L, KD, 128] fp32, dbo_part [L, 128] fp32)
std::vector<at::Tensor> opm_small_bwd_a(const at::Tensor& dout, const at::Tensor& bm, const at::Tensor& mask, double eps) {
  TORCH_CHECK(dout.is_cuda() && dout.is_contiguous() && dout.scalar_type() == at::kFloat, "opm_small_bwd_a: dout");
  const int L = bm.size(0), KD = bm.size(1);
  c10::cuda::CUDAGuard guard(dout.device());
  at::Tensor dT = at::empty({L, KD, CZ}, dout.options());
  at::Tensor dbo = at::empty({L, CZ}, dout.options());
  DISPATCH_KD(KD, run_bwd_a, dout, bm, mask, dT, dbo, L, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dT, dbo};
}

// -> dbp [nsplit, Lp, KD] fp32 partials (sum over dim 0, rows < L are valid; Lp = ceil(L / 32) * 32)
at::Tensor opm_small_bwd_b(const at::Tensor& dout, const at::Tensor& T, const at::Tensor& mask, int64_t nsplit, double eps) {
  TORCH_CHECK(dout.is_cuda() && dout.is_contiguous() && dout.scalar_type() == at::kFloat, "opm_small_bwd_b: dout");
  const int L = T.size(0), KD = T.size(1), Lp = (L + JB - 1) / JB * JB;
  c10::cuda::CUDAGuard guard(dout.device());
  at::Tensor dbp = at::empty({nsplit, Lp, KD}, dout.options());
  DISPATCH_KD(KD, run_bwd_b, dout, T, mask, dbp, L, Lp, (int)nsplit, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dbp;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("opm_small_fwd", &opm_small_fwd);
  m.def("opm_small_bwd_a", &opm_small_bwd_a);
  m.def("opm_small_bwd_b", &opm_small_bwd_b);
}
