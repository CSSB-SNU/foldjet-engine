// lt_fwd_sm86.cu -- RTX A5000 / A6000 (sm_86): the OuterProductMean forward product O = A^T B (A, B [S, 32 L] bf16 row-major, fp32 accumulation,
// bf16 output) through cuBLASLt with an explicit algorithm (id 5, tile 20, stages 7, CTA swizzling 1, no split-K, no workspace).
//
// The default heuristic of at::mm picks the 256 x 128 kernel (algorithm 6, tile 24) at these shapes; an exhaustive scan of the cuBLASLt algorithm
// space on both cards (123 valid configurations at S 1024, L 128 .. 384) finds the id-5 / tile-20 kernel 3-10 % faster at L 128 / 256 on the
// A6000 and 3 % on the A5000, level with the default at L 512.  Same arithmetic (bf16 operands, fp32 accumulation, one bf16 rounding); a shape
// or a cuBLAS that does not accept the configuration runs at::mm.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <utility>

#include "sm80_common.cuh"

namespace {
struct Plan {
  bool ok = false;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo;
};

Plan make_plan(int64_t M, int64_t N, int64_t K) {
  Plan p;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  // row-major C [M, N] = A^T B with A [K, M], B [K, N]; column-major: C^T = B^T-view (N x K) times A-view^T
  cublasOperation_t o1 = CUBLAS_OP_N, o2 = CUBLAS_OP_T;
  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return p;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &o1, sizeof(o1));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &o2, sizeof(o2));
  if (cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, N, K, N) != CUBLAS_STATUS_SUCCESS) return p;
  if (cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, M, K, M) != CUBLAS_STATUS_SUCCESS) return p;
  if (cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) return p;
  if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 5, &p.algo) != CUBLAS_STATUS_SUCCESS) return p;
  auto set = [&](cublasLtMatmulAlgoConfigAttributes_t at, uint32_t v) { return cublasLtMatmulAlgoConfigSetAttribute(&p.algo, at, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS; };
  if (!(set(CUBLASLT_ALGO_CONFIG_TILE_ID, 20) && set(CUBLASLT_ALGO_CONFIG_STAGES_ID, 7) && set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1) &&
        set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, 0) && set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 1) && set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0)))
    return p;
  cublasLtMatmulHeuristicResult_t hr;
  if (cublasLtMatmulAlgoCheck(handle, p.op, p.la, p.lb, p.lc, p.lc, &p.algo, &hr) != CUBLAS_STATUS_SUCCESS) return p;
  p.ok = hr.workspaceSize == 0;
  return p;
}
}  // namespace

// C = a^T b; a [K, M], b [K, N] contiguous bf16 CUDA matrices
torch::Tensor mm_fwd(torch::Tensor a, torch::Tensor b) {
  const bool plain = a.is_cuda() && b.is_cuda() && a.dim() == 2 && b.dim() == 2 && a.is_contiguous() && b.is_contiguous() && a.scalar_type() == at::kBFloat16 &&
                     b.scalar_type() == at::kBFloat16 && a.size(0) == b.size(0);
  if (!plain) return at::mm(a.t(), b);
  const int64_t K = a.size(0), M = a.size(1), N = b.size(1);
  static std::mutex mu;
  static std::map<std::tuple<int, int64_t, int64_t, int64_t>, Plan> plans;
  const at::cuda::CUDAGuard guard(a.device());
  const Plan* plan;
  {
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_tuple((int)a.get_device(), M, N, K);
    auto it = plans.find(key);
    if (it == plans.end()) it = plans.emplace(key, make_plan(M, N, K)).first;
    plan = &it->second;
  }
  if (!plan->ok) return at::mm(a.t(), b);
  auto c = at::empty({M, N}, a.options());
  const float alpha = 1.f, beta = 0.f;
  const auto status = cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), plan->op, &alpha, b.data_ptr(), plan->la, a.data_ptr(), plan->lb, &beta, c.data_ptr(), plan->lc,
                                     c.data_ptr(), plan->lc, &plan->algo, nullptr, 0, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "OPM sm_86 cuBLASLt GEMM failed: ", (int)status);
  return c;
}

namespace {

using namespace opm80;

struct FusedOpmParams {
  const __nv_bfloat16* A;         // [S, L * 32]
  const __nv_bfloat16* B;         // [S, L * 32]
  const float* norm;              // [L, L] or nullptr
  const __nv_bfloat16* wo;        // [CZ, 1024]
  const float* bias;              // [CZ]
  const __nv_bfloat16* residual;  // [L, L, CZ] or nullptr
  __nv_bfloat16* out;             // [L, L, CZ]
  int S, L, cz, ntile;
  float norm_const;
  int norm_first;
  float norm_min, norm_add;
};

// Bank-conflict-free swizzle for sA [64][256] bf16 (32 chunks of 16 B per row).
// Bijection on chunk in 0..31: XORs low 3 bits with (row & 7) and (chunk >> 3), so both
// consecutive chunks (cp.async) and il=0..7 at fixed c_chunk (lds32) spread across all 8 16B bank groups.
DEVI uint32_t swzA512(uint32_t row, uint32_t chunk) {
  return row * 512u + ((chunk ^ (row & 7u) ^ (chunk >> 3)) << 4);
}

// Fused OuterProductMean forward for sm_86 (S <= 64, d_hidden == 32, CZ % 128 == 0):
// Computes O_c = A_c @ B^T on-chip in SMEM (never materializing the [32*L, 32*L] O matrix in DRAM),
// immediately contracts O_c [64, 64] @ Wo_c [128, 64]^T in fp32, applies / n_ij, + bias, + residual.
// CTA: BI=8 x BJ=8 = 64 pairs (pair row = jl*8 + il for conflict-free sO swz128 writes),
// CN=128 output channels, 8 warps (256 threads), 90,880 B SMEM (<= 99 KB).
template <int FIXED_KSTEPS>
__global__ void __launch_bounds__(256, 1) opm_fused_fwd_sm86_kernel(const FusedOpmParams p) {
  constexpr int BI = 8, BJ = 8, MT = 64, CN = 128, NTHR = 256;
  constexpr int SA_BYTES = 64 * 256 * 2;  // 32768 B
  constexpr int SB_BYTES = 64 * 256 * 2;  // 32768 B
  constexpr int SO_BYTES = 64 * 64 * 2;   //  8192 B
  constexpr int SW_BYTES = 128 * 64 * 2;  // 16384 B
  constexpr int OFF_SB = SA_BYTES;
  constexpr int OFF_SO = OFF_SB + SB_BYTES;
  constexpr int OFF_SW = OFF_SO + SO_BYTES;
  constexpr int OFF_AUX = OFF_SW + SW_BYTES;

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sbase = smem_u32(smem);
  const uint32_t sA = sbase;
  const uint32_t sB = sbase + OFF_SB;
  const uint32_t sO = sbase + OFF_SO;
  const uint32_t sW = sbase + OFF_SW;
  float* sinv = reinterpret_cast<float*>(smem + OFF_AUX);
  float* sbias = sinv + MT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int nt = blockIdx.x % p.ntile, n0 = nt * CN;
  const int j0 = (blockIdx.x / p.ntile) * BJ;
  const int i0 = blockIdx.y * BI;
  const long row_stride = (long)p.L * 32;

  // 1. Load sA[64][256] and sB[64][256] once per CTA (100% coalesced 16 B cp.async; zero-pad s >= S or i/j >= L)
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int u = it * NTHR + tid;
    const int s = u >> 5, ch = u & 31;
    const int il = ch >> 2, cc = ch & 3;
    const int i = i0 + il;
    const bool ok = (s < p.S) & (i < p.L);
    const __nv_bfloat16* src = ok ? (p.A + (long)s * row_stride + (long)i * 32 + cc * 8) : p.A;
    cp_async16(sA + swzA512(s, ch), src, ok ? 16u : 0u);
  }
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int u = it * NTHR + tid;
    const int s = u >> 5, ch = u & 31;
    const int jl = ch >> 2, ec = ch & 3;
    const int j = j0 + jl;
    const bool ok = (s < p.S) & (j < p.L);
    const __nv_bfloat16* src = ok ? (p.B + (long)s * row_stride + (long)j * 32 + ec * 8) : p.B;
    cp_async16(sB + swzn<32>(s, ch), src, ok ? 16u : 0u);
  }
  cp_async_commit();

  // pair_row = jl * 8 + il -> jl = tid >> 3, il = tid & 7 (so warp's g=0..7 maps to 8 distinct swz128 bank groups!)
  if (tid < MT) {
    const int jl = tid >> 3, il = tid & 7, i = i0 + il, j = j0 + jl;
    float n = p.norm_const;
    if ((i < p.L) & (j < p.L) && p.norm != nullptr) n = p.norm[(long)i * p.L + j];
    sinv[tid] = 1.0f / (fmaxf(n, p.norm_min) + p.norm_add);
  }
  if (tid < CN) sbias[tid] = p.bias[n0 + tid];

  // Phase 2 warp mapping: 2 x 4 grid over [64 pairs x 128 channels] -> warp tile 32 x 32 (RM=2, RN=4)
  const int wm = warp & 1, wn = warp >> 1;
  float acc[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt_ = 0; nt_ < 4; ++nt_)
      acc[mt][nt_][0] = acc[mt][nt_][1] = acc[mt][nt_][2] = acc[mt][nt_][3] = 0.f;

  // Hoist Phase 2 ldmatrix base offsets
  const int p2_arow0 = wm * 32 + (lane & 15);
  const int p2_arow1 = p2_arow0 + 16;
  const int p2_ach_lo = lane >> 4;
  const int p2_brow0 = wn * 32 + (lane & 7) + ((lane >> 4) << 3);
  const int p2_brow1 = p2_brow0 + 16;
  const int p2_bch_lo = (lane >> 3) & 1;

  // Hoist Phase 1 B ldmatrix offsets
  const int bk_lane = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int b_ch0 = (warp << 2) + (lane >> 4);
  const int pair_row = (warp << 3) + g;  // jl = warp, il = g -> pair_row & 7 == g (0 bank conflicts in swz128!)

  const int ksteps = FIXED_KSTEPS > 0 ? FIXED_KSTEPS : ((p.S + 15) >> 4);
  cp_async_wait<0>();
  __syncthreads();

  // 2. Loop over kc = 0..15 (2 values of c per step -> 64 columns of Wo)
#pragma unroll 1
  for (int kc = 0; kc < 16; ++kc) {
    // Overlap L2-resident Wo[n0..n0+127, kc*64..(kc+1)*64] load with Phase 1 MMAs
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int u = it * NTHR + tid;
      const int n = u >> 3, pc = u & 7;
      cp_async16(sW + swz128(n, pc), p.wo + (long)(n0 + n) * 1024 + kc * 64 + pc * 8);
    }
    cp_async_commit();

    // Phase 1: Warp w owns jl = w (all 32 e values = 4 n8 tiles) and all 8 il x 2 cc = 16 rows (r = cc*8 + il)
    float o_acc[4][4];
#pragma unroll
    for (int np = 0; np < 4; ++np) o_acc[np][0] = o_acc[np][1] = o_acc[np][2] = o_acc[np][3] = 0.f;

    const int c_ch = kc >> 2, c_off = (kc & 3) << 2;
    const int a_ch = (g << 2) + c_ch;

    auto load_p1 = [&](int ks, uint32_t (&af)[4], uint32_t (&bf0)[4], uint32_t (&bf1)[4]) {
      const int s0 = ks * 16 + 2 * q;
      const uint32_t u0 = lds32(sA + swzA512(s0, a_ch) + c_off);
      const uint32_t u1 = lds32(sA + swzA512(s0 + 1, a_ch) + c_off);
      const uint32_t u2 = lds32(sA + swzA512(s0 + 8, a_ch) + c_off);
      const uint32_t u3 = lds32(sA + swzA512(s0 + 9, a_ch) + c_off);
      af[0] = __byte_perm(u0, u1, 0x5410);
      af[1] = __byte_perm(u0, u1, 0x7632);
      af[2] = __byte_perm(u2, u3, 0x5410);
      af[3] = __byte_perm(u2, u3, 0x7632);
      const int bk_row = ks * 16 + bk_lane;
      ldsm_x4_t(bf0, sB + swzn<32>(bk_row, b_ch0));
      ldsm_x4_t(bf1, sB + swzn<32>(bk_row, b_ch0 + 2));
    };

    uint32_t p1_af[2][4], p1_bf0[2][4], p1_bf1[2][4];
    load_p1(0, p1_af[0], p1_bf0[0], p1_bf1[0]);
    if constexpr (FIXED_KSTEPS > 0) {
#pragma unroll
      for (int ks = 0; ks < FIXED_KSTEPS; ++ks) {
        const int cur = ks & 1, nxt = cur ^ 1;
        if (ks + 1 < FIXED_KSTEPS) load_p1(ks + 1, p1_af[nxt], p1_bf0[nxt], p1_bf1[nxt]);
        mma16816(o_acc[0], p1_af[cur], p1_bf0[cur][0], p1_bf0[cur][1]);
        mma16816(o_acc[1], p1_af[cur], p1_bf0[cur][2], p1_bf0[cur][3]);
        mma16816(o_acc[2], p1_af[cur], p1_bf1[cur][0], p1_bf1[cur][1]);
        mma16816(o_acc[3], p1_af[cur], p1_bf1[cur][2], p1_bf1[cur][3]);
      }
    } else {
      for (int ks = 0; ks < ksteps; ++ks) {
        const int cur = ks & 1, nxt = cur ^ 1;
        if (ks + 1 < ksteps) load_p1(ks + 1, p1_af[nxt], p1_bf0[nxt], p1_bf1[nxt]);
        mma16816(o_acc[0], p1_af[cur], p1_bf0[cur][0], p1_bf0[cur][1]);
        mma16816(o_acc[1], p1_af[cur], p1_bf0[cur][2], p1_bf0[cur][3]);
        mma16816(o_acc[2], p1_af[cur], p1_bf1[cur][0], p1_bf1[cur][1]);
        mma16816(o_acc[3], p1_af[cur], p1_bf1[cur][2], p1_bf1[cur][3]);
      }
    }

    // Store O_c[64 pairs, 64 ce] in bf16 directly into swz128 sO: 0 bank conflicts!
#pragma unroll
    for (int nt_ = 0; nt_ < 4; ++nt_) {
      sts32(sO + swz128(pair_row, nt_) + (q << 2), pack_bf16(o_acc[nt_][0], o_acc[nt_][1]));
      sts32(sO + swz128(pair_row, 4 + nt_) + (q << 2), pack_bf16(o_acc[nt_][2], o_acc[nt_][3]));
    }

    cp_async_wait<0>();
    __syncthreads();

    // Phase 2: double-buffered fragments for acc[64, 128] += sO[64, 64] @ sW[128, 64]^T
    uint32_t af[2][2][4], bf[2][2][4];
    auto load_p2 = [&](int ks, int buf) {
      ldsm_x4(af[buf][0], sO + swz128(p2_arow0, 2 * ks + p2_ach_lo));
      ldsm_x4(af[buf][1], sO + swz128(p2_arow1, 2 * ks + p2_ach_lo));
      ldsm_x4(bf[buf][0], sW + swz128(p2_brow0, 2 * ks + p2_bch_lo));
      ldsm_x4(bf[buf][1], sW + swz128(p2_brow1, 2 * ks + p2_bch_lo));
    };
    load_p2(0, 0);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cur = ks & 1, nxt = cur ^ 1;
      if (ks + 1 < 4) load_p2(ks + 1, nxt);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(acc[mt][2 * np], af[cur][mt], bf[cur][np][0], bf[cur][np][1]);
          mma16816(acc[mt][2 * np + 1], af[cur][mt], bf[cur][np][2], bf[cur][np][3]);
        }
      }
    }
    __syncthreads();
  }

  // 3. Epilogue: / n_ij, + bias, pack bf16 into sbase (16 KB, reuses dead sA), add residual, stg128
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
    const float i0v = sinv[r0], i1v = sinv[r1];
#pragma unroll
    for (int nt_ = 0; nt_ < 4; ++nt_) {
      const int col = wn * 32 + nt_ * 8 + 2 * q;
      const float b0 = sbias[col], b1 = sbias[col + 1];
      float v00, v01, v10, v11;
      if (p.norm_first) {
        v00 = fmaf(acc[mt][nt_][0], i0v, b0); v01 = fmaf(acc[mt][nt_][1], i0v, b1);
        v10 = fmaf(acc[mt][nt_][2], i1v, b0); v11 = fmaf(acc[mt][nt_][3], i1v, b1);
      } else {
        v00 = (acc[mt][nt_][0] + b0) * i0v; v01 = (acc[mt][nt_][1] + b1) * i0v;
        v10 = (acc[mt][nt_][2] + b0) * i1v; v11 = (acc[mt][nt_][3] + b1) * i1v;
      }
      sts32(sbase + swzn<16>(r0, col >> 3) + (col & 7) * 2, pack_bf16(v00, v01));
      sts32(sbase + swzn<16>(r1, col >> 3) + (col & 7) * 2, pack_bf16(v10, v11));
    }
  }
  __syncthreads();

  // Store coalesced along j (inner) and ch (fastest): iterate il = 0..7, jl = 0..7 -> row = jl*8 + il
#pragma unroll 4
  for (int u = tid; u < MT * 16; u += NTHR) {
    const int p_idx = u >> 4, ch = u & 15;
    const int il = p_idx >> 3, jl = p_idx & 7;
    const int row = (jl << 3) + il;
    const int i = i0 + il, j = j0 + jl;
    if ((i < p.L) & (j < p.L)) {
      uint4 v = lds128(sbase + swzn<16>(row, ch));
      const long off = ((long)i * p.L + j) * p.cz + n0 + ch * 8;
      if (p.residual != nullptr) {
        const uint4 r = ldg128(p.residual + off);
        v.x = add_bf16x2(v.x, r.x); v.y = add_bf16x2(v.y, r.y); v.z = add_bf16x2(v.z, r.z); v.w = add_bf16x2(v.w, r.w);
      }
      stg128(p.out + off, v);
    }
  }
}

template <int FIXED_KSTEPS>
void launch_fused_k(const FusedOpmParams& p, dim3 grid, int smem_bytes, cudaStream_t st) {
  static std::set<int> done;
  int dev = (int)at::cuda::current_device();
  if (done.insert(dev).second) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(opm_fused_fwd_sm86_kernel<FIXED_KSTEPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  }
  opm_fused_fwd_sm86_kernel<FIXED_KSTEPS><<<grid, 256, smem_bytes, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

torch::Tensor fused_fwd(torch::Tensor A, torch::Tensor B, torch::Tensor norm, double norm_const,
                        torch::Tensor wo, torch::Tensor bias, torch::Tensor residual,
                        int64_t norm_first, double norm_min, double norm_add) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.is_contiguous() && B.is_contiguous(), "A/B contiguous CUDA");
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 && B.scalar_type() == at::kBFloat16, "A/B bf16");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.sizes() == B.sizes(), "A/B [S, 32*L]");
  const int S = (int)A.size(0);
  const int L = (int)(A.size(1) / 32);
  const int CZ = (int)wo.size(0);
  TORCH_CHECK(S >= 1 && S <= 64 && A.size(1) == (int64_t)L * 32, "fused_fwd: 1 <= S <= 64, cols == 32*L");
  TORCH_CHECK(CZ % 128 == 0 && wo.is_contiguous() && wo.scalar_type() == at::kBFloat16 && wo.size(1) == 1024, "wo [CZ, 1024] bf16");
  TORCH_CHECK(bias.is_contiguous() && bias.scalar_type() == at::kFloat && bias.numel() == CZ, "bias [CZ] fp32");
  TORCH_CHECK(norm.numel() == 0 || (norm.is_cuda() && norm.is_contiguous() && norm.scalar_type() == at::kFloat && norm.numel() == (int64_t)L * L), "norm [L, L] fp32");
  TORCH_CHECK(residual.numel() == 0 || (residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 && residual.numel() == (int64_t)L * L * CZ), "residual");

  const at::cuda::CUDAGuard guard(A.device());
  auto out = at::empty({L, L, CZ}, A.options());
  FusedOpmParams p;
  p.A = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr());
  p.B = reinterpret_cast<const __nv_bfloat16*>(B.data_ptr());
  p.norm = norm.numel() ? norm.data_ptr<float>() : nullptr;
  p.wo = reinterpret_cast<const __nv_bfloat16*>(wo.data_ptr());
  p.bias = bias.data_ptr<float>();
  p.residual = residual.numel() ? reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()) : nullptr;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.S = S; p.L = L; p.cz = CZ; p.ntile = CZ / 128;
  p.norm_const = (float)norm_const; p.norm_first = (int)norm_first;
  p.norm_min = (float)norm_min; p.norm_add = (float)norm_add;

  constexpr int SMEM_BYTES = 64 * 256 * 2 + 64 * 256 * 2 + 64 * 64 * 2 + 128 * 64 * 2 + 64 * 4 + 128 * 4;
  static_assert(SMEM_BYTES == 90880 && SMEM_BYTES <= 101376, "fits sm_86 99 KB smem");
  dim3 grid(((L + 7) / 8) * p.ntile, (L + 7) / 8);
  auto st = at::cuda::getCurrentCUDAStream();
  const int ksteps = (S + 15) >> 4;
  if (ksteps == 4) launch_fused_k<4>(p, grid, SMEM_BYTES, st);
  else if (ksteps == 2) launch_fused_k<2>(p, grid, SMEM_BYTES, st);
  else launch_fused_k<0>(p, grid, SMEM_BYTES, st);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mm_fwd", &mm_fwd);
  m.def("fused_fwd", &fused_fwd);
}
