// Token DiT inference on H100 (sm_90a) at the widths the main row extension (token_dit_rows.cu) is not built for: the conditioning
// width 512 (OpenDDE-v2's token DiT) and the pair width 448 (Mol-1's diffusion pair). A separate extension, so the existing builds of
// token_dit_rows.cu / apb_rows.cu (H100 and B200) keep their sources and their content keys; only the shapes below enter here.
//
//   token_pack_vector   the block's live weight pack (as token_dit_rows.cu's token_pack_vector) for cond 384 / 512 / 768 and pair
//                       128 / 256 / 448 / 512
//   cond_rows           cn = LN(c), cc = c over 512 conditioning columns (the fp32 step's conditioning rows)
//   layernorm448_rows   out = LN(z) over 448 columns, no affine; ``perm``: rows in the H100 TF32 core's key order (the fp32 hoisted bias)
//   pair_bias448        bias[h, i, j] = Wf[h] . LN(pair[i, j]) over 448 channels, 16 heads, bf16 head-major, -neg on masked keys: ONE
//                       read of the pair (the bf16 hoisted bias)
//
// SPDX-License-Identifier: Apache-2.0
// The pair -> bias kernel (pair_bias_fwd_k and its helpers) is derived from kernels/augmented_attention/cuda/apb/apb_rows.cu
// (Apache-2.0, see licenses/THIRD_PARTY_NOTICES.md). Modified for FoldJet Engine: instantiated for a 448-wide pair with 16 heads, the
// inference form only (one pair, no row statistics / unmasked bias outputs, no padded planes).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

#include "token_dit_common.cuh"
#include "../../augmented_attention/cuda/key_len.cuh"

namespace {
using namespace tdr;
using bf = __nv_bfloat16;

void check_rows(const at::Tensor& t, const char* name, int64_t cols) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.stride(1) == 1, name, ": a CUDA [rows, cols] view with unit column stride");
  TORCH_CHECK(t.size(1) >= cols, name, ": needs ", cols, " columns");
  TORCH_CHECK(t.stride(0) % 4 == 0 && (reinterpret_cast<uintptr_t>(t.data_ptr()) % (4 * t.element_size())) == 0,
              name, ": rows must start on a ", 4 * t.element_size(), "-byte boundary");
  TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kBFloat16, name, ": fp32 or bf16");
}

#define TDW_DISPATCH(T, NAME, ...)                                                                   \
  [&] {                                                                                              \
    if ((T) == at::kFloat) { using NAME = float; return __VA_ARGS__(); }                             \
    using NAME = __nv_bfloat16; return __VA_ARGS__();                                                \
  }()

template <typename C> auto ptr(const at::Tensor& t) { return reinterpret_cast<C*>(t.data_ptr()); }

// ------------------------------------------------------------------------------------------------ the weight pack
// The pack of token_dit_rows.cu (token_pack_vector_kernel): the same 13 outputs, the same statements per element; DC a template argument
// (constant divisions), the pair width any multiple of 4 (only the to_bias x ln_pair product reads it).
struct TokenPack {
  const void* src[25]; bool fp32[25];
  void* dst[13]; int size[13]; int blocks[13];
  int D, DC, H, HH; float qs; bool qk; bool out_fp32;
  int DP;
};
__device__ __forceinline__ float4 pack_read4(const TokenPack& p, int j, int i) {
  return p.fp32[j] ? V4<float>::load(static_cast<const float*>(p.src[j]) + i)
                  : V4<__nv_bfloat16>::load(static_cast<const __nv_bfloat16*>(p.src[j]) + i);
}
__device__ __forceinline__ float4 pack_mul4(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 pack_scale4(float4 a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }

template <int D, int DC>
__global__ void token_pack_vector_kernel(TokenPack p) {
  int block = blockIdx.x, out = 0;
  for (; out < 13; ++out) { if (block < p.blocks[out]) break; block -= p.blocks[out]; }
  if (out == 13) return;
  const int i = (block * 256 + threadIdx.x) * 4;
  if (i >= p.size[out]) return;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (out == 0) {
    const int s = i / (D * DC), j = i % (D * DC), c = i % DC;
    const int w = s == 0 ? 7 : s == 1 ? 9 : s == 2 ? 15 : 17;
    v = pack_mul4(pack_read4(p, w, j), pack_read4(p, s < 2 ? 6 : 14, c));
  } else if (out == 1) {
    const int s = i / D;
    if (s == 0 || s == 2) v = pack_read4(p, s == 0 ? 8 : 16, i % D);
  } else if (out == 2) v = pack_read4(p, i / (D * DC) == 0 ? 10 : 18, i % (D * DC));
  else if (out == 3) v = pack_read4(p, i / D == 0 ? 11 : 19, i % D);
  else if (out == 4) v = pack_scale4(pack_mul4(pack_read4(p, 13, i), pack_read4(p, 12, i % p.DP)), 1.4426950408889634f);
  else if (out == 5) {
    const int s = i / (D * D), w = s == 0 ? 0 : s == 1 ? 2 : s == 2 ? (p.out_fp32 ? 4 : 3) : (p.out_fp32 ? 3 : 4);
    v = pack_read4(p, w, i % (D * D));
    if (s == 0 && !p.qk) v = pack_scale4(v, p.qs);
  } else if (out == 6) { if (i < D) v = pack_scale4(pack_read4(p, 1, i), p.qk ? 1.f : p.qs); }
  else if (out == 7) v = pack_read4(p, 5, i);
  else if (out == 8) v = pack_read4(p, i / (p.HH * D) == 0 ? 20 : 21, i % (p.HH * D));
  else if (out == 9) v = pack_read4(p, 22, i);
  else if (out == 10) v = pack_scale4(pack_read4(p, 23, i), p.qs);
  else if (out == 11) v = pack_read4(p, 24, i);
  else {
    const int row = i / D, col = i % D, g = row / 256, r = row % 256;
    v = pack_read4(p, r < 128 ? 20 : 21, (g * 128 + r % 128) * D + col);
  }
  if (p.out_fp32 || out == 10 || out == 11) V4<float>::store(static_cast<float*>(p.dst[out]) + i, v);
  else V4<__nv_bfloat16>::store(static_cast<__nv_bfloat16*>(p.dst[out]) + i, v);
}

template <int D>
cudaKernel_t pack_fn_d(int DC) {
  cudaKernel_t k;
  if (DC == 384) C10_CUDA_CHECK(cudaGetKernel(&k, token_pack_vector_kernel<D, 384>));
  else if (DC == 512) C10_CUDA_CHECK(cudaGetKernel(&k, token_pack_vector_kernel<D, 512>));
  else C10_CUDA_CHECK(cudaGetKernel(&k, token_pack_vector_kernel<D, 768>));
  return k;
}

std::vector<at::Tensor> token_pack_vector(std::vector<at::Tensor> weights, int64_t heads, bool qk, double qs, bool out_fp32) {
  TORCH_CHECK(weights.size() == (qk ? 25 : 23), "token DiT leaf count");
  const at::cuda::CUDAGuard guard(weights[0].device());
  const int D = weights[0].size(1), DC = weights[6].numel(), HH = weights[20].size(0), DP = weights[12].numel();
  TORCH_CHECK(DC == 384 || DC == 512 || DC == 768, "Hopper token pack (wide): cond width 384, 512 or 768");
  TORCH_CHECK((DP == 128 || DP == 256 || DP == 448 || DP == 512) && weights[13].numel() == heads * DP,
              "Hopper token pack (wide): pair width 128, 256, 448 or 512");
  TORCH_CHECK(((D == 768 && (heads == 12 || heads == 16 || heads == 24)) || (D == 1024 && heads == 16)) && HH % 128 == 0,
              "Hopper token pack requires 768 x (12, 16, 24 heads) or 1024 x 16 heads, hidden multiple of 128");
  TokenPack p{}; p.D = D; p.DC = DC; p.H = heads; p.HH = HH; p.qs = qs; p.qk = qk; p.out_fp32 = out_fp32; p.DP = DP;
  for (int j = 0; j < (int)weights.size(); ++j) {
    const auto& t = weights[j];
    TORCH_CHECK(t.device() == weights[0].device() && t.is_contiguous()
      && (t.scalar_type() == at::kFloat || t.scalar_type() == at::kBFloat16), "token pack leaf dtype/device/layout");
    p.src[j] = t.data_ptr(); p.fp32[j] = t.scalar_type() == at::kFloat;
  }
  std::vector<std::vector<int64_t>> shapes = {{4 * D, DC}, {4 * D}, {2 * D, DC}, {2 * D}, {heads, DP}, {4 * D, D}, {4 * D}, {D, D},
      {out_fp32 ? 2 * HH : 0, D}, {D, HH}, {qk ? D / heads : 0}, {qk ? D / heads : 0}, {out_fp32 ? 0 : 2 * HH, D}};
  std::vector<at::Tensor> outputs; int blocks = 0;
  for (int j = 0; j < 13; ++j) {
    if ((j == 7 && p.fp32[5] == out_fp32) || (j == 9 && p.fp32[22] == out_fp32)) {
      outputs.push_back(weights[j == 7 ? 5 : 22]);
      continue;
    }
    outputs.push_back(at::empty(shapes[j], weights[0].options().dtype(out_fp32 || j == 10 || j == 11 ? at::kFloat : at::kBFloat16)));
    TORCH_CHECK(outputs.back().numel() <= 2147483647, "token pack requires 32-bit buffer offsets");
    p.dst[j] = outputs.back().data_ptr(); p.size[j] = outputs.back().numel(); p.blocks[j] = (p.size[j] + 1023) / 1024; blocks += p.blocks[j];
  }
  cudaKernel_t kernel = D == 768 ? pack_fn_d<768>(DC) : pack_fn_d<1024>(DC);
  void* args[] = {&p};
  C10_CUDA_CHECK(cudaLaunchKernel((void*)kernel, dim3(blocks), dim3(256), args, 0, at::cuda::getCurrentCUDAStream()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return outputs;
}

// ------------------------------------------------------------------------------------------------ the conditioning rows (fp32 step)
// cn = LN(c) and cc = c in the GEMM dtype over DC = 512 columns: one warp per row, a lane owning DC / 32 columns (token_dit_rows.cu's
// cond_rows_kernel at this width).
template <int DC, typename CT, typename OT>
__global__ void __launch_bounds__(256) cond_rows_kernel(const CT* __restrict__ C, long sc, OT* __restrict__ CN, OT* __restrict__ CC,
    int L, float eps) {
  constexpr int NV = DC / 128;
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= L) return;
  float4 v[NV];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    v[i] = V4<CT>::load(C + row * sc + (i * 32 + lane) * 4);
    V4<OT>::store(CC + (long)row * DC + (i * 32 + lane) * 4, v[i]);
    s += v[i].x + v[i].y + v[i].z + v[i].w;
  }
  const float mean = warp_sum(s) / (float)DC;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
    q += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
  }
  const float rstd = rsqrtf(warp_sum(q) / (float)DC + eps);
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const int col = (i * 32 + lane) * 4;
    V4<OT>::store(CN + (long)row * DC + col, make_float4(v[i].x * rstd, v[i].y * rstd, v[i].z * rstd, v[i].w * rstd));
  }
}

void cond_rows(at::Tensor c, at::Tensor cn, at::Tensor cc, double eps) {
  const int64_t L = c.size(0), DC = c.size(1);
  TORCH_CHECK(DC == 512, "cond_rows (wide): [L, 512]");
  check_rows(c, "cond_rows c", DC);
  TORCH_CHECK(cn.is_contiguous() && cc.is_contiguous() && cn.sizes() == c.sizes() && cc.sizes() == c.sizes()
              && cn.scalar_type() == cc.scalar_type(), "cond_rows (wide): cn / cc [L, 512]");
  const at::cuda::CUDAGuard g(c.device());
  TDW_DISPATCH(c.scalar_type(), CT, [&] {
    TDW_DISPATCH(cn.scalar_type(), OT, [&] {
      cond_rows_kernel<512, CT, OT><<<(unsigned)((L + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
          ptr<const CT>(c), c.stride(0), ptr<OT>(cn), ptr<OT>(cc), (int)L, (float)eps);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------------------ 448-wide LayerNorm rows
// out = LN(z) over C = 448 columns (112 float4), no affine: one warp per row, lane l on float4 l, l + 32, l + 64 and (lanes < 16) l + 96;
// 8 rows per block. PERM: row r lands at the position of its key in the H100 TF32 core's order (as layernorm_rows_kernel's).
template <typename ZT, typename OT>
__global__ void __launch_bounds__(256) layernorm448_rows_kernel(const ZT* __restrict__ Z, OT* __restrict__ OUT, long R, long sz, float eps,
                                                                bool perm) {
  constexpr int C = 448, K = 4;
  const long row = (long)blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= R) return;
  const bool tail = lane < 16;
  float4 z[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    z[k] = (k < 3 || tail) ? V4<ZT>::load(Z + row * sz + k * 128 + lane * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    s += z[k].x + z[k].y + z[k].z + z[k].w;
  }
  const float mean = warp_sum(s) / (float)C;
  float q = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    if (k < 3 || tail) {
      z[k].x -= mean; z[k].y -= mean; z[k].z -= mean; z[k].w -= mean;
      q += z[k].x * z[k].x + z[k].y * z[k].y + z[k].z * z[k].z + z[k].w * z[k].w;
    }
  }
  const float rstd = rsqrtf(warp_sum(q) / (float)C + eps);
  const long orow = perm ? row - (row & 7) + 2 * (row & 3) + ((row >> 2) & 1) : row;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    if (k < 3 || tail) {
      z[k].x *= rstd; z[k].y *= rstd; z[k].z *= rstd; z[k].w *= rstd;
      V4<OT>::store(OUT + orow * C + k * 128 + lane * 4, z[k]);
    }
  }
}

void layernorm448_rows(at::Tensor z, at::Tensor out, double eps, bool perm) {
  const int64_t R = z.size(0), C = z.size(1);
  TORCH_CHECK(C == 448 && out.is_contiguous() && out.size(1) == C && out.size(0) == R, "layernorm448_rows: [R, 448]");
  TORCH_CHECK(!perm || R % 8 == 0, "layernorm448_rows: perm needs a multiple of 8 rows");
  check_rows(z, "z", C);
  const at::cuda::CUDAGuard g(z.device());
  TDW_DISPATCH(z.scalar_type(), ZT, [&] {
    TDW_DISPATCH(out.scalar_type(), OT, [&] {
      layernorm448_rows_kernel<ZT, OT><<<(unsigned)((R + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
          ptr<const ZT>(z), ptr<OT>(out), R, z.stride(0), (float)eps, perm);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------------------ pair -> bias (bf16, 448 channels)
// apb_rows.cu's pair_bias_fwd_k (see there for the scheme): persistent, a block walks tiles of TR consecutive keys of one query row
// (one bulk copy each, three stages); a warp takes 16 rows, the projection on mma.sync over the raw bf16 words with the LayerNorm folded
// in (Wf . LN(x) = rstd (Wf . x - mean sum_c Wf)), the row statistics from the tensor cores too (gram_step). 448 = 14 x 32 columns: the
// same fragment map as the 384 / 512 builds (k step s = 2 u + h over u < 14).
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float2 unpack2(uint32_t u) {
  __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&u);
  return __bfloat1622float2(v);
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ void gram_step(float (&g0)[4], float (&g1)[4], float (&cs)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  constexpr uint32_t ONES = 0x3F803F80u;  // bf16 (1, 1)
  mma16816(g0, a0, a1, a2, a3, a0, a2);
  mma16816(g1, a0, a1, a2, a3, a1, a3);
  mma16816(cs, a0, a1, a2, a3, ONES, ONES);
}
template <int DPW>
__device__ __forceinline__ void gram_stats(const float (&g0)[4], const float (&g1)[4], const float (&cs)[4], float eps, float& mu0,
                                           float& rs0, float& mu1, float& rs1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, src = 4 * g + (g >> 1);
  const float s0 = __shfl_sync(0xffffffffu, (g & 1) ? g0[1] : g0[0], src), s1 = __shfl_sync(0xffffffffu, (g & 1) ? g1[3] : g1[2], src);
  mu0 = cs[0] * (1.f / DPW); mu1 = cs[2] * (1.f / DPW);
  rs0 = rsqrtf(fmaxf(s0 * (1.f / DPW) - mu0 * mu0, 0.f) + eps);
  rs1 = rsqrtf(fmaxf(s1 * (1.f / DPW) - mu1 * mu1, 0.f) + eps);
}
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n)); }
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra.uni W%=;\n }"
               ::"r"(su32(b)), "r"(parity) : "memory");
}

template <int DPW> constexpr int fwd_rows() { return DPW > 256 ? 64 : 128; }
template <int DPW> constexpr int fwd_warps() { return fwd_rows<DPW>() / 16; }
template <int DPW> constexpr int fwd_stages() { return 3; }
template <int DPW> constexpr int fwd_tile() { return fwd_rows<DPW>() * DPW * 2; }
template <int NH> constexpr int nhp() { return (NH + 7) / 8 * 8; }
template <int NH, int DPW> constexpr int fwd_smem() { return fwd_stages<DPW>() * fwd_tile<DPW>() + 2 * nhp<NH>() * (128 + 4) * 4 + fwd_stages<DPW>() * 8; }

template <int NT8, int NH, int DPW>
__device__ __forceinline__ void wf_frags(const bf* W, uint32_t (&b)[NT8][DPW / 16][2], float (&sw0)[NT8], float (&sw1)[NT8]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    float sw = 0.f;
#pragma unroll
    for (int s = 0; s < DPW / 16; ++s) {
      const bool live = g + 8 * nt < NH;
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(W + (live ? g + 8 * nt : 0) * DPW + 32 * (s >> 1) + 8 * q + 4 * (s & 1));
      b[nt][s][0] = live ? wp[0] : 0u; b[nt][s][1] = live ? wp[1] : 0u;
      const float2 u = unpack2(b[nt][s][0]), v = unpack2(b[nt][s][1]);
      sw += u.x + u.y + v.x + v.y;
    }
    sw = quad_sum(sw);
    sw0[nt] = __shfl_sync(0xffffffffu, sw, 8 * q); sw1[nt] = __shfl_sync(0xffffffffu, sw, 8 * q + 4);
  }
}

template <int NH, int DPW>
__global__ void __launch_bounds__(32 * fwd_warps<DPW>()) pair_bias_fwd_k(const bf* __restrict__ Z, const bf* __restrict__ W,
    const bool* __restrict__ MASK, bf* __restrict__ OUT, int L, float eps, float neg) {
  constexpr int NT8 = nhp<NH>() / 8, NHP = nhp<NH>(), NSF = fwd_stages<DPW>(), FT = fwd_tile<DPW>(), UU = DPW / 32;
  constexpr int TR = fwd_rows<DPW>(), NTH = 32 * fwd_warps<DPW>(), TC = TR / 8;
  extern __shared__ __align__(128) uint8_t smem[];
  float (*out_s)[NHP][128 + 4] = reinterpret_cast<float (*)[NHP][128 + 4]>(smem + NSF * FT);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NSF * FT + 2 * NHP * (128 + 4) * 4);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int ntj = (L + TR - 1) / TR;
  const long ntiles = (long)L * ntj;
  // a tile past the last attended key (a padded tail) is written neg without loading its pair rows (the same bits)
  __shared__ int klen_s;
  const bool skip_dead = MASK != nullptr;
  auto dead_tile = [&](long n, int j0) { return skip_dead && n >= NSF && j0 >= klen_s; };
  auto issue = [&](long n) {
    const long t = blockIdx.x + n * gridDim.x;
    if (t >= ntiles) return;
    const int i = (int)(t / ntj), j0 = (int)(t % ntj) * TR, rows = min(TR, L - j0);
    uint64_t* fb = &full[n % NSF];
    if (dead_tile(n, j0)) { mbar_expect_tx(fb, 0); return; }
    mbar_expect_tx(fb, (uint32_t)rows * DPW * 2);
    bulk_g2s(smem + (n % NSF) * FT, Z + ((long)i * L + j0) * DPW, (uint32_t)rows * DPW * 2, fb);
  };
  if (threadIdx.x == 0) {
    for (int k = 0; k < NSF; ++k) mbar_init(&full[k], 1);
    mbar_fence_init();
  }
  __syncthreads();
  if (threadIdx.x == 0)
    for (int k = 0; k < NSF; ++k) issue(k);
  if (skip_dead && warp == 0) {
    const int kl = warp_key_len(reinterpret_cast<const uint8_t*>(MASK), L);
    if (lane == 0) klen_s = kl;
  }
  uint32_t b[NT8][DPW / 16][2];
  float sw0[NT8], sw1[NT8];
  wf_frags<NT8, NH, DPW>(W, b, sw0, sw1);
  for (long n = 0;; ++n) {
    const long t = blockIdx.x + n * gridDim.x;
    if (t >= ntiles) break;
    const int i = (int)(t / ntj), j0 = (int)(t % ntj) * TR, rows = min(TR, L - j0), st = (int)(n % NSF);
    mbar_wait(&full[st], (uint32_t)((n / NSF) & 1));
    const bool dead = dead_tile(n, j0);
    const uint8_t* tile = smem + st * FT;
    float (*os)[128 + 4] = out_s[n & 1];
    const int rb = warp * 16;
    if (!dead && rb < rows) {
      float c[NT8][4] = {}, g0[4] = {}, g1[4] = {}, cs[4] = {};
#pragma unroll
      for (int u = 0; u < UU; ++u) {
        const uint4 r0 = *reinterpret_cast<const uint4*>(tile + (rb + g) * DPW * 2 + 64 * u + 16 * q);
        const uint4 r1 = *reinterpret_cast<const uint4*>(tile + (rb + g + 8) * DPW * 2 + 64 * u + 16 * q);
        const uint32_t u0[4] = {r0.x, r0.y, r0.z, r0.w}, u1[4] = {r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int nt = 0; nt < NT8; ++nt)
            mma16816(c[nt], u0[2 * h], u1[2 * h], u0[2 * h + 1], u1[2 * h + 1], b[nt][2 * u + h][0], b[nt][2 * u + h][1]);
          gram_step(g0, g1, cs, u0[2 * h], u1[2 * h], u0[2 * h + 1], u1[2 * h + 1]);
        }
      }
      float m0, rs0, m1, rs1;
      gram_stats<DPW>(g0, g1, cs, eps, m0, rs0, m1, rs1);
      const int jl = rb + g;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int h0 = 2 * q + 8 * nt;
        os[h0][jl] = rs0 * (c[nt][0] - m0 * sw0[nt]); os[h0 + 1][jl] = rs0 * (c[nt][1] - m0 * sw1[nt]);
        os[h0][jl + 8] = rs1 * (c[nt][2] - m1 * sw0[nt]); os[h0 + 1][jl + 8] = rs1 * (c[nt][3] - m1 * sw1[nt]);
      }
    }
    __syncthreads();  // the stage is read; out_s[n & 1] written
    if (threadIdx.x == 0) issue(n + NSF);
    for (int task = threadIdx.x; task < NH * TC; task += NTH) {  // (head, 8 keys) per task: 16-B stores
      const int h = task / TC, ch = task % TC, j = j0 + ch * 8;
      if (ch * 8 >= rows) continue;
      bf* dst = OUT + ((long)h * L + i) * L + j;
      if (dead) {
        const uint32_t nn = pack2(neg, neg);
        *reinterpret_cast<uint4*>(dst) = make_uint4(nn, nn, nn, nn);
        continue;
      }
      uint32_t o[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float a = os[h][ch * 8 + 2 * e], c1 = os[h][ch * 8 + 2 * e + 1];
        if (MASK) { if (!MASK[j + 2 * e]) a = neg; if (!MASK[j + 2 * e + 1]) c1 = neg; }
        o[e] = pack2(a, c1);
      }
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

// pair [L L, 448] bf16 contiguous, wf [16, 448] bf16 (ln_pair.weight and log2 e folded in), mask [L] bool or none, out [16, L, L] bf16;
// L a multiple of 16
void pair_bias448(at::Tensor z, at::Tensor w, c10::optional<at::Tensor> mask, at::Tensor out, int64_t L, double eps, double neg) {
  constexpr int NH = 16, DPW = 448;
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == at::kBFloat16 && z.is_contiguous() && z.numel() == L * L * DPW, "pair_bias448: pair [L L, 448] bf16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(z.data_ptr()) % 16 == 0, "pair_bias448: 16-byte aligned pair");
  TORCH_CHECK(w.scalar_type() == at::kBFloat16 && w.is_contiguous() && w.dim() == 2 && w.size(0) == NH && w.size(1) == DPW, "pair_bias448: wf [16, 448] bf16");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == NH * L * L, "pair_bias448: out [16, L, L] bf16");
  TORCH_CHECK(L % 16 == 0, "pair_bias448: L a multiple of 16");
  const bool* mp = nullptr;
  if (mask) {
    TORCH_CHECK(mask->scalar_type() == at::kBool && mask->is_contiguous() && mask->numel() == L, "pair_bias448: mask [L] bool");
    mp = mask->data_ptr<bool>();
  }
  const at::cuda::CUDAGuard gd(z.device());
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pair_bias_fwd_k<NH, DPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, fwd_smem<NH, DPW>()));
    attr = true;
  }
  constexpr int TR = fwd_rows<DPW>();
  const long ntiles = L * ((L + TR - 1) / TR);
  int nsm = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, z.get_device()));
  pair_bias_fwd_k<NH, DPW><<<(unsigned)std::min<long>(nsm, ntiles), 32 * fwd_warps<DPW>(), fwd_smem<NH, DPW>(),
                             at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf*>(z.data_ptr()), reinterpret_cast<const bf*>(w.data_ptr()), mp, reinterpret_cast<bf*>(out.data_ptr()),
      (int)L, (float)eps, (float)neg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("token_pack_vector", &token_pack_vector);
  m.def("cond_rows_cuda", &cond_rows);
  m.def("layernorm448_rows", &layernorm448_rows);
  m.def("pair_bias448", &pair_bias448);
}
