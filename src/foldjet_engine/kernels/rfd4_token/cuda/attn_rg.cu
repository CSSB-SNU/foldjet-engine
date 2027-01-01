// attn_rg.cu -- the ragged-extent inference forward of tok.cu's pair-bias attention core (attn_core.cuh), H100.
//
// The trunk of a design runs at its own token extent N (a multiple of 16, not of 64): the query tiles, the key tiles and the bias are N x N,
// the last 64-row tile is partly past N. Rows past N are zero-filled on load (cp.async src-size 0), key columns past N get a -inf logit (exactly
// zero probability), and nothing is stored for a query row past N. Same arithmetic per valid element as k_attn_fwd (mma.sync m16n8k16, fp32
// accumulation, online softmax over 64-key blocks, sigmoid gate), no lse / O (inference only). One more kernel, an additive route: tok.cu and
// attn_core.cuh are untouched, so the 64-multiple cases keep their kernel and bits.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

constexpr float LOG2E = 1.4426950408889634f;
DEVI float sigm(float a) { return __fdividef(1.f, 1.f + __expf(-a)); }

#include "attn_core.cuh"

DEVI void cp16z(uint32_t s, const void* g, bool valid) {
  const int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(sz));
}
// 64 x 64 tile whose rows r with row0 + r >= n are zero-filled
template <int NT>
DEVI void load_tile_rg(uint32_t s, const bf16* g, int ld, int row0, int n) {
#pragma unroll
  for (int i = 0; i < 512 / NT; i++) {
    const int id = threadIdx.x + NT * i, r = id >> 3, ch = id & 7;
    const bool ok = row0 + r < n;
    cp16z(s + swz(r, ch * 8), g + (size_t)(ok ? r : 0) * ld + ch * 8, ok);
  }
}

// grid (ceil(N / 64), H, B), 128 * KS threads; QK [B N, 2D] (qn | kn), P [B N, 4D] (v at 2D, g at 3D), bias [B, H, N, N], OG [B N, D].
template <int NB, int KS, class BT>
__global__ void __launch_bounds__(128 * KS) k_attn_fwd_rg(const bf16* __restrict__ QK, const bf16* __restrict__ P, const BT* __restrict__ bias,
                                                         bf16* __restrict__ OG, int N, int H, float sl2) {
  const int qt = blockIdx.x, h = blockIdx.y, b = blockIdx.z, D = H * 64;
  static_assert(NB % KS == 0, "key split");
  const int w = (threadIdx.x >> 5) & 3, kh = threadIdx.x >> 7, l = threadIdx.x & 31;
  extern __shared__ __align__(1024) uint8_t sm[];
#ifdef RFD4_SM86
  constexpr int STAGES = NB < 2 ? NB : 2;
  const uint32_t sQ = smem_u32(sm), sK = sQ + 8192, sV = sK + STAGES * 8192;
  const size_t rb = (size_t)b * N;
  load_tile_rg<128 * KS>(sQ, QK + (rb + qt * 64) * 2 * D + h * 64, 2 * D, qt * 64, N);
  load_tile_rg<128 * KS>(sK, QK + rb * 2 * D + D + h * 64, 2 * D, 0, N);
  load_tile_rg<128 * KS>(sV, P + rb * 4 * D + 2 * D + h * 64, 4 * D, 0, N);
  cp_commit();
  if constexpr (NB > 1) {
    load_tile_rg<128 * KS>(sK + 8192, QK + (rb + 64) * 2 * D + D + h * 64, 2 * D, 64, N);
    load_tile_rg<128 * KS>(sV + 8192, P + (rb + 64) * 4 * D + 2 * D + h * 64, 4 * D, 64, N);
    cp_commit();
  }
#else
  const uint32_t sQ = smem_u32(sm), sK = sQ + 8192, sV = sK + NB * 8192;
  const size_t rb = (size_t)b * N;
  load_tile_rg<128 * KS>(sQ, QK + (rb + qt * 64) * 2 * D + h * 64, 2 * D, qt * 64, N);
#pragma unroll
  for (int j = 0; j < NB; j++) {
    load_tile_rg<128 * KS>(sK + j * 8192, QK + (rb + j * 64) * 2 * D + D + h * 64, 2 * D, j * 64, N);
    load_tile_rg<128 * KS>(sV + j * 8192, P + (rb + j * 64) * 4 * D + 2 * D + h * 64, 4 * D, j * 64, N);
    cp_commit();
  }
#endif
  const int q0 = qt * 64 + w * 16 + (l >> 2);            // this thread's rows q0, q0 + 8
  const bool qv0 = q0 < N, qv1 = q0 + 8 < N;
  const BT* brow = bias + (((size_t)b * H + h) * N + (qv0 ? q0 : 0)) * N + (l & 3) * 2;
  const BT* brow1 = bias + (((size_t)b * H + h) * N + (qv1 ? q0 + 8 : 0)) * N + (l & 3) * 2;
  float mx[2] = {-1e30f, -1e30f}, ls[2] = {0.f, 0.f}, acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t qf[4][4];
#pragma unroll
  for (int it = 0; it < NB / KS; it++) {
    const int j = it * KS + kh;
#ifdef RFD4_SM86
    const int st = j & 1;
#else
    const int st = j;
#endif
    using BP = typename BiasPair<BT>::type;
    BP bb[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const int col = j * 64 + nt * 8;
      if (col + (l & 3) * 2 < N) {            // a key column pair is whole in or out (N and the column are even)
        bb[nt][0] = __ldg(reinterpret_cast<const BP*>(brow + col));
        bb[nt][1] = __ldg(reinterpret_cast<const BP*>(brow1 + col));
      } else {
        bb[nt][0] = BP{}; bb[nt][1] = BP{};
      }
    }
#ifdef RFD4_SM86
    if (j + 1 < NB) cp_wait<1>(); else cp_wait<0>();
#else
    cp_wait_dyn(NB - KS * (it + 1));
#endif
    __syncthreads();
    if (it == 0) {
#pragma unroll
      for (int kk = 0; kk < 4; kk++) lda(qf[kk], sQ, w * 16, kk * 16);
    }
    float s[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t bf[4];
        ldb_nk(bf, sK + st * 8192, np * 16, kk * 16);
        mma(s[2 * np], qf[kk], bf[0], bf[1]);
        mma(s[2 * np + 1], qf[kk], bf[2], bf[3]);
      }
    float bm[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      float2 b0 = bias2(bb[nt][0]), b1 = bias2(bb[nt][1]);
      s[nt][0] = s[nt][0] * sl2 + b0.x * LOG2E; s[nt][1] = s[nt][1] * sl2 + b0.y * LOG2E;
      s[nt][2] = s[nt][2] * sl2 + b1.x * LOG2E; s[nt][3] = s[nt][3] * sl2 + b1.y * LOG2E;
      if (j * 64 + nt * 8 + (l & 3) * 2 >= N) { s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = -INFINITY; }
      bm[0] = fmaxf(bm[0], fmaxf(s[nt][0], s[nt][1])); bm[1] = fmaxf(bm[1], fmaxf(s[nt][2], s[nt][3]));
    }
    float al[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 1));
      bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 2));
      float mn = fmaxf(mx[r], bm[r]);
      al[r] = ex2(mx[r] - mn);
      mx[r] = mn;
      ls[r] *= al[r];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[i][0] *= al[0]; acc[i][1] *= al[0]; acc[i][2] *= al[1]; acc[i][3] *= al[1]; }
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = ex2(s[nt][0] - mx[0]); s[nt][1] = ex2(s[nt][1] - mx[0]);
      s[nt][2] = ex2(s[nt][2] - mx[1]); s[nt][3] = ex2(s[nt][3] - mx[1]);
      ls[0] += s[nt][0] + s[nt][1]; ls[1] += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                       pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int dp = 0; dp < 4; dp++) {
        uint32_t bf[4];
        ldb_kn(bf, sV + st * 8192, kk * 16, dp * 16);
        mma(acc[2 * dp], a, bf[0], bf[1]);
        mma(acc[2 * dp + 1], a, bf[2], bf[3]);
      }
    }
#ifdef RFD4_SM86
    if (j + 2 < NB) {
      __syncthreads();
      load_tile_rg<128 * KS>(sK + st * 8192, QK + (rb + (j + 2) * 64) * 2 * D + D + h * 64, 2 * D, (j + 2) * 64, N);
      load_tile_rg<128 * KS>(sV + st * 8192, P + (rb + (j + 2) * 64) * 4 * D + 2 * D + h * 64, 4 * D, (j + 2) * 64, N);
      cp_commit();
    }
#endif
  }
  if (KS == 2) {          // merge the key halves: the upper warps hand (m, l, acc) to the lower ones
    float* mg = reinterpret_cast<float*>(sm + 8192 + 2 * NB * 8192) + (w * 32 + l) * 36;
    if (kh) {
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) mg[i * 4 + k] = acc[i][k];
      mg[32] = mx[0]; mg[33] = mx[1]; mg[34] = ls[0]; mg[35] = ls[1];
    }
    __syncthreads();
    if (kh) return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const float mo = mg[32 + r], mn = fmaxf(mx[r], mo), a0 = ex2(mx[r] - mn), a1 = ex2(mo - mn);
      mx[r] = mn;
      ls[r] = ls[r] * a0 + mg[34 + r] * a1;
#pragma unroll
      for (int i = 0; i < 8; i++) { acc[i][2 * r] = acc[i][2 * r] * a0 + mg[i * 4 + 2 * r] * a1; acc[i][2 * r + 1] = acc[i][2 * r + 1] * a0 + mg[i * 4 + 2 * r + 1] * a1; }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 1);
    ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 2);
  }
  const float inv[2] = {1.f / ls[0], 1.f / ls[1]};
#pragma unroll
  for (int r = 0; r < 2; r++) {
    if (!(r ? qv1 : qv0)) continue;
    const size_t row = rb + q0 + r * 8;
    const bf16* gp = P + row * 4 * D + 3 * D + h * 64 + (l & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      float o0 = acc[nt][2 * r] * inv[r], o1 = acc[nt][2 * r + 1] * inv[r];
      float2 g = unpack2(__ldg(reinterpret_cast<const unsigned int*>(gp + nt * 8)));
      const size_t off = row * D + h * 64 + nt * 8 + (l & 3) * 2;
      *reinterpret_cast<uint32_t*>(OG + off) = pack2(o0 * sigm(g.x), o1 * sigm(g.y));
    }
  }
}

#define S() at::cuda::getCurrentCUDAStream()
#define CBF(t) reinterpret_cast<const bf16*>((t).data_ptr())
#define BF(t) reinterpret_cast<bf16*>((t).data_ptr())

template <int NB, int KS, class BT>
static void launch(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor OG, int B, int H, int N) {
#ifdef RFD4_SM86
  constexpr int STAGES = NB < 2 ? NB : 2;
  const int smem = 8192 + 2 * STAGES * 8192;
#else
  const int smem = 8192 + 2 * NB * 8192 + (KS == 2 ? 4 * 32 * 36 * 4 : 0);
#endif
  auto k = k_attn_fwd_rg<NB, KS, BT>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<dim3(NB, H, B), 128 * KS, smem, S()>>>(CBF(QK), CBF(P), reinterpret_cast<const BT*>(bias.data_ptr()), BF(OG), N, H, 0.125f * LOG2E);
}
template <int NB, int KS>
static void launch_t(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor OG, int B, int H, int N) {
  if (bias.scalar_type() == at::kFloat) launch<NB, KS, float>(QK, P, bias, OG, B, H, N);
  else launch<NB, KS, bf16>(QK, P, bias, OG, B, H, N);
}
template <int NB>
static void launch_nb(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor OG, int B, int H, int N, int ks) {
#ifndef RFD4_SM86
  if constexpr (NB % 2 == 0) {
    if (ks == 2) { launch_t<NB, 2>(QK, P, bias, OG, B, H, N); return; }
  }
#endif
  launch_t<NB, 1>(QK, P, bias, OG, B, H, N);
}
// N a multiple of 16, at most 512; ks: key splits (1, or 2 when ceil(N / 64) is even)
void attn_fwd_rg(at::Tensor QK, at::Tensor P, at::Tensor bias, at::Tensor OG, int64_t ks) {
  const int B = bias.size(0), H = bias.size(1), N = bias.size(2);
  TORCH_CHECK(QK.size(1) == 2 * H * 64 && N % 16 == 0 && bias.is_contiguous() && bias.size(3) == N, "ragged attention: N % 16, bias [B, H, N, N]");
#define FW(nb) case nb: launch_nb<nb>(QK, P, bias, OG, B, H, N, (int)ks); break;
  switch ((N + 63) / 64) { FW(1) FW(2) FW(3) FW(4) FW(5) FW(6) FW(7) FW(8) default: TORCH_CHECK(false, "attention: N up to 512"); }
#undef FW
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn_fwd_rg", &attn_fwd_rg); }
