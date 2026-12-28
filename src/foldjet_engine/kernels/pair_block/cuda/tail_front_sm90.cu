// PairformerBlock boundary kernel for H100 (sm_90a), d_pair 128 x 4 heads, bf16: the starting-node TriangleAttention TAIL fused with
// the ending node's FRONT.
//
//   y         = bf16( x + (sigmoid(LN1(x) Wg1^T) o O) Wo1^T )           = tri_tail_sm90<true>, tr 0  (triattn_mod_sm90.cu)
//   q | k | v = fp16( LN2(y) [Wq; Wk; Wv]^T ),  bias = fp16( LN2(y) Wb^T sqrt(32) )   = tri_front_sm90<3>, tr 1, h16
//
// The ending node's front does not read y back from HBM (a strided, transposed read of the whole pair).  Row-local: the tail's
// accumulator, packed to bf16, IS the front's A fragment before its LayerNorm (the FlashAttention-3 relabelling).  The numerics are the two
// engine kernels', statement for statement; the two differences are where things are stored:
//   - y is written OVER O (the same rows; the caller owns O), so the fusion keeps no extra pair alive;
//   - the bias is stored in the pair's own orientation, sbias[b, h, i, j] from pair (i, j).  That is AlphaFold 3's orientation of the ending
//     node (`flip`: what flip_bias makes, keys j masked); for the standard orientation the core reads it with bias_transposed (keys i
//     masked: a whole stored row).
//
// Tile = 64 rows of the pair as stored (one (b, i), 64 consecutive j), one warpgroup a tile, two warpgroups a CTA, every weight
// resident (Wo1 | Wg1 | Wq2 | Wk2 | Wv2 | Wb2, 162 KB).  q / k / v leave through 4-D maps in the transposed frame, row (b, j, i).
// The x buffer is refilled with the next tile's x as soon as this tile's fragments are in registers.  PF: the next tile's x is taken into
// registers right after y is staged, which frees the x buffer to stage q / k / v and lets the next tile's O load start earlier.
//
// Provenance.  The device code is OUR OWN: the statements of the two engine kernels in the schedule of our cf-side af3/src/fje/
// fuse_pair_kernels.cuh (tailFrontK).  The idea (row tail + column front in one kernel with all weights resident, two warpgroups, the
// split p / x buffers) follows sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/goutggin90.cuh goutgGin90K
// (Beerware, Sergey Ovchinnikov; licenses/colabfold-cuda-LICENSE.txt, docs/credits-colabfold-cuda.md).  No cf device text is copied; its
// f16 accumulation, folded-affine and e4m3 forms are NOT used.
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
using namespace sm90;

namespace pf {
constexpr int C = 128, NH = 4, HT = 16384, NTHR = 256;
constexpr int F_WO = 0, F_WG = 32768, F_W3 = 65536, F_WB = F_W3 + 3 * 32768, F_X = F_WB + 2048, F_ST = F_X + 2 * HT, F_BAR = F_ST + 2 * HT;
constexpr int SMEM = F_BAR + 64;
static_assert(SMEM <= 232448, "tail_front shared memory");
static_assert(F_X % 1024 == 0 && F_ST % 1024 == 0, "128B-swizzled tiles");

__device__ __forceinline__ float sigmoid_t(float x) {            // tri_tail_sm90: 0.5 + 0.5 tanh(x / 2), one MUFU op
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t pack2h(float a, float b) {   // fp16 pair, a -> low half
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ void l2pf(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p), "r"(bytes) : "memory");
}
// Every ldmatrix of a fragment has returned before the barrier that lets a TMA load refill the buffer (bar.sync does not order the
// async proxy against loads still in flight).
__device__ __forceinline__ void landed(const uint32_t (&f)[8][4]) {
#pragma unroll
  for (int kb = 0; kb < 8; ++kb)
    asm volatile("{\n.reg .b32 t;\nxor.b32 t, %0, %1;\nxor.b32 t, t, %2;\nxor.b32 t, t, %3;\n}\n"
                 :: "r"(f[kb][0]), "r"(f[kb][1]), "r"(f[kb][2]), "r"(f[kb][3]) : "memory");
}
// The fragment LayerNorm of tri_front_sm90 / tri_tail_sm90<true>, statement for statement: rows g (words 0, 2 of each block) and g + 8
// (words 1, 3), fp32 statistics; out may alias in.
__device__ __forceinline__ void ln_frag(const uint32_t (&xa)[8][4], uint32_t (&ya)[8][4], const float* __restrict__ gam,
                                        const float* __restrict__ bet, int t4, float eps) {
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
    s0 += (a.x + a.y) + (b.x + b.y); s1 += (c.x + c.y) + (d.x + d.y);
  }
  const float mu0 = quad_sum(s0) * (1.f / C), mu1 = quad_sum(s1) * (1.f / C);
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
    v0 += (a.x - mu0) * (a.x - mu0) + (a.y - mu0) * (a.y - mu0) + (b.x - mu0) * (b.x - mu0) + (b.y - mu0) * (b.y - mu0);
    v1 += (c.x - mu1) * (c.x - mu1) + (c.y - mu1) * (c.y - mu1) + (d.x - mu1) * (d.x - mu1) + (d.y - mu1) * (d.y - mu1);
  }
  const float r0 = rsqrtf(quad_sum(v0) * (1.f / C) + eps), r1 = rsqrtf(quad_sum(v1) * (1.f / C) + eps);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {                              // channels 16 kb + 8 hf + 2 t4 + {0, 1}
      const int k = 16 * kb + 8 * hf + 2 * t4;
      const float2 gm = __ldg(reinterpret_cast<const float2*>(gam + k)), bt = __ldg(reinterpret_cast<const float2*>(bet + k));
      const float2 a = bf2f(xa[kb][2 * hf]), c = bf2f(xa[kb][2 * hf + 1]);
      ya[kb][2 * hf] = pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y));
      ya[kb][2 * hf + 1] = pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y));
    }
  }
}
}  // namespace pf

template <bool PF>
__global__ void __launch_bounds__(pf::NTHR, 1) tail_front_sm90(
    const __grid_constant__ CUtensorMap mx,      // pair x [R][128] bf16, box (64, 64), 128B swizzle (load)
    const __grid_constant__ CUtensorMap mo,      // O [R][128] bf16, box (64, 64): loaded, then the new pair y stored over it
    const __grid_constant__ CUtensorMap mwo, const __grid_constant__ CUtensorMap mwg,   // starting node [128][128], box (64, 128)
    const __grid_constant__ CUtensorMap mw4,     // ending node [Wq; Wk; Wv; Wg] [512][128], box (64, 128): rows 0 .. 383 read
    const __grid_constant__ CUtensorMap mwb,     // ending node Wb16 [16][128], box (64, 8): rows 0 .. 7 (4 heads, zeros)
    const __grid_constant__ CUtensorMap mq,      // q / k / v fp16, 4-D (c, j, i, b) with strides (1, L C, C, L L C), box (64, 64, 1, 1)
    const __grid_constant__ CUtensorMap mk, const __grid_constant__ CUtensorMap mv,
    const __nv_bfloat16* __restrict__ O, const float* __restrict__ lnw1, const float* __restrict__ lnb1,
    const float* __restrict__ lnw2, const float* __restrict__ lnb2, const bool* __restrict__ MASK,   // [B][L] or nullptr
    __half* __restrict__ BIAS,                   // [B][4][L][L], the pair's own orientation
    int L, int tiles, float eps1, float eps2, float inv_scale, int mask_row) {   // mask_row: keys are the stored rows (i), else j
  using namespace pf;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, w = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31, t4 = lane & 3, g8 = lane >> 2;
  if (tid == 0 && (su & 1023u) != 0) __trap();                    // (no room for alignment slack)
  const uint32_t wt_full = su + F_BAR, x_full = wt_full + 8 + 8 * w, o_full = wt_full + 24 + 8 * w;
  if (tid == 0) {
    prefetch_map(&mx); prefetch_map(&mo); prefetch_map(&mwo); prefetch_map(&mwg); prefetch_map(&mw4); prefetch_map(&mwb);
    prefetch_map(&mq); prefetch_map(&mk); prefetch_map(&mv);
    for (int b = 0; b < 5; ++b) bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 * b), 1);
    bar_init_fence();
  }
  __syncthreads();
  if (tid == 0) {
    expect_tx(wt_full, 5 * 32768 + 2048);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      load_2d(&mwg, su + F_WG + kh * HT, wt_full, kh * 64, 0);
      load_2d(&mwo, su + F_WO + kh * HT, wt_full, kh * 64, 0);
#pragma unroll
      for (int c = 0; c < 3; ++c) load_2d(&mw4, su + F_W3 + c * 32768 + kh * HT, wt_full, kh * 64, c * 128);
      load_2d(&mwb, su + F_WB + kh * 1024, wt_full, kh * 64, 0);
    }
  }
  const int stride = 2 * (int)gridDim.x, t0 = 2 * (int)blockIdx.x + w;
  const uint32_t xs = su + F_X + w * HT, ss = su + F_ST + w * HT;
  auto load_tile = [&](const CUtensorMap& m, uint32_t dst, uint32_t bar, int t) {
    expect_tx(bar, HT);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) load_2d(&m, dst + kh * 8192, bar, kh * 64, t * 64);
  };
  if (wtid == 0 && t0 < tiles) { load_tile(mx, xs, x_full, t0); load_tile(mo, ss, o_full, t0); }
  // this lane's ldmatrix / stmatrix address of k16 block kb in a [2 halves][64 rows][128 B] 128B-swizzled tile
  const int lrow = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  auto at = [&](uint32_t base, int kb) {
    const int c16 = 2 * kb + lcol8;
    return base + (c16 >> 3) * 8192 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };
  auto kOff = [](int kb) { return (uint32_t)((kb >> 2) * C * 128 + (kb & 3) * 32); };
  const uint64_t dWo = desc_k128(su + F_WO);
  auto gemm = [&](float (&acc)[64], const uint32_t (&a)[8][4], uint32_t off) {
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) mma_rs_n128<0>(acc, a[kb], desc_off(dWo, off + kOff(kb)), kb ? 1u : 0u);
    wg_commit();
  };
  auto staged_begin = [&]() {                                      // the previous bulk store has read the buffer
    if (wtid == 0) bulk_wait_read<0>();
    named_sync(1 + w, 128);
  };
  auto staged_end = [&]() { fence_proxy_async(); named_sync(1 + w, 128); };
  const uint32_t qs = PF ? xs : ss;                                // where q / k / v are staged
  uint32_t xa[8][4];
  auto take_x = [&](int parity) {
    wait(x_full, (uint32_t)(parity & 1));
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(xs, kb), xa[kb]);
    landed(xa);
    named_sync(1 + w, 128);
  };
  bool ready = false;
  int it = 0;
  for (int t = t0; t < tiles; t += stride, ++it) {
    const bool more = t + stride < tiles;
    if (wtid == 0 && more) l2pf(O + (size_t)(t + stride) * 64 * C, HT);
    if (PF && it > 0) {                                            // xa was taken mid-way through the previous tile
      if (wtid == 0 && more) { bulk_wait_read<0>(); load_tile(mx, xs, x_full, t + stride); }
    } else {
      take_x(it);
      if (wtid == 0 && more) load_tile(mx, xs, x_full, t + stride);
    }
    // ------------------------------------------------------------------------------------------------- the starting node's tail
    uint32_t ua[8][4];
    ln_frag(xa, ua, lnw1, lnb1, t4, eps1);
    if (!ready) { wait(wt_full, 0); ready = true; }
    uint32_t af[8][4];
    {
      float acc[64];
      gemm(acc, ua, F_WG);
      wg_wait<0>();
      fence_regs(acc);
      wait(o_full, (uint32_t)(it & 1));
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t oa[4];
        ldsm_x4(at(ss, kb), oa);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 8 * kb + 4 * (e >> 1) + 2 * (e & 1);
          const float2 b = bf2f(oa[e]);
          ua[kb][e] = pack2(pf::sigmoid_t(acc[ai]) * b.x, pf::sigmoid_t(acc[ai + 1]) * b.y);
        }
      }
      gemm(acc, ua, F_WO);
      wg_wait<0>();
      fence_regs(acc);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) fence_regs(ua[kb]);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 4 * (2 * kb + (e >> 1)) + 2 * (e & 1);
          const float2 x = bf2f(xa[kb][e]);
          af[kb][e] = pack2(fmaf(acc[ai], 1.f, x.x), fmaf(acc[ai + 1], 1.f, x.y));
        }
    }
    // y staged over this tile's O, stored over O's rows (every warp has its O fragments: they fed the retired Wo chain)
    named_sync(1 + w, 128);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) stsm_x4(at(ss, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
    staged_end();
    if (wtid == 0) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d(&mo, ss + kh * 8192, kh * 64, t * 64);
      bulk_commit();
    }
    if (PF && more) {
      take_x(it + 1);                                              // the x buffer is free for q / k / v
      if (wtid == 0) { bulk_wait_read<0>(); load_tile(mo, ss, o_full, t + stride); }
    }
    // ------------------------------------------------------------------------------------------------- the ending node's front
    int i, j0, b;
    pair_coord(t * 64, L, i, j0, b);
    ln_frag(af, af, lnw2, lnb2, t4, eps2);
    const CUtensorMap* om[3] = {&mq, &mk, &mv};
    float accs[2][64];                                             // chunk c + 1's GEMM runs while chunk c is stored
    gemm(accs[0], af, F_W3);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < 3) { gemm(accs[(c + 1) & 1], af, F_W3 + (c + 1) * 32768); wg_wait<1>(); } else wg_wait<0>();
      fence_regs(acc);
      staged_begin();
#pragma unroll
      for (int i2 = 0; i2 < 8; ++i2)
        stsm_x4(at(qs, i2), pack2h(acc[8 * i2], acc[8 * i2 + 1]), pack2h(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                pack2h(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2h(acc[8 * i2 + 6], acc[8 * i2 + 7]));
      staged_end();
      if (wtid == 0) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) store_4d(om[c], qs + kh * 8192, kh * 64, j0, i, b);
        bulk_commit();
      }
    }
    {
      float ab[4];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n8(ab, af[kb], desc_off(dWo, (uint32_t)(F_WB + (kb >> 2) * 8 * 128 + (kb & 3) * 32)), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(ab);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) fence_regs(af[kb]);
      if (t4 < 2) {                                                // lanes t4 = 0 / 1 hold heads 0, 1 / 2, 3
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + 16 * warp + g8 + 8 * hf;
          const bool keep = MASK == nullptr || MASK[(long)b * L + (mask_row ? i : j)];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 2 * t4 + e;
            const float val = keep ? ab[2 * hf + e] * inv_scale : -INFINITY;
            BIAS[(((long)b * NH + h) * L + i) * L + j] = __float2half_rn(val > -INFINITY ? fmaxf(fminf(val, 6.0e4f), -6.0e4f) : val);
          }
        }
      }
    }
    // the next tile's O into the staging buffer once v's store has read it
    if (!PF && wtid == 0 && more) { bulk_wait_read<0>(); load_tile(mo, ss, o_full, t + stride); }
  }
  if (wtid == 0) bulk_wait<0>();
}

// ------------------------------------------------------------------------------------------------------------ host
namespace {
template <bool PF, class... A>
void launch(int grid, cudaStream_t st, const A&... a) {
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(tail_front_sm90<PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::SMEM));
    attr = true;
  }
  tail_front_sm90<PF><<<grid, pf::NTHR, pf::SMEM, st>>>(a...);
  C10_CUDA_CHECK(cudaGetLastError());
}
}  // namespace

// x: the pair [B, L, L, 128] bf16 (the starting node's input); o: the starting node's core output [B L L, 128] bf16, OVERWRITTEN with the new pair;
// wg1 / wo1 [128, 128] bf16; w4 [512, 128], wb16 [16, 128] bf16 of the ending node (pack_front); LayerNorm vectors fp32 [128]; mask bool
// [B, L] or empty; flip: the bias orientation of AlphaFold 3's ending node (keys j).  Returns {y, q, k, v, sbias}: y [B, L, L, 128] shares
// o's storage; q / k / v fp16 [B L L, 128] in the ending node's frame; sbias fp16 [B, 4, L, L] in the pair's own orientation.
std::vector<torch::Tensor> tail_front(torch::Tensor x, torch::Tensor o, torch::Tensor wg1, torch::Tensor wo1, torch::Tensor lnw1,
                                      torch::Tensor lnb1, torch::Tensor w4, torch::Tensor wb16, torch::Tensor lnw2, torch::Tensor lnb2,
                                      torch::Tensor mask, int64_t L, double eps1, double eps2, double scale, bool flip, bool prefetch) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(-1) == 128, "x: contiguous bf16 [..., 128]");
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.numel() == x.numel(), "o: contiguous bf16 like x");
  TORCH_CHECK(L % 64 == 0 && x.numel() % (L * L * 128) == 0, "L must be a multiple of 64 and x [B, L, L, 128]");
  for (const auto* w : {&wg1, &wo1}) TORCH_CHECK(w->scalar_type() == at::kBFloat16 && w->is_contiguous() && w->numel() == 128 * 128, "wg1 / wo1");
  TORCH_CHECK(w4.scalar_type() == at::kBFloat16 && w4.is_contiguous() && w4.numel() == 512 * 128, "w4 [512, 128] bf16");
  TORCH_CHECK(wb16.scalar_type() == at::kBFloat16 && wb16.is_contiguous() && wb16.numel() == 16 * 128, "wb16 [16, 128] bf16");
  for (const auto* v : {&lnw1, &lnb1, &lnw2, &lnb2}) TORCH_CHECK(v->scalar_type() == at::kFloat && v->is_contiguous() && v->numel() == 128, "LayerNorm");
  const int64_t R = x.numel() / 128, B = R / (L * L);
  TORCH_CHECK(R < (1ll << 31), "rows");
  const bool hm = mask.defined() && mask.numel() > 0;
  if (hm) TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == B * L, "mask: contiguous bool [B, L]");
  const auto h16 = x.options().dtype(at::kHalf);
  auto q = torch::empty({R, 128}, h16), k = torch::empty({R, 128}, h16), v = torch::empty({R, 128}, h16);
  auto bias = torch::empty({B, 4, L, L}, h16);
  const int tiles = (int)(R / 64), grid = std::min((tiles + 1) / 2, num_sms((int)x.get_device()));
  auto m2 = [](const torch::Tensor& t, int64_t rows, uint32_t br, const char* what) {
    return make_map<2>(t.data_ptr(), {128, (uint64_t)rows}, {128}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what); };
  auto m4 = [&](const torch::Tensor& t, const char* what) {
    return make_map<4>(t.data_ptr(), {128, (uint64_t)L, (uint64_t)L, (uint64_t)B}, {(uint64_t)L * 128, 128, (uint64_t)L * L * 128}, {64, 64, 1, 1},
                       CU_TENSOR_MAP_SWIZZLE_128B, what, CU_TENSOR_MAP_DATA_TYPE_FLOAT16); };
  const CUtensorMap mx = m2(x, R, 64, "x"), mo = m2(o, R, 64, "o"), mwo = m2(wo1, 128, 128, "wo"), mwg = m2(wg1, 128, 128, "wg"),
                    mw4 = m2(w4, 512, 128, "w4"), mwb = m2(wb16, 16, 8, "wb"), mq = m4(q, "q"), mk = m4(k, "k"), mv = m4(v, "v");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto f = [](const torch::Tensor& t) { return (const float*)t.data_ptr<float>(); };
  auto go = [&](auto P) {
    launch<decltype(P)::value>(grid, st, mx, mo, mwo, mwg, mw4, mwb, mq, mk, mv, (const __nv_bfloat16*)o.data_ptr(), f(lnw1), f(lnb1), f(lnw2), f(lnb2),
                               hm ? (const bool*)mask.data_ptr<bool>() : (const bool*)nullptr, (__half*)bias.data_ptr(), (int)L, tiles, (float)eps1,
                               (float)eps2, (float)(1.0 / scale), (int)!flip);
  };
  if (prefetch) go(std::true_type{}); else go(std::false_type{});
  return {o.view({B, L, L, 128}), q, k, v, bias};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tail_front", &tail_front, "sm90 PairformerBlock boundary: starting-node TriangleAttention tail + ending-node front, bf16, d_pair 128",
        py::arg("x"), py::arg("o"), py::arg("wg1"), py::arg("wo1"), py::arg("lnw1"), py::arg("lnb1"), py::arg("w4"), py::arg("wb16"), py::arg("lnw2"),
        py::arg("lnb2"), py::arg("mask"), py::arg("L"), py::arg("eps1"), py::arg("eps2"), py::arg("scale"), py::arg("flip"), py::arg("prefetch") = true);
}
