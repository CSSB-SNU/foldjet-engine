// PairformerBlock TRAINING boundary kernel for H100 (sm_90a), d_pair 128 x 4 heads, bf16 (or fp16 q/k/v/sbias with H16=true):
// Fuses the starting-node TriangleAttention TAIL with the ending-node TriangleAttention FRONT:
//
//   y               = bf16( x + (sigmoid(g1) o o1) Wo1^T )                      = tri_tail_sm90<false, true>, tr 0
//   q2|k2|v2        = (h16 ? fp16 : bf16)( LN2(y) [Wq2; Wk2; Wv2]^T ) (4D T)    = tri_front_sm90<4>, tr 1
//   g2              = bf16( LN2(y) Wg2^T ) (transposed 4D)
//   sbias2          = (h16 ? fp16 : bf16)( LN2(y) Wb2^T / scale ) (masked keys -inf)
//
// Eliminates the full 256 MB (at L=1024) strided-transposed HBM read of y between starting tail and ending front,
// and writes y cleanly to a dedicated output buffer (preserving o1 for backward) while keeping all 6 weights
// (Wo1, Wq2, Wk2, Wv2, Wg2, Wb2 = 162 KiB) 100% resident in shared memory.
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
using namespace sm90;

namespace pft {
constexpr int C = 128, NH = 4, HT = 16384, NTHR = 256;
constexpr int F_WO = 0, F_W4 = 32768, F_WB = F_W4 + 4 * 32768;  // 163,840 + 2,048 = 165,888
constexpr int F_X = F_WB + 2048;                                // 165,888 (1024B-aligned)
constexpr int F_ST = F_X + 2 * HT;                              // 198,656 (1024B-aligned)
constexpr int F_BAR = F_ST + 2 * HT;                            // 231,424
constexpr int SMEM = F_BAR + 128;                               // 231,552 <= 232,448
static_assert(SMEM <= 232448, "tail_front_train shared memory");
static_assert(F_X % 1024 == 0 && F_ST % 1024 == 0, "128B-swizzled tiles");

__device__ __forceinline__ uint32_t pack2h(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sigmoid_t(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ void landed(const uint32_t (&f)[8][4]) {
#pragma unroll
  for (int kb = 0; kb < 8; ++kb)
    asm volatile("{\n.reg .b32 t;\nxor.b32 t, %0, %1;\nxor.b32 t, t, %2;\nxor.b32 t, t, %3;\n}\n"
                 :: "r"(f[kb][0]), "r"(f[kb][1]), "r"(f[kb][2]), "r"(f[kb][3]) : "memory");
}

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
    for (int hf = 0; hf < 2; ++hf) {
      const int k = 16 * kb + 8 * hf + 2 * t4;
      const float2 gm = __ldg(reinterpret_cast<const float2*>(gam + k)), bt = __ldg(reinterpret_cast<const float2*>(bet + k));
      const float2 a = bf2f(xa[kb][2 * hf]), c = bf2f(xa[kb][2 * hf + 1]);
      ya[kb][2 * hf] = pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y));
      ya[kb][2 * hf + 1] = pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y));
    }
  }
}
}  // namespace pft

template <bool H16>
__global__ void __launch_bounds__(pft::NTHR, 1) tail_front_train_sm90(
    const __grid_constant__ CUtensorMap mx,      // pair x [R][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mo,      // starting core O [R][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mg1,     // starting gate g1 [R][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap my,      // output pair y [R][128] bf16, box (64, 64)
    const __grid_constant__ CUtensorMap mwo,     // starting Wo1 [128][128] bf16, box (64, 128)
    const __grid_constant__ CUtensorMap mw4,     // ending [Wq; Wk; Wv; Wg] [512][128] bf16, box (64, 128)
    const __grid_constant__ CUtensorMap mwb,     // ending Wb16 [16][128] bf16, box (64, 8)
    const __grid_constant__ CUtensorMap mq,      // ending q/k/v (fp16 if H16 else bf16), g2 (bf16), 4D (c, j, i, b), box (64, 64, 1, 1)
    const __grid_constant__ CUtensorMap mk,
    const __grid_constant__ CUtensorMap mv,
    const __grid_constant__ CUtensorMap mg2,
    const float* __restrict__ lnw2, const float* __restrict__ lnb2,
    const bool* __restrict__ MASK,               // [B][L] or nullptr
    void* __restrict__ BIAS,                     // [B][4][L][L] fp16 if H16 else bf16
    int L, int tiles, float eps2, float inv_scale, int flip) {
  using namespace pft;
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = sa(sm);
  const int tid = threadIdx.x, w = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31, t4 = lane & 3, g8 = lane >> 2;
  if (tid == 0 && (su & 1023u) != 0) __trap();
  const uint32_t wt_full = su + F_BAR;
  const uint32_t x_full = wt_full + 8 + 8 * w;
  const uint32_t o_full = wt_full + 24 + 8 * w;
  const uint32_t g_full = wt_full + 40 + 8 * w;

  if (tid == 0) {
    prefetch_map(&mx); prefetch_map(&mo); prefetch_map(&mg1); prefetch_map(&my);
    prefetch_map(&mwo); prefetch_map(&mw4); prefetch_map(&mwb);
    prefetch_map(&mq); prefetch_map(&mk); prefetch_map(&mv); prefetch_map(&mg2);
    for (int b = 0; b < 7; ++b) bar_init(reinterpret_cast<uint64_t*>(sm + F_BAR + 8 * b), 1);
    bar_init_fence();
  }
  __syncthreads();

  if (tid == 0) {
    expect_tx(wt_full, 5 * 32768 + 2048);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      load_2d(&mwo, su + F_WO + kh * HT, wt_full, kh * 64, 0);
#pragma unroll
      for (int c = 0; c < 4; ++c) load_2d(&mw4, su + F_W4 + c * 32768 + kh * HT, wt_full, kh * 64, c * 128);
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
  auto staged_begin = [&]() {
    if (wtid == 0) bulk_wait_read<0>();
    named_sync(1 + w, 128);
  };
  auto staged_end = [&]() { fence_proxy_async(); named_sync(1 + w, 128); };

  if (wtid == 0 && t0 < tiles) {
    load_tile(mx, xs, x_full, t0);
    load_tile(mo, ss, o_full, t0);
  }

  bool ready = false;
  int it = 0;
  for (int t = t0; t < tiles; t += stride, ++it) {
    const bool more = t + stride < tiles;
    // 1. Load x -> xa registers, then immediately load g1 into freed xs buffer
    uint32_t xa[8][4];
    wait(x_full, (uint32_t)(it & 1));
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) ldsm_x4(at(xs, kb), xa[kb]);
    landed(xa);
    named_sync(1 + w, 128);
    if (wtid == 0) load_tile(mg1, xs, g_full, t);

    // 2. Wait for o1 (in ss) and g1 (in xs), form u = sigmoid(g1) * o1
    wait(o_full, (uint32_t)(it & 1));
    wait(g_full, (uint32_t)(it & 1));
    uint32_t ua[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t ga[4], oa[4];
      ldsm_x4(at(xs, kb), ga);
      ldsm_x4(at(ss, kb), oa);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 g = bf2f(ga[e]);
        const float2 o = bf2f(oa[e]);
        ua[kb][e] = pack2(sigmoid_t(g.x) * o.x, sigmoid_t(g.y) * o.y);
      }
    }
    if (!ready) { wait(wt_full, 0); ready = true; }

    // 3. Starting tail out-projection: y = bf16(x + u @ Wo1^T)
    uint32_t af[8][4];
    {
      float acc[64];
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
          const float2 xv = bf2f(xa[kb][e]);
          af[kb][e] = pack2(fmaf(acc[ai], 1.f, xv.x), fmaf(acc[ai + 1], 1.f, xv.y));
        }
    }

    // Store y via ss to dedicated output y (o1 was already consumed above)
    named_sync(1 + w, 128);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) stsm_x4(at(ss, kb), af[kb][0], af[kb][1], af[kb][2], af[kb][3]);
    staged_end();
    if (wtid == 0) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) store_2d(&my, ss + kh * 8192, kh * 64, t * 64);
      bulk_commit();
    }

    // 4. Ending front: LN2(y) in registers -> Q2, K2, V2 (fp16 if H16 else bf16), G2 (bf16), 4D transposed TMA stores
    // Ping-pong staging across xs (c=0,2) and ss (c=1,3) with bulk_wait_read<1>() so TMA stores overlap with WGMMA.
    int i, j0, b;
    pair_coord(t * 64, L, i, j0, b);
    ln_frag(af, af, lnw2, lnb2, t4, eps2);

    const CUtensorMap* om[4] = {&mq, &mk, &mv, &mg2};
    float accs[2][64];
    gemm(accs[0], af, F_W4);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < 4) { gemm(accs[(c + 1) & 1], af, F_W4 + (c + 1) * 32768); wg_wait<1>(); } else wg_wait<0>();
      fence_regs(acc);
      const uint32_t buf = (c & 1) ? ss : xs;
      if (c > 0) {
        if (wtid == 0) bulk_wait_read<1>();
        named_sync(1 + w, 128);
      }
      if constexpr (H16) {
        if (c < 3) {
#pragma unroll
          for (int i2 = 0; i2 < 8; ++i2)
            stsm_x4(at(buf, i2), pack2h(acc[8 * i2], acc[8 * i2 + 1]), pack2h(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                    pack2h(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2h(acc[8 * i2 + 6], acc[8 * i2 + 7]));
        } else {
#pragma unroll
          for (int i2 = 0; i2 < 8; ++i2)
            stsm_x4(at(buf, i2), pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                    pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
        }
      } else {
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2)
          stsm_x4(at(buf, i2), pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                  pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
      }
      staged_end();
      if (wtid == 0) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) store_4d(om[c], buf + kh * 8192, kh * 64, j0, i, b);
        bulk_commit();
      }
    }

    // 5. Ending bias projection: Wb2^T / scale (fp16 if H16 else bf16)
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
      if (t4 < 2) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + 16 * warp + g8 + 8 * hf;
          const bool keep = MASK == nullptr || MASK[(long)b * L + (flip ? j : i)];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 2 * t4 + e;
            const float val = keep ? ab[2 * hf + e] * inv_scale : -INFINITY;
            const long idx = flip ? ((((long)b * NH + h) * L + i) * L + j)
                                  : ((((long)b * NH + h) * L + j) * L + i);
            if constexpr (H16) {
              reinterpret_cast<__half*>(BIAS)[idx] = __float2half_rn(val > -INFINITY ? fmaxf(fminf(val, 6.0e4f), -6.0e4f) : val);
            } else {
              reinterpret_cast<__nv_bfloat16*>(BIAS)[idx] = __float2bfloat16_rn(val);
            }
          }
        }
      }
    }

    // Prefetch next tile's x (into xs once v2 store completes) and o (into ss once g2 store completes)
    if (more && wtid == 0) {
      bulk_wait_read<1>();
      load_tile(mx, xs, x_full, t + stride);
      bulk_wait_read<0>();
      load_tile(mo, ss, o_full, t + stride);
    }
  }
  if (wtid == 0) bulk_wait<0>();
}

// ------------------------------------------------------------------------------------------------------------ host
std::vector<torch::Tensor> tail_front_train(
    torch::Tensor x, torch::Tensor o, torch::Tensor g1, torch::Tensor wo1,
    torch::Tensor w4, torch::Tensor wb16, torch::Tensor lnw2, torch::Tensor lnb2,
    torch::Tensor mask, int64_t L, double eps2, double scale, bool flip, bool h16) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(-1) == 128, "x: contiguous bf16 [..., 128]");
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.numel() == x.numel(), "o: contiguous bf16 like x");
  TORCH_CHECK(g1.is_cuda() && g1.scalar_type() == at::kBFloat16 && g1.is_contiguous() && g1.numel() == x.numel(), "g1: contiguous bf16 like x");
  TORCH_CHECK(L % 64 == 0 && x.numel() % (L * L * 128) == 0, "L multiple of 64, x [B, L, L, 128]");
  TORCH_CHECK(wo1.scalar_type() == at::kBFloat16 && wo1.is_contiguous() && wo1.numel() == 128 * 128, "wo1 [128, 128] bf16");
  TORCH_CHECK(w4.scalar_type() == at::kBFloat16 && w4.is_contiguous() && w4.numel() == 512 * 128, "w4 [512, 128] bf16");
  TORCH_CHECK(wb16.scalar_type() == at::kBFloat16 && wb16.is_contiguous() && wb16.numel() == 16 * 128, "wb16 [16, 128] bf16");
  for (const auto* v : {&lnw2, &lnb2}) TORCH_CHECK(v->scalar_type() == at::kFloat && v->is_contiguous() && v->numel() == 128, "LayerNorm");
  const int64_t R = x.numel() / 128, B = R / (L * L);
  const bool hm = mask.defined() && mask.numel() > 0;
  if (hm) TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous() && mask.numel() == B * L, "mask: contiguous bool [B, L]");

  const auto opt = x.options();
  const auto qopt = h16 ? opt.dtype(at::kHalf) : opt;
  auto y = torch::empty({B, L, L, 128}, opt);
  auto q2 = torch::empty({R, 128}, qopt);
  auto k2 = torch::empty({R, 128}, qopt);
  auto v2 = torch::empty({R, 128}, qopt);
  auto g2 = torch::empty({R, 128}, opt);
  auto bias2 = torch::empty({B, 4, L, L}, qopt);

  const int tiles = (int)(R / 64), grid = std::min((tiles + 1) / 2, num_sms((int)x.get_device()));
  auto m2 = [](const torch::Tensor& t, int64_t rows, uint32_t br, const char* what) {
    return make_map<2>(t.data_ptr(), {128, (uint64_t)rows}, {128}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what); };
  auto m4 = [&](const torch::Tensor& t, const char* what, CUtensorMapDataType dt) {
    return make_map<4>(t.data_ptr(), {128, (uint64_t)L, (uint64_t)L, (uint64_t)B}, {(uint64_t)L * 128, 128, (uint64_t)L * L * 128}, {64, 64, 1, 1},
                       CU_TENSOR_MAP_SWIZZLE_128B, what, dt); };
  const auto qdt = h16 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;

  const CUtensorMap mx = m2(x, R, 64, "x"), mo = m2(o, R, 64, "o"), mg1 = m2(g1, R, 64, "g1"), my = m2(y, R, 64, "y");
  const CUtensorMap mwo = m2(wo1, 128, 128, "wo1"), mw4 = m2(w4, 512, 128, "w4"), mwb = m2(wb16, 16, 8, "wb16");
  const CUtensorMap mq = m4(q2, "q2", qdt), mk = m4(k2, "k2", qdt), mv = m4(v2, "v2", qdt), mg2 = m4(g2, "g2", CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);

  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(tail_front_train_sm90<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tail_front_train_sm90<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft::SMEM));
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto kern = h16 ? tail_front_train_sm90<true> : tail_front_train_sm90<false>;
  kern<<<grid, pft::NTHR, pft::SMEM, st>>>(
      mx, mo, mg1, my, mwo, mw4, mwb, mq, mk, mv, mg2,
      lnw2.data_ptr<float>(), lnb2.data_ptr<float>(),
      hm ? mask.data_ptr<bool>() : nullptr,
      bias2.data_ptr(),
      (int)L, tiles, (float)eps2, (float)(1.0 / scale), (int)flip);
  C10_CUDA_CHECK(cudaGetLastError());
  return {y, q2, k2, v2, g2, bias2};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tail_front_train", &tail_front_train,
        "sm90 PairformerBlock training boundary: starting TriAttn tail + ending TriAttn front (bf16/h16, d_pair 128)",
        py::arg("x"), py::arg("o"), py::arg("g1"), py::arg("wo1"), py::arg("w4"), py::arg("wb16"),
        py::arg("lnw2"), py::arg("lnb2"), py::arg("mask"), py::arg("L"), py::arg("eps2"), py::arg("scale"),
        py::arg("flip"), py::arg("h16") = false);
}
