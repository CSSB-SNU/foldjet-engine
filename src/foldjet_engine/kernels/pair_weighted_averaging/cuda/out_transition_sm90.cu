// MSA pair-weighted averaging's gated output projection and the MSA transition that follows it, one kernel (H100, sm_90a, bf16, d_msa 64, 8 heads x 8).
//
// Schedule derived from sokrypton/colabfold-cuda @ 147b299c2480468cd6f58784368d408c1cdc2853, af3/src/trans90.cuh:msaOutTrans64K. Beerware (Sergey
// Ovchinnikov); see licenses/colabfold-cuda-LICENSE.txt. Contributors per docs/credits-colabfold-cuda.md. Taken from it: a warpgroup's tile is 64
// alignment rows s of ONE token i (o [h][i][s][8] is s-contiguous there), all weights resident, the next tile's o issued as soon as this one's gated
// product is formed, so the msa between the two updates never leaves the tile.
// Changed: the numerics are this engine's (`gate_out_kernel` of csrc/pwa_wide.cu, `wide_d64_fwd_res_kernel` of transition_fwd_d64_res.cu): bf16 rows,
// not fp32; the gate formed here from LN(msa) instead of read; products from register fragments; one reciprocal per two sigmoids; bf16 weights as they are.
//
//   per tile:  y  = bf16(LN_m(x)),  a = bf16(o sigmoid(y Wg^T)),  x1 = bf16(x + bf16(a Wo^T))            the averaging's output
//              xn = bf16(LN_t(x1)), out = bf16(x1 + sum_j bf16(silu(xn Wa_j^T) (xn Wb_j^T)) Ws^T_j)      the transition's
#define LNFRAG 1
#define D64_HELPERS_ONLY
#define WIDE_N 4
#include "transition_fwd_d64.cu"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <algorithm>

namespace {
constexpr int RWG = 3, RBUF = 3, TB = 64 * 128;                // warpgroups, row tiles in flight per warpgroup, bytes of a [64 rows][64] bf16 tile
constexpr int P_WG = NCH * F_SLOT, P_WO = P_WG + TB, P_X = P_WO + TB, P_O = P_X + RWG * RBUF * TB, P_BAR = P_O + RWG * TB;
constexpr int P_BYTES = P_BAR + 8 * (1 + RWG * (RBUF + 1));
static_assert(P_BYTES + 1024 <= 231424, "shared memory budget");

// (s0, s1) = sigmoid of (a0, a1) with one reciprocal: 1 / p0 = p1 (1 / (p0 p1)), three products in place of one of the two rcp. fp32 throughout: the
// fp64 error is that of two reciprocals. The exponent is capped at 60 (a < -41.6: sigmoid < 1e-18) so that p0 p1 stays finite.
// (0.5 tanh.approx(a / 2) + 0.5, one operation, is faster still but up to 22 % less accurate where the gates are closed, a < -8: not used.)
TMN_DEVI void sigmoid_pair(float a0, float a1, float& s0, float& s1) {
  const float p0 = __fadd_rn(1.f, ex2f(fminf(__fmul_rn(-1.4426950408889634f, a0), 60.f)));
  const float p1 = __fadd_rn(1.f, ex2f(fminf(__fmul_rn(-1.4426950408889634f, a1), 60.f)));
  const float r = rcpf(p0 * p1);
  s0 = r * p1; s1 = r * p0;
}
// bf16(gamma (x - mean) / sqrt(var + eps) + beta) of the 16 rows a warp holds in the wgmma A-fragment layout
TMN_DEVI void ln_frag(const uint32_t (&x)[4][4], uint32_t (&y)[4][4], const float* __restrict__ gamma, const float* __restrict__ beta, float eps, int q) {
#pragma unroll
  for (int R = 0; R < 2; ++R) {
    float s = 0.f, v = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) s += (bf16lo(x[ks][R]) + bf16hi(x[ks][R])) + (bf16lo(x[ks][R + 2]) + bf16hi(x[ks][R + 2]));
    s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
    const float mean = s * (1.f / D_);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      float d;
      d = bf16lo(x[ks][R]) - mean; v += d * d;
      d = bf16hi(x[ks][R]) - mean; v += d * d;
      d = bf16lo(x[ks][R + 2]) - mean; v += d * d;
      d = bf16hi(x[ks][R + 2]) - mean; v += d * d;
    }
    v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
    const float rs = rsqrtf(v * (1.f / D_) + eps);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 gg = *reinterpret_cast<const float2*>(gamma + 16 * ks + 8 * h + 2 * q);
        const float2 bb = *reinterpret_cast<const float2*>(beta + 16 * ks + 8 * h + 2 * q);
        const uint32_t u = x[ks][R + 2 * h];
        y[ks][R + 2 * h] = pack_bf16((bf16lo(u) - mean) * rs * gg.x + bb.x, (bf16hi(u) - mean) * rs * gg.y + bb.y);
      }
  }
}
TMN_DEVI void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

struct P {
  CUtensorMap mx, mout, mwg, mwo, mwa, mwb, mwst;
  const float *g1, *b1, *g2, *b2;
  const __nv_bfloat16* o;                                      // [8][N][S][8]
  int N, S, tiles;
  float eps1, eps2;
};

__global__ void __launch_bounds__(128 * RWG, 1) pwa_out_transition_kernel(const __grid_constant__ P p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);        // warp-uniform for the barrier ids
  uint64_t* w_full = reinterpret_cast<uint64_t*>(sm + P_BAR);
  uint64_t* x_full = w_full + 1 + wg * (RBUF + 1);
  uint64_t* o_full = x_full + RBUF;
  const int first = blockIdx.x + wg * gridDim.x, step = RWG * gridDim.x;
  uint8_t* sx = sm + P_X + wg * RBUF * TB;
  uint8_t* so = sm + P_O + wg * TB;                            // [8 heads][64 rows][8]
  auto issue_x = [&](int i) {
    const int t = first + i * step;
    if (t >= p.tiles) return;
    mbar_arrive_expect_tx(x_full + i % RBUF, TB);
    tma_load_3d(sx + (i % RBUF) * TB, &p.mx, x_full + i % RBUF, 0, t % p.N, (t / p.N) * 64);
  };
  auto issue_o = [&](int i) {
    const int t = first + i * step;
    if (t >= p.tiles) return;
    const int n = t % p.N, s0 = (t / p.N) * 64, rows = min(64, p.S - s0);
    mbar_arrive_expect_tx(o_full, 8 * 16 * rows);
#pragma unroll
    for (int h = 0; h < 8; ++h) bulk_load(so + h * 1024, p.o + (((size_t)h * p.N + n) * p.S + s0) * 8, 16 * rows, o_full);
  };
  if (tid == 0) {
    tma_prefetch_desc(&p.mx); tma_prefetch_desc(&p.mout); tma_prefetch_desc(&p.mwa); tma_prefetch_desc(&p.mwb); tma_prefetch_desc(&p.mwst);
    for (int b = 0; b < 1 + RWG * (RBUF + 1); ++b) mbar_init(w_full + b, 1);
    fence_barrier_init();
  }
  __syncthreads();
  if (wtid == 0) {
    issue_o(0);
    for (int i = 0; i < RBUF; ++i) issue_x(i);
    if (tid == 0) {
      mbar_arrive_expect_tx(w_full, NCH * F_SLOT + 2 * TB);
      tma_load_2d(sm + P_WG, &p.mwg, w_full, 0, 0);
      tma_load_2d(sm + P_WO, &p.mwo, w_full, 0, 0);
      for (int j = 0; j < NCH; ++j) {
        uint8_t* b = sm + j * F_SLOT;
        tma_load_2d(b, &p.mwa, w_full, 0, j * 64);
        tma_load_2d(b + 8192, &p.mwb, w_full, 0, j * 64);
        tma_load_2d(b + F_WST, &p.mwst, w_full, 0, j * 64);
      }
    }
  }
  const int q = lane & 3, mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
  for (int i = 0;; ++i) {
    const int t = first + i * step;
    if (t >= p.tiles) break;
    const int buf = i % RBUF;
    const uint32_t xu = su + P_X + (wg * RBUF + buf) * TB;
    mbar_wait(x_full + buf, (uint32_t)((i / RBUF) & 1));
    uint32_t xr[4][4], af[4][4];                               // x (then x1), and its LayerNorm (then the operands of the next product)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm_x4(xr[ks], xu + swz128((uint32_t)mrow, (uint32_t)(16 * (2 * ks + (mi >> 1)))));
    ln_frag(xr, af, p.g1, p.b1, p.eps1, q);
    if (i == 0) mbar_wait(w_full, 0);
    float acc[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
    // ---- the averaging's tail
    {
      const uint64_t dg = dsc_(su + P_WG, 16, 1024), dw = dsc_(su + P_WO, 16, 1024);
      const uint32_t dgl[1] = {(uint32_t)dg}, dgh[1] = {(uint32_t)(dg >> 32)}, dwl[1] = {(uint32_t)dw}, dwh[1] = {(uint32_t)(dw >> 32)};
      float ga[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) ga[e] = 0.f;
      fence_regs(ga); wgmma_fence();
      mma_chain<1, 4, 1>(ga, af, dgl, dgh);
      wgmma_commit();
      mbar_wait(o_full, (uint32_t)(i & 1));
      uint32_t of[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) ldsm_x4(of[ks], su + P_O + wg * TB + (2 * ks + (mi >> 1)) * 1024 + mrow * 16);
      named_bar_sync(1 + wg, 128);
      if (wtid == 0) issue_o(i + 1);
      wgmma_wait<0>(); fence_regs(ga);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {                          // r = row half + 2 (column group): the accumulator's own order
          float s0, s1;
          sigmoid_pair(ga[8 * ks + 2 * r], ga[8 * ks + 2 * r + 1], s0, s1);
          af[ks][r] = pack_bf16(bf16lo(of[ks][r]) * s0, bf16hi(of[ks][r]) * s1);
        }
      fence_regs(acc); wgmma_fence();
      mma_chain<1, 4, 1>(acc, af, dwl, dwh);
      wgmma_commit(); wgmma_wait<0>(); fence_regs(acc);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const uint32_t u = pack_bf16(acc[8 * ks + 2 * r], acc[8 * ks + 2 * r + 1]);       // the update rounded first, as gate_out_kernel does
          xr[ks][r] = pack_bf16(bf16lo(xr[ks][r]) + bf16lo(u), bf16hi(xr[ks][r]) + bf16hi(u));
        }
    }
    // ---- the transition (transition_fwd_d64_res.cu)
    ln_frag(xr, af, p.g2, p.b2, p.eps2, q);
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
#pragma unroll 1
    for (int j = 0; j < NCH; ++j) {
      const uint32_t slot = su + j * F_SLOT;
      float AB[64];
#pragma unroll
      for (int e = 0; e < 64; ++e) AB[e] = 0.f;
      fence_regs(AB); fence_regs(acc); wgmma_fence();
      const uint64_t bdk = dk128(slot, 0);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma128_rs_k(AB, af[ks], (uint32_t)bdk, (uint32_t)(bdk >> 32), (uint32_t)(ks * 32) >> 4, ks > 0);
      wgmma_commit();
      wgmma_wait<0>(); fence_regs(acc); fence_regs(AB);
      uint32_t fh[4][4];
#pragma unroll
      for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float *a = AB + 4 * g + 2 * r, *b = a + 32;
          float s0, s1;
          sigmoid_pair(a[0], a[1], s0, s1);
          fh[g >> 1][((g & 1) ? 2 : 0) + r] = pack_bf16(a[0] * s0 * b[0], a[1] * s1 * b[1]);
        }
      fence_regs(acc); wgmma_fence();
      const uint64_t bd = dsc_(slot + F_WST, 8192, 1024);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma64_rs(acc, fh[ks], (uint32_t)bd, (uint32_t)(bd >> 32), (uint32_t)(ks * 2048) >> 4, 1);
      wgmma_commit();
    }
    wgmma_wait<0>(); fence_regs(acc);
#pragma unroll
    for (int gp = 0; gp < 4; ++gp) {
      const float* a = acc + 8 * gp;
      const uint32_t* x = xr[gp];
      stsm_x4(xu + swz128((uint32_t)mrow, (uint32_t)(16 * (2 * gp + (mi >> 1)))), pack_bf16(bf16lo(x[0]) + a[0], bf16hi(x[0]) + a[1]),
              pack_bf16(bf16lo(x[1]) + a[2], bf16hi(x[1]) + a[3]), pack_bf16(bf16lo(x[2]) + a[4], bf16hi(x[2]) + a[5]),
              pack_bf16(bf16lo(x[3]) + a[6], bf16hi(x[3]) + a[7]));
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (wtid == 0) {
      tma_store_3d(&p.mout, sx + buf * TB, 0, t % p.N, (t / p.N) * 64);
      tma_store_commit();
      if (i > 0) { tma_store_wait_read<1>(); issue_x(i - 1 + RBUF); }   // tile i - 1 has left its buffer
    }
  }
  if (wtid == 0) tma_store_wait_all();
}

CUtensorMap make_map(const void* ptr, int rank, const uint64_t* dims, const uint64_t* strides, const uint32_t* box) {
  using Fn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                          CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static const Fn fn = [] {
    void* f = nullptr; cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q));
    return reinterpret_cast<Fn>(f);
  }();
  alignas(64) CUtensorMap m{};
  const cuuint32_t es[3] = {1, 1, 1};
  const auto rc = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(ptr), reinterpret_cast<const cuuint64_t*>(dims),
                     reinterpret_cast<const cuuint64_t*>(strides), box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "pwa_out_transition: TMA encode ", int(rc));
  return m;
}
}  // namespace

// o [8, N, S * 8], m [S, N, 64] bf16; wg / wo [64, 64], wa / wb / wst [256, 64] bf16 (wst = Ws^T); LayerNorm vectors fp32 [64]. Returns the
// transition's output on m + the averaging's update, [S, N, 64].
torch::Tensor pwa_out_transition(torch::Tensor o, torch::Tensor m, torch::Tensor wg, torch::Tensor wo, torch::Tensor lnw, torch::Tensor lnb, double eps,
                                 torch::Tensor wa, torch::Tensor wb, torch::Tensor wst, torch::Tensor tgw, torch::Tensor tgb, double eps_t) {
  auto bf = [](const torch::Tensor& t, int64_t n, const char* what) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous() && t.numel() == n, what, ": contiguous bf16 of ", n, " elements"); };
  TORCH_CHECK(m.dim() == 3 && m.size(2) == 64, "m: [S, N, 64]");
  const int64_t S = m.size(0), N = m.size(1);
  bf(m, S * N * 64, "m"); bf(o, S * N * 64, "o"); bf(wg, 4096, "wg"); bf(wo, 4096, "wo"); bf(wa, 16384, "wa"); bf(wb, 16384, "wb"); bf(wst, 16384, "wst");
  for (const auto* v : {&lnw, &lnb, &tgw, &tgb})
    TORCH_CHECK(v->is_cuda() && v->scalar_type() == at::kFloat && v->is_contiguous() && v->numel() == 64, "LayerNorm vectors: fp32 [64]");
  auto out = torch::empty_like(m);
  auto rows = [&](const torch::Tensor& t) {
    const uint64_t d[3] = {64, (uint64_t)N, (uint64_t)S}, st[2] = {128, (uint64_t)N * 128}; const uint32_t b[3] = {64, 1, 64};
    return make_map(t.data_ptr(), 3, d, st, b); };
  auto wmap = [&](const torch::Tensor& t) {
    const uint64_t d[2] = {64, (uint64_t)t.numel() / 64}, st[1] = {128}; const uint32_t b[2] = {64, 64};
    return make_map(t.data_ptr(), 2, d, st, b); };
  auto f = [](const torch::Tensor& t) { return (const float*)t.data_ptr(); };
  P p{};
  p.mx = rows(m); p.mout = rows(out); p.mwg = wmap(wg); p.mwo = wmap(wo); p.mwa = wmap(wa); p.mwb = wmap(wb); p.mwst = wmap(wst);
  p.g1 = f(lnw); p.b1 = f(lnb); p.g2 = f(tgw); p.b2 = f(tgb); p.eps1 = (float)eps; p.eps2 = (float)eps_t;
  p.o = (const __nv_bfloat16*)o.data_ptr();
  const int64_t tiles = (S + 63) / 64 * N;
  TORCH_CHECK(tiles < (1ll << 30), "tiles");
  p.N = (int)N; p.S = (int)S; p.tiles = (int)tiles;
  static bool ready = false;
  if (!ready) { C10_CUDA_CHECK(cudaFuncSetAttribute(pwa_out_transition_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P_BYTES)); ready = true; }
  int dev, sms; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  pwa_out_transition_kernel<<<std::min<int>(p.tiles, sms), 128 * RWG, P_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pwa_out_transition", &pwa_out_transition, "sm90: MSA pair-weighted averaging's gated output projection + the MSA transition, bf16, d_msa 64, 8 x 8");
}
