// apb_rows_x_sm90.cu -- H100 (sm_90a) only: AttentionPairBias INFERENCE at the layouts the shared extension (apb_rows.cu) is not
// built for: d_pair 448 / 320 with 16 heads (Mol-1: d_single 384, 16 x 24) and 8 heads x 64 at d_single 512 with d_pair 512 (OpenDDE-v2's
// structural refiner). Only this file's extension (apb/__init__.py ``ext_x``) compiles it, so the shared source, the H100 / B200
// extensions built from it and their keys are untouched. The shared file's module body is kept (its PYBIND11_MODULE renamed into a plain
// function, called from this file's module, as apb_rows_sm100.cu does), then this file adds:
//
//   pair_bias_fwd_x    the shared bf16 pair -> bias pass (pair_bias_fwd_k, unchanged) instantiated at (16, 448), (16, 320) and (8, 512).
//                      Its K loop runs over the pair width in 32-column steps (UU = d_pair / 32: 14 at 448, 10 at 320), so a width that is
//                      a multiple of 32 but not of 128 runs exactly, no padded columns read or multiplied; past 256 the tile is 64 keys (4
//                      warps), 3 stages (448: 3 x 56 KB).
//   prep_x             ``prep`` for any (heads, head dim, d_pair) in ONE launch: W q | k | v | g, its bias, Wo, and Wf over all d_pair
//                      columns (the shared ``prep`` writes Wf over 128 columns; its callers then form a wide Wf in torch). The same
//                      arithmetic per element (each parameter rounded to bf16 first, then scaled).
//   pair_bias32_fwd_x  the fp32 pair -> bias pass of the TF32 path at (16, 448), (16, 320), (8, 512): pair_bias32x_fwd_k below, the
//                      shared pair_bias32_fwd_k with a partial last 128-column chunk when d_pair % 128 != 0 (lane l holds channels
//                      4 l + 128 v; in the last chunk only the lanes below (d_pair % 128) / 4 load, the others hold zeros that add
//                      nothing to the row sums or the head dots) and a plane row length LO >= L (a ragged L: the pair read as it is).
// SPDX-License-Identifier: Apache-2.0
// Modified from apb_rows.cu's pair_bias32_fwd_k (see licenses/THIRD_PARTY_NOTICES.md): partial last channel chunk; inference only (no
// row stats, no transposed copy), output planes of row length LO.
#include <torch/extension.h>
#pragma push_macro("PYBIND11_MODULE")
#undef PYBIND11_MODULE
#define PYBIND11_MODULE(name, variable) static void apb_shared_defs(pybind11::module_& variable)
#include "apb_rows.cu"
#pragma pop_macro("PYBIND11_MODULE")

namespace {

// ------------------------------------------------------------------------------------------------ bf16 pair -> bias
// z [NB, L, L, dp] bf16, w = Wf [nh, dp] bf16 -> out [nh, NB, lo, lo] (lo = LO > 0 ? LO : L; the real [L, L] block, the caller fills
// the pad), mask [NB, L] bool or None: the shared pass at the layouts of this file (``once``: its evict_first pair loads)
void pair_bias_fwd_x(at::Tensor z, at::Tensor w, c10::optional<at::Tensor> mask, at::Tensor out, int64_t NB, int64_t L, int64_t LO,
                     double eps, double neg, bool once) {
  chk(z, at::kBFloat16, "pair"); chk(w, at::kBFloat16, "wf"); chk(out, at::kBFloat16, "bias");
  const int64_t nh = w.size(0), dp = w.size(1);
  TORCH_CHECK((nh == 16 && (dp == 448 || dp == 320)) || (nh == 8 && dp == 512), "pair_bias_fwd_x: (16, 448), (16, 320) or (8, 512)");
  const int64_t lo = LO > 0 ? LO : L;
  TORCH_CHECK(NB >= 1 && (L % 16 == 0 || LO > L) && lo >= L && lo % 8 == 0 && z.numel() == NB * L * L * dp && w.numel() == nh * dp &&
                  out.numel() == nh * NB * lo * lo,
              "pair_bias_fwd_x shapes");
  if (mask) { chk(*mask, at::kBool, "mask"); TORCH_CHECK(mask->numel() == NB * L, "mask [NB, L]"); }
  const at::cuda::CUDAGuard gd(z.device());
  if (dp == 448) pair_bias_fwd_t<16, 448>(z, w, mask, out, nullptr, nullptr, L, eps, neg, NB, LO, once);
  else if (dp == 320) pair_bias_fwd_t<16, 320>(z, w, mask, out, nullptr, nullptr, L, eps, neg, NB, LO, once);
  else pair_bias_fwd_t<8, 512>(z, w, mask, out, nullptr, nullptr, L, eps, neg, NB, LO, once);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------------------ prep (any d_pair)
// prep_k with Wf / Wb over all G.dp columns
template <typename T>
__global__ void __launch_bounds__(256) prep_x_k(const T* __restrict__ WQ, const T* __restrict__ BQ, const T* __restrict__ WK,
    const T* __restrict__ WV, const T* __restrict__ WG, const T* __restrict__ WO, const T* __restrict__ WB, const float* __restrict__ LPW,
    bf* __restrict__ WP, bf* __restrict__ BV, bf* __restrict__ WOP, bf* __restrict__ WF, bf* __restrict__ WBO, Geo G, float qs, float ws) {
  const int W = G.nh * G.dhp, D = G.d;
  const long n1 = 4L * W * D / 8, n2 = WOP ? (long)D * W / 8 : 0, i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  if (i < n1) {
    const long e = i * 8, prow = e / D, col = e % D;
    const int blk = (int)(prow / W), rr = real_of(G, (int)(prow % W));
    uint4 u = zero;
    if (rr >= 0) {
      float f[8];
      load8<T>((blk == 0 ? WQ : blk == 1 ? WK : blk == 2 ? WV : WG) + (long)rr * D + col, f);
#pragma unroll
      for (int k = 0; k < 8; ++k) f[k] = rbf(f[k]);
      u = pack8(f, blk == 0 ? qs : 1.f);
    }
    *reinterpret_cast<uint4*>(WP + e) = u;
    return;
  }
  if (i < n1 + n2) {
    const long e = (i - n1) * 8, r = e / W, pc = e % W;
    const int rc = real_of(G, (int)pc);
    uint4 u = zero;
    if (rc >= 0) { float f[8]; load8<T>(WO + r * D + rc, f); u = pack8(f, 1.f); }
    *reinterpret_cast<uint4*>(WOP + e) = u;
    return;
  }
  const long j = i - n1 - n2;
  if (j < 4 * W) {
    const int rr = j < W ? real_of(G, (int)j) : -1;
    float v = 0.f;
    if (rr >= 0) { const T b = BQ[rr]; v = rbf(static_cast<float>(b)) * qs; }
    BV[j] = __float2bfloat16_rn(v);
  } else if (j < 4 * W + (long)G.nh * G.dp) {
    const int k = (int)(j - 4 * W);
    const float wb = rbf(static_cast<float>(WB[k]));
    WF[k] = __float2bfloat16_rn(wb * LPW[k % G.dp] * ws);
    if (WBO) WBO[k] = __float2bfloat16_rn(wb);
  }
}

// prep for heads x (real dh, memory dhp) at d_single = wq.size(1) and d_pair = wb.size(1); outputs as ``prep`` (wf / wbo [nh, dp])
void prep_x(at::Tensor wq, at::Tensor bq, at::Tensor wk, at::Tensor wv, at::Tensor wg, at::Tensor wo, at::Tensor wb, at::Tensor lpw,
            at::Tensor wp, at::Tensor bv, at::Tensor wop, at::Tensor wf, double qs, double ws, c10::optional<at::Tensor> wbo, int64_t dh,
            int64_t dhp) {
  const auto dt = wq.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kFloat, "prep_x: bf16 or fp32 weights");
  for (auto* t : {&bq, &wk, &wv, &wg, &wo, &wb}) chk(*t, dt, "prep_x: one weight dtype");
  for (auto* t : {&wp, &bv, &wop, &wf}) chk(*t, at::kBFloat16, "prep_x: bf16 outputs");
  chk(lpw, at::kFloat, "ln_pair.weight");
  Geo G{(int)wb.size(0), (int)dh, (int)dhp, (int)wq.size(1)};
  G.dp = (int)wb.size(1);
  const int64_t W = (int64_t)G.nh * G.dhp, D = G.d;
  TORCH_CHECK(dh % 8 == 0 && dhp % 8 == 0 && dh <= dhp && D % 8 == 0 && (int64_t)G.nh * dh == D, "prep_x geometry");
  TORCH_CHECK(wq.numel() == D * D && wo.numel() == D * D && wp.numel() == 4 * W * D && bv.numel() == 4 * W && wop.numel() == D * W &&
                  wf.numel() == (int64_t)G.nh * G.dp && lpw.numel() == G.dp,
              "prep_x shapes");
  if (wbo) { chk(*wbo, at::kBFloat16, "wbo"); TORCH_CHECK(wbo->numel() == (int64_t)G.nh * G.dp, "wbo [NH, dp]"); }
  const at::cuda::CUDAGuard gd(wq.device());
  const long n = 4L * W * D / 8 + (long)D * W / 8 + 4 * W + (long)G.nh * G.dp;
  const unsigned grid = (unsigned)((n + 255) / 256);
  if (dt == at::kBFloat16)
    prep_x_k<bf><<<grid, 256, 0, S()>>>(CP<bf>(wq), CP<bf>(bq), CP<bf>(wk), CP<bf>(wv), CP<bf>(wg), CP<bf>(wo), CP<bf>(wb), CP<float>(lpw),
        P<bf>(wp), P<bf>(bv), P<bf>(wop), P<bf>(wf), wbo ? P<bf>(*wbo) : nullptr, G, (float)qs, (float)ws);
  else
    prep_x_k<float><<<grid, 256, 0, S()>>>(CP<float>(wq), CP<float>(bq), CP<float>(wk), CP<float>(wv), CP<float>(wg), CP<float>(wo),
        CP<float>(wb), CP<float>(lpw), P<bf>(wp), P<bf>(bv), P<bf>(wop), P<bf>(wf), wbo ? P<bf>(*wbo) : nullptr, G, (float)qs, (float)ws);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------------------ fp32 pair -> bias (TF32 path)
// pair_bias32_fwd_k (apb_rows.cu) for a pair width that is a multiple of 64: V = ceil(DPW / 128) chunks of 128 channels,
// the last one live on the lanes below VT = (DPW % 128) / 4. Dead slots load nothing and are zero (also after the mean is taken off), so
// the row sums and the head dots are those of the DPW real channels (DPW % 128 == 0: every slot live, the shared kernel's arithmetic).
// Inference only: no ST, no TP; OUT planes [NH, LO, LO] (the real [L, L] block written).
template <int NH, int DPW>
__global__ void __launch_bounds__(32 * fw32<NH>()) pair_bias32x_fwd_k(const float* __restrict__ Z, const float* __restrict__ WF,
    const bool* __restrict__ MASK, float* __restrict__ OUT, float* __restrict__ TP, float2* __restrict__ ST, int L, int LO, float eps,
    float neg) {
  constexpr int NHP = nhp32<NH>(), R = r32<NH>(), V = (DPW + 127) / 128, VF = DPW / 128, VT = (DPW % 128) / 4, FW = fw32<NH>(),
                NTH = 32 * FW, IT = 32 / R / FW;
  static_assert(DPW % 64 == 0, "a pair width that is a multiple of 64");
  extern __shared__ __align__(16) float sm32[];
  float* wsm = sm32;                                                        // [NH][DPW]
  float* ts = sm32 + NH * DPW;                                              // [NHP][33]
  for (int k = threadIdx.x; k < NH * DPW / 4; k += NTH) reinterpret_cast<float4*>(wsm)[k] = reinterpret_cast<const float4*>(WF)[k];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const bool tail = lane < VT;                                              // this lane's slot of the last chunk is a channel
  const int tpr = L / 32;
  const long ntile = (long)L * tpr;
  constexpr bool PF = (R == 2 && V >= 2) || R == 1;
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 xn[IT][R][V];
  auto load_tile = [&](long tt) {
    const long rb = (long)(tt / tpr) * L + (int)(tt % tpr) * 32;
#pragma unroll
    for (int it = 0; it < IT; ++it)
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < V; ++v)
          xn[it][r][v] = (v < VF || tail)
                             ? __ldg(reinterpret_cast<const float4*>(Z + (rb + (warp * IT + it) * R + r) * DPW + 4 * lane + 128 * v))
                             : z4;
  };
  if (PF && (long)blockIdx.x < ntile) load_tile(blockIdx.x);
  for (long t = blockIdx.x; t < ntile; t += gridDim.x) {
    const int i = (int)(t / tpr), j0 = (int)(t % tpr) * 32;
    if (!PF) load_tile(t);
    float4 xc[IT][R][V];
#pragma unroll
    for (int it = 0; it < IT; ++it)
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < V; ++v) xc[it][r][v] = xn[it][r][v];
    if (PF && t + gridDim.x < ntile) load_tile(t + gridDim.x);
#pragma unroll
    for (int it = 0; it < IT; ++it) {
      const int k0 = (warp * IT + it) * R;
      float4 x[R][V];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < V; ++v) x[r][v] = xc[it][r][v];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float s = 0.f;
#pragma unroll
        for (int v = 0; v < V; ++v) s += (x[r][v].x + x[r][v].y) + (x[r][v].z + x[r][v].w);
        const float mean = warp_sum(s) * (1.f / DPW);
        float q = 0.f;
#pragma unroll
        for (int v = 0; v < V; ++v) {
          x[r][v] = (v < VF || tail) ? make_float4(x[r][v].x - mean, x[r][v].y - mean, x[r][v].z - mean, x[r][v].w - mean) : z4;
          q += (x[r][v].x * x[r][v].x + x[r][v].y * x[r][v].y) + (x[r][v].z * x[r][v].z + x[r][v].w * x[r][v].w);
        }
        const float rstd = rsqrtf(warp_sum(q) * (1.f / DPW) + eps);
#pragma unroll
        for (int v = 0; v < V; ++v) x[r][v] = make_float4(x[r][v].x * rstd, x[r][v].y * rstd, x[r][v].z * rstd, x[r][v].w * rstd);
        if (ST != nullptr && lane == 0) ST[(long)i * L + j0 + k0 + r] = make_float2(mean, rstd);
      }
      float a[32];
#pragma unroll
      for (int h = 0; h < NHP; ++h) {
        if (h < NH) {
          float4 w[V];
#pragma unroll
          for (int v = 0; v < V; ++v) w[v] = (v < VF || tail) ? *reinterpret_cast<const float4*>(wsm + h * DPW + 4 * lane + 128 * v) : z4;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            float d = 0.f;
#pragma unroll
            for (int v = 0; v < V; ++v) d = fmaf(x[r][v].x, w[v].x, fmaf(x[r][v].y, w[v].y, fmaf(x[r][v].z, w[v].z, fmaf(x[r][v].w, w[v].w, d))));
            a[r * NHP + h] = d;
          }
        } else {
#pragma unroll
          for (int r = 0; r < R; ++r) a[r * NHP + h] = 0.f;
        }
      }
      rs_step<32>(a, lane); rs_step<16>(a, lane); rs_step<8>(a, lane); rs_step<4>(a, lane); rs_step<2>(a, lane);
      const int h = lane % NHP, r = lane / NHP;
      if (h < NH) ts[h * 33 + k0 + r] = a[0];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NH * 32; e += NTH) {                       // position j0 + l holds key j0 + kperm8(l)
      const int h = e >> 5, l = e & 31, key = kperm8(l);
      const float v = (MASK == nullptr || MASK[j0 + key]) ? ts[h * 33 + key] : neg;
      OUT[((long)h * LO + i) * LO + j0 + l] = v;
      if (TP != nullptr) TP[((long)h * L + j0 + key) * L + kinv8(i)] = v;   // training (LO == L)
    }
    __syncthreads();
  }
}

template <int NH, int DPW>
void pair32x_launch(const at::Tensor& z, const at::Tensor& wf, const c10::optional<at::Tensor>& mask, at::Tensor& out, int64_t L, int64_t LO,
                    float eps, float neg) {
  auto k = pair_bias32x_fwd_k<NH, DPW>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32f<NH, DPW>()));
  const long ntile = L * (L / 32);
  const unsigned grid = (unsigned)std::min<long>((long)(2048 / (32 * fw32<NH>())) * nsm_of(z), ntile);
  k<<<grid, 32 * fw32<NH>(), smem32f<NH, DPW>(), S()>>>(CP<float>(z), CP<float>(wf), mask ? CP<bool>(*mask) : nullptr, P<float>(out), nullptr,
                                                     nullptr, (int)L, (int)LO, eps, neg);
}
// z [L L, dp] fp32, wf [nh, dp] fp32 (scaled by the caller), mask [L] bool or None -> out [nh, lo, lo] fp32 in the TF32 core's key order:
// the real [L, L] block of planes of row length lo = LO > 0 ? LO : L (a ragged L read as it is; the caller fills the pad)
void pair_bias32_fwd_x(at::Tensor z, at::Tensor wf, c10::optional<at::Tensor> mask, at::Tensor out, int64_t L, int64_t LO, double eps,
                       double neg) {
  chk(z, at::kFloat, "pair"); chk(wf, at::kFloat, "wf"); chk(out, at::kFloat, "bias");
  const int64_t nh = wf.size(0), dp = wf.size(1), lo = LO > 0 ? LO : L;
  TORCH_CHECK((nh == 16 && (dp == 448 || dp == 320)) || (nh == 8 && dp == 512), "pair_bias32_fwd_x: (16, 448), (16, 320) or (8, 512)");
  TORCH_CHECK(L % 32 == 0 && lo >= L && z.numel() == L * L * dp && out.numel() == nh * lo * lo, "pair_bias32_fwd_x shapes");
  if (mask) { chk(*mask, at::kBool, "mask"); TORCH_CHECK(mask->numel() == L, "mask [L]"); }
  const at::cuda::CUDAGuard gd(z.device());
  if (dp == 448) pair32x_launch<16, 448>(z, wf, mask, out, L, lo, (float)eps, (float)neg);
  else if (dp == 320) pair32x_launch<16, 320>(z, wf, mask, out, L, lo, (float)eps, (float)neg);
  else pair32x_launch<8, 512>(z, wf, mask, out, L, lo, (float)eps, (float)neg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ================================================================================================ training (X_CASES)
// Geometry of a (heads, d_single, d_pair) of this file: heads x (real dh, memory dhp) (no padding at these layouts: dh = dhp)
Geo geo_x(int64_t nh, int64_t d, int64_t dp, int64_t dh, int64_t dhp) {
  TORCH_CHECK((nh == 16 && d == 384 && (dp == 448 || dp == 320) && dh == 24 && dhp == 32) ||
                  (nh == 8 && d == 512 && dp == 512 && dh == 64 && dhp == 64),
              "X layouts: 16 x 24 (32 wide) at 384 with d_pair 448 / 320, or 8 x 64 at 512 with d_pair 512");
  Geo G{(int)nh, (int)dh, (int)dhp, (int)d};
  G.dp = (int)dp;
  return G;
}

// bf16 training forward of the pair pass: the bias plus the row stats and the unmasked fp32 bias the wide backward reads
void pair_bias_fwd_train_x(at::Tensor z, at::Tensor w, c10::optional<at::Tensor> mask, at::Tensor out, at::Tensor stats, at::Tensor unmasked,
                           int64_t L, double eps, double neg, bool once) {
  chk(z, at::kBFloat16, "pair"); chk(w, at::kBFloat16, "wf"); chk(out, at::kBFloat16, "bias");
  chk(stats, at::kFloat, "stats"); chk(unmasked, at::kFloat, "unmasked");
  const int64_t nh = w.size(0), dp = w.size(1);
  TORCH_CHECK((nh == 16 && (dp == 448 || dp == 320)) || (nh == 8 && dp == 512), "pair_bias_fwd_train_x: (16, 448), (16, 320) or (8, 512)");
  TORCH_CHECK(L % 16 == 0 && z.numel() == L * L * dp && out.numel() == nh * L * L && stats.numel() == 2 * L * L && unmasked.numel() == nh * L * L,
              "pair_bias_fwd_train_x shapes");
  if (mask) { chk(*mask, at::kBool, "mask"); TORCH_CHECK(mask->numel() == L, "mask [L]"); }
  const at::cuda::CUDAGuard gd(z.device());
  float2* st = reinterpret_cast<float2*>(stats.data_ptr());
  float* bu = P<float>(unmasked);
  if (dp == 448) pair_bias_fwd_t<16, 448>(z, w, mask, out, st, bu, L, eps, neg, 1, 0, once);
  else if (dp == 320) pair_bias_fwd_t<16, 320>(z, w, mask, out, st, bu, L, eps, neg, 1, 0, once);
  else pair_bias_fwd_t<8, 512>(z, w, mask, out, st, bu, L, eps, neg, 1, 0, once);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// pair_bias_bwd_wide_k (apb_rows.cu) with a last chunk narrower than 128 columns (d_pair 448 / 320: 64 columns): the chunk's second
// 64-column TMA box lies past the row and is zero-filled by the tensor map (its bytes still count to the barrier), the B words of columns
// past the row are 0, and only the chunk's real columns are stored (dpair) or accumulated (dWf). The full chunks are the shared kernel's
// arithmetic.
template <int NH>
__global__ void __launch_bounds__(256, bwd_bps<NH>()) pair_bias_bwd_wide_x_k(const __grid_constant__ CUtensorMap tmz,
    const __grid_constant__ CUtensorMap tmd, const bf* __restrict__ W, const float2* __restrict__ ST, const float* __restrict__ BU,
    bf* __restrict__ DZ, float* __restrict__ AWF, float* __restrict__ AHS, int L, int dpw, int c0, int acc_stride) {
  constexpr int NT8 = nhp<NH>() / 8, BW = NT8, BT = bwd_tile<NH>(), NSB = bwd_stages<NH>();
  constexpr int RING = NSB * BT > 8 * (NH * DP + NH) * 4 ? NSB * BT : 8 * (NH * DP + NH) * 4;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + RING);
  uint32_t* bwt = reinterpret_cast<uint32_t*>(smem + RING + 64);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const int ntj = (L + 127) / 128, cols = min(128, dpw - c0);             // the chunk's real columns (64 or 128)
  const long ntiles = (long)L * ntj, LL = (long)L * L;
  const float inv = 1.f / (float)dpw;
  auto issue = [&](long n) {
    const long t = blockIdx.x + n * gridDim.x;
    if (t >= ntiles) return;
    const int i = (int)(t / ntj), j0 = (int)(t % ntj) * 128;
    uint64_t* fb = &full[n % NSB];
    const uint32_t st = su32(smem + (n % NSB) * BT);
    mbar_expect_tx(fb, BT);
    const int row = i * L + j0;
    tma2d(st, &tmz, c0, row, fb);
    tma2d(st + BT_PAIR / 2, &tmz, c0 + 64, row, fb);                         // past the row: zero-filled
    tma3d(st + BT_PAIR, &tmd, j0, i, 0, fb);
  };
  if (threadIdx.x == 0) {
    for (int k = 0; k < NSB; ++k) mbar_init(&full[k], 1);
    mbar_fence_init();
  }
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      const int col = c0 + 32 * (t >> 2) + 8 * (g >> 1) + 2 * (t & 3) + (g & 1);
#pragma unroll
      for (int k = 0; k < BW; ++k)
        bwt[((t >> 2) * 32 + lane) * 4 * BW + (t & 3) * BW + k] =
            2 * q + 8 * k < NH && col < dpw
                ? pack2(__bfloat162float(W[(2 * q + 8 * k) * dpw + col]), __bfloat162float(W[(2 * q + 1 + 8 * k) * dpw + col]))
                : 0u;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0)
    for (int k = 0; k < NSB; ++k) issue(k);
  float sw0[NT8], sw1[NT8];
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    float sw = 0.f;
    for (int c = 8 * q; c < dpw; c += 32)
#pragma unroll
      for (int e = 0; e < 8; ++e) sw += g + 8 * nt < NH ? __bfloat162float(W[(g + 8 * nt) * dpw + c + e]) : 0.f;
    sw = quad_sum(sw);
    sw0[nt] = __shfl_sync(0xffffffffu, sw, 8 * q); sw1[nt] = __shfl_sync(0xffffffffu, sw, 8 * q + 4);
  }
  float acc[8][NT8][4] = {};
  float hsum[NT8] = {}, corr[NT8] = {};
  const uint32_t lrow = (uint32_t)((lane & 7) + ((lane >> 4) << 3)), lcol = (uint32_t)(((lane >> 3) & 1) * 8);
  const int rb = warp * 16;
  for (long n = 0;; ++n) {
    const long t = blockIdx.x + n * gridDim.x;
    if (t >= ntiles) break;
    const int i = (int)(t / ntj), j0 = (int)(t % ntj) * 128, rows = min(128, L - j0), st = (int)(n % NSB);
    mbar_wait(&full[st], (uint32_t)((n / NSB) & 1));
    const uint8_t* tile = smem + st * BT;
    const uint32_t tb = su32(tile);
    const float* dbs = reinterpret_cast<const float*>(tile + BT_PAIR);
    if (rb < rows) {
      const long R = (long)i * L + j0 + rb;
      const float2 t0 = ST[R + g], t1 = ST[R + g + 8];
      const float mu0 = t0.x, rs0 = t0.y, mu1 = t1.x, rs1 = t1.y;
      float d0[NT8][2], d1[NT8][2], s1a = 0.f, s1b = 0.f, s2a = 0.f, s2b = 0.f;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int h = 2 * q + j + 8 * nt;
          const bool live = h < NH;
          d0[nt][j] = live ? dbs[h * 128 + rb + g] : 0.f;
          d1[nt][j] = live ? dbs[h * 128 + rb + g + 8] : 0.f;
          if (live) {
            s2a = fmaf(d0[nt][j], __ldg(BU + h * LL + R + g), s2a);
            s2b = fmaf(d1[nt][j], __ldg(BU + h * LL + R + g + 8), s2b);
          }
        }
        s1a += d0[nt][0] * sw0[nt] + d0[nt][1] * sw1[nt]; s1b += d1[nt][0] * sw0[nt] + d1[nt][1] * sw1[nt];
      }
      uint32_t ad0[NT8], ad1[NT8];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) { ad0[nt] = pack2(d0[nt][0], d0[nt][1]); ad1[nt] = pack2(d1[nt][0], d1[nt][1]); }
      auto dxhat = [&](int u, float (&c)[4][4], uint32_t (&u0)[4], uint32_t (&u1)[4]) {
        const uint4 x0v = lds128(tb + swz(rb + g, 32 * u + 8 * q)), x1v = lds128(tb + swz(rb + g + 8, 32 * u + 8 * q));
        u0[0] = x0v.x; u0[1] = x0v.y; u0[2] = x0v.z; u0[3] = x0v.w; u1[0] = x1v.x; u1[1] = x1v.y; u1[2] = x1v.z; u1[3] = x1v.w;
        uint32_t bw4[4 * BW];
#pragma unroll
        for (int k = 0; k < BW; ++k) {
          const uint4 bv = lds128(su32(bwt + (u * 32 + lane) * 4 * BW + 4 * k));
          bw4[4 * k] = bv.x; bw4[4 * k + 1] = bv.y; bw4[4 * k + 2] = bv.z; bw4[4 * k + 3] = bv.w;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          c[k][0] = c[k][1] = c[k][2] = c[k][3] = 0.f;
#pragma unroll
          for (int p = 0; p + 1 < NT8; p += 2)
            mma16816(c[k], ad0[p], ad1[p], ad0[p + 1], ad1[p + 1], bw4[BW * k + p], bw4[BW * k + p + 1]);
          if constexpr (NT8 & 1) mma1688(c[k], ad0[NT8 - 1], ad1[NT8 - 1], bw4[BW * k + NT8 - 1]);
        }
      };
      const float S1a = quad_sum(s1a), S1b = quad_sum(s1b), S2a = quad_sum(s2a), S2b = quad_sum(s2b);
      const float m1a = S1a * inv, m1b = S1b * inv, m2a = S2a * inv, m2b = S2b * inv;
      const float ka = -rs0 * rs0 * m2a, kb = -rs1 * rs1 * m2b;
      const float ca = rs0 * (rs0 * m2a * mu0 - m1a), cb = rs1 * (rs1 * m2b * mu1 - m1b);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (32 * u >= cols) break;                                           // past the row (the narrow last chunk)
        float c[4][4]; uint32_t u0[4], u1[4];
        dxhat(u, c, u0, u1);
        uint32_t o0[4], o1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 x0 = unpack2(u0[k]), x1 = unpack2(u1[k]);
          o0[k] = pack2(fmaf(rs0, c[k][0], fmaf(ka, x0.x, ca)), fmaf(rs0, c[k][1], fmaf(ka, x0.y, ca)));
          o1[k] = pack2(fmaf(rs1, c[k][2], fmaf(kb, x1.x, cb)), fmaf(rs1, c[k][3], fmaf(kb, x1.y, cb)));
        }
        *reinterpret_cast<uint4*>(DZ + (R + g) * dpw + c0 + 32 * u + 8 * q) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<uint4*>(DZ + (R + g + 8) * dpw + c0 + 32 * u + 8 * q) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
      }
      const float ra = __shfl_sync(0xffffffffu, rs0, 8 * q), rb_ = __shfl_sync(0xffffffffu, rs0, 8 * q + 4);
      const float rc = __shfl_sync(0xffffffffu, rs1, 8 * q), rd = __shfl_sync(0xffffffffu, rs1, 8 * q + 4);
      const float ma = __shfl_sync(0xffffffffu, mu0, 8 * q), mb = __shfl_sync(0xffffffffu, mu0, 8 * q + 4);
      const float mc = __shfl_sync(0xffffffffu, mu1, 8 * q), md = __shfl_sync(0xffffffffu, mu1, 8 * q + 4);
      uint32_t db0[NT8], db1[NT8];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const bool live = g + 8 * nt < NH;
        const float2 e01 = live ? *reinterpret_cast<const float2*>(dbs + (g + 8 * nt) * 128 + rb + 2 * q) : make_float2(0.f, 0.f);
        const float2 e89 = live ? *reinterpret_cast<const float2*>(dbs + (g + 8 * nt) * 128 + rb + 2 * q + 8) : make_float2(0.f, 0.f);
        const float aa = ra * e01.x, ab = rb_ * e01.y, ac = rc * e89.x, ad = rd * e89.y;
        hsum[nt] += e01.x + e01.y + e89.x + e89.y;
        corr[nt] += aa * ma + ab * mb + ac * mc + ad * md;
        db0[nt] = pack2(aa, ab); db1[nt] = pack2(ac, ad);
      }
#pragma unroll
      for (int mt = 0; mt < 8; ++mt) {
        if (16 * mt >= cols) break;
        uint32_t a[4];
        ldsm_x4_trans(a, tb + swz(rb + (int)lrow, 16 * mt + (int)lcol));
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) mma16816(acc[mt][nt], a[0], a[1], a[2], a[3], db0[nt], db1[nt]);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) issue(n + NSB);
  }
  constexpr int RS = NH * DP + NH;
  float* red = reinterpret_cast<float*>(smem);
  float* pw = red + warp * RS;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    const float cq = quad_sum(corr[nt]), hq = quad_sum(hsum[nt]);
    const float cc0 = __shfl_sync(0xffffffffu, cq, 8 * q), cc1 = __shfl_sync(0xffffffffu, cq, 8 * q + 4);
    const int h0 = 2 * q + 8 * nt;
    if (h0 < NH) {
#pragma unroll
      for (int mt = 0; mt < 8; ++mt) {
        pw[h0 * DP + 16 * mt + g] = acc[mt][nt][0] - cc0; pw[(h0 + 1) * DP + 16 * mt + g] = acc[mt][nt][1] - cc1;
        pw[h0 * DP + 16 * mt + g + 8] = acc[mt][nt][2] - cc0; pw[(h0 + 1) * DP + 16 * mt + g + 8] = acc[mt][nt][3] - cc1;
      }
    }
    if (q == 0 && g + 8 * nt < NH) pw[NH * DP + g + 8 * nt] = hq;
  }
  __syncthreads();
  for (int c = threadIdx.x; c < RS; c += 256) {
    if (c >= NH * DP && c0 != 0) continue;
    if (c < NH * DP && c % DP >= cols) continue;                            // past the row
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w * RS + c];
    float* dst = c < NH * DP ? AWF + (long)(c / DP) * dpw + c0 + (c % DP) : AHS + (c - NH * DP);
    if (acc_stride) dst[(long)blockIdx.x * acc_stride] = v;
    else atomicAdd(dst, v);
  }
}

// the wide pair backward at the X layouts: 448 / 320 (16 heads) per 128-column chunk with a narrow last chunk; 512 with 8 heads on the shared
// pair_bias_bwd_wide_k (every chunk full); acc as acc_n(H, d, dp) with the geometry of geo_x; ``blocks``: as pair_bias_bwd_grid
void pair_bias_bwd_wide_x(at::Tensor z, at::Tensor dbias, at::Tensor w, at::Tensor stats, at::Tensor unmasked, at::Tensor dz, at::Tensor acc,
                          int64_t L, int64_t d, int64_t dh, int64_t dhp, int64_t blocks) {
  chk(z, at::kBFloat16, "pair"); chk(dbias, at::kFloat, "dbias"); chk(w, at::kBFloat16, "wf"); chk(dz, at::kBFloat16, "dpair");
  chk(stats, at::kFloat, "stats"); chk(unmasked, at::kFloat, "unmasked");
  const int64_t nh = w.size(0), dp = w.size(1);
  const Geo G = geo_x(nh, d, dp, dh, dhp);
  chk_acc(acc, G);
  TORCH_CHECK(L % 16 == 0 && z.numel() == L * L * dp && dz.numel() == L * L * dp && dbias.numel() == nh * L * L && stats.numel() == 2 * L * L
              && unmasked.numel() == nh * L * L, "pair_bias_bwd_wide_x shapes");
  const at::cuda::CUDAGuard gd(z.device());
  const cuuint64_t zd[2] = {(cuuint64_t)dp, (cuuint64_t)(L * L)}, zs[1] = {(cuuint64_t)dp * 2};
  const cuuint32_t zb[2] = {64, 128};
  const CUtensorMap mz = tensor_map(z.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, zd, zs, zb, CU_TENSOR_MAP_SWIZZLE_128B);
  const cuuint64_t dd[3] = {(cuuint64_t)L, (cuuint64_t)L, (cuuint64_t)nh}, ds[2] = {(cuuint64_t)L * 4, (cuuint64_t)(L * L * 4)};
  const cuuint32_t db[3] = {128, 1, (cuuint32_t)nh};
  const CUtensorMap md = tensor_map(dbias.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, dd, ds, db, CU_TENSOR_MAP_SWIZZLE_NONE);
  const long ntiles = L * ((L + 127) / 128);
  float* awf = P<float>(acc) + 2 * G.d + width(G);
  const int stride = acc.dim() == 2 ? (int)acc.size(1) : 0;
  auto run = [&](auto k, int bps, int smem) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const unsigned grid = (unsigned)std::min<long>(blocks > 0 ? blocks : (long)bps * nsm_of(z), ntiles);
    for (int c0 = 0; c0 < dp; c0 += DP)
      k<<<grid, 256, smem, S()>>>(mz, md, CP<bf>(w), CP<float2>(stats), CP<float>(unmasked), P<bf>(dz), awf, awf + nh * dp, (int)L, (int)dp,
                                  c0, stride);
  };
  if (nh == 8) run(pair_bias_bwd_wide_k<8>, bwd_bps<8>(), bwd_smem<8>());
  else run(pair_bias_bwd_wide_x_k<16>, bwd_bps<16>(), bwd_smem<16>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// gate_bwd at 8 x 64 (W = 512: a head is 4 lanes of 16 columns); the other X layout (16 x 24, 32 wide) is the shared gate_bwd's
void gate_bwd_x(at::Tensor dog, at::Tensor o, at::Tensor qkvg, at::Tensor dob, at::Tensor dd, at::Tensor dqkvg) {
  const int64_t M = o.size(0), W = o.size(1);
  chk(dog, at::kBFloat16, "dog"); chk(o, at::kFloat, "o"); chk(dob, at::kBFloat16, "dob"); chk(dd, at::kFloat, "dd");
  chk(dqkvg, at::kBFloat16, "dqkvg");
  TORCH_CHECK(W == 512 && dd.size(0) == 8, "gate_bwd_x: 8 x 64");
  const at::cuda::CUDAGuard gd(o.device());
  gate_bwd_k<4, 4><<<blocks(M), NT, 0, S()>>>(CP<bf>(dog), CP<float>(o), CP<bf>(qkvg), P<bf>(dob), P<float>(dd), P<bf>(dqkvg), (int)M);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// finalize at the X layouts (geo_x instead of geo): the same reduce and kernel as ``finalize``
void finalize_x(at::Tensor dwp, at::Tensor dwo, at::Tensor acc, at::Tensor wb, at::Tensor lpw, std::vector<at::Tensor> out, int64_t rows_a,
                int64_t rows_b, int64_t dh, int64_t dhp) {
  chk(dwp, at::kFloat, "dwp"); chk(dwo, at::kFloat, "dwo"); chk(wb, at::kBFloat16, "wb"); chk(lpw, at::kFloat, "lpw");
  const Geo G = geo_x(wb.size(0), dwp.size(1), wb.size(1), dh, dhp);
  const int64_t W = width(G), D = G.d;
  chk_acc(acc, G);
  TORCH_CHECK(dwp.numel() == 4 * W * D && dwo.numel() == D * W && lpw.numel() == G.dp, "finalize_x: dwp [4 W, D], dwo [D, W], lpw [d_pair]");
  TORCH_CHECK(out.size() == 10, "finalize_x: 10 outputs");
  for (int i = 0; i < 10; ++i) chk(out[i], at::kFloat, "finalize_x output");
  TORCH_CHECK(acc.dim() == 2 && rows_a >= 1 && rows_b >= 1 && rows_a <= acc.size(0) && rows_b <= acc.size(0), "finalize_x: partial rows");
  const at::cuda::CUDAGuard gd(dwp.device());
  auto total = at::empty({acc.size(1)}, acc.options());
  acc_reduce_k<<<(unsigned)((acc.size(1) + 31) / 32), 32 * RED_WARPS, 0, S()>>>(CP<float>(acc), P<float>(total), (int)acc.size(1),
      (int)(2 * D + W), (int)rows_a, (int)rows_b);
  const long n = 5L * D * D / 4 + 3 * D + G.nh * G.dp + G.dp;
  finalize_k<<<(unsigned)((n + 255) / 256), 256, 0, S()>>>(CP<float>(dwp), CP<float>(dwo), CP<float>(total), CP<bf>(wb), CP<float>(lpw),
      P<float>(out[2]), P<float>(out[4]), P<float>(out[5]), P<float>(out[6]), P<float>(out[7]), P<float>(out[0]), P<float>(out[1]),
      P<float>(out[3]), P<float>(out[9]), P<float>(out[8]), G);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------------------------------------ fp32 training (TF32 path)
// pair_bias32_bwd_k (apb_rows.cu) with V = ceil(DPW / 128) chunks, the last live on the lanes below VT (448 / 320); 512 every slot live
template <int NH, int DPW>
__global__ void __launch_bounds__(32 * BW32) pair_bias32x_bwd_k(const float* __restrict__ Z, const float2* __restrict__ ST,
    const float* __restrict__ DB, const float* __restrict__ WF, float* __restrict__ DZ, int L) {
  constexpr int NHP = nhp32<NH>(), R = 2, V = (DPW + 127) / 128, VF = DPW / 128, VT = (DPW % 128) / 4;
  extern __shared__ __align__(16) float sm32[];
  float* wsm = sm32;
  for (int k = threadIdx.x; k < NH * DPW / 4; k += 32 * BW32) reinterpret_cast<float4*>(wsm)[k] = reinterpret_cast<const float4*>(WF)[k];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const bool tail = lane < VT;
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float* ts = sm32 + NH * DPW + warp * NHP * 33;
  const int tpr = L / 32;
  const long ntile = (long)L * tpr, LL = (long)L * L;
  for (long t = (long)blockIdx.x * BW32 + warp; t < ntile; t += (long)gridDim.x * BW32) {
    const int i = (int)(t / tpr), j0 = (int)(t % tpr) * 32;
    const long row0 = (long)i * L + j0;
#pragma unroll 4
    for (int h = 0; h < NH; ++h) ts[h * 33 + lane] = DB[h * LL + row0 + lane];
    __syncwarp();
    for (int k0 = 0; k0 < 32; k0 += R) {
      float4 x[R][V], d[R][V];
      float2 st[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        st[r] = ST[row0 + k0 + r];
#pragma unroll
        for (int v = 0; v < V; ++v) {
          const float4 z = (v < VF || tail) ? *reinterpret_cast<const float4*>(Z + (row0 + k0 + r) * DPW + 4 * lane + 128 * v) : z4;
          x[r][v] = (v < VF || tail) ? make_float4((z.x - st[r].x) * st[r].y, (z.y - st[r].x) * st[r].y, (z.z - st[r].x) * st[r].y,
                                                   (z.w - st[r].x) * st[r].y)
                                     : z4;
          d[r][v] = z4;
        }
      }
      for (int h = 0; h < NH; ++h) {
        float4 w[V];
#pragma unroll
        for (int v = 0; v < V; ++v) w[v] = (v < VF || tail) ? *reinterpret_cast<const float4*>(wsm + h * DPW + 4 * lane + 128 * v) : z4;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const float g = ts[h * 33 + k0 + r];
#pragma unroll
          for (int v = 0; v < V; ++v)
            d[r][v] = make_float4(fmaf(g, w[v].x, d[r][v].x), fmaf(g, w[v].y, d[r][v].y), fmaf(g, w[v].z, d[r][v].z), fmaf(g, w[v].w, d[r][v].w));
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float s1 = 0.f, s2 = 0.f;
#pragma unroll
        for (int v = 0; v < V; ++v) {
          s1 += (d[r][v].x + d[r][v].y) + (d[r][v].z + d[r][v].w);
          s2 += (d[r][v].x * x[r][v].x + d[r][v].y * x[r][v].y) + (d[r][v].z * x[r][v].z + d[r][v].w * x[r][v].w);
        }
        const float m1 = warp_sum(s1) * (1.f / DPW), m2 = warp_sum(s2) * (1.f / DPW), rs = st[r].y;
#pragma unroll
        for (int v = 0; v < V; ++v)
          if (v < VF || tail)
            *reinterpret_cast<float4*>(DZ + (row0 + k0 + r) * DPW + 4 * lane + 128 * v) =
                make_float4(rs * (d[r][v].x - m1 - x[r][v].x * m2), rs * (d[r][v].y - m1 - x[r][v].y * m2),
                            rs * (d[r][v].z - m1 - x[r][v].z * m2), rs * (d[r][v].w - m1 - x[r][v].w * m2));
      }
    }
    __syncwarp();
  }
}

// fp32 training forward pass (stats + the transposed bias of the dK / dV pass) and backward at the X pairs
void pair_bias32_fwd_train_x(at::Tensor z, at::Tensor wf, c10::optional<at::Tensor> mask, at::Tensor out, at::Tensor stats, at::Tensor tp,
                             int64_t L, double eps, double neg) {
  chk(z, at::kFloat, "pair"); chk(wf, at::kFloat, "wf"); chk(out, at::kFloat, "bias"); chk(stats, at::kFloat, "stats"); chk(tp, at::kFloat, "bias_tp");
  const int64_t nh = wf.size(0), dp = wf.size(1);
  TORCH_CHECK((nh == 16 && (dp == 448 || dp == 320)) || (nh == 8 && dp == 512), "pair_bias32_fwd_train_x: (16, 448), (16, 320) or (8, 512)");
  TORCH_CHECK(L % 32 == 0 && z.numel() == L * L * dp && out.numel() == nh * L * L && tp.numel() == nh * L * L && stats.numel() == 2 * L * L,
              "pair_bias32_fwd_train_x shapes");
  if (mask) { chk(*mask, at::kBool, "mask"); TORCH_CHECK(mask->numel() == L, "mask [L]"); }
  const at::cuda::CUDAGuard gd(z.device());
  auto go = [&](auto k, auto nh_t, auto dp_t) {
    constexpr int NH = decltype(nh_t)::value, DPW = decltype(dp_t)::value;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32f<NH, DPW>()));
    const unsigned grid = (unsigned)std::min<long>((long)(2048 / (32 * fw32<NH>())) * nsm_of(z), L * (L / 32));
    k<<<grid, 32 * fw32<NH>(), smem32f<NH, DPW>(), S()>>>(CP<float>(z), CP<float>(wf), mask ? CP<bool>(*mask) : nullptr, P<float>(out),
                                                       P<float>(tp), reinterpret_cast<float2*>(stats.data_ptr()), (int)L, (int)L, (float)eps,
                                                       (float)neg);
  };
  if (dp == 448) go(pair_bias32x_fwd_k<16, 448>, std::integral_constant<int, 16>{}, std::integral_constant<int, 448>{});
  else if (dp == 320) go(pair_bias32x_fwd_k<16, 320>, std::integral_constant<int, 16>{}, std::integral_constant<int, 320>{});
  else go(pair_bias32x_fwd_k<8, 512>, std::integral_constant<int, 8>{}, std::integral_constant<int, 512>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pair_bias32_bwd_x(at::Tensor z, at::Tensor stats, at::Tensor dbias, at::Tensor wf, at::Tensor dz, int64_t L) {
  chk(z, at::kFloat, "pair"); chk(stats, at::kFloat, "stats"); chk(dbias, at::kFloat, "dbias"); chk(wf, at::kFloat, "wf"); chk(dz, at::kFloat, "dz");
  const int64_t nh = wf.size(0), dp = wf.size(1);
  TORCH_CHECK((nh == 16 && (dp == 448 || dp == 320)) || (nh == 8 && dp == 512), "pair_bias32_bwd_x: (16, 448), (16, 320) or (8, 512)");
  TORCH_CHECK(L % 32 == 0 && z.numel() == L * L * dp && dz.numel() == L * L * dp && dbias.numel() == nh * L * L && stats.numel() == 2 * L * L,
              "pair_bias32_bwd_x shapes");
  const at::cuda::CUDAGuard gd(z.device());
  auto go = [&](auto k, auto nh_t, auto dp_t) {
    constexpr int NH = decltype(nh_t)::value, DPW = decltype(dp_t)::value;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem32<NH, DPW>()));
    const unsigned grid = (unsigned)std::min<long>((long)8 * nsm_of(z), (L * (L / 32) + BW32 - 1) / BW32);
    k<<<grid, 32 * BW32, smem32<NH, DPW>(), S()>>>(CP<float>(z), CP<float2>(stats), CP<float>(dbias), CP<float>(wf), P<float>(dz), (int)L);
  };
  if (dp == 448) go(pair_bias32x_bwd_k<16, 448>, std::integral_constant<int, 16>{}, std::integral_constant<int, 448>{});
  else if (dp == 320) go(pair_bias32x_bwd_k<16, 320>, std::integral_constant<int, 16>{}, std::integral_constant<int, 320>{});
  else go(pair_bias32x_bwd_k<8, 512>, std::integral_constant<int, 8>{}, std::integral_constant<int, 512>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  apb_shared_defs(m);
  m.def("pair_bias_fwd_x", &pair_bias_fwd_x);
  m.def("prep_x", &prep_x);
  m.def("pair_bias32_fwd_x", &pair_bias32_fwd_x);
  m.def("pair_bias_fwd_train_x", &pair_bias_fwd_train_x);
  m.def("pair_bias_bwd_wide_x", &pair_bias_bwd_wide_x);
  m.def("gate_bwd_x", &gate_bwd_x);
  m.def("finalize_x", &finalize_x);
  m.def("pair_bias32_fwd_train_x", &pair_bias32_fwd_train_x);
  m.def("pair_bias32_bwd_x", &pair_bias32_bwd_x);
}
