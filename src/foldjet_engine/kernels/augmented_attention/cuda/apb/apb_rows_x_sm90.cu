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
// the pad), mask [NB, L] bool or None: the shared pass at the layouts of this file
void pair_bias_fwd_x(at::Tensor z, at::Tensor w, c10::optional<at::Tensor> mask, at::Tensor out, int64_t NB, int64_t L, int64_t LO,
                     double eps, double neg) {
  chk(z, at::kBFloat16, "pair"); chk(w, at::kBFloat16, "wf"); chk(out, at::kBFloat16, "bias");
  const int64_t nh = w.size(0), dp = w.size(1);
  TORCH_CHECK((nh == 16 && (dp == 448 || dp == 320)) || (nh == 8 && dp == 512), "pair_bias_fwd_x: (16, 448), (16, 320) or (8, 512)");
  const int64_t lo = LO > 0 ? LO : L;
  TORCH_CHECK(NB >= 1 && (L % 16 == 0 || LO > L) && lo >= L && lo % 8 == 0 && z.numel() == NB * L * L * dp && w.numel() == nh * dp &&
                  out.numel() == nh * NB * lo * lo,
              "pair_bias_fwd_x shapes");
  if (mask) { chk(*mask, at::kBool, "mask"); TORCH_CHECK(mask->numel() == NB * L, "mask [NB, L]"); }
  const at::cuda::CUDAGuard gd(z.device());
  if (dp == 448) pair_bias_fwd_t<16, 448>(z, w, mask, out, nullptr, nullptr, L, eps, neg, NB, LO);
  else if (dp == 320) pair_bias_fwd_t<16, 320>(z, w, mask, out, nullptr, nullptr, L, eps, neg, NB, LO);
  else pair_bias_fwd_t<8, 512>(z, w, mask, out, nullptr, nullptr, L, eps, neg, NB, LO);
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
    const bool* __restrict__ MASK, float* __restrict__ OUT, int L, int LO, float eps, float neg) {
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
      OUT[((long)h * LO + i) * LO + j0 + l] = (MASK == nullptr || MASK[j0 + key]) ? ts[h * 33 + key] : neg;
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
  k<<<grid, 32 * fw32<NH>(), smem32f<NH, DPW>(), S()>>>(CP<float>(z), CP<float>(wf), mask ? CP<bool>(*mask) : nullptr, P<float>(out), (int)L,
                                                     (int)LO, eps, neg);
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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  apb_shared_defs(m);
  m.def("pair_bias_fwd_x", &pair_bias_fwd_x);
  m.def("prep_x", &prep_x);
  m.def("pair_bias32_fwd_x", &pair_bias32_fwd_x);
}
