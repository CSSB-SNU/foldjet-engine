// apb_pair32x_inf_sm90.cu -- H100 (sm_90a) only: the INFERENCE fp32 pair -> bias pass of AttentionPairBias at X_CASES (d_pair 448 / 320 with
// 16 heads, 8 heads x 64 at d_pair 512), as ``pair_bias32x_fwd_k`` was before apb_rows_x_sm90.cu's training forward gave it the optional
// row-stat (ST) and transposed-copy (TP) outputs. Those two guarded stores keep ``mean`` live to the end of the row loop and add two pointer
// parameters: the inference kernel (never given ST / TP) lost 9-12 % of its step at L 1024 - 2048 (float32 d_pair 448: 1.11 -> 1.22 ms,
// 4.17 -> 4.63 ms). This file is the earlier inference-only kernel verbatim (same arithmetic, bit-identical outputs); its own extension
// (apb/__init__.py ``ext_x32i``), so ``ext_x``'s source and key, and the training forward that still uses ST / TP there, are untouched.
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
  m.def("pair_bias32_fwd_x", &pair_bias32_fwd_x);
}
