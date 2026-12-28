// SPDX-License-Identifier: Apache-2.0
// Weight preparation of the D128 single-direction TriMul training forward in one launch (it replaces three: the bf16 cast of the fp32
// masters, the K1 weight pack, the K3 LayerNorm fold). Matrix m, one warp per row:
//   0 left, 1 left gate, 2 right, 3 right gate  -> bf16 copy (cast[m], optional) + row of w1, the [32 gate | 32 projection] blocks K1 / B7 read
//   4 output gate, 5 output projection          -> bf16 copy (optional) + folded row bf16(W gamma), its sum, and W . beta
#include <cuda_bf16.h>
#include <stdint.h>
using bf = __nv_bfloat16;
constexpr int D = 128;
struct Prep {
  const void* w[6]; bf* cast[6];
  bf* w1; const float *go, *bo, *gi, *bi; bf *wpf, *wgf; float* vec;   // vec [4][D]: up, vp, ug, vg (b200style/k3.cu uv)
  int s0[6], s1[6], fp32[6];
};
extern "C" __global__ void __launch_bounds__(128) single_prep(const Prep p) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, m = row / D, r = row % D;
  if (m >= 6) return;
  const bool proj = m == 5;
  const float *g = proj ? p.go : p.gi, *b = proj ? p.bo : p.bi;
  const int source = (m >> 1) * D + r, packed = (source / 32) * 64 + source % 32 + ((m & 1) ? 0 : 32);
  bf* fold = proj ? p.wpf : p.wgf;
  float s = 0.f, e = 0.f;
#pragma unroll
  for (int c = lane; c < D; c += 32) {
    const int64_t at = (int64_t)r * p.s0[m] + (int64_t)c * p.s1[m];
    const float v = p.fp32[m] ? static_cast<const float*>(p.w[m])[at] : __bfloat162float(static_cast<const bf*>(p.w[m])[at]);
    const bf q = __float2bfloat16_rn(v);
    if (p.cast[m]) p.cast[m][r * D + c] = q;
    if (m < 4) { p.w1[packed * D + c] = q; continue; }
    const float vq = __bfloat162float(q);
    const bf f = __float2bfloat16_rn(vq * g[c]);
    fold[r * D + c] = f;
    s += __bfloat162float(f);
    e = fmaf(vq, b[c], e);
  }
  if (m < 4) return;
#pragma unroll
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); e += __shfl_xor_sync(0xffffffffu, e, o); }
  if (lane == 0) { p.vec[(proj ? 0 : 2) * D + r] = s; p.vec[(proj ? 1 : 3) * D + r] = e; }
}
