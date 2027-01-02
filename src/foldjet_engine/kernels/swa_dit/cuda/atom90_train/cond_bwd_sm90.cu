// cond_bwd_sm90.cu — Endgame H100 (sm_90a) shared-conditioning backward + fused vectorized dcond expand.
//
// Replaces cond_bwd_sh90 (48 CTAs on 132 SMs, 255 regs, local-mem spills, 116 us) + PyTorch expand().contiguous() (40 us).
// Uses 1 CTA per 16 rows (N/16 = 192 CTAs at N=3072, 384 at N=6144), 128 threads (4 warps), 0B spill,
// 128-bit vectorized loads/stores, mma.sync.m16n8k16, and direct 128-bit coalesced dcond[A, n0, 128] stores.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

typedef __nv_bfloat16 bf16;

struct CondBwdShArgs {
  const bf16* dmodp;       // [P, N, 768] bf16
  const bf16* dmkvp;       // [P, N, 256] bf16
  const bf16* c;           // [N, 128] bf16
  const void* w[8];        // sc1_w, bi1_w, sc2_w, bi2_w, kv_sc_w, kv_bi_w, so_w, st_w ([128, 128] fp32 or bf16)
  const void* g[3];        // g1, g2, gkv ([128] fp32 or bf16)
  float* ds_out;           // [N, 768] fp32
  float* dk_out;           // [N, 256] fp32
  float* n_out;            // [N, 128] fp32
  bf16* dcond_exp;         // [A, n0, 128] bf16 (or [N, 128] if A_out == 1)
  int N;
  int n0;
  int P;
  int A;
  float eps;
  float inv_a;
  uint32_t wbf_mask;       // bits 0..7: w[0..7] is bf16; bits 8..10: g[0..2] is bf16
  int ident;               // 1: identity AdaLN (Chai-1)
  float* dc_acc;           // [n0, 128] fp32 cross-block accumulator (when acc_mode != 0)
  int acc_mode;            // 0: single-block, 1: stack first (store dc_acc), 2: stack mid (add dc_acc), 3: stack last (add dc_acc & expand)
};

namespace {
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint32_t pk(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEVI void ldsm(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEVI void ldsmt(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEVI void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI float ld_scalar(const void* ptr, int idx, bool is_bf16) {
  if (is_bf16) return __bfloat162float(reinterpret_cast<const bf16*>(ptr)[idx]);
  return reinterpret_cast<const float*>(ptr)[idx];
}

// Load a [16, 128] bf16 slice from W[k0..k0+15, 0..127] (fp32 or bf16) into smem [16][136] bf16 using 256 threads
DEVI void load_w_k16_256(bf16* dst, const void* wptr, int k0, bool is_bf16, int tid) {
  if (is_bf16) {
    const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(wptr) + (size_t)k0 * 128);
    // 16 * 16 = 256 uint4s -> 1 per thread
    const int r = tid >> 4, c = tid & 15;
    *reinterpret_cast<uint4*>(dst + r * 136 + c * 8) = src[tid];
  } else {
    const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(wptr) + (size_t)k0 * 128);
    // 16 * 32 = 512 float4s -> 2 per thread
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 5, c = idx & 31;
      const float4 v = src[idx];
      *reinterpret_cast<uint2*>(dst + r * 136 + c * 4) = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
    }
  }
}

DEVI void add_u4(float (&sum)[8], uint4 u) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    sum[2 * e] += __uint_as_float(w[e] << 16);
    sum[2 * e + 1] += __uint_as_float(w[e] & 0xffff0000u);
  }
}
}  // namespace

// SMEM layout:
//   sA[16][136] bf16 = 4,352 B
//   sW[2][16][136] bf16 = 8,704 B (double-buffered for 2x fewer barriers!)
//   sF[16][132] fp32 = 8,448 B (for dn / LN / dc staging)
//   sG[128] fp32 = 512 B
// Total static SMEM = ~22.0 KB; 256 threads (8 warps) -> 2x occupancy, 4x MLP on P-reduction!
extern "C" __global__ __launch_bounds__(256, 4) void cond_bwd_sh90_v2(const __grid_constant__ CondBwdShArgs args) {
  pdl_wait();
  pdl_trigger();
  __shared__ __align__(16) bf16 sA[16 * 136];
  __shared__ __align__(16) bf16 sW[2][16 * 136];
  __shared__ __align__(16) float sF[16 * 132];
  __shared__ __align__(16) float sG[128];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 16;
  if (row0 >= args.N) return;

  // dn accumulator in sF[16][132]: zero-init
  for (int i = tid; i < 16 * 128; i += 256) {
    sF[(i >> 7) * 132 + (i & 127)] = 0.f;
  }

  float acc[2][4];  // each of 8 warps computes 16 output cols [warp*16 .. warp*16+15] for all 16 rows
  auto zero_acc = [&]() {
#pragma unroll
    for (int n = 0; n < 2; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  };

  const int cols[8] = {0, 128, 384, 512, 0, 128, 256, 640};
  const int r_t = tid >> 4;        // 0..15
  const int c8_t = (tid & 15) * 8; // 0..120 step 8

#pragma unroll 1
  for (int kb = 0; kb < 8; ++kb) {
    if ((kb & 1) == 0) zero_acc();

    const bool kv = (kb == 4 || kb == 5);
    const bf16* src = kv ? args.dmkvp : args.dmodp;
    float* dst_f32 = kv ? args.dk_out : args.ds_out;
    const int ld = kv ? 256 : 768;
    const int col = cols[kb];

    // Reduce src[0..P-1, row0..row0+15, col..col+127] in fp32 (1 uint4/thread, 4x unrolled for HBM MLP!)
    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const bf16* base_p = src + (size_t)(row0 + r_t) * ld + col + c8_t;
    const size_t p_stride = (size_t)args.N * ld;
    int p = 0;
    for (; p + 3 < args.P; p += 4) {
      const uint4 u0 = *reinterpret_cast<const uint4*>(base_p + (size_t)(p + 0) * p_stride);
      const uint4 u1 = *reinterpret_cast<const uint4*>(base_p + (size_t)(p + 1) * p_stride);
      const uint4 u2 = *reinterpret_cast<const uint4*>(base_p + (size_t)(p + 2) * p_stride);
      const uint4 u3 = *reinterpret_cast<const uint4*>(base_p + (size_t)(p + 3) * p_stride);
      add_u4(sum, u0);
      add_u4(sum, u1);
      add_u4(sum, u2);
      add_u4(sum, u3);
    }
    for (; p < args.P; ++p) {
      add_u4(sum, *reinterpret_cast<const uint4*>(base_p + (size_t)p * p_stride));
    }
    float4* out4 = reinterpret_cast<float4*>(dst_f32 + (size_t)(row0 + r_t) * ld + col + c8_t);
    out4[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    out4[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
    *reinterpret_cast<uint4*>(sA + r_t * 136 + c8_t) = make_uint4(
        pk(sum[0], sum[1]), pk(sum[2], sum[3]), pk(sum[4], sum[5]), pk(sum[6], sum[7]));

    // Overlap ks=0 weight load before the first syncthreads!
    const bool w_bf16 = ((args.wbf_mask >> kb) & 1u) != 0u;
    load_w_k16_256(sW[0], args.w[kb], 0, w_bf16, tid);
    __syncthreads();

    // Matmul: acc += sA[16, 128] @ W_kb[128, 128] (8 K-steps of 16, double-buffered sW -> 1 syncthreads/step!)
    const uint32_t uA = su(sA);
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int br = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int bc = warp * 16 + (lane >> 4) * 8;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      if (ks + 1 < 8) load_w_k16_256(sW[(ks + 1) & 1], args.w[kb], (ks + 1) * 16, w_bf16, tid);
      uint32_t a_reg[4], b_reg[4];
      ldsm(a_reg, uA + (ar * 136 + ks * 16 + (lane >> 4) * 8) * 2);
      ldsmt(b_reg, su(sW[ks & 1]) + (br * 136 + bc) * 2);
      mma(acc[0], a_reg, b_reg[0], b_reg[1]);
      mma(acc[1], a_reg, b_reg[2], b_reg[3]);
      if (ks + 1 < 8) __syncthreads();
    }
    if ((kb & 1) == 0) __syncthreads();

    // At end of each pair (kb = 1, 3, 5, 7): flush acc into sF (scaled by g[kb/2] for kb < 6)
    if ((kb & 1) == 1) {
      if (kb < 6) {
        const int gi = kb >> 1;
        const bool g_bf16 = ((args.wbf_mask >> (8 + gi)) & 1u) != 0u;
        if (tid < 128) sG[tid] = ld_scalar(args.g[gi], tid, g_bf16);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int c0 = warp * 16 + n * 8 + 2 * t;
          const float g0 = sG[c0], g1 = sG[c0 + 1];
          sF[g * 132 + c0] += acc[n][0] * g0;
          sF[g * 132 + c0 + 1] += acc[n][1] * g1;
          sF[(g + 8) * 132 + c0] += acc[n][2] * g0;
          sF[(g + 8) * 132 + c0 + 1] += acc[n][3] * g1;
        }
      } else {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int c0 = warp * 16 + n * 8 + 2 * t;
          sF[g * 132 + c0] += acc[n][0];
          sF[g * 132 + c0 + 1] += acc[n][1];
          sF[(g + 8) * 132 + c0] += acc[n][2];
          sF[(g + 8) * 132 + c0 + 1] += acc[n][3];
        }
      }
      __syncthreads();
    }

    // After kb == 5: LayerNorm backward on sF[16][128] using c[row0..row0+15, 0..127], write n_out
    if (kb == 5) {
      // 8 warps, 2 rows per warp, 32 lanes per row (4 cols/lane)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int lr = warp * 2 + r;
        const uint2 cu = reinterpret_cast<const uint2*>(args.c + (size_t)(row0 + lr) * 128)[lane];
        float4 cv = make_float4(
            __uint_as_float(cu.x << 16), __uint_as_float(cu.x & 0xffff0000u),
            __uint_as_float(cu.y << 16), __uint_as_float(cu.y & 0xffff0000u));
        if (args.ident) {
          reinterpret_cast<float4*>(args.n_out + (size_t)(row0 + lr) * 128)[lane] = cv;
        } else {
          float s = (cv.x + cv.y) + (cv.z + cv.w);
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
          const float mean = s * (1.f / 128.f);
          cv.x -= mean; cv.y -= mean; cv.z -= mean; cv.w -= mean;
          float v = cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
          const float rstd = rsqrtf(v * (1.f / 128.f) + args.eps);
          const float4 nv = make_float4(cv.x * rstd, cv.y * rstd, cv.z * rstd, cv.w * rstd);
          reinterpret_cast<float4*>(args.n_out + (size_t)(row0 + lr) * 128)[lane] = nv;

          const float4 dn = reinterpret_cast<const float4*>(sF + lr * 132)[lane];
          float p1 = (dn.x + dn.y) + (dn.z + dn.w);
          float p2 = (dn.x * nv.x + dn.y * nv.y) + (dn.z * nv.z + dn.w * nv.w);
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1) {
            p1 += __shfl_xor_sync(~0u, p1, o);
            p2 += __shfl_xor_sync(~0u, p2, o);
          }
          p1 *= (1.f / 128.f);
          p2 *= (1.f / 128.f);
          reinterpret_cast<float4*>(sF + lr * 132)[lane] = make_float4(
              rstd * (dn.x - p1 - nv.x * p2),
              rstd * (dn.y - p1 - nv.y * p2),
              rstd * (dn.z - p1 - nv.z * p2),
              rstd * (dn.w - p1 - nv.w * p2));
        }
      }
      __syncthreads();
    }
  }

  // Final epilogue: either accumulate into fp32 dc_acc[n0, 128] (modes 1/2) or expand to dcond_exp[A, n0, 128] bf16 (modes 0/3).
  const int out_r = row0 + r_t;
  if (out_r < args.n0) {
    float4 v0 = *reinterpret_cast<const float4*>(sF + r_t * 132 + c8_t);
    float4 v1 = *reinterpret_cast<const float4*>(sF + r_t * 132 + c8_t + 4);
    if (args.acc_mode == 1) {
      float4* acc4 = reinterpret_cast<float4*>(args.dc_acc + (size_t)out_r * 128 + c8_t);
      acc4[0] = v0;
      acc4[1] = v1;
    } else if (args.acc_mode == 2) {
      float4* acc4 = reinterpret_cast<float4*>(args.dc_acc + (size_t)out_r * 128 + c8_t);
      const float4 p0 = acc4[0], p1 = acc4[1];
      acc4[0] = make_float4(p0.x + v0.x, p0.y + v0.y, p0.z + v0.z, p0.w + v0.w);
      acc4[1] = make_float4(p1.x + v1.x, p1.y + v1.y, p1.z + v1.z, p1.w + v1.w);
    } else {
      if (args.acc_mode == 3) {
        const float4* acc4 = reinterpret_cast<const float4*>(args.dc_acc + (size_t)out_r * 128 + c8_t);
        const float4 p0 = acc4[0], p1 = acc4[1];
        v0 = make_float4(p0.x + v0.x, p0.y + v0.y, p0.z + v0.z, p0.w + v0.w);
        v1 = make_float4(p1.x + v1.x, p1.y + v1.y, p1.z + v1.z, p1.w + v1.w);
      }
      const uint4 out_v = make_uint4(
          pk(v0.x * args.inv_a, v0.y * args.inv_a),
          pk(v0.z * args.inv_a, v0.w * args.inv_a),
          pk(v1.x * args.inv_a, v1.y * args.inv_a),
          pk(v1.z * args.inv_a, v1.w * args.inv_a));
      const size_t a_stride = (size_t)args.n0 * 128;
      bf16* dst = args.dcond_exp + (size_t)out_r * 128 + c8_t;
#pragma unroll 4
      for (int a = 0; a < args.A; ++a) {
        *reinterpret_cast<uint4*>(dst + (size_t)a * a_stride) = out_v;
      }
    }
  }
}

// Fused pair-bias backward with optional in-place bf16 dz accumulation across stack blocks.
// z [rows, 16] bf16, wb [4, 16] fp32, gamma [16] fp32, dbias [4, rows] fp32 -> dz [rows, 16] bf16, part [gridDim.x, 64] fp32.
extern "C" __global__ __launch_bounds__(256) void pair_bias_bwd_acc_sm90(
    const bf16* __restrict__ z,
    const float* __restrict__ wb,
    const float* __restrict__ gamma,
    const float* __restrict__ dbias,
    bf16* __restrict__ dz,
    float* __restrict__ part,
    int rows,
    float eps,
    int accum) {
  pdl_wait();
  pdl_trigger();
  __shared__ float sw[64], red[8][64];
  if (threadIdx.x < 64) sw[threadIdx.x] = wb[threadIdx.x] * gamma[threadIdx.x & 15];
  __syncthreads();
  float G[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) G[i] = 0.f;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    float x[16];
    const uint4* pz = reinterpret_cast<const uint4*>(z + (size_t)r * 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 u = pz[i];
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        x[8 * i + 2 * e] = __uint_as_float(w[e] << 16);
        x[8 * i + 2 * e + 1] = __uint_as_float(w[e] & 0xffff0000u);
      }
    }
    float mean = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) mean += x[c];
    mean *= 0.0625f;
    float var = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      x[c] -= mean;
      var += x[c] * x[c];
    }
    const float rstd = rsqrtf(var * 0.0625f + eps);
#pragma unroll
    for (int c = 0; c < 16; ++c) x[c] *= rstd;
    float db[4], dzh[16];
#pragma unroll
    for (int h = 0; h < 4; ++h) db[h] = dbias[(size_t)h * rows + r];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      dzh[c] = db[0] * sw[c] + db[1] * sw[16 + c] + db[2] * sw[32 + c] + db[3] * sw[48 + c];
#pragma unroll
      for (int h = 0; h < 4; ++h) G[h * 16 + c] += db[h] * x[c];
    }
    float m1 = 0.f, m2 = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      m1 += dzh[c];
      m2 += dzh[c] * x[c];
    }
    m1 *= 0.0625f;
    m2 *= 0.0625f;
    float o[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) o[c] = rstd * (dzh[c] - m1 - x[c] * m2);
    uint4* pdz = reinterpret_cast<uint4*>(dz + (size_t)r * 16);
    if (accum) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 u = pdz[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          o[8 * i + 2 * e] += __uint_as_float(w[e] << 16);
          o[8 * i + 2 * e + 1] += __uint_as_float(w[e] & 0xffff0000u);
        }
      }
    }
    uint32_t wout[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wout[i] = pk(o[2 * i], o[2 * i + 1]);
    pdz[0] = make_uint4(wout[0], wout[1], wout[2], wout[3]);
    pdz[1] = make_uint4(wout[4], wout[5], wout[6], wout[7]);
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    float v = G[i];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (lane == 0) red[warp][i] = v;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w][threadIdx.x];
    part[(size_t)blockIdx.x * 64 + threadIdx.x] = s;
  }
}

extern "C" __global__ __launch_bounds__(64) void pair_bias_fin_sm90(
    const float* __restrict__ part,
    int nb,
    const float* __restrict__ wb,
    const float* __restrict__ gamma,
    float* __restrict__ dgamma,
    float* __restrict__ dwb) {
  pdl_wait();
  pdl_trigger();
  __shared__ float sg[64];
  const int tid = threadIdx.x;  // 0..63 = h*16 + c
  float s = 0.f;
  for (int b = 0; b < nb; ++b) s += part[(size_t)b * 64 + tid];
  dwb[tid] = s * gamma[tid & 15];
  sg[tid] = s * wb[tid];
  __syncthreads();
  if (tid < 16) {
    dgamma[tid] = sg[tid] + sg[16 + tid] + sg[32 + tid] + sg[48 + tid];
  }
}
