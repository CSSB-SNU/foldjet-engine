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

// Load a [16, 128] bf16 slice from W[k0..k0+15, 0..127] (fp32 or bf16) into smem [16][136] bf16
DEVI void load_w_k16(bf16* dst, const void* wptr, int k0, bool is_bf16, int tid) {
  if (is_bf16) {
    const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(wptr) + (size_t)k0 * 128);
    // 16 * 16 = 256 uint4s -> 2 per thread
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 128;
      const int r = idx >> 4, c = idx & 15;
      *reinterpret_cast<uint4*>(dst + r * 136 + c * 8) = src[idx];
    }
  } else {
    const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(wptr) + (size_t)k0 * 128);
    // 16 * 32 = 512 float4s -> 4 per thread -> 2 uint2s
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 128;
      const int r = idx >> 5, c = idx & 31;
      const float4 v = src[idx];
      *reinterpret_cast<uint2*>(dst + r * 136 + c * 4) = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
    }
  }
}
}  // namespace

// SMEM layout (dynamic or static):
//   sA[16][136] bf16 = 4,352 B
//   sW[16][136] bf16 = 4,352 B
//   sF[16][132] fp32 = 8,448 B (for dn / LN / dc staging)
// Total static SMEM = ~17.2 KB -> 4+ CTAs/SM!
extern "C" __global__ __launch_bounds__(128, 4) void cond_bwd_sh90_v2(const __grid_constant__ CondBwdShArgs args) {
  pdl_wait();
  pdl_trigger();
  __shared__ __align__(16) bf16 sA[16 * 136];
  __shared__ __align__(16) bf16 sW[16 * 136];
  __shared__ __align__(16) float sF[16 * 132];
  __shared__ __align__(16) float sG[128];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * 16;
  if (row0 >= args.N) return;

  // dn accumulator in sF[16][132]: zero-init
  for (int i = tid; i < 16 * 128; i += 128) {
    sF[(i >> 7) * 132 + (i & 127)] = 0.f;
  }

  float acc[4][4];  // each warp computes 32 output cols [warp*32 .. warp*32+31] for all 16 rows
  auto zero_acc = [&]() {
#pragma unroll
    for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  };

  // Run 8 matmuls:
  //   pair 0 (kb 0,1): g1 * (ds[:,0:128]@sc1_w + ds[:,128:256]@bi1_w) -> add to sF
  //   pair 1 (kb 2,3): g2 * (ds[:,384:512]@sc2_w + ds[:,512:640]@bi2_w) -> add to sF
  //   pair 2 (kb 4,5): gkv * (dk[:,0:128]@kv_sc_w + dk[:,128:256]@kv_bi_w) -> add to sF
  //   then LN backward on sF using c -> overwrite sF with d_ln, write n_out
  //   pair 3 (kb 6,7): ds[:,256:384]@so_w + ds[:,640:768]@st_w -> add to sF
  const int cols[8] = {0, 128, 384, 512, 0, 128, 256, 640};

#pragma unroll 1
  for (int kb = 0; kb < 8; ++kb) {
    if ((kb & 1) == 0) zero_acc();

    const bool kv = (kb == 4 || kb == 5);
    const bf16* src = kv ? args.dmkvp : args.dmodp;
    float* dst_f32 = kv ? args.dk_out : args.ds_out;
    const int ld = kv ? 256 : 768;
    const int col = cols[kb];

    // Reduce src[0..P-1, row0..row0+15, col..col+127] in fp32 using 128-bit uint4 loads (2 uint4s/thread)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 128;  // 0..255
      const int r = idx >> 4;         // 0..15
      const int c8 = (idx & 15) * 8;  // 0..120 step 8
      float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const bf16* base_p = src + (size_t)(row0 + r) * ld + col + c8;
      const size_t p_stride = (size_t)args.N * ld;
      for (int p = 0; p < args.P; ++p) {
        const uint4 u = *reinterpret_cast<const uint4*>(base_p + (size_t)p * p_stride);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          sum[2 * e] += __uint_as_float(w[e] << 16);
          sum[2 * e + 1] += __uint_as_float(w[e] & 0xffff0000u);
        }
      }
      float4* out4 = reinterpret_cast<float4*>(dst_f32 + (size_t)(row0 + r) * ld + col + c8);
      out4[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
      out4[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
      *reinterpret_cast<uint4*>(sA + r * 136 + c8) = make_uint4(
          pk(sum[0], sum[1]), pk(sum[2], sum[3]), pk(sum[4], sum[5]), pk(sum[6], sum[7]));
    }
    __syncthreads();

    // Matmul: acc += sA[16, 128] @ W_kb[128, 128] (8 K-steps of 16)
    const bool w_bf16 = ((args.wbf_mask >> kb) & 1u) != 0u;
    const uint32_t uA = su(sA), uW = su(sW);
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      load_w_k16(sW, args.w[kb], ks * 16, w_bf16, tid);
      __syncthreads();
      uint32_t a_reg[4];
      const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
      ldsm(a_reg, uA + (ar * 136 + ks * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t b_reg[4];
        const int br = ((lane >> 3) & 1) * 8 + (lane & 7);
        const int bc = warp * 32 + 16 * np + (lane >> 4) * 8;
        ldsmt(b_reg, uW + (br * 136 + bc) * 2);
        mma(acc[2 * np], a_reg, b_reg[0], b_reg[1]);
        mma(acc[2 * np + 1], a_reg, b_reg[2], b_reg[3]);
      }
      __syncthreads();
    }

    // At end of each pair (kb = 1, 3, 5, 7): flush acc into sF (scaled by g[kb/2] for kb < 6)
    if ((kb & 1) == 1) {
      if (kb < 6) {
        const int gi = kb >> 1;
        const bool g_bf16 = ((args.wbf_mask >> (8 + gi)) & 1u) != 0u;
        sG[tid] = ld_scalar(args.g[gi], tid, g_bf16);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c0 = warp * 32 + n * 8 + 2 * t;
          const float g0 = sG[c0], g1 = sG[c0 + 1];
          sF[g * 132 + c0] += acc[n][0] * g0;
          sF[g * 132 + c0 + 1] += acc[n][1] * g1;
          sF[(g + 8) * 132 + c0] += acc[n][2] * g0;
          sF[(g + 8) * 132 + c0 + 1] += acc[n][3] * g1;
        }
      } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c0 = warp * 32 + n * 8 + 2 * t;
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
      // 4 warps, 4 rows per warp, 32 lanes per row (4 cols/lane)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int lr = warp * 4 + r;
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

  // Final epilogue: scale sF by inv_a, pack to bf16 uint4 (2 uint4s/thread), and write dcond_exp[0..A-1, row0..row0+15, 0..127]!
  uint4 out_v[2];
  int out_r[2], out_c8[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * 128;
    const int r = idx >> 4;
    const int c8 = (idx & 15) * 8;
    out_r[i] = row0 + r;
    out_c8[i] = c8;
    const float4 v0 = *reinterpret_cast<const float4*>(sF + r * 132 + c8);
    const float4 v1 = *reinterpret_cast<const float4*>(sF + r * 132 + c8 + 4);
    out_v[i] = make_uint4(
        pk(v0.x * args.inv_a, v0.y * args.inv_a),
        pk(v0.z * args.inv_a, v0.w * args.inv_a),
        pk(v1.x * args.inv_a, v1.y * args.inv_a),
        pk(v1.z * args.inv_a, v1.w * args.inv_a));
  }
  const size_t a_stride = (size_t)args.n0 * 128;
  for (int a = 0; a < args.A; ++a) {
    bf16* base = args.dcond_exp + (size_t)a * a_stride;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (out_r[i] < args.n0) {
        *reinterpret_cast<uint4*>(base + (size_t)out_r[i] * 128 + out_c8[i]) = out_v[i];
      }
    }
  }
}
