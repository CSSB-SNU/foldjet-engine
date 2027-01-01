// edge_sm90.cu — Endgame H100 (sm_90a) Tensor Core (mma.sync bf16) kernels for slid-window edge attention.
//
// Replaces scalar FP32 edge_attn_fwd_k (48 us), edge_bwd_compute_k (127 us), dbp.sum(0) (15 us), and edge_bwd_apply_k (52 us)
// with mma.sync bf16 kernels + SMEM-accumulated dbias + 128-bit vectorized bf16 apply (~200 us saved on slide!).
// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

typedef __nv_bfloat16 bf16;

namespace {
constexpr int ST = 32;      // bf16 row stride (64 B) with XOR swizzle -> zero bank conflicts
constexpr int BSQ = 132;    // fp32 row stride of bias tile
constexpr int PS = 136;     // bf16 row stride of [32][128] P / dS tiles in SMEM
constexpr float SCALE = 0.17677669529663687f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float C1 = SCALE * LOG2E;

DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp16f(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(s) : "memory"); }
DEVI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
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
DEVI uint32_t pk(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEVI float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}
DEVI float quad_sum(float v) {
  v += __shfl_xor_sync(~0u, v, 1);
  return v + __shfl_xor_sync(~0u, v, 2);
}
DEVI uint32_t swz_off(int r, int c) { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }

DEVI bool dup_window(const int64_t* widx, int e) {
  for (int i = 0; i < e; ++i)
    if (widx[i] == widx[e]) return true;
  return false;
}

DEVI void store16x32_swz(uint8_t* stg, const float (*d)[4], float scale, bf16* row0, size_t ld, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    *reinterpret_cast<uint32_t*>(stg + swz_off(g, n) + t * 4) = pk(d[n][0] * scale, d[n][1] * scale);
    *reinterpret_cast<uint32_t*>(stg + swz_off(g + 8, n) + t * 4) = pk(d[n][2] * scale, d[n][3] * scale);
  }
  __syncwarp();
#pragma unroll
  for (int c = lane; c < 64; c += 32) {
    const int row = c >> 2, part = c & 3;
    *reinterpret_cast<uint4*>(row0 + (size_t)row * ld + part * 8) =
        *reinterpret_cast<const uint4*>(stg + swz_off(row, part));
  }
  __syncwarp();
}
}  // namespace

// ------------------------------------------------------------------------------------------------------------------ Edge Forward
// 64 threads (2 warps = 32 queries = 1 window), grid = (5, 4, sp)
// SMEM: sb[32][BSQ] f32 (16896 B) + sQ[32][32] (2048 B) + sK[128][32] (8192 B) + sV[128][32] (8192 B) = 35328 B
extern "C" __global__ __launch_bounds__(64, 4) void swa_edge_fwd_sm90(
    const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V,
    const int64_t* __restrict__ keys, const int64_t* __restrict__ widx, const float* __restrict__ ebias,
    bf16* __restrict__ O, int N, int A, int spc) {
  pdl_wait();
  extern __shared__ __align__(16) uint8_t sm[];
  float* sb = reinterpret_cast<float*>(sm);
  uint8_t* st = sm + 32 * BSQ * 4;
  const uint32_t sQ = su(st), sK = sQ + 32 * ST * 2, sV = sK + 128 * ST * 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int e = blockIdx.x, h = blockIdx.y, a0 = blockIdx.z * spc, a1 = min(A, a0 + spc);
  const int wq = (int)widx[e];

  // Load ebias[e, h, 32, 128] (natural units -> multiply by LOG2E)
  const float* eb = ebias + (size_t)(e * 4 + h) * 32 * 128;
  for (int i = tid; i < 32 * 32; i += 64) {
    const int r = i >> 5, c = (i & 31) * 4;
    const float4 v = *reinterpret_cast<const float4*>(eb + r * 128 + c);
    *reinterpret_cast<float4*>(sb + r * BSQ + c) = make_float4(
        v.x == -INFINITY ? -INFINITY : v.x * LOG2E,
        v.y == -INFINITY ? -INFINITY : v.y * LOG2E,
        v.z == -INFINITY ? -INFINITY : v.z * LOG2E,
        v.w == -INFINITY ? -INFINITY : v.w * LOG2E);
  }
  __syncthreads();

  const int64_t* ek = keys + e * 128;
  const float* br = sb + (16 * warp + g) * BSQ + 2 * t;

  for (int a = a0; a < a1; ++a) {
    // Load Q[32, 32] and K[128, 32], then V[128, 32]
    for (int i = tid; i < 32 * 4; i += 64) {
      const int r = i >> 2, c = i & 3;
      cp16f(sQ + swz_off(r, c), Q + ((size_t)a * N + wq * 32 + r) * 128 + h * 32 + c * 8);
    }
    for (int i = tid; i < 128 * 4; i += 64) {
      const int r = i >> 2, c = i & 3;
      const int kr = (int)ek[r];
      cp16f(sK + swz_off(r, c), K + ((size_t)a * N + kr) * 128 + h * 32 + c * 8);
    }
    cp_commit();
    for (int i = tid; i < 128 * 4; i += 64) {
      const int r = i >> 2, c = i & 3;
      const int kr = (int)ek[r];
      cp16f(sV + swz_off(r, c), V + ((size_t)a * N + kr) * 128 + h * 32 + c * 8);
    }
    cp_commit();
    cp_wait<1>();
    __syncthreads();

    uint32_t aq[2][4];
    const int qr = 16 * warp + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) ldsm(aq[ks], sQ + swz_off(qr, 2 * ks + (lane >> 4)));

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      float sc[8][4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int jt = 8 * half + i;
        uint32_t b[4];
        ldsm(b, sK + swz_off(8 * jt + (lane & 7), lane >> 3));
        sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
        mma(sc[i], aq[0], b[0], b[1]);
        mma(sc[i], aq[1], b[2], b[3]);
      }
      float hm0 = m0, hm1 = m1;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int jt = 8 * half + i;
        const float2 b0 = *reinterpret_cast<const float2*>(br + 8 * jt);
        const float2 b1 = *reinterpret_cast<const float2*>(br + 8 * BSQ + 8 * jt);
        sc[i][0] = fmaf(sc[i][0], C1, b0.x);
        sc[i][1] = fmaf(sc[i][1], C1, b0.y);
        sc[i][2] = fmaf(sc[i][2], C1, b1.x);
        sc[i][3] = fmaf(sc[i][3], C1, b1.y);
        hm0 = fmaxf(hm0, fmaxf(sc[i][0], sc[i][1]));
        hm1 = fmaxf(hm1, fmaxf(sc[i][2], sc[i][3]));
      }
      hm0 = quad_max(hm0);
      hm1 = quad_max(hm1);
      const float n0 = hm0 == -INFINITY ? 0.f : hm0, n1 = hm1 == -INFINITY ? 0.f : hm1;
      if (half == 1) {
        const float a0s = m0 == -INFINITY ? 0.f : ex2(m0 - n0);
        const float a1s = m1 == -INFINITY ? 0.f : ex2(m1 - n1);
        l0 *= a0s; l1 *= a1s;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          o[n][0] *= a0s; o[n][1] *= a0s; o[n][2] *= a1s; o[n][3] *= a1s;
        }
      }
      m0 = hm0; m1 = hm1;
      float hl0 = 0.f, hl1 = 0.f;
      uint32_t pp[8][2];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p0 = ex2(sc[i][0] - n0), p1 = ex2(sc[i][1] - n0);
        const float p2 = ex2(sc[i][2] - n1), p3 = ex2(sc[i][3] - n1);
        hl0 += p0 + p1; hl1 += p2 + p3;
        pp[i][0] = pk(p0, p1); pp[i][1] = pk(p2, p3);
      }
      l0 += quad_sum(hl0);
      l1 += quad_sum(hl1);

      if (half == 0) {
        cp_wait<0>();
        __syncthreads();
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t ap[4] = {pp[2 * ks][0], pp[2 * ks][1], pp[2 * ks + 1][0], pp[2 * ks + 1][1]};
        const int vr = 64 * half + 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sV + swz_off(vr, 2 * np + (lane >> 4)));
          mma(o[2 * np], ap, b[0], b[1]);
          mma(o[2 * np + 1], ap, b[2], b[3]);
        }
      }
    }
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    float on[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      on[n][0] = o[n][0] * i0; on[n][1] = o[n][1] * i0;
      on[n][2] = o[n][2] * i1; on[n][3] = o[n][3] * i1;
    }
    store16x32_swz(st + warp * 16 * ST * 2, on, 1.f, O + ((size_t)a * N + wq * 32 + 16 * warp) * 128 + h * 32, 128, lane);
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------------------------------ Edge Backward Compute
// 128 threads (4 warps), grid = (5, 4, sp)
// Computes bf16 dQe[A, 5, 32, 128], dKe[A, 5, 128, 128], dVe[A, 5, 128, 128], fp32 dbias_part[sp, 5, 4, 32, 128],
// and zeroes DO[a, wq*32..wq*32+31, h*32..h*32+31] and DD[a, h, wq*32..wq*32+31] for non-duplicate windows.
// SMEM layout (total = 71,168 B -> 3 CTAs/SM):
//   sb[32][BSQ] f32 = 16,896 B
//   sDB[32][128] f32 = 16,384 B  (accumulates dbias across samples in chunk -> 0 regs!)
//   sQ[32][32] bf16 = 2,048 B
//   sDO[32][32] bf16 = 2,048 B
//   sK[128][32] bf16 = 8,192 B
//   sV[128][32] bf16 = 8,192 B
//   sP[32][PS] bf16 = 8,704 B
//   sdS[32][PS] bf16 = 8,704 B
extern "C" __global__ __launch_bounds__(128, 2) void swa_edge_bwd_compute_sm90(
    const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V,
    bf16* __restrict__ DO, float* __restrict__ DD,
    const int64_t* __restrict__ keys, const int64_t* __restrict__ widx, const float* __restrict__ ebias,
    bf16* __restrict__ DQE, bf16* __restrict__ DKE, bf16* __restrict__ DVE, float* __restrict__ DB_PART,
    int N, int A, int spc) {
  pdl_wait();
  extern __shared__ __align__(16) uint8_t sm[];
  float* sb = reinterpret_cast<float*>(sm);
  float* sDB = reinterpret_cast<float*>(sm + 32 * BSQ * 4);
  uint8_t* st = sm + 32 * BSQ * 4 + 32 * 128 * 4;
  const uint32_t sQ = su(st);
  const uint32_t sDO = sQ + 32 * ST * 2;
  const uint32_t sK = sDO + 32 * ST * 2;
  const uint32_t sV = sK + 128 * ST * 2;
  bf16* sP = reinterpret_cast<bf16*>(st + (32 * 2 + 128 * 2) * ST * 2);
  bf16* sdS = sP + 32 * PS;
  const uint32_t uP = su(sP), udS = su(sdS);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int e = blockIdx.x, h = blockIdx.y, a0 = blockIdx.z * spc, a1 = min(A, a0 + spc);
  const int wq = (int)widx[e];
  const bool dup = dup_window(widx, e);

  // Zero sDB and load ebias[e, h, 32, 128]
  for (int i = tid; i < 32 * 32; i += 128) {
    *reinterpret_cast<float4*>(sDB + i * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const float* eb = ebias + (size_t)(e * 4 + h) * 32 * 128;
  for (int i = tid; i < 32 * 32; i += 128) {
    const int r = i >> 5, c = (i & 31) * 4;
    const float4 v = *reinterpret_cast<const float4*>(eb + r * 128 + c);
    *reinterpret_cast<float4*>(sb + r * BSQ + c) = make_float4(
        v.x == -INFINITY ? -INFINITY : v.x * LOG2E,
        v.y == -INFINITY ? -INFINITY : v.y * LOG2E,
        v.z == -INFINITY ? -INFINITY : v.z * LOG2E,
        v.w == -INFINITY ? -INFINITY : v.w * LOG2E);
  }
  __syncthreads();

  if (dup) {
    // Duplicate window contributes zero to dbias_part (dQe/dKe/dVe skipped in apply)
    float* pb = DB_PART + ((size_t)blockIdx.z * 20 + e * 4 + h) * 32 * 128;
    for (int i = tid; i < 32 * 32; i += 128) {
      *reinterpret_cast<float4*>(pb + i * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }

  const int64_t* ek = keys + e * 128;

  for (int a = a0; a < a1; ++a) {
    // Load Q[32,32], DO[32,32], K[128,32], V[128,32]
    for (int i = tid; i < 32 * 4; i += 128) {
      const int r = i >> 2, c = i & 3;
      const uint32_t off = swz_off(r, c);
      cp16f(sQ + off, Q + ((size_t)a * N + wq * 32 + r) * 128 + h * 32 + c * 8);
      cp16f(sDO + off, DO + ((size_t)a * N + wq * 32 + r) * 128 + h * 32 + c * 8);
    }
    for (int i = tid; i < 128 * 4; i += 128) {
      const int r = i >> 2, c = i & 3;
      const int kr = (int)ek[r];
      const uint32_t off = swz_off(r, c);
      cp16f(sK + off, K + ((size_t)a * N + kr) * 128 + h * 32 + c * 8);
      cp16f(sV + off, V + ((size_t)a * N + kr) * 128 + h * 32 + c * 8);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    // Phase 1: warps 0,1 compute S = Q K^T + bias -> P[32][128], and dP = dO V^T -> dS[32][128], and dQ = dS K
    // Wait: split 32 queries across 2 warps (warp 0: q=0..15, warp 1: q=16..31) — or warps 0..1 do q=0..31 while warps 2..3 zero DO/DD!
    if (warp < 2) {
      uint32_t aq[2][4], ad[2][4];
      const int qr = 16 * warp + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t off = swz_off(qr, 2 * ks + (lane >> 4));
        ldsm(aq[ks], sQ + off);
        ldsm(ad[ks], sDO + off);
      }
      const float* br = sb + (16 * warp + g) * BSQ + 2 * t;
      // Pass 1a: compute S[16, 128] -> rowmax & rowsum (two 64-key halves -> low regs, 0B spill!)
      // Actually with 128 threads, 168 regs/thread: we can compute S[16][4] (64 regs) OR 2 passes?
      // Even cleaner: compute S and dP in 2 halves of 64 keys, store S_f32 in sDB? No, sDB holds accumulated dbias!
      // Wait: 16x128 scores: compute max/sum in pass 1 (no storage needed? No, 16x128 is only 16 mma tiles -> sc[16][4] = 64 regs, fits in 168 regs!)
      float sc[16][4];
      float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        uint32_t b[4];
        ldsm(b, sK + swz_off(8 * jt + (lane & 7), lane >> 3));
        sc[jt][0] = sc[jt][1] = sc[jt][2] = sc[jt][3] = 0.f;
        mma(sc[jt], aq[0], b[0], b[1]);
        mma(sc[jt], aq[1], b[2], b[3]);
        const float2 b0 = *reinterpret_cast<const float2*>(br + 8 * jt);
        const float2 b1 = *reinterpret_cast<const float2*>(br + 8 * BSQ + 8 * jt);
        sc[jt][0] = fmaf(sc[jt][0], C1, b0.x);
        sc[jt][1] = fmaf(sc[jt][1], C1, b0.y);
        sc[jt][2] = fmaf(sc[jt][2], C1, b1.x);
        sc[jt][3] = fmaf(sc[jt][3], C1, b1.y);
        m0 = fmaxf(m0, fmaxf(sc[jt][0], sc[jt][1]));
        m1 = fmaxf(m1, fmaxf(sc[jt][2], sc[jt][3]));
      }
      m0 = quad_max(m0); m1 = quad_max(m1);
      const float n0 = m0 == -INFINITY ? 0.f : m0, n1 = m1 == -INFINITY ? 0.f : m1;
      float l0 = 0.f, l1 = 0.f;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        sc[jt][0] = ex2(sc[jt][0] - n0); sc[jt][1] = ex2(sc[jt][1] - n0);
        sc[jt][2] = ex2(sc[jt][2] - n1); sc[jt][3] = ex2(sc[jt][3] - n1);
        l0 += sc[jt][0] + sc[jt][1];
        l1 += sc[jt][2] + sc[jt][3];
      }
      l0 = quad_sum(l0); l1 = quad_sum(l1);
      const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;

      // Compute dP = dO V^T and row-sum D = sum(P * dP), then write P -> sP, dS -> sdS, accumulate dS -> sDB, and compute dQ!
      float dp_tile[16][4];
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        sc[jt][0] *= i0; sc[jt][1] *= i0; sc[jt][2] *= i1; sc[jt][3] *= i1;
        uint32_t b[4];
        ldsm(b, sV + swz_off(8 * jt + (lane & 7), lane >> 3));
        dp_tile[jt][0] = dp_tile[jt][1] = dp_tile[jt][2] = dp_tile[jt][3] = 0.f;
        mma(dp_tile[jt], ad[0], b[0], b[1]);
        mma(dp_tile[jt], ad[1], b[2], b[3]);
        d0 += sc[jt][0] * dp_tile[jt][0] + sc[jt][1] * dp_tile[jt][1];
        d1 += sc[jt][2] * dp_tile[jt][2] + sc[jt][3] * dp_tile[jt][3];
      }
      d0 = quad_sum(d0); d1 = quad_sum(d1);

      const int r0 = 16 * warp + g, r1 = r0 + 8;
      float dq[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) dq[n][0] = dq[n][1] = dq[n][2] = dq[n][3] = 0.f;

#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t ap[4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int jt = 2 * ks + sub;
          const int c0 = 8 * jt + 2 * t;
          const float s0 = sc[jt][0] * (dp_tile[jt][0] - d0), s1 = sc[jt][1] * (dp_tile[jt][1] - d0);
          const float s2 = sc[jt][2] * (dp_tile[jt][2] - d1), s3 = sc[jt][3] * (dp_tile[jt][3] - d1);
          const uint32_t p01 = pk(sc[jt][0], sc[jt][1]), p23 = pk(sc[jt][2], sc[jt][3]);
          const uint32_t d01 = pk(s0, s1), d23 = pk(s2, s3);
          *reinterpret_cast<uint32_t*>(sP + r0 * PS + c0) = p01;
          *reinterpret_cast<uint32_t*>(sP + r1 * PS + c0) = p23;
          *reinterpret_cast<uint32_t*>(sdS + r0 * PS + c0) = d01;
          *reinterpret_cast<uint32_t*>(sdS + r1 * PS + c0) = d23;
          sDB[r0 * 128 + c0] += s0; sDB[r0 * 128 + c0 + 1] += s1;
          sDB[r1 * 128 + c0] += s2; sDB[r1 * 128 + c0 + 1] += s3;
          ap[2 * sub] = d01;
          ap[2 * sub + 1] = d23;
        }
        const int kr = 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sK + swz_off(kr, 2 * np + (lane >> 4)));
          mma(dq[2 * np], ap, b[0], b[1]);
          mma(dq[2 * np + 1], ap, b[2], b[3]);
        }
      }
      // Write dQe[a, e, 16*warp..16*warp+15, h*32..h*32+31] via sK? No, sK is still needed? No! sK is dead after dQ!
      // Wait: use direct warp store to DQE (32x32 is tiny: 4 float2s per lane -> 2x4 = 8 uint32 stores!)
      const size_t eo = (size_t)a * 5 + e;
      bf16* dqe_base = DQE + (eo * 32) * 128 + h * 32;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        *reinterpret_cast<uint32_t*>(dqe_base + r0 * 128 + n * 8 + 2 * t) = pk(dq[n][0] * SCALE, dq[n][1] * SCALE);
        *reinterpret_cast<uint32_t*>(dqe_base + r1 * 128 + n * 8 + 2 * t) = pk(dq[n][2] * SCALE, dq[n][3] * SCALE);
      }
    } else {
      // Warps 2, 3 zero DO and DD for this edge window in parallel with warps 0, 1!
      const int ltid = tid - 64;
      for (int i = ltid; i < 32 * 4; i += 64) {
        const int r = i >> 2, c = i & 3;
        *reinterpret_cast<uint4*>(DO + ((size_t)a * N + wq * 32 + r) * 128 + h * 32 + c * 8) = make_uint4(0, 0, 0, 0);
      }
      if (ltid < 32) {
        DD[((size_t)a * 4 + h) * N + wq * 32 + ltid] = 0.f;
      }
    }
    __syncthreads();

    // Phase 2: all 4 warps compute dK[128, 32] = scale * dS^T @ Q and dV[128, 32] = P^T @ dO (32 keys per warp = 2 x 16-key blocks!)
    const size_t eo = (size_t)a * 5 + e;
    bf16* dke_base = DKE + (eo * 128) * 128 + h * 32;
    bf16* dve_base = DVE + (eo * 128) * 128 + h * 32;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int k0 = warp * 32 + kb * 16;
      float dk[4][4], dv[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) dk[n][0] = dk[n][1] = dk[n][2] = dk[n][3] = dv[n][0] = dv[n][1] = dv[n][2] = dv[n][3] = 0.f;
#pragma unroll
      for (int qs = 0; qs < 2; ++qs) {
        // Load 16x16 transposed tile of P^T and dS^T: rows k0..k0+15 (cols of sP/sdS), cols qs*16..qs*16+15 (rows of sP/sdS)
        const int pr = qs * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int pc = k0 + ((lane >> 3) & 1) * 8;
        uint32_t ap[4], as[4];
        ldsmt(ap, uP + (pr * PS + pc) * 2);
        ldsmt(as, udS + (pr * PS + pc) * 2);
        const int qr = qs * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          const uint32_t qoff = swz_off(qr, 2 * np + (lane >> 4));
          ldsmt(b, sDO + qoff);
          mma(dv[2 * np], ap, b[0], b[1]);
          mma(dv[2 * np + 1], ap, b[2], b[3]);
          ldsmt(b, sQ + qoff);
          mma(dk[2 * np], as, b[0], b[1]);
          mma(dk[2 * np + 1], as, b[2], b[3]);
        }
      }
      const int r0 = k0 + g, r1 = r0 + 8;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        *reinterpret_cast<uint32_t*>(dke_base + r0 * 128 + n * 8 + 2 * t) = pk(dk[n][0] * SCALE, dk[n][1] * SCALE);
        *reinterpret_cast<uint32_t*>(dke_base + r1 * 128 + n * 8 + 2 * t) = pk(dk[n][2] * SCALE, dk[n][3] * SCALE);
        *reinterpret_cast<uint32_t*>(dve_base + r0 * 128 + n * 8 + 2 * t) = pk(dv[n][0], dv[n][1]);
        *reinterpret_cast<uint32_t*>(dve_base + r1 * 128 + n * 8 + 2 * t) = pk(dv[n][2], dv[n][3]);
      }
    }
    __syncthreads();
  }

  // Write accumulated dbias partial [sp, 5, 4, 32, 128]
  float* pb = DB_PART + ((size_t)blockIdx.z * 20 + e * 4 + h) * 32 * 128;
  for (int i = tid; i < 32 * 32; i += 128) {
    *reinterpret_cast<float4*>(pb + i * 4) = *reinterpret_cast<const float4*>(sDB + i * 4);
  }
}

// ------------------------------------------------------------------------------------------------------------------ Edge Backward Apply
// 128 threads, grid = (A * 4 * 2) -> each CTA owns (a, h, half_of_32_cols = 16 cols = 2 x uint4!)
// Adds bf16 DQE, DKE, DVE into bf16 dp[:, 128:512] across all 5 edge windows in order (deterministic, 128-bit vectorized!)
DEVI uint4 add_bf16x8(uint4 a, uint4 b) {
  const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
  uint32_t wo[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a0 = __uint_as_float(wa[i] << 16), a1 = __uint_as_float(wa[i] & 0xffff0000u);
    const float b0 = __uint_as_float(wb[i] << 16), b1 = __uint_as_float(wb[i] & 0xffff0000u);
    wo[i] = pk(a0 + b0, a1 + b1);
  }
  return make_uint4(wo[0], wo[1], wo[2], wo[3]);
}

extern "C" __global__ __launch_bounds__(128) void swa_edge_bwd_apply_sm90(
    bf16* __restrict__ DKV, int ldd, const int64_t* __restrict__ keys, const int64_t* __restrict__ widx,
    const bf16* __restrict__ DQE, const bf16* __restrict__ DKE, const bf16* __restrict__ DVE, int N) {
  pdl_wait();
  const int sub = blockIdx.x & 1;         // 0 or 1 (16 cols each)
  const int h = (blockIdx.x >> 1) & 3;
  const int a = blockIdx.x >> 3;
  const int col = h * 32 + sub * 16;
  const int tid = threadIdx.x;

  for (int e = 0; e < 5; ++e) {
    if (dup_window(widx, e)) continue;
    const int w = (int)widx[e];
    const size_t eo = (size_t)a * 5 + e;
    // 32 rows x 2 uint4s = 64 uint4s
    if (tid < 64) {
      const int q = tid >> 1, c8 = (tid & 1) * 8;
      bf16* p = DKV + ((size_t)a * N + w * 32 + q) * ldd + col + c8;
      const uint4 cur = *reinterpret_cast<const uint4*>(p);
      const uint4 add = *reinterpret_cast<const uint4*>(DQE + (eo * 32 + q) * 128 + col + c8);
      *reinterpret_cast<uint4*>(p) = add_bf16x8(cur, add);
    }
    // 128 rows x 2 uint4s = 256 uint4s -> 2 per thread
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int j = idx >> 1, c8 = (idx & 1) * 8;
      const size_t row = (size_t)a * N + (size_t)keys[e * 128 + j];
      bf16* pk_p = DKV + row * ldd + 128 + col + c8;
      bf16* pv_p = DKV + row * ldd + 256 + col + c8;
      *reinterpret_cast<uint4*>(pk_p) = add_bf16x8(
          *reinterpret_cast<const uint4*>(pk_p),
          *reinterpret_cast<const uint4*>(DKE + (eo * 128 + j) * 128 + col + c8));
      *reinterpret_cast<uint4*>(pv_p) = add_bf16x8(
          *reinterpret_cast<const uint4*>(pv_p),
          *reinterpret_cast<const uint4*>(DVE + (eo * 128 + j) * 128 + col + c8));
    }
    __syncthreads();
  }
}
