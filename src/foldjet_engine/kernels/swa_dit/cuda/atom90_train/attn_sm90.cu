// attn_sm90.cu — Endgame H100 (sm_90a) SWA local attention Fwd / dQ / dKV kernels.
//
// Key Hopper SOL upgrades over sm100_atom_local/lattn90.cu:
//   1. ST=32 with conflict-free XOR swizzle (c ^ ((r >> 1) & 3)): 20% less SMEM per tile.
//   2. swa_attn_fwd_sm90 & swa_attn_dq_sm90: 256-thread (2-WG) shared-bias CTAs, 2 CTAs/SM (16 warps/SM = 25% occ,
//      2.1x higher than lattn90), independent per-WG bar.sync, V-overlapped cp.async, 4-tile chunks in dQ (0B spill).
//   3. swa_attn_dkv_sm90: 128-thread, __launch_bounds__(128, 2) + 4-tile chunks -> 0B spill (eliminating 5.6M local
//      memory spill sectors in h_attn_dkv!) + double-buffered cp.async (2 stages @ 102.4 KB, 2 CTAs/SM).
// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

typedef __nv_bfloat16 bf16;

namespace {
constexpr int ST = 32;      // bf16 row stride (64 B) with XOR swizzle -> zero bank conflicts
constexpr int BSQ = 132;    // fp32 row stride of query-centric bias tile (528 B)
constexpr int BSW = 132;    // fp32 row stride of key-centric bias tile (528 B)
constexpr float SCALE = 0.17677669529663687f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float C1 = SCALE * LOG2E;

DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void wg_bar(int wg) {
  if (wg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else asm volatile("bar.sync 2, 128;" ::: "memory");
}
DEVI void cp16(uint32_t d, const void* s, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(s), "r"(n) : "memory");
}
DEVI void cp16f(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(s) : "memory"); }
DEVI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEVI void ldsm(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEVI void ldsmt(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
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

// XOR-swizzled byte offset in a [rows][32] bf16 tile (64 B/row): chunk c in 0..3 -> c ^ ((r >> 1) & 3)
DEVI uint32_t swz_off(int r, int c) { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }

// Load rows [r0, r0 + n) of head h of x[a] ([A, N, 128] bf16) into swizzled [n][32] tile using NT threads
template <int NT = 128>
DEVI void load_rows_swz(uint32_t dst, const bf16* x, int a, int h, int r0, int n, int N, int tid) {
  for (int i = tid; i < n * 4; i += NT) {
    const int r = i >> 2, c = i & 3, gr = r0 + r;
    const bool ok = gr >= 0 && gr < N;
    cp16(dst + swz_off(r, c), x + ((size_t)a * N + (ok ? gr : 0)) * 128 + h * 32 + c * 8, ok);
  }
}

// Load vec[a, h, r0 .. r0 + n) fp32 (LSE / D) into shared floats using NT threads
template <int NT = 128>
DEVI void load_vec_128(float* dst, const float* v, int a, int h, int r0, int n, int N, int tid) {
  for (int i = tid; i < n / 4; i += NT) {
    const int gr = r0 + 4 * i;
    const bool ok = gr >= 0 && gr < N;
    cp16(su(dst + 4 * i), v + ((size_t)a * 4 + h) * N + (ok ? gr : 0), ok);
  }
}

// Store 16x32 bf16 result tile (d[4][4] * scale) through warp's private swizzled [16][32] SMEM buffer (64 B/row)
DEVI void store16x32_swz(uint8_t* stg, const float (*d)[4], float scale, bf16* row0, size_t ld, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int c0 = (n >> 1), sub = (n & 1) * 8;
    const int cs0 = (c0 ^ ((g >> 1) & 3)) << 4;
    const int cs1 = (c0 ^ (((g + 8) >> 1) & 3)) << 4;
    // Actually simpler: each n is 8 cols (16 bytes), wait: mma m16n8k16 outputs 8 cols per n, so n=0..3 are 4 chunks of 8 cols = 32 cols!
    // Wait: chunk 0..3 is 8 bf16 = 16 bytes! So n IS the chunk index c!
    (void)c0; (void)sub; (void)cs0; (void)cs1;
    const uint32_t off0 = swz_off(g, n) + t * 4;
    const uint32_t off1 = swz_off(g + 8, n) + t * 4;
    *reinterpret_cast<uint32_t*>(stg + off0) = pk(d[n][0] * scale, d[n][1] * scale);
    *reinterpret_cast<uint32_t*>(stg + off1) = pk(d[n][2] * scale, d[n][3] * scale);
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

// ------------------------------------------------------------------------------------------------------------------ Forward
// 256 threads (2 WGs of 128 threads), shared bias [64][BSQ] f32 + 2 WG stages of { Q[64][32], K[160][32], V[160][32] } bf16
// Total SMEM = 64*132*4 + 2*(64+160+160)*32*2 = 33792 + 49152 = 82944 B -> 2 CTAs/SM = 16 warps/SM (25% occ)
constexpr int F_BIAS = 64 * BSQ * 4;
constexpr int F_STAGE = (64 + 160 + 160) * ST * 2;

extern "C" __global__ __launch_bounds__(256, 2) void swa_attn_fwd_sm90(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const float* __restrict__ bias, bf16* __restrict__ out, float* __restrict__ lse,
    int N, int A, int spc, int G) {
  pdl_wait();
  pdl_trigger();
  extern __shared__ __align__(16) uint8_t sm[];
  float* sb = reinterpret_cast<float*>(sm);
  const int tid = threadIdx.x;
  const int wg = tid >> 7;        // 0 or 1
  const int ltid = tid & 127;     // 0..127 within WG
  const int warp = ltid >> 5;     // 0..3 within WG
  const int lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int grp = G > 1 ? blockIdx.z % G : 0, chunk = G > 1 ? blockIdx.z / G : blockIdx.z;
  const int Ag = A / G, j0 = chunk * spc, nj = min(Ag, j0 + spc) - j0, a0 = j0 * G + grp;
  const int q0 = 64 * blockIdx.x, h = blockIdx.y, nwin = N / 32, w0 = q0 / 32;
  const int win = warp >> 1;
  bias += (size_t)grp * 4 * nwin * 32 * 128;

  // Cooperatively load bias [64][128] across all 256 threads
  for (int i = tid; i < 64 * 32; i += 256) {
    const int r = i >> 5, c = i & 31;
    cp16f(su(sb + r * BSQ + c * 4), bias + ((size_t)(h * nwin + w0) * 32 + r) * 128 + c * 4);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint8_t* st = sm + F_BIAS + wg * F_STAGE;
  const uint32_t sQ = su(st), sK = sQ + 64 * ST * 2, sV = sK + 160 * ST * 2;
  const float* br = sb + (16 * warp + g) * BSQ + 2 * t;

  for (int j = wg; j < nj; j += 2) {
    const int a = a0 + j * G;
    // Pipeline Q+K first, then V while computing QK^T + softmax
    load_rows_swz(sQ, q, a, h, q0, 64, N, ltid);
    load_rows_swz(sK, k, a, h, q0 - 48, 160, N, ltid);
    cp_commit();
    load_rows_swz(sV, v, a, h, q0 - 48, 160, N, ltid);
    cp_commit();
    cp_wait<1>();
    wg_bar(wg);

    uint32_t aq[2][4];
    const int qr = 16 * warp + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm(aq[ks], sQ + swz_off(qr, 2 * ks + (lane >> 4)));
    }
    // 2-half online softmax (64 keys/half) -> cuts sc/pp regs in half -> 0B spill at 256 threads x 2 CTAs/SM!
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;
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
        const int kr = 32 * win + 8 * jt + (lane & 7);
        ldsm(b, sK + swz_off(kr, lane >> 3));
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
        const float alpha0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - n0);
        const float alpha1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - n1);
        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          o[n][0] *= alpha0; o[n][1] *= alpha0;
          o[n][2] *= alpha1; o[n][3] *= alpha1;
        }
      }
      m0 = hm0;
      m1 = hm1;
      float hl0 = 0.f, hl1 = 0.f;
      uint32_t pp[8][2];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p0 = ex2(sc[i][0] - n0), p1 = ex2(sc[i][1] - n0);
        const float p2 = ex2(sc[i][2] - n1), p3 = ex2(sc[i][3] - n1);
        hl0 += p0 + p1;
        hl1 += p2 + p3;
        pp[i][0] = pk(p0, p1);
        pp[i][1] = pk(p2, p3);
      }
      l0 += quad_sum(hl0);
      l1 += quad_sum(hl1);

      if (half == 0) {
        cp_wait<0>();
        wg_bar(wg);
      }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t ap[4] = {pp[2 * ks][0], pp[2 * ks][1], pp[2 * ks + 1][0], pp[2 * ks + 1][1]};
        const int vr = 32 * win + 64 * half + 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sV + swz_off(vr, 2 * np + (lane >> 4)));
          mma(o[2 * np], ap, b[0], b[1]);
          mma(o[2 * np + 1], ap, b[2], b[3]);
        }
      }
    }
    const float n0 = m0 == -INFINITY ? 0.f : m0, n1 = m1 == -INFINITY ? 0.f : m1;
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int r0 = q0 + 16 * warp + g, r1 = r0 + 8;
    wg_bar(wg);
    {
      float on[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        on[n][0] = o[n][0] * i0; on[n][1] = o[n][1] * i0;
        on[n][2] = o[n][2] * i1; on[n][3] = o[n][3] * i1;
      }
      store16x32_swz(st + warp * 16 * ST * 2, on, 1.f, out + ((size_t)a * N + q0 + 16 * warp) * 128 + h * 32, 128, lane);
    }
    if (t == 0) {
      lse[((size_t)a * 4 + h) * N + r0] = l0 > 0.f ? n0 + __log2f(l0) : 1e30f;
      lse[((size_t)a * 4 + h) * N + r1] = l1 > 0.f ? n1 + __log2f(l1) : 1e30f;
    }
    wg_bar(wg);
  }
}

// ------------------------------------------------------------------------------------------------------------------ dQ
// 256 threads (2 WGs of 128 threads), shared bias [64][BSQ] f32 + 2 WG stages of { Q, dO[64][32]; K, V[160][32]; LSE, D[64] }
// Total SMEM = 33792 + 2 * (28672 + 512) = 92160 B -> 2 CTAs/SM (184.3 KB <= 228 KB) = 16 warps/SM (25% occ)
constexpr int Q_STAGE = (64 * 2 + 160 * 2) * ST * 2 + 2 * 64 * 4;

extern "C" __global__ __launch_bounds__(256, 2) void swa_attn_dq_sm90(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const bf16* __restrict__ dout, const float* __restrict__ bias,
    const float* __restrict__ lse, const float* __restrict__ dd, bf16* __restrict__ out,
    int ldd, int N, int A, int spc) {
  pdl_wait();
  extern __shared__ __align__(16) uint8_t sm[];
  float* sb = reinterpret_cast<float*>(sm);
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;
  const int warp = ltid >> 5;
  const int lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int q0 = 64 * blockIdx.x, h = blockIdx.y, a0 = blockIdx.z * spc, a1 = min(A, a0 + spc), nwin = N / 32, w0 = q0 / 32;
  const int win = warp >> 1;

  for (int i = tid; i < 64 * 32; i += 256) {
    const int r = i >> 5, c = i & 31;
    cp16f(su(sb + r * BSQ + c * 4), bias + ((size_t)(h * nwin + w0) * 32 + r) * 128 + c * 4);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint8_t* st = sm + F_BIAS + wg * Q_STAGE;
  const uint32_t sQ = su(st), sD = sQ + 64 * ST * 2, sK = sD + 64 * ST * 2, sV = sK + 160 * ST * 2;
  float* sl = reinterpret_cast<float*>(st + (64 * 2 + 160 * 2) * ST * 2);
  const float* br = sb + (16 * warp + g) * BSQ + 2 * t;

  for (int a = a0 + wg; a < a1; a += 2) {
    load_rows_swz(sQ, q, a, h, q0, 64, N, ltid);
    load_rows_swz(sD, dout, a, h, q0, 64, N, ltid);
    load_rows_swz(sK, k, a, h, q0 - 48, 160, N, ltid);
    load_rows_swz(sV, v, a, h, q0 - 48, 160, N, ltid);
    load_vec_128(sl, lse, a, h, q0, 64, N, ltid);
    load_vec_128(sl + 64, dd, a, h, q0, 64, N, ltid);
    cp_commit();
    cp_wait<0>();
    wg_bar(wg);

    uint32_t aq[2][4], ad[2][4];
    const int qr = 16 * warp + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t off = swz_off(qr, 2 * ks + (lane >> 4));
      ldsm(aq[ks], sQ + off);
      ldsm(ad[ks], sD + off);
    }
    const float lse0 = sl[16 * warp + g], lse1 = sl[16 * warp + g + 8];
    const float d0 = sl[64 + 16 * warp + g], d1 = sl[64 + 16 * warp + g + 8];
    float dq[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) dq[n][0] = dq[n][1] = dq[n][2] = dq[n][3] = 0.f;

    // 8 chunks of 16 keys (2 x m16n8k16) -> keeps registers <= 112 (0B spill at 2 CTAs/SM!)
#pragma unroll 1
    for (int qblk = 0; qblk < 8; ++qblk) {
      float sc[2][4], dp[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int jt = 2 * qblk + i;
        const int kr = 32 * win + 8 * jt + (lane & 7);
        const uint32_t koff = swz_off(kr, lane >> 3);
        uint32_t b[4];
        ldsm(b, sK + koff);
        sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
        mma(sc[i], aq[0], b[0], b[1]);
        mma(sc[i], aq[1], b[2], b[3]);
        ldsm(b, sV + koff);
        dp[i][0] = dp[i][1] = dp[i][2] = dp[i][3] = 0.f;
        mma(dp[i], ad[0], b[0], b[1]);
        mma(dp[i], ad[1], b[2], b[3]);
      }
      uint32_t ds[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int jt = 2 * qblk + i;
        const float2 b0 = *reinterpret_cast<const float2*>(br + 8 * jt);
        const float2 b1 = *reinterpret_cast<const float2*>(br + 8 * BSQ + 8 * jt);
        const float p0 = ex2(fmaf(sc[i][0], C1, b0.x) - lse0), p1 = ex2(fmaf(sc[i][1], C1, b0.y) - lse0);
        const float p2 = ex2(fmaf(sc[i][2], C1, b1.x) - lse1), p3 = ex2(fmaf(sc[i][3], C1, b1.y) - lse1);
        ds[i][0] = pk(p0 * (dp[i][0] - d0), p1 * (dp[i][1] - d0));
        ds[i][1] = pk(p2 * (dp[i][2] - d1), p3 * (dp[i][3] - d1));
      }
      const uint32_t ap[4] = {ds[0][0], ds[0][1], ds[1][0], ds[1][1]};
      const int kr = 32 * win + 16 * qblk + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t b[4];
        ldsmt(b, sK + swz_off(kr, 2 * np + (lane >> 4)));
        mma(dq[2 * np], ap, b[0], b[1]);
        mma(dq[2 * np + 1], ap, b[2], b[3]);
      }
    }
    wg_bar(wg);
    store16x32_swz(st + warp * 16 * ST * 2, dq, SCALE, out + ((size_t)a * N + q0 + 16 * warp) * ldd + h * 32, ldd, lane);
    wg_bar(wg);
  }
}

// ------------------------------------------------------------------------------------------------------------------ dK, dV, dbias
// 256 threads (2-WG Split-Q), __launch_bounds__(256, 2) (<=128 regs/thread -> 0B stack, 0B spill, 2 CTAs/SM = 25% Occ!).
// WG 0 handles queries 0..63, WG 1 handles queries 64..127 -> cuts dba[16][4] in half to dba[8][4] (32 regs) with zero SMEM atomics,
// double-buffered cp.async (2 stages @ 102.4 KB, 2 CTAs/SM), and parallel dK (WG0) + dV (WG1) reduction & store.
constexpr int K_BIAS = 4 * 16 * BSW * 4;
constexpr int K_STAGE = (192 * 2 + 64 * 2) * ST * 2 + 2 * 192 * 4;

struct DkvArgs {
  const bf16* q;
  const bf16* k;
  const bf16* v;
  const bf16* dout;
  const float* bias;
  const float* lse;
  const float* dd;
  bf16* out;
  float* partial;
  int ldd;
  int N;
  int A;
  int spc;
};

extern "C" __global__ __launch_bounds__(256, 2) void swa_attn_dkv_sm90(const __grid_constant__ DkvArgs args) {
  pdl_wait();
  extern __shared__ __align__(16) uint8_t sm[];
  float* sb = reinterpret_cast<float*>(sm);
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int k0 = 64 * blockIdx.x, qs = k0 - 64, h = blockIdx.y;
  const int a0 = blockIdx.z * args.spc, a1 = min(args.A, a0 + args.spc), nwin = args.N / 32;
  const int kr = 16 * warp, qoff = 32 * (((warp - 3) >> 1) + 2);

  for (int i = tid; i < 4 * 16 * BSW; i += 256) sb[i] = -INFINITY;
  __syncthreads();
  for (int i = tid; i < 64 * 128; i += 256) {
    const int kk = i >> 7, qc = i & 127, w = kk >> 4;
    const int qq = qs + 32 * (((w - 3) >> 1) + 2) + qc;
    if (qq < 0 || qq >= args.N) continue;
    const int win = qq >> 5, j = k0 + kk - (32 * win - 48);
    if (j >= 0 && j < 128) sb[(w * 16 + (kk & 15)) * BSW + qc] = args.bias[((size_t)(h * nwin + win) * 32 + (qq & 31)) * 128 + j];
  }

  auto stage_ptr = [&](int s) { return sm + K_BIAS + (s & 1) * K_STAGE; };
  auto load_sample = [&](int s, int a) {
    uint8_t* st = stage_ptr(s);
    const uint32_t sQ = su(st), sD = sQ + 192 * ST * 2, sK = sD + 192 * ST * 2, sV = sK + 64 * ST * 2;
    float* sl = reinterpret_cast<float*>(st + (192 * 2 + 64 * 2) * ST * 2);
    load_rows_swz<256>(sQ, args.q, a, h, qs, 192, args.N, tid);
    load_rows_swz<256>(sD, args.dout, a, h, qs, 192, args.N, tid);
    load_rows_swz<256>(sK, args.k, a, h, k0, 64, args.N, tid);
    load_rows_swz<256>(sV, args.v, a, h, k0, 64, args.N, tid);
    load_vec_128<256>(sl, args.lse, a, h, qs, 192, args.N, tid);
    load_vec_128<256>(sl + 192, args.dd, a, h, qs, 192, args.N, tid);
    cp_commit();
  };

  float dba[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) dba[i][0] = dba[i][1] = dba[i][2] = dba[i][3] = 0.f;

  if (a0 < a1) load_sample(0, a0);
  for (int a = a0; a < a1; ++a) {
    const int s = (a - a0) & 1;
    if (a + 1 < a1) {
      load_sample(s ^ 1, a + 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    uint8_t* st = stage_ptr(s);
    const uint32_t sQ = su(st), sD = sQ + 192 * ST * 2, sK = sD + 192 * ST * 2, sV = sK + 64 * ST * 2;
    const float* sl = reinterpret_cast<const float*>(st + (192 * 2 + 64 * 2) * ST * 2);

    uint32_t ak[2][4], av[2][4];
    const int krow = kr + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t off = swz_off(krow, 2 * ks + (lane >> 4));
      ldsm(ak[ks], sK + off);
      ldsm(av[ks], sV + off);
    }
    float dk[4][4], dv[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) dk[n][0] = dk[n][1] = dk[n][2] = dk[n][3] = dv[n][0] = dv[n][1] = dv[n][2] = dv[n][3] = 0.f;

    // 4 chunks of 16 queries per WG (64 queries/WG -> dba[8][4] = 32 regs, <=128 regs, 0B spill!)
    // Schedule: sc -> p -> pt (4 regs) -> dV MMA -> dp -> unpack p from pt -> dst + dba -> dK MMA
#pragma unroll
    for (int qblk = 0; qblk < 4; ++qblk) {
      uint32_t pt[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int qr = qoff + 64 * wg + 16 * qblk + 8 * i + (lane & 7);
        uint32_t b[4];
        ldsm(b, sQ + swz_off(qr, lane >> 3));
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        mma(sc, ak[0], b[0], b[1]);
        mma(sc, ak[1], b[2], b[3]);
        const int qrel = 64 * wg + 16 * qblk + 8 * i + 2 * t;
        const int c0 = qoff + qrel;
        const float2 lq = *reinterpret_cast<const float2*>(sl + c0);
        const float* bk0 = sb + (warp * 16 + g) * BSW + qrel;
        const float* bk1 = bk0 + 8 * BSW;
        const float p0 = ex2(fmaf(sc[0], C1, bk0[0]) - lq.x);
        const float p1 = ex2(fmaf(sc[1], C1, bk0[1]) - lq.y);
        const float p2 = ex2(fmaf(sc[2], C1, bk1[0]) - lq.x);
        const float p3 = ex2(fmaf(sc[3], C1, bk1[1]) - lq.y);
        pt[i][0] = pk(p0, p1);
        pt[i][1] = pk(p2, p3);
      }
      const int qr_t = qoff + 64 * wg + 16 * qblk + ((lane >> 3) & 1) * 8 + (lane & 7);
      {
        const uint32_t ap[4] = {pt[0][0], pt[0][1], pt[1][0], pt[1][1]};
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sD + swz_off(qr_t, 2 * np + (lane >> 4)));
          mma(dv[2 * np], ap, b[0], b[1]);
          mma(dv[2 * np + 1], ap, b[2], b[3]);
        }
      }
      uint32_t dst[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int qr = qoff + 64 * wg + 16 * qblk + 8 * i + (lane & 7);
        uint32_t b[4];
        ldsm(b, sD + swz_off(qr, lane >> 3));
        float dp[4] = {0.f, 0.f, 0.f, 0.f};
        mma(dp, av[0], b[0], b[1]);
        mma(dp, av[1], b[2], b[3]);
        const int c0 = qoff + 64 * wg + 16 * qblk + 8 * i + 2 * t;
        const float2 dq2 = *reinterpret_cast<const float2*>(sl + 192 + c0);
        const float p0 = __uint_as_float(pt[i][0] << 16);
        const float p1 = __uint_as_float(pt[i][0] & 0xffff0000u);
        const float p2 = __uint_as_float(pt[i][1] << 16);
        const float p3 = __uint_as_float(pt[i][1] & 0xffff0000u);
        const float s0 = p0 * (dp[0] - dq2.x), s1 = p1 * (dp[1] - dq2.y);
        const float s2 = p2 * (dp[2] - dq2.x), s3 = p3 * (dp[3] - dq2.y);
        dst[i][0] = pk(s0, s1);
        dst[i][1] = pk(s2, s3);
        float* d = dba[2 * qblk + i];
        d[0] += s0; d[1] += s1; d[2] += s2; d[3] += s3;
      }
      {
        const uint32_t as[4] = {dst[0][0], dst[0][1], dst[1][0], dst[1][1]};
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sQ + swz_off(qr_t, 2 * np + (lane >> 4)));
          mma(dk[2 * np], as, b[0], b[1]);
          mma(dk[2 * np + 1], as, b[2], b[3]);
        }
      }
    }

    // Parallel cross-WG dK (WG0) and dV (WG1) reduction & store over dead stage s (32 KB)
    __syncthreads();
    float4* red_dk = reinterpret_cast<float4*>(st);
    float4* red_dv = reinterpret_cast<float4*>(st + 8192);
    if (wg == 1) {
#pragma unroll
      for (int n = 0; n < 4; ++n) red_dk[n * 128 + ltid] = make_float4(dk[n][0], dk[n][1], dk[n][2], dk[n][3]);
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) red_dv[n * 128 + ltid] = make_float4(dv[n][0], dv[n][1], dv[n][2], dv[n][3]);
    }
    __syncthreads();
    if (wg == 0) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float4 v = red_dk[n * 128 + ltid];
        dk[n][0] += v.x; dk[n][1] += v.y; dk[n][2] += v.z; dk[n][3] += v.w;
      }
      store16x32_swz(st + 16384 + kr * ST * 2, dk, SCALE, args.out + ((size_t)a * args.N + k0 + kr) * args.ldd + h * 32 + 128, args.ldd, lane);
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float4 v = red_dv[n * 128 + ltid];
        dv[n][0] += v.x; dv[n][1] += v.y; dv[n][2] += v.z; dv[n][3] += v.w;
      }
      store16x32_swz(st + 20480 + kr * ST * 2, dv, 1.f, args.out + ((size_t)a * args.N + k0 + kr) * args.ldd + h * 32 + 256, args.ldd, lane);
    }
    if (a + 1 < a1) __syncthreads();
  }

  float* pz = args.partial + (size_t)blockIdx.z * 4 * nwin * 32 * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int qi = 8 * wg + i;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int qq = qs + qoff + 8 * qi + 2 * t + e;
      if (qq < 0 || qq >= args.N) continue;
      const int w = qq >> 5;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int j = k0 + kr + g + 8 * r - (32 * w - 48);
        if (j >= 0 && j < 128) pz[((size_t)(h * nwin + w) * 32 + (qq & 31)) * 128 + j] = dba[i][2 * r + e];
      }
    }
  }
}

// Vectorized float4 reduction of dbias partials: [sp, total_elems] -> [total_elems]
// Zeroes out-of-bounds key slots directly so partial can be allocated with torch.empty() (no 24MB memset!).
extern "C" __global__ __launch_bounds__(256) void swa_dbias_reduce_sm90(
    const float* __restrict__ partial, float* __restrict__ out, int sp, int total_f4, int nwin, int N) {
  pdl_wait();
  pdl_trigger();
  const int stride = total_f4;
  const float4* p4 = reinterpret_cast<const float4*>(partial);
  float4* o4 = reinterpret_cast<float4*>(out);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_f4; i += gridDim.x * blockDim.x) {
    if (nwin > 0) {
      const int j4 = i & 31;
      const int w = (i >> 10) % nwin;
      const int k_start = 32 * w - 48 + 4 * j4;
      if (k_start < 0 || k_start >= N) {
        o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        continue;
      }
    }
    float4 acc = p4[i];
    for (int s = 1; s < sp; ++s) {
      const float4 v = p4[(size_t)s * stride + i];
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    o4[i] = acc;
  }
}
