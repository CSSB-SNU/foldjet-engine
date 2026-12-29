// lattn90_cfa.cu — OPT-IN approximate forms of h_attn_fwd (lattn90.cu, the bf16 inference window attention on sm_90a), measured against
// the engine's accuracy standard (batch 5 of the colabfold-cuda bring-in). Nothing here runs unless FOLDJET_CF_ATOM_APPROX selects a mode
// (kernels/integrations/local_dit_h100.py); lattn90.cu and every default cubin are unchanged.
//
// The approximations are colabfold-cuda's atom attention forms (af3/src/atom.cuh @ 147b299c2480468cd6f58784368d408c1cdc2853:
// atomAttentionMMA1WH2 = half pair logits + ex2.approx.f16x2, and atomwg::atomAttentionWg90K<HQK, LB, ORD0, PVH> = --approx 2: Q K^T
// accumulated in f16 from the f16 bias, half max / subtract / exp, P V accumulated in f16 behind cf's overflow detector). Copied from
// colabfold-cuda (Beerware, Sergey Ovchinnikov and contributors):
//   "THE BEER-WARE LICENSE" (Revision 42): Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you retain this
//   notice you can do whatever you want with this stuff. If we meet some day, and you think this stuff is worth it, you can buy me a
//   beer in return.
// What is cf's: the numeric forms (which values are f16, where the f16 roundings sit, the f16 accumulators, the exponent test of the
// overflow detector, the pairwise f16 row sums). What is adapted to this engine: the kernel frame is lattn90.cu's h_attn_fwd (mma.sync
// m16n8k16 instead of wgmma; 64 queries x one head x a chunk of samples a CTA, 160-key union, LSE written as before); the gate is applied
// in post90t, not here; the output is bf16; a fully masked row is guarded as h_attn_fwd does (n = 0); the PVH overflow is handled in the
// warp (the tile's P V is redone with f32 accumulators) instead of cf's host-side rerun of the whole seed group with PV_HACC_OFF, which a
// captured graph cannot do; each redo increments *ovf (may be null).
//
// MODE bits (template; extern "C" entries h_attn_fwd_cfa_<MODE>):
//   B16  1  bias2 stored as f16 [4, nwin, 32, 128] (cf: half pairLogits), read as f16 into shared memory
//   F16  2  q / k / v are f16 (pre90 / pre90t built with -DQKV_F16=1), P is f16, products f16 x f16 -> f32
//   HE   4  P = ex2.approx.f16x2(f16(s - m)) (cf); without F16: ex2.approx.ftz.bf16x2(bf16(s - m)) (engine form, P is bf16 there)
//   HQK  8  (needs B16 | F16 | HE) S = bias + (q C1) k^T accumulated in f16; max, s - m in f16 pairs (cf HQK)
//   PVH 16  (needs F16) O = P V accumulated in f16; the overflow test of cf; on a hit the warp redoes P V in f32
// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__

typedef __nv_bfloat16 bf16;

namespace {
constexpr int ST = 40;      // 16-bit row stride of the staged tiles (80 B)
constexpr int BSQ = 136;    // row stride of the bias tile (fp32 words, or halves with B16)
constexpr float SCALE = 0.17677669529663687f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float C1 = SCALE * LOG2E;
enum { B16 = 1, F16 = 2, HE = 4, HQK = 8, PVH = 16 };

DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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
template <bool H> DEVI void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  if constexpr (H)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// f16 accumulators: c[0] = row g (columns 2 t, 2 t + 1), c[1] = row g + 8
DEVI void mmah(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t pk(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEVI uint32_t pkh(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEVI float2 uph(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return __half22float2(h); }
DEVI float2 upb(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEVI uint32_t ex2b2(uint32_t x) { uint32_t r; asm("ex2.approx.ftz.bf16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEVI uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t hsub2(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
// cf's test: an f16 with the exponent field all ones (inf / nan) carries into its sign bit
DEVI bool bad_h2(uint32_t u) { return (((u & 0x7c007c00u) + 0x04000400u) & 0x80008000u) != 0u; }
DEVI float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}
DEVI float quad_sum(float v) {
  v += __shfl_xor_sync(~0u, v, 1);
  return v + __shfl_xor_sync(~0u, v, 2);
}
DEVI void load_rows(uint32_t dst, const uint16_t* x, int a, int h, int r0, int n, int N, int tid) {
  for (int i = tid; i < n * 4; i += 128) {
    const int r = i >> 2, c = i & 3, gr = r0 + r;
    const bool ok = gr >= 0 && gr < N;
    cp16(dst + (r * ST + c * 8) * 2, x + ((size_t)a * N + (ok ? gr : 0)) * 128 + h * 32 + c * 8, ok);
  }
}
DEVI void store16x32(uint8_t* stg, const float (*d)[4], bf16* row0, size_t ld, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    *reinterpret_cast<uint32_t*>(stg + g * 80 + n * 16 + t * 4) = pk(d[n][0], d[n][1]);
    *reinterpret_cast<uint32_t*>(stg + (g + 8) * 80 + n * 16 + t * 4) = pk(d[n][2], d[n][3]);
  }
  __syncwarp();
#pragma unroll
  for (int c = lane; c < 64; c += 32) {
    const int row = c >> 2, part = c & 3;
    *reinterpret_cast<uint4*>(row0 + (size_t)row * ld + part * 8) = *reinterpret_cast<const uint4*>(stg + row * 80 + part * 16);
  }
  __syncwarp();
}

constexpr int F_STAGE = (64 + 160 + 160) * ST * 2;
constexpr int FSTG = 2;

template <int MODE>
DEVI void attn_cfa(const uint16_t* q, const uint16_t* k, const uint16_t* v, const void* bias_, bf16* out, float* lse, int N, int A, int spc,
                   int G, unsigned* ovf) {
  constexpr bool BH = MODE & B16, FH = MODE & F16, EH = MODE & HE, QH = MODE & HQK, VH = MODE & PVH;
  static_assert(!QH || (BH && FH && EH), "HQK needs B16 | F16 | HE");
  static_assert(!VH || FH, "PVH needs F16");
  constexpr int F_BIAS = 64 * BSQ * (BH ? 2 : 4);
  pdl_wait();
  pdl_trigger();
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = G > 1 ? blockIdx.z % G : 0, chunk = G > 1 ? blockIdx.z / G : blockIdx.z;
  const int Ag = A / G, j0 = chunk * spc, nj = min(Ag, j0 + spc) - j0, a0 = j0 * G + grp;
  const int q0 = 64 * blockIdx.x, h = blockIdx.y, nwin = N / 32, w0 = q0 / 32;
  const int win = warp >> 1;
  if constexpr (BH) {
    const __half* bias = reinterpret_cast<const __half*>(bias_) + (size_t)grp * 4 * nwin * 32 * 128;
    __half* sb = reinterpret_cast<__half*>(sm);
    for (int i = tid; i < 64 * 16; i += 128) {
      const int r = i >> 4, c = i & 15;
      cp16f(su(sb + r * BSQ + c * 8), bias + ((size_t)(h * nwin + w0) * 32 + r) * 128 + c * 8);
    }
  } else {
    const float* bias = reinterpret_cast<const float*>(bias_) + (size_t)grp * 4 * nwin * 32 * 128;
    float* sb = reinterpret_cast<float*>(sm);
    for (int i = tid; i < 64 * 32; i += 128) {
      const int r = i >> 5, c = i & 31;
      cp16f(su(sb + r * BSQ + c * 4), bias + ((size_t)(h * nwin + w0) * 32 + r) * 128 + c * 4);
    }
  }
  auto stage = [&](int s) { return su(sm + F_BIAS + (s % FSTG) * F_STAGE); };
  auto load = [&](int s, int a) {
    const uint32_t b = stage(s);
    load_rows(b, q, a, h, q0, 64, N, tid);
    load_rows(b + 64 * ST * 2, k, a, h, q0 - 48, 160, N, tid);
    load_rows(b + (64 + 160) * ST * 2, v, a, h, q0 - 48, 160, N, tid);
  };
  if (nj > 0) load(0, a0);
  cp_commit();
  for (int j = 0; j < nj; ++j) {
    const int a = a0 + j * G;
    const int s = j & 1;
    if (j + 1 < nj) load(s ^ 1, a + G);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    const uint32_t sQ = stage(s), sK = sQ + 64 * ST * 2, sV = sK + 160 * ST * 2;
    uint32_t aq[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) ldsm(aq[ks], sQ + ((16 * warp + (lane & 7) + ((lane >> 3) & 1) * 8) * ST + 16 * ks + (lane >> 4) * 8) * 2);
    float m0, m1;
    uint32_t pp[16][2];                                     // P (16-bit pairs): [jt][0] row g, [jt][1] row g + 8
    float l0 = 0.f, l1 = 0.f;
    if constexpr (QH) {
      // cf: q pre-scaled by scale log2(e) in f32 and rounded to f16 once; the f16 bias is the accumulator's start
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = uph(aq[ks][e]); aq[ks][e] = pkh(f.x * C1, f.y * C1); }
      const __half* br = reinterpret_cast<const __half*>(sm) + (16 * warp + g) * BSQ + 2 * t;
      uint32_t sh[16][2];
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        sh[jt][0] = *reinterpret_cast<const uint32_t*>(br + 8 * jt);
        sh[jt][1] = *reinterpret_cast<const uint32_t*>(br + 8 * BSQ + 8 * jt);
        uint32_t b[4];
        ldsm(b, sK + ((32 * win + 8 * jt + (lane & 7)) * ST + (lane >> 3) * 8) * 2);
        mmah(sh[jt], aq[0], b[0], b[1]);
        mmah(sh[jt], aq[1], b[2], b[3]);
      }
      uint32_t x0 = sh[0][0], x1 = sh[0][1];
#pragma unroll
      for (int jt = 1; jt < 16; ++jt) { x0 = hmax2(x0, sh[jt][0]); x1 = hmax2(x1, sh[jt][1]); }
      const float2 e0 = uph(x0), e1 = uph(x1);
      m0 = quad_max(fmaxf(e0.x, e0.y));
      m1 = quad_max(fmaxf(e1.x, e1.y));
      const float n0 = m0 == -INFINITY ? 0.f : m0, n1 = m1 == -INFINITY ? 0.f : m1;
      m0 = n0; m1 = n1;
      const uint32_t mh0 = pkh(n0, n0), mh1 = pkh(n1, n1);
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) { pp[jt][0] = ex2h2(hsub2(sh[jt][0], mh0)); pp[jt][1] = ex2h2(hsub2(sh[jt][1], mh1)); }
    } else {
      float sc[16][4];
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        uint32_t b[4];
        ldsm(b, sK + ((32 * win + 8 * jt + (lane & 7)) * ST + (lane >> 3) * 8) * 2);
        sc[jt][0] = sc[jt][1] = sc[jt][2] = sc[jt][3] = 0.f;
        mma<FH>(sc[jt], aq[0], b[0], b[1]);
        mma<FH>(sc[jt], aq[1], b[2], b[3]);
      }
      m0 = -INFINITY; m1 = -INFINITY;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        float2 b0, b1;
        if constexpr (BH) {
          const __half* br = reinterpret_cast<const __half*>(sm) + (16 * warp + g) * BSQ + 2 * t;
          b0 = uph(*reinterpret_cast<const uint32_t*>(br + 8 * jt));
          b1 = uph(*reinterpret_cast<const uint32_t*>(br + 8 * BSQ + 8 * jt));
        } else {
          const float* br = reinterpret_cast<const float*>(sm) + (16 * warp + g) * BSQ + 2 * t;
          b0 = *reinterpret_cast<const float2*>(br + 8 * jt);
          b1 = *reinterpret_cast<const float2*>(br + 8 * BSQ + 8 * jt);
        }
        sc[jt][0] = fmaf(sc[jt][0], C1, b0.x);
        sc[jt][1] = fmaf(sc[jt][1], C1, b0.y);
        sc[jt][2] = fmaf(sc[jt][2], C1, b1.x);
        sc[jt][3] = fmaf(sc[jt][3], C1, b1.y);
        m0 = fmaxf(m0, fmaxf(sc[jt][0], sc[jt][1]));
        m1 = fmaxf(m1, fmaxf(sc[jt][2], sc[jt][3]));
      }
      m0 = quad_max(m0);
      m1 = quad_max(m1);
      const float n0 = m0 == -INFINITY ? 0.f : m0, n1 = m1 == -INFINITY ? 0.f : m1;
      m0 = n0; m1 = n1;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) {
        if constexpr (EH && FH) {
          pp[jt][0] = ex2h2(pkh(sc[jt][0] - n0, sc[jt][1] - n0));
          pp[jt][1] = ex2h2(pkh(sc[jt][2] - n1, sc[jt][3] - n1));
        } else if constexpr (EH) {
          pp[jt][0] = ex2b2(pk(sc[jt][0] - n0, sc[jt][1] - n0));
          pp[jt][1] = ex2b2(pk(sc[jt][2] - n1, sc[jt][3] - n1));
        } else {
          const float p0 = ex2(sc[jt][0] - n0), p1 = ex2(sc[jt][1] - n0), p2 = ex2(sc[jt][2] - n1), p3 = ex2(sc[jt][3] - n1);
          l0 += p0 + p1;
          l1 += p2 + p3;
          pp[jt][0] = FH ? pkh(p0, p1) : pk(p0, p1);
          pp[jt][1] = FH ? pkh(p2, p3) : pk(p2, p3);
        }
      }
    }
    if constexpr (EH) {                                     // row sums of the 16-bit P (cf: two P pairs added in f16, then f32)
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        if constexpr (FH) {
          const float2 f0 = uph(hadd2(pp[2 * ks][0], pp[2 * ks + 1][0])), f1 = uph(hadd2(pp[2 * ks][1], pp[2 * ks + 1][1]));
          l0 += f0.x + f0.y;
          l1 += f1.x + f1.y;
        } else {
          const float2 a0 = upb(pp[2 * ks][0]), a1 = upb(pp[2 * ks + 1][0]), c0 = upb(pp[2 * ks][1]), c1 = upb(pp[2 * ks + 1][1]);
          l0 += (a0.x + a0.y) + (a1.x + a1.y);
          l1 += (c0.x + c0.y) + (c1.x + c1.y);
        }
      }
    }
    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    float o[4][4];
    auto pv32 = [&]() {
#pragma unroll
      for (int n = 0; n < 4; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint32_t ap[4] = {pp[2 * ks][0], pp[2 * ks][1], pp[2 * ks + 1][0], pp[2 * ks + 1][1]};
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sV + ((32 * win + 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7)) * ST + 8 * (2 * np + (lane >> 4))) * 2);
          mma<FH>(o[2 * np], ap, b[0], b[1]);
          mma<FH>(o[2 * np + 1], ap, b[2], b[3]);
        }
      }
    };
    if constexpr (VH) {
      uint32_t oh[4][2];
#pragma unroll
      for (int n = 0; n < 4; ++n) oh[n][0] = oh[n][1] = 0u;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint32_t ap[4] = {pp[2 * ks][0], pp[2 * ks][1], pp[2 * ks + 1][0], pp[2 * ks + 1][1]};
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsmt(b, sV + ((32 * win + 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7)) * ST + 8 * (2 * np + (lane >> 4))) * 2);
          mmah(oh[2 * np], ap, b[0], b[1]);
          mmah(oh[2 * np + 1], ap, b[2], b[3]);
        }
      }
      bool bad = false;
#pragma unroll
      for (int n = 0; n < 4; ++n) bad |= bad_h2(oh[n][0]) | bad_h2(oh[n][1]);
      if (__any_sync(~0u, bad)) {                           // overflow in this warp's tile: P V again with f32 accumulators
        pv32();
        if (lane == 0 && ovf) atomicAdd(ovf, 1u);
      } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 x = uph(oh[n][0]), y = uph(oh[n][1]);
          o[n][0] = x.x; o[n][1] = x.y; o[n][2] = y.x; o[n][3] = y.y;
        }
      }
    } else {
      pv32();
    }
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int r0 = q0 + 16 * warp + g, r1 = r0 + 8;
    {
      float on[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) { on[n][0] = o[n][0] * i0; on[n][1] = o[n][1] * i0; on[n][2] = o[n][2] * i1; on[n][3] = o[n][3] * i1; }
      store16x32(sm + F_BIAS + (j % FSTG) * F_STAGE + warp * 16 * ST * 2, on, out + ((size_t)a * N + q0 + 16 * warp) * 128 + h * 32, 128, lane);
    }
    if (t == 0) {
      lse[((size_t)a * 4 + h) * N + r0] = l0 > 0.f ? m0 + __log2f(l0) : 1e30f;
      lse[((size_t)a * 4 + h) * N + r1] = l1 > 0.f ? m1 + __log2f(l1) : 1e30f;
    }
    __syncthreads();
  }
}
}  // namespace

#define CFA(M)                                                                                                                              \
  extern "C" __global__ __launch_bounds__(128) void h_attn_fwd_cfa_##M(const uint16_t* q, const uint16_t* k, const uint16_t* v,         \
                                                                        const void* bias, bf16* out, float* lse, int N, int A, int spc, \
                                                                        int G, unsigned* ovf) {                                        \
    attn_cfa<M>(q, k, v, bias, out, lse, N, A, spc, G, ovf);                                                                              \
  }
CFA(1)
CFA(2)
CFA(3)
CFA(4)
CFA(7)
CFA(15)
CFA(23)
CFA(31)

// h_pair_bias with an f16 output (B16): lattn90.cu's h_pair_bias (same arithmetic, same PDL trigger, same loads; its SASS has no load
// ahead of griddepcontrol.wait, checked with c3/c22/sass_pdl.sh), the result rounded to f16 once.
extern "C" __global__ __launch_bounds__(256) void h_pair_bias_h(const void* __restrict__ z, const float* __restrict__ gamma,
                                                                 const float* __restrict__ wb, const uint8_t* __restrict__ mask,
                                                                 __half* __restrict__ out, int N, int rows, float eps, int zbf16) {
  pdl_wait();
  if (zbf16) pdl_trigger();                                // as h_pair_bias: bf16 blocks only
  const int nwin = N / 32;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    float x[16];
    if (zbf16) {
      const uint4* p = reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(z) + (size_t)r * 16);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 u = p[i];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          x[8 * i + 2 * e] = __uint_as_float(w[e] << 16);
          x[8 * i + 2 * e + 1] = __uint_as_float(w[e] & 0xffff0000u);
        }
      }
    } else {
      const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z) + (size_t)r * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 u = p[i];
        x[4 * i] = u.x; x[4 * i + 1] = u.y; x[4 * i + 2] = u.z; x[4 * i + 3] = u.w;
      }
    }
    float mean = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) mean += x[c];
    mean *= (1.f / 16.f);
    float var = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) { const float d = x[c] - mean; var += d * d; }
    const float rstd = rsqrtf(var * (1.f / 16.f) + eps);
    const int j = r & 127, w = (r >> 12) % nwin;
    const int key = 32 * w - 48 + j;
    const bool ok = key >= 0 && key < N && (mask == nullptr || mask[key]);
#pragma unroll
    for (int c = 0; c < 16; ++c) x[c] = (x[c] - mean) * rstd * gamma[c];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < 16; ++c) s = fmaf(x[c], wb[h * 16 + c], s);
      out[(size_t)h * rows + r] = __float2half_rn(ok ? s * LOG2E : -INFINITY);
    }
  }
}
