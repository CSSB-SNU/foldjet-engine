// SPDX-License-Identifier: Apache-2.0
// tc8_bidir_sm90.cu - Zero-Transpose Hopper (sm_90a) FP8 Contraction for Bidirectional TriMul (V4)
//
// Computes C[c, m, n] = (*scale_a) * (*scale_b) * sum_k opA(A)[c, m, k] * opB(B)[c, n, k]
//   A, B: [128, L, L] float8_e4m3fn (row-major)
//   C   : [128, L, L] bfloat16 (row-major)
//   Layouts:
//     0 = NT : C = A   @ B^T  (A K-major, B K-major)
//     1 = NN : C = A   @ B    (A K-major, B transposed on-the-fly in SMEM)
//     2 = TN : C = A^T @ B    (A & B transposed on-the-fly in SMEM)
//
// V4 Key Upgrades:
//   - Branchless 0-bank-conflict diagonal 64x64 SMEM transpose (zero warp divergence!).
//   - Consumer-overlapped self-transpose for L=768 TN: wg=3 only issues 12 KB TMA loads into
//     4-stage sRaw, while all 3 consumer WGs transpose their own 4 KB tile into double-buffered
//     sA[wg, 0..1] OVERLAPPED with async wgmma.m64n128k32 execution!
//   - 128B-swizzled [128, 64, 1] TMA loads for B in L=768 NN (full 128B cache-line coalescing).

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define TC8B_DEVI __device__ __forceinline__

namespace {

TC8B_DEVI uint32_t su(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <class... M>
TC8B_DEVI void pfTmaps(const M*... m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const void* const ms[] = {static_cast<const void*>(m)...};
#pragma unroll
  for (const void* x : ms) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory");
  }
#endif
}

TC8B_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}

TC8B_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(su(b)) : "memory");
}

TC8B_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}

TC8B_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
  }
}

TC8B_DEVI void tma3Load(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

TC8B_DEVI void tma3Store(uint32_t src, const CUtensorMap* m, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// 128B-swizzled K-major WGMMA descriptor: 8-row core groups 1024 B apart, swizzle mode 1 (128B).
TC8B_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

// 64B-swizzled K-major WGMMA descriptor: 8-row core groups 512 B apart, swizzle mode 2 (64B).
TC8B_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

TC8B_DEVI uint32_t packBF16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

TC8B_DEVI uint32_t swz64_u8(int row, int col) {
  return static_cast<uint32_t>(row * 64 + (((col >> 4) ^ ((row >> 1) & 3)) << 4) + (col & 15));
}

TC8B_DEVI uint32_t swz128_u8(int row, int col) {
  return static_cast<uint32_t>(row * 128 + (((col >> 4) ^ (row & 7)) << 4) + (col & 15));
}

// Branchless 0-bank-conflict diagonal 64x64 uint8 transpose: 64B-swizzled -> 64B-swizzled (128 threads).
template <int UNROLL = 2>
TC8B_DEVI void transpose64x64_swz64(uint32_t in_u, uint32_t out_u, int tid128) {
  const int warp = tid128 >> 5;
  const int lane = tid128 & 31;
  const int i = lane & 15;
  const int half = lane >> 4;
  const int br = i * 4;
  const int o0 = half;
  const int o1 = 1 ^ half;
  const int o2 = 2 + half;
  const int o3 = 3 ^ half;

#pragma unroll UNROLL
  for (int rep = 0; rep < 2; ++rep) {
    const int diag = (warp * 4) + (rep * 2) + half;
    const int j = (i + diag) & 15;
    const int bc = j * 4;

    uint32_t u0, u1, u2, u3;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u0) : "r"(in_u + swz64_u8(br + o0, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u1) : "r"(in_u + swz64_u8(br + o1, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u2) : "r"(in_u + swz64_u8(br + o2, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u3) : "r"(in_u + swz64_u8(br + o3, bc)));

    const uint32_t w0 = half ? u1 : u0;
    const uint32_t w1 = half ? u0 : u1;
    const uint32_t w2 = half ? u3 : u2;
    const uint32_t w3 = half ? u2 : u3;

    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    const uint32_t t0 = __byte_perm(a0, a1, 0x5410u);
    const uint32_t t1 = __byte_perm(a0, a1, 0x7632u);
    const uint32_t t2 = __byte_perm(b0, b1, 0x5410u);
    const uint32_t t3 = __byte_perm(b0, b1, 0x7632u);

    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o0, br)), "r"(half ? t1 : t0) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o1, br)), "r"(half ? t0 : t1) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o2, br)), "r"(half ? t3 : t2) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o3, br)), "r"(half ? t2 : t3) : "memory");
  }
}

// Branchless 0-bank-conflict diagonal 64x64 uint8 transpose: 64B-swizzled -> 128B-swizzled [64, 128] half.
template <int UNROLL = 2>
TC8B_DEVI void transpose64x64_to_swz128(uint32_t in_u, uint32_t out_u, int k_half, int tid128) {
  const int warp = tid128 >> 5;
  const int lane = tid128 & 31;
  const int i = lane & 15;
  const int half = lane >> 4;
  const int br = i * 4;
  const int col_base = k_half * 64 + br;
  const int o0 = half;
  const int o1 = 1 ^ half;
  const int o2 = 2 + half;
  const int o3 = 3 ^ half;

#pragma unroll UNROLL
  for (int rep = 0; rep < 2; ++rep) {
    const int diag = (warp * 4) + (rep * 2) + half;
    const int j = (i + diag) & 15;
    const int bc = j * 4;

    uint32_t u0, u1, u2, u3;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u0) : "r"(in_u + swz64_u8(br + o0, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u1) : "r"(in_u + swz64_u8(br + o1, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u2) : "r"(in_u + swz64_u8(br + o2, bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(u3) : "r"(in_u + swz64_u8(br + o3, bc)));

    const uint32_t w0 = half ? u1 : u0;
    const uint32_t w1 = half ? u0 : u1;
    const uint32_t w2 = half ? u3 : u2;
    const uint32_t w3 = half ? u2 : u3;

    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    const uint32_t t0 = __byte_perm(a0, a1, 0x5410u);
    const uint32_t t1 = __byte_perm(a0, a1, 0x7632u);
    const uint32_t t2 = __byte_perm(b0, b1, 0x5410u);
    const uint32_t t3 = __byte_perm(b0, b1, 0x7632u);

    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 0, col_base)), "r"(t0) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 1, col_base)), "r"(t1) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 2, col_base)), "r"(t2) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 3, col_base)), "r"(t3) : "memory");
  }
}

// Branchless 0-bank-conflict diagonal 64x64 uint8 transpose: 128B-swizzled [64, 128] n_half -> 128B-swizzled [64, 128] k_half.
TC8B_DEVI void transpose64x64_swz128_to_swz128(uint32_t in_u, int n_half, uint32_t out_u, int k_half, int tid128) {
  const int warp = tid128 >> 5;
  const int lane = tid128 & 31;
  const int i = lane & 15;
  const int half = lane >> 4;
  const int br = i * 4;
  const int out_col_base = k_half * 64 + br;
  const int in_col_off   = n_half * 64;

#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int diag = (warp * 4) + (rep * 2) + half;
    const int j = (i + diag) & 15;
    const int bc = j * 4;

    uint32_t w0, w1, w2, w3;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w0) : "r"(in_u + swz128_u8(br + 0, in_col_off + bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w1) : "r"(in_u + swz128_u8(br + 1, in_col_off + bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w2) : "r"(in_u + swz128_u8(br + 2, in_col_off + bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w3) : "r"(in_u + swz128_u8(br + 3, in_col_off + bc)));

    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    const uint32_t t0 = __byte_perm(a0, a1, 0x5410u);
    const uint32_t t1 = __byte_perm(a0, a1, 0x7632u);
    const uint32_t t2 = __byte_perm(b0, b1, 0x5410u);
    const uint32_t t3 = __byte_perm(b0, b1, 0x7632u);

    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 0, out_col_base)), "r"(t0) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 1, out_col_base)), "r"(t1) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 2, out_col_base)), "r"(t2) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz128_u8(bc + 3, out_col_base)), "r"(t3) : "memory");
  }
}

// Branchless 0-bank-conflict diagonal 64x64 uint8 transpose: 128B-swizzled [64, 128] m_half -> 64B-swizzled [64, 64].
TC8B_DEVI void transpose64x64_swz128_to_swz64(uint32_t in_u, int m_half, uint32_t out_u, int tid128) {
  const int warp = tid128 >> 5;
  const int lane = tid128 & 31;
  const int i = lane & 15;
  const int half = lane >> 4;
  const int br = i * 4;
  const int in_col_off = m_half * 64;
  const int o0 = half;
  const int o1 = 1 ^ half;
  const int o2 = 2 + half;
  const int o3 = 3 ^ half;

#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int diag = (warp * 4) + (rep * 2) + half;
    const int j = (i + diag) & 15;
    const int bc = j * 4;

    uint32_t w0, w1, w2, w3;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w0) : "r"(in_u + swz128_u8(br + 0, in_col_off + bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w1) : "r"(in_u + swz128_u8(br + 1, in_col_off + bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w2) : "r"(in_u + swz128_u8(br + 2, in_col_off + bc)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w3) : "r"(in_u + swz128_u8(br + 3, in_col_off + bc)));

    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    const uint32_t t0 = __byte_perm(a0, a1, 0x5410u);
    const uint32_t t1 = __byte_perm(a0, a1, 0x7632u);
    const uint32_t t2 = __byte_perm(b0, b1, 0x5410u);
    const uint32_t t3 = __byte_perm(b0, b1, 0x7632u);

    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o0, br)), "r"(half ? t1 : t0) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o1, br)), "r"(half ? t0 : t1) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o2, br)), "r"(half ? t3 : t2) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(out_u + swz64_u8(bc + o3, br)), "r"(half ? t2 : t3) : "memory");
  }
}

template <int SD>
TC8B_DEVI void mma192(float (&d)[96], uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
      "%96, %97, %98, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "n"(SD));
#endif
}

template <int SD>
TC8B_DEVI void mma128(float (&d)[64], uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, %66, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "n"(SD));
#endif
}

struct Tc8BidirParams {
  CUtensorMap ma;
  CUtensorMap mb;
  CUtensorMap mc;
  __nv_bfloat16* out;
  const float* scale_a;
  const float* scale_b;
  int items;
};

// Direct STG.128 BF16 epilogue for m64n192k32 / m64n128k32 (0 bytes SMEM, 64B coalesced row stores!)
template <int NGG, int NACC>
TC8B_DEVI void epilogue_stg128(
    const float (&acc)[NACC],
    float alpha,
    __nv_bfloat16* cBase,
    int r0,
    int r1,
    int ldC,
    int tig) {
#pragma unroll
  for (int gg = 0; gg < NGG; ++gg) {
    const int b = gg * 16;
    const int cOff = gg * 32 + tig * 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0;
      const int o = side ? 2 : 0;
      const uint32_t w0 = packBF16(acc[b + o + 0] * alpha,  acc[b + o + 1] * alpha);
      const uint32_t w1 = packBF16(acc[b + o + 4] * alpha,  acc[b + o + 5] * alpha);
      const uint32_t w2 = packBF16(acc[b + o + 8] * alpha,  acc[b + o + 9] * alpha);
      const uint32_t w3 = packBF16(acc[b + o + 12] * alpha, acc[b + o + 13] * alpha);
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
      const uint32_t p0 = (tig & 1) ? s01 : w0;
      const uint32_t p1 = (tig & 1) ? w1 : s01;
      const uint32_t q0 = (tig & 1) ? s23 : w2;
      const uint32_t q1 = (tig & 1) ? w3 : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
      const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "l"(cBase + static_cast<size_t>(row) * ldC + cOff),
                      "r"(out4.x), "r"(out4.y), "r"(out4.z), "r"(out4.w) : "memory");
    }
  }
}

// ======================================================================================
// Kernel 1A: L = 384 NT & NN (K_tile = 128, 128B swizzle, 3 K-tiles, 384 threads)
// ======================================================================================
constexpr int L384K128_B = 2 * 3 * 192 * 128;        // 147,456 B (144 KB)
constexpr int L384K128_A = 4 * 64 * 128;             // 32,768 B (4 stages)
constexpr int L384K128_C = 2 * (3 * 64 * 64 * 2);    // 49,152 B (48 KB)
constexpr int L384K128_SMEM = L384K128_B + L384K128_A + L384K128_C + 1024;
static_assert(L384K128_SMEM <= 232448, "L384K128 SMEM exceeds 227 KB");

template <bool TRANS_B>
__device__ void tc8_l384_k128_impl(const Tc8BidirParams& p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB   = smem;
  uint8_t* sA   = sB + L384K128_B;
  uint8_t* sC   = sA + L384K128_A;
  uint64_t* bars   = reinterpret_cast<uint64_t*>(sC + L384K128_C);
  uint64_t* aFull  = bars;        // [4]
  uint64_t* aEmpty = bars + 4;    // [4]
  uint64_t* bFull  = bars + 8;    // [3]

  const int tid = threadIdx.x;
  const int wg  = tid >> 7;
  const int tid128 = tid & 127;
  const int c   = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mc);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      barInit(aFull + s, 1);
      barInit(aEmpty + s, 2);
    }
    barInit(bFull + 0, 1);
    barInit(bFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if constexpr (TRANS_B) {
    // Double-buffered 24 KB sC[0..1] B prologue with 128B-swizzled [128, 64, 1] TMA loads (3 loads/strip)!
    const uint32_t sC_u = su(sC);
    const uint32_t sB_u = su(sB);
    if (tid == 0) {
      barExpect(bFull + 0, 3u * 8192u);
      tma3Load(sC_u + 0u,     &p.mb, bFull + 0, 0,   0, c);
      tma3Load(sC_u + 8192u,  &p.mb, bFull + 0, 128, 0, c);
      tma3Load(sC_u + 16384u, &p.mb, bFull + 0, 256, 0, c);
    }
#pragma unroll
    for (int st = 0; st < 6; ++st) {
      const int cur = st & 1;
      const uint32_t ph = (st >> 1) & 1;
      barWait(bFull + cur, ph);
      if (st + 1 < 6 && tid == 0) {
        const int nxt = (st + 1) & 1;
        const uint32_t dst_c = sC_u + static_cast<uint32_t>(nxt * 24576);
        barExpect(bFull + nxt, 3u * 8192u);
        tma3Load(dst_c + 0u,     &p.mb, bFull + nxt, 0,   (st + 1) * 64, c);
        tma3Load(dst_c + 8192u,  &p.mb, bFull + nxt, 128, (st + 1) * 64, c);
        tma3Load(dst_c + 16384u, &p.mb, bFull + nxt, 256, (st + 1) * 64, c);
      }
      const int kt = st >> 1;
      const int kh = st & 1;
      const uint32_t src_c = sC_u + static_cast<uint32_t>(cur * 24576);
      // 3 WGs each transpose 1 [64, 128] tile = 2 64x64 halves -> sB
      const int nt0 = wg * 2;
      const int nt1 = wg * 2 + 1;
      const int h0  = (nt0 >= 3) ? 1 : 0;
      const int ns0 = nt0 - h0 * 3;
      const int h1  = (nt1 >= 3) ? 1 : 0;
      const int ns1 = nt1 - h1 * 3;
      transpose64x64_swz128_to_swz128(src_c + static_cast<uint32_t>(wg * 8192), 0,
                                      sB_u + static_cast<uint32_t>((h0 * 3 + kt) * 24576 + ns0 * 8192), kh, tid128);
      transpose64x64_swz128_to_swz128(src_c + static_cast<uint32_t>(wg * 8192), 1,
                                      sB_u + static_cast<uint32_t>((h1 * 3 + kt) * 24576 + ns1 * 8192), kh, tid128);
      __syncthreads();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  }

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid128 == 0) {
      const uint32_t sA_u = su(sA);
      const uint32_t sB_u = su(sB);
      int seq = 0;
      for (int rb = 0; rb < 6; ++rb) {
#pragma unroll
        for (int kt = 0; kt < 3; ++kt, ++seq) {
          const int slot = seq & 3;
          if (seq >= 4) barWait(aEmpty + slot, ((seq - 4) >> 2) & 1);
          if constexpr (!TRANS_B) {
            if (rb == 0) {
              barExpect(aFull + slot, 8192u + 2u * 24576u);
              tma3Load(sA_u + static_cast<uint32_t>(slot * 8192), &p.ma, aFull + slot, kt * 128, 0, c);
              tma3Load(sB_u + static_cast<uint32_t>(kt * 24576), &p.mb, aFull + slot, kt * 128, 0, c);
              tma3Load(sB_u + static_cast<uint32_t>((3 + kt) * 24576), &p.mb, aFull + slot, kt * 128, 192, c);
            } else {
              barExpect(aFull + slot, 8192u);
              tma3Load(sA_u + static_cast<uint32_t>(slot * 8192), &p.ma, aFull + slot, kt * 128, rb * 64, c);
            }
          } else {
            barExpect(aFull + slot, 8192u);
            tma3Load(sA_u + static_cast<uint32_t>(slot * 8192), &p.ma, aFull + slot, kt * 128, rb * 64, c);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 208;\n" ::: "memory");
  const int wiw  = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int q    = lane & 3;
  const bool wgLead = (wiw == 0 && lane == 0);
  const float alpha = (*p.scale_a) * (*p.scale_b);
  const uint32_t sA_u = su(sA);
  const uint32_t sB_h = su(sB) + static_cast<uint32_t>(wg * 3 * 24576);
  const uint32_t myC_u = su(sC + wg * (3 * 8192));
  const int rr  = 16 * wiw + g;
  const int sw0 = rr & 7;
  const int sw8 = (rr + 8) & 7;

  int seq = 0;
  for (int rb = 0; rb < 6; ++rb) {
    float acc[96];
#pragma unroll
    for (int kt = 0; kt < 3; ++kt, ++seq) {
      const int slot = seq & 3;
      const uint32_t ph = (seq >> 2) & 1;
      barWait(aFull + slot, ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = sA_u + static_cast<uint32_t>(slot * 8192);
      const uint32_t b0 = sB_h + static_cast<uint32_t>(kt * 24576);
      if (kt == 0) {
        mma192<0>(acc, desc128(a0), desc128(b0));
      } else {
        mma192<1>(acc, desc128(a0), desc128(b0));
      }
      mma192<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
      mma192<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
      mma192<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wgLead) barArrive(aEmpty + ((seq - 1) & 3));
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (wgLead) barArrive(aEmpty + ((seq - 1) & 3));

    if (rb > 0) {
      if (wgLead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");

#pragma unroll
    for (int t = 0; t < 3; ++t) {
      const uint32_t tile_base = myC_u + static_cast<uint32_t>(t * 8192);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int idx = t * 8 + j;
        const uint32_t v0 = packBF16(alpha * acc[4 * idx + 0], alpha * acc[4 * idx + 1]);
        const uint32_t v1 = packBF16(alpha * acc[4 * idx + 2], alpha * acc[4 * idx + 3]);
        const uint32_t off0 = tile_base + static_cast<uint32_t>(rr * 128 + ((j ^ sw0) << 4) + 4 * q);
        const uint32_t off1 = tile_base + static_cast<uint32_t>((rr + 8) * 128 + ((j ^ sw8) << 4) + 4 * q);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(off0), "r"(v0) : "memory");
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(off1), "r"(v1) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");

    if (wgLead) {
      const int n0 = wg * 192;
      const int m0 = rb * 64;
      tma3Store(myC_u + 0u,     &p.mc, n0 + 0,   m0, c);
      tma3Store(myC_u + 8192u,  &p.mc, n0 + 64,  m0, c);
      tma3Store(myC_u + 16384u, &p.mc, n0 + 128, m0, c);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (wgLead) {
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
#endif
}

// ======================================================================================
// Kernel 1B: L = 384 TN (K_tile = 128, 128B swizzle, double-buffered 128B-box B prologue + K=128 A transpose)
// ======================================================================================
constexpr int L384TN_B   = 2 * 3 * 192 * 128;         // 147,456 B (144 KB, 128B swizzle)
constexpr int L384TN_A   = 2 * 64 * 128;              // 16,384 B (2 stages of 8 KB)
constexpr int L384TN_RAW = 2 * 2 * 4096;              // 16,384 B (2 stages of 8 KB = 2x 64x64)
constexpr int L384TN_C   = 2 * (3 * 64 * 64 * 2);     // 49,152 B (48 KB = 2x 24 KB for B prologue)
constexpr int L384TN_SMEM = L384TN_B + L384TN_A + L384TN_RAW + L384TN_C + 1024;  // 230,400 B
static_assert(L384TN_SMEM <= 232448, "L384TN SMEM exceeds 227 KB");

__device__ void tc8_l384_tn_impl(const Tc8BidirParams& p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB   = smem;
  uint8_t* sA   = sB + L384TN_B;
  uint8_t* sRaw = sA + L384TN_A;
  uint8_t* sC   = sRaw + L384TN_RAW;
  uint64_t* bars    = reinterpret_cast<uint64_t*>(sC + L384TN_C);
  uint64_t* aFull   = bars;        // [2]
  uint64_t* aEmpty  = bars + 2;    // [2]
  uint64_t* bBar    = bars + 4;    // [2]
  uint64_t* rawFull = bars + 6;    // [2]

  const int tid    = threadIdx.x;
  const int wg     = tid >> 7;
  const int tid128 = tid & 127;
  const int c      = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mc);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      barInit(aFull + s, 1);
      barInit(aEmpty + s, 2);
      barInit(bBar + s, 1);
      barInit(rawFull + s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  // Double-buffered 24 KB sC[0..1] B prologue with 128B-swizzled [128, 64, 1] TMA loads + preload A[0, 0] & A[0, 1]!
  {
    const uint32_t sC_u   = su(sC);
    const uint32_t sB_u   = su(sB);
    const uint32_t sRaw_u = su(sRaw);
    if (tid == 0) {
      barExpect(bBar + 0, 3u * 8192u);
      tma3Load(sC_u + 0u,     &p.mb, bBar + 0, 0,   0, c);
      tma3Load(sC_u + 8192u,  &p.mb, bBar + 0, 128, 0, c);
      tma3Load(sC_u + 16384u, &p.mb, bBar + 0, 256, 0, c);
    }
#pragma unroll
    for (int st = 0; st < 6; ++st) {
      const int cur = st & 1;
      const uint32_t ph = (st >> 1) & 1;
      barWait(bBar + cur, ph);
      if (tid == 0) {
        if (st + 1 < 6) {
          const int nxt = (st + 1) & 1;
          const uint32_t dst_c = sC_u + static_cast<uint32_t>(nxt * 24576);
          barExpect(bBar + nxt, 3u * 8192u);
          tma3Load(dst_c + 0u,     &p.mb, bBar + nxt, 0,   (st + 1) * 64, c);
          tma3Load(dst_c + 8192u,  &p.mb, bBar + nxt, 128, (st + 1) * 64, c);
          tma3Load(dst_c + 16384u, &p.mb, bBar + nxt, 256, (st + 1) * 64, c);
        }
        // Preload A[rb=0, kt=0] during st==4 and A[rb=0, kt=1] during st==5!
        if (st == 4) {
          barExpect(rawFull + 0, 8192u);
          tma3Load(sRaw_u + 0u,    &p.ma, rawFull + 0, 0, 0,  c);
          tma3Load(sRaw_u + 4096u, &p.ma, rawFull + 0, 0, 64, c);
        } else if (st == 5) {
          barExpect(rawFull + 1, 8192u);
          tma3Load(sRaw_u + 8192u,  &p.ma, rawFull + 1, 0, 128, c);
          tma3Load(sRaw_u + 12288u, &p.ma, rawFull + 1, 0, 192, c);
        }
      }
      const int kt = st >> 1;
      const int kh = st & 1;
      const uint32_t src_c = sC_u + static_cast<uint32_t>(cur * 24576);
      const int nt0 = wg * 2;
      const int nt1 = wg * 2 + 1;
      const int h0  = (nt0 >= 3) ? 1 : 0;
      const int ns0 = nt0 - h0 * 3;
      const int h1  = (nt1 >= 3) ? 1 : 0;
      const int ns1 = nt1 - h1 * 3;
      transpose64x64_swz128_to_swz128(src_c + static_cast<uint32_t>(wg * 8192), 0,
                                      sB_u + static_cast<uint32_t>((h0 * 3 + kt) * 24576 + ns0 * 8192), kh, tid128);
      transpose64x64_swz128_to_swz128(src_c + static_cast<uint32_t>(wg * 8192), 1,
                                      sB_u + static_cast<uint32_t>((h1 * 3 + kt) * 24576 + ns1 * 8192), kh, tid128);
      __syncthreads();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  }

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory");
    const bool lead = (tid128 == 0);
    const uint32_t sA_u   = su(sA);
    const uint32_t sRaw_u = su(sRaw);

    for (int seq = 0; seq < 18; ++seq) {
      const int slot = seq & 1;
      const uint32_t ph = (seq >> 1) & 1;
      barWait(rawFull + slot, ph);
      if (seq >= 2) barWait(aEmpty + slot, ((seq - 2) >> 1) & 1);
      const uint32_t src = sRaw_u + static_cast<uint32_t>(slot * 8192);
      const uint32_t dst = sA_u   + static_cast<uint32_t>(slot * 8192);
      transpose64x64_to_swz128(src + 0u,    dst, 0, tid128);
      transpose64x64_to_swz128(src + 4096u, dst, 1, tid128);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync 3, 128;\n" ::: "memory");
      if (lead) {
        barArrive(aFull + slot);
        if (seq + 2 < 18) {
          const int nxt = seq + 2;
          const int nrb = nxt / 3;
          const int nkt = nxt - nrb * 3;
          barExpect(rawFull + slot, 8192u);
          tma3Load(src + 0u,    &p.ma, rawFull + slot, nrb * 64, nkt * 128 + 0,  c);
          tma3Load(src + 4096u, &p.ma, rawFull + slot, nrb * 64, nkt * 128 + 64, c);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 208;\n" ::: "memory");
  const int wiw  = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int q    = lane & 3;
  const bool wgLead = (wiw == 0 && lane == 0);
  const float alpha = (*p.scale_a) * (*p.scale_b);
  const uint32_t sA_u = su(sA);
  const uint32_t sB_h = su(sB) + static_cast<uint32_t>(wg * 3 * 24576);
  const uint32_t myC_u = su(sC + wg * (3 * 8192));
  const int rr  = 16 * wiw + g;
  const int sw0 = rr & 7;
  const int sw8 = (rr + 8) & 7;

  int seq = 0;
  for (int rb = 0; rb < 6; ++rb) {
    float acc[96];
#pragma unroll
    for (int kt = 0; kt < 3; ++kt, ++seq) {
      const int slot = seq & 1;
      const uint32_t ph = (seq >> 1) & 1;
      barWait(aFull + slot, ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = sA_u + static_cast<uint32_t>(slot * 8192);
      const uint32_t b0 = sB_h + static_cast<uint32_t>(kt * 24576);
      if (kt == 0) {
        mma192<0>(acc, desc128(a0), desc128(b0));
      } else {
        mma192<1>(acc, desc128(a0), desc128(b0));
      }
      mma192<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
      mma192<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
      mma192<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wgLead) barArrive(aEmpty + ((seq - 1) & 1));
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (wgLead) barArrive(aEmpty + ((seq - 1) & 1));

    if (rb > 0) {
      if (wgLead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");

#pragma unroll
    for (int t = 0; t < 3; ++t) {
      const uint32_t tile_base = myC_u + static_cast<uint32_t>(t * 8192);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int idx = t * 8 + j;
        const uint32_t v0 = packBF16(alpha * acc[4 * idx + 0], alpha * acc[4 * idx + 1]);
        const uint32_t v1 = packBF16(alpha * acc[4 * idx + 2], alpha * acc[4 * idx + 3]);
        const uint32_t off0 = tile_base + static_cast<uint32_t>(rr * 128 + ((j ^ sw0) << 4) + 4 * q);
        const uint32_t off1 = tile_base + static_cast<uint32_t>((rr + 8) * 128 + ((j ^ sw8) << 4) + 4 * q);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(off0), "r"(v0) : "memory");
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(off1), "r"(v1) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");

    if (wgLead) {
      const int n0 = wg * 192;
      const int m0 = rb * 64;
      tma3Store(myC_u + 0u,     &p.mc, n0 + 0,   m0, c);
      tma3Store(myC_u + 8192u,  &p.mc, n0 + 64,  m0, c);
      tma3Store(myC_u + 16384u, &p.mc, n0 + 128, m0, c);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (wgLead) {
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
#endif
}

// ======================================================================================
// Kernel 2A: L = 768 NT & NN V6 (BM=192, BN=192, K_tile=128, 128B swizzle, 512 thr, Zero-sC STG.128!)
//   - 4 N-strips/channel (512 items) -> 33% LESS A L2 traffic than 6-strip BN=128!
//   - 3 consumer WGs x m64n192k32 x 4 per K=128 step (1,152 cycles/kt TC work!)
//   - Zero sC SMEM -> direct 128-bit coalesced BF16 STG.128 epilogue (0 item-boundary stall!)
//   - NN: dedicated 24 KB sBRaw holds full 128x192 B tile, balanced 2 tiles/WG transpose!
// ======================================================================================
constexpr int L768NT_B    = 6 * 192 * 128;            // 147,456 B (144 KB)
constexpr int L768NT_A    = 3 * 192 * 128;            // 73,728 B  (72 KB, 3 stages)
constexpr int L768NT_SMEM = L768NT_B + L768NT_A + 1024;  // 222,208 B
static_assert(L768NT_SMEM <= 232448, "L768NT SMEM exceeds 227 KB");

constexpr int L768NN_B    = 6 * 128 * 128;            // 98,304 B  (96 KB)
constexpr int L768NN_A    = 3 * 192 * 128;            // 73,728 B  (72 KB, 3 stages)
constexpr int L768NN_BRAW = 3 * 128 * 128;            // 49,152 B  (48 KB, 3 stages of 16 KB raw B!)
constexpr int L768NN_SMEM = L768NN_B + L768NN_A + L768NN_BRAW + 1024;  // 222,208 B
static_assert(L768NN_SMEM <= 232448, "L768NN SMEM exceeds 227 KB");

template <bool TRANS_B>
__device__ void tc8_l768_k128_impl(const Tc8BidirParams& p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  const int tid    = threadIdx.x;
  const int wg     = tid >> 7;
  const int tid128 = tid & 127;
  const int bid    = static_cast<int>(blockIdx.x);
  const int gridN  = static_cast<int>(gridDim.x);
  const int nItems = (p.items - bid + gridN - 1) / gridN;

  if constexpr (!TRANS_B) {
    uint8_t* sB = smem;
    uint8_t* sA = sB + L768NT_B;
    uint64_t* bars   = reinterpret_cast<uint64_t*>(sA + L768NT_A);
    uint64_t* aFull  = bars;        // [3]
    uint64_t* aEmpty = bars + 3;    // [3]

    if (tid == 0) {
      pfTmaps(&p.ma, &p.mb);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        barInit(aFull + s, 1);
        barInit(aEmpty + s, 3);
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (wg == 3) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
      if (tid128 == 0) {
        const uint32_t sA_u = su(sA);
        const uint32_t sB_u = su(sB);
        int slot = 0;
        uint32_t eph = 0;
        int filled = 0;
        for (int it = 0; it < nItems; ++it) {
          const int item = bid + it * gridN;
          const int c    = item >> 2;
          const int n0   = (item & 3) * 192;
          for (int rb = 0; rb < 4; ++rb) {
#pragma unroll 1
            for (int kt = 0; kt < 6; ++kt) {
              if (filled) barWait(aEmpty + slot, eph);
              barExpect(aFull + slot, 24576u + (rb == 0 ? 24576u : 0u));
              tma3Load(sA_u + static_cast<uint32_t>(slot * 24576), &p.ma, aFull + slot, kt * 128, rb * 192, c);
              if (rb == 0) {
                tma3Load(sB_u + static_cast<uint32_t>(kt * 24576), &p.mb, aFull + slot, kt * 128, n0, c);
              }
              if (++slot == 3) { slot = 0; if (filled) eph ^= 1u; filled = 1; }
            }
          }
        }
      }
      return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
    const int wiw  = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const bool wgLead = (wiw == 0 && lane == 0);
    const float alpha = (*p.scale_a) * (*p.scale_b);
    const uint32_t sA_wg = su(sA) + static_cast<uint32_t>(wg * 8192);
    const uint32_t sB_u  = su(sB);

    int slot = 0;
    uint32_t ph = 0;
    for (int it = 0; it < nItems; ++it) {
      const int item = bid + it * gridN;
      const int c    = item >> 2;
      const int n0   = (item & 3) * 192;
      __nv_bfloat16* cBase = p.out + static_cast<size_t>(c) * (768 * 768) + n0;

      for (int rb = 0; rb < 4; ++rb) {
        float acc[96];
        int prev_slot = 0;
#pragma unroll
        for (int kt = 0; kt < 6; ++kt) {
          barWait(aFull + slot, ph);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          const uint32_t a0 = sA_wg + static_cast<uint32_t>(slot * 24576);
          const uint32_t b0 = sB_u + static_cast<uint32_t>(kt * 24576);
          if (kt == 0) {
            mma192<0>(acc, desc128(a0), desc128(b0));
          } else {
            mma192<1>(acc, desc128(a0), desc128(b0));
          }
          mma192<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
          mma192<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
          mma192<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          if (kt >= 1) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (wgLead) barArrive(aEmpty + prev_slot);
          }
          prev_slot = slot;
          if (++slot == 3) { slot = 0; ph ^= 1u; }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        if (wgLead) barArrive(aEmpty + prev_slot);

        const int r0 = rb * 192 + wg * 64 + wiw * 16 + g;
        epilogue_stg128<6>(acc, alpha, cBase, r0, r0 + 8, 768, tig);
      }
    }
    return;
  }

  // NN (TRANS_B == true) V8: BM=192, BN=128, K=128, 3 stages sA, Hybrid TMA sC (rb=0..2) + STG.128 (rb=3)!
  // sC is released at rb==3, kt==0 (5 K-tiles early!) so producer preloads next item's rb==0 B with ZERO stall!
  uint8_t* sB = smem;
  uint8_t* sA = sB + L768NN_B;
  uint8_t* sC = sA + L768NN_A;
  uint64_t* bars   = reinterpret_cast<uint64_t*>(sC + L768NN_BRAW);
  uint64_t* aFull  = bars;        // [3]
  uint64_t* aEmpty = bars + 3;    // [3]
  uint64_t* bBar   = bars + 6;    // [1]

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mc);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      barInit(aFull + s, 1);
      barInit(aEmpty + s, 3);
    }
    barInit(bBar, 3);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid128 == 0) {
      const uint32_t sA_u = su(sA);
      const uint32_t sC_u = su(sC);
      int slot = 0;
      uint32_t eph = 0;
      int filled = 0;
      for (int it = 0; it < nItems; ++it) {
        const int item = bid + it * gridN;
        const int c    = item / 6;
        const int n0   = (item - c * 6) * 128;
        if (it > 0) barWait(bBar, (it - 1) & 1);
        for (int rb = 0; rb < 4; ++rb) {
#pragma unroll 1
          for (int kt = 0; kt < 6; ++kt) {
            if (filled) barWait(aEmpty + slot, eph);
            barExpect(aFull + slot, 24576u + (rb == 0 ? 16384u : 0u));
            tma3Load(sA_u + static_cast<uint32_t>(slot * 24576), &p.ma, aFull + slot, kt * 128, rb * 192, c);
            if (rb == 0) {
              const uint32_t bc_dst = sC_u + static_cast<uint32_t>(slot * 16384);
              tma3Load(bc_dst + 0u,    &p.mb, aFull + slot, n0, (kt * 2 + 0) * 64, c);
              tma3Load(bc_dst + 8192u, &p.mb, aFull + slot, n0, (kt * 2 + 1) * 64, c);
            }
            if (++slot == 3) { slot = 0; if (filled) eph ^= 1u; filled = 1; }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const int wiw  = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int tig  = lane & 3;
  const bool wgLead = (wiw == 0 && lane == 0);
  const float alpha = (*p.scale_a) * (*p.scale_b);
  const uint32_t sA_wg = su(sA) + static_cast<uint32_t>(wg * 8192);
  const uint32_t sB_u  = su(sB);
  const uint32_t sC_u  = su(sC);
  const uint32_t myC_u = sC_u + static_cast<uint32_t>(wg * 16384);
  const int rr  = 16 * wiw + g;
  const int sw0 = rr & 7;
  const int sw8 = (rr + 8) & 7;

  int slot = 0;
  uint32_t ph = 0;
  for (int it = 0; it < nItems; ++it) {
    const int item = bid + it * gridN;
    const int c    = item / 6;
    const int n0   = (item - c * 6) * 128;
    __nv_bfloat16* cBase = p.out + static_cast<size_t>(c) * (768 * 768) + n0;

    for (int rb = 0; rb < 4; ++rb) {
      float acc[64];
      int prev_slot = 0;
#pragma unroll
      for (int kt = 0; kt < 6; ++kt) {
        barWait(aFull + slot, ph);
        if (rb == 0) {
          const uint32_t bc_src = sC_u + static_cast<uint32_t>(slot * 16384);
          const uint32_t b_dst  = sB_u + static_cast<uint32_t>(kt * 16384);
          if (wg == 0) {
            transpose64x64_swz128_to_swz128(bc_src + 0u,    0, b_dst + 0u,    0, tid128);
            transpose64x64_swz128_to_swz128(bc_src + 0u,    1, b_dst + 8192u, 0, tid128);
          } else if (wg == 1) {
            transpose64x64_swz128_to_swz128(bc_src + 8192u, 0, b_dst + 0u,    1, tid128);
          } else {
            transpose64x64_swz128_to_swz128(bc_src + 8192u, 1, b_dst + 8192u, 1, tid128);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync 4, 384;\n" ::: "memory");
        }
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA_wg + static_cast<uint32_t>(slot * 24576);
        const uint32_t b0 = sB_u + static_cast<uint32_t>(kt * 16384);
        if (kt == 0) {
          mma128<0>(acc, desc128(a0), desc128(b0));
        } else {
          mma128<1>(acc, desc128(a0), desc128(b0));
        }
        mma128<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
        mma128<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
        mma128<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (rb == 3 && kt == 0 && wgLead) {
          // Release sC for next item's rb==0 B loads 5 K-tiles early!
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barArrive(bBar);
        }
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (wgLead) barArrive(aEmpty + prev_slot);
        }
        prev_slot = slot;
        if (++slot == 3) { slot = 0; ph ^= 1u; }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (wgLead) barArrive(aEmpty + prev_slot);

      if (rb < 3) {
        if (rb > 0) {
          if (wgLead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint32_t tile_base = myC_u + static_cast<uint32_t>(t * 8192);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int idx = t * 8 + j;
            const uint32_t v0 = packBF16(alpha * acc[4 * idx + 0], alpha * acc[4 * idx + 1]);
            const uint32_t v1 = packBF16(alpha * acc[4 * idx + 2], alpha * acc[4 * idx + 3]);
            const uint32_t off0 = tile_base + static_cast<uint32_t>(rr * 128 + ((j ^ sw0) << 4) + 4 * tig);
            const uint32_t off1 = tile_base + static_cast<uint32_t>((rr + 8) * 128 + ((j ^ sw8) << 4) + 4 * tig);
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(off0), "r"(v0) : "memory");
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(off1), "r"(v1) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
        if (wgLead) {
          const int m0 = rb * 192 + wg * 64;
          tma3Store(myC_u + 0u,    &p.mc, n0 + 0,  m0, c);
          tma3Store(myC_u + 8192u, &p.mc, n0 + 64, m0, c);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else {
        const int r0 = rb * 192 + wg * 64 + wiw * 16 + g;
        epilogue_stg128<4>(acc, alpha, cBase, r0, r0 + 8, 768, tig);
      }
    }
  }
  if (wgLead) {
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
#endif
}

// ======================================================================================
// Kernel 2B: L = 768 TN V9 (BM=192, BN=128, K_tile=128, 128B swizzle, 512 thr, 0-spill Zero-sC!)
//   - 3 consumer WGs x m64n128k32 x 4 per K=128 step (0B stack / 0B spill, 0 C7519!)
//   - FULL K=128 2-stage sRaw (48 KB) + 2-stage sBRaw (32 KB) + 2-stage sA (48 KB) + sB (96 KB)!
//   - tm_a = [64, 128, 1] (3 loads/kt), tm_b = [128, 64, 1] (2 loads/kt) -> 0 serialization!
//   - Overlaps rb+1's kt=0 transpose with rb's kt=5 WGMMA!
//   - Direct st.global.cs.v4.u32 BF16 epilogue -> ZERO 2-pass stall, ZERO L2 pollution!
// ======================================================================================
constexpr int L768TN_B    = 6 * 128 * 128;            // 98,304 B (96 KB, 128B swizzle)
constexpr int L768TN_A    = 2 * 192 * 128;            // 49,152 B (48 KB, 2 stages x 3 WGs x 8 KB)
constexpr int L768TN_RAW  = 2 * 192 * 128;            // 49,152 B (48 KB, 2 stages x 3 WGs x 8 KB raw A)
constexpr int L768TN_BRAW = 2 * 128 * 128;            // 32,768 B (32 KB, 2 stages x 16 KB raw B)
constexpr int L768TN_SMEM = L768TN_B + L768TN_A + L768TN_RAW + L768TN_BRAW + 1024;  // 230,400 B
static_assert(L768TN_SMEM <= 232448, "L768TN SMEM exceeds 227 KB");

__device__ void tc8_l768_tn_impl(const Tc8BidirParams& p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem  = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB    = smem;
  uint8_t* sA    = sB + L768TN_B;
  uint8_t* sRaw  = sA + L768TN_A;
  uint8_t* sBRaw = sRaw + L768TN_RAW;
  uint64_t* bars     = reinterpret_cast<uint64_t*>(sBRaw + L768TN_BRAW);
  uint64_t* rawFull  = bars;        // [2]
  uint64_t* rawEmpty = bars + 2;    // [2]

  const int tid    = threadIdx.x;
  const int wg     = tid >> 7;
  const int tid128 = tid & 127;
  const int bid    = static_cast<int>(blockIdx.x);
  const int gridN  = static_cast<int>(gridDim.x);
  const int nItems = (p.items - bid + gridN - 1) / gridN;

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      barInit(rawFull + s, 1);
      barInit(rawEmpty + s, 3);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid128 == 0) {
      const uint32_t sRaw_u  = su(sRaw);
      const uint32_t sBRaw_u = su(sBRaw);
      int seq = 0;
      for (int it = 0; it < nItems; ++it) {
        const int item = bid + it * gridN;
        const int c    = item / 6;
        const int n0   = (item - c * 6) * 128;
        for (int rb = 0; rb < 4; ++rb) {
          const int m_base = rb * 192;
#pragma unroll 1
          for (int kt = 0; kt < 6; ++kt, ++seq) {
            const int rslot = seq & 1;
            if (seq >= 2) barWait(rawEmpty + rslot, ((seq - 2) >> 1) & 1);
            const uint32_t dst_raw = sRaw_u + static_cast<uint32_t>(rslot * 24576);
            barExpect(rawFull + rslot, 24576u + (rb == 0 ? 16384u : 0u));
            tma3Load(dst_raw + 0u,     &p.ma, rawFull + rslot, m_base + 0,   kt * 128, c);
            tma3Load(dst_raw + 8192u,  &p.ma, rawFull + rslot, m_base + 64,  kt * 128, c);
            tma3Load(dst_raw + 16384u, &p.ma, rawFull + rslot, m_base + 128, kt * 128, c);
            if (rb == 0) {
              const uint32_t dst_b = sBRaw_u + static_cast<uint32_t>(rslot * 16384);
              tma3Load(dst_b + 0u,    &p.mb, rawFull + rslot, n0, (kt * 2 + 0) * 64, c);
              tma3Load(dst_b + 8192u, &p.mb, rawFull + rslot, n0, (kt * 2 + 1) * 64, c);
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const int wiw  = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int tig  = lane & 3;
  const bool wgLead = (wiw == 0 && lane == 0);
  const float alpha = (*p.scale_a) * (*p.scale_b);
  const uint32_t sRaw_wg = su(sRaw) + static_cast<uint32_t>(wg * 8192);
  const uint32_t sA_wg   = su(sA) + static_cast<uint32_t>(wg * 8192);
  const uint32_t sB_u    = su(sB);
  const uint32_t sBRaw_u = su(sBRaw);

  int seq = 0;

  auto prep_kt = [&](int it, int rb, int kt, bool wait_prev_mma) {
    const int rslot = seq & 1;
    const uint32_t rph = (seq >> 1) & 1;
    barWait(rawFull + rslot, rph);
    if (wait_prev_mma) {
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    }
    const uint32_t src_a = sRaw_wg + static_cast<uint32_t>(rslot * 24576);
    const uint32_t dst_a = sA_wg   + static_cast<uint32_t>((kt & 1) * 24576);
    if (rb == 0) {
      if (it > 0 && kt == 0) {
        asm volatile("barrier.cta.sync 4, 384;\n" ::: "memory");
      }
      const uint32_t bc_src = sBRaw_u + static_cast<uint32_t>(rslot * 16384);
      const uint32_t b_dst  = sB_u + static_cast<uint32_t>(kt * 16384);
      if (wg == 0) {
        transpose64x64_swz128_to_swz128(bc_src + 0u,    0, b_dst + 0u,    0, tid128);
        transpose64x64_swz128_to_swz128(bc_src + 0u,    1, b_dst + 8192u, 0, tid128);
      } else if (wg == 1) {
        transpose64x64_swz128_to_swz128(bc_src + 8192u, 0, b_dst + 0u,    1, tid128);
      } else {
        transpose64x64_swz128_to_swz128(bc_src + 8192u, 1, b_dst + 8192u, 1, tid128);
      }
    }
    transpose64x64_to_swz128(src_a + 0u,    dst_a, 0, tid128);
    transpose64x64_to_swz128(src_a + 4096u, dst_a, 1, tid128);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (rb == 0) {
      asm volatile("barrier.cta.sync 4, 384;\n" ::: "memory");
    } else {
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    }
    if (wgLead) barArrive(rawEmpty + rslot);
    ++seq;
  };

  for (int it = 0; it < nItems; ++it) {
    const int item = bid + it * gridN;
    const int c    = item / 6;
    const int n0   = (item - c * 6) * 128;
    __nv_bfloat16* cBase = p.out + static_cast<size_t>(c) * (768 * 768) + n0;

    for (int rb = 0; rb < 4; ++rb) {
      float acc[64];
      prep_kt(it, rb, 0, false);
#pragma unroll
      for (int kt = 0; kt < 6; ++kt) {
        const uint32_t a0 = sA_wg + static_cast<uint32_t>((kt & 1) * 24576);
        const uint32_t b0 = sB_u + static_cast<uint32_t>(kt * 16384);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if (kt == 0) {
          mma128<0>(acc, desc128(a0), desc128(b0));
        } else {
          mma128<1>(acc, desc128(a0), desc128(b0));
        }
        mma128<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
        mma128<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
        mma128<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt + 1 < 6) {
          prep_kt(it, rb, kt + 1, kt >= 1);
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      const int r0 = rb * 192 + wg * 64 + wiw * 16 + g;
      epilogue_stg128<4>(acc, alpha, cBase, r0, r0 + 8, 768, tig);
    }
  }
#endif
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(384, 1) tc8_l384_nt(const __grid_constant__ Tc8BidirParams p) { tc8_l384_k128_impl<false>(p); }
__global__ void __launch_bounds__(384, 1) tc8_l384_nn(const __grid_constant__ Tc8BidirParams p) { tc8_l384_k128_impl<true>(p); }
__global__ void __launch_bounds__(384, 1) tc8_l384_tn(const __grid_constant__ Tc8BidirParams p) { tc8_l384_tn_impl(p); }

__global__ void __launch_bounds__(512, 1) tc8_l768_nt(const __grid_constant__ Tc8BidirParams p) { tc8_l768_k128_impl<false>(p); }
__global__ void __launch_bounds__(512, 1) tc8_l768_nn(const __grid_constant__ Tc8BidirParams p) { tc8_l768_k128_impl<true>(p); }
__global__ void __launch_bounds__(512, 1) tc8_l768_tn(const __grid_constant__ Tc8BidirParams p) { tc8_l768_tn_impl(p); }

}  // extern "C"
