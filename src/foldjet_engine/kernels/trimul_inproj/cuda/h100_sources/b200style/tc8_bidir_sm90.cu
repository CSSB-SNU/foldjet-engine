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

#pragma unroll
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
  const float* scale_a;
  const float* scale_b;
  int items;
};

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
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      barInit(bFull + k, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if constexpr (TRANS_B) {
    const uint32_t sC_u = su(sC);
    const uint32_t sB_u = su(sB);
#pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
      if (tid == 0) {
        barExpect(bFull + kt, 12u * 4096u);
#pragma unroll
        for (int idx = 0; idx < 12; ++idx) {
          const int kh = idx / 6;
          const int nt = idx - kh * 6;
          tma3Load(sC_u + static_cast<uint32_t>(idx * 4096), &p.mb, bFull + kt, nt * 64, kt * 128 + kh * 64, c);
        }
      }
      barWait(bFull + kt, 0);
#pragma unroll
      for (int rep = 0; rep < 4; ++rep) {
        const int idx = wg * 4 + rep;
        const int kh  = idx / 6;
        const int nt  = idx - kh * 6;
        const int h   = (nt >= 3) ? 1 : 0;
        const int ns  = nt - h * 3;
        const uint32_t in_u  = sC_u + static_cast<uint32_t>(idx * 4096);
        const uint32_t out_u = sB_u + static_cast<uint32_t>((h * 3 + kt) * 24576 + ns * 8192);
        transpose64x64_to_swz128(in_u, out_u, kh, tid128);
      }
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
// Kernel 1B: L = 384 TN (K_tile = 64, 64B swizzle, all-384-thread B prologue + branchless A transpose)
// ======================================================================================
constexpr int L384TN_B   = 2 * 6 * 192 * 64;          // 147,456 B
constexpr int L384TN_A   = 4 * 4096;                  // 16,384 B
constexpr int L384TN_RAW = 2 * 4096;                  // 8,192 B
constexpr int L384TN_C   = 2 * (3 * 64 * 64 * 2);     // 49,152 B
constexpr int L384TN_SMEM = L384TN_B + L384TN_A + L384TN_RAW + L384TN_C + 1024;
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
  uint64_t* aFull   = bars;        // [4]
  uint64_t* aEmpty  = bars + 4;    // [4]
  uint64_t* bBar    = bars + 8;    // [3]
  uint64_t* rawFull = bars + 11;   // [2]

  const int tid    = threadIdx.x;
  const int wg     = tid >> 7;
  const int tid128 = tid & 127;
  const int c      = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mc);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      barInit(aFull + s, 1);
      barInit(aEmpty + s, 2);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) barInit(bBar + k, 1);
    barInit(rawFull + 0, 1);
    barInit(rawFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  {
    const uint32_t sC_u = su(sC);
    const uint32_t sB_u = su(sB);
#pragma unroll
    for (int chk = 0; chk < 3; ++chk) {
      if (tid == 0) {
        barExpect(bBar + chk, 12u * 4096u);
#pragma unroll
        for (int idx = 0; idx < 12; ++idx) {
          const int kt = chk * 2 + (idx / 6);
          const int nt = idx % 6;
          tma3Load(sC_u + static_cast<uint32_t>(idx * 4096), &p.mb, bBar + chk, nt * 64, kt * 64, c);
        }
      }
      barWait(bBar + chk, 0);
#pragma unroll
      for (int rep = 0; rep < 4; ++rep) {
        const int idx = wg * 4 + rep;
        const int kt  = chk * 2 + (idx / 6);
        const int nt  = idx % 6;
        const int h   = (nt >= 3) ? 1 : 0;
        const int ns  = nt - h * 3;
        const uint32_t in_u  = sC_u + static_cast<uint32_t>(idx * 4096);
        const uint32_t out_u = sB_u + static_cast<uint32_t>(((h * 6 + kt) * 3 + ns) * 4096);
        transpose64x64_swz64(in_u, out_u, tid128);
      }
      __syncthreads();
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  }

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
    const bool lead = (tid128 == 0);
    const uint32_t sA_u   = su(sA);
    const uint32_t sRaw_u = su(sRaw);

    if (lead) {
      barExpect(rawFull + 0, 4096u);
      tma3Load(sRaw_u, &p.ma, rawFull + 0, 0, 0, c);
    }
    for (int seq = 0; seq < 36; ++seq) {
      const int slot = seq & 3;
      const int rcur = seq & 1;
      const uint32_t rph = (seq >> 1) & 1;
      if (seq + 1 < 36) {
        const int nxt = seq + 1;
        const int nrb = nxt / 6;
        const int nkt = nxt - nrb * 6;
        const int rnxt = nxt & 1;
        if (lead) {
          barExpect(rawFull + rnxt, 4096u);
          tma3Load(sRaw_u + static_cast<uint32_t>(rnxt * 4096), &p.ma, rawFull + rnxt, nrb * 64, nkt * 64, c);
        }
      }
      barWait(rawFull + rcur, rph);
      if (seq >= 4) barWait(aEmpty + slot, ((seq - 4) >> 2) & 1);
      transpose64x64_swz64(sRaw_u + static_cast<uint32_t>(rcur * 4096), sA_u + static_cast<uint32_t>(slot * 4096), tid128);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync 3, 128;\n" ::: "memory");
      if (lead) barArrive(aFull + slot);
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
  const uint32_t sB_h = su(sB) + static_cast<uint32_t>(wg * 6 * 12288);
  const uint32_t myC_u = su(sC + wg * (3 * 8192));
  const int rr  = 16 * wiw + g;
  const int sw0 = rr & 7;
  const int sw8 = (rr + 8) & 7;

  int seq = 0;
  for (int rb = 0; rb < 6; ++rb) {
    float acc[96];
#pragma unroll
    for (int kt = 0; kt < 6; ++kt, ++seq) {
      const int slot = seq & 3;
      const uint32_t ph = (seq >> 2) & 1;
      barWait(aFull + slot, ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = sA_u + static_cast<uint32_t>(slot * 4096);
      const uint32_t b0 = sB_h + static_cast<uint32_t>(kt * 12288);
      if (kt == 0) {
        mma192<0>(acc, desc64(a0), desc64(b0));
      } else {
        mma192<1>(acc, desc64(a0), desc64(b0));
      }
      mma192<1>(acc, desc64(a0 + 32), desc64(b0 + 32));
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
// Kernel 2A: L = 768 NT & NN (BM=192, BN=128, K_tile=128, 128B swizzle, 512 threads)
//   - NN uses [128, 64, 1] 128B-swizzled TMA loads for B (6 loads per 48 KB chunk = 128B coalesced!)
// ======================================================================================
constexpr int L768K128_B = 6 * 128 * 128;             // 98,304 B
constexpr int L768K128_A = 3 * 192 * 128;             // 73,728 B
constexpr int L768K128_C = 3 * (2 * 64 * 64 * 2);     // 49,152 B
constexpr int L768K128_SMEM = L768K128_B + L768K128_A + L768K128_C + 1024;
static_assert(L768K128_SMEM <= 232448, "L768K128 SMEM exceeds 227 KB");

template <bool TRANS_B>
__device__ void tc8_l768_k128_impl(const Tc8BidirParams& p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB   = smem;
  uint8_t* sA   = sB + L768K128_B;
  uint8_t* sC   = sA + L768K128_A;
  uint64_t* bars   = reinterpret_cast<uint64_t*>(sC + L768K128_C);
  uint64_t* aFull  = bars;        // [3]
  uint64_t* aEmpty = bars + 3;    // [3]
  uint64_t* bBar   = bars + 6;    // [2]

  const int tid    = threadIdx.x;
  const int wg     = tid >> 7;
  const int tid128 = tid & 127;
  const int bid    = static_cast<int>(blockIdx.x);
  const int gridN  = static_cast<int>(gridDim.x);
  const int nItems = (p.items - bid + gridN - 1) / gridN;

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mc);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      barInit(aFull + s, 1);
      barInit(aEmpty + s, 3);
    }
    barInit(bBar + 0, TRANS_B ? 3u : 1u);
    barInit(bBar + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if constexpr (!TRANS_B) {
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
          const int c    = item / 6;
          const int n0   = (item - c * 6) * 128;
          for (int rb = 0; rb < 4; ++rb) {
#pragma unroll 1
            for (int kt = 0; kt < 6; ++kt) {
              if (filled) barWait(aEmpty + slot, eph);
              barExpect(aFull + slot, 24576u + (rb == 0 ? 16384u : 0u));
              tma3Load(sA_u + static_cast<uint32_t>(slot * 24576), &p.ma, aFull + slot, kt * 128, rb * 192, c);
              if (rb == 0) {
                tma3Load(sB_u + static_cast<uint32_t>(kt * 16384), &p.mb, aFull + slot, kt * 128, n0, c);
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
    const int q    = lane & 3;
    const bool wgLead = (wiw == 0 && lane == 0);
    const float alpha = (*p.scale_a) * (*p.scale_b);
    const uint32_t sA_wg = su(sA) + static_cast<uint32_t>(wg * 8192);
    const uint32_t sB_u  = su(sB);
    const uint32_t myC_u = su(sC + wg * 16384);
    const int rr  = 16 * wiw + g;
    const int sw0 = rr & 7;
    const int sw8 = (rr + 8) & 7;

    bool stored = false;
    int slot = 0;
    uint32_t ph = 0;
    for (int it = 0; it < nItems; ++it) {
      const int item = bid + it * gridN;
      const int c    = item / 6;
      const int n0   = (item - c * 6) * 128;
      for (int rb = 0; rb < 4; ++rb) {
        float acc[64];
        int prev_slot = 0;
#pragma unroll
        for (int kt = 0; kt < 6; ++kt) {
          barWait(aFull + slot, ph);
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
          if (kt >= 1) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (wgLead) barArrive(aEmpty + prev_slot);
          }
          prev_slot = slot;
          if (++slot == 3) { slot = 0; ph ^= 1u; }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        if (wgLead) barArrive(aEmpty + prev_slot);

        if (stored) {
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
            const uint32_t off0 = tile_base + static_cast<uint32_t>(rr * 128 + ((j ^ sw0) << 4) + 4 * q);
            const uint32_t off1 = tile_base + static_cast<uint32_t>((rr + 8) * 128 + ((j ^ sw8) << 4) + 4 * q);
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
        stored = true;
      }
    }
    if (wgLead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    return;
  }

  // NN (TRANS_B == true): Continuous zero-stall pipeline!
  // During rb == 0, wg=3 loads both A[0, kt] (24 KB -> sA[slot]) and B[n0..n0+128, kt] (16 KB -> sC[slot])
  // onto aFull[slot]. Consumer WGs (384 threads) transpose sC[slot] -> sB[kt] (~25 cycles!) and immediately
  // run mma128! Zero 96 KB stall!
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
        if (it > 0) barWait(bBar + 0, (it - 1) & 1);  // wait for prev item's rb==3 TMA store read of sC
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
  const int q    = lane & 3;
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

    for (int rb = 0; rb < 4; ++rb) {
      float acc[64];
      int prev_slot = 0;
#pragma unroll
      for (int kt = 0; kt < 6; ++kt) {
        barWait(aFull + slot, ph);
        if (rb == 0) {
          // 3 consumer WGs transpose 4 64x64 halves of B[kt] from sC[slot] -> sB[kt] (~25 cycles!)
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
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (wgLead) barArrive(aEmpty + prev_slot);
        }
        prev_slot = slot;
        if (++slot == 3) { slot = 0; ph ^= 1u; }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (wgLead) barArrive(aEmpty + prev_slot);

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
          const uint32_t off0 = tile_base + static_cast<uint32_t>(rr * 128 + ((j ^ sw0) << 4) + 4 * q);
          const uint32_t off1 = tile_base + static_cast<uint32_t>((rr + 8) * 128 + ((j ^ sw8) << 4) + 4 * q);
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
        if (rb == 3) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barArrive(bBar + 0);  // sC is now free for next item's rb == 0 B loads!
        }
      }
    }
  }
  if (wgLead) {
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
#endif
}

// ======================================================================================
// Kernel 2B: L = 768 TN (4 strips/ch: BM=128, BN=192, K_tile=64, 384 thr, Pipelined B + 128B-box A!)
//   - 512 items = 128 channels x 4 N-strips -> 33% LESS A transpose than 6-strip!
//   - ma uses [128, 64, 1] 128B-swizzled TMA loads (1 load per k64 step, full 128B coalescing!)
//   - During rb == 0, B[kt] (12 KB) is pipelined into 2-stage sC (24 KB) alongside A[0, kt] (8 KB)
//     onto rawFull[slot]: ZERO 144 KB synchronous stall!
//   - wg=0,1 transpose their own 4 KB tile of A into sA[wg, 0..1] OVERLAPPED with m64n192k32!
// ======================================================================================
constexpr int L768TN_B   = 12 * 192 * 64;             // 147,456 B (144 KB)
constexpr int L768TN_RAW = 3 * 128 * 64;              // 24,576 B (24 KB, 3 stages of 8 KB)
constexpr int L768TN_A   = 2 * 2 * 4096;              // 16,384 B (16 KB, 2 WGs x 2 stages x 4 KB)
constexpr int L768TN_C   = 2 * (3 * 32 * 64 * 2);     // 24,576 B (24 KB, 2 stages of 12 KB B raw OR 2 WGs x 32x192 BF16)
constexpr int L768TN_SMEM = L768TN_B + L768TN_RAW + L768TN_A + L768TN_C + 1024;  // 214,016 B
static_assert(L768TN_SMEM <= 232448, "L768TN SMEM exceeds 227 KB");

__device__ void tc8_l768_tn_impl(const Tc8BidirParams& p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB   = smem;
  uint8_t* sRaw = sB + L768TN_B;
  uint8_t* sA   = sRaw + L768TN_RAW;
  uint8_t* sC   = sA + L768TN_A;
  uint64_t* bars     = reinterpret_cast<uint64_t*>(sC + L768TN_C);
  uint64_t* rawFull  = bars;        // [3]
  uint64_t* rawEmpty = bars + 3;    // [3]
  uint64_t* bEmpty   = bars + 6;    // [2]
  uint64_t* cFree    = bars + 8;    // [1]

  const int tid    = threadIdx.x;
  const int wg     = tid >> 7;
  const int tid128 = tid & 127;
  const int bid    = static_cast<int>(blockIdx.x);
  const int gridN  = static_cast<int>(gridDim.x);
  const int nItems = (p.items - bid + gridN - 1) / gridN;

  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mc);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      barInit(rawFull + s, 1);
      barInit(rawEmpty + s, 2);
    }
    barInit(bEmpty + 0, 2);
    barInit(bEmpty + 1, 2);
    barInit(cFree, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid128 == 0) {
      const uint32_t sRaw_u = su(sRaw);
      const uint32_t sC_u   = su(sC);
      int slot = 0;
      uint32_t eph = 0;
      int filled = 0;
      uint32_t b_eph0 = 0u, b_eph1 = 0u;

      for (int it = 0; it < nItems; ++it) {
        const int item = bid + it * gridN;
        const int c    = item >> 2;
        const int n0   = (item & 3) * 192;
        if (it > 0) barWait(cFree, (it - 1) & 1);
        for (int rb = 0; rb < 6; ++rb) {
#pragma unroll 1
          for (int kt = 0; kt < 12; ++kt) {
            if (filled) barWait(rawEmpty + slot, eph);
            if (rb == 0) {
              const int bslot = kt & 1;
              if (kt >= 2) {
                if (bslot == 0) { barWait(bEmpty + 0, b_eph0); b_eph0 ^= 1u; }
                else            { barWait(bEmpty + 1, b_eph1); b_eph1 ^= 1u; }
              }
              barExpect(rawFull + slot, 8192u + 12288u);
              tma3Load(sRaw_u + static_cast<uint32_t>(slot * 8192), &p.ma, rawFull + slot, 0, kt * 64, c);
              const uint32_t bc_dst = sC_u + static_cast<uint32_t>(bslot * 12288);
              tma3Load(bc_dst + 0u,    &p.mb, rawFull + slot, n0 + 0,   kt * 64, c);
              tma3Load(bc_dst + 4096u, &p.mb, rawFull + slot, n0 + 64,  kt * 64, c);
              tma3Load(bc_dst + 8192u, &p.mb, rawFull + slot, n0 + 128, kt * 64, c);
            } else {
              barExpect(rawFull + slot, 8192u);
              tma3Load(sRaw_u + static_cast<uint32_t>(slot * 8192), &p.ma, rawFull + slot, rb * 128, kt * 64, c);
            }
            if (++slot == 3) { slot = 0; if (filled) eph ^= 1u; filled = 1; }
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
  const uint32_t sRaw_u = su(sRaw);
  const uint32_t sA_wg0 = su(sA) + static_cast<uint32_t>(wg * 8192);
  const uint32_t sB_u   = su(sB);
  const uint32_t sC_u   = su(sC);
  const uint32_t myC_u  = sC_u + static_cast<uint32_t>(wg * (3 * 4096));
  const int r_loc = 16 * (wiw & 1) + g;
  const int sw0   = r_loc & 7;
  const int sw8   = (r_loc + 8) & 7;

  int slot = 0;
  uint32_t ph = 0;

  for (int it = 0; it < nItems; ++it) {
    const int item = bid + it * gridN;
    const int c    = item >> 2;
    const int n0   = (item & 3) * 192;

    for (int rb = 0; rb < 6; ++rb) {
      float acc[96];

      // Prologue: wait & transpose kt == 0 (and B[0] if rb == 0)
      {
        barWait(rawFull + slot, ph);
        if (rb == 0) {
          const uint32_t bc_src = sC_u;
          const uint32_t b_dst  = sB_u;
          if (wg == 0) {
            transpose64x64_swz64<2>(bc_src + 0u,    b_dst + 0u,    tid128);
            transpose64x64_swz64<2>(bc_src + 4096u, b_dst + 4096u, tid128);
          } else {
            transpose64x64_swz64<2>(bc_src + 8192u, b_dst + 8192u, tid128);
          }
          transpose64x64_swz128_to_swz64(sRaw_u + static_cast<uint32_t>(slot * 8192), wg, sA_wg0, tid128);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync 4, 256;\n" ::: "memory");
          if (wgLead) {
            barArrive(rawEmpty + slot);
            barArrive(bEmpty + 0);
          }
        } else {
          transpose64x64_swz128_to_swz64(sRaw_u + static_cast<uint32_t>(slot * 8192), wg, sA_wg0, tid128);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
          if (wgLead) barArrive(rawEmpty + slot);
        }
        if (++slot == 3) { slot = 0; ph ^= 1u; }
      }

#pragma unroll 1
      for (int kt = 0; kt < 12; ++kt) {
        const uint32_t a0 = sA_wg0 + static_cast<uint32_t>((kt & 1) * 4096);
        const uint32_t b0 = sB_u + static_cast<uint32_t>(kt * 12288);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if (kt == 0) {
          mma192<0>(acc, desc64(a0), desc64(b0));
        } else {
          mma192<1>(acc, desc64(a0), desc64(b0));
        }
        mma192<1>(acc, desc64(a0 + 32), desc64(b0 + 32));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

        if (kt + 1 < 12) {
          const int nkt = kt + 1;
          barWait(rawFull + slot, ph);
          if (kt >= 1) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          }
          const uint32_t dst_a = sA_wg0 + static_cast<uint32_t>((nkt & 1) * 4096);
          if (rb == 0) {
            const int bslot = nkt & 1;
            const uint32_t bc_src = sC_u + static_cast<uint32_t>(bslot * 12288);
            const uint32_t b_dst  = sB_u + static_cast<uint32_t>(nkt * 12288);
            if (wg == 0) {
              transpose64x64_swz64<2>(bc_src + 0u,    b_dst + 0u,    tid128);
              transpose64x64_swz64<2>(bc_src + 4096u, b_dst + 4096u, tid128);
            } else {
              transpose64x64_swz64<2>(bc_src + 8192u, b_dst + 8192u, tid128);
            }
            transpose64x64_swz128_to_swz64(sRaw_u + static_cast<uint32_t>(slot * 8192), wg, dst_a, tid128);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("barrier.cta.sync 4, 256;\n" ::: "memory");
            if (wgLead) {
              barArrive(rawEmpty + slot);
              if (nkt < 10) barArrive(bEmpty + bslot);
            }
          } else {
            transpose64x64_swz128_to_swz64(sRaw_u + static_cast<uint32_t>(slot * 8192), wg, dst_a, tid128);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
            if (wgLead) barArrive(rawEmpty + slot);
          }
          if (++slot == 3) { slot = 0; ph ^= 1u; }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

      // 2-pass 32-row BF16 TMA store
      const int m0 = rb * 128 + wg * 64;
      if (rb > 0) {
        if (wgLead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      if (wiw < 2) {
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          const uint32_t tile_base = myC_u + static_cast<uint32_t>(t * 4096);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int idx = t * 8 + j;
            const uint32_t v0 = packBF16(alpha * acc[4 * idx + 0], alpha * acc[4 * idx + 1]);
            const uint32_t v1 = packBF16(alpha * acc[4 * idx + 2], alpha * acc[4 * idx + 3]);
            const uint32_t off0 = tile_base + static_cast<uint32_t>(r_loc * 128 + ((j ^ sw0) << 4) + 4 * q);
            const uint32_t off1 = tile_base + static_cast<uint32_t>((r_loc + 8) * 128 + ((j ^ sw8) << 4) + 4 * q);
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(off0), "r"(v0) : "memory");
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(off1), "r"(v1) : "memory");
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      if (wgLead) {
        tma3Store(myC_u + 0u,    &p.mc, n0 + 0,   m0 + 0, c);
        tma3Store(myC_u + 4096u, &p.mc, n0 + 64,  m0 + 0, c);
        tma3Store(myC_u + 8192u, &p.mc, n0 + 128, m0 + 0, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      if (wiw >= 2) {
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          const uint32_t tile_base = myC_u + static_cast<uint32_t>(t * 4096);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int idx = t * 8 + j;
            const uint32_t v0 = packBF16(alpha * acc[4 * idx + 0], alpha * acc[4 * idx + 1]);
            const uint32_t v1 = packBF16(alpha * acc[4 * idx + 2], alpha * acc[4 * idx + 3]);
            const uint32_t off0 = tile_base + static_cast<uint32_t>(r_loc * 128 + ((j ^ sw0) << 4) + 4 * q);
            const uint32_t off1 = tile_base + static_cast<uint32_t>((r_loc + 8) * 128 + ((j ^ sw8) << 4) + 4 * q);
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(off0), "r"(v0) : "memory");
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(off1), "r"(v1) : "memory");
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      if (wgLead) {
        tma3Store(myC_u + 0u,    &p.mc, n0 + 0,   m0 + 32, c);
        tma3Store(myC_u + 4096u, &p.mc, n0 + 64,  m0 + 32, c);
        tma3Store(myC_u + 8192u, &p.mc, n0 + 128, m0 + 32, c);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (rb == 5) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barArrive(cFree);
        }
      }
    }
  }
  if (wgLead) {
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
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
__global__ void __launch_bounds__(384, 1) tc8_l768_tn(const __grid_constant__ Tc8BidirParams p) { tc8_l768_tn_impl(p); }

}  // extern "C"
