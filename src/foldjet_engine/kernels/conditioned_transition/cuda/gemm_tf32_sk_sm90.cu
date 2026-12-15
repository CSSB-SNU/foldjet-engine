// gemm_tf32_sk_sm90.cu -- C[M, N] = A[M, K] B[N, K]^T (+ bias) on the TF32 tensor cores, native 64-row tiles of 64 x NT columns, NT = 64 / 96 / 128 / 192 / 256, persistent grid, the two consumer warpgroups splitting K.
// Written for the token DiT's projections at M = samples x L (every multiple of 64): the host picks the tile width whose tile count leaves the smallest wave
// remainder on the SM count (45 row tiles x 8 tiles of 96 columns = 2.73 waves where 64 x 128 tiles make 2.05, i.e. three waves). Two consumer warpgroups share the tile's A
// rows and split its columns (each wgmma m64 x NT/2); one producer thread feeds a TMA ring of A / B stages. The epilogue stores the accumulators straight to global memory
// (32-byte sectors per row group), so NT need not be a multiple of 32. RA = 1: the consumers round the stage's A tile to TF32 (to nearest, ties away: cuBLAS's rounding) in
// shared memory before the products, for A operands no producer has rounded; B is a TF32-rounded weight copy (``round_tf32``), products and fp32 accumulation as cuBLAS's.
#include <type_traits>
#include "tmn_kernels.cuh"
using namespace tmn; using namespace tmn::sm90;

TMN_DEVI void mma_n64_tf32(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));
}
TMN_DEVI void mma_n96_tf32(float (&d)[48], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]) : "l"(a), "l"(b));
}
TMN_DEVI void mma_n128_tf32(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a), "l"(b));
}
TMN_DEVI void mma_n192_tf32(float (&d)[96], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]) : "l"(a), "l"(b));
}
TMN_DEVI void mma_n256_tf32(float (&d)[128], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(a), "l"(b));
}

constexpr int TBM = 128, TBK = 32;                                       // output rows per tile (a tail of 64 rows is masked); K elements (fp32) of a 128-B slab row
template <int NT> struct Cfg {                                           // NT: tile columns (the whole tile is each consumer warpgroup's wgmma N)
  static constexpr int NST = NT <= 192 ? 4 : 3;
  static constexpr int F_SA = TBM * 128, F_SB = NT * 128, F_ST = F_SA + F_SB;     // A 16 KB + B NT x 128 B a stage
  static constexpr int STG = NST * F_ST, BAR = STG, SMEM = BAR + 256;
  static_assert(SMEM + 1024 <= 232448, "shared memory budget");
};

TMN_DEVI uint64_t dsw(uint32_t addr) { return smem_desc(addr, 16, 1024, 1); }
template <int NT> TMN_DEVI void mma_nt(float (&d)[NT / 2], uint64_t a, uint64_t b) {
  if constexpr (NT == 64) mma_n64_tf32(d, a, b);
  else if constexpr (NT == 96) mma_n96_tf32(d, a, b);
  else if constexpr (NT == 128) mma_n128_tf32(d, a, b);
  else if constexpr (NT == 192) mma_n192_tf32(d, a, b);
  else mma_n256_tf32(d, a, b);
}
TMN_DEVI uint32_t rna_tf32(uint32_t x) { return (x + 0x1000u) & 0xffffe000u; }   // round to nearest, ties away (finite x)

// 128-row tiles of which only multiples of 64 rows are real: the two consumer warpgroups own 64 rows each (m64 x NT wgmma, B shared), the tile count per (M, N) follows the host's width
// choice so the last wave is nearly full; a tile whose second half lies past M loads zeros there (TMA out-of-bounds fill) and its warpgroup skips the stores. With RA the warpgroup rounds its
// 64 rows of the stage's A tile to TF32 (to nearest) in shared memory while the other warpgroup's products run.
template <int NT, bool RA>
__global__ void __launch_bounds__(384, 1)
gemm_tf32_sk_sm90(const __grid_constant__ CUtensorMap mA, const __grid_constant__ CUtensorMap mB, float* __restrict__ C,
                  int M, int K, int N, const float* __restrict__ bias) {
  using Cf = Cfg<NT>; constexpr int R = NT / 2;
  constexpr int NSTAGE = Cf::NST, F_SA = Cf::F_SA, F_ST = Cf::F_ST;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + Cf::BAR);
  uint64_t* empty = full + NSTAGE;
  uint64_t* rdy = empty + NSTAGE;                                         // RA: the A tile of the stage rounded (3 rounding warps)
  const int MT = (M + TBM - 1) / TBM, NTL = N / NT, KB = K / TBK, ntiles = MT * NTL;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); mbar_init(rdy + s, 3); }
    fence_barrier_init();
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (wg == 0) {                                                          // ---------------------------------- producer
    setmaxnreg_dec<40>();
    if (tid >= 32) {                                                      // warps 1-3: round the A tile of each stage to TF32 (to nearest) in place, off the consumers' path
      if constexpr (RA) {
        const int r = tid - 32;
        uint32_t itr = 0;
        for (int t = blockIdx.x; t < ntiles; t += gridDim.x)
          for (int kb = 0; kb < KB; ++kb, ++itr) {
            const int s = (int)(itr % NSTAGE);
            mbar_wait(full + s, (itr / NSTAGE) & 1u);
            uint4* a4 = reinterpret_cast<uint4*>(sm + s * F_ST);
            for (int i0 = r; i0 < F_SA / 16; i0 += 96 * 4) {
              uint4 v[4];
#pragma unroll
              for (int j = 0; j < 4; ++j) { const int i = i0 + 96 * j; if (i < F_SA / 16) v[j] = a4[i]; }
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int i = i0 + 96 * j;
                if (i < F_SA / 16) {
                  v[j].x = rna_tf32(v[j].x); v[j].y = rna_tf32(v[j].y); v[j].z = rna_tf32(v[j].z); v[j].w = rna_tf32(v[j].w);
                  a4[i] = v[j];
                }
              }
            }
            fence_proxy_async();
            __syncwarp();
            if (lane == 0) mbar_arrive(rdy + s);
          }
      }
      return;
    }
    if (tid != 0) return;
    tma_prefetch_desc(&mA); tma_prefetch_desc(&mB);
    uint32_t it = 0;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
      const int m0 = (t % MT) * TBM, n0 = (t / MT) * NT;                  // m fastest: the CTAs of a wave share B tiles
      for (int kb = 0; kb < KB; ++kb, ++it) {
        const int s = (int)(it % NSTAGE);
        if (it >= NSTAGE) mbar_wait(empty + s, ((it / NSTAGE) - 1) & 1u);
        mbar_arrive_expect_tx(full + s, F_ST);
        tma_load_2d(sm + s * F_ST, &mA, full + s, kb * TBK, m0);
        tma_load_2d(sm + s * F_ST + F_SA, &mB, full + s, kb * TBK, n0);
      }
    }
    return;
  }
  setmaxnreg_inc<232>();                                                  // --------------------------------- consumers
  const int cw = wg - 1;
  uint32_t it = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int m0 = (t % MT) * TBM, nt = t / MT;
    const bool live = m0 + 64 * cw < M;                                   // this warpgroup's 64 rows exist (its products still run: the barriers count both)
    float acc[R];
#pragma unroll
    for (int e = 0; e < R; ++e) acc[e] = 0.f;
    int prev = -1;
    for (int kb = 0; kb < KB; ++kb, ++it) {
      const int s = (int)(it % NSTAGE);
      mbar_wait(RA ? rdy + s : full + s, (it / NSTAGE) & 1u);
      const uint32_t a0 = su + s * F_ST + cw * 8192, b0 = su + s * F_ST + F_SA;
      fence_regs(acc); wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma_nt<NT>(acc, dsw(a0 + ks * 32), dsw(b0 + ks * 32));
      wgmma_commit();
      if (prev >= 0) { wgmma_wait<1>(); fence_regs(acc); if (wtid == 0) mbar_arrive(empty + prev); }
      prev = s;
    }
    wgmma_wait<0>(); fence_regs(acc);
    if (wtid == 0) mbar_arrive(empty + prev);
    if (live) {
      const int r0 = m0 + 64 * cw + 16 * warp + (lane >> 2), c2 = 2 * (lane & 3);
#pragma unroll
      for (int g = 0; g < NT / 8; ++g) {
        const int c = nt * NT + 8 * g + c2;
        float b0v = 0.f, b1v = 0.f;
        if (bias != nullptr) { b0v = __ldg(bias + c); b1v = __ldg(bias + c + 1); }
        *reinterpret_cast<float2*>(C + (size_t)r0 * N + c) = make_float2(acc[4 * g] + b0v, acc[4 * g + 1] + b1v);
        *reinterpret_cast<float2*>(C + (size_t)(r0 + 8) * N + c) = make_float2(acc[4 * g + 2] + b0v, acc[4 * g + 3] + b1v);
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p, "no TMA");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}
CUtensorMap map2d(void* p, uint64_t rows, uint64_t cols, uint64_t rs, uint32_t bc, uint32_t br) {
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows}, strides[1] = {rs * 4};
  const cuuint32_t box[2] = {bc, br}, elem[2] = {1, 1};
  TORCH_CHECK(encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, p, dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "tensor map encode failed");
  return map;
}
template <int NT, bool RA>
void run(torch::Tensor& a, torch::Tensor& b, torch::Tensor& c, int64_t sms, c10::optional<torch::Tensor>& bias, bool pdl) {
  using Cf = Cfg<NT>;
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(M % 64 == 0 && K % TBK == 0 && N % NT == 0, "shapes: M % 64, K % 32, N % NT");
  const auto mA = map2d(a.data_ptr(), M, K, a.stride(0), TBK, TBM), mB = map2d(b.data_ptr(), N, K, K, TBK, NT);
  const int tiles = (int)(((M + TBM - 1) / TBM) * (N / NT));
  cudaFuncSetAttribute(gemm_tf32_sk_sm90<NT, RA>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cf::SMEM + 1024);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)std::min<int64_t>(tiles, sms));
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = Cf::SMEM + 1024;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  const float* bp = bias.has_value() && bias->defined() ? bias->data_ptr<float>() : nullptr;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, gemm_tf32_sk_sm90<NT, RA>, mA, mB, c.data_ptr<float>(), (int)M, (int)K, (int)N, bp);
  TORCH_CHECK(err == cudaSuccess, "gemm_tf32_sk launch: ", cudaGetErrorString(err));
}
}  // namespace

// c [M, N] = a [M, K] b[N, K]^T (+ bias [N]); fp32, a with any row stride (unit column stride), b / c contiguous. nt: tile columns (64 / 96 / 128 / 192 / 256);
// round_a: round A to TF32 in shared memory (A not already TF32-rounded by its producer). b must be TF32-rounded.
void gemm_tf32_sk(torch::Tensor a, torch::Tensor b, torch::Tensor c, int64_t sms, int64_t nt, bool round_a, c10::optional<torch::Tensor> bias, bool pdl) {
  TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32 && c.scalar_type() == torch::kFloat32, "fp32 operands");
  TORCH_CHECK(a.stride(1) == 1 && b.is_contiguous() && c.is_contiguous() && b.size(1) == a.size(1) && c.size(0) == a.size(0) && c.size(1) == b.size(0), "shapes");
  const at::cuda::CUDAGuard guard(a.device());
#define CASE(NTV) case NTV: if (round_a) run<NTV, true>(a, b, c, sms, bias, pdl); else run<NTV, false>(a, b, c, sms, bias, pdl); break;
  switch (nt) { CASE(64) CASE(96) CASE(128) CASE(192) CASE(256) default: TORCH_CHECK(false, "nt: 64, 96, 128, 192 or 256"); }
#undef CASE
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_tf32_sk", &gemm_tf32_sk, pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("c"), pybind11::arg("sms"), pybind11::arg("nt") = 128,
        pybind11::arg("round_a") = true, pybind11::arg("bias") = pybind11::none(), pybind11::arg("pdl") = false);
}
