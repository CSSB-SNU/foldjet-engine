// ops_x_wgmma.cu -- H100 only: the d_pair 448 OuterProductMean epilogue on wgmma + TMA (d_msa 192 / d_pair 448, Mol-1), its own extension so that
// ops_x.cu and the A100 / sm_120 builds are untouched.
//
//   out[i, j, :] = bf16( bf16( sum_(c, e) O[(i, c), (j, e)] Wo[:, (c, e)] / n_ij + bias ) + residual[i, j, :] )      (as epilogue_x)
//
// One CTA = 64 pairs (2 i x 32 j) x all 448 channels, K = 1024 in 16 chunks of 64 (two c values).  The shipped kernel runs it on mma.sync from a
// two-stage cp.async ring (ncu at L 192: hmma pipe 40 % active, L2 20 %, latency-bound).  Here:
//   * A (pair-major view of O) arrives by TMA as two 4-D boxes per chunk, {32 e, 32 j, 1 c, 2 i} = 64 pair rows of 64 B (SWIZZLE_64B): the rows of a
//     K-major wgmma A operand, K = the 32 e of one c; no per-thread gather.
//   * B (Wo, 448 rows x 64 k per chunk) arrives as two 224-row boxes (SWIZZLE_128B), one per consumer warpgroup.
//   * Two consumer warpgroups share the 64 pairs and split the channels, m64n224k16 each (112 accumulators); a producer warp feeds a three-stage
//     mbarrier ring (64 KiB a stage), the stage is released as soon as the wgmma group that read it retires.
//   * The epilogue (/ n, + bias, bf16, residual) is the shipped one, from the same accumulator layout.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#include <algorithm>

#include "sm80_common.cuh"
#include "opm_prologue_sm80.cuh"
#include "wgmma_n224.cuh"
#include "../../../integrations/csrc/sm90_ptx.cuh"
#include "../../../_sm_count.cuh"

namespace {
using namespace opm80;
namespace cs = csrc_sm90::tma;
constexpr int BJ = 32, BI = 2, MT = BI * BJ, CZ = 448, NH = 224, NSTAGE = 3;
constexpr int A_BYTES = 2 * MT * 64, B_BYTES = CZ * 128, STAGE = A_BYTES + B_BYTES;       // 8 KiB + 56 KiB
constexpr int NCHK = CZ / 8;                                                                // 16-byte chunks of an output row
constexpr int OUTB = MT * CZ * 2;
constexpr int SMEM = 1024 + NSTAGE * STAGE + MT * 4 + CZ * 4 + 64;

struct Params {
  const float* norm; const __nv_bfloat16* bias_unused; const float* bias; const __nv_bfloat16* residual; __nv_bfloat16* out;
  int L; float norm_const; int norm_first; float norm_min; float norm_add;
};

__device__ __forceinline__ uint64_t desc_k(uint32_t saddr, uint32_t sbo16, uint64_t layout) {
  return static_cast<uint64_t>((saddr >> 4) & 0x3FFFu) | (1ull << 16) | (static_cast<uint64_t>(sbo16) << 32) | (layout << 62);
}
__device__ __forceinline__ void load_4d(const void* map, uint32_t dst, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(map), "r"(cs::sa(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

__global__ void __launch_bounds__(384, 1) opm_epilogue_wgmma_kernel(const Params p, const __grid_constant__ CUtensorMap A_MAP, const __grid_constant__ CUtensorMap B_MAP) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  unsigned char* smem = smem_raw + ((1024u - (sraw & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  float* sinv = reinterpret_cast<float*>(smem + NSTAGE * STAGE);
  float* sbias = sinv + MT;
  uint64_t* full = reinterpret_cast<uint64_t*>(sbias + CZ);
  uint64_t* empty = full + NSTAGE;
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int nbj = (p.L + BJ - 1) / BJ;
  const int j0 = blockIdx.x * BJ, i0 = blockIdx.y * BI;
  (void)nbj;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { cs::bar_init(full + s, 1); cs::bar_init(empty + s, 2); }
    cs::bar_init_fence();
  }
  __syncthreads();

  if (wgi == 0) {                                               // producer warpgroup: one thread issues
    if (tid == 0) {
      for (int kc = 0; kc < 16; ++kc) {
        const int s = kc % NSTAGE;
        cs::wait(empty + s, ((kc / NSTAGE) & 1) ^ 1);
        const uint32_t sa = sbase + s * STAGE, sb = sa + A_BYTES;
        cs::expect_tx(full + s, STAGE);
        load_4d(&A_MAP, sa, full + s, 0, j0, 2 * kc, i0);
        load_4d(&A_MAP, sa + MT * 64, full + s, 0, j0, 2 * kc + 1, i0);
        cs::load_2d(&B_MAP, sb, full + s, kc * 64, 0);
        cs::load_2d(&B_MAP, sb + NH * 128, full + s, kc * 64, NH);
      }
    }
    return;
  }

  const int ctid = tid - 128, h = wgi - 1, wl = (tid >> 5) & 3, lane = tid & 31;
  for (int v = ctid; v < CZ; v += 256) sbias[v] = p.bias[v];
  if (ctid < MT) {
    const int il = ctid / BJ, jl = ctid % BJ, i = i0 + il, j = j0 + jl;
    float n = p.norm_const;
    if ((i < p.L) & (j < p.L) && p.norm != nullptr) n = p.norm[(long)i * p.L + j];
    sinv[ctid] = 1.0f / (fmaxf(n, p.norm_min) + p.norm_add);
  }
  float acc[112];
#pragma unroll
  for (int r = 0; r < 112; ++r) acc[r] = 0.f;
  for (int kc = 0; kc < 16; ++kc) {
    const int s = kc % NSTAGE;
    cs::wait(full + s, (kc / NSTAGE) & 1);
    const uint32_t sa = sbase + s * STAGE, sb = sa + A_BYTES + h * NH * 128;
    csrc_sm90::wg::fence();
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        opm90::wgmma_m64n224k16(desc_k(sa + cc * (MT * 64) + ks * 32, 32, 2), desc_k(sb + (cc * 2 + ks) * 32, 64, 1), acc, 1);
    csrc_sm90::wg::commit();
    if (kc > 0) {
      wgmma_wait<1>();
      if (ctid % 128 == 0) cs::arrive(empty + (kc - 1) % NSTAGE);
    }
  }
  wgmma_wait<0>();
  asm volatile("bar.sync 1, 256;\n" ::: "memory");              // both consumers are done with the ring: it becomes the output tile
  {
    const int g = lane >> 2, q = lane & 3;
    const int r0 = wl * 16 + g, r1 = r0 + 8;
    const float i0v = sinv[r0], i1v = sinv[r1];
#pragma unroll
    for (int nt = 0; nt < 28; ++nt) {
      const int col = h * NH + nt * 8 + 2 * q;
      const float b0 = sbias[col], b1 = sbias[col + 1];
      float v00, v01, v10, v11;
      if (p.norm_first) {
        v00 = fmaf(acc[nt * 4 + 0], i0v, b0); v01 = fmaf(acc[nt * 4 + 1], i0v, b1);
        v10 = fmaf(acc[nt * 4 + 2], i1v, b0); v11 = fmaf(acc[nt * 4 + 3], i1v, b1);
      } else {
        v00 = (acc[nt * 4 + 0] + b0) * i0v; v01 = (acc[nt * 4 + 1] + b1) * i0v;
        v10 = (acc[nt * 4 + 2] + b0) * i1v; v11 = (acc[nt * 4 + 3] + b1) * i1v;
      }
      sts32(sbase + swzn<NCHK>(r0, col >> 3) + (col & 7) * 2, pack_bf16(v00, v01));
      sts32(sbase + swzn<NCHK>(r1, col >> 3) + (col & 7) * 2, pack_bf16(v10, v11));
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll 4
  for (int w = ctid; w < MT * NCHK; w += 256) {
    const int row = w / NCHK, ch = w % NCHK;
    const int i = i0 + row / BJ, j = j0 + row % BJ;
    if ((i < p.L) & (j < p.L)) {
      uint4 v = lds128(sbase + swzn<NCHK>(row, ch));
      const long off = ((long)i * p.L + j) * CZ + ch * 8;
      if (p.residual != nullptr) {
        const uint4 r = ldg128(p.residual + off);
        v.x = add_bf16x2(v.x, r.x); v.y = add_bf16x2(v.y, r.y); v.z = add_bf16x2(v.z, r.z); v.w = add_bf16x2(v.w, r.w);
      }
      stg128(p.out + off, v);
    }
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tma_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult qr;
#if CUDART_VERSION >= 12050
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &qr));
#else
    C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &qr));
#endif
    TORCH_CHECK(ptr != nullptr && qr == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}
}  // namespace

void epilogue_x_wgmma(torch::Tensor O, torch::Tensor norm, double norm_const, torch::Tensor wo, torch::Tensor bias, torch::Tensor residual, torch::Tensor out, int64_t norm_first,
                      double norm_min, double norm_add) {
  auto bf = [](const torch::Tensor& t) { return t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(); };
  TORCH_CHECK(bf(O) && bf(wo) && bf(out) && bias.is_cuda() && bias.scalar_type() == at::kFloat && bias.is_contiguous(), "bf16 O / wo / out, fp32 bias");
  const int L = (int)out.size(0);
  TORCH_CHECK(out.size(2) == CZ && out.dim() == 3 && out.size(1) == L && O.dim() == 2 && O.size(0) == (int64_t)L * 32 && O.size(1) == (int64_t)L * 32, "d_pair 448: O / out shapes");
  TORCH_CHECK(wo.sizes() == torch::IntArrayRef({CZ, 1024}) && bias.numel() == CZ, "wo / bias");
  TORCH_CHECK(norm.numel() == 0 || (norm.is_cuda() && norm.scalar_type() == at::kFloat && norm.is_contiguous() && norm.numel() == (int64_t)L * L), "norm: fp32 [L, L]");
  TORCH_CHECK(residual.numel() == 0 || (bf(residual) && residual.numel() == out.numel()), "residual");
  TORCH_CHECK(L % BJ == 0 && L % BI == 0, "L is a multiple of 32");
  const at::cuda::CUDAGuard guard(O.device());
  Params p{norm.numel() ? norm.data_ptr<float>() : nullptr, nullptr, bias.data_ptr<float>(),
           residual.numel() ? reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()) : nullptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
           L, (float)norm_const, (int)norm_first, (float)norm_min, (float)norm_add};
  const long ldo = O.stride(0);
  alignas(64) CUtensorMap a_map{}, b_map{};
  {
    uint64_t gdim[4] = {32, (uint64_t)L, 32, (uint64_t)L};
    uint64_t gstride[3] = {64, (uint64_t)ldo * 2, (uint64_t)32 * ldo * 2};   // bytes of dims 1..3: j (32 elements), c (a row of O), i (32 rows)
    uint32_t box[4] = {32, 32, 1, 2}, es[4] = {1, 1, 1, 1};
    CUresult r = tma_encode()(&a_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, O.data_ptr(), gdim, gstride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (O) failed: ", (int)r);
  }
  {
    uint64_t gdim[2] = {1024, (uint64_t)CZ};
    uint64_t gstride[1] = {1024 * 2};
    uint32_t box[2] = {64, NH}, es[2] = {1, 1};
    CUresult r = tma_encode()(&b_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, wo.data_ptr(), gdim, gstride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (Wo) failed: ", (int)r);
  }
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(opm_epilogue_wgmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); attr = true; }
  dim3 grid(L / BJ, L / BI);
  opm_epilogue_wgmma_kernel<<<grid, 384, SMEM, at::cuda::getCurrentCUDAStream()>>>(p, a_map, b_map);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- the d_msa 192 prologue on a native 64-token tile: opm_prologue_sm80.cuh at PrologueCfg<192, 3> (64 tokens x 3 buffers, the configuration of
// ops_x.cu variant 1) compiled for TWO CTAs per SM (2 x 108 KiB fit the H100's shared memory): the same bits as ops_x.cu. A 128-token tile covers an
// odd multiple of 64 with whole tiles of which half a tile per MSA row is empty; a 64-token tile divides every bucket length.
namespace opm80 {
template <> struct PrologueCfg<192, 3> {
  static constexpr int CM = 192, NB = 3;
  static constexpr int NTOK = 64, NTHR = 2 * NTOK, NCH = CM / 8;
  static constexpr int MB = NTOK * CM * 2, WB = 64 * CM * 2, OB = 2 * NTOK * 64;
  static constexpr int SMEM = NB * MB + WB + OB + 2 * CM * 4;
  static_assert(2 * (SMEM + 1024 + NTOK) <= 228 * 1024, "two CTAs per SM");
  static_assert(NTOK * NCH % NTHR == 0 && NTOK * 4 % NTHR == 0, "tile loops");
};
}  // namespace opm80

namespace {
template <bool ST> void launch_prologue192_t64(opm80::PrologueParams p, cudaStream_t st) {
  using C = opm80::PrologueCfg<192, 3>;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(opm80::opm_prologue_kernel<192, 3, ST, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM)); attr = true; }
  p.nti = (p.L + C::NTOK - 1) / C::NTOK;
  p.ntile = p.S * p.nti;
  opm80::opm_prologue_kernel<192, 3, ST, 2><<<std::min(p.ntile, mw::sm_count() * 2), C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// as ops_x.cu's prologue_x
void prologue_x_t64(torch::Tensor m, torch::Tensor mask, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wl, torch::Tensor wr, torch::Tensor a, torch::Tensor b, torch::Tensor stats,
                    double eps, torch::Tensor bl, torch::Tensor br) {
  auto ok = [](const torch::Tensor& t, at::ScalarType d) { return t.is_cuda() && t.scalar_type() == d && t.is_contiguous(); };
  TORCH_CHECK(ok(m, at::kBFloat16) && ok(wl, at::kBFloat16) && ok(wr, at::kBFloat16) && ok(a, at::kBFloat16) && ok(b, at::kBFloat16), "m / wl / wr / a / b: contiguous bf16 CUDA tensors");
  TORCH_CHECK(ok(lnw, at::kFloat) && ok(lnb, at::kFloat), "lnw / lnb: contiguous fp32 CUDA tensors");
  TORCH_CHECK(m.dim() == 3 && m.size(2) == 192, "m: [S, L, 192]");
  const int S = (int)m.size(0), L = (int)m.size(1), CM = 192;
  TORCH_CHECK(a.dim() == 2 && a.size(0) == S && a.size(1) == (int64_t)L * 32 && b.sizes() == a.sizes(), "a / b: [S, L * 32]");
  TORCH_CHECK(wl.sizes() == torch::IntArrayRef({32, CM}) && wr.sizes() == wl.sizes() && lnw.numel() == CM && lnb.numel() == CM, "weights");
  TORCH_CHECK(mask.numel() == 0 || (ok(mask, at::kByte) && mask.numel() == (int64_t)S * L), "mask: uint8 [S, L]");
  TORCH_CHECK(bl.numel() == br.numel() && (bl.numel() == 0 || (bl.numel() == 32 && ok(bl, at::kFloat) && ok(br, at::kFloat))), "bl / br: fp32 [32] or both empty");
  TORCH_CHECK(stats.numel() == 0 || (ok(stats, at::kFloat) && stats.numel() == (int64_t)S * L * 2), "stats: fp32 [S, L, 2]");
  const at::cuda::CUDAGuard guard(m.device());
  opm80::PrologueParams p;
  p.m = reinterpret_cast<const __nv_bfloat16*>(m.data_ptr()); p.mask = mask.numel() ? reinterpret_cast<const uint8_t*>(mask.data_ptr()) : nullptr;
  p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>();
  p.wl = reinterpret_cast<const __nv_bfloat16*>(wl.data_ptr()); p.wr = reinterpret_cast<const __nv_bfloat16*>(wr.data_ptr());
  p.a = reinterpret_cast<__nv_bfloat16*>(a.data_ptr()); p.b = reinterpret_cast<__nv_bfloat16*>(b.data_ptr());
  p.stats = stats.numel() ? reinterpret_cast<float2*>(stats.data_ptr()) : nullptr;
  p.bl = bl.numel() ? bl.data_ptr<float>() : nullptr; p.br = br.numel() ? br.data_ptr<float>() : nullptr;
  p.S = S; p.L = L; p.eps = (float)eps;
  auto st = at::cuda::getCurrentCUDAStream();
  if (stats.numel()) launch_prologue192_t64<true>(p, st);
  else launch_prologue192_t64<false>(p, st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("epilogue_x_wgmma", &epilogue_x_wgmma);
  mod.def("prologue_x_t64", &prologue_x_t64);
}
