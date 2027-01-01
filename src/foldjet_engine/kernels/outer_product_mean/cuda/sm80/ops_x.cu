// ops_x.cu -- the A100 (sm_80) OuterProductMean forward at the extra widths (Mol-1: d_msa 192, d_pair 448), inference only.
//
//   prologue_x   opm_prologue_sm80.cuh at d_msa 192 (a PrologueCfg of its own: 24 chunks of 16 B per MSA row, 128 tokens x 2 tile buffers
//                or 64 tokens x 3 so that the tiles fit one CTA's shared memory)
//   epilogue_x   opm_epilogue_sm80.cuh at d_pair 448 (= 7 x 64, not a multiple of the shipped 128-channel column tile): 7 column tiles of
//                64 channels (variant 0), all 448 channels on 128 pairs and 16 warps (1) or on 64 pairs and 8 warps (2: the one sm80.py
//                launches, measured fastest)
// The kernels are the shipped ones (same headers, same arithmetic per output element); only their template arguments are new. The
// grouped outer product between them is the same cuBLAS / CUTLASS product (``integrations/opm_sm80.py``).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <set>
#include <type_traits>
#include <utility>

#include "opm_dgrad_sm80.cuh"
#include "opm_dwo_sm80.cuh"
#include "opm_epilogue_sm80.cuh"
#include "opm_prologue_bwd_sm80.cuh"
#include "opm_prologue_sm80.cuh"
#include "../../../_sm_count.cuh"

namespace opm80 {
// d_msa 192: A100 NB 2 -> 128 tokens (8 warps), NB 3 -> 64 tokens (4 warps);
// MWE_SM120 (99 KiB): NB 2 -> 64 tokens (4 warps, 81.5 KiB)
template <int NB> struct PrologueCfg<192, NB> {
  static constexpr int CM = 192;
#ifdef MWE_SM120
  static constexpr int NTOK = 64, NTHR = 2 * NTOK, NCH = CM / 8;
#else
  static constexpr int NTOK = NB == 2 ? 128 : 64, NTHR = 2 * NTOK, NCH = CM / 8;
#endif
  static constexpr int MB = NTOK * CM * 2, WB = 64 * CM * 2, OB = 2 * NTOK * 64;
  static constexpr int SMEM = NB * MB + WB + OB + 2 * CM * 4;
  static_assert(NB == 2 || NB == 3, "buffers");
#ifdef MWE_SM120
  static_assert(SMEM <= MWE_SMEM_MAX, "sm_86/sm_120 99 KiB shared memory");
#else
  static_assert(SMEM <= 166912, "sm_80 shared memory");
#endif
  static_assert(NTOK * NCH % NTHR == 0 && NTOK * 4 % NTHR == 0, "tile loops");
};
}  // namespace opm80

namespace {
void check_bf16(const torch::Tensor& t, const char* name) { TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(), name, ": a contiguous bf16 CUDA tensor"); }
void check_f32(const torch::Tensor& t, const char* name) { TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), name, ": a contiguous fp32 CUDA tensor"); }
template <class K> void raise_smem(K kernel, int bytes) {
  static std::set<std::pair<const void*, int>> done;
  const std::pair<const void*, int> key{reinterpret_cast<const void*>(kernel), (int)at::cuda::current_device()};
  if (done.insert(key).second) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
template <typename T> const T* ptr(const torch::Tensor& t) { return t.numel() ? reinterpret_cast<const T*>(t.data_ptr()) : nullptr; }

template <int NB, bool ST> void launch_prologue192(opm80::PrologueParams p, int L, cudaStream_t st) {
  using C = opm80::PrologueCfg<192, NB>;
  constexpr int NMINB = C::SMEM <= 80 * 1024 ? 2 : 1;
  raise_smem(opm80::opm_prologue_kernel<192, NB, ST, NMINB>, C::SMEM);
  p.nti = (L + C::NTOK - 1) / C::NTOK;
  p.ntile = p.S * p.nti;
  const int grid = std::min(p.ntile, mw::sm_count() * NMINB);
  opm80::opm_prologue_kernel<192, NB, ST, NMINB><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int CZ, int NS, int NB, bool WIDE = false> void launch_epilogue(const opm80::EpilogueParams& p, cudaStream_t st) {
  using C = opm80::EpCfg<CZ, NS, NB, WIDE>;
  raise_smem(opm80::opm_epilogue_kernel<CZ, NS, NB, WIDE>, C::SMEM);
  dim3 grid(((p.L + C::BJ - 1) / C::BJ) * p.ntile, (p.L + C::BI - 1) / C::BI);
  opm80::opm_epilogue_kernel<CZ, NS, NB, WIDE><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

// as ops.cu's prologue at d_msa 192 (stats: the saved LayerNorm statistics fp32 [S, L, 2], or empty)
void prologue_x(torch::Tensor m, torch::Tensor mask, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wl, torch::Tensor wr, torch::Tensor a, torch::Tensor b, torch::Tensor stats,
                double eps, int64_t variant, torch::Tensor bl, torch::Tensor br) {
  check_bf16(m, "m"); check_bf16(wl, "wl"); check_bf16(wr, "wr"); check_bf16(a, "a"); check_bf16(b, "b");
  check_f32(lnw, "lnw"); check_f32(lnb, "lnb");
  TORCH_CHECK(m.dim() == 3 && m.size(2) == 192, "m: [S, L, 192]");
  const int S = (int)m.size(0), L = (int)m.size(1), CM = 192;
  TORCH_CHECK(a.dim() == 2 && a.size(0) == S && a.size(1) == (int64_t)L * 32 && b.sizes() == a.sizes(), "a / b: [S, L * 32]");
  TORCH_CHECK(wl.sizes() == torch::IntArrayRef({32, CM}) && wr.sizes() == wl.sizes() && lnw.numel() == CM && lnb.numel() == CM, "weights");
  TORCH_CHECK(mask.numel() == 0 || (mask.is_cuda() && mask.scalar_type() == at::kByte && mask.is_contiguous() && mask.numel() == (int64_t)S * L), "mask: uint8 [S, L]");
  TORCH_CHECK(bl.numel() == br.numel() && (bl.numel() == 0 || (bl.numel() == 32 && bl.is_cuda() && bl.scalar_type() == at::kFloat && bl.is_contiguous() && br.is_cuda() && br.scalar_type() == at::kFloat && br.is_contiguous())),
              "bl / br: fp32 [32] (the projection biases) or both empty");
  const at::cuda::CUDAGuard guard(m.device());
  opm80::PrologueParams p;
  p.m = ptr<__nv_bfloat16>(m); p.mask = mask.numel() ? reinterpret_cast<const uint8_t*>(mask.data_ptr()) : nullptr;
  p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>(); p.wl = ptr<__nv_bfloat16>(wl); p.wr = ptr<__nv_bfloat16>(wr);
  p.a = reinterpret_cast<__nv_bfloat16*>(a.data_ptr()); p.b = reinterpret_cast<__nv_bfloat16*>(b.data_ptr());
  TORCH_CHECK(stats.numel() == 0 || (stats.is_cuda() && stats.scalar_type() == at::kFloat && stats.is_contiguous() && stats.numel() == (int64_t)S * L * 2), "stats: fp32 [S, L, 2]");
  p.stats = stats.numel() ? reinterpret_cast<float2*>(stats.data_ptr()) : nullptr;
  const bool save = stats.numel() > 0;
  p.bl = bl.numel() ? bl.data_ptr<float>() : nullptr; p.br = br.numel() ? br.data_ptr<float>() : nullptr;
  p.S = S; p.L = L; p.eps = (float)eps;
  auto st = at::cuda::getCurrentCUDAStream();
#ifdef MWE_SM120
  if (save) launch_prologue192<2, true>(p, L, st);
  else launch_prologue192<2, false>(p, L, st);
#else
  if (variant == 1) { if (save) launch_prologue192<3, true>(p, L, st); else launch_prologue192<3, false>(p, L, st); }
  else if (save) launch_prologue192<2, true>(p, L, st);
  else launch_prologue192<2, false>(p, L, st);
#endif
}

// as ops.cu's epilogue at d_pair 448
void epilogue_x(torch::Tensor O, torch::Tensor norm, double norm_const, torch::Tensor wo, torch::Tensor bias, torch::Tensor residual, torch::Tensor out, int64_t norm_first,
                int64_t variant, double norm_min, double norm_add) {
  check_bf16(O, "O"); check_bf16(wo, "wo"); check_bf16(out, "out"); check_f32(bias, "bias");
  const int L = (int)out.size(0), CZ = (int)out.size(2);
  TORCH_CHECK(CZ == 448, "epilogue_x: d_pair 448");
  TORCH_CHECK(out.dim() == 3 && out.size(1) == L && O.dim() == 2 && O.size(0) == (int64_t)L * 32 && O.size(1) == (int64_t)L * 32, "O / out shapes");
  TORCH_CHECK(wo.sizes() == torch::IntArrayRef({CZ, 1024}) && bias.numel() == CZ, "wo / bias");
  TORCH_CHECK(norm.numel() == 0 || (norm.is_cuda() && norm.scalar_type() == at::kFloat && norm.is_contiguous() && norm.numel() == (int64_t)L * L), "norm: fp32 [L, L]");
  TORCH_CHECK(residual.numel() == 0 || (residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous() && residual.numel() == out.numel()), "residual");
  const at::cuda::CUDAGuard guard(O.device());
  opm80::EpilogueParams p;
  p.O = ptr<__nv_bfloat16>(O); p.norm = norm.numel() ? norm.data_ptr<float>() : nullptr; p.wo = ptr<__nv_bfloat16>(wo); p.bias = bias.data_ptr<float>();
  p.residual = residual.numel() ? ptr<__nv_bfloat16>(residual) : nullptr; p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ldo = O.stride(0); p.L = L; p.norm_const = (float)norm_const; p.norm_first = (int)norm_first; p.cz = CZ; p.ntile = 1;
  p.norm_min = (float)norm_min; p.norm_add = (float)norm_add;
  auto st = at::cuda::getCurrentCUDAStream();
#ifdef MWE_SM120
  p.ntile = 7;
  if (variant == 3) launch_epilogue<64, 4, 1>(p, st);          // 96.75 KiB, 4-stage ring
  else if (variant == 4) launch_epilogue<64, 2, 2>(p, st);     // 48.75 KiB, 2 CTAs/SM
  else launch_epilogue<64, 3, 1>(p, st);                       // 72.75 KiB, 3-stage ring
#else
  if (variant == 1) launch_epilogue<448, 2, 1, true>(p, st);        // 16 warps, 128 pairs x 448 channels
  else if (variant == 2) launch_epilogue<448, 2, 1>(p, st);         // 8 warps, 64 pairs x 448 channels
  else if (variant == 3) { p.ntile = 7; launch_epilogue<64, 4, 2>(p, st); }   // variant 0 with a 4-stage ring
  else { p.ntile = 7; launch_epilogue<64, 3, 2>(p, st); }          // 7 column tiles of 64 channels, two CTAs per SM
#endif
}


// ======================================================================================================================== training
namespace opm80x {
using namespace opm80;

// dWo over one 64-row z tile (the tail of d_pair 448 = 3 x 128 + 64): opm_dwo_sm80.cuh's kernel with A = dzn[pairs][64 z] (128-byte rows)
// and the warps' z rows halved (2 m16 tiles); the same K order (pairs) per element, the same fp32 partial layout [split][CZ][1024]
template <int STG = 2, int MINB = 2>
__global__ void __launch_bounds__(256, MINB) opm_dwo_z64_kernel(const DwoParams p, int n0) {
  constexpr int HALF_A = 32 * 128, HALF_B = 8192, STAGE = HALF_A + HALF_B;
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int c0 = blockIdx.x * 4, split = blockIdx.z;
  const int ia = split * p.i_per, ib = min(p.L, ia + p.i_per);
  const int jblocks = (p.L + 31) / 32;
  const int nst = (ib - ia) * jblocks;
  auto load = [&](uint32_t sA, uint32_t sB, int i, int j0) {
    {  // A: dzn[(i, j0 + r)][n0 .. n0 + 63]: 8 pieces of 16 B per pair row
      const int r = tid >> 3, pc = tid & 7;
      const bool ok = j0 + r < p.L;
      cp_async16(sA + swzn<8>(r, pc), p.dzn + ((long)i * p.L + (ok ? j0 + r : 0)) * p.CZ + n0 + pc * 8, ok ? 16u : 0u);
    }
    const int e8 = (tid >> 3) & 3, r = (tid & 7) + 8 * ((tid >> 5) & 3);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int cc = (tid >> 7) | (it << 1);
      const bool ok = j0 + r < p.L;
      cp_async16(sB + swzn<16>(r, cc * 4 + e8), p.O + (long)(i * 32 + c0 + cc) * p.ldo + (long)(ok ? j0 + r : 0) * 32 + e8 * 8, ok ? 16u : 0u);
    }
  };
  float acc[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  for (int s = 0; s < STG - 1; ++s) {
    if (s < nst) load(sbase + s * STAGE, sbase + s * STAGE + HALF_A, ia + s / jblocks, (s % jblocks) * 32);
    cp_async_commit();
  }
#pragma unroll 1
  for (int st = 0; st < nst; ++st) {
    cp_async_wait<STG - 2>();
    __syncthreads();
    {
      const int nx = st + STG - 1;
      if (nx < nst) load(sbase + (nx % STG) * STAGE, sbase + (nx % STG) * STAGE + HALF_A, ia + nx / jblocks, (nx % jblocks) * 32);
      cp_async_commit();
    }
    const uint32_t sA = sbase + (st % STG) * STAGE, sB = sA + HALF_A;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4_t(af[mt], sA + swzn<8>(16 * ks + (lane & 7) + ((lane >> 4) << 3), 4 * wm + 2 * mt + ((lane >> 3) & 1)));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, sB + swzn<16>(16 * ks + (lane & 7) + (((lane >> 3) & 1) << 3), 4 * wn + 2 * np + (lane >> 4)));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(acc[mt][2 * np], af[mt], bf[0], bf[1]);
          mma16816(acc[mt][2 * np + 1], af[mt], bf[2], bf[3]);
        }
      }
    }
  }
  cp_async_wait<0>();
  const int gq = lane >> 2, q = lane & 3;
  float* base = p.part + (long)split * p.CZ * 1024;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int z0 = n0 + wm * 32 + mt * 16 + gq;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col = c0 * 32 + wn * 32 + nt * 8 + 2 * q;
      stg64(base + (long)z0 * 1024 + col, make_float2(acc[mt][nt][0], acc[mt][nt][1]));
      stg64(base + (long)(z0 + 8) * 1024 + col, make_float2(acc[mt][nt][2], acc[mt][nt][3]));
    }
  }
}

// opm_prologue_bwd_sm80.cuh's kernel at d_msa 192 with one tile buffer (two would need 220 KiB): NCH = 24 chunks per row, so the
// LayerNorm recompute takes one token per pass with 24 of the 32 lanes (the shipped mapping puts 32 / NCH tokens in a pass, which needs NCH
// to divide 32). Every other statement is the shipped one at CM = 192.
// Under MWE_SM120 (99 KiB): 64 tokens (32 MSA rows x 2 tokens, 4 warps = 128 threads, 88 KiB).
constexpr int PCM = 192, PNCH = 24;
#ifdef MWE_SM120
constexpr int PNTOK = 64, PNTHR = 128, PNWARP = 4, PSSTEP = 32, PWN = 2;
#else
constexpr int PNTOK = 128, PNTHR = 256, PNWARP = 8, PSSTEP = 64, PWN = 4;
#endif
constexpr int PWB = 64 * PCM * 2, PDAB = PNTOK * 128, PXT = PNTOK * PCM * 2, PYT = PXT, PSTB = PNTOK * 8, PRED = PNWARP * 2 * PCM * 4;
constexpr int PSMEM = PWB + PDAB + PXT + PYT + 2 * PCM * 4 + PRED + PSTB;
constexpr int PPW = 64 * PCM + 2 * PCM;
#ifdef MWE_SM120
static_assert(PSMEM <= MWE_SMEM_MAX, "sm_86/sm_120 99 KiB shared memory");
#else
static_assert(PSMEM <= 166912, "sm_80 shared memory");
#endif

DEVI void pb192_load(const PbParams& p, uint32_t sdab, uint32_t sx, uint32_t sst, int tl, int tid) {
  const int s0 = (tl % p.ntile_s) * PSSTEP, i0 = (tl / p.ntile_s) * 2;
  if (tid < PNTOK) {
    const int t = tid, s = s0 + (t >> 1), i = i0 + (t & 1);
    const bool ok = (s < p.S) & (i < p.L);
    cp_async8(sst + t * 8, p.stats + (ok ? (long)s * p.L + i : 0), ok ? 8u : 0u);
  }
#pragma unroll
  for (int it = 0; it < PNTOK * 4 / PNTHR; ++it) {
    const int v = it * PNTHR + tid, ch4 = v & 3, il = (v >> 2) & 1, sl = v >> 3;
    const int s = s0 + sl, i = i0 + il;
    const bool ok = (s < p.S) & (i < p.L);
    const long off = ok ? (long)s * p.ldd + (long)i * 32 + ch4 * 8 : 0;
    const int t = 2 * sl + il;
    cp_async16(sdab + swz128(t, ch4), p.dA + off, ok ? 16u : 0u);
    cp_async16(sdab + swz128(t, 4 + ch4), p.dB + off, ok ? 16u : 0u);
  }
#pragma unroll
  for (int it = 0; it < PNTOK * PNCH / PNTHR; ++it) {
    const int v = it * PNTHR + tid, ch = v % PNCH, t = v / PNCH;
    const int s = s0 + (t >> 1), i = i0 + (t & 1);
    const bool ok = (s < p.S) & (i < p.L);
    cp_async16(sx + swzn<PNCH>(t, ch), p.m + (ok ? ((long)s * p.L + i) * PCM + ch * 8 : 0), ok ? 16u : 0u);
  }
}

__global__ void __launch_bounds__(PNTHR, 1) opm_prologue_bwd_192_kernel(const PbParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ uint8_t smask[PNTOK];
  const uint32_t sw = smem_u32(smem), sdab = sw + PWB, sx = sdab + PDAB, sy = sx + PXT;
  float* sgb = reinterpret_cast<float*>(smem + PWB + PDAB + PXT + PYT);
  float* sred = sgb + 2 * PCM;
  const float2* sst = reinterpret_cast<const float2*>(sred + PNWARP * 2 * PCM);
  const uint32_t sst0 = smem_u32(sst);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int gq = lane >> 2, q = lane & 3;
  for (int u = tid; u < 64 * PNCH; u += PNTHR) {
    const int row = u / PNCH, ch = u % PNCH;
    cp_async16(sw + swzn<PNCH>(row, ch), (row < 32 ? p.wl + row * PCM : p.wr + (row - 32) * PCM) + ch * 8);
  }
  for (int k = tid; k < PCM; k += PNTHR) { sgb[k] = p.lnw[k]; sgb[PCM + k] = p.lnb[k]; }
  for (int k = tid; k < PNWARP * 2 * PCM; k += PNTHR) sred[k] = 0.f;
  int tl = blockIdx.x;
  if (tl < p.ntile) pb192_load(p, sdab, sx, sst0, tl, tid);
  cp_async_commit();
  auto fetch = [&](int tl2) -> uint32_t {
    if (tid >= PNTOK || tl2 >= p.ntile) return 0u;
    const int s = (tl2 % p.ntile_s) * PSSTEP + (tid >> 1), i = (tl2 / p.ntile_s) * 2 + (tid & 1);
    if ((s >= p.S) | (i >= p.L)) return 0u;
    return p.mask == nullptr ? 1u : (uint32_t)p.mask[(long)s * p.L + i];
  };
  uint32_t mk = fetch(tl);
  float aw[2][PCM / (8 * PWN)][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < PCM / (8 * PWN); ++nt) aw[mt][nt][0] = aw[mt][nt][1] = aw[mt][nt][2] = aw[mt][nt][3] = 0.f;
  const int piece = lane;   // LayerNorm recompute: one token per pass, lanes 0 .. 23

#pragma unroll 1
  for (; tl < p.ntile; tl += gridDim.x) {
    cp_async_wait<0>();
    __syncthreads();
    const int s0 = (tl % p.ntile_s) * PSSTEP, i0 = (tl / p.ntile_s) * 2;
    if (tid < PNTOK) {
      const int t = tid;
      const bool ok = mk != 0;
      smask[t] = ok;
      if (!ok) {
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) sts128(sdab + swz128(t, ch), make_uint4(0, 0, 0, 0));
      }
    }
    mk = fetch(tl + gridDim.x);
    if (piece < PNCH) {
      float lg[8], lb[8];
      const float4 g0 = *reinterpret_cast<const float4*>(sgb + piece * 8), g1 = *reinterpret_cast<const float4*>(sgb + piece * 8 + 4);
      const float4 b0 = *reinterpret_cast<const float4*>(sgb + PCM + piece * 8), b1 = *reinterpret_cast<const float4*>(sgb + PCM + piece * 8 + 4);
      lg[0] = g0.x; lg[1] = g0.y; lg[2] = g0.z; lg[3] = g0.w; lg[4] = g1.x; lg[5] = g1.y; lg[6] = g1.z; lg[7] = g1.w;
      lb[0] = b0.x; lb[1] = b0.y; lb[2] = b0.z; lb[3] = b0.w; lb[4] = b1.x; lb[5] = b1.y; lb[6] = b1.z; lb[7] = b1.w;
#pragma unroll 4
      for (int it = 0; it < 16; ++it) {
        const int t = warp * 16 + it;
        const int s = s0 + (t >> 1), i = i0 + (t & 1);
        const bool ok = (s < p.S) & (i < p.L);
        const uint4 raw = lds128(sx + swzn<PNCH>(t, piece));
        const float2 st = ok ? sst[t] : make_float2(0.f, 1.f);
        const float x[8] = {bf16lo(raw.x), bf16hi(raw.x), bf16lo(raw.y), bf16hi(raw.y), bf16lo(raw.z), bf16hi(raw.z), bf16lo(raw.w), bf16hi(raw.w)};
        uint4 y = make_uint4(0, 0, 0, 0);
        if (ok) {
          y.x = pack_bf16(fmaf((x[0] - st.x) * st.y, lg[0], lb[0]), fmaf((x[1] - st.x) * st.y, lg[1], lb[1]));
          y.y = pack_bf16(fmaf((x[2] - st.x) * st.y, lg[2], lb[2]), fmaf((x[3] - st.x) * st.y, lg[3], lb[3]));
          y.z = pack_bf16(fmaf((x[4] - st.x) * st.y, lg[4], lb[4]), fmaf((x[5] - st.x) * st.y, lg[5], lb[5]));
          y.w = pack_bf16(fmaf((x[6] - st.x) * st.y, lg[6], lb[6]), fmaf((x[7] - st.x) * st.y, lg[7], lb[7]));
        }
        sts128(sy + swzn<PNCH>(t, piece), y);
      }
    }
    __syncthreads();
    float acc[PCM / 8][4];
#pragma unroll
    for (int nt = 0; nt < PCM / 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t af[4];
      ldsm_x4(af, sdab + swz128(warp * 16 + (lane & 15), 2 * ks + (lane >> 4)));
#pragma unroll
      for (int np = 0; np < PCM / 16; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, sw + swzn<PNCH>(16 * ks + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * np + (lane >> 4)));
        mma16816(acc[2 * np], af, bf[0], bf[1]);
        mma16816(acc[2 * np + 1], af, bf[2], bf[3]);
      }
    }
    {
      const int r0 = warp * 16 + gq, r1 = r0 + 8;
      const int sA = s0 + (r0 >> 1), iA = i0 + (r0 & 1), sB = s0 + (r1 >> 1), iB = i0 + (r1 & 1);
      const bool okA = (sA < p.S) & (iA < p.L), okB = (sB < p.S) & (iB < p.L);
      const float2 stA = okA ? sst[r0] : make_float2(0.f, 1.f);
      const float2 stB = okB ? sst[r1] : make_float2(0.f, 1.f);
      float s1A = 0.f, s2A = 0.f, s1B = 0.f, s2B = 0.f;
#pragma unroll
      for (int nt = 0; nt < PCM / 8; ++nt) {
        const int col = nt * 8 + 2 * q;
        const float2 gm = *reinterpret_cast<const float2*>(sgb + col);
        const uint32_t xa = lds32(sx + swzn<PNCH>(r0, col >> 3) + (col & 7) * 2), xb = lds32(sx + swzn<PNCH>(r1, col >> 3) + (col & 7) * 2);
        const float h0 = (bf16lo(xa) - stA.x) * stA.y, h1 = (bf16hi(xa) - stA.x) * stA.y, h2 = (bf16lo(xb) - stB.x) * stB.y, h3 = (bf16hi(xb) - stB.x) * stB.y;
        const float da0 = acc[nt][0] * gm.x, da1 = acc[nt][1] * gm.y, db0 = acc[nt][2] * gm.x, db1 = acc[nt][3] * gm.y;
        s1A += da0 + da1; s2A = fmaf(da0, h0, fmaf(da1, h1, s2A));
        s1B += db0 + db1; s2B = fmaf(db0, h2, fmaf(db1, h3, s2B));
      }
      s1A += __shfl_xor_sync(0xffffffffu, s1A, 1); s1A += __shfl_xor_sync(0xffffffffu, s1A, 2);
      s2A += __shfl_xor_sync(0xffffffffu, s2A, 1); s2A += __shfl_xor_sync(0xffffffffu, s2A, 2);
      s1B += __shfl_xor_sync(0xffffffffu, s1B, 1); s1B += __shfl_xor_sync(0xffffffffu, s1B, 2);
      s2B += __shfl_xor_sync(0xffffffffu, s2B, 1); s2B += __shfl_xor_sync(0xffffffffu, s2B, 2);
      const float m1A = s1A * (1.f / PCM), m2A = s2A * (1.f / PCM), m1B = s1B * (1.f / PCM), m2B = s2B * (1.f / PCM);
      float* wr = sred + warp * 2 * PCM;
#pragma unroll
      for (int nt = 0; nt < PCM / 8; ++nt) {
        const int col = nt * 8 + 2 * q;
        const float2 gm = *reinterpret_cast<const float2*>(sgb + col);
        const uint32_t xa = lds32(sx + swzn<PNCH>(r0, col >> 3) + (col & 7) * 2), xb = lds32(sx + swzn<PNCH>(r1, col >> 3) + (col & 7) * 2);
        const float h0 = (bf16lo(xa) - stA.x) * stA.y, h1 = (bf16hi(xa) - stA.x) * stA.y, h2 = (bf16lo(xb) - stB.x) * stB.y, h3 = (bf16hi(xb) - stB.x) * stB.y;
        const float dxa0 = stA.y * (acc[nt][0] * gm.x - m1A - h0 * m2A), dxa1 = stA.y * (acc[nt][1] * gm.y - m1A - h1 * m2A);
        const float dxb0 = stB.y * (acc[nt][2] * gm.x - m1B - h2 * m2B), dxb1 = stB.y * (acc[nt][3] * gm.y - m1B - h3 * m2B);
        sts32(sx + swzn<PNCH>(r0, col >> 3) + (col & 7) * 2, pack_bf16(dxa0, dxa1));
        sts32(sx + swzn<PNCH>(r1, col >> 3) + (col & 7) * 2, pack_bf16(dxb0, dxb1));
        float gA = acc[nt][0] * h0 + acc[nt][2] * h2, gB = acc[nt][1] * h1 + acc[nt][3] * h3;
        float bA = acc[nt][0] + acc[nt][2], bB = acc[nt][1] + acc[nt][3];
        gA += __shfl_xor_sync(0xffffffffu, gA, 4); gA += __shfl_xor_sync(0xffffffffu, gA, 8); gA += __shfl_xor_sync(0xffffffffu, gA, 16);
        gB += __shfl_xor_sync(0xffffffffu, gB, 4); gB += __shfl_xor_sync(0xffffffffu, gB, 8); gB += __shfl_xor_sync(0xffffffffu, gB, 16);
        bA += __shfl_xor_sync(0xffffffffu, bA, 4); bA += __shfl_xor_sync(0xffffffffu, bA, 8); bA += __shfl_xor_sync(0xffffffffu, bA, 16);
        bB += __shfl_xor_sync(0xffffffffu, bB, 4); bB += __shfl_xor_sync(0xffffffffu, bB, 8); bB += __shfl_xor_sync(0xffffffffu, bB, 16);
        if (gq == 0) { wr[col] += gA; wr[col + 1] += gB; wr[PCM + col] += bA; wr[PCM + col + 1] += bB; }
      }
    }
#pragma unroll
    for (int ks = 0; ks < PNTOK / 16; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4_t(af[mt], sdab + swz128(16 * ks + (lane & 7) + ((lane >> 4) << 3), 4 * wm + 2 * mt + ((lane >> 3) & 1)));
#pragma unroll
      for (int np = 0; np < PCM / (16 * PWN); ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, sy + swzn<PNCH>(16 * ks + (lane & 7) + (((lane >> 3) & 1) << 3), wn * (PCM / (8 * PWN)) + 2 * np + (lane >> 4)));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(aw[mt][2 * np], af[mt], bf[0], bf[1]);
          mma16816(aw[mt][2 * np + 1], af[mt], bf[2], bf[3]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < PNTOK * PNCH / PNTHR; ++it) {
      const int v = it * PNTHR + tid, ch = v % PNCH, t = v / PNCH;
      const int s = s0 + (t >> 1), i = i0 + (t & 1);
      if ((s < p.S) & (i < p.L)) stg128(p.dm + ((long)s * p.L + i) * PCM + ch * 8, lds128(sx + swzn<PNCH>(t, ch)));
    }
    __syncthreads();
    const int nx1 = tl + gridDim.x;
    if (nx1 < p.ntile) pb192_load(p, sdab, sx, sst0, nx1, tid);
    cp_async_commit();
  }
  cp_async_wait<0>();
  float* part = p.part + (long)blockIdx.x * PPW;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < PCM / (8 * PWN); ++nt) {
      const int r0 = wm * 32 + mt * 16 + gq, col = wn * (PCM / PWN) + nt * 8 + 2 * q;
      stg64(part + (long)r0 * PCM + col, make_float2(aw[mt][nt][0], aw[mt][nt][1]));
      stg64(part + (long)(r0 + 8) * PCM + col, make_float2(aw[mt][nt][2], aw[mt][nt][3]));
    }
  __syncthreads();
  for (int col = tid; col < 2 * PCM; col += PNTHR) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < PNWARP; ++w) a += sred[w * 2 * PCM + col];
    part[64 * PCM + col] = a;
  }
}

template <typename TOut> __global__ void __launch_bounds__(256) reduce_rows_kernel(const float* __restrict__ in, TOut* __restrict__ out, int R, long W) {
  __shared__ float4 red[8][32];
  const long c = ((long)blockIdx.x * 32 + threadIdx.x) * 4;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c < W) {
#pragma unroll 4
    for (int r = threadIdx.y; r < R; r += 8) {
      const float4 v = *reinterpret_cast<const float4*>(in + (long)r * W + c);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
  }
  red[threadIdx.y][threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.y == 0 && c < W) {
    float4 t = red[0][threadIdx.x];
#pragma unroll
    for (int k = 1; k < 8; ++k) { t.x += red[k][threadIdx.x].x; t.y += red[k][threadIdx.x].y; t.z += red[k][threadIdx.x].z; t.w += red[k][threadIdx.x].w; }
    if constexpr (std::is_same<TOut, float>::value) *reinterpret_cast<float4*>(out + c) = t;
    else *reinterpret_cast<uint2*>(out + c) = make_uint2(pack_bf16(t.x, t.y), pack_bf16(t.z, t.w));
  }
}
}  // namespace opm80x

// as ops.cu's dgrad at d_pair 448: the 64-pair CTA (BI 2), 32-row Wo chunks
void dgrad_x(torch::Tensor dz, torch::Tensor norm, double norm_const, torch::Tensor wo, torch::Tensor dO, torch::Tensor dzn, torch::Tensor dbo_part, int64_t norm_first,
             double norm_min, double norm_add) {
  check_bf16(dz, "dz"); check_bf16(wo, "wo"); check_bf16(dO, "dO"); check_bf16(dzn, "dzn"); check_f32(dbo_part, "dbo_part");
  const int L = (int)dz.size(0), CZ = (int)dz.size(2);
  TORCH_CHECK(CZ == 448, "dgrad_x: d_pair 448");
  TORCH_CHECK(dz.dim() == 3 && dz.size(1) == L && dO.size(0) == (int64_t)L * 32 && dO.size(1) == (int64_t)L * 32 && dzn.sizes() == dz.sizes(), "dz / dO / dzn shapes");
  const int gx = (L + 31) / 32, gy = (L + 1) / 2;
  TORCH_CHECK(dbo_part.numel() == (int64_t)gx * gy * CZ, "dbo_part: [gx * gy, CZ]");
  TORCH_CHECK(norm.numel() == 0 || (norm.is_cuda() && norm.scalar_type() == at::kFloat && norm.is_contiguous() && norm.numel() == (int64_t)L * L), "norm: fp32 [L, L]");
  const at::cuda::CUDAGuard guard(dz.device());
  opm80::DgradParams p;
  p.dz = ptr<__nv_bfloat16>(dz); p.norm = norm.numel() ? norm.data_ptr<float>() : nullptr; p.wo = ptr<__nv_bfloat16>(wo);
  p.dO = reinterpret_cast<__nv_bfloat16*>(dO.data_ptr()); p.dzn = reinterpret_cast<__nv_bfloat16*>(dzn.data_ptr()); p.dbo_part = dbo_part.data_ptr<float>();
  p.ldo = dO.stride(0); p.L = L; p.norm_const = (float)norm_const; p.norm_first = (int)norm_first;
  p.norm_min = (float)norm_min; p.norm_add = (float)norm_add;
  using C = opm80::DgCfg<448, 2, 1, 2, 32>;
  auto st = at::cuda::getCurrentCUDAStream();
  raise_smem(opm80::opm_dgrad_kernel<448, 2, 1, 2, 32>, C::SMEM);
  dim3 grid(gx, gy);
  opm80::opm_dgrad_kernel<448, 2, 1, 2, 32><<<grid, C::NTHR, C::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// as ops.cu's dwo at d_pair 448: the shipped kernel on the three 128-row z tiles, the 64-row tail kernel on z 384 .. 447
void dwo_x(torch::Tensor dzn, torch::Tensor O, torch::Tensor part, int64_t i_per) {
  check_bf16(dzn, "dzn"); check_bf16(O, "O"); check_f32(part, "part");
  const int L = (int)dzn.size(0), CZ = (int)dzn.size(2);
  TORCH_CHECK(CZ == 448 && O.size(0) == (int64_t)L * 32, "dwo_x: d_pair 448");
  const int splits = (int)((L + i_per - 1) / i_per);
  TORCH_CHECK(part.numel() == (int64_t)splits * CZ * 1024, "part: [splits, CZ, 1024]");
  const at::cuda::CUDAGuard guard(dzn.device());
  opm80::DwoParams p;
  p.dzn = ptr<__nv_bfloat16>(dzn); p.O = ptr<__nv_bfloat16>(O); p.part = part.data_ptr<float>(); p.ldo = O.stride(0); p.L = L; p.CZ = CZ; p.i_per = (int)i_per;
  auto st = at::cuda::getCurrentCUDAStream();
  raise_smem(opm80::opm_dwo_kernel<2, 2, 2>, opm80::DwoCfgT<2, 2>::SMEM);
  opm80::opm_dwo_kernel<2, 2, 2><<<dim3(8, 3, splits), 256, opm80::DwoCfgT<2, 2>::SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  constexpr int tail_smem = 3 * (32 * 128 + 8192);
  raise_smem(opm80x::opm_dwo_z64_kernel<3, 2>, tail_smem);
  opm80x::opm_dwo_z64_kernel<3, 2><<<dim3(8, 1, splits), 256, tail_smem, st>>>(p, 384);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// as ops.cu's prologue_bwd at d_msa 192 (one tile buffer, one CTA per SM)
void prologue_bwd_x(torch::Tensor dA, torch::Tensor dB, torch::Tensor m, torch::Tensor stats, torch::Tensor mask, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wl,
                    torch::Tensor wr, torch::Tensor dm, torch::Tensor part) {
  check_bf16(dA, "dA"); check_bf16(dB, "dB"); check_bf16(m, "m"); check_bf16(dm, "dm"); check_bf16(wl, "wl"); check_bf16(wr, "wr");
  check_f32(stats, "stats"); check_f32(lnw, "lnw"); check_f32(lnb, "lnb"); check_f32(part, "part");
  const int S = (int)m.size(0), L = (int)m.size(1), CM = (int)m.size(2);
  TORCH_CHECK(CM == 192, "prologue_bwd_x: d_msa 192");
  TORCH_CHECK(dA.dim() == 2 && dA.size(0) >= S && dA.size(1) == (int64_t)L * 32 && dB.sizes() == dA.sizes() && dm.sizes() == m.sizes(), "dA / dB / dm shapes");
  TORCH_CHECK(mask.numel() == 0 || (mask.is_cuda() && mask.scalar_type() == at::kByte && mask.is_contiguous() && mask.numel() == (int64_t)S * L), "mask: uint8 [S, L]");
  const int ntile_s = (S + opm80x::PSSTEP - 1) / opm80x::PSSTEP, ntile = ntile_s * ((L + 1) / 2);
  const int nblk = (int)part.size(0);
  TORCH_CHECK(part.dim() == 2 && part.size(1) == 66 * CM && nblk >= 1 && nblk <= ntile, "part: [nblk <= tiles, 66 CM]");
  const at::cuda::CUDAGuard guard(m.device());
  opm80::PbParams p;
  p.dA = ptr<__nv_bfloat16>(dA); p.dB = ptr<__nv_bfloat16>(dB); p.m = ptr<__nv_bfloat16>(m); p.stats = reinterpret_cast<const float2*>(stats.data_ptr());
  p.mask = mask.numel() ? reinterpret_cast<const uint8_t*>(mask.data_ptr()) : nullptr; p.lnw = lnw.data_ptr<float>(); p.lnb = lnb.data_ptr<float>();
  p.wl = ptr<__nv_bfloat16>(wl); p.wr = ptr<__nv_bfloat16>(wr); p.dm = reinterpret_cast<__nv_bfloat16*>(dm.data_ptr()); p.part = part.data_ptr<float>();
  p.ldd = dA.stride(0); p.S = S; p.L = L; p.ntile_s = ntile_s; p.ntile = ntile;
  auto st = at::cuda::getCurrentCUDAStream();
  raise_smem(opm80x::opm_prologue_bwd_192_kernel, opm80x::PSMEM);
  opm80x::opm_prologue_bwd_192_kernel<<<nblk, opm80x::PNTHR, opm80x::PSMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// as ops.cu's reduce_rows: in fp32 [R, W] -> out [W] (fp32 or bf16), the rows summed in order
void reduce_rows_x(torch::Tensor in, torch::Tensor out) {
  check_f32(in, "in");
  TORCH_CHECK(in.dim() == 2 && in.size(1) % 4 == 0 && out.is_cuda() && out.is_contiguous() && out.numel() == in.size(1), "reduce_rows: [R, W] -> [W], W a multiple of 4");
  const int R = (int)in.size(0);
  const long W = in.size(1);
  const at::cuda::CUDAGuard guard(in.device());
  const long blocks = (W / 4 + 31) / 32;
  const dim3 thr(32, 8);
  auto st = at::cuda::getCurrentCUDAStream();
  if (out.scalar_type() == at::kFloat) opm80x::reduce_rows_kernel<float><<<blocks, thr, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>(), R, W);
  else if (out.scalar_type() == at::kBFloat16) opm80x::reduce_rows_kernel<__nv_bfloat16><<<blocks, thr, 0, st>>>(in.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), R, W);
  else TORCH_CHECK(false, "reduce_rows: out must be fp32 or bf16");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("prologue_x", &prologue_x);
  mod.def("epilogue_x", &epilogue_x);
  mod.def("dgrad_x", &dgrad_x);
  mod.def("dwo_x", &dwo_x);
  mod.def("prologue_bwd_x", &prologue_bwd_x);
  mod.def("reduce_rows_x", &reduce_rows_x);
}
