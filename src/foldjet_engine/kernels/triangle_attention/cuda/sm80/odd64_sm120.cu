// odd64_sm120.cu -- the RTX 5090 (sm_120a) inference launchers of the triangle-attention kernels at the odd multiples of 64 (L = 64, 192,
// 320, ...).  Built for sm_120a only; it includes the shared sm_80 headers as they are and adds instantiations and launchers, so the A100
// extensions keep their sources, keys and code.
//
// Nothing around the attention core knows the length beyond L % 32 (the row kernels walk tokens, the fused front / back walk 32- / 16-token
// tiles inside a pair row), so the whole-pair call of the 128-multiples serves these lengths once the core does.  The core is the
// register-resident schedule (attn_rf_fwd_sm80.cuh) or the tiled one (attn_fwd_sm80.cuh) with 64-query tiles: L / 64 whole query tiles,
// L / 32 whole key slots, no padding and no tail tile.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <cublasLt.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>

#include "attn_fwd_sm80.cuh"
#include "rows_sm80.cuh"
#include "attn_rf_fwd_sm80.cuh"
#include "fused_sm80.cuh"
#include "../../../_sm_count.cuh"

namespace {

using bf = __nv_bfloat16;

template <class G>
void launch_rf(const a100::AttnParams& p, int z, double scl, const at::TensorOptions& opts) {
  static_assert(G::SMEM <= 101376, "the RTX 5090's 99 KB of dynamic shared memory per block");
  static_assert(G::BM == 64, "64-query tiles");
  const at::Tensor fix = at::empty({a100::rf_fix_ints<G>(p.L, z * p.H)}, opts.dtype(at::kInt));
  const cudaError_t err = a100::attn_rf_launch<G>(p, z, scl, fix.data_ptr<int>(), at::cuda::getCurrentCUDAStream(), mw::sm_count());
  C10_CUDA_CHECK(err);
}

template <class G>
void launch_tiled(const a100::AttnParams& p, int z) {
  static_assert(G::SMEM <= 101376, "the RTX 5090's 99 KB of dynamic shared memory per block");
  static_assert(G::BM == 64, "64-query tiles");
  static bool set[64] = {};
  const int dev = at::cuda::current_device() & 63;
  if (!set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(a100::attn_fwd_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM));
    set[dev] = true;
  }
  const dim3 grid(p.L / G::BM, p.L / G::R, z * p.H);
  a100::attn_fwd_kernel<G><<<grid, G::NTHR, G::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool GATE>
void launch_core(const a100::AttnParams& p, int z, int hd, double scl, int sched, const at::TensorOptions& opts) {
  using namespace a100;
  if (hd == 64) {
    switch (sched) {
      case 1: launch_rf<AttnRCfg<2, 2, 2, 2, GATE, 64, true>>(p, z, scl, opts); return;
      case 2: launch_rf<AttnRCfg<1, 2, 2, 2, GATE, 64, true>>(p, z, scl, opts); return;
      case 3: launch_rf<AttnRCfg<2, 1, 2, 2, GATE, 64, false>>(p, z, scl, opts); return;
      default: launch_rf<AttnRCfg<2, 1, 2, 2, GATE, 64, true>>(p, z, scl, opts); return;
    }
  }
  if (hd == 16) {
    if constexpr (!GATE) {
      switch (sched) {
        case 1: launch_rf<AttnRCfg<2, 1, 2, 4, false, 16, true>>(p, z, scl, opts); return;
        case 2: launch_rf<AttnRCfg<1, 2, 2, 4, false, 16, true>>(p, z, scl, opts); return;
        case 3: launch_rf<AttnRCfg<2, 2, 2, 3, false, 16, true>>(p, z, scl, opts); return;
        case 4: launch_rf<AttnRCfg<2, 2, 2, 4, false, 16, false>>(p, z, scl, opts); return;
        case 5: launch_rf<AttnRCfg<2, 4, 2, 3, false, 16, true>>(p, z, scl, opts); return;
        case 6: launch_rf<AttnRCfg<1, 4, 2, 4, false, 16, true>>(p, z, scl, opts); return;
        case 7: launch_rf<AttnRCfg<4, 2, 2, 3, false, 16, true>>(p, z, scl, opts); return;
        case 8: launch_rf<AttnRCfg<2, 2, 2, 6, false, 16, true>>(p, z, scl, opts); return;
        case 9: launch_rf<AttnRCfg<2, 2, 2, 2, false, 16, true>>(p, z, scl, opts); return;
        default: launch_rf<AttnRCfg<2, 2, 2, 4, false, 16, true>>(p, z, scl, opts); return;
      }
    }
    TORCH_CHECK(false, "odd64 core: the 16-channel heads have no gated form");
  }
  switch (sched) {
    case 1: launch_rf<AttnRCfg<2, 1, 2, 2, GATE, 32>>(p, z, scl, opts); return;
    case 2: launch_rf<AttnRCfg<1, 2, 2, 2, GATE, 32>>(p, z, scl, opts); return;
    case 3: launch_rf<AttnRCfg<2, 2, 2, 2, GATE, 32, true>>(p, z, scl, opts); return;
    case 4: launch_tiled<AttnCfg<2, 2, 64, 3, GATE, false, 64, true>>(p, z); return;
    case 5: launch_tiled<AttnCfg<2, 4, 32, 2, GATE, false, 64, true>>(p, z); return;
    case 6: launch_tiled<AttnCfg<4, 2, 32, 2, GATE, false, 64, true>>(p, z); return;
    case 7: launch_rf<AttnRCfg<1, 2, 2, 3, GATE, 32>>(p, z, scl, opts); return;
    case 8: launch_rf<AttnRCfg<2, 1, 2, 3, GATE, 32, true>>(p, z, scl, opts); return;
    default: launch_rf<AttnRCfg<2, 2, 2, 2, GATE, 32>>(p, z, scl, opts); return;
  }
}

void check_view(const torch::Tensor& t, int64_t T, int64_t ld, int64_t width, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, what, ": bf16 CUDA tensor");
  TORCH_CHECK(ld >= width && ld % 8 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, what, ": row stride / alignment");
  TORCH_CHECK((t.storage_offset() + (T - 1) * ld + width) * t.element_size() <= (int64_t)t.storage().nbytes(), what, ": tensor extents");
}

// The inference core at L % 128 == 64.  q / k / v token-major views [Z L L, ld*] (head h = columns [hd h, hd h + hd)), bias [Z, H, L, L] bf16
// (masked keys = bf16 min), key_mask [Z, L] bool / uint8 or empty (keys streamed up to each sample's last live one).  gate empty: out =
// softmax(scale q k^T + bias) v; else out = bf16(sigmoid(gate) bf16(that)), the output projection's operand.  scl = log2 e / sqrt(hd).
// sched: the geometry (0 = the measured one; others are A/B knobs).
void attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias, torch::Tensor gate, torch::Tensor out, int64_t L, int64_t H, int64_t Z, int64_t hd,
              int64_t ldq, int64_t ldk, int64_t ldv, int64_t ldgate, int64_t ldo, double scl, torch::Tensor key_mask, int64_t sched) {
  TORCH_CHECK(hd == 16 || hd == 32 || hd == 64, "odd64 attn_fwd: head dim 16, 32 or 64");
  TORCH_CHECK(L % 128 == 64 && Z >= 1 && H >= 1 && Z * H <= 65535 && L / 2 <= 65535, "odd64 attn_fwd: L an odd multiple of 64, grid");
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kBFloat16 && bias.is_contiguous() && bias.numel() == Z * H * L * L && reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16 == 0,
              "odd64 attn_fwd: bias [z, H, L, L] bf16 contiguous");
  const int64_t T = Z * L * L, W = H * hd;
  check_view(q, T, ldq, W, "odd64 attn_fwd q");
  check_view(k, T, ldk, W, "odd64 attn_fwd k");
  check_view(v, T, ldv, W, "odd64 attn_fwd v");
  check_view(out, T, ldo, W, "odd64 attn_fwd out");
  const bool gated = gate.numel() != 0;
  if (gated) check_view(gate, T, ldgate, W, "odd64 attn_fwd gate");
  const c10::cuda::CUDAGuard guard(q.device());
  a100::AttnParams p{};
  p.q = reinterpret_cast<const bf*>(q.data_ptr()); p.k = reinterpret_cast<const bf*>(k.data_ptr());
  p.v = reinterpret_cast<const bf*>(v.data_ptr()); p.bias = reinterpret_cast<const bf*>(bias.data_ptr());
  p.lse = nullptr;
  p.ldq = ldq; p.ldk = ldk; p.ldv = ldv; p.L = (int)L; p.H = (int)H; p.scl = (float)scl;
  if (gated) {
    p.out = nullptr; p.ldo = 0;
    p.gate = reinterpret_cast<const bf*>(gate.data_ptr()); p.aout = reinterpret_cast<bf*>(out.data_ptr()); p.ldgate = ldgate; p.ldao = ldo;
  } else {
    p.out = reinterpret_cast<bf*>(out.data_ptr()); p.ldo = ldo;
  }
  at::Tensor kt;
  if (key_mask.numel()) {
    TORCH_CHECK(key_mask.is_cuda() && key_mask.device() == q.device() && (key_mask.scalar_type() == at::kBool || key_mask.scalar_type() == at::kByte) &&
                key_mask.is_contiguous() && key_mask.numel() == Z * L, "odd64 attn_fwd: key_mask bool / uint8 [Z, L]");
    kt = at::empty({Z}, q.options().dtype(at::kInt));
    const cudaError_t err = a100::rf_key_tiles(reinterpret_cast<const uint8_t*>(key_mask.data_ptr()), kt.data_ptr<int>(), (int)Z, (int)L, at::cuda::getCurrentCUDAStream());
    C10_CUDA_CHECK(err);
    p.key_tiles = kt.data_ptr<int>();
  }
  if (gated) launch_core<true>(p, (int)Z, (int)hd, scl, (int)sched, q.options());
  else launch_core<false>(p, (int)Z, (int)hd, scl, (int)sched, q.options());
}

// ---- the fused front / back of d_pair 64 (rows_ops.cu's launchers at L % 64 == 0: the kernels tile 32 / 16 tokens inside a pair row)
template <class G, class Params>
void launch_fused(void (*kernel)(const Params), int smem, const Params& p) {
  static bool set[64] = {};
  const int dev = at::cuda::current_device() & 63;
  if (!set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set[dev] = true;
  }
  const unsigned grid = (unsigned)std::min<size_t>((size_t)(mw::sm_count() * G::MINB), (p.ntile + G::NW - 1) / G::NW);
  kernel<<<grid, G::NTHR, smem, at::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define FUSED_WIDTHS(DIN, DH, HDV, ...)                                                                          \
  if ((DIN) == 64 && (DH) == 64 && (HDV) == 32) { constexpr int kDIN = 64, kDH = 64, kHD = 32; __VA_ARGS__ }     \
  else if ((DIN) == 64 && (DH) == 128 && (HDV) == 32) { constexpr int kDIN = 64, kDH = 128, kHD = 32; __VA_ARGS__ } \
  else if ((DIN) == 128 && (DH) == 64 && (HDV) == 32) { constexpr int kDIN = 128, kDH = 64, kHD = 32; __VA_ARGS__ } \
  else if ((DIN) == 64 && (DH) == 64 && (HDV) == 16) { constexpr int kDIN = 64, kDH = 64, kHD = 16; __VA_ARGS__ }   \
  else { TORCH_CHECK(false, "odd64 fused kernels: d_pair 64 with hidden 64 / 128 or d_pair 128 with hidden 64"); }

// x [T, DIN] (module layout), w [4 DH + 8, DIN], bvec, mask [Z, L] uint8 or empty -> out [T, 4 DH], bias [Z, H, L, L]
void fused_front(torch::Tensor x, torch::Tensor w, torch::Tensor bvec, torch::Tensor mask, torch::Tensor out, torch::Tensor bias, int64_t L, int64_t transposed, double eps,
                 int64_t DIN, int64_t DH, int64_t hd) {
  const int64_t T = x.numel() / DIN, H = DH / hd, Z = T / (L * L);
  TORCH_CHECK(L % 64 == 0 && L >= 64 && T % (L * L) == 0 && T < (int64_t(1) << 31), "odd64 fused_front: L a multiple of 64");
  for (const torch::Tensor* t : {&x, &w, &out, &bias}) TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "odd64 fused_front: contiguous bf16 CUDA tensors");
  TORCH_CHECK(x.numel() == T * DIN && w.numel() == (4 * DH + 8) * DIN && out.numel() == T * 4 * DH && bias.numel() == T * H, "odd64 fused_front: shapes");
  TORCH_CHECK(bvec.scalar_type() == at::kFloat && bvec.is_contiguous() && bvec.numel() == 4 * DH + 8, "odd64 fused_front: bvec");
  TORCH_CHECK(!mask.numel() || (mask.scalar_type() == at::kByte && mask.is_contiguous() && mask.numel() == Z * L), "odd64 fused_front: mask [Z, L] uint8");
  const c10::cuda::CUDAGuard guard(x.device());
  a100::F1Params p{};
  p.x = reinterpret_cast<const bf*>(x.data_ptr()); p.w = reinterpret_cast<const bf*>(w.data_ptr()); p.bvec = bvec.data_ptr<float>();
  p.mask = mask.numel() ? mask.data_ptr<uint8_t>() : nullptr;
  p.out = reinterpret_cast<bf*>(out.data_ptr()); p.bias = reinterpret_cast<bf*>(bias.data_ptr()); p.lnst = nullptr; p.xh = nullptr;
  p.L = (int)L; p.transposed = (int)(transposed & 1); p.flip = (int)((transposed >> 1) & 1); p.eps = (float)eps; p.ntile = (size_t)(T / 32);
  FUSED_WIDTHS(DIN, DH, hd, {
    using G = a100::FusedCfg<kDIN, kDH, 8, 1, kHD>;
    launch_fused<G>(a100::fused_f1_kernel<G>, G::F1_SMEM, p);
  })
}

// o [T, DH], g [T, DH] (row stride g.stride(0)), wo [DIN, DH], res / out [T, DIN] (module layout, distinct)
void fused_back(torch::Tensor o, torch::Tensor g, torch::Tensor wo, torch::Tensor res, torch::Tensor out, int64_t L, int64_t transposed, int64_t DIN, int64_t DH, int64_t hd) {
  const int64_t T = o.size(0);
  TORCH_CHECK(L % 64 == 0 && T % (L * L) == 0 && T < (int64_t(1) << 31), "odd64 fused_back: L a multiple of 64");
  for (const torch::Tensor* t : {&o, &wo, &res, &out}) TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "odd64 fused_back: contiguous bf16 CUDA tensors");
  TORCH_CHECK(o.numel() == T * DH && wo.numel() == DIN * DH && res.numel() == T * DIN && out.numel() == T * DIN && res.data_ptr() != out.data_ptr(), "odd64 fused_back: shapes");
  TORCH_CHECK(g.is_cuda() && g.scalar_type() == at::kBFloat16 && g.dim() == 2 && g.size(0) == T && g.size(1) == DH && g.stride(1) == 1 && g.stride(0) % 8 == 0, "odd64 fused_back: g");
  const c10::cuda::CUDAGuard guard(o.device());
  a100::F3Params p{};
  p.o = reinterpret_cast<const bf*>(o.data_ptr()); p.g = reinterpret_cast<const bf*>(g.data_ptr()); p.ldg = g.stride(0);
  p.wo = reinterpret_cast<const bf*>(wo.data_ptr()); p.res = reinterpret_cast<const bf*>(res.data_ptr()); p.out = reinterpret_cast<bf*>(out.data_ptr());
  p.ds = nullptr; p.L = (int)L; p.transposed = (int)transposed; p.ntile = (size_t)(T / 16);
  FUSED_WIDTHS(DIN, DH, hd, {
    using G = a100::FusedCfg<kDIN, kDH, 8, 1, kHD>;
    launch_fused<G>(a100::fused_f3_kernel<G>, G::F3_SMEM, p);
  })
}

// ---- the rows engine's two streams around the GEMMs.  cuBLAS has no good "tn" kernel for these token counts (L^2 = an odd square times
// 4096: it falls to 32 x 32 wmma tiles at half rate), so the weights are stored [K, N] and both GEMMs run as "nn".

// xh [T, D] = the normalised input without constant columns (the LayerNorm shift is the front GEMM's bias), every width
void ln_rows(torch::Tensor x, torch::Tensor xh, int64_t D, int64_t L, int64_t transposed, double eps) {
  const int64_t T = x.numel() / D;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && xh.is_cuda() && xh.scalar_type() == at::kBFloat16 && xh.is_contiguous() && xh.numel() == T * D &&
              T % (L * L) == 0 && T < (int64_t(1) << 31), "odd64 ln_rows: x / xh [T, D] bf16 contiguous");
  const c10::cuda::CUDAGuard guard(x.device());
  a100::LnRowsParams p{};
  p.x = reinterpret_cast<const bf*>(x.data_ptr()); p.xh = reinterpret_cast<bf*>(xh.data_ptr()); p.stats = nullptr;
  p.T = (size_t)T; p.L = (int)L; p.transposed = (int)transposed; p.eps = (float)eps;
#define LN0(DD) case DD: { using S = a100::RowShape<DD>; \
    const unsigned grid = (unsigned)std::min<int64_t>((T + 8 * S::RPW - 1) / (8 * S::RPW), (int64_t)mw::sm_count() * 16); \
    a100::ln_rows_kernel<DD, 0><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(p); break; }
  switch (D) { LN0(64) LN0(128) LN0(192) LN0(256) LN0(320) LN0(384) LN0(448) LN0(512) default: TORCH_CHECK(false, "odd64 ln_rows: width"); }
#undef LN0
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct ResPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo;
  size_t ws = 0;
  bool ok = false;
};

// out = bf16(res + a wt) in the module's layout (rows_ops.cu's out_gemm_residual with wt [K, N]): a [T, K] in the attention frame, res / out
// [T, N].  false: cuBLASLt has no algorithm for it (the caller projects and adds separately).
bool out_gemm_residual(torch::Tensor a, torch::Tensor wt, torch::Tensor res, torch::Tensor out, int64_t L, int64_t transposed) {
  const int64_t T = a.size(0), K = a.size(1), N = wt.size(1);
  TORCH_CHECK(wt.size(0) == K && K % 8 == 0 && N % 8 == 0 && T % (L * L) == 0 && T < (int64_t(1) << 31), "odd64 out_gemm_residual: shapes");
  for (const torch::Tensor* t : {&a, &wt, &res, &out}) TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "odd64 out_gemm_residual: contiguous bf16 CUDA tensors");
  TORCH_CHECK(res.numel() == T * N && out.numel() == T * N && res.data_ptr() != out.data_ptr(), "odd64 out_gemm_residual: res / out");
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t Z = T / (L * L);
  const int64_t M = transposed ? L : T, batch = transposed ? L : 1;
  static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int>, ResPlan> plans;
  static std::mutex mu;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  ResPlan plan;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto key = std::make_tuple(M, N, K, L, (int)transposed);
    auto it = plans.find(key);
    if (it == plans.end()) {
      ResPlan p;
      // column-major: C^T (N x M) = wt^T a^T; wt [K, N] row-major is N x K column-major (no transpose), a [M, K] row-major is K x M
      cublasOperation_t o1 = CUBLAS_OP_N, o2 = CUBLAS_OP_N;
      const int32_t bc = (int32_t)batch;
      const int64_t a_stride = transposed ? L * K : 0, c_stride = transposed ? N : 0, c_ld = transposed ? L * N : N;
      bool good = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
      good = good && cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &o1, sizeof(o1)) == CUBLAS_STATUS_SUCCESS;
      good = good && cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &o2, sizeof(o2)) == CUBLAS_STATUS_SUCCESS;
      good = good && cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, N, K, N) == CUBLAS_STATUS_SUCCESS;
      good = good && cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS;
      good = good && cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, N, M, c_ld) == CUBLAS_STATUS_SUCCESS;
      if (good && transposed) {
        const int64_t zero = 0;
        for (cublasLtMatrixLayout_t l : {p.la, p.lb, p.lc}) good = good && cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS;
        good = good && cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &zero, sizeof(zero)) == CUBLAS_STATUS_SUCCESS;
        good = good && cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &a_stride, sizeof(a_stride)) == CUBLAS_STATUS_SUCCESS;
        good = good && cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &c_stride, sizeof(c_stride)) == CUBLAS_STATUS_SUCCESS;
      }
      if (good) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t maxws = 32u << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof(maxws));
        cublasLtMatmulHeuristicResult_t hr;
        int found = 0;
        good = cublasLtMatmulAlgoGetHeuristic(handle, p.op, p.la, p.lb, p.lc, p.lc, pref, 1, &hr, &found) == CUBLAS_STATUS_SUCCESS && found > 0 && hr.state == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulPreferenceDestroy(pref);
        if (good) { p.algo = hr.algo; p.ws = hr.workspaceSize; }
      }
      p.ok = good;
      it = plans.emplace(key, p).first;
    }
    plan = it->second;
  }
  if (!plan.ok) return false;
  at::Tensor ws;
  if (plan.ws) ws = at::empty({(int64_t)plan.ws}, a.options().dtype(at::kByte));
  const float alpha = 1.f, beta = 1.f;
  const int64_t calls = transposed ? Z : 1;
  for (int64_t z = 0; z < calls; ++z) {
    const int64_t off = z * L * L;
    const bf* ap = reinterpret_cast<const bf*>(a.data_ptr()) + off * K;
    const bf* cp = reinterpret_cast<const bf*>(res.data_ptr()) + off * N;
    bf* dp = reinterpret_cast<bf*>(out.data_ptr()) + off * N;
    cublasStatus_t st = cublasLtMatmul(handle, plan.op, &alpha, wt.data_ptr(), plan.la, ap, plan.lb, &beta, cp, plan.lc, dp, plan.lc, &plan.algo, plan.ws ? ws.data_ptr() : nullptr, plan.ws,
                                       at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "odd64 out_gemm_residual: cublasLtMatmul failed (", (int)st, ")");
  }
  return true;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attn_fwd", &attn_fwd);
  m.def("fused_front", &fused_front);
  m.def("fused_back", &fused_back);
  m.def("ln_rows", &ln_rows);
  m.def("out_gemm_residual", &out_gemm_residual);
}
