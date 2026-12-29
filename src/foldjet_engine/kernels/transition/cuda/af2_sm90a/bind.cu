// Torch bindings of the sm_90a AlphaFold 2 pair-transition kernels (af2_90.cuh).  One extension for every build of the engine: the
// kernels are instantiated per tile width and picked at run time, so D / hidden are run-time arguments.
//
// Tensor maps are cached on (pointer, dims, box, dtype): 128 opaque bytes valid for one base pointer, so weights encode once and
// activations re-encode per call (host work only; the maps travel by value in the kernel parameters, which is what CUDA graphs capture).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <map>
#include <mutex>
#include <stdexcept>

#include "af2_90.cuh"

using namespace tr90;
using namespace tr90::af2;

namespace {

using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    if (e != cudaSuccess || p == nullptr) throw std::runtime_error("cuTensorMapEncodeTiled unavailable: the driver predates TMA");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}

void expect(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("transition af2 sm90a: ") + what);
}

bool is_bf16(const torch::Tensor& t) { return t.scalar_type() == torch::kBFloat16; }

// 2-D row-major [rows][cols] bf16 tensor, box = [64 columns][box_rows], 128 B swizzle (K-major MMA operand slabs).
const CUtensorMap& slab_map(const torch::Tensor& t, int box_rows) {
  using Key = std::array<uint64_t, 4>;
  static std::map<Key, CUtensorMap> cache;
  static std::mutex lock;
  const uint64_t rows = t.size(0), cols = t.size(1);
  const Key key{reinterpret_cast<uint64_t>(t.data_ptr()), rows, cols, (uint64_t)box_rows};
  std::lock_guard<std::mutex> guard(lock);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t elem[2] = {1, 1};
  // cuTensorMapEncodeTiled is a driver call and needs a current context; the autograd engine's backward thread may have none
  // (CUDA_ERROR_INVALID_CONTEXT) when every tensor comes from the caching allocator's pool.
  if (cudaSetDevice(t.get_device()) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed before cuTensorMapEncodeTiled");
  CUresult r = encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, elem,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed");
  return cache.emplace(key, map).first->second;
}

int sm_count() {
  static std::map<int, int> cache;
  static std::mutex lock;
  int dev = 0;
  cudaGetDevice(&dev);
  std::lock_guard<std::mutex> guard(lock);
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second;
  int n = 0;
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return cache.emplace(dev, n).first->second;
}

template <typename K, typename... Args>
void launch_gemm_kernel(K kernel, int grid, int smem, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;      // the kernel waits (griddepcontrol.wait) before reading
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
  if (e != cudaSuccess) throw std::runtime_error(std::string("af2 GEMM kernel launch: ") + cudaGetErrorString(e));
}

template <typename K>
void optin(K kernel, int bytes) {
  cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) throw std::runtime_error(std::string("smem opt-in: ") + cudaGetErrorString(e));
}

template <typename T> const T* cp(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
template <typename T> T* mp(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

void check_act(const torch::Tensor& t, int64_t cols, const char* what) {
  expect(t.is_cuda() && t.dim() == 2 && t.size(1) == cols && t.is_contiguous() && is_bf16(t), what);
}

// Persistent grid: a tile width w costs ceil(tiles / SMs) waves of (w MMA columns + a fixed per-tile overhead of 32); pick the width
// with the least total.  Ties go to the wider tile.
int pick_bn(int64_t M, int64_t N) {
  const int64_t mtiles = (M + BM - 1) / BM;
  int best = 0;
  int64_t best_cost = 0;
  for (int w : {256, 192, 128, 64}) {
    if (N % w) continue;
    const int64_t tiles = mtiles * (N / w), waves = (tiles + sm_count() - 1) / sm_count();
    const int64_t cost = waves * (w + 32);
    if (!best || cost < best_cost) { best = w; best_cost = cost; }
  }
  if (!best) throw std::invalid_argument("transition af2 sm90a: the output width must be a multiple of 64");
  return best;
}

template <int BN, int MODE, bool BT, bool COLSUM = false>
void run_af2(const torch::Tensor& A, const torch::Tensor& B, const torch::Tensor* X, torch::Tensor& O, int64_t M, int64_t N, int64_t K,
             const float* bias, float* part = nullptr) {
  using C = Af2Cfg<BN, MODE, COLSUM>;
  static const bool ready = (optin(af2_gemm_kernel<BN, MODE, BT, COLSUM>, C::SMEM), true);
  (void)ready;
  const int64_t mtiles = (M + BM - 1) / BM, nt = N / C::NW;
  const int grid = (int)std::min<int64_t>(mtiles * nt, (int64_t)sm_count());
  const CUtensorMap& mx = slab_map(X ? *X : O, 64);
  launch_gemm_kernel(af2_gemm_kernel<BN, MODE, BT, COLSUM>, grid, C::SMEM, slab_map(A, BM), slab_map(B, BT ? 64 : BN), mx,
                     slab_map(O, 64), (int)M, (int)N, (int)K, bias, part);
}

// The persistent grid of `run_af2`: the caller needs it to size the column-sum partials ([2 * grid][N], one row per consumer
// warpgroup).
int af2_grid(int bn, int64_t M, int64_t N) {
  return (int)std::min<int64_t>(((M + BM - 1) / BM) * (N / bn), (int64_t)sm_count());
}

template <int MODE, bool BT, bool COLSUM = false>
void af2_bn(int bn, const torch::Tensor& A, const torch::Tensor& B, const torch::Tensor* X, torch::Tensor& O, int64_t M, int64_t N,
            int64_t K, const float* bias, float* part = nullptr) {
  switch (bn) {
    case 64: run_af2<64, MODE, BT, COLSUM>(A, B, X, O, M, N, K, bias, part); break;
    case 128: run_af2<128, MODE, BT, COLSUM>(A, B, X, O, M, N, K, bias, part); break;
    case 192: run_af2<192, MODE, BT, COLSUM>(A, B, X, O, M, N, K, bias, part); break;
    case 256: run_af2<256, MODE, BT, COLSUM>(A, B, X, O, M, N, K, bias, part); break;
    default: throw std::invalid_argument("transition af2 sm90a: unsupported tile width");
  }
}

template <typename T, int PER>
void run_ln_fwd(const torch::Tensor& x, const torch::Tensor& g, const torch::Tensor& b, torch::Tensor& xn, torch::Tensor& rstd,
                torch::Tensor& c1, double eps, bool save) {
  const int64_t M = x.size(0), D = x.size(1);
  ln_fwd_kernel<T, PER><<<(M + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      cp<T>(x), g.data_ptr<float>(), b.data_ptr<float>(), mp<T>(xn), rstd.data_ptr<float>(), c1.data_ptr<float>(), (int)M, (int)D,
      (float)eps, save ? 1 : 0);
}

template <typename T, int PER>
void run_ln_bwd(const torch::Tensor& dxn, const torch::Tensor& x, const torch::Tensor& dy, const torch::Tensor& rstd,
                const torch::Tensor& c1, const torch::Tensor& g, torch::Tensor& dx, torch::Tensor& pdg, torch::Tensor& pdb, int grid) {
  ln_bwd_kernel<T, PER><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      cp<T>(dxn), cp<T>(x), cp<T>(dy), rstd.data_ptr<float>(), c1.data_ptr<float>(), g.data_ptr<float>(), mp<T>(dx),
      pdg.data_ptr<float>(), pdb.data_ptr<float>(), (int)x.size(0), (int)x.size(1));
}

// The same, for a forward that returned the update alone: no residual term, so no dy operand.
template <typename T, int PER>
void run_ln_bwd_update(const torch::Tensor& dxn, const torch::Tensor& x, const torch::Tensor& rstd, const torch::Tensor& c1,
                       const torch::Tensor& g, torch::Tensor& dx, torch::Tensor& pdg, torch::Tensor& pdb, int grid) {
  ln_bwd_update_kernel<T, PER><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      cp<T>(dxn), cp<T>(x), rstd.data_ptr<float>(), c1.data_ptr<float>(), g.data_ptr<float>(), mp<T>(dx),
      pdg.data_ptr<float>(), pdb.data_ptr<float>(), (int)x.size(0), (int)x.size(1));
}

#define PER_SWITCH(PER_EXPR, FN, ...)                                                                   \
  switch (PER_EXPR) {                                                                                   \
    case 2: FN<__nv_bfloat16, 2>(__VA_ARGS__); break;                                                   \
    case 4: FN<__nv_bfloat16, 4>(__VA_ARGS__); break;                                                   \
    case 6: FN<__nv_bfloat16, 6>(__VA_ARGS__); break;                                                   \
    case 8: FN<__nv_bfloat16, 8>(__VA_ARGS__); break;                                                   \
    case 12: FN<__nv_bfloat16, 12>(__VA_ARGS__); break;                                                 \
    case 16: FN<__nv_bfloat16, 16>(__VA_ARGS__); break;                                                 \
    case 24: FN<__nv_bfloat16, 24>(__VA_ARGS__); break;                                                 \
    case 32: FN<__nv_bfloat16, 32>(__VA_ARGS__); break;                                                 \
    default: throw std::invalid_argument("transition af2 sm90a: unsupported width for the row kernels"); \
  }

// Fixed-order sum of [G, N] fp32 partials -> fp32 [N].
torch::Tensor reduce_partials(const torch::Tensor& part) {
  const int64_t G = part.size(0), N = part.size(1);
  auto out = torch::empty({N}, part.options());
  colsum_reduce_kernel<<<(unsigned)((N + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      part.data_ptr<float>(), out.data_ptr<float>(), (int)G, (int)N);
  return out;
}

// Column sums of a bf16 [M, N] tensor, fp32 [N] (per-CTA partials then a fixed-order reduce: a replay is bit-identical).  The pass
// is latency bound, so it takes four CTAs per SM: every thread holds 8 columns and reads them 16 bytes at a time.
torch::Tensor colsum(const torch::Tensor& src) {
  const int64_t M = src.size(0), N = src.size(1);
  auto out = torch::empty({N}, src.options().dtype(torch::kFloat32));
  if (M == 0) return out.zero_();
  expect(N % 8 == 0 && N <= 2048, "a column sum needs a width that is a multiple of 8, at most 2048");
  const int slots = 256 / (int)(N / 8);
  const int gx = (int)std::max<int64_t>(1, std::min<int64_t>((M + slots - 1) / slots, 4 * sm_count()));
  auto part = torch::empty({gx, N}, out.options());
  colsum_kernel<<<(unsigned)gx, 256, 0, at::cuda::getCurrentCUDAStream()>>>(cp<__nv_bfloat16>(src), part.data_ptr<float>(), (int)M,
                                                                           (int)N);
  return reduce_partials(part);
}

}  // namespace

// x [M, D]; gamma / beta fp32 [D]. Returns (xn, rstd, c1); rstd / c1 are 1-element placeholders unless `save`.
std::vector<torch::Tensor> ln_fwd(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps, bool save) {
  const int64_t M = x.size(0), D = x.size(1);
  check_act(x, D, "x must be contiguous bf16 [M, D]");
  expect(D % 64 == 0 && D <= 1024, "D must be a multiple of 64, at most 1024");
  expect(gamma.scalar_type() == torch::kFloat32 && beta.scalar_type() == torch::kFloat32 && gamma.numel() == D && beta.numel() == D,
         "gamma / beta must be fp32 [D]");
  auto xn = torch::empty_like(x);
  auto f32 = x.options().dtype(torch::kFloat32);
  auto rstd = torch::empty({save ? M : 1}, f32), c1 = torch::empty({save ? M : 1}, f32);
  if (M > 0) PER_SWITCH((int)(D / 32), run_ln_fwd, x, gamma, beta, xn, rstd, c1, eps, save);
  return {xn, rstd, c1};
}

// h = relu(xn W1^T + b1); xn [M, D], w1 [HID, D], b1 fp32 [HID].  HID a multiple of 64.
torch::Tensor expand_relu(torch::Tensor xn, torch::Tensor w1, torch::Tensor b1) {
  const int64_t M = xn.size(0), D = xn.size(1), HID = w1.size(0);
  check_act(xn, D, "xn"); check_act(w1, D, "w1");
  expect(b1.scalar_type() == torch::kFloat32 && b1.numel() == HID && b1.is_contiguous(), "b1 must be fp32 [HID]");
  expect(HID % 64 == 0 && D % 64 == 0, "D and the hidden width must be multiples of 64");
  auto h = torch::empty({M, HID}, xn.options());
  if (M == 0) return h;
  af2_bn<A_RELU, false>(pick_bn(M, HID), xn, w1, nullptr, h, M, HID, D, b1.data_ptr<float>());
  return h;
}

// y = h W2^T + b2 + x; h [M, HID], w2 [D, HID], b2 fp32 [D], x [M, D].
torch::Tensor squeeze_res(torch::Tensor h, torch::Tensor w2, torch::Tensor b2, torch::Tensor x) {
  const int64_t M = h.size(0), HID = h.size(1), D = w2.size(0);
  check_act(h, HID, "h"); check_act(w2, HID, "w2"); check_act(x, D, "x");
  expect(b2.scalar_type() == torch::kFloat32 && b2.numel() == D && b2.is_contiguous(), "b2 must be fp32 [D]");
  expect(x.size(0) == M && HID % 64 == 0 && D % 64 == 0, "shapes");
  auto out = torch::empty_like(x);
  if (M == 0) return out;
  af2_bn<A_RES, false>(pick_bn(M, D), h, w2, &x, out, M, D, HID, b2.data_ptr<float>());
  return out;
}

// update = h W2^T + b2, the squeeze WITHOUT the residual (the opt-in `residual=False` forward): same epilogue as `squeeze_res`, same
// single rounding of the fp32 accumulator, no residual tile.  The caller holds the pair's residual stream itself, in fp32.
torch::Tensor squeeze_bias(torch::Tensor h, torch::Tensor w2, torch::Tensor b2) {
  const int64_t M = h.size(0), HID = h.size(1), D = w2.size(0);
  check_act(h, HID, "h"); check_act(w2, HID, "w2");
  expect(b2.scalar_type() == torch::kFloat32 && b2.numel() == D && b2.is_contiguous(), "b2 must be fp32 [D]");
  expect(HID % 64 == 0 && D % 64 == 0, "shapes");
  auto out = torch::empty({M, D}, h.options());
  if (M == 0) return out;
  af2_bn<A_BIAS, false>(pick_bn(M, D), h, w2, nullptr, out, M, D, HID, b2.data_ptr<float>());
  return out;
}

// dpre = (dy W2) * (h > 0); dy [M, D], w2 [D, HID] read as stored, h [M, HID] the forward's output.  Returns dpre [M, HID] and the
// [2 * grid, HID] fp32 column-sum partials of dpre -- db1 up to the caller's `reduce` -- which the epilogue accumulates as it goes,
// so dpre is never read back for the bias gradient.
std::vector<torch::Tensor> gate_relu(torch::Tensor dy, torch::Tensor w2, torch::Tensor h) {
  const int64_t M = dy.size(0), D = dy.size(1), HID = w2.size(1);
  check_act(dy, D, "dy"); check_act(w2, HID, "w2"); check_act(h, HID, "h");
  expect(w2.size(0) == D && h.size(0) == M && HID % 64 == 0 && D % 64 == 0, "shapes");
  auto dpre = torch::empty({M, HID}, dy.options());
  auto f32 = dy.options().dtype(torch::kFloat32);
  if (M == 0) return {dpre, torch::zeros({1, HID}, f32)};
  const int bn = pick_bn(M, HID);
  auto part = torch::empty({2 * af2_grid(bn, M, HID), HID}, f32);
  af2_bn<A_GATE, true, true>(bn, dy, w2, &h, dpre, M, HID, D, nullptr, part.data_ptr<float>());
  return {dpre, part};
}

// dxn = dpre W1 with W1 [HID, D] read as stored (MN-major operand); dpre [M, HID].  Returns dxn [M, D] (bf16, what ln_bwd reads).
torch::Tensor dxn_gemm(torch::Tensor dpre, torch::Tensor w1) {
  const int64_t M = dpre.size(0), HID = dpre.size(1), D = w1.size(1);
  check_act(dpre, HID, "dpre"); check_act(w1, D, "w1");
  expect(w1.size(0) == HID && HID % 64 == 0 && D % 64 == 0, "shapes");
  auto dxn = torch::empty({M, D}, dpre.options());
  if (M == 0) return dxn;
  af2_bn<A_DXN, true>(pick_bn(M, D), dpre, w1, nullptr, dxn, M, D, HID, nullptr);
  return dxn;
}

// LayerNorm backward + residual: returns (dx, dgamma, dbeta).
std::vector<torch::Tensor> ln_bwd(torch::Tensor dxn, torch::Tensor x, torch::Tensor dy, torch::Tensor rstd, torch::Tensor c1,
                                  torch::Tensor gamma) {
  const int64_t M = x.size(0), D = x.size(1);
  check_act(x, D, "x"); check_act(dy, D, "dy"); check_act(dxn, D, "dxn");
  expect(dxn.size(0) == M && rstd.numel() == M && c1.numel() == M && gamma.numel() == D && D % 64 == 0 && D <= 1024, "shapes");
  auto dx = torch::empty_like(x);
  const int grid = (int)std::max<int64_t>(1, std::min<int64_t>(2 * (int64_t)sm_count(), (M + 7) / 8));   // two CTAs per SM
  auto f32 = x.options().dtype(torch::kFloat32);
  auto pdg = torch::empty({grid, D}, f32), pdb = torch::empty({grid, D}, f32);
  PER_SWITCH((int)(D / 32), run_ln_bwd, dxn, x, dy, rstd, c1, gamma, dx, pdg, pdb, grid);
  auto dg = torch::empty({D}, f32), db = torch::empty({D}, f32);
  // Plain stream order, not a programmatic dependent launch: ln_bwd_kernel's whole grid is resident at once and triggers its
  // dependents at entry, so a PDL reduce could read the partials before they are written.  Four blocks of ~135 KB: there is nothing
  // to overlap.
  reduce_cols_kernel<<<(unsigned)((D + 31) / 32), 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      pdg.data_ptr<float>(), pdb.data_ptr<float>(), dg.data_ptr<float>(), db.data_ptr<float>(), grid, (int)D);
  return {dx, dg, db};
}

// LayerNorm backward WITHOUT the residual (the `residual=False` forward's): returns (dx, dgamma, dbeta), dx = d(update)/dx.
std::vector<torch::Tensor> ln_bwd_update(torch::Tensor dxn, torch::Tensor x, torch::Tensor rstd, torch::Tensor c1,
                                         torch::Tensor gamma) {
  const int64_t M = x.size(0), D = x.size(1);
  check_act(x, D, "x"); check_act(dxn, D, "dxn");
  expect(dxn.size(0) == M && rstd.numel() == M && c1.numel() == M && gamma.numel() == D && D % 64 == 0 && D <= 1024, "shapes");
  auto dx = torch::empty_like(x);
  const int grid = (int)std::max<int64_t>(1, std::min<int64_t>(2 * (int64_t)sm_count(), (M + 7) / 8));   // two CTAs per SM
  auto f32 = x.options().dtype(torch::kFloat32);
  auto pdg = torch::empty({grid, D}, f32), pdb = torch::empty({grid, D}, f32);
  PER_SWITCH((int)(D / 32), run_ln_bwd_update, dxn, x, rstd, c1, gamma, dx, pdg, pdb, grid);
  auto dg = torch::empty({D}, f32), db = torch::empty({D}, f32);
  reduce_cols_kernel<<<(unsigned)((D + 31) / 32), 1024, 0, at::cuda::getCurrentCUDAStream()>>>(   // plain stream order, as above
      pdg.data_ptr<float>(), pdb.data_ptr<float>(), dg.data_ptr<float>(), db.data_ptr<float>(), grid, (int)D);
  return {dx, dg, db};
}

// Column sum of a bf16 [M, N] tensor -> fp32 [N] (db2 = colsum(dy); db1 comes out of `gate_relu`'s partials).
torch::Tensor bias_grad(torch::Tensor src) {
  check_act(src, src.size(1), "src must be contiguous bf16 [M, N]");
  return colsum(src);
}

// db1 from `gate_relu`'s per-CTA partials: a fixed-order sum, so a replay is bit-identical.
torch::Tensor bias_grad_reduce(torch::Tensor part) {
  expect(part.is_cuda() && part.dim() == 2 && part.is_contiguous() && part.scalar_type() == torch::kFloat32,
         "the partials must be contiguous fp32 [G, N]");
  return reduce_partials(part);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ln_fwd", &ln_fwd);
  m.def("expand_relu", &expand_relu);
  m.def("squeeze_res", &squeeze_res);
  m.def("squeeze_bias", &squeeze_bias);
  m.def("gate_relu", &gate_relu);
  m.def("dxn_gemm", &dxn_gemm);
  m.def("ln_bwd", &ln_bwd);
  m.def("ln_bwd_update", &ln_bwd_update);
  m.def("bias_grad", &bias_grad);
  m.def("bias_grad_reduce", &bias_grad_reduce);
}
