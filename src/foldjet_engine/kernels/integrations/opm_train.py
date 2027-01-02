"""OuterProductMean with measured H100 dispatch for BF16 inputs and BF16/FP32 master weights.

H100 uses a WGMMA prologue, deterministic CUDA mask/parameter passes, cuBLAS contractions and CUDA epilogues.
Training (every width, normalisation order, projection biases): `_forward_train` / `_backward_train` -- one weight-packing launch, the persistent TMA
prologue, O = A2 . BT^T through a named cuBLASLt algorithm (`_LT_CFG`), the epilogue; dO and dWo in one kernel at d_pair 128 (`opm_bwd_pair`), else
`opm_dgrad` + `opm_dwo`; two cuBLAS products; the prologue backward and its finish.
The seven inference cells use the persistent TMA prologue.
S1024/L384 and S2048/L384 inference also use the gathered-TMA, overlapping-WGMMA epilogue.
Other required inference cells retain the faster accurate historical composition. The all-shape CUDA-only goal remains open.
The H100 shape routing lives in `_h100_path` / `_epilogue_*_enabled` / `_owned_blas_for`.

The TRAINING path in the form it had before `_forward_train` (sm_100a still composes it so): one autograd.Function over the fused OPM kernels developed in MiniWorld's
`runs/msa_bench_20260921`: the upstream-style fused Triton PROLOGUE (LayerNorm + both projections + mask
straight into the GEMM layouts, vendored below with the LayerNorm statistics kept for the backward), cuBLAS for the
grouped outer product, and this repo's `csrc/opm_epilogue.cu` for everything else:

Forward:   fused_prologue -> A2 [(i,c), s], BT [(j,e), s] bf16 (+ stats [S,N,2]);  O = A2 . BT^T (cuBLAS, grouped layout);
           norm = mask^T mask (fp32, clamp 1);  opm_epilogue: [i,j,c,e] -> [(i,j),(c,e)] permute, / norm, bf16, c_hidden^2 -> c_z + bias.
Backward:  opm_dgrad (dz/norm . Wo straight into the grouped layout, dbo on the side), two cuBLAS GEMMs for dA / dB,
           opm_dwo (dWo off the grouped O, which a training forward keeps: ``save_o``; without it one GEMM recomputes O),
           opm_prologue_bwd (mask, both projections and the LayerNorm backward in one pass -> dm, dWa, dWb, dgamma, dbeta).
Measured H100, L=384, S=1024, bf16: fwd+bwd 2.23 ms / 796 MB (O kept) or 2.63 ms / 557 MB, vs this engine's own path
5.80 ms / 1624 MB; every gradient checked against fp32 autograd of the same statements.

The training path of OuterProductMean's ``cuda`` backend (``modules/msa.py``; no external payload needed). ``refusal`` names why a
call is outside it, and the backend then raises ``BackendUnsupported`` -- no other path runs. It serves: d_msa=64, d_hidden=32, d_pair=128, batch 1, N % 64 == 0, S % 256 == 0,
bf16 on sm_90a (inference pads S to a multiple of 128 only), normalize_before_proj, no interchain mask. Fuses the optional pair residual in the output epilogue. Inference omits LN statistics.
"""

# history: docs/version_history/kernels.integrations.opm_train.md

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, cast

import torch
import triton
import triton.language as tl

from foldjet_engine import _switches as _sw
from foldjet_engine.kernels import _cast_cuda

CM, CH, CZ = 64, 32, 128
# (d_msa, d_pair) served on sm_90a: MiniWorld, Protenix-v2 / ESMFold2, OpenDDE, IntelliFold2 (d_hidden 32 throughout).  The widths
# other than MiniWorld's run the wide composition: persistent TMA prologue at d_msa 64 / 128 / 256, cuBLAS contraction, the
# c_z-sliced epilogue.  TRAIN_ONLY: widths served in training only (their inference would stay on `outer_product_mean.composed`);
# IntelliFold2's (256, 512) inference runs here too (2-4x faster than the composed path at L 128-768).
SHAPES = ((64, 128), (128, 256), (128, 384), (256, 512), (128, 512))
TRAIN_ONLY: tuple = ()
_EXT: dict[str, Any] = {}


def _enabled() -> bool:
    """The fused OPM training path is on (the old ``settings.opm_train`` default: automatic)."""
    return True


# inference cells that used the Triton prologue run the CUDA one (`opm_prologue_wide`): 1.5-5.5 % faster at all 11 such cells
_CUDA_PROLOGUE_FOR_LEGACY = True


#: training depths of the TMA prologue (any multiple of 128); every other training depth runs the native prologue (a multiple of 256)
_TMA_TRAIN_DEPTHS = (384, 512, 1024, 2048, 4096)


def _h100_path(s: int, n: int, *, training: bool, wide: bool = False) -> str:
    """Only stable paired wins below the eligible historical timing are promoted."""
    if wide:  # d_msa / d_pair other than MiniWorld's: the wide composition (persistent TMA prologue at that d_msa)
        return "wide"
    # depth 512 (Boltz-2 / MiniWorld's depth 384, padded to 512): the TMA prologue beats the native one (inference 0.067 / 0.111 ms,
    # training 0.254 / 0.298 ms at L 128; H100)
    if training:
        return "tma" if s in _TMA_TRAIN_DEPTHS else "native"
    if s == 512:
        return "tma"
    if (s, n) in (
        (1024, 128),
        (1024, 256),
        (1024, 384),
        (2048, 128),
        (2048, 256),
        (2048, 384),
        (4096, 128),
    ):
        return "tma"
    # every other inference cell (S 1024 / 2048 / 4096 at N 512 and up, any N >= 1024, depths outside the table): the persistent TMA wide
    # prologue
    # ("legacy" = `_forward_wide`). The non-TMA native prologue took 825 us at L 1024 against 105 us for this one (H100); the
    # wide prologue is bitwise the TMA one (opm_prologue_tma_hopper) at every cell measured.
    return "legacy"


def _wide_prologue_deep(s: int, training: bool) -> bool:
    """Inference beyond the measured prologue cells (S > 4096): the non-TMA native prologue streams the MSA at ~0.35 TB/s (9.5 ms at
    S 16384, N 768; the wide TMA prologue takes ~1.4 ms), so the AF3-order cells take the wide composition the other orders already use."""
    return not training and s > 4096


def _product_route_deep(s: int, training: bool) -> bool:
    """Inference past depth 4096: cuBLAS for the grouped product + the CUDA epilogue (`_product_epilogue`) instead of the fused kernel.
    The product is power-bound there (700 W cap): cuBLAS runs at ~99 % of the tensor peak per cycle, the fused main loop at ~82-88 %, and
    the O round trip + epilogue costs ~0.6 ms of 25 at S 16384 / L 768. Kernel A/B (benchmarks/opm_win, L 256-768): the composition is
    2-6 % faster cool and 3-11 % sustained at S 8192 / 16384; about even at S 4096 and slower at S <= 2048, where the fused kernel stays."""
    return not training and s > 4096


def _count_table(mask16, dmin: float, doff: float):
    """The pair divisor table max(n_ij, dmin) + doff, n = mask^T mask from the prologue's bf16 0 / 1 mask [S, N]: one cuBLAS GEMM with
    fp32 accumulation and fp32 output (exact integer counts below 2^24), bitwise the count kernel's table (opm_count_tiled took
    0.14 ms at S 16384 / L 768, this 44 us)."""
    from foldjet_engine.kernels.conditioned_transition.cuda.train import owned_gemm_ext

    t = owned_gemm_ext().owned_mm(mask16.t(), mask16, False, True).clamp_min_(float(dmin))
    return t.add_(float(doff)) if doff else t


#: the O workspace of the product route per row chunk (bytes): L 768 is one chunk (1.2 GB), L 2048 runs in chunks of 512 rows
_O_CHUNK_BYTES = 2 << 30


_LT_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>
// O[(i,c),(j,e)] = A2 . BT^T (bf16, fp32 accumulate) with the k-th algorithm of cublasLt's heuristic list for this shape: the list is
// queried once per (M, N, K, ld) and kept; every algorithm of it gives the same bits as torch.mm here (benchmarks/opm_win/ltbench.py).
struct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; size_t ws; };
void opm_lt_mm(torch::Tensor a2, torch::Tensor bt, torch::Tensor out, int64_t index) {
  TORCH_CHECK(a2.scalar_type() == torch::kBFloat16 && bt.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16
              && a2.stride(1) == 1 && bt.stride(1) == 1 && out.stride(1) == 1 && a2.size(1) == bt.size(1)
              && out.size(0) == a2.size(0) && out.size(1) == bt.size(0), "opm_lt_mm: bf16 row-major A2 [M, K], BT [N, K], out [M, N]");
  auto ck = [](cublasStatus_t s, const char* w) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "opm_lt_mm ", w, ": status ", int(s)); };
  const int64_t M = a2.size(0), K = a2.size(1), N = bt.size(0);
  static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int>, LtPlan> plans;
  const auto key = std::make_tuple(M, N, K, a2.stride(0), bt.stride(0), out.stride(0), index, a2.get_device());
  auto it = plans.find(key);
  if (it == plans.end()) {
    LtPlan p{};
    ck(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    ck(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    ck(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    ck(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, bt.stride(0)), "layout BT");    // col-major K x N, op T
    ck(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, a2.stride(0)), "layout A2");    // col-major K x M
    ck(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, out.stride(0)), "layout O");    // O^T col-major == O row-major
    cublasLtMatmulPreference_t pref;
    ck(cublasLtMatmulPreferenceCreate(&pref), "pref");
    size_t ws = at::cuda::getCUDABlasLtWorkspaceSize();
    ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "pref ws");
    cublasLtMatmulHeuristicResult_t res[16];
    int found = 0;
    ck(cublasLtMatmulAlgoGetHeuristic(at::cuda::getCurrentCUDABlasLtHandle(), p.op, p.a, p.b, p.c, p.c, pref, 16, res, &found), "heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    TORCH_CHECK(found > 0, "opm_lt_mm: no algorithm");
    const int k = index < found ? (int)index : 0;
    p.algo = res[k].algo;
    p.ws = res[k].workspaceSize;
    it = plans.emplace(key, p).first;
  }
  auto& p = it->second;
  auto ws = torch::empty({(int64_t)std::max<size_t>(p.ws, 1)}, a2.options().dtype(torch::kByte));
  float alpha = 1.f, beta = 0.f;
  ck(cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), p.op, &alpha, bt.data_ptr(), p.a, a2.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                    out.data_ptr(), p.c, &p.algo, ws.data_ptr(), p.ws, at::cuda::getCurrentCUDAStream()), "matmul");
}
// The algorithms by configuration instead of list position: cfg = {algorithm id, tile id, swizzling, custom option, stages id, cluster shape id}.
namespace {
const cublasLtMatmulAlgoConfigAttributes_t kCfg[6] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
    CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
void cfg_ck(cublasStatus_t s, const char* w) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "opm_lt ", w, ": status ", int(s)); }
std::vector<int64_t> cfg_of(const cublasLtMatmulAlgo_t* a) {
  std::vector<int64_t> v;
  for (int k = 0; k < 6; ++k) {
    int64_t x = 0; size_t got = 0;   // 4- and 2-byte attributes, little endian
    cfg_ck(cublasLtMatmulAlgoConfigGetAttribute(a, kCfg[k], &x, k == 5 ? 2 : 4, &got), "config");
    v.push_back(x);
  }
  return v;
}
// x [M, K] . y [K, N] -> out [M, N], each a dense row-major matrix or the transposed view of one
int cfg_plan(LtPlan& p, const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& out, std::vector<cublasLtMatmulHeuristicResult_t>& res) {
  auto lay = [&](const torch::Tensor& t, cublasLtMatrixLayout_t* l) {
    const bool row = t.stride(1) == 1;
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16 && (row || t.stride(0) == 1), "opm_lt: dense bf16 matrices");
    cfg_ck(cublasLtMatrixLayoutCreate(l, CUDA_R_16BF, row ? t.size(1) : t.size(0), row ? t.size(0) : t.size(1), row ? t.stride(0) : t.stride(1)), "layout");
    return row ? CUBLAS_OP_N : CUBLAS_OP_T;
  };
  TORCH_CHECK(x.size(1) == y.size(0) && out.size(0) == x.size(0) && out.size(1) == y.size(1) && out.stride(1) == 1, "opm_lt: shapes");
  cfg_ck(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
  cublasOperation_t ta = lay(y, &p.a), tb = lay(x, &p.b);   // column-major: out^T = y^T x^T
  lay(out, &p.c);
  cfg_ck(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
  cfg_ck(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
  cublasLtMatmulPreference_t pref;
  cfg_ck(cublasLtMatmulPreferenceCreate(&pref), "pref");
  size_t ws = 32u << 20;
  cfg_ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "pref ws");
  res.resize(64);
  int found = 0;
  cfg_ck(cublasLtMatmulAlgoGetHeuristic(at::cuda::getCurrentCUDABlasLtHandle(), p.op, p.a, p.b, p.c, p.c, pref, 64, res.data(), &found), "heuristic");
  cublasLtMatmulPreferenceDestroy(pref);
  res.resize(found);
  return found;
}
}
std::vector<std::vector<int64_t>> opm_lt_list(torch::Tensor x, torch::Tensor y, torch::Tensor out) {
  LtPlan p{};
  std::vector<cublasLtMatmulHeuristicResult_t> res;
  cfg_plan(p, x, y, out, res);
  std::vector<std::vector<int64_t>> v;
  for (auto& r : res) v.push_back(cfg_of(&r.algo));
  return v;
}
// out = x . y through the algorithm `cfg`; false (nothing launched) when this library does not offer it
bool opm_lt_cfg_mm(torch::Tensor x, torch::Tensor y, torch::Tensor out, std::vector<int64_t> cfg) {
  static std::map<std::vector<int64_t>, std::pair<bool, LtPlan>> plans;
  std::vector<int64_t> key = cfg;
  for (const auto& t : {x, y, out}) { key.push_back(t.size(0)); key.push_back(t.size(1)); key.push_back(t.stride(0)); key.push_back(t.stride(1)); }
  key.push_back(x.get_device());
  auto it = plans.find(key);
  if (it == plans.end()) {
    LtPlan p{};
    std::vector<cublasLtMatmulHeuristicResult_t> res;
    cfg_plan(p, x, y, out, res);
    bool ok = false;
    for (auto& r : res)
      if (cfg_of(&r.algo) == cfg) { p.algo = r.algo; p.ws = r.workspaceSize; ok = true; break; }
    it = plans.emplace(key, std::make_pair(ok, p)).first;
  }
  if (!it->second.first) return false;
  auto& p = it->second.second;
  auto ws = torch::empty({(int64_t)std::max<size_t>(p.ws, 1)}, x.options().dtype(torch::kByte));   // graph-owned: independent CUDA-graph lifetimes
  float alpha = 1.f, beta = 0.f;
  cfg_ck(cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), p.op, &alpha, y.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                        out.data_ptr(), p.c, &p.algo, ws.data_ptr(), p.ws, at::cuda::getCurrentCUDAStream()), "matmul");
  return true;
}
"""

#: the product route's cuBLASLt heuristic index by padded N (else torch.mm, whose choice is index 0). In-graph A/B, fair protocol
#: (benchmarks/opm_win/ltab.py, row 55): N 256 index 1 is 1.9-2.0 % faster cool and 1-4 % sustained at S 8192 / 16384, N 384 0.7 % cool;
#: at N 512 / 768 index 0 is the fastest (ltbench.py). Every index gives the same bits.
_LT_ALGO: dict[int, int] = {256: 1, 384: 1}


@functools.lru_cache(maxsize=1)
def _lt_ext():
    from foldjet_engine.kernels._codegraph import CUDA_HOME_STANDIN
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_inline_extension

    cuda_home = ensure_cuda_home() or CUDA_HOME_STANDIN  # the toolkit's headers are needed only to build

    return load_inline_extension(
        name="miniworld_opm_lt_mm",
        cpp_sources=_LT_CPP,
        functions=["opm_lt_mm", "opm_lt_list", "opm_lt_cfg_mm"],
        with_cuda=True,
        extra_include_paths=[str(Path(cuda_home) / "targets" / "x86_64-linux" / "include")],
        extra_cflags=["-O3"],
        extra_ldflags=["-lcublasLt"],
        verbose=False,
    )


#: (product, N, S) -> the cuBLASLt algorithm {id, tile, swizzling, custom option, stages, cluster shape} of O = A2 . BT^T; anything not listed, or an
#: algorithm the library does not offer: torch.mm (whose bits all of these give).  dA / dB: no algorithm of the list is 2 % faster than torch.mm's.
_A201, _A197, _A29, _A20 = (66, 201, 0, 2, 35, 5), (66, 197, 0, 2, 35, 5), (66, 29, 0, 1, 35, 3), (66, 20, 0, 1, 35, 3)
_LT_CFG: dict[tuple[str, int, int], tuple[int, ...]] = {
    **{("o", n, s): _A201 for s in (384, 1024) for n in (128, 192, 256, 384, 448, 512, 576, 640, 704, 768, 1024, 1536)},
    **{("o", n, 2048): _A201 for n in (256, 384, 512, 768)},
    **{("o", n, 512): _A201 for n in (256, 640, 768, 1536)},
    ("o", 320, 384): _A29,
    ("o", 320, 1024): _A29,
    ("o", 512, 384): _A29,
    ("o", 128, 512): _A20,
    ("o", 384, 512): _A29,
    ("o", 512, 512): _A197,
}


def _gemm(kind: str, x, y):
    s, n = (x.shape[1], x.shape[0] // CH) if kind == "o" else (x.shape[0], x.shape[1] // CH)
    cfg = _LT_CFG.get((kind, n, s))
    if cfg is not None:
        out = torch.empty((x.shape[0], y.shape[1]), device=x.device, dtype=torch.bfloat16)
        if _lt_ext().opm_lt_cfg_mm(x, y, out, list(cfg)):
            return out
    return _owned_mm(x, y, (s, n) == (1024, 768))


def _product(a2, bt, n, out=None):
    """O = A2 . BT^T: torch.mm, or the cuBLASLt heuristic algorithm `_LT_ALGO[n]` (bitwise the same product)."""
    if n not in _LT_ALGO:
        return torch.mm(a2, bt.t()) if out is None else torch.mm(a2, bt.t(), out=out)
    if out is None:
        out = torch.empty((a2.shape[0], bt.shape[0]), device=a2.device, dtype=torch.bfloat16)
    _lt_ext().opm_lt_mm(a2, bt, out, _LT_ALGO[n])
    return out


def _product_epilogue(ext, a2, bt, norm, wo16, ob, n, residual, after, dkw):
    """Inference: z = epilogue(A2 . BT^T) per chunk of i rows (cuBLAS NT product into a bounded O workspace). ``norm``: the fp32 [N, N]
    divisor table of the count kernel (its chunk's rows), or the int32 mask bit rows (the epilogue counts at the chunk's offset)."""
    rows = max(16, min(n, _O_CHUNK_BYTES // (n * CH * CH * 2) // 16 * 16))
    if rows >= n:
        return ext.opm_epilogue(_product(a2, bt, n), norm, wo16, ob, n, n, residual, int(after), **dkw)
    table = norm.dtype == torch.float32
    z = torch.empty((1, n, n, wo16.shape[0]), device=a2.device, dtype=torch.bfloat16)
    o = torch.empty((rows * CH, n * CH), device=a2.device, dtype=torch.bfloat16)
    for r0 in range(0, n, rows):
        nr = min(rows, n - r0)
        oc = o[: nr * CH]
        _product(a2[r0 * CH : (r0 + nr) * CH], bt, n, out=oc)
        res = residual[:, r0 : r0 + nr] if residual is not None else None
        if table:
            ext.opm_epilogue(oc, norm[r0 : r0 + nr], wo16, ob, nr, n, res, int(after), out=z[:, r0 : r0 + nr], **dkw)
        else:
            ext.opm_epilogue(oc, norm, wo16, ob, nr, n, res, int(after), out=z[:, r0 : r0 + nr], i0=r0, **dkw)
    return z


def refusal(
    msa: torch.Tensor,
    d_msa: int,
    d_hidden: int,
    d_pair: int,
    *,
    interchain: bool,
    normalize_before_proj: bool,
    custom_divisor: bool = False,
) -> str | None:
    """None if this path can run this training call, else why it cannot. Never raises.

    ``custom_divisor``: the module divides by ``count + count_offset`` (``divisor_params``); only the sm_90a kernels take it."""
    try:
        if not _enabled():
            return "settings.opm_train=False disables the native path"
        if d_hidden != CH or (d_msa, d_pair) not in SHAPES:
            return f"the kernels serve d_hidden={CH} and (d_msa, d_pair) in {SHAPES}, got ({d_msa}, {d_hidden}, {d_pair})"
        if (d_msa, d_pair) in TRAIN_ONLY and not torch.is_grad_enabled():
            return f"(d_msa, d_pair) = ({d_msa}, {d_pair}) is served in training only (its inference is the composed path's)"
        if interchain:
            return "mask_interchain is applied after the projection and is not fused here"
        if msa.dtype != torch.bfloat16:
            return f"the kernels are bf16, got {msa.dtype}"
        if not msa.is_cuda:
            return "the input is not on a CUDA device"
        cap = torch.cuda.get_device_capability(msa.device)
        if cap not in ((9, 0), (10, 0)):
            return "the kernels are built for sm_90a and sm_100a"
        if cap == (10, 0) and custom_divisor:
            return "the sm_100a kernels divide by the clamped pair count only (no count_offset)"
        if cap == (10, 0) and torch.is_grad_enabled() and not _SM100_TRAIN:
            return "the sm_100a backward kernels are not built yet"
        if cap == (10, 0) and ((d_msa, d_pair) != (CM, CZ) or not normalize_before_proj):
            return "the sm_100a kernels serve d_msa 64 / d_pair 128 with the AF3 normalisation order"
        if msa.shape[0] != 1:
            return f"one MSA stack per call, got batch {msa.shape[0]}"
        s, n = msa.shape[1], msa.shape[2]
        if n == 0 or s == 0:
            return f"empty MSA stack, got N={n}, S={s}"
        # a length not a multiple of 64 / a depth not a multiple of 256 (the prologue backward's 32 x 8 row blocks) is padded
        # with masked rows by `outer_product_mean`
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def divisor_params(module, depth: int) -> tuple[float, float]:
    """(dmin, doff) of the pair divisor ``max(count, dmin) + doff`` the kernels take (``depth`` = the MSA rows S before any padding):
    (1, 0) the clamp of the count at 1 (default); ``count_offset`` -> (0, offset), AlphaFold 3's ``count + offset``."""
    offset = getattr(module, "count_offset", None)
    if offset is not None:
        return 0.0, float(offset)
    return 1.0, 0.0


STATS: dict[str, Any] = {
    "served": 0,
    "refused": {},
}  # how often the path ran / why it did not (for a real-model check)


def serves(*a, **kw) -> bool:
    why = refusal(*a, **kw)
    # Counters are eager diagnostics; mutating them while tracing adds recompilation guards.
    if torch.compiler.is_compiling():
        return why is None
    if why is None:
        STATS["served"] += 1
        return True
    STATS["refused"][why] = STATS["refused"].get(why, 0) + 1
    return False


_SM100_TRAIN = True  # the sm_100a backward kernels (csrc/sm100/opm_sm100.cu) serve grad-enabled calls

#: Inference pads the MSA depth to a multiple of 128 (False: 256, as before; A/B). Same output: the rows left out are masked.
DEPTH128_INFER = True

#: Route of the fused inference kernel (`opm_fused_infer`): 0 = the 128-token tile kernel, 1 / 2 / 3 / 4 = the native 64-granular kernel (csrc/opm_fused_t64.cuh;
#: 1: 5 ring + 2 weight stages, 2: 4 + 4, 3 / 4: the same two as a 2-CTA cluster sharing the B and W tiles by TMA multicast), 5 = colabfold-cuda's kernel (csrc/opm_fused_cf.cuh), -1 = per shape from the measured tables below. Routes 0-4 are
#: bit-identical; route 5 sums the same products in fp32 in another order. A module global so one
#: process can compare the routes.
FUSED_ROUTE = int(_sw.ENV.get("FOLDJET_ENGINE_OPM_ROUTE", "-1"))
#: Lengths where the native 64 kernel (route 3) is not slower than the 128 kernel (H100, S 1024, interleaved medians of 7: 64 0.72, 192 0.91, 320 0.95,
#: 384 0.996, 512 0.99, 640 0.97 of the 128 kernel's time). At the other lengths it is 0.5-3 % slower (ncu at 384 / 576: tensor pipe 81 % on both, so the gap is
#: per-tile overhead, not the projection) and the 128 kernel stays the default.
_T64_LENGTHS = (64, 192, 320, 384, 512, 640)


#: Padded MSA depth up to which route 5 (colabfold-cuda's opm16FusedK, csrc/opm_fused_cf.cuh) is the fastest, per length and default (H100, eval module under
#: graph replay with L2 flush, d4 job 114242, L 64-1024 x S 128-896; ratio to the route below at S 128 / 256 / 512 / 768: L 256 0.96 / 0.96 / 0.99 / 1.01,
#: 512 0.86 / 0.90 / 0.96 / 0.99, 768 0.94 / 0.94 / 0.98 / 1.00; L 64 1.06-1.29, L 192 0.96 / 1.00 / 1.06 / 1.11; one variant a process: L 512 S 768 no gain, job 114293).
CF_DEPTHS: dict[int, int] = {64: 0, 192: 128, 384: 640, 512: 640, 640: 640}
CF_DEPTH_DEFAULT = 512
CF_ROUTE = True  # A/B switch

#: EXPERIMENTAL, opt-in, inference only (H100, d_msa 64, d_pair 128): colabfold-cuda's approximation-gated 3-warpgroup outer product
#: (csrc/opm_fused_cf3wg.cuh, upstream `--approx >= 1`): the first product accumulates in fp16 on operands scaled by 2^-ceil(log2(S / 32)).
#: Off by default (the output is then bit-identical to the routes above). F16ACC_GUARD (default on): a guard kernel launched behind it on the
#: same stream (PDL) returns at once unless an update was not finite, and then recomputes the call with fp32 sums (csrc/opm_fused_cf.cuh,
#: opm16FusedK<true>); no host sync, so it is captured into CUDA graphs. Off: an overflow leaves inf / NaN in the output (testing only).
#: Gate (measured, H100): the form is taken only at padded depth >= F16ACC_MIN_S and length >= F16ACC_MIN_N, where it beats the main route.
F16ACC = os.environ.get("FOLDJET_ENGINE_OPM_F16ACC", "0") == "1"
F16ACC_GUARD = os.environ.get("FOLDJET_ENGINE_OPM_F16ACC_GUARD", "1") == "1"
F16ACC_MIN_S = int(os.environ.get("FOLDJET_ENGINE_OPM_F16ACC_MIN_S", "1024"))
F16ACC_MIN_N = int(os.environ.get("FOLDJET_ENGINE_OPM_F16ACC_MIN_N", "384"))
_F16ACC_LAST_OVF: list[torch.Tensor] = []  # the last call's overflow word (tests read it)


def _f16acc_scales(s: int) -> tuple[float, float, float]:
    """(scale of A2, scale of BT, up): colabfold-cuda's shift = ceil(log2(S / 32)) split between the operands (opm16fused90 / trunk.cuh)."""
    import math

    shift = math.ceil(math.log2(s / 32)) if s > 32 else 0
    sl = shift // 2
    return 2.0**-sl, 2.0 ** -(shift - sl), 2.0**shift


def _fused_route(a2) -> int:
    """a2 [L * 32, S]"""
    if FUSED_ROUTE >= 0:
        return FUSED_ROUTE
    n, s = a2.shape[0] // CH, a2.shape[1]
    if CF_ROUTE and s <= CF_DEPTHS.get(n, CF_DEPTH_DEFAULT):
        return 5
    return 3 if n in _T64_LENGTHS else 0


def _epilogue_tma_enabled(s: int, n: int, *, training: bool) -> bool:
    """Measured default: the gathered-TMA epilogue serves S1024/2048 x N384 inference."""
    return not training and (s, n) in ((1024, 384), (2048, 384))


def _epilogue_half_enabled(s: int, n: int, *, training: bool) -> bool:
    return not training and (s, n) == (1024, 384)


def _fused_enabled(s: int, n: int, *, training: bool, cm: int = CM, cz: int = CZ) -> bool:
    """The inference outer product + projection as ONE kernel (`opm_fused_infer`, csrc/opm_epilogue.cu): the grouped product never goes to HBM.
    MiniWorld / RF3 widths (d_msa 64, d_pair 128), N % 16, S % 64, either normalisation order, with or without the pair residual."""
    return not training and (cm, cz) == (CM, CZ) and n % 16 == 0 and s % 64 == 0 and s >= 64


def _fused_weight(wo):
    """Wo [128, 1024] bf16 with k = (c, e) permuted to (c // 8, e // 8, c % 8, e % 8): the layout `opm_fused_infer` keeps its products in."""
    from foldjet_engine.kernels import _capture

    return _capture.param_forms(
        "opm_fused_w",
        [wo],
        lambda: wo.detach().to(torch.bfloat16).reshape(128, 4, 8, 4, 8).permute(0, 1, 3, 2, 4).reshape(128, 1024).contiguous(),
    )


def _fused_infer(ext, a2, bt, bits, wo, ob, residual, after: int, dkw):
    """One `opm_fused_infer` launch on its route; route 5 (colabfold-cuda's kernel, csrc/opm_fused_cf.cuh) takes Wo in its own k = (c, e) order."""
    route = _fused_route(a2)
    if route == 5:
        from foldjet_engine.kernels import _capture

        w = _capture.param_forms("opm_fused_w_ce", [wo], lambda: wo.detach().to(torch.bfloat16).contiguous())
    else:
        w = _fused_weight(wo)
    return ext.opm_fused_infer(a2, bt, bits, w, ob, residual, after, route=route, **dkw)


def _owned_blas_for(s: int, n: int, *, training: bool) -> bool:
    """Graph-owned cuBLAS for the qualified exact shapes."""
    return (training and (s, n) == (1024, 768)) or (not training and (s, n) == (4096, 128))


def _owned_mm(a, b, enabled: bool):
    if not enabled:
        return torch.mm(a, b)
    from foldjet_engine.kernels.conditioned_transition.cuda.train import (
        owned_gemm_ext,
    )

    return owned_gemm_ext().owned_mm(a, b, torch.backends.cuda.matmul.allow_tf32, False)


def _ext(
    device=None,
    *,
    native=None,
    tma=False,
    epi_tma=None,
    epi_half=None,
    cm: int = CM,
    cz: int = CZ,
    fused: bool = False,
    arch: str | None = None,
    fp8: bool = False,
    f16acc: bool = False,
):
    """This repo's fused OPM kernels for the current card: `csrc/opm_epilogue.cu` (sm_90a) or
    `csrc/sm100/opm_sm100.cu` (sm_100a, the same kernels and signatures on tcgen05 / TMEM).
    (cm, cz) other than MiniWorld's build the same source with -DOPM_CM / -DOPM_CZ (one extension per width). ``arch`` (``sm90`` / ``sm100``) names the card
    instead of asking ``device``'s.  ``fp8``: the EXPERIMENTAL opt-in build (-DMINIWORLD_OPM_FP8, `opm_fp8.py`) whose wide prologue writes
    e4m3 A2 / BT; never built by the default routes."""
    sm100 = arch == "sm100" if arch else torch.cuda.get_device_capability(device) == (10, 0)
    wide = (cm, cz) != (CM, CZ)
    native = True if native is None else native
    # Gathered O/W TMA stages with overlapping WGMMA groups (chosen per shape by the callers).
    epi_tma = not sm100 and native and tma and bool(epi_tma)
    epi_half = epi_tma and bool(epi_half)
    key = "sm100" if sm100 else ("mod_native_tma_static" if native and tma else "mod_native" if native else "mod")
    if epi_tma:
        key += "_epi_tma_overlap"
    if epi_half:
        key += "_half"
    if fused and not sm100 and not wide:  # the fused outer product + projection kernel (csrc/opm_epilogue.cu, FOLDJET_ENGINE_OPM_FUSED)
        key += "_fused"
    if fp8 and not sm100:
        key += "_fp8"
    if f16acc and not sm100 and not wide:  # EXPERIMENTAL opt-in (F16ACC): fp16 A2 / BT + colabfold-cuda's fp16-accumulating fused kernel
        key += "_f16acc"
    if wide and not sm100:
        key += f"_{cm}_{cz}"
    if key in _EXT:
        return _EXT[key]
    from foldjet_engine.kernels._nvcc import load_extension as load

    csrc = Path(__file__).with_name("csrc")
    if sm100:
        _EXT[key] = load(
            name="miniworld_opm_sm100",
            sources=[str(csrc / "sm100" / "opm_sm100.cu")],
            extra_include_paths=[str(csrc / "sm100")],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
            extra_cflags=["-O3"],
        )
    else:
        suffix = "_native_tma_static" if native and tma else "_native" if native else ""
        if epi_tma:
            suffix += "_epi_tma_overlap"
        if epi_half:
            suffix += "_half"
        if fused and not wide:
            suffix += "_fused"
        if fp8:
            suffix += "_fp8"
        if f16acc and not wide:
            suffix += "_f16acc"
        if wide:
            suffix += f"_{cm}_{cz}"
        _EXT[key] = load(
            name="miniworld_opm_epilogue" + suffix,
            sources=[str(csrc / "opm_epilogue.cu")],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
            + ([f"-DOPM_CM={cm}", f"-DOPM_CZ={cz}"] if wide else [])
            + (["-DMINIWORLD_OPM_EPILOGUE_TMA_OVERLAP=1"] if epi_tma else [])
            + (["-DMINIWORLD_OPM_EPILOGUE_TMA_HALF=1"] if epi_half else [])
            + (["-DMINIWORLD_OPM_FUSED=1"] if fused and not wide else [])
            + (["-DMINIWORLD_OPM_FP8=1"] if fp8 else [])
            + (["-DFJE_OPM_F16ACC=1"] if f16acc and fused and not wide else []),
            extra_cflags=["-O3"],
        )
    return _EXT[key]


# ---- the fused prologue, modified from the msa_opm cell of Anthropic's uplifting-biomolecular-modeling
# (common/opt_core/opt_core/ops/msa_opm/__init__.py @ f4f62fa6, Apache-2.0,
# Copyright 2026 Anthropic, PBC; see licenses/THIRD_PARTY_NOTICES.md): the LayerNorm statistics are kept ----
@triton.jit(
    do_not_specialize=["S"]
    # the MSA depth (row count) enters as a loop bound / mask only: one compiled class per config, no re-JIT when S mod 16 flips between inputs
    # (MSA track)
)
def _opm_prologue_kernel(
    M,
    MASK,
    LNW,
    LNB,
    WA,
    WB,
    BA,
    BB,
    A2,
    BT,
    STATS,
    S,
    N,
    SK,
    NA,
    NBj,
    stride_ms,
    stride_mi,
    eps,
    CM: tl.constexpr,
    CH: tl.constexpr,
    BI: tl.constexpr,
    BS: tl.constexpr,
    BIP: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    LN_AFFINE: tl.constexpr,
    MASK_I64: tl.constexpr,
    SAVE_STATS: tl.constexpr,
):
    # Fused stock prologue: y = LN(m[s, i, :]) in fp32 (torch.nn.LayerNorm math: biased var, rsqrt(var + eps), affine), y -> bf16
    # (autocast),
    # a = y16 @ Wa^T, b = y16 @ Wb^T with fp32 accumulation (+ bf16-rounded bias in fp32, one rounding: the cuBLASLt epilogue), -> bf16,
    # * mask (0/1: exact).  Written directly in the GEMM layouts: A2[(iblk, c, bi), s] (iblk = i // BI) and BT[(i, e), s], zero-padded to
    # (NA | NBj) x SK.  Tile = BIP tokens x BS MSA rows; rows ordered (i, s) so that the stores are contiguous along s.
    pid_s = tl.program_id(0).to(tl.int64)  # int64 program indices: every m / mask / A2 / BT element offset below is formed in int64
    pid_i = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BIP
    R: tl.constexpr = BIP * BS
    rr = tl.arange(0, R)
    r_i = i0 + rr // BS
    r_s = s0 + rr % BS
    valid = (r_s < S) & (r_i < N)
    cols = tl.arange(0, CM)
    x = tl.load(
        M + r_s[:, None] * stride_ms + r_i[:, None] * stride_mi + cols[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)  # [R, CM]
    mean = tl.sum(x, axis=1) / CM
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / CM
    rstd = 1.0 / tl.sqrt(var + eps)
    if SAVE_STATS:  # the LayerNorm statistics, for a backward that would otherwise re-derive them from m: STATS[s, i] = (mean, rstd)
        tl.store(STATS + (r_s * N + r_i) * 2, mean, mask=valid)
        tl.store(STATS + (r_s * N + r_i) * 2 + 1, rstd, mask=valid)
    y = xc * rstd[:, None]
    if LN_AFFINE:
        y = y * tl.load(LNW + cols).to(tl.float32)[None, :] + tl.load(LNB + cols).to(tl.float32)[None, :]
    y16 = y.to(tl.bfloat16)
    ch = tl.arange(0, CH)
    wa = tl.load(WA + cols[:, None] * CH + ch[None, :])  # [CM, CH] bf16 = Wa^T
    wb = tl.load(WB + cols[:, None] * CH + ch[None, :])
    a = tl.dot(y16, wa)  # [R, CH] fp32
    b = tl.dot(y16, wb)
    if HAS_BIAS:
        a += tl.load(BA + ch).to(tl.float32)[None, :]
        b += tl.load(BB + ch).to(tl.float32)[None, :]
    a16 = a.to(tl.bfloat16)
    b16 = b.to(tl.bfloat16)
    if HAS_MASK:
        if MASK_I64:
            mk = tl.load(MASK + r_s * N + r_i, mask=valid, other=0).to(tl.float32)
        else:
            mk = tl.load(MASK + r_s * N + r_i, mask=valid, other=0.0).to(tl.float32)
        a16 = (a16.to(tl.float32) * mk[:, None]).to(tl.bfloat16)
        b16 = (b16.to(tl.float32) * mk[:, None]).to(tl.bfloat16)
    a16 = tl.where(valid[:, None], a16, a16 * 0.0)  # zero padding rows (s >= S or i >= N)
    b16 = tl.where(valid[:, None], b16, b16 * 0.0)
    a_rows = ((r_i // BI) * CH)[:, None] + ch[None, :]
    a_ptr = A2 + (a_rows * BI + (r_i % BI)[:, None]) * SK + r_s[:, None]
    tl.store(a_ptr, a16, mask=((r_i < NA) & (r_s < SK))[:, None])
    b_ptr = BT + (r_i[:, None] * CH + ch[None, :]) * SK + r_s[:, None]
    tl.store(b_ptr, b16, mask=((r_i < NBj) & (r_s < SK))[:, None])


def fused_prologue(
    m,
    mask,
    lnw,
    lnb,
    eps,
    wa_t,
    wb_t,
    BI=1,
    BJ=1,
    BK=64,
    num_warps=8,
    BS=32,
    BIP=8,
    save_stats=True,
):
    """m: [S, N, CM] bf16, mask: [S, N] bf16 0/1 -> (A2 [N*CH, SK], BT [N*CH, SK]) bf16 with A2 row = i*CH + c, and stats [S, N, 2] fp32 (mean, rstd)."""
    S, N, cm = m.shape
    NA = triton.cdiv(N, BI) * BI
    NBj = triton.cdiv(N, BJ) * BJ
    SK = triton.cdiv(S, BK) * BK
    # triton.cdiv is typed for constexpr operands; plain ints here
    A2 = torch.empty(NA * CH, SK, device=m.device, dtype=torch.bfloat16)  # pyright: ignore[reportArgumentType]
    BT = torch.empty(NBj * CH, SK, device=m.device, dtype=torch.bfloat16)  # pyright: ignore[reportArgumentType]  -- as above
    assert SK % BS == 0 and m.stride(2) == 1, (SK, BS, m.stride())
    grid = (SK // BS, triton.cdiv(max(NA, NBj), BIP))
    mask_c = mask.contiguous()
    stats = torch.empty(S, N, 2, device=m.device, dtype=torch.float32) if save_stats else None
    cast(Any, _opm_prologue_kernel)[grid](
        m,
        mask_c,
        lnw,
        lnb,
        wa_t,
        wb_t,
        wa_t,
        wa_t,
        A2,
        BT,
        stats if stats is not None else A2,
        S,
        N,
        SK,
        NA,
        NBj,
        m.stride(0),
        m.stride(1),
        float(eps),
        CM=cm,
        CH=CH,
        BI=BI,
        BS=BS,
        BIP=BIP,
        HAS_MASK=True,
        HAS_BIAS=False,
        LN_AFFINE=True,
        MASK_I64=False,
        SAVE_STATS=save_stats,
        num_warps=num_warps,
        num_stages=1,
    )
    return A2, BT, stats


def _forward_sm100(ext, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, residual, save_stats):
    """B200: the same three stages on sm_100a kernels -- prologue (LN + both projections + mask -> A2 / BT, the LN
    statistics as [N][S] and the mask as bits), cuBLAS for the grouped outer product, and the epilogue, which counts
    the mask per pair from the bits instead of taking a separate [N, N] count."""
    bf = torch.bfloat16
    m = msa[0].contiguous()
    mk = mask[0].contiguous()
    if mk.dtype != torch.bool:
        mk = mk != 0
    a2, bt, _, stats, bits = ext.opm_prologue(
        m,
        mk,
        lnw.detach().contiguous(),
        lnb.detach().contiguous(),
        float(eps),
        wa.detach().to(bf).contiguous(),
        wb.detach().to(bf).contiguous(),
        save_stats,
        False,
    )
    o = torch.matmul(a2, bt.t())  # the grouped outer product [(i,c), (j,e)], cuBLAS NT
    n = m.shape[1]
    z = ext.opm_epilogue(
        o,
        bits,
        wo.detach().to(bf).contiguous(),
        bo.detach().to(bf).contiguous(),
        n,
        n,
        residual,
    )
    return z, m, mk, bits, a2, bt, stats, o


def _f16acc_eligible(s: int, n: int, cm: int, cz: int, training: bool, pbias, device) -> bool:
    """F16ACC (opt-in): inference at d_msa 64 / d_pair 128 on the H100, no projection biases, depths the fused kernel serves (S % 128, <= 4096)."""
    return (
        F16ACC
        and not training
        and (cm, cz) == (CM, CZ)
        and pbias is None
        and s % 128 == 0
        and 128 <= s <= 4096
        and n % 64 == 0
        and s >= F16ACC_MIN_S
        and n >= F16ACC_MIN_N
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def _forward_f16acc(ctx, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, residual, after, dmin, doff):
    """EXPERIMENTAL (F16ACC): the wide prologue writing fp16 A2 / BT scaled by 2^-shA / 2^-shB, then colabfold-cuda's fp16-accumulating
    3-warpgroup kernel (`opm_fused_infer_f16acc`), and with F16ACC_GUARD its graph-safe guard (fp32 recompute when an update is not finite)."""
    bf = torch.bfloat16
    m = msa[0].contiguous()
    s = m.shape[0]
    ext = _ext(msa.device, native=True, tma=False, fused=True, f16acc=True)
    mk = mask[0].contiguous()
    if mk.dtype != torch.bool:
        mk = mk != 0
    from foldjet_engine.kernels import _capture

    gam, bet, wa16, wb16, wo16, ob = _capture.param_forms(
        "opm_f16acc_infer",
        [lnw, lnb, wa, wb, wo, bo],
        lambda: (
            lnw.detach().float().contiguous(),
            lnb.detach().float().contiguous(),
            wa.detach().to(bf).contiguous(),
            wb.detach().to(bf).contiguous(),
            wo.detach().to(torch.float16).contiguous(),  # colabfold-cuda's fp16 weight, k = (c, e)
            bo.detach().to(bf).float().contiguous(),
        ),
    )
    wg = _capture.param_forms("opm_fused_w_ce", [wo], lambda: wo.detach().to(bf).contiguous()) if F16ACC_GUARD else None
    sa, sb, up = _f16acc_scales(s)
    dkw = {} if (dmin, doff) == (1.0, 0.0) else {"dmin": float(dmin), "doff": float(doff)}
    # a word of its own for every call (stream-ordered caching allocator: concurrent streams and graphs never share one; a captured graph keeps
    # its address in its private pool, no allocation at replay). The prologue clears it (no memset node), the guard reads it after the kernel
    ovf = torch.empty(1, dtype=torch.int32, device=msa.device)
    _F16ACC_LAST_OVF[:] = [ovf]
    a2, bt, _stats, _mask16, bits = ext.opm_prologue_wide(
        m, mk, gam, bet, wa16, wb16, float(eps), False, None, False, f16sa=sa, f16sb=sb, f16ovf=ovf, **dkw
    )
    z = ext.opm_fused_infer_f16acc(a2, bt, bits, wo16, ob, residual, int(after), up, ovf, wguard=wg, **dkw)
    ctx.save_o = False
    ctx.after = bool(after)
    ctx.eps = eps
    return z


def _forward_wide(ctx, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, save_o, residual, save_stats, after, pbias=None, dmin=1.0, doff=0.0):
    """The wide composition (d_msa 64 / 128 / 256, d_pair 128 / 256 / 384 / 512, either normalisation order): the persistent TMA prologue
    (LN + both projections + mask -> A2 / BT, the statistics and the exact mask count), cuBLAS for the grouped outer product,
    and the epilogue, which cuts c_z into 128-wide slices.  `after` divides by the count after the projection and its bias."""
    bf = torch.bfloat16
    m = msa[0].contiguous()
    cm, cz = m.shape[2], wo.shape[0]
    n = m.shape[1]
    fused = _fused_enabled(m.shape[0], n, training=save_stats, cm=cm, cz=cz) and torch.cuda.get_device_capability(msa.device) == (9, 0)
    product_route = fused and _product_route_deep(m.shape[0], save_stats) and not save_o
    fused = fused and not product_route
    f16acc = _f16acc_eligible(m.shape[0], n, cm, cz, save_stats, pbias, msa.device)
    if f16acc:
        return _forward_f16acc(ctx, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, residual, after, dmin, doff)
    ext = _ext(msa.device, native=True, tma=False, cm=cm, cz=cz, fused=fused)
    mk = mask[0].contiguous()
    if mk.dtype != torch.bool:
        mk = mk != 0

    def forms():
        return (
            lnw.detach().float().contiguous(),
            lnb.detach().float().contiguous(),
            wa.detach().to(bf).contiguous(),
            wb.detach().to(bf).contiguous(),
            wo.detach().to(bf).contiguous(),
            bo.detach().to(bf).float().contiguous(),
            pbias.detach().float().contiguous() if pbias is not None else None,  # RoseTTAFold3's projection biases [left | right]
        )

    if save_stats:
        gam, bet, wa16, wb16, wo16, ob, pb = forms()
    else:  # inference: the kernel-dtype forms of the weights are made once while the weights are unchanged (no cast kernels per call)
        from foldjet_engine.kernels import _capture

        gam, bet, wa16, wb16, wo16, ob, pb = _capture.param_forms(
            "opm_wide_infer", [t for t in (lnw, lnb, wa, wb, wo, bo, pbias) if t is not None], forms
        )
    # inference: the epilogue takes the mask count from the mask bit rows (`norm` is that int32 [N, S/32] table), no separate count kernel;
    # the product route (depth > 4096) takes an fp32 [N, N] pair-count table (`_count_table`): the per-CTA popcount of two S / 8-byte bit
    # rows cost the epilogue 0.17 ms at S 8192 and ~0.4 ms at S 16384 (L 768); the table is a 44 us GEMM there
    dkw = {} if (dmin, doff) == (1.0, 0.0) else {"dmin": float(dmin), "doff": float(doff)}  # the pair divisor max(count, dmin) + doff
    a2, bt, stats, mask16, norm = ext.opm_prologue_wide(
        m, mk, gam, bet, wa16, wb16, float(eps), bool(save_stats), pb, bool(save_stats), **dkw
    )
    ctx.has_bias = pbias is not None
    if fused:  # inference: the products stay in shared memory (norm is the mask bit table here)
        z = _fused_infer(ext, a2, bt, norm, wo, ob, residual, int(after), dkw)
        o = None
    elif product_route:  # inference past depth 4096: cuBLAS product per row chunk + the epilogue on the pair-count table
        z = _product_epilogue(ext, a2, bt, _count_table(mask16, dmin, doff), wo16, ob, n, residual, after, dkw)
        o = None
    else:
        o = _gemm("o", a2, bt.t())  # the grouped outer product [(i,c), (j,e)]
        z = ext.opm_epilogue(o, norm, wo16, ob, n, n, residual, int(after), **dkw)
    ctx.save_o = bool(save_o)
    ctx.after = bool(after)
    ctx.save_for_backward(
        m,
        mask16,
        norm,
        a2,
        bt,
        stats,
        lnw,
        lnb,
        wa,
        wb,
        wo,
        bo,
        *((o,) if save_o else ()),
    )
    ctx.eps = eps
    return z


#: Small-S fused training switch (zero O / zero dO in HBM via opm_fused_cf + opm_bwd_fused, CM=64, CZ=128, S <= FUSED_TRAIN_MAX_S)
FUSED_TRAIN = True
FUSED_TRAIN_MAX_S = 128
FUSED_BWD_ZERO_DO = True


def _use_fused_train(s: int, n: int, cm: int, cz: int) -> bool:
    return FUSED_TRAIN and cm == CM and cz == CZ and s <= FUSED_TRAIN_MAX_S and s % 64 == 0 and n % 16 == 0


def _forward_train(ctx, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, residual, after, pbias, dmin, doff):
    """The H100 training forward at every width: one launch packs the weight forms of both passes, then the persistent TMA prologue, the grouped
    product (cuBLASLt) and the epilogue.  For small S (CM=64, CZ=128, S <= FUSED_TRAIN_MAX_S), runs zero-O fused forward (`opm_fused_cf`)
    so O [N*32, N*32] never touches HBM.  The weight forms the backward needs are kept."""
    m, mk = msa[0].contiguous(), mask[0].contiguous()
    if mk.dtype != torch.bool:
        mk = mk != 0
    s, n, cm, cz = m.shape[0], m.shape[1], m.shape[2], wo.shape[0]
    fused_train = _use_fused_train(s, n, cm, cz)
    ext = _ext(msa.device, native=True, cm=cm, cz=cz, fused=fused_train)
    gam, bet, wa16, wb16, wo16, ob, wot, bwp = packed = ext.opm_native_pack(
        [t.detach().contiguous() for t in (lnw, lnb, wa, wb, wo, bo)], False
    )
    dkw = {} if (dmin, doff) == (1.0, 0.0) else {"dmin": float(dmin), "doff": float(doff)}  # the pair divisor max(count, dmin) + doff
    if s % 128:  # S % 64 == 0 (e.g. AF3 depth 64): native 64-row WGMMA prologue (no 4x padding to 256)
        a2, bt, stats, mask16, norm = ext.opm_native_prologue(m, mk, packed, float(eps), True, True, **dkw)
    elif s % 256:  # a depth that is an odd multiple of 128 (`outer_product_mean` pads the other cases)
        a2, bt, stats, mask16, norm = ext.opm_native_prologue_tma(m, mk, packed, float(eps), True, True, **dkw)
    else:
        pb = pbias.detach().float().contiguous() if pbias is not None else None
        a2, bt, stats, mask16, norm = ext.opm_prologue_wide(m, mk, gam, bet, wa16, wb16, float(eps), True, pb, True, **dkw)
    if fused_train:
        z = ext.opm_fused_infer(a2, bt, norm, wo16, ob, residual, int(after), route=5, **dkw)
        o = msa.new_empty((0,))
    else:
        o = _gemm("o", a2, bt.t())  # the grouped outer product [(i,c), (j,e)]
        z = ext.opm_epilogue(o, norm, wo16, ob, n, n, residual, int(after))
    ctx.save_for_backward(m, mask16, norm, a2, bt, stats, lnw, lnb, wa, wb, wo, bo, o)
    ctx.packed = [gam, bet, wot, bwp]
    ctx.eps = eps
    return z


def _backward_train(ctx, dz):
    """Backward of `_forward_train`: dO and dWo (one kernel at d_pair 128, `opm_bwd_pair`), the products dA / dB, the prologue
    backward and its finish.  When O was omitted (small-S fused training), runs `opm_bwd_fused` (zero O / zero dO in HBM).
    Gradients come back in the parameters' dtype."""
    m, mask16, norm, a2, bt, stats, lnw, lnb, wa, wb, wo, bo, o = ctx.saved_tensors
    gam, bet, wot, bwp = ctx.packed
    s, n, cm, cz = m.shape[0], m.shape[1], m.shape[2], wo.shape[0]
    fused_train = o.numel() == 0
    ext = _ext(dz.device, native=True, cm=cm, cz=cz, fused=fused_train)
    if fused_train:
        if FUSED_BWD_ZERO_DO and s in (64, 128):
            dA, dB, dWo, dbo = ext.opm_bwd_fused_zero_do(dz[0].contiguous(), norm, wot, a2, bt, n, s, int(ctx.after))
        else:
            dO, dzp, dbo = ext.opm_dgrad(dz[0].contiguous(), norm, wot, n, n, int(ctx.after))
            dWo = ext.opm_bwd_dwo_prescaled(dzp, a2, bt, n, s)
            del dzp
            dA = _gemm("da", bt.t(), dO.t())
            dB = _gemm("db", a2.t(), dO)
            del dO
    elif cz == CZ:
        dO, dWo, dbo = ext.opm_bwd_pair(dz[0].contiguous(), norm, wot, o, n, n, int(ctx.after))
        dA = _gemm("da", bt.t(), dO.t())  # [s, (i,c)]: the prologue backward wants a row's channels contiguous
        dB = _gemm("db", a2.t(), dO)  # [s, (j,e)]
        del dO
    else:
        dO, dzp, dbo = ext.opm_dgrad(dz[0].contiguous(), norm, wot, n, n, int(ctx.after))
        dWo = ext.opm_dwo(dzp, o, n, n)
        del dzp
        dA = _gemm("da", bt.t(), dO.t())  # [s, (i,c)]: the prologue backward wants a row's channels contiguous
        dB = _gemm("db", a2.t(), dO)  # [s, (j,e)]
        del dO
    # the projection biases (RoseTTAFold3): left[s, i, c] = mask[s, i] (proj + b_L[c]), so db_L[c] = sum_{s, i} mask[s, i] dA[s, i, c]
    # (dA is the gradient of the grouped A2 in [s, (i, c)] order), one fp32-accumulated GEMV per side
    db = None
    if ctx.has_bias:
        mk = mask16.reshape(1, -1)
        db = torch.cat([torch.mm(mk, d.reshape(-1, CH), out_dtype=torch.float32).reshape(-1) for d in (dA, dB)])
    raw = [w.detach().contiguous() for w in (wa, wb)]  # dgamma, dbeta = sums over the parameters themselves, not their bf16 forms
    dm, dWa, dWb, dgam, dbet = ext.opm_prologue_bwd(dA, dB, m, stats, mask16, gam, bet, float(ctx.eps), bwp, n, s, True, raw)
    grads = _cast_cuda.cast(
        [dgam, dbet, dWa, dWb, dWo, dbo],
        [torch.float32 if p.dtype == torch.float32 else torch.bfloat16 for p in (lnw, lnb, wa, wb, wo, bo)],
        force=True,
    )
    return (dm.view(1, s, n, cm), None, *grads, None, None, db)


class _OpmMath(torch.autograd.Function):
    """OPM with optional residual; weights and returned gradients keep their own dtype."""

    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def forward(
        ctx,
        msa,
        mask,
        lnw,
        lnb,
        wa,
        wb,
        wo,
        bo,
        eps,
        save_o,
        residual=None,
        save_stats=True,
        after=False,
        pbias=None,
        dmin=1.0,
        doff=0.0,
    ):
        if save_stats and save_o and torch.cuda.get_device_capability(msa.device) == (9, 0):
            return _forward_train(ctx, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, residual, after, pbias, dmin, doff)
        cm, cz = msa.shape[3], wo.shape[0]
        path = _h100_path(msa.shape[1], msa.shape[2], training=save_stats)
        if (
            (cm, cz) != (CM, CZ)
            or after
            or pbias is not None
            or (path == "legacy" and _CUDA_PROLOGUE_FOR_LEGACY)
            or _wide_prologue_deep(msa.shape[1], save_stats)
            or _f16acc_eligible(msa.shape[1], msa.shape[2], cm, cz, save_stats, pbias, msa.device)
        ):
            return _forward_wide(
                ctx,
                msa,
                mask,
                lnw,
                lnb,
                wa,
                wb,
                wo,
                bo,
                eps,
                save_o,
                residual,
                save_stats,
                after,
                pbias,
                dmin,
                doff,
            )
        owned = _owned_blas_for(msa.shape[1], msa.shape[2], training=save_stats)
        fused = (
            path != "legacy"
            and _fused_enabled(msa.shape[1], msa.shape[2], training=save_stats)
            and torch.cuda.get_device_capability(msa.device) == (9, 0)
        )
        ext = _ext(
            msa.device,
            native=path != "legacy",
            tma=path == "tma",
            epi_tma=not fused and _epilogue_tma_enabled(msa.shape[1], msa.shape[2], training=save_stats),
            epi_half=not fused and _epilogue_half_enabled(msa.shape[1], msa.shape[2], training=save_stats),
            fused=fused,
        )
        if torch.cuda.get_device_capability(msa.device) == (10, 0):
            z, m, mk, bits, a2, bt, stats, o = _forward_sm100(ext, msa, mask, lnw, lnb, wa, wb, wo, bo, eps, residual, save_stats)
            ctx.save_o = bool(save_o)
            ctx.save_for_backward(
                m,
                mk,
                bits,
                a2,
                bt,
                stats,
                lnw,
                lnb,
                wa,
                wb,
                wo,
                bo,
                *((o,) if save_o else ()),
            )
            ctx.eps = eps
            return z
        bf = torch.bfloat16
        if path != "legacy":
            m = msa[0]
            if save_stats:
                packed = ext.opm_native_pack([lnw, lnb, wa, wb, wo, bo], False)
            else:  # inference: no transposed Wo / backward weight; the packed forms are cached while the weights are unchanged
                from foldjet_engine.kernels import _capture

                packed = _capture.param_forms(
                    "opm_native_pack_infer",
                    [lnw, lnb, wa, wb, wo, bo],
                    lambda: ext.opm_native_pack([lnw, lnb, wa, wb, wo, bo], True),
                )
            prologue = ext.opm_native_prologue_tma if path == "tma" else ext.opm_native_prologue
            # inference: the mask count is taken by the epilogue from the mask bit rows (`norm` is then that int32 [N, S/32] table)
            dkw = (
                {} if (dmin, doff) == (1.0, 0.0) else {"dmin": float(dmin), "doff": float(doff)}
            )  # the pair divisor max(count, dmin) + doff
            a2, bt, stats, mask16, norm = prologue(m, mask[0], packed, float(eps), save_stats, save_stats, **dkw)
            n = m.shape[1]
            if fused:  # inference: the products stay in shared memory (norm is the mask bit table here)
                z = _fused_infer(ext, a2, bt, norm, wo, packed[5], residual, 0, dkw)
                o = None
            else:
                o = _owned_mm(a2, bt.t(), owned)
                z = ext.opm_epilogue(o, norm, packed[4], packed[5], n, n, residual, **dkw)
            ctx.save_o = bool(save_o)
            ctx.save_for_backward(
                m,
                mask16,
                norm,
                a2,
                bt,
                stats,
                lnw,
                lnb,
                wa,
                wb,
                wo,
                bo,
                *((o,) if save_o else ()),
            )
            ctx.eps = eps
            return z
        m = msa[0].contiguous()
        mask16 = mask[0].to(bf).contiguous()
        _s, n = m.shape[0], m.shape[1]
        a2, bt, stats = fused_prologue(
            m,
            mask16,
            lnw.detach().float().contiguous(),
            lnb.detach().float().contiguous(),
            eps,
            wa.detach().to(bf).t().contiguous(),
            wb.detach().to(bf).t().contiguous(),
            save_stats=save_stats,
        )
        o = torch.matmul(a2, bt.t())  # the grouped outer product [(i,c), (j,e)], cuBLAS NT
        mf = mask16.float()
        norm = (
            (mf.t() @ mf).clamp_(min=dmin) + doff
        ).contiguous()  # the module's own fp32 pair divisor (the mask count clamped at 1 by default)
        z = ext.opm_epilogue(
            o,
            norm,
            wo.detach().contiguous().to(bf),
            bo.detach().to(bf).float().contiguous(),
            n,
            n,
            residual,
        )
        ctx.save_o = bool(save_o)
        ctx.save_for_backward(
            m,
            mask16,
            norm,
            a2,
            bt,
            stats,
            lnw,
            lnb,
            wa,
            wb,
            wo,
            bo,
            *((o,) if save_o else ()),
        )
        ctx.eps = eps
        return z  # the epilogue already returns [1, N, N, c_z]

    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def backward(ctx, dz):
        if ctx.packed:
            return _backward_train(ctx, dz)
        bf = torch.bfloat16
        saved = ctx.saved_tensors
        m, mask16, norm, a2, bt, stats, lnw, lnb, wa, wb, wo, bo = saved[:12]
        o = saved[12] if ctx.save_o else None
        n = m.shape[1]
        ext = _ext(dz.device)
        # sm_100a: `mask16` is the bool mask, `norm` the bit mask, `stats` [N][S][2] -- see _forward_sm100
        dO, dzp, dbo = ext.opm_dgrad(
            dz[0].contiguous(),
            norm,
            wo.detach().to(bf).contiguous(),
            n,
            n,
            int(bo.dtype == bf),
        )
        dA = torch.mm(bt.t(), dO.t())  # [s, (i,c)]
        dB = torch.mm(a2.t(), dO)  # [s, (j,e)]
        del dO
        if o is None:
            o = torch.matmul(a2, bt.t())
        dWo = ext.opm_dwo(dzp, o, n, n, int(wo.dtype == bf))  # gradients come back in the parameters' dtype
        del o
        dm, dWa, dWb, dgam, dbet = ext.opm_prologue_bwd(
            dA,
            dB,
            m,
            stats,
            mask16,
            lnw.detach(),
            lnb.detach(),
            wa.detach().to(bf).contiguous(),
            wb.detach().to(bf).contiguous(),
        )
        return (
            dm,
            None,
            dgam.to(lnw.dtype),
            dbet.to(lnb.dtype),
            dWa.to(wa.dtype),
            dWb.to(wb.dtype),
            dWo.to(wo.dtype),
            dbo.to(bo.dtype),
            None,
            None,
        )


def outer_product_mean(
    module, msa: torch.Tensor, mask: torch.Tensor, residual: torch.Tensor | None = None, *, with_bias: bool = True
) -> torch.Tensor:
    """OPM with optional pair residual fused into the CUDA epilogue; no OPM dropout in the model.

    ``with_bias=False`` ignores the module's projection biases (``to_left.bias`` / ``to_right.bias``): the caller adds their terms itself;
    with the biases passed here as well they would be counted twice.

    A length that is not a multiple of 64 or an MSA depth that is not a multiple of 256 is padded with rows that carry mask 0
    (they add nothing to any count or product and the prologue zeroes their projections), and the pair output is cut back; the
    gradient to the padded rows is dropped by the pad's own backward.  The pair residual is fused only for an unpadded length."""
    eps = float(getattr(module.ln_msa, "eps", 1e-5))
    after = not getattr(module, "normalize_before_proj", True)
    cz = module.to_out.weight.shape[0]
    n0 = msa.shape[2]
    msa_in = msa
    dmin, doff = divisor_params(module, msa.shape[1])  # before the depth is padded
    # Training at MiniWorld's widths (AF3 normalisation order, no projection bias, the BF16 products): the TMA prologue and the prologue
    # backward take a depth that is a multiple of 128 (depth 384 of Boltz-2 / MiniWorld: no 33 % padded rows in the products), else 256.
    from foldjet_engine.kernels.integrations import opm_fp8
    from foldjet_engine.kernels.integrations import opm_fp8_train as _fp8

    fp8_train = _fp8.MODE is not None
    h100 = torch.cuda.get_device_capability(msa.device) == (9, 0)
    if torch.is_grad_enabled():
        fits = not after and (msa.shape[3], cz) == (CM, CZ) and not (with_bias and module.to_left.bias is not None) and not fp8_train
    else:  # inference: the wide prologue works on 128-row tiles, so no kernel needs the 128 masked rows more (off with the opt-in FP8 route, S % 256)
        fits = DEPTH128_INFER and opm_fp8.POLICY not in ("bound", "calib")
    s_mult = 64 if (h100 and fits and torch.is_grad_enabled()) else (128 if h100 and fits else 256)
    pn, ps = -n0 % 64, -msa.shape[1] % s_mult
    if torch.is_grad_enabled() and s_mult == 64:
        s_pad = msa.shape[1] + ps
        if s_pad % 256 and s_pad % 128 == 0 and s_pad not in _TMA_TRAIN_DEPTHS:
            ps += 128  # odd multiples of 128 outside _TMA_TRAIN_DEPTHS pad to 256; odd multiples of 64 run opm_native_prologue directly
    if pn or ps:
        msa = torch.nn.functional.pad(msa, (0, 0, 0, pn, 0, ps))
        mask = torch.nn.functional.pad(mask, (0, pn, 0, ps))
    fuse = residual is not None and not pn and residual.dtype == msa.dtype and residual.shape == (1, msa.shape[2], msa.shape[2], cz)
    r = residual.contiguous() if fuse and residual is not None else msa.new_empty((0,))
    # RoseTTAFold3: the left | right projection biases as one fp32 vector (an empty tensor: no biases)
    pbias = (
        torch.cat([module.to_left.bias, module.to_right.bias])
        if with_bias and module.to_left.bias is not None
        else msa.new_empty((0,), dtype=torch.float32)
    )
    tensors = [
        msa.contiguous(),
        mask,
        module.ln_msa.weight,
        module.ln_msa.bias,
        module.to_left.weight,
        module.to_right.weight,
        module.to_out.weight,
        module.to_out.bias,
        r,
        pbias,
    ]
    if torch.is_grad_enabled():
        save_o = True
        # EXPERIMENTAL opt-in (FOLDJET_ENGINE_OPM_FP8_TRAIN / FOLDJET_ENGINE_FP8_TRAIN): FP8 products in forward and backward; off by
        # default
        from foldjet_engine.kernels.integrations import opm_fp8_train

        if opm_fp8_train.MODE is not None and opm_fp8_train.serves(msa, msa.shape[3], cz):
            out = opm_fp8_train.apply(tensors, eps, after, dmin, doff)
        else:
            out = OpmTrainFn.apply(*tensors, eps, save_o, after, dmin, doff)
        if torch.cuda.get_device_capability(msa.device) == (9, 0):
            from foldjet_engine.kernels.integrations.token_dit_train import (
                _native_caller_output,
            )

            leaves = (msa_in, *module.parameters(), *((residual,) if fuse else ()))
            out = _native_caller_output(out, *leaves, force=True)
    else:
        out = _inference_op(tensors, eps, after, dmin, doff)
    if pn:
        out = out[:, :n0, :n0]
    return out + residual if residual is not None and not fuse else out


class _SavedContext:
    eps: float
    save_o: bool
    after: bool = False
    has_bias: bool = False
    packed: list | None = None  # `_forward_train`'s weight forms

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


def _forward_fake(args, eps, save_o, after, dmin=1.0, doff=0.0):
    m = args[0]
    _, s, n, _ = m.shape
    CZ = args[6].shape[0]  # d_pair of this call (the module-level CZ is MiniWorld's)
    if torch.cuda.get_device_capability(m.device) == (
        10,
        0,
    ):  # sm_100a keeps (nothing for the mask, its bits, A2, BT, stats [N, S, 2])
        return [
            torch.empty((1, n, n, CZ), device=m.device, dtype=torch.bfloat16),
            torch.empty((0,), device=m.device, dtype=m.dtype),
            torch.empty((n, s // 32), device=m.device, dtype=torch.int32),
            torch.empty((n * CH, s), device=m.device, dtype=torch.bfloat16),
            torch.empty((n * CH, s), device=m.device, dtype=torch.bfloat16),
            torch.empty((n, s, 2), device=m.device, dtype=torch.float32),
            torch.empty(
                (n * CH, n * CH) if save_o else (0,),
                device=m.device,
                dtype=torch.bfloat16,
            ),
        ]
    return [
        torch.empty((1, n, n, CZ), device=m.device, dtype=torch.bfloat16),
        torch.empty((s, n), device=m.device, dtype=torch.bfloat16),
        torch.empty((n, n), device=m.device, dtype=torch.float32),
        torch.empty((n * CH, s), device=m.device, dtype=torch.bfloat16),
        torch.empty((n * CH, s), device=m.device, dtype=torch.bfloat16),
        torch.empty((s, n, 2), device=m.device, dtype=torch.float32),
        torch.empty((n * CH, n * CH) if save_o else (0,), device=m.device, dtype=torch.bfloat16),
        *(
            torch.empty(shape, device=m.device, dtype=dt)  # `_forward_train`: gamma, beta, Wo^T, (gamma .* [Wa | Wb])^T
            for shape, dt in (
                ((m.shape[3],), torch.float32),
                ((m.shape[3],), torch.float32),
                ((CH * CH, CZ), torch.bfloat16),
                ((m.shape[3], 2 * CH), torch.bfloat16),
            )
            if save_o
        ),
    ]


from foldjet_engine.kernels._compile import opaque


@opaque(fake=_forward_fake, name="opm_h100_fwd")
def _forward_op(
    args: list[torch.Tensor], eps: float, save_o: bool, after: bool, dmin: float = 1.0, doff: float = 0.0
) -> list[torch.Tensor]:
    ctx = _SavedContext()
    msa, mask, lnw, lnb, wa, wb, wo, bo = args[:8]
    out = _OpmMath.forward(
        ctx,
        msa,
        mask,
        lnw,
        lnb,
        wa,
        wb,
        wo,
        bo,
        eps,
        save_o,
        residual=args[8] if args[8].numel() else None,
        after=after,
        pbias=args[9].detach() if args[9].numel() else None,
        dmin=dmin,
        doff=doff,
    )
    sv = ctx.saved_tensors
    kept = list(sv[1:6])
    if sv[1].dtype == torch.bool:
        kept[0] = args[0].new_empty((0,))  # sm_100a keeps the bool mask itself, a view of an input: re-derived in the backward
    return [out, *kept, sv[12] if save_o else args[0].new_empty((0,)), *(ctx.packed or ())]


def _backward_fake(args, kept, dz, eps, save_o, after):
    return [torch.empty_like(args[i]) for i in (0, 2, 3, 4, 5, 6, 7, 9)]


@opaque(fake=_backward_fake, name="opm_h100_bwd")
def _backward_op(
    args: list[torch.Tensor],
    kept: list[torch.Tensor],
    dz: torch.Tensor,
    eps: float,
    save_o: bool,
    after: bool,
) -> list[torch.Tensor]:
    ctx = _SavedContext()
    ctx.eps = eps
    ctx.save_o = save_o
    ctx.after = after
    ctx.has_bias = bool(args[9].numel())
    k5 = list(kept[:5])
    if k5[0].numel() == 0:
        k5[0] = args[1][0] if args[1].dtype == torch.bool else args[1][0] != 0
    ctx.saved_tensors = (args[0][0], *k5, *args[2:8], *((kept[5],) if save_o else ()))
    ctx.packed = list(kept[6:])
    gradients = cast("tuple[Any, ...]", _OpmMath.backward(ctx, dz))  # 10 slots, 11 with the projection biases
    db = gradients[10].to(args[9].dtype) if ctx.has_bias else args[9].new_empty((0,))
    return [*(gradients[i] for i in (0, 2, 3, 4, 5, 6, 7)), db]


class OpmTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        tensors = list(args[:10])
        ctx.eps, ctx.save_o, ctx.after, dmin, doff = args[
            10:
        ]  # (dmin, doff): the pair divisor max(count, dmin) + doff; the backward reads it off the saved table
        ctx.has_residual = bool(tensors[8].numel())
        ctx.has_bias = bool(tensors[9].numel())
        out, *kept = _forward_op(tensors, ctx.eps, ctx.save_o, ctx.after, dmin, doff)
        ctx.save_for_backward(*tensors, *kept)
        return out

    @staticmethod
    def backward(ctx, dz):
        vals = ctx.saved_tensors
        grads = _backward_op(list(vals[:10]), list(vals[10:]), dz, ctx.eps, ctx.save_o, ctx.after)
        return (
            grads[0],
            None,
            *grads[1:7],
            dz if ctx.has_residual else None,
            grads[7] if ctx.has_bias else None,
            None,
            None,
            None,
            None,
            None,
        )


def _inference_fake(args, eps, after, dmin=1.0, doff=0.0):
    m = args[0]
    return torch.empty(
        (1, m.shape[2], m.shape[2], args[6].shape[0]),
        device=m.device,
        dtype=torch.bfloat16,
    )


@opaque(fake=_inference_fake, name="opm_h100_infer")
def _inference_op(args: list[torch.Tensor], eps: float, after: bool, dmin: float = 1.0, doff: float = 0.0) -> torch.Tensor:
    # No training activations or LN statistics escape the inference boundary.
    if torch.cuda.get_device_capability(args[0].device) == (10, 0):
        return _forward_sm100(
            _ext(args[0].device),
            *args[:8],
            eps=eps,
            residual=args[8] if args[8].numel() else None,
            save_stats=False,
        )[0]
    # EXPERIMENTAL opt-in (FOLDJET_ENGINE_OPM_FP8): e4m3 grouped product; off by default
    from foldjet_engine.kernels.integrations import opm_fp8

    if opm_fp8.serves(args):
        z = opm_fp8.inference(args, eps, after, dmin, doff)
        if z is not None:
            return z
    msa, mask, lnw, lnb, wa, wb, wo, bo = args[:8]
    return _OpmMath.forward(
        _SavedContext(),
        msa,
        mask,
        lnw,
        lnb,
        wa,
        wb,
        wo,
        bo,
        eps,
        False,
        residual=args[8] if args[8].numel() else None,
        save_stats=False,
        after=after,
        pbias=args[9] if args[9].numel() else None,
        dmin=dmin,
        doff=doff,
    )
