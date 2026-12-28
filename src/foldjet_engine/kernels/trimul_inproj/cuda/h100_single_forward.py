# SPDX-License-Identifier: Apache-2.0
# Patches tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) and b200style/k3.cu, which is built on it, into the build sources;
# modified 2026-12-28. See licenses/THIRD_PARTY_NOTICES.md.
"""Training forward of the D128 single-direction TriMul (``h100_single``): one weight-preparation launch, K1 and K3.

K1 is the inference K1 body with three consumer warpgroups and resident weights. It also saves x_n = LN_in(x) for the backward: the
normalised rows go back into the x tile's shared memory (the fragment layout is the tile's) and leave by one TMA store per warpgroup, whole
128-byte rows, instead of 4-byte global stores (30 us of the 124 us K1 at L512); the tile is released for the next x load once that store has
read it. Planes and x_n are bit-identical to ``h100_native.Front``'s.

K3 is the inference K3 (LayerNorm affines folded into the weights) with the dropout scale: a CTA keeps the scale rows of its tokens in
registers and reads them again only when its token columns change. ``output_grid`` picks a CTA count for which they never do."""

import hashlib
from functools import lru_cache

import torch

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._device import num_sms
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as K
from foldjet_engine.kernels.trimul_inproj.cuda import h100_uni_wide_inference as I
from foldjet_engine.kernels.trimul_inproj.cuda import h100_wide_inference as WI

D = 128
#: K1 tiles (BI, BJ, NSLOT, SKCH, MINB, schedule): 192 tokens, or 128 where those tiles all fit one wave (L128, one sample)
K1_TILE = (3, 64, 8, 2, 1, 1)
K1_TILE_ONE_WAVE = (2, 64, 8, 2, 1, 1)
#: K3 operand-ring stages and residual / output tiles per warpgroup
K3_STAGES, K3_XBUF = 4, 2


def _sub(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new)


# ------------------------------------------------------------------------------------------------------------------ weight preparation
@T.device_cache
def _prep_kernel():
    path = T.compile(T.SOURCES / "single_forward/prep.cu", ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo"])
    return T.load_unit(str(path), "single_prep").kernel("single_prep")


def _needs_copy(weights):
    """The weights (wl, wlg, wr, wrg, wg, wp) without a dense bf16 storage of their own."""
    return [i for i, w in enumerate(weights) if w.dtype != torch.bfloat16 or not w.is_contiguous()]


def _prepare_fake(weights, gi, bi, go, bo):
    """[w1, folded W_out, folded W_gate, fold vectors, one bf16 copy per ``_needs_copy`` weight]."""
    new = lambda *shape, dtype=torch.bfloat16: torch.empty(shape, device=gi.device, dtype=dtype)
    return [new(4 * D, D), new(D, D), new(D, D), new(4, D, dtype=torch.float32), *(new(D, D) for _ in _needs_copy(weights))]


@opaque(fake=_prepare_fake, name="trimul_h100_single_train_prepare")
def _prepare(weights: list[torch.Tensor], gi: torch.Tensor, bi: torch.Tensor, go: torch.Tensor, bo: torch.Tensor) -> list[torch.Tensor]:
    """One launch: see ``h100_sources/single_forward/prep.cu``."""
    if any(w.shape != (D, D) or w.dtype not in (torch.bfloat16, torch.float32) for w in weights):
        raise ValueError("the D128 weight preparation takes [128, 128] BF16 / FP32 matrices")
    out = _prepare_fake(weights, gi, bi, go, bo)
    w1, wpf, wgf, vec, *copies = out
    casts = [None] * 6
    for i, c in zip(_needs_copy(weights), copies, strict=True):
        casts[i] = c
    with T.native_context(gi.device):
        fields = [*weights, *casts, w1, go, bo, gi, bi, wpf, wgf, vec, *(w.stride(0) for w in weights), *(w.stride(1) for w in weights)]
        fields += [int(w.dtype == torch.float32) for w in weights]
        _prep_kernel().launch((6 * D // 4, 1, 1), (128, 1, 1), [T._launch_module().Struct(fields)])
    return out


def prepare(weights, gi, bi, go, bo):
    """(the six matrices as dense bf16, [w1, folded W_out, folded W_gate, fold vectors])."""
    w1, wpf, wgf, vec, *copies = _prepare(list(weights), gi, bi, go, bo)
    dense = list(weights)
    for i, c in zip(_needs_copy(weights), copies, strict=True):
        dense[i] = c
    return dense, [w1, wpf, wgf, vec]


# --------------------------------------------------------------------------------------------------------------------------------- K1
def _patch_k1(source):
    """x_n through the z tile's shared memory and TMA; the elected thread of each warpgroup releases the tile after that store's read."""
    source = _sub(
        source,
        "struct K1ParamsQ : K1Params {",
        "struct K1ParamsX : K1Params { CUtensorMap tm_x; };   // x_n store map, box [64][BJ][64 / BJ]\nstruct K1ParamsQ : K1Params {",
    )
    at = source.index("template <class G, bool HAS_MASK, int LNM, bool SAVE")
    head, body = source[:at], source[at:]
    body = _sub(body, "mbar_init(barA_empty, 4 * G::NCWG);", "mbar_init(barA_empty, G::NCWG);")
    body = _sub(body, "if (lane == 0) mbar_arrive(barA_empty);", "")
    start = body.index("    if (EMITX) {")
    end = body.index("    if (SAVE) {", start)
    emit = """    {
      static_assert(EMITX && TMAST && G::SCHED == 1 && !G::ZF32, "x_n by TMA from the z tile");
      const int xm = lane >> 3, xrow = rho0 + (lane & 7) + ((xm & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
        stsm_x4(sA_u + (uint32_t)((ks >> 2) * G::CHUNK_BYTES) + swz128((uint32_t)xrow, (uint32_t)(((ks & 3) * 16 + ((xm & 2) ? 8 : 0)) * 2)), fa[ks][0], fa[ks][1], fa[ks][2], fa[ks][3]);
      fence_proxy_async();
      named_bar_sync(bar_id, 128);
      if (st_elect) {
#pragma unroll
        for (int kc = 0; kc < G::NKCA; ++kc) tma_store_3d(&p.tm_x, sA + kc * G::CHUNK_BYTES + cw * 8192, kc * G::CHUNK_CH, jw, iw);
        tma_store_commit();
      }
    }
"""
    body = body[:start] + emit + body[end:]
    store = (
        "        named_bar_sync(bar_id, 128);\n"
        "        if (st_elect) { tma_store_3d(&p.tm_ab, sStage + cw * (2 * G::STG) + (b & 1) * G::STG, jw, iw, G::CPB * b); tma_store_commit(); }\n"
        "      } else if (TMN_K1_WARPSTORE != 0) {"
    )
    # block 0's tma_store_wait_read<0> just above covers the x_n store
    return head + _sub(body, store, "        if (st_elect && b == 0) mbar_arrive(barA_empty);\n" + store)


@lru_cache(None)
def _k1_headers():
    base = K._headers(False)
    texts = {name: T.read_header(base / name) for name in ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")}
    texts["tmn_kernels.cuh"] = _patch_k1(texts["tmn_kernels.cuh"])
    dest = T.cache_dir() / ("single_front_" + hashlib.sha256("".join(texts.values()).encode()).hexdigest()[:16])
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


@T.device_cache
def front_kernel(tile):
    a, b, slots, sk, mb, schedule = tile
    body = (
        '#include "tmn_kernels.cuh"\n'
        f"using C=tmn::K1Cfg<{D},{D},false,{a},{b},{slots},{sk},{schedule}>;\n"
        'extern "C" __global__ __launch_bounds__(C::NTHR,C::MINB) void mw_single_k1_save(__grid_constant__ const tmn::K1ParamsX p){'
        "tmn::sm90::k1_body<C,true,1,true,true,1,tmn::K1ParamsX>(p);}\n"
    )
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-I{_k1_headers()}", f"-DMW_MINB={mb}"]
    flags += [
        "-DMW_K1_STREAM=1",
        "-DTMN_MASK_TEMPLATE=1",
        "-DTMN_WSKIP=1",
    ]  # (no TMN_SIGMOID_TANH: planes bit-identical to h100_native.Front)
    smem = I._k1_smem(D, (*tile[:5], 2))
    kernel = T.load_unit(str(T.compile_text(body, flags)), "single_k1_save").kernel("mw_single_k1_save")
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def front_tile(rows, n, sms):
    return K1_TILE_ONE_WAVE if -(-rows // 2) * -(-n // 64) <= sms else K1_TILE


def front(x, w1, mask, gi, bi, ab, xn, xs):
    """x [rows, n, 128] (rows = B n), mask bf16 [rows, n] -> planes ab [256, rows, n], x_n like x, LN_in (mean, rstd) xs [rows n, 2]."""
    rows, n = x.shape[0], x.shape[1]
    sms = num_sms(x.device.index)
    tile = front_tile(rows, n, sms)
    a, b = tile[:2]
    kernel, smem = front_kernel(tile)
    tj = -(-n // b)
    tiles = -(-rows // a) * tj
    fields = [
        I._map(x, [64, b, a], [D, n, rows], [D * 2, n * D * 2]),
        I._map(w1, [64, 64], [D, 4 * D], [D * 2]),
        I._map(ab, [64, 1, 32], [n, rows, 2 * D], [n * 2, rows * n * 2]),
        mask, gi, bi, ab, xs, xn,
        n, n, tj, tiles, 1, n, 1, 1e-5, n * D, D, 0, 0,
        0 if rows == n else rows,  # K1Params.rows (batched samples; 0 = one sample)
        0,  # stats_t
        I._map(xn, [64, b, 64 // b], [D, n, rows], [D * 2, n * D * 2]),
    ]  # fmt: skip
    kernel.launch((min(tiles, sms), 1, 1), (128 * (a * b // 64 + 1), 1, 1), [T._launch_module().Struct(fields)], smem)


# --------------------------------------------------------------------------------------------------------------------------------- K3
def _patch_k3(source):
    for anchor in ("if (p.pv)", "if (p.mu)"):  # nothing saved here: the backward recomputes P, G and the LN_out statistics
        source = _sub(source, anchor, "if constexpr (false)")
    loop = "  for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {\n    const int tok0 = tile * MT + 64 * w;"
    source = _sub(
        source,
        loop,
        "  uint32_t dsr[NACC / 2];                                         // the dropout scale of rows A / B, kept while the token columns stay\n"
        "  const bf* dskey = nullptr;\n"
        "#pragma unroll\n  for (int i = 0; i < NACC / 2; ++i) dsr[i] = 0u;\n" + loop,
    )
    blocks = "    for (int cb = 0; cb < NCB; ++cb) {\n      const int xbi"
    load = """    static_assert(NCB == 1, "one column block");
    const bf* const dk = dsb + (size_t)(tok0 % p.L) * D;
    if (dk != dskey) {
      dskey = dk;
#pragma unroll
      for (int g = 0; g < NACC / 4; ++g) {
        dsr[2 * g] = ldg32(dk + (size_t)rowA * D + 8 * g + q2);
        dsr[2 * g + 1] = ldg32(dk + (size_t)rowB * D + 8 * g + q2);
      }
    }
"""
    source = _sub(source, blocks, load + blocks)
    start = source.index("        if (p.ds) {")
    end = source.index("        const float ya0", start)
    use = (
        "        da = make_float2(bf16lo(dsr[2 * g]), bf16hi(dsr[2 * g]));\n"
        "        db = make_float2(bf16lo(dsr[2 * g + 1]), bf16hi(dsr[2 * g + 1]));\n"
    )
    return _sub(source[:start] + use + source[end:], "mw_b200style_k3", "mw_single_k3_drop")


@T.device_cache
def output_kernel():
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-I{K._headers()}", f"-I{T.SOURCES / 'wide_forward'}"]
    flags += [f"-DWIDTH={D}", f"-DHIDDEN={D}", f"-DBLOCKN={D}", f"-DSTAGES={K3_STAGES}", f"-DXBUF={K3_XBUF}", "-DGFOLD=1"]
    flags += ["-DTMN_SIGMOID_TANH=1", "-DMW_MINB=1", "-DMW_K1_STREAM=1", *K.K3_PIPE]
    kernel = T.load_unit(str(T.compile_text(_patch_k3((K.R / "k3.cu").read_text()), flags)), "single_k3_drop").kernel("mw_single_k3_drop")
    smem = WI._k3_smem(D, D, K3_STAGES) + (K3_XBUF - 1) * (2 * 64 * D * 2 + 16)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def output_grid(tiles, n, sms):
    """CTAs of K3: the largest multiple of a pair row's tiles (each CTA then keeps its token columns, so its dropout-scale rows), unless that
    costs another wave."""
    row = n // 128
    grid = sms // row * row
    return min(tiles, grid if grid and -(-tiles // grid) == -(-tiles // sms) else sms)


def output(x, tri, xs, wpf, wgf, vec, ds):
    """y [B, n, n, 128] = x + ds sigmoid(G) P from tri [128, B n, n], the LN_in statistics xs and the folded weights; ds [B n, 128]."""
    n = x.shape[1]
    m = x.numel() // D
    y = T.take_output(x)
    kernel, smem = output_kernel()
    tokens = lambda t, box: I._map(t, [64, box], [D, m], [D * 2])
    weights = lambda w: I._map(w, [64, D], [D, D], [D * 2])
    fields = [I._map(tri, [64, 64], [m, D], [m * 2]), tokens(x, 128), weights(wpf), weights(wgf), tokens(x, 64), tokens(y, 64)]
    fields += [vec, xs, m, m // 128, ds, None, None, None, None, n]
    grid = output_grid(m // 128, n, num_sms(x.device.index))
    kernel.launch((grid, 1, 1), (384, 1, 1), [T._launch_module().Struct(fields)], smem)
    return y
