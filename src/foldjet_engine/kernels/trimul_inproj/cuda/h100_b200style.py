# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""Hopper port of the B200 wide TriMul fusion algorithm (selected by ``kernels.integrations.trimul_h100`` wherever it is faster).

K1 writes gated planes and LN_in statistics; folded K3 writes y, projection,
gate and LN_out statistics. Neither normalized output rows nor front
preactivations survive forward. Backward uses B200's folding identities and
recomputes front preactivations in a WGMMA K1 epilogue. No architecture-100
instructions are imported: the shared B200 auxiliary sources are plain CUDA.
"""
from foldjet_engine import _switches as _sw
# history: docs/version_history/kernels.trimul_inproj.cuda.h100_b200style.md

import functools
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from foldjet_engine.kernels._device import num_sms
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._grad_into import grad_slots
from . import _h100_runtime as T
from . import h100_uni_wide_inference as I
from . import h100_wide_inference as BI
from ._h100_bmm_lt_uni import LT_UNI
from ._h100_pack import owned_bf16_mask, pack_into_cuda, cast_training_weights

R = T.SOURCES / "b200style"
WIDTHS = (256, 384, 512)
#: Inference at L % 128 == 64 on the any-L row form instead of the token-flat kernels (``integrations.trimul_h100.ROWPAD_ODD64``)
ROWPAD_ODD64 = _sw.ENV.get("FJ_TM_ROWPAD64", "0") == "1"
#: A/B measurement switch (default off): the any-L form at L % 128 == 0 as well (``integrations.trimul_h100.ROWPAD_EVEN128``)
ROWPAD_EVEN128 = _sw.ENV.get("FJ_TM_ROWPAD_EVEN128", "0") == "1"
#: Inference-only widths (Mol-1: pair = hidden = 448 / 320, 7 x 64 and 5 x 64): one direction, no grad. The direct K1 (K1Cfg<D, D>) and the
#: static K3 whose last column block is narrower than the others (``h100_b200style_static``: 448 = 256 + 192, 320 = 192 + 128); no
#: training build exists for them (``integrations.trimul_h100`` serves them for inference only).
INFER_WIDTHS = (320, 448)
#: The wave-balanced K3 schedule (h100_b200style_balance) for the inference calls whose last wave of token tiles is mostly idle
BALANCE_K3 = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_K3_BALANCE", "1") != "0"
#: D256 one-direction inference at L192 (len64): the ring-schedule K1 on the wave-balanced schedule (h100_b200style_balance.patch_ring: 288 tiles
#: on 132 SMs ran as 3 waves of one tile, 2.18 of work); planes bit-identical to the unbalanced ring K1. 320 / 448 / 704 measured no gain or slower.
ODD64_BALANCE = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_D256_ODD64_BALANCE", "1") != "0"
ODD64_BAL_N: dict = {256: (192,)}
#: D256 one-direction inference: the lengths whose ring K1 claims its tiles dynamically (h100_b200style_balance.patch_ring_dyn)
DYN_K1 = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_K1_DYNAMIC", "1") != "0"
DYN_K1_N: dict = {256: (320,)}
#: One-direction incoming inference, one sample: pair width -> the lengths whose K1 reads the pair transposed (``front(transposed=True,
#: stats_t=True)``: planes in the K-major, outgoing form, LN statistics at the swapped token) so the contraction runs the NT form, which
#: cuBLAS runs 5 % faster than the TN form there (D128 L832: 673 -> measured in docs/h100/trimul.md). Planes are exact transposes: t, y bit-identical.
INCOMING_TRANSPOSED: dict = {128: (832,)}
INCOMING_TRANSPOSED_ON = INCOMING_TRANSPOSED if _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_INCOMING_TRANSPOSED", "1") != "0" else {}
#: ... and the lengths whose self-paced K1 / K3 run in that form (measured on the module: the NT contraction saves more than the
#: transposed read of the pair costs; at the other lengths the two forms tie or the transposed read loses: docs/h100/trimul.md)
INCOMING_TRANSPOSED_SELF: dict = {128: (320, 1152, 1216, 1408, 1472)} if INCOMING_TRANSPOSED_ON else {}

#: ... and for the training forward's TMA-saving K3 (k3d384_tmasave.cu at D320 / D384 / D448, k3tmasave.cu at D512; one column block at D256 cannot split)
BALANCE_K3_SAVE = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_K3_SAVE_BALANCE", "1") != "0"
BALANCE_SAVE_WIDTHS = (320, 384, 448, 512)
#: The wave-balanced backward front k1wb (the plain header; D320 / D448, whose backward K1 has no variants of its own)
BALANCE_BWD = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_K1_BWD_BALANCE", "1") != "0"
#: The frozen unpadded D256 backward K1 (k1wb_d256_dplpipe_unpad) with the wave-balanced schedule where its last wave is partial (bit-identical outputs)
K1WB_BAL = _sw.ENV.get("FJ_TM_K1WB_BAL", "1") != "0"
#: ... and with the live keys past the last full 64-key block packed into remainder tiles (R mod 64 in 4 / 8 / 16 / 32; h100_b200style_k1wb_rem; dcat bit-identical)
K1WB_REM = _sw.ENV.get("FJ_TM_K1WB_REM", "1") != "0"
#: The frozen unpadded D256 training forward K1 (ring schedule): wave-balanced (K1F_BAL_RING) or dynamically claimed tiles (K1F_DYN); bit-identical planes
K1F_BAL_RING = _sw.ENV.get("FJ_TM_K1F_BAL", "1") != "0"
K1F_DYN = _sw.ENV.get("FJ_TM_K1F_DYN", "0") != "0"
BAL_BWD_WIDTHS = (320, 448)
#: One-direction (pair width, hidden width) pairs with hidden != pair that the port serves (K1 / K3 are templated on both:
#: K1Cfg<CZ, CH>, k3.cu WIDTH / HIDDEN; the contraction and the backward GEMMs run on the hidden planes). RFD4-Proteina's release
#: flow model: pair 384, tri_mult_c 256.
HIDDEN_NE_WIDTH = ((384, 256),)
#: Bidirectional (D, h = 2D) pairs run on the hidden != pair kernels: no unit dropout scale in training (K3 and the gate backward skip the
#: per-element ds loads), the unified-ring K1, the dplane-pipelined backward K1 (K1WB_DPLPIPE), the row backward (BWD_ROWS) and, under the caller's
#: skip_masked_rows contract, masked-row skipping (the update of a masked pair row is zero in both directions) with the software-pipelined
#: K3 (static.PIPELINED). RFD4-Proteina-psk (pair 384, one bidirectional TriMul, hidden 384 per direction), B4 N256 training fwd + bwd
#: kernels: 8.64 -> 7.36 ms at 24 % masked rows, 8.17 -> ~6.9 ms at 45 %; same accuracy against fp64 as before.
BIDIR_TUNED = ((384, 768),)
#: Hidden != pair forward K1 through ``h100_b200style_k1_uring`` (False: the direct K1, ``h100_b200style_direct``)
K1_URING = True
#: The self-paced K1 / K3 of the D128 one-direction any-L inference (``h100_b200style_self``); bit-identical to the direct K1 / static K3
SELF_K1 = True
SELF_K3 = True
#: ... for B > 1 up to this many pairs B n n (0.88-0.99x up to B5 L192; B5 L256 / L384 measured 1.01-1.02x of the direct K1 + static K3)
SELF_BATCH_PAIRS = 190_000
#: Masked-row skipping (``h100_b200style_mskip``) rides on the direction argument of the ops: direction | SKIP (one direction, hidden != pair)
SKIP = 4
#: Training at a pipelined-K3 pair (``h100_b200style_static.PIPELINED``, pair 384 / hidden 256): the forward does not keep the K3 outputs
#: P / G ([M, D] bf16 each, ~26 % of the trunk's saved bytes); the backward regenerates them bitwise (``regen_pg``: the same k3pipe save
#: kernel on the same saved inputs and folded weights, no y stores) just before the gate backward. Rides on the direction argument
#: (direction | REGEN); the saved slots of P / G hold the folded weights (wpf, wgf) instead. False: keep P / G (the previous path).
REGEN_PG = True
REGEN = 8
#: Row-padded training on the UNPADDED pair (``h100_b200style_unpad``): x [1, L, L, D], the token mask over the Lp padded keys; rides on the
#: direction argument of the training ops (direction | UNPAD)
UNPAD = 16
#: Tail-packed row-padded inference (h100_b200style_tailpack) for a caller that opts in (the RFD4 adapter: skip_masked_rows): rides on the direction argument
#: (direction | TAIL) of the inference ops; the switches FJE_TRIMUL_TAILPACK / _K1 still override it ("0" = opt out, "1" / "2" explicit)
TAIL = 32
#: What the TAIL bit selects when the switches are unset: K3 wave-balanced packed items (2) and the packed K1 (1); bit-identical to the unpacked route
TAIL_DEFAULT = ("2", "1")
#: The fused gate backward (h100_b200style_k3gate): under the masked-row skip contract the training path keeps no P / G (as REGEN_PG) and
#: the backward runs K3 with the gate backward in its epilogue instead of regenerating P / G for gate_bwd
GATE_FUSED = True
#: The row-padded unpadded training form (ef2inv trunk) runs without the unit dropout scale: K3 and the gate backward skip their per-element ds loads (same products)
UNPAD_NODS = _sw.ENV.get("FJ_TM_UNPAD_NODS", "1") != "0"
#: Frozen-weight caches of the unpadded row-padded training form (no parameter requires grad: a design run): the bf16 casts, the LN_out / LN_in
#: fold, and the packed [w1; wg] operand of the backward are made once per parameter version (``_capture.param_forms``) instead of per call;
#: the pair-mask planes of an unmasked call are built once per (L, Lp); the contraction's pad strips are not zeroed (the pad tokens are dead:
#: every kernel but the contraction is token-wise, the contraction reads the real [R, R] block, and no weight gradient sums over tokens).
#: False: per call, zero strips (the previous behaviour).
FROZEN_FORMS = _sw.ENV.get("FJ_TM_FROZEN_FORMS", "1") != "0"
#: The row-padded form runs R = L rounded up to a multiple of 8 pair rows (was: even): the contraction GEMMs on a block whose extent is a multiple of 8
#: take the Hopper kernels (R = 196: cutlass_80 align-2, 53 us each, against ~30 us at 200); the extra rows are masked pad rows (zero planes), as the odd
#: row always was. False: even.
ROWS8 = _sw.ENV.get("FJ_TM_ROWS8", "1") != "0"


def unpad_rows(length):
    """The pair rows R of the row-padded planes of a ``length``-token pair."""
    return -(-length // 8) * 8 if ROWS8 else length + length % 2


#: set by the training op around its forward / backward kernels while the frozen-form caches apply (one op at a time)
_FROZEN = [False]
#: With the frozen forms and no weight gradient: gate / LN_in / LN_out backward skip the dead pad tokens (key >= R: outside the contraction block)
PAD_SKIP = _sw.ENV.get("FJ_TM_PAD_SKIP", "1") != "0"
#: Frozen skip backward (design): the dt GEMM without the cuBLAS workspace (no memset node) and one memset for s1 / s2 instead of two fills; bit-identical. FJ_TM_FROZEN_GLUE=0 disables.
FROZEN_GLUE = _sw.ENV.get("FJ_TM_FROZEN_GLUE", "1") != "0"
#: Same route: the dxn GEMM runs per pair row over the R live key tokens (a strided batch of R GEMMs [R, 1280] x [1280, 256]) instead of the padded Lp tokens
DXN_LIVE = _sw.ENV.get("FJ_TM_DXN_LIVE", "1") != "0"
DXNLN = _sw.ENV.get("FJ_TM_DXNLN", "0") == "1"   # the dxn GEMM + LN_in backward kernel (h100_b200style_unpad_dxnln); read at import
#: Same route: the backward K1 reads and writes only the live keys (dplane loads, dcat stores through key-clipped 3-D maps; no xn emission)
CLIP = _sw.ENV.get("FJ_TM_CLIP", "1") != "0"
#: The backward's [R, Lp] pair-mask plane of one token-mask tensor is built once per capture on the frozen unpadded route (False: per call).
SHARED_PM = _sw.ENV.get("FJ_TM_SHARED_KEEP", "1") != "0"
_KEEP = {}   # (device, L, Lp) -> keep mask of an unmasked row-padded call; _PM: (keep.data_ptr(), R) -> its [R, Lp] bf16 pair mask
_PM = {}


def keep_mask(device, length, lp):
    """The token mask of an unmasked row-padded call (True on the first ``length`` keys), shared across calls (the pointer keys ``_PM``)."""
    key = (device, length, lp)
    keep = _KEEP.get(key)
    if keep is None:
        keep = torch.zeros(1, lp, dtype=torch.bool, device=device)
        keep[:, :length] = True
        if not torch.cuda.is_current_stream_capturing():   # a capture's private pool may be freed under the cache
            _KEEP[key] = keep
    return keep


def _frozen_wcat(wl, wlg, wr, wrg, wg):
    """[[4 h + d], d] the K1 weight stream (``pack_into_cuda``'s order) then wg, once per parameter version (frozen weights)."""
    from foldjet_engine.kernels import _capture

    def build():
        w1 = wl.new_empty((4 * wl.shape[0], wl.shape[1]))
        pack_into_cuda(w1, wl, wlg, wr, wrg)
        return torch.cat((w1, wg))

    return _capture.param_forms(("trimul_unpad_wcat",), (wl, wlg, wr, wrg, wg), build)


def _frozen_wcat_t(wl, wlg, wr, wrg, wg, wcat):
    """``_frozen_wcat`` transposed to [d, 4 h + d] (K-major B operand of the fused dxn kernel), once per parameter version."""
    from foldjet_engine.kernels import _capture

    return _capture.param_forms(("trimul_unpad_wcat_t",), (wl, wlg, wr, wrg, wg), lambda: wcat.t().contiguous())


def _pair_mask(tok, brows, shared=False):
    """[R, Lp] bf16 pair mask of the token mask (rows = its first R); cached for the shared unmasked masks. ``shared`` (the frozen unpadded
    route): built once per capture for one token-mask tensor (``shared_form``: storage / version), not by every block's backward."""
    if shared and SHARED_PM:
        from foldjet_engine.kernels._capture import shared_form

        return shared_form(("trimul_pm", brows), (tok,), lambda: (tok[:brows, None] & tok[None, :]).to(torch.bfloat16).contiguous())
    ptr = tok.data_ptr()
    if any(k.data_ptr() == ptr for k in _KEEP.values()):
        pm = _PM.get((ptr, brows))
        if pm is None:
            pm = (tok[:brows, None] & tok[None, :]).to(torch.bfloat16).contiguous()
            if not torch.cuda.is_current_stream_capturing():
                _PM[(ptr, brows)] = pm
        return pm
    return (tok[:brows, None] & tok[None, :]).to(torch.bfloat16).contiguous()


def regen_pg(x, tri, wpf, wgf, vec, xs, plan, n):
    """The training forward's bf16 P / G [M, D] (k3pipe.cu K3OV_SAVE, bitwise: same kernel arithmetic, same operands) without y / mu / rs
    (K3OV_NOY). x: the K3 residual input [.., D] (the pair-write path: z1); plan: the forward's skip plan or None (masked items: P / G not
    written, as the forward)."""
    from . import h100_b200style_static as S

    d, h = wpf.shape
    m = x.numel() // d
    cfg = S.PIPELINED[(d, h)]
    kernel, smem = S.pipelined_kernel(d, h, cfg, True, (*(("-DK3OV_SKIP=1",) if plan is not None else ()), "-DK3OV_NOY=1"))
    pv, gv = x.new_empty((m, d)), x.new_empty((m, d))
    bn, _ = cfg
    xm = I._map(x, [64, 64], [d, m], [d * 2])
    fields = [
        I._map(tri, [64, 64], [m, h], [m * 2]),
        I._map(x, [64, 128], [d, m], [d * 2]),
        I._map(wpf, [64, bn], [h, d], [h * 2]),
        I._map(wgf, [64, bn], [d, d], [d * 2]),
        xm,
        xm,   # ym: never stored (K3OV_NOY)
        vec, xs, m, m // 128, None, pv, gv, None, None, n,
    ]
    if plan is not None:
        from .h100_b200style_mskip import k3_fields

        fields += k3_fields(plan, n, x, x)   # yg: never written (K3OV_NOY)
    kernel.launch((min(m // 128, num_sms(x.device.index)), 1, 1), (384, 1, 1), [T._launch_module().Struct(fields)], smem)
    return pv, gv


def _per_direction(h, direction):
    """The hidden width of one direction: the planes the contraction pairs up (h = wp.shape[1]: both directions' hidden at direction 0)."""
    return h // 2 if direction == 0 else h


@lru_cache(None)
def _aux():
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style_aux import DriverAux

    return DriverAux()


@lru_cache(None)
def _headers(backward=False):
    base = I._headers()
    dest = T.cache_dir() / ("b200style_headers_" + T._source_digest().hex()[:16] + ("_bwd" if backward else "_fwd"))
    for name in ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh"):
        source = T.read_header(base / name)
        if name == "tmn_kernels.cuh" and backward:
            # Keep the existing K1 producer/ring policy; replace only its gated
            # plane epilogue with token-major gate/projection derivatives.
            anchor = "int xs_i, xs_j, pad0, pad1;"
            assert source.count(anchor) == 1
            source = source.replace(
                anchor,
                anchor + " const __nv_bfloat16* dpl; __nv_bfloat16* dcat; int ldcat;",
            )
            anchor = "  const float* mask;"
            pos = source.index(anchor, source.index("struct K1Params {"))
            source = source[:pos] + "  CUtensorMap tm_dcat, tm_dpl;\n" + source[pos:]
            anchor = '  static_assert((G::NBAR + 1) * 8 <= G::SMEM_BAR, "barrier area");'
            assert source.count(anchor) == 1
            source = source.replace(
                anchor,
                '  uint64_t* barD_full = barGo + 1;\n  static_assert((G::NBAR + 1 + G::NCWG) * 8 <= G::SMEM_BAR, "dpl barrier area");',
            )
            anchor = "    if (K1OFF > 0) mbar_init(barGo, 1);"
            assert source.count(anchor) == 1
            source = source.replace(
                anchor,
                anchor + "\n    for (int i = 0; i < G::NCWG; ++i) mbar_init(barD_full + i, 1);\n"
                "    tma_prefetch_desc(&p.tm_dcat); tma_prefetch_desc(&p.tm_dpl);",
            )
            anchor = "if (TMAST && st_elect) tma_store_wait_all();"
            assert source.count(anchor) == 1
            source = source.replace(anchor, "if (st_elect) tma_store_wait_all();")
            start = source.index("      uint32_t pk[4][2];", source.index("auto epilogue ="))
            end = source.index("    };", start)
            source = source[:start] + (R / "k1wb_epilogue.inc").read_text() + "\n" + source[end:]
        T.publish_header(dest / name, source)
    return dest


@lru_cache(None)
def _headers_k1_release():
    """The forward headers with ``TMN_K1_EARLY_REL`` (modified tmn_kernels.cuh, Apache-2.0, Anthropic; 2026-12-14): in the K1 schedule 1 every
    ring slot goes back to the producer as soon as the MMA group that read it has retired (``wgmma_wait<1>`` after the next slot's group),
    not after the whole weight block, so a ring longer than one block streams the next block while this one runs. Used only by the
    inference-only widths' K1 (``K1_DIRECT_INFER`` tiles with the release field); the same MMAs in the same order (planes bit-identical)."""
    base = _headers(False)
    dest = T.cache_dir() / ("b200style_headers_" + T._source_digest().hex()[:16] + "_k1rel")
    for name in ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh"):
        source = T.read_header(base / name)
        if name == "tmn_kernels.cuh":
            anchor = "          wgmma_commit();                                // a group per slot: the wait for the next slot\n"
            assert source.count(anchor) == 1
            source = source.replace(
                anchor,
                anchor + "          if constexpr (TMN_K1_EARLY_REL != 0 && J > 0 && !G::W_RESIDENT) {   // slot J - 1's group has retired\n"
                "            wgmma_wait<1>(); __syncwarp(); if (lane == 0) mbar_arrive(barW_empty + slot_of(w_iter + J - 1));\n"
                "          }\n",
            )
            anchor = "          for (int j = 0; j < SPB; ++j) { __syncwarp(); if (lane == 0) mbar_arrive(barW_empty + slot_of(w_iter + j)); }"
            assert source.count(anchor) == 1
            source = source.replace(anchor, anchor.replace("int j = 0;", "int j = TMN_K1_EARLY_REL != 0 ? SPB - 1 : 0;"))
            anchor = "struct K1Cfg {"
            assert source.count(anchor) == 1
            pos = source.index(anchor)
            pos = source.rindex("template", 0, pos)
            source = source[:pos] + "#ifndef TMN_K1_EARLY_REL\n#define TMN_K1_EARLY_REL 0\n#endif\n" + source[pos:]
        T.publish_header(dest / name, source)
    return dest


def _config(d, backward=False, n=None, direct=False, h=None):
    if d in INFER_WIDTHS and not backward:
        return K1_DIRECT_INFER[(d, d if h is None else h)]
    if d == 256 and direct and not backward:
        if NATIVE64:
            return K1_NATIVE64_256
        return K1_DIRECT_256
    if d == 256 and not backward:
        return (2, 64, 4, 4, 1, 0)
    if d == 128 and not backward:
        return (6, 32, 8, 2, 1)  # the packaged D128 K1 tile (192-token CTA, three consumer warpgroups), inference only
    if d == 64 and not backward:  # inference only: 192-token CTAs (6, 32) up to L1536, (3, 64) beyond (as the packaged D64 K1)
        return K1_TILE_64 if n is None or n <= 1536 else K1_TILE_64_LONG
    return {256: (2, 64, 4, 4, 1), 384: (2, 64, 2, 6, 1), 512: (2, 64, 4, 2, 1), **K1_BWD_INFER}[d]


def _output_config(d):
    if d in K3_INFER:
        return K3_INFER[d]
    if d == 128:
        return (128, K3_STAGES_128)
    if d == 64:
        return (64, K3_STAGES_64)
    return (192, 4) if d == 384 else (256, 3)


#: The direct K1 (h100_b200style_direct) at D256: (BI, BJ, NSLOT, SKCH, MINB, schedule, block): n128 weight blocks (one m64n128k16
#: chain per 64 plane channels), schedule 6 = schedule 1 with the z tile travelling through the weight ring (no z tile buffer: twelve
#: 16 KB slots) and every weight block loaded by two TMA loads from one packed, halved copy of the four weights (the producer thread's
#: TMA issue rate bounded the old stream: 72 loads per tile, now 12); the gate is tanh(g / 2) (p / 2) + p / 2 in one FMA and the mask
#: zeroes A rows. K1 at L1024 0.99 -> 0.90 ms, L1536 2.14 -> 1.90, L2048 3.75 -> 3.34; planes within 1 bf16 ulp of before
K1_DIRECT_256 = (2, 64, 12, 1, 1, 6, 128)
#: Native 64-token K1 tile at D256 (measurement route): one consumer warpgroup per CTA, two CTAs per SM, n64 weight blocks
K1_NATIVE64_256 = (1, 64, 8, 1, 2)
NATIVE64 = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_K1_NATIVE64", "0") != "0"
#: The any-L inference K3 as a 64-token tile with one consumer warpgroup (measurement route; h100_b200style_static.patch_t64)
K3_T64 = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_K3_T64", "0") != "0"
#: Bidirectional contraction through ``_h100_bmm.bmm`` (no cuBLAS workspace); measurement switch
WSFREE_BIDIR = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_BIDIR_NOWS", "0") != "0"
#: The direct K1 tile at the inference-only widths, (pair, hidden) -> cfg (``K1_DIRECT_256``'s fields); hidden d / 2 = the
#: ``SPLIT_PLANES_BYTES`` halves. Measured on H100 (docs/h100/trimul.md "Mol-1 widths").
K1_DIRECT_INFER = {
    (448, 448): (2, 64, 4, 1, 1, 1, 128, 1),
    (448, 224): (2, 64, 10, 1, 1),
    (320, 320): (2, 64, 6, 1, 1, 1, 128, 1),
    (320, 160): (2, 64, 2, 5, 1),
}
#: The static K3 tile at the inference-only widths, D -> (BN, stages): the last column block is D - (NCB - 1) BN wide
#: (``h100_b200style_static.output_kernel``)
K3_INFER = {448: (256, 3), 320: (192, 4)}
#: The backward K1 (k1wb: dplane epilogue, no normalised-input emission; ``ln_apply`` writes xn) at the inference-only widths' training
K1_BWD_INFER = {448: (2, 64, 10, 1, 1), 320: (2, 64, 2, 5, 1)}
#: Inference K3 weight-ring depth (k3.cu WSTAGES: the weight chunks in a ring of their own beside the operand ring) by width; 0 = one ring
K3_WSTAGES = {256: 3}


def _inference_output_config(d):
    """The static (inference) K3 tile: ``_output_config`` plus the weight-ring depth."""
    return (*_output_config(d), K3_WSTAGES.get(d, 0))


#: K3 ring depth at D128 (BN = 128: one column block, [128 tok + 128 n] x 64 k per stage)
K3_STAGES_128 = 4
#: The D64 K1 tile (BI, BJ, NSLOT, SKCH, MINB)
K1_TILE_64 = (6, 32, 4, 1, 1)
K1_TILE_64_LONG = (3, 64, 4, 1, 1)
#: K3 ring depth at D64 (BN = 64)
K3_STAGES_64 = 4
#: residual / output tiles per K3 warpgroup (k3.cu XBUF) by width; the D256 / D384 tiles (BN 256 / 192) leave no shared memory for a
#: second one
K3_XBUF = {64: 2, 128: 2}
#: extra nvcc flags of the any-L inference K3 by width (k3.cu pipeline macros: weight / operand prefetch across tiles, early residual
#: read, TMA descriptor prefetch, two-stage epilogue; each bit-identical to the plain K3). D64 / D128: K3 1.00-1.13x, module 1.00-1.035x
#: (H100, L256-2048); D256 / D384 take the token-flat K3 where it applies and measured slower with them, so they build the plain K3.
K3_PIPE = ("-DK3_XSPF=1", "-DK3_XEARLY=1", "-DK3_DESC=1", "-DK3_EPI2=1")
K3_EXTRA: dict = {64: K3_PIPE, 128: K3_PIPE}


#: (pair, hidden) whose backward K1 keeps a dedicated dplane tile (h100_b200style_dpl_pipeline, as the D256 front): the next dplane
#: TMA load overlaps the epilogue
K1WB_DPLPIPE = {(384, 256), (384, 768)}
#: (pair, hidden) whose gate / LN_in backward run the warp-per-row kernels of h100_b200style_bwd_rows
BWD_ROWS = {(384, 256), (384, 768)}
#: (pair, hidden) whose dt GEMM runs with the LN_out backward in its epilogue (h100_b200style_dtl)
BWD_DTL = {(384, 256)}


@T.device_cache
def _front_kernel(d, h, backward, cfg, pipe=False, skip=False, bal=False, clip=False, rem=False):
    a, b, slots, sk, mb = cfg[:5]
    schedule = cfg[5] if len(cfg) > 5 else 1
    name = "mw_b200style_k1wb" if backward else "mw_b200style_k1"
    headers = _headers(backward)
    if bal and d != 256:   # the wave-balanced backward front (h100_b200style_balance.headers(backward=True)): the plain k1wb of the widths without its own variants
        assert backward and d in BAL_BWD_WIDTHS and not pipe and not skip
        from .h100_b200style_balance import headers as bal_headers

        name += "_bal"
        headers = bal_headers(backward=True)
    if backward and d == 384:
        from .h100_b200style_k1_prefetch import headers as prefetch_headers

        name = "mw_b200style_k1wb_emitxn_tma"
        headers = prefetch_headers(headers)
        if pipe:
            from .h100_b200style_dpl_pipeline import headers as pipe384_headers

            name = "mw_b200style_k1wb_d384_dplpipe"
            headers = pipe384_headers(headers)
        from .h100_b200style_emitxn_tma import headers as emit_headers

        headers = emit_headers(headers)
        if skip:   # masked-row skipping (TMN_K1_SKIP 2): masked row-pair tiles write zero dcat front columns and zero xn only
            from .h100_b200style_mskip import headers as skip_headers
            headers = skip_headers(headers)
    if backward and d == 256:
        name = "mw_b200style_k1wb_d256_dplpipe"
        from .h100_b200style_k1_prefetch import headers as prefetch256_headers

        headers = prefetch256_headers(headers)
        from .h100_b200style_dpl_pipeline import headers as pipe_headers

        headers = pipe_headers(headers)
        from .h100_b200style_emitxn_tma import headers as emit256_headers

        headers = emit256_headers(headers)
        if clip:   # frozen unpadded: the dead pad tokens neither loaded nor stored, no xn (h100_b200style_unpad_clip)
            from .h100_b200style_unpad_clip import headers as clip_headers

            name += "_unpad"
            headers = clip_headers(headers)
        if bal:   # wave-balanced schedule over the clipped front (h100_b200style_k1wb_bal)
            from .h100_b200style_k1wb_bal import headers as bal256_headers

            name += "_bal"
            headers = bal256_headers(headers)
            if rem:   # packed remainder tiles (h100_b200style_k1wb_rem)
                from .h100_b200style_k1wb_rem import headers as rem_headers

                name += "_rem"
                headers = rem_headers(headers)
    body = (
        f'#include "tmn_kernels.cuh"\n'
        f"using C=tmn::K1Cfg<{d},{h},false,{a},{b},{slots},{sk},{schedule}>;\n"
        'extern "C" __global__ __launch_bounds__(C::NTHR,C::MINB) '
        f"void {name}(__grid_constant__ const tmn::K1Params p){{"
        f"tmn::sm90::k1_body<C,true,1,{str(not backward).lower()},{str(backward and d in (256, 384) and not clip).lower()},1>(p);}}"
    )
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        f"-I{headers}",
        f"-DMW_MINB={mb}",
        "-DMW_K1_STREAM=1",
        "-DTMN_MASK_TEMPLATE=1",
        "-DTMN_SIGMOID_TANH=1",
        "-DTMN_WSKIP=1",
        f"-DTMN_K1_BULK_STORE={int(not backward)}",
    ]
    if clip and _sw.ENV.get("FJ_TM_K1WB_OFF"):
        flags.append("-DTMN_K1_START_OFFSET=" + _sw.ENV["FJ_TM_K1WB_OFF"])
    if skip:
        assert backward and d == 384
        flags.append("-DTMN_K1_SKIP=2")
    smem = I._k1_smem(d, (*cfg[:5], 2))
    if backward and (d == 256 or pipe):
        smem += a * b // 64 * 4096
    kernel = T.load_unit(str(T.compile_text(body, flags)), "b200style_k1").kernel(name)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def _front(x, w1, mask, gi, bi, ab, xs, dpl=None, dcat=None, xn=None, normalized=False, plan=None, pad_geom=None, clip=False):
    if x.shape[-1] == 512:
        if dcat is not None and not normalized:
            from .h100_b200style_ss import front
        elif dcat is not None or xn is not None:
            from .h100_b200style_ss_saved import front
        else:
            from .h100_b200style_ss_regtune import front

        return front(x, w1, mask, gi, bi, ab, xs, dpl, dcat, xn)
    return _front_rs(x, w1, mask, gi, bi, ab, xs, dpl, dcat, xn, plan, pad_geom, clip)


def _front_rs(x, w1, mask, gi, bi, ab, xs, dpl=None, dcat=None, xn=None, plan=None, pad_geom=None, clip=False):
    # Batched samples (x [B, n, n, d], B > 1): K1 takes the samples stacked along the slow token axis (K1Params.rows = B n; planes
    # [2 h, B n, n], the pair mask [B n, n]); the token-major saves (xs, xn, dpl, dcat) are [B n n, .] b-major.
    rows, n, d, h = x.shape[0] * x.shape[1], x.shape[2], x.shape[-1], ab.shape[0] // 2
    xdims, xstr = [d, n, rows], [d * 2, n * d * 2]
    if pad_geom is not None:   # x is the unpadded pair [1, L, L, d]; the geometry is the row-padded one (R rows of Lp tokens)
        xdims, xstr = [d, x.shape[2], x.shape[1]], [d * 2, x.shape[2] * d * 2]
        rows, n = pad_geom
    m = rows * n
    if d in (256, 384) and dcat is not None and xn is None:
        raise ValueError("D256/D384 backward K1 requires its normalized-input output")
    cfg = _config(d, dcat is not None)
    if pad_geom is not None and dcat is not None and _sw.ENV.get("FJ_TM_K1WB_CFG"):
        cfg = tuple(int(v) for v in _sw.ENV["FJ_TM_K1WB_CFG"].split("x"))
    a, b, _, _, mb = cfg[:5]
    bwd = dcat is not None
    tj = n // b
    tiles = (rows // a) * tj
    bal_s, bal_full = (0, 0)
    rem = None
    if bwd and clip and d == 256 and K1WB_REM and plan is None and (d, h) in K1WB_DPLPIPE | {(256, 256)}:   # frozen unpadded: pack the live keys past the last full key block
        nf, rk = divmod(rows, 64)
        if nf >= 1 and rk in (4, 8, 16, 32) and rows % a == 0:
            rpu = 64 // rk
            main = (rows // a) * nf
            tj, tiles = nf, main + (-(-rows // rpu) + 1) // 2
            rem = (main, nf * 64, rk, rpu, rk.bit_length() - 1)
    if bwd and BALANCE_BWD and d in BAL_BWD_WIDTHS and plan is None and (d, h) not in K1WB_DPLPIPE:
        from . import h100_b200style_balance as _B

        bal_s, bal_full = _B.plan(tiles, mb * num_sms(x.device.index), 2 * h // 64)
    elif bwd and clip and d == 256 and K1WB_BAL and plan is None:   # frozen unpadded D256: whole waves, then the tail tiles split over the weight blocks
        from . import h100_b200style_balance as _B

        bal_s, bal_full = _B.plan(tiles, mb * num_sms(x.device.index), 2 * h // 64)
    kernel, smem = _front_kernel(d, h, bwd, cfg, bwd and (d, h) in K1WB_DPLPIPE, plan is not None, bal=bool(bal_s) or rem is not None, clip=clip, rem=rem is not None)
    fields = [
        I._map(x, [64, b, a], xdims, xstr),
        I._map(w1, [64, 64], [d, 4 * h], [d * 2]),
        I._map(ab, [64, 1, 32], [n, rows, 2 * h], [n * 2, m * 2]),
        mask,
        gi,
        bi,
        ab,
        xs,
        xn,
        n,
        n,
        tj,
        tiles,
        1,
        n,
        1,
        1e-5,
        n * d,
        d,
        0,
        0,
    ]
    if dcat is not None:
        if clip:   # 3-D maps (col | key | row) over the R live keys: the dead keys are zero-filled on load, dropped on store
            fields.insert(3, I._map(dcat, [64, 64, 1], [dcat.shape[1], rows, rows], [dcat.shape[1] * 2, n * dcat.shape[1] * 2]))
            fields.insert(4, I._map(dpl, [64, 1, 32], [rows, rows, 2 * h], [n * 2, m * 2]))
        else:
            fields.insert(3, I._map(dcat, [64, 64], [dcat.shape[1], m], [dcat.shape[1] * 2]))
            fields.insert(4, I._map(dpl, [64, 32], [m, 2 * h], [m * 2]))
        if d in (256, 384):
            fields.insert(5, I._map(xn, [64, 64], [d, m], [d * 2]))
        fields += [dpl, dcat, dcat.shape[1]]
    fields.append(0 if rows == n else rows)  # K1Params.rows (batched samples; 0 = one sample)
    if plan is not None:  # K1Params stats_t + skip fields (TMN_K1_SKIP builds): stats_t, plan, z1, dcat, xn, ldcat
        fields += [0, plan, None, dcat, xn, dcat.shape[1]]
    if bal_s or rem is not None:   # K1Params.stats_t, bal_s, bal_full (h100_b200style_balance)
        fields += [0, bal_s, bal_full]
    if rem is not None:   # K1Params.rem_* (h100_b200style_k1wb_rem): first remainder tile, first remainder key, keys, rows per unit, log2 keys; pad; the unit maps
        rt0, rj0, rk, rpu, rsh = rem
        fields += [rt0, rj0, rk, rpu, rsh, 0, 0, 0]
        fields.append(I._map(x, [64, rk, rpu], xdims, xstr))
        fields.append(T._launch_module().tensor_map(dpl, [rk, rpu, 32], dims=[rows, rows, 2 * h], strides_bytes=[n * 2, m * 2], swizzle="none", l2="128B"))
        fields.append(I._map(dcat, [64, rk, rpu], [dcat.shape[1], rows, rows], [dcat.shape[1] * 2, n * dcat.shape[1] * 2]))
    kernel.launch(
        (mb * num_sms(x.device.index) if bal_s else min(tiles, mb * num_sms(x.device.index)), 1, 1),
        (128 * (a * b // 64 + 1), 1, 1),
        [T._launch_module().Struct(fields)],
        smem,
    )

    return d in (256, 384) and dcat is not None and xn is not None and not clip


@T.device_cache
def _output_kernel_standard(d, h, cfg):
    bn, stages = cfg
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        f"-I{_headers()}",
        f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}",
        f"-DHIDDEN={h}",
        f"-DBLOCKN={bn}",
        f"-DSTAGES={stages}",
        "-DGFOLD=1",
        "-DTMN_SIGMOID_TANH=1",
        "-DMW_MINB=1",
        "-DMW_K1_STREAM=1",
    ]
    if d % bn:   # the inference-only widths' training forward: the last column block narrower (static.narrow_last_block)
        from .h100_b200style_static import narrow_last_block

        text = narrow_last_block((R / "k3.cu").read_text(), d, bn)
        kernel = T.load_unit(str(T.compile_text(text, flags)), "b200style_k3").kernel("mw_b200style_k3")
    else:
        kernel = T.load_unit(str(T.compile(R / "k3.cu", flags)), "b200style_k3").kernel("mw_b200style_k3")
    smem = BI._k3_smem(d, bn, stages)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def _output_kernel(d, h, cfg, save=False, bal=False):
    if d == 512:
        if save:
            from .h100_b200style_tmasave import output_kernel

            return output_kernel(d, h, cfg, bal)
        else:
            from .h100_b200style_reorder import output_kernel
        return output_kernel(d, h, cfg)
    if (d == 384 or d in INFER_WIDTHS) and save:   # (the inference-only widths: the last column block narrower)
        from .h100_b200style_d384_tmasave import output_kernel

        return output_kernel(d, h, cfg, bal)
    if d == 256 and save:
        from .h100_b200style_scalar_tmasave import output_kernel

        return output_kernel(d, h, cfg)
    return _output_kernel_standard(d, h, cfg)


def _contract(ab, d, direction, out=None, table=None):
    """B200's contraction (``b200_infer._contract``) for both directions; one direction through ``_h100_bmm.contract`` (the measured
    cuBLASLt configuration where ``table``, default ``LT_CONFIGS``, lists one). ``d``: the hidden width of one direction
    (``_per_direction``)."""
    from . import _h100_fp8

    if _h100_fp8.CONFIG is not None and out is None and direction != 0:  # experimental opt-in FP8 planes; unset = the bf16 route
        return _h100_fp8.contract(ab, d, direction, lambda planes, hd, dr: _contract_bf16(planes, hd, dr, table=table))
    return _contract_bf16(ab, d, direction, out, table)


def _mm_nows(a, b):
    """``torch.mm(a, b)`` through cublasGemmStridedBatchedEx without a cuBLAS workspace: the same nvjet product (stream-K scheduler variant), no workspace memset node before it."""
    from ._h100_bmm_rect import _gemm

    out = a.new_empty((a.shape[0], b.shape[1]))
    _gemm(a.unsqueeze(0), b.unsqueeze(0), out.unsqueeze(0))
    return out


def _contract_bf16(ab, d, direction, out=None, table=None):
    from .b200_infer import _contract as contract, _fold

    if direction == 0:
        assert out is None
        if WSFREE_BIDIR and out is None:   # the same two products through cuBLAS without its workspace (no stream-K workspace memset between the kernels)
            from . import _h100_bmm

            n = ab.shape[-1]
            samples = ab.numel() // (ab.shape[0] * n * n)
            t = ab.new_empty((2 * d * samples, n, n))
            pl = lambda a0, a1: _fold(ab[a0:a1])
            _h100_bmm.bmm(pl(0, d), pl(2 * d, 3 * d).transpose(1, 2), t[: d * samples])
            _h100_bmm.bmm(pl(d, 2 * d).transpose(1, 2), pl(3 * d, 4 * d), t[d * samples :])
            return t.view(2 * d, *ab.shape[1:])
        return contract(ab, d, direction)
    from ._h100_bmm import contract as lt_contract

    n = ab.shape[-1]
    samples = ab.numel() // (ab.shape[0] * n * n)
    t = ab.new_empty((d * samples, n, n)) if out is None else out.view(d * samples, n, n)
    left, right = _fold(ab[:d]), _fold(ab[d : 2 * d])
    if direction == 1:
        lt_contract(left, right.transpose(1, 2), t, table=table)
    else:
        lt_contract(left.transpose(1, 2), right, t, table=table)
    return t.view(d, *ab.shape[1:])


#: Inference planes ([2 h, rows, n] bf16) larger than this run as two halves of the hidden channels: K1 on the half's rows of the four
#: projection matrices (its own instantiation at h / 2), the half's contraction written into its channels of one tri, the half's planes
#: freed before the next half. The largest allocation is then one pair size, not two (D384 at OpenDDE's 3968 structural tokens: 11.3 GiB
#: halves instead of one 22.5 GiB block, which a fragmented allocator could not place). Every channel is the same K1 dot product and the
#: same per-channel contraction (the bmm over h / 2 planes instead of the measured cuBLASLt plan over h): requirement sizes
#: (planes <= 6 GiB at L2048) keep one call.
SPLIT_PLANES_BYTES = 8 << 30


def _split_planes(h, prow, np_, direction, save):
    """Whether an inference call runs its K1 / contraction in two halves of the hidden channels (``SPLIT_PLANES_BYTES``)."""
    return not save and direction in (1, 2) and h % 64 == 0 and 2 * h * prow * np_ * 2 > SPLIT_PLANES_BYTES


def _front_contract_halves(front, x, weights, token, gi, bi, xs, h, prow, np_, direction):
    """K1 + contraction in two halves of the hidden channels (``SPLIT_PLANES_BYTES``): tri [h, prow, np_]."""
    hc = h // 2
    tri = x.new_empty((h, prow, np_))
    for c0 in (0, hc):
        ab = x.new_empty((2 * hc, prow, np_))
        front(x, [w[c0 : c0 + hc] for w in weights], token, gi, bi, ab, xs)
        _contract(ab, hc, direction, out=tri[c0 : c0 + hc])
        del ab
    return tri


def _saved(x, direction, h=None, geom=None):
    rows, n, d = x.shape[0] * x.shape[1], x.shape[2], x.shape[-1]  # batched samples: planes [c, B n, n], token saves [B n n, .]
    if geom is not None:   # UNPAD: the saves keep the row-padded geometry (R rows of Lp tokens)
        rows, n = geom
    m = rows * n
    h = d * (2 if direction == 0 else 1) if h is None else h  # h: wp.shape[1] (both directions' hidden at direction 0)
    return [
        x.new_empty((2 * h, rows, n)),
        x.new_empty((h, rows, n)),
        x.new_empty((m, 2), dtype=torch.float32),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((4, d), dtype=torch.float32),
        x.new_empty((m, d)),
        x.new_empty((m, d)),
    ] + ([x.new_empty((m, d))] if d == 512 else [])


def _forward_fake(leaves, mask, ds, direction):
    """[y, *saved activations]: y like x, the saves as ``_saved`` lays them out."""
    x = leaves[0]
    plan = ([x.new_empty((2 + 3 * x.shape[0] * x.shape[1] // 2,), dtype=torch.int32)] if direction & SKIP else [])   # the skip plan
    saved = _saved(x, direction & ~(SKIP | REGEN | UNPAD), leaves[6].shape[1], (unpad_rows(x.shape[1]), mask.numel()) if direction & UNPAD else None)
    if direction & REGEN:   # the P / G slots hold the folded weights
        saved[6:8] = [torch.empty_like(leaves[6]), torch.empty_like(leaves[5])]
    return [torch.empty_like(x), *saved, *plan]


def rowpad_serves(x, direction):
    """One direction, inference: D256 / D384 at an L the token-flat path does not take (L % 128 != 0), D128 at every L (the
    token-flat port has no D128 build). One sample at any L >= 16; B samples (stacked b-major, as K1 takes them) at L % 16 == 0."""
    return (
        x.ndim == 4
        and direction in (0, 1, 2)
        and x.shape[1] == x.shape[2]
        and x.shape[1] >= 16
        and (x.shape[0] == 1 or (x.shape[1] % 16 == 0 and x.shape[-1] in (64, 128)))
        and (
            (direction in (1, 2) and x.shape[-1] in (64, 128))
            # D512 and the bidirectional wide widths: the any-L form at the odd 64-multiples (len64); the token-flat path keeps L % 128 == 0
            or (
                x.shape[-1] in (256, 384, 512, *INFER_WIDTHS)
                and x.shape[-1] != 512  # (k3reorder.cu, the D512 K3, has no ROWPAD form: the launch below would fault)
                and (x.shape[1] % 128 != 0 or ROWPAD_EVEN128)
                and (ROWPAD_ODD64 or ROWPAD_EVEN128 or x.shape[1] % 64 != 0)
                and (direction != 0 or x.shape[-1] in (256, 384, 512))
            )
        )
    )


def _folded(wp, go, bo, wg, gi, bi, also=()):
    """(Wp folded with the LN_out affine, Wg folded with the LN_in affine, the fold vectors [4, D]) of an inference call: made once per parameter
    version (``_capture.param_forms``: eager calls and captures under ``static_weights()`` share the entry, a capture without it records the
    fold launch) instead of one launch per call (2.7 us of ~100 us at D256 L192). Same kernel, same values. also: more
    parameters whose modification remakes the entry (the K1 weights: the self-paced K1 reads them before its PDL wait, which is safe when a write to
    any of them is always followed by an ordinary launch, this fold)."""
    from foldjet_engine.kernels import _capture

    def build():
        wpf, wgf = torch.empty_like(wp), torch.empty_like(wg)
        vec = wp.new_empty((4, wg.shape[0]), dtype=torch.float32)
        _aux().fold(wp, go, bo, wg, gi, bi, wpf, wgf, vec)
        return wpf, wgf, vec

    return _capture.param_forms(("trimul_port_fold", wp.shape[0], wp.shape[1]), (wp, go, bo, wg, gi, bi, *also), build)


def rowpad_k3(x, tri, xs, vec, wp, wg, go, bo, gi, bi, h, out=None, folds=None, self_paced=True, tail=False):
    """The any-L inference K3 of one sample (or B samples stacked b-major, L % 16 == 0): tri [h, (B) np, np] planes of the contraction, xs the
    LN_in (mean, rstd) per pair row [B n n, 2] (the port K1's, or the packaged K1's save-statistics variant), the LayerNorm affines folded
    into the projection / gate weights (fold launch, ``vec`` [4, d] fp32 receives up, vp, ug, vg). Returns y [B, n, n, d]."""
    bsz, n, d = x.shape[0], x.shape[1], x.shape[-1]
    rows = bsz * n
    npad = -(-n // 16) * 16
    with T.native_context(x.device):
        prow = rows if bsz > 1 else npad  # pair rows of the planes / tri
        # folds: the caller made them before it launched the contraction (so no fold launch is the direct predecessor of a PDL K3)
        wpf, wgf, vec = _folded(wp, go, bo, wg, gi, bi) if folds is None else folds
        y = T.take_output(x) if out is None else out
        if SELF_K3 and self_paced and d == h == 128:
            from .h100_b200style_self import output

            return output(x, tri, xs, vec, wpf, wgf, y, pdl=folds is not None)
        cfg = _inference_output_config(d)
        from .h100_b200style_static import output_kernel

        from .h100_b200style_tailpack import tail_geometry

        mode = _sw.ENV.get("FJE_TRIMUL_TAILPACK", TAIL_DEFAULT[0] if tail else "0")   # "1": tail-packed work items; "2": and the wave-balanced schedule (full waves, then the last tiles cut into column-block runs)
        tg = tail_geometry(n) if (bsz == 1 or n % 16 == 0) and mode in ("1", "2") and d == 384 else None
        pipe3 = _sw.ENV.get("FJE_TRIMUL_ANYL_K3", "0") != "0" and bsz == 1 and d == 384 and h == 256
        bn = 192 if pipe3 else cfg[0]   # k3pipe: static.PIPELINED[(384, 256)] = (192, 4)
        cj = -(-n // 64)
        tiles = -(-(rows * cj) // 2)
        bal3 = (0, 0)
        if tg is not None:
            from .h100_b200style_tailpack import counts

            tf, _, tiles = counts(rows, n)
            if mode == "2":
                from . import h100_b200style_balance as _B

                bal3 = _B.plan(tiles, num_sms(x.device.index), -(-d // bn))
        elif pipe3 and mode == "2":
            from . import h100_b200style_balance as _B

            bal3 = _B.plan(tiles, num_sms(x.device.index), -(-d // 192))
        if pipe3:
            from .h100_b200style_k3pipe_rowpad import kernel as _pipe_kernel
            from .h100_b200style_static import PIPELINED as _PIPE

            cfg = _PIPE[(d, h)]
            bn = cfg[0]
            kernel, smem = _pipe_kernel(d, h, cfg, tail=tg is not None, bal=bool(bal3[0]), tg=tg[1] if tg is not None else 0)
        else:
            kernel, smem = output_kernel(d, h, cfg, rowpad=True, xbuf=K3_XBUF.get(d, 1), extra=K3_EXTRA.get(d, ()), tail=tg is not None, bal=bool(bal3[0]))
        fields = [
            I._map(tri, [64, 1, 64], [npad, prow, h], [npad * 2, prow * npad * 2]),
            I._map(x, [64, 64, 1], [d, n, rows], [d * 2, n * d * 2]),
            I._map(wpf, [64, bn], [h, d], [h * 2]),
            I._map(wgf, [64, bn], [d, d], [d * 2]),
            I._map(x, [64, 64, 1], [d, n, rows], [d * 2, n * d * 2]),
            I._map(y, [64, 64, 1], [d, n, rows], [d * 2, n * d * 2]),
            *(
                [
                    T._launch_module().tensor_map(
                        tri, [tg[0], 64, tg[1]], dims=[npad, h, prow], strides_bytes=[prow * npad * 2, npad * 2], swizzle="%dB" % (2 * tg[0]), l2="128B"
                    ),  # [tw tokens][64 channels][G rows]: the MN-major operand of the packed tail (swizzle 2 tw bytes)
                    I._map(x, [64, tg[0], tg[1]], [d, n, rows], [d * 2, n * d * 2]),
                    I._map(x, [64, tg[0], tg[1]], [d, n, rows], [d * 2, n * d * 2]),
                    I._map(y, [64, tg[0], tg[1]], [d, n, rows], [d * 2, n * d * 2]),
                ]
                if tg is not None
                else []
            ),
            vec,
            xs,
            rows,
            tiles,
            None,
            None,
            None,
            None,
            None,
            n,
            *(bal3 if bal3[0] else ()),   # Params.bal_s / bal_full (h100_b200style_balance), after L
            npad,
            cj,
            *([tf, tg[1]] if tg is not None else []),
        ]
        kernel.launch(((num_sms(x.device.index) if bal3[0] else min(tiles, num_sms(x.device.index))), 1, 1), (384, 1, 1), [T._launch_module().Struct(fields)], smem)
        return y


def _run_rowpad(leaves, mask, direction, out=None, tri_only=False, tail=False):
    """Any L: K1 writes planes padded to the next multiple of 16 (zero pad rows / columns, as the packaged K1; B samples need no pad
    and stack b-major), the contraction runs on the planes, K3 walks 64-token chunks of one pair row (k3.cu ROWPAD) and reads /
    writes x / y through 3-D maps that clip the ragged row end. Same arithmetic per token as the token-flat path (pad terms are
    exact zeros). tri_only: K1 and the contraction only, returns [tri] [h, (B) np, np] (``kernels/pair_block`` fuses the K3 with what follows)."""
    x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    bsz, n, d, h = x.shape[0], x.shape[1], x.shape[-1], wp.shape[1]
    rows = bsz * n
    npad = -(-n // 16) * 16
    if bsz > 1 and npad != n:
        raise ValueError("B samples need L % 16 == 0")
    with T.native_context(x.device):
        xs = x.new_empty((rows * n, 2), dtype=torch.float32)
        vec = x.new_empty((4, d), dtype=torch.float32)
        weights = [w.contiguous() for w in (wl, wlg, wr, wrg)]  # bf16 already (trimul casts the matrices: cast_training_weights)
        token = (
            torch.ones(rows, device=x.device, dtype=torch.bool)
            if mask is None or mask.numel() == 0
            else mask.reshape(rows).to(torch.bool).contiguous()
        )
        from .h100_b200style_direct import front

        prow_ = rows if bsz > 1 else npad
        tr_self = SELF_K1 and direction == 2 and bsz == 1 and h == d == 128 and n in INCOMING_TRANSPOSED_SELF.get(d, ())
        tr_in = tr_self or (direction == 2 and bsz == 1 and h == d and n in INCOMING_TRANSPOSED_ON.get(d, ()))
        # (the transposed incoming form keeps the static K3 beside its direct K1: the self-paced K3 measured no gain there)
        self_paced = d == h == 128 and (tr_self or not tr_in) and (bsz == 1 or rows * n <= SELF_BATCH_PAIRS)
        # before K1 and before the contraction (the PDL order of the self-paced K1 / K3)
        folds = None if tri_only else _folded(wp, go, bo, wg, gi, bi, also=(wl, wlg, wr, wrg))
        # (the halves split serves hidden == pair only: hidden != pair keeps one K1 call)
        if h == d and _split_planes(h, prow_, npad, direction, False):
            tri = _front_contract_halves(front, x, weights, token, gi, bi, xs, h, prow_, npad, direction)
        else:
            ab = x.new_empty((2 * h, prow_, npad))
            from .h100_b200style_tailpack import tail_geometry

            # (the tail-packed and unified-ring K1 are the pair-384 route's: they do not meet the self-paced d == h == 128 one)
            tail_k1 = bsz == 1 and d == 384 and not tr_in and tail_geometry(n) is not None and _sw.ENV.get("FJE_TRIMUL_TAILPACK_K1", TAIL_DEFAULT[1] if tail else "0") == "1"
            anyl_k1 = _sw.ENV.get("FJE_TRIMUL_ANYL_K1", "0") if (bsz == 1 and d == 384 and h == 256 and not tr_in) else "0"
            if SELF_K1 and self_paced:
                from .h100_b200style_self import front as self_front

                self_front(x, weights, token, gi, bi, ab, xs, transposed=tr_self)
            elif anyl_k1 != "0":   # the unified-ring (uring) K1 of the 128-multiple route on the padded-plane any-L geometry
                from .h100_b200style_k1_uring import front as _uring_front

                _uring_front(x, weights, token, gi, bi, ab, xs)
            else:
                front(x, weights, token, gi, bi, ab, xs, **({"transposed": True, "stats_t": True} if tr_in else {}), **({"tail": True} if tail_k1 else {}))
            # D64 / D128 (hidden = D, integrations.trimul_h100.ROWPAD_FROM on): the measured single-direction table
            tri = _contract(ab, _per_direction(h, direction), 1 if tr_in else direction, table=LT_UNI if d in (64, 128) and h in (64, 128) else None)  # [h, (B,) np, np]
            del ab  # the planes are dead once contracted: freed before y, so the peak is x + planes + tri, not + y (FoldJet 5I28 OpenDDE)
        if tri_only:
            return [tri]
        return [rowpad_k3(x, tri, xs, vec, wp, wg, go, bo, gi, bi, h, out, folds, self_paced=self_paced, tail=tail)]


def _run_forward(leaves, mask, ds, direction, save, out=None):
    x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    tail = bool(direction & TAIL)
    skip, regen, unpad, direction = bool(direction & SKIP), bool(direction & REGEN), bool(direction & UNPAD), direction & ~(SKIP | REGEN | UNPAD | TAIL)
    # the fused gate backward (h100_b200style_k3gate): t with the extra mean rows, K3OV_MUB
    gatef = GATE_FUSED and save and regen and skip and K1_URING and direction in (1, 2) and (x.shape[-1], leaves[6].shape[1]) in HIDDEN_NE_WIDTH
    tout = None
    if not save and ds is None and rowpad_serves(x, direction):
        return _run_rowpad(leaves, mask, direction, out, tail=tail)
    # Batched samples (x [B, n, n, d], B > 1): tokens b-major (M = B n n). K1 stacks the samples along its slow token axis, the
    # contraction batches over channels x B, K3 is token-flat and reads the dropout-scale row s n + j of its sample.
    # Row-padded planes (x [1, R, Lp, d], R < Lp, Lp a multiple of 128, training one direction): R pair rows of Lp tokens, so M = R Lp
    # (``h100_b200style_rect``); the token mask and the dropout scale run over the Lp key tokens. A square x is the same code, R == Lp.
    bsz, n, d = x.shape[0], x.shape[2], x.shape[-1]
    rows = bsz * x.shape[1]
    if unpad:   # x [1, L, L, d] unpadded: the kernels run on the row-padded geometry (R = L rounded up to even rows of Lp = mask.numel() tokens)
        rows, n = unpad_rows(x.shape[1]), mask.numel()
    m = rows * n
    rect = unpad or x.shape[1] != x.shape[2]
    if rect and not (save and bsz == 1 and d == 256 and direction in (1, 2) and rows % 2 == 0 and n % 128 == 0 and rows <= n and not skip):
        raise ValueError("row-padded TriMul planes: the one-sample D256 one-direction training forward with an even row count only")
    h = wp.shape[1]
    odd64 = ODD64_BALANCE and not save and bsz == 1 and d == h and n in ODD64_BAL_N.get(d, ())
    dyn_k1 = DYN_K1 and not save and bsz == 1 and h in (d, 2 * d) and n in DYN_K1_N.get(d, ())
    fwd_bal = unpad and save and _FROZEN[0] and bsz == 1 and d == 256 and h == d   # the frozen unpadded training forward: its K1 has a partial last wave
    odd64 = odd64 or (fwd_bal and K1F_BAL_RING)
    dyn_k1 = dyn_k1 or (fwd_bal and K1F_DYN)
    dyn_ctr = None
    if dyn_k1:   # the claim counter of the K1 (zero: nothing claimed yet)
        dyn_ctr = torch.zeros(1, dtype=torch.int32, device=x.device)
    with T.native_context(x.device):
        xs = x.new_empty((m, 2), dtype=torch.float32)
        vec = x.new_empty((4, d), dtype=torch.float32)
        mu = x.new_empty((m,), dtype=torch.float32) if save else None
        rs = torch.empty_like(mu) if save else None
        pv, gv = (x.new_empty((m, d)), x.new_empty((m, d))) if save and not regen else (None, None)   # regen: K3 skips the P / G stores
        # Emit the D512 normalized input here; backward reuses it directly.
        saved_xn = x.new_empty((m, d)) if save and d == 512 else None
        weights = (wl, wlg, wr, wrg)
        plan = None
        if skip:   # masked-row skipping: the row / row-pair order of the token mask (trimul checked the contract)
            from .h100_b200style_mskip import plan as skip_plan

            plan = skip_plan(mask)
        if mask.numel() == 0 and (d in INFER_WIDTHS or (not save and d in (256, 384))):
            # no mask at inference: the direct K1 on an all-true token mask (L bytes) instead of packing the weights and building and
            # reading a bf16 [L, L] pair mask (same products: every mask factor is 1). No-mask calls vs Anthropic: D384 L128 1.07 -> 0.84x,
            # D256 L384 1.01 -> 0.97x
            mask = torch.ones(rows, device=x.device, dtype=torch.bool)
        if (
            d in (256, 384, *INFER_WIDTHS)
            and mask.dtype == torch.bool
            and mask.numel() == bsz * n
            and mask.is_contiguous()
            and all(w.dtype == torch.bfloat16 and w.is_contiguous() for w in weights)
        ):
            if K1_URING and ((d, h) in HIDDEN_NE_WIDTH or (direction == 0 and (d, h) in BIDIR_TUNED)):
                from .h100_b200style_k1_uring import front  # the unified-ring schedule-0 K1 (bit-identical planes, ~12 % faster at D384 / h256)

                ab = x.new_empty((2 * h, rows, n))
                front(x, weights, mask, gi, bi, ab, xs, plan=plan)
                if gatef:   # the fused gate backward's dwp GEMM reads the LN_out mean as extra rows of t
                    from .h100_b200style_k3gate import contract_out

                    tout = contract_out(ab, h, rows, n)
                tri = _contract(ab, _per_direction(h, direction), direction, out=tout)
            else:
                assert plan is None
                from .h100_b200style_direct import front

                # (the halves split serves hidden == pair only: hidden != pair keeps one K1 call, as before the split existed)
                if h == d and _split_planes(h, rows, n, direction, save) and ds is None:
                    ab = None
                    tri = _front_contract_halves(front, x, weights, mask, gi, bi, xs, h, rows, n, direction)
                else:
                    ab = x.new_empty((2 * h, rows, n))
                    front(x, weights, mask, gi, bi, ab, xs, pad_geom=(rows, n) if unpad else None, balance_ring=odd64, dynamic=dyn_k1, dyn_ctr=dyn_ctr,
                          clip_cols=rows if CLIP and unpad and _FROZEN[0] and rows < n else None)
                    if rect:   # row-padded planes: the contraction on the real [R, R] blocks, the pad strip zero
                        from ._h100_bmm_rect import contract as rect_contract

                        tri = rect_contract(ab, h, direction, zero_pad=not (unpad and _FROZEN[0]))
                    else:
                        tri = _contract(ab, _per_direction(h, direction), direction)
        elif h == d and ds is None and _split_planes(h, rows, n, direction, save):
            # the generic K1 (D512: OpenDDE-v2) in two halves of the hidden channels, as the direct K1's ``_front_contract_halves``: the
            # planes are 2 h rows of [rows, n] bf16 (30 GiB at L3968, the structural-token refiner of FoldJet 5I28 OpenDDE-v2 n = 16, where
            # they were the largest block next to x, tri and the previous update); a half is 15 GiB. Each channel's planes and contraction
            # are independent of the others', so the result equals the one-call route's.
            ab = None
            hc = h // 2
            pm = owned_bf16_mask(mask, n, x.device, bsz)
            tri = x.new_empty((h, rows, n))
            for c0 in (0, hc):
                w1 = x.new_empty((4 * hc, d))
                pack_into_cuda(w1, *(w[c0 : c0 + hc] for w in weights))
                half = x.new_empty((2 * hc, rows, n))
                _front(x, w1, pm, gi, bi, half, xs)
                _contract(half, hc, direction, out=tri[c0 : c0 + hc])
                del half, w1
        else:
            if rect:
                raise ValueError("row-padded TriMul planes need the direct K1 (bf16 weights, a bool token mask)")
            ab = x.new_empty((2 * h, rows, n))
            w1 = x.new_empty((4 * h, d))
            pack_into_cuda(w1, wl, wlg, wr, wrg)
            pm = owned_bf16_mask(mask, n, x.device, bsz)
            _front(x, w1, pm, gi, bi, ab, xs, xn=saved_xn)
            tri = _contract(ab, _per_direction(h, direction), direction)
        # inference: the planes are dead once contracted; free them before y is allocated, so the peak is x + planes + tri (not
        # + y): at D384 L3968 (FoldJet 5I28 OpenDDE n=16, the structural-token refiner) that is 45 GiB instead of 56 GiB
        planes = ab if save else None
        del ab
        if (not save and ds is None) or (unpad and _FROZEN[0]):
            wpf, wgf, vec = _folded(wp, go, bo, wg, gi, bi)
        else:
            wpf, wgf = torch.empty_like(wp), torch.empty_like(wg)
            _aux().fold(wp, go, bo, wg, gi, bi, wpf, wgf, vec)
        y = T.take_output(x) if out is None else out  # out: a caller-owned [B, n, n, d] buffer (chunked batches)
        cfg = _output_config(d)
        if unpad:   # row-padded training K3: BN 128 / 5 stages (BN 256 / 3: 81.4 -> 73.0 us at L208, 61.9 -> 55.1 at L160; same k order, bit-identical)
            cfg = tuple(int(v) for v in _sw.ENV.get("FJ_TM_K3U_CFG", "128x5").split("x"))
        from . import h100_b200style_static as S

        bal3 = (0, 0)
        t64 = False
        # hidden != pair: the software-pipelined K3 (k3pipe.cu), inference and training; a BIDIR_TUNED pair only when skipping masked rows
        # (without skipping, k3d384_tmasave is faster there: 694 vs 1029 us at B4 N256)
        pipe = ds is None and (d, h) in S.PIPELINED and (direction != 0 or plan is not None)
        assert plan is None or pipe
        assert not unpad or (save and not pipe and d == 256)
        assert not regen or (pipe and save)
        if pipe:
            cfg = S.PIPELINED[(d, h)]
            kernel, smem = S.pipelined_kernel(
                d, h, cfg, save, (("-DK3OV_SKIP=1",) if plan is not None else ()) + (("-DK3OV_FOLD=1",) if S.K3_FOLD and not save else ())
                + (("-DK3OV_MUB=1",) if tout is not None else ())
            )
        elif not save and ds is None:
            icfg = _inference_output_config(d)
            if BALANCE_K3 and not K3_T64 and m % 128 == 0 and plan is None:
                from . import h100_b200style_balance as _B

                bal3 = _B.plan(m // 128, num_sms(x.device.index), -(-d // icfg[0]))
            t64 = K3_T64 and d == 256 and not bal3[0] and plan is None
            if t64:
                icfg = (icfg[0], 2 * icfg[1], *icfg[2:])
            kernel, smem = S.output_kernel(d, h, icfg, bal=bool(bal3[0]), t64=t64)
        elif unpad:
            from .h100_b200style_unpad import k3_save_kernel

            kernel, smem = k3_save_kernel(d, h, cfg)
        else:
            if BALANCE_K3_SAVE and save and d in BALANCE_SAVE_WIDTHS and m % 128 == 0 and plan is None:
                from . import h100_b200style_balance as _B

                bal3 = _B.plan(m // 128, num_sms(x.device.index), -(-d // cfg[0]))
            kernel, smem = _output_kernel(d, h, cfg, save, bal=bool(bal3[0]))
        bn = cfg[0]
        if unpad:   # x / y through 3-D maps [D][L j][L i]: TMA zero-fills the pad tokens on load and drops them on store
            xdims, xstr = [d, x.shape[2], x.shape[1]], [d * 2, x.shape[2] * d * 2]
            xa_map, xm_map, ym_map = I._map(x, [64, 128, 1], xdims, xstr), I._map(x, [64, 64, 1], xdims, xstr), I._map(y, [64, 64, 1], xdims, xstr)
        else:
            xa_map, xm_map, ym_map = I._map(x, [64, 64 if t64 else 128], [d, m], [d * 2]), I._map(x, [64, 64], [d, m], [d * 2]), I._map(y, [64, 64], [d, m], [d * 2])
        fields = [
            I._map(tri, [64, 64], [m, h], [m * 2]),
            xa_map,
            I._map(wpf, [64, bn], [h, d], [h * 2]),
            I._map(wgf, [64, bn], [d, d], [d * 2]),
            xm_map,
            ym_map,
            *(
                [
                    I._map(pv, [64, 64], [d, m], [d * 2]),
                    I._map(gv, [64, 64], [d, m], [d * 2]),
                ]
                if save and d in (256, 384, 512, *INFER_WIDTHS) and not pipe   # (k3pipe stores P / G from registers: no maps)
                else []
            ),
            vec,
            xs,
            m,
            m // (64 if t64 else 128),
            ds,
            pv,
            gv,
            mu,
            rs,
            n,
            *(bal3 if bal3[0] else ()),  # K3Params.bal_s / bal_full (h100_b200style_balance)
        ]
        if tout is not None:   # K3OV_MUB: the LN_out mean (hi, lo) into t's extra rows
            from .h100_b200style_k3gate import mub

            fields.append(mub(tri, h, m))
        if plan is not None:
            from .h100_b200style_mskip import k3_fields

            fields += k3_fields(plan, n, x, y)
        kernel.launch(
            (num_sms(x.device.index) if bal3[0] else min(m // (64 if t64 else 128), num_sms(x.device.index)), 1, 1),
            (256 if t64 else 384, 1, 1),
            [T._launch_module().Struct(fields)],
            smem,
        )
        return (
            (
                [y, planes, tri, xs, mu, rs, vec, *((wpf, wgf) if regen else (pv, gv))]
                + ([saved_xn] if d == 512 else [])
                + ([plan] if plan is not None else [])
            )
            if save
            else [y]
        )


@opaque(fake=_forward_fake, name="trimul_h100_schedule256_forward")
def forward(leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor | None, direction: int) -> list[torch.Tensor]:
    """B200-style TriMul training forward on sm_90a: [y, *saved activations for the backward]."""
    return _run_forward(leaves, mask, ds, direction, True)


def _inference_fake(leaves, mask, ds, direction):
    """y like x."""
    return torch.empty_like(leaves[0])


@opaque(fake=_inference_fake, name="trimul_h100_schedule256_inference")
def inference(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor | None,
    direction: int,
) -> torch.Tensor:
    """B200-style TriMul forward on sm_90a without saving anything: y like x."""
    return _run_forward(leaves, mask, ds, direction, False)[0]


def _inference_into_fake(leaves, mask, ds, direction, out):
    """Writes ``out`` in place; returns nothing."""
    return None


@opaque(fake=_inference_into_fake, name="trimul_h100_schedule256_inference_into", mutates_args=("out",))
def inference_into(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor | None,
    direction: int,
    out: torch.Tensor,
) -> None:
    """``inference`` writing y into ``out`` (contiguous, like x): a chunk of a batch writes its rows of the caller's output."""
    _run_forward(leaves, mask, ds, direction, False, out)


def _backward_fake(leaves, mask, ds, direction, saved, dy, master_mask, into, into_mask, add_mask, wgrad=True):
    """[dx, one gradient per leaf after x]: fp32 where the master_mask bit is set, bf16 otherwise; an into_mask leaf: an empty
    placeholder (its gradient went into its tensor of ``into``, added where add_mask has the bit); ``wgrad`` False: every one is empty."""
    return [
        torch.empty_like(leaves[0]),
        *(
            leaves[0].new_empty(0, dtype=torch.float32) if into_mask & (1 << i) or not wgrad
            else torch.empty_like(w, dtype=torch.float32 if master_mask & (1 << i) else torch.bfloat16)
            for i, w in enumerate(leaves[1:])
        ),
    ]


@opaque(fake=_backward_fake, name="trimul_h100_schedule256_backward", mutates_args=("into",))
def backward(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor | None,
    direction: int,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    master_mask: int,
    into: list[torch.Tensor],
    into_mask: int,
    add_mask: int,
    wgrad: bool = True,
) -> list[torch.Tensor]:
    """B200-style TriMul training backward on sm_90a: [dx, *leaf gradients]; see ``_backward_fake``. ``wgrad`` False (no parameter requires
    grad: a design run descends the pair only): the two weight-gradient GEMMs (dW of the front, dW of the output projection), the xn they read
    and the gradient glue do not run; every leaf gradient is an empty placeholder."""
    from .b200_train import _contract_bwd
    from . import h100_b200style_gemm as G

    x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    ab, tri, xs, mu, rs, vec, pv, gv = saved[:8]
    skip, regen, unpad, direction = bool(direction & SKIP), bool(direction & REGEN), bool(direction & UNPAD), direction & ~(SKIP | REGEN | UNPAD)
    n, d, h = x.shape[2], x.shape[-1], wp.shape[1]
    brows = x.shape[0] * x.shape[1]
    if unpad:   # x / dy / dx are the unpadded [1, L, L, d]; the saved tensors are on the row-padded geometry (R rows of Lp tokens)
        brows, n = unpad_rows(x.shape[1]), mask.numel()
    rect = unpad or x.shape[1] != x.shape[2]   # row-padded planes [1, R, Lp, d] (``_run_forward``): tokens R Lp
    skip_dead = unpad and _FROZEN[0] and PAD_SKIP and not wgrad   # frozen: the dead pad tokens (key >= R) are skipped by the row kernels
    m, p = brows * n, 2 * h  # batched samples: B n n tokens, b-major; the weight-gradient GEMMs sum every sample
    with T.native_context(x.device):
        E = _aux()
        workspace = (
            x.new_empty(G.WORKSPACE, dtype=torch.uint8)
            if any(G._selection(d, h, n, role, m) is not None for role in ("dt", "dwp", "dw", "dxn"))
            else None
        )
        dy2 = dy.contiguous().view(x.shape[1] * x.shape[2], d) if unpad else dy.contiguous().view(m, d)
        dpr = x.new_empty((m, d))
        dcat = x.new_empty((m, 2 * p + d))
        glue = skip_dead and FROZEN_GLUE   # frozen skip path: one memset for s1 / s2, the dt GEMM without the cuBLAS workspace memset
        membwd = skip_dead and _sw.ENV.get("FJ_TM_MEMBWD", "1") != "0"   # h100_b200style_unpad_mlp (default on; FJ_TM_MEMBWD=0 restores the skip kernels): the frozen row kernels with more loads in flight (bit-identical, s1 / s2 written, not accumulated)
        if glue:
            s12 = (torch.empty if membwd else torch.zeros)((2, *mu.shape), dtype=mu.dtype, device=mu.device)
            s1, s2 = s12[0], s12[1]
        else:
            s1, s2 = torch.empty_like(mu), torch.empty_like(mu)
        acc = x.new_empty((4 * d + 2 * h,), dtype=torch.float32)
        rows = (d, h) in BWD_ROWS
        assert rows or not skip
        plan = None
        if skip:   # masked-row skipping (see h100_b200style_mskip): the forward's plan (the last saved tensor)
            plan = saved[-1]
        tok = mask if skip else None
        from . import h100_b200style_k3gate as KG

        fused = regen and rows and skip and KG.has_rows(tri, h, m)   # the fused gate backward (the forward allocated t's extra rows)
        if fused:   # K3 with the gate backward in its epilogue: dP, dG, s1 / s2 (P / G never written); r0 / r1 with the dwp GEMM below
            assert ds is None
            KG.gate(x, tri, pv, gv, vec, xs, plan, n, dy2, dpr, dcat[:, 2 * p :], s1, s2)
            del pv, gv
        elif regen:   # the saved P / G slots hold (wpf, wgf): regenerate P / G for the gate backward, freed right after it
            assert ds is None
            pv, gv = regen_pg(x, tri, pv, gv, vec, xs, plan, n)
        if fused:
            from . import h100_b200style_bwd_rows as RW
        elif rows:
            from . import h100_b200style_bwd_rows as RW

            RW.gate_bwd(E, dy2, pv, gv, ds, vec, mu, rs, dpr, dcat[:, 2 * p :], s1, s2, acc[: 2 * d], n, tok)
            del pv, gv
        elif unpad:
            from . import h100_b200style_unpad as UP

            if membwd:
                from . import h100_b200style_unpad_mlp as MP

                MP.gate_bwd(dy2, pv, gv, ds, vec, mu, rs, dpr, dcat[:, 2 * p :], s1, s2, n, x.shape[1])
            elif skip_dead:
                UP.gate_bwd_skip(dy2, pv, gv, ds, vec, mu, rs, dpr, dcat[:, 2 * p :], s1, s2, n, x.shape[1], zeroed=glue)
            else:
                UP.gate_bwd(dy2, pv, gv, ds, vec, mu, rs, dpr, dcat[:, 2 * p :], s1, s2, acc[: 2 * d], n, x.shape[1], wgrad)
        else:
            E.gate_bwd(dy2, pv, gv, ds, vec, mu, rs, dpr, dcat[:, 2 * p :], s1, s2, acc[: 2 * d], n)
        dt = torch.empty_like(tri)
        dtl = False
        if (d, h) in BWD_DTL:
            from . import h100_b200style_dtl as DL

            dtl = DL.serves(dpr, tri, wp)
        if dtl:   # the dt GEMM with the LN_out backward in its epilogue (no dor round trip)
            from .h100_b200style_mskip import SKIP_DTL

            DL.dt_lnout(E, wp, dpr, tri, mu, rs, s1, s2, go, dt, acc[4 * d :], *((plan, n) if SKIP_DTL else ()))
        elif skip_dead:
            from . import h100_b200style_unpad as UP

            dor = _mm_nows(wp.t(), dpr.t()) if glue and G._selection(d, h, n, "dt", m) is None else G.mm(wp.t(), dpr.t(), workspace, d, h, n, "dt")
            if membwd:
                from . import h100_b200style_unpad_mlp as MP

                MP.lnout_bwd(dor, tri, mu, rs, s1, s2, go, dt, n, x.shape[1])
            else:
                UP.lnout_bwd_skip(dor, tri, mu, rs, s1, s2, go, dt, n, x.shape[1])
        else:
            (functools.partial(RW.lnout_bwd, E) if rows else E.lnout_bwd)(
                G.mm(wp.t(), dpr.t(), workspace, d, h, n, "dt"),
                tri,
                mu,
                rs,
                s1,
                s2,
                go,
                dt,
                acc[4 * d :],
            )
        if not wgrad:
            mwp, mwp_ld = None, 0
        elif fused and rows:   # grads_out reads the GEMM output as it is
            mwp = KG.dwp_ext(dpr, tri, h, m)
            mwp_ld = mwp.shape[1]
        else:
            mwp = KG.dwp_r1(dpr, tri, h, m, acc, d) if fused else G.mm(dpr.t(), tri.view(h, m).t(), workspace, d, h, n, "dwp", fp32=True)
            mwp_ld = 0
        # glue (hidden != pair rows path): the dwp affine, the gradient unpacking and the dtype casts in grads_out; the K1 weight stream
        # and the dxn operand [w1; wg] packed together (no torch.cat)
        dwp = None if rows or not wgrad else go[None, :] * (mwp - acc[d : 2 * d, None]) + acc[:d, None] * bo[None, :]
        if rect:
            from ._h100_bmm_rect import contract_bwd as rect_contract_bwd

            dpl = rect_contract_bwd(ab, dt, h, direction, zero_pad=not (unpad and _FROZEN[0]))
        else:
            dpl = _contract_bwd(ab, dt, _per_direction(h, direction), direction)
        wcat = RW.pack_cat(wl, wlg, wr, wrg, wg) if rows else _frozen_wcat(wl, wlg, wr, wrg, wg) if unpad and _FROZEN[0] else None
        if wcat is not None:
            w1 = wcat[: 2 * p]
        else:
            w1 = x.new_empty((2 * p, d))
            pack_into_cuda(w1, wl, wlg, wr, wrg)
        if rect:   # [R, Lp] pair mask of the token mask over the Lp key tokens (rows are its first R)
            tok = mask.view(-1).to(torch.bool)
            pm = _pair_mask(tok, brows, shared=unpad and _FROZEN[0])
        else:
            pm = owned_bf16_mask(mask, n, x.device, x.shape[0])
        if d == 512:
            xn = saved[8]
            _front(xn.view_as(x), w1, pm, gi, bi, ab, xs, dpl, dcat, normalized=True)
            emitted = True
        else:
            xn = x.new_empty((m, d))
            clip = CLIP and unpad and _FROZEN[0] and PAD_SKIP and DXN_LIVE and not wgrad and wcat is not None and brows < n
            emitted = _front(x, w1, pm, gi, bi, ab, xs, dpl, dcat, xn=xn, plan=plan, pad_geom=(brows, n) if unpad else None, clip=clip)
        if not emitted and wgrad:  # xn is read by the dW GEMM only
            assert not unpad
            E.ln_apply(x.view(m, d), xs[:, 0].contiguous(), xs[:, 1].contiguous(), gi, bi, xn)
        dw = G.mm(dcat.t(), xn, workspace, d, h, n, "dw", fp32=True) if wgrad else None
        dxnln = (
            membwd and DXNLN and d == 256 and 2 * p + d == 1280 and unpad and _FROZEN[0] and PAD_SKIP and DXN_LIVE and not wgrad and wcat is not None and brows < n
            and dcat.is_contiguous() and x.is_contiguous()
        )   # h100_b200style_unpad_dxnln (FJ_TM_DXNLN, default off): the dxn GEMM with the LN_in backward in its epilogue
        if dxnln:
            from . import h100_b200style_unpad_dxnln as DXL

            dx = T.take_input_grad(x)
            DXL.dxn_lnin(dcat, _frozen_wcat_t(wl, wlg, wr, wrg, wg, wcat), x, dy2, xs, gi, dx, x.shape[1], n, brows)
            return [dx, *(x.new_empty(0, dtype=torch.float32) for _ in leaves[1:])]
        if unpad and _FROZEN[0] and PAD_SKIP and DXN_LIVE and not wgrad and wcat is not None and brows < n:
            from ._h100_bmm_rect import _gemm as rect_gemm

            dxn = x.new_empty((m, d))
            rect_gemm(dcat.view(brows, n, -1)[:, :brows], wcat.expand(brows, -1, -1), dxn.view(brows, n, d)[:, :brows])
        else:
            dxn = G.mm(dcat, torch.cat((w1, wg)) if wcat is None else wcat, workspace, d, h, n, "dxn", m=m)
        dx = T.take_input_grad(x)
        if rows:
            RW.lnin_bwd(E, dxn, x.view(m, d), dy2, xs, gi, dx.view(m, d), acc[2 * d : 4 * d], tok, n)
        elif unpad:
            from . import h100_b200style_unpad as UP

            if membwd:
                from . import h100_b200style_unpad_mlp as MP

                MP.lnin_bwd(dxn, x.view(-1, d), dy2, xs, gi, dx.view(-1, d), n, x.shape[1])
            elif skip_dead:
                xst = xs.t().contiguous()   # the mean row and the rstd row of the saved statistics in one copy kernel (was two)
                UP.lnin_bwd_skip(dxn, x.view(-1, d), dy2, xst[0], xst[1], gi, dx.view(-1, d), n, x.shape[1])
            else:
                UP.lnin_bwd(
                    dxn, x.view(-1, d), dy2, xs[:, 0].contiguous(), xs[:, 1].contiguous(), gi, dx.view(-1, d), acc[2 * d : 4 * d], n, x.shape[1], wgrad
                )
        else:
            E.lnin_bwd(
                dxn, x.view(m, d), dy2, xs[:, 0].contiguous(), xs[:, 1].contiguous(), gi, dx.view(m, d), acc[2 * d : 4 * d]
            )
        if not wgrad:
            return [dx, *(x.new_empty(0, dtype=torch.float32) for _ in leaves[1:])]
        if rows:
            return [dx, *RW.grads_out(dw, mwp, acc, go, bo, master_mask, h, d, into, into_mask, add_mask, mwp_ld)]
        packed = dw[: 2 * p].reshape(p // 32, 2, 32, d)
        dg = packed[:, 0].reshape(p, d)
        dv = packed[:, 1].reshape(p, d)
        grads = [
            dv[:h],
            dg[:h],
            dv[h:],
            dg[h:],
            dw[2 * p :],
            dwp,
            acc[2 * d : 3 * d],
            acc[3 * d : 4 * d],
            acc[4 * d : 4 * d + h],
            acc[4 * d + h :],
        ]
        targets = iter(into)
        out = [dx]
        for i, g in enumerate(grads):
            if into_mask & (1 << i):   # into its .grad (this glue path has no in-kernel form)
                t = next(targets)
                t.add_(g) if add_mask & (1 << i) else t.copy_(g)
                out.append(x.new_empty(0, dtype=torch.float32))
            else:
                out.append(g.to(torch.float32 if master_mask & (1 << i) else torch.bfloat16, copy=True))
        return out


class _Training(torch.autograd.Function):
    @staticmethod
    def forward(ctx, direction, mask, ds, *leaves):
        ctx.direction = direction
        ctx.master_mask = sum(1 << i for i, w in enumerate(leaves[1:]) if w.dtype == torch.float32)
        frozen = FROZEN_FORMS and bool(direction & UNPAD) and not any(w.requires_grad for w in leaves[1:])
        if frozen:
            from foldjet_engine.kernels import _capture

            cast = _capture.param_forms(("trimul_unpad_cast",), leaves[1:7], lambda: cast_training_weights(leaves[1:7]))
        else:
            cast = cast_training_weights(leaves[1:7])
        kernel_leaves = [
            leaves[0],
            *cast,
            *leaves[7:],
        ]
        _FROZEN[0] = frozen
        try:
            y, *saved = forward(kernel_leaves, mask, ds, direction)
        finally:
            _FROZEN[0] = False
        ctx.save_for_backward(mask, ds, *kernel_leaves, *saved)
        ctx.params = leaves[1:]
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        weights = ctx.params
        ctx.params = None
        from . import h100_single  # its FROZEN_BWD (``FJE_TRIMUL_FROZEN_BWD``) is the one switch of every TriMul frozen-weights backward

        frozen = h100_single.FROZEN_BWD and not any(ctx.needs_input_grad[4:])  # a design run: only the pair descends, no weight gradient is made
        into, into_mask, add_mask = ([], 0, 0) if frozen else grad_slots(weights, ctx.master_mask)
        _FROZEN[0] = FROZEN_FORMS and frozen and bool(ctx.direction & UNPAD)
        try:
          grads = backward(
            list(vals[2:13]),
            vals[0],
            vals[1],
            ctx.direction,
            list(vals[13:]),
            dy,
            ctx.master_mask,
            into,
            into_mask,
            add_mask,
            not frozen,
          )
        finally:
            _FROZEN[0] = False
        if frozen:
            return (None, None, None, grads[0], *([None] * 10))
        # the leaf gradients: written / added into the parameters' .grad by the gradient kernel where they take it (_grad_into)
        return (
            None,
            None,
            None,
            grads[0],
            *(None if into_mask & (1 << i) else g for i, g in enumerate(grads[1:])),
        )


def _inference_casts(mats):
    """The bf16 forms of the six matrices of an inference call, once per parameter version."""
    if all(w.dtype == torch.bfloat16 for w in mats):
        return cast_training_weights(mats)
    from foldjet_engine.kernels import _capture

    return _capture.param_forms(
        "trimul_h100_b200style_inference_weights", mats, lambda: cast_training_weights(mats), capture_reads_eager=True
    )


def contraction(leaves, mask, direction):
    """The planes K1 and the contraction of a one-direction any-L inference call (``rowpad_serves``): tri [h, B n, n] bf16, the input of the K3."""
    leaves = [leaves[0], *_inference_casts(list(leaves[1:7])), *leaves[7:]]
    return _run_rowpad(leaves, mask, direction, tri_only=True)[0]


def trimul(leaves, mask, ds, direction=0, out=None, skip_masked_rows=False, unpad=False):
    """Explicit H=D Hopper candidate; direction 0=bidi, 1=outgoing, 2=incoming. x [B, n, n, d]: B > 1 runs the samples in the same
    launches (tokens b-major; mask a token mask [B n] / pair mask [B n n] or empty, ds [B n, d]). skip_masked_rows: exact masked-row tile
    skipping (``h100_b200style_mskip``; the CALLER guarantees ln_out bias == 0 and not trained), used where its contract holds.
    unpad: the row-padded training form on the UNPADDED pair x [1, L, L, 256] (``h100_b200style_unpad``): mask a bool token mask over the Lp
    padded keys (Lp = the next multiple of 128, R = L rounded up to even rows, R <= Lp); y and dx come back [1, L, L, 256]."""
    x = leaves[0]
    bsz = x.shape[0] if x.ndim == 4 else 0
    if unpad:
        lp = mask.numel()
        if not (
            x.ndim == 4 and torch.is_grad_enabled() and bsz == 1 and x.shape[-1] == 256 and direction in (1, 2) and x.shape[1] == x.shape[2]
            and ds is None and not skip_masked_rows and out is None and mask.dtype == torch.bool and lp % 128 == 0
            and unpad_rows(x.shape[1]) <= lp and x.shape[1] <= lp and x.is_contiguous() and x.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(x.device) == (9, 0)
        ):
            raise ValueError("unpadded row-padded TriMul: one sample, one direction, D256 bf16 training, a bool token mask over Lp keys")
    rowpad = (
        x.ndim == 4
        and not torch.is_grad_enabled()
        and ds is None
        and mask.numel() in (0, x.shape[0] * x.shape[1])
        and rowpad_serves(x, direction)
    )
    # row-padded training planes [1, R, Lp, 256] (R < Lp, Lp a multiple of 128, R even): one sample, one direction, a bool token mask over the Lp keys
    rect = (
        x.ndim == 4
        and torch.is_grad_enabled()
        and bsz == 1
        and x.shape[-1] == 256
        and direction in (1, 2)
        and x.shape[1] < x.shape[2]
        and x.shape[1] % 2 == 0
        and x.shape[2] % 128 == 0
        and mask.dtype == torch.bool
        and mask.numel() == x.shape[2]
    )
    if (
        x.dtype != torch.bfloat16
        or x.ndim != 4
        or bsz < 1
        or (x.shape[1] != x.shape[2] and not rect)
        or (x.shape[-1] not in WIDTHS and not rowpad and x.shape[-1] not in INFER_WIDTHS)
        or ((x.shape[2] % 64 or x.shape[2] < 64) and not rowpad and not unpad)
        or not x.is_contiguous()
        or direction not in (0, 1, 2)
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        raise ValueError(
            "B200-style Hopper TriMul requires BF16, D256/384/512, L a multiple of 128 (any L for one-sample, one-direction D256 / D384 inference)"
        )
    h = leaves[6].shape[1] if leaves[6].ndim == 2 else -1
    same = h == x.shape[-1] * (2 if direction == 0 else 1)
    if not (same or (direction in (1, 2) and (x.shape[-1], h) in HIDDEN_NE_WIDTH)):
        raise ValueError(f"B200-style Hopper TriMul requires hidden=D per direction, or one direction at (D, hidden) in {HIDDEN_NE_WIDTH}")
    if leaves[1].shape != (h, x.shape[-1]) or leaves[6].shape != (x.shape[-1], h):
        raise ValueError("B200-style Hopper TriMul: the projection shapes do not match the hidden width")
    expected = [(h, x.shape[-1])] * 4 + [(x.shape[-1], x.shape[-1]), (x.shape[-1], h)]
    if (
        len(leaves) != 11
        or any(
            w.device != x.device or w.dtype not in (torch.bfloat16, torch.float32) or tuple(w.shape) != shape
            for w, shape in zip(leaves[1:7], expected, strict=True)
        )
        or any(
            w.device != x.device or w.dtype != torch.float32 or not w.is_contiguous() or w.shape != (width,)
            for w, width in zip(leaves[7:], (x.shape[-1], x.shape[-1], h, h), strict=True)
        )
        or (
            ds is not None
            and (
                ds.device != x.device or ds.dtype != torch.bfloat16 or not ds.is_contiguous() or ds.shape != (bsz * x.shape[2], x.shape[-1])
            )
        )
        or mask.device != x.device
        or not mask.is_contiguous()
        or mask.dtype not in (torch.bool, torch.bfloat16, torch.float32)
        or (mask.numel() not in (0, bsz * x.shape[2], bsz * x.shape[1] * x.shape[2]) and not unpad)
    ):
        raise ValueError("invalid B200-style Hopper weights, norm affines, mask or dropout scale")
    if skip_masked_rows:
        from .h100_b200style_mskip import serves as skip_serves

        if skip_serves(x, mask, ds, direction, h):
            direction |= SKIP
    if not torch.is_grad_enabled():
        if skip_masked_rows and (direction & ~SKIP) in (1, 2) and (x.shape[-1], h) == (384, 256):   # the RFD4 route (pair 384, hidden 256, one direction): tail-packed row-padded K1 / K3 at L % 64 in {16, 32} (bit-identical; FJE_TRIMUL_TAILPACK[_K1]=0 opts out)
            direction |= TAIL
        # fp32 masters: the bf16 casts once per parameter version, not per call (FoldJet: thousands of copy launches per trunk)
        cast = _inference_casts(list(leaves[1:7]))
        kernel_leaves = [
            x,
            *cast,
            *leaves[7:],
        ]
        if out is not None:
            inference_into(kernel_leaves, mask, ds, direction, out)
            return out
        return inference(kernel_leaves, mask, ds, direction)
    if ds is None and not (unpad and UNPAD_NODS) and not ((direction & ~SKIP) in (1, 2) and (x.shape[-1], h) in HIDDEN_NE_WIDTH) and not (
        (direction & ~SKIP) == 0 and (x.shape[-1], h) in BIDIR_TUNED
    ):
        # (hidden != pair: no dropout scale at all -- K3 and the gate backward skip their per-element ds loads when it is absent, the
        # same products as a unit scale; the long-scoreboard stall of the training K3 epilogue)
        from ._h100_pack import training_unit_scale

        ds = x.new_ones((mask.numel(), x.shape[-1])) if unpad else x.new_ones((bsz * x.shape[2], x.shape[-1])) if rect else training_unit_scale(x)
    from .h100_b200style_static import PIPELINED

    # the k3pipe training forward: P / G regenerated in the backward (REGEN_PG), or not needed at all (GATE_FUSED under the skip contract)
    if (REGEN_PG or (GATE_FUSED and direction & SKIP)) and ds is None and (x.shape[-1], h) in PIPELINED and direction != 0:
        direction |= REGEN
    if unpad:
        direction |= UNPAD
    return _Training.apply(direction, mask, ds, *leaves)


