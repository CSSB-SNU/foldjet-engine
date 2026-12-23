# SPDX-License-Identifier: Apache-2.0
# Patches b200style/k3.cu (Apache-2.0; built on tmn_kernels.cuh, Anthropic, uplifting-biomolecular-modeling) into the build source;
# modified 2026-12-14: ``narrow_last_block`` (widths that are not a multiple of the column block). See licenses/THIRD_PARTY_NOTICES.md.
"""Compile the inference-only K3 branch without saved activations or scale loads."""

from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_b200style_balance as _BAL
from . import h100_wide_inference as BI


def narrow_last_block(body, d, bn):
    """k3.cu at a width D that BN does not divide (the inference-only widths, ``K.INFER_WIDTHS``): NCB = ceil(D / BN) column blocks, the
    last one BNL = D - (NCB - 1) BN wide (448 = 256 + 192, 320 = 192 + 128). The consumer's column-block loop is unrolled, so the last
    block's wgmma is the n = BNL instruction on the first BNL / 2 accumulators (no runtime branch around a wgmma) and its gate fold /
    epilogue stop at BNL columns. The producer loads the last block's weight chunks with the BN-row box: TMA zero-fills the rows past D
    (the transaction byte count is the full box either way); the residual tile's 64-column boxes past D are zero-filled on load and
    dropped on store by TMA, and the epilogue never writes them. Every column < D gets exactly the products of a divisible width."""
    bnl = d - (d // bn) * bn
    assert bnl in (64, 128, 192) and bnl < bn, (d, bn)

    def sub(old, new, count=1):
        nonlocal body
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)

    # (k3.cu, the inference K3 and the standard saving K3; k3d384_tmasave.cu, the TMA-saving K3 of the training forward)
    sub("constexpr int NCB = D / BN, KG = D / 64, KP = H / 64;", "constexpr int NCB = (D + BN - 1) / BN, KG = D / 64, KP = H / 64;\nconstexpr int BNL = D - (NCB - 1) * BN;")
    first = "64" if "static_assert(D % BN == 0 && (BN == 64" in body else "128"
    sub(f"static_assert(D % BN == 0 && (BN == {first}", f"static_assert(NCB >= 2 && (BNL == 64 || BNL == 128 || BNL == 192) && BNL < BN && (BN == {first}")
    sub(
        "TMN_DEVI void tma_store_2d(",
        "template <int TA> TMN_DEVI void mma_cb(int cb, float (&d)[NACC], uint64_t a, uint64_t b, int acc) {\n"
        + ("  if constexpr ((K3_DIAG & 2) != 0) return;\n" if "K3_DIAG" in body else "")
        + "  if (cb != NCB - 1) { mma_n<TA>(d, a, b, acc); return; }\n"
        "  if constexpr (BNL == 64) mw_mma64<TA>(*reinterpret_cast<float(*)[32]>(&d[0]), a, b, acc);\n"
        "  else if constexpr (BNL == 128) mw_mma128<TA>(*reinterpret_cast<float(*)[64]>(&d[0]), a, b, acc);\n"
        "  else mw_mma192<TA>(*reinterpret_cast<float(*)[96]>(&d[0]), a, b, acc);\n"
        "}\n"
        "TMN_DEVI void tma_store_2d(",
    )
    for ta in (0, 1):
        old = f"mma_n<{ta}>(acc, "
        assert body.count(old) >= 1
        sub(old, f"mma_cb<{ta}>(cb, acc, ", body.count(old))
    # the consumer's column-block loop (4-space indent; the producer's loops are deeper): unrolled, so cb is a constant in every block
    loop = "    for (int cb = 0; cb < NCB; ++cb) {\n      const int xbi" if "      const int xbi" in body else "\n    for (int cb = 0; cb < NCB; ++cb) {\n"
    sub(loop, loop.replace("    for (int cb", "#pragma unroll\n    for (int cb", 1))
    sub(
        "          const int c = cb * BN + 8 * g + q2;\n",
        "          if (cb == NCB - 1 && 8 * g >= BNL) break;\n          const int c = cb * BN + 8 * g + q2;\n",
    )
    sub(
        "        const int cc = 8 * g + q2, c = cb * BN + cc;\n",
        "        if (cb == NCB - 1 && 8 * g >= BNL) break;\n        const int cc = 8 * g + q2, c = cb * BN + cc;\n",
    )
    return body


@T.device_cache
def output_kernel(d, h, cfg, rowpad=False, xbuf=1, extra=(), bal=False, t64=False, tail=False):
    """rowpad: the any-L one-sample form (k3.cu ROWPAD: 64-token chunks of one pair row, padded planes); xbuf: residual / output
    tiles per warpgroup (k3.cu XBUF)."""
    bn, stages = cfg[:2]
    wstages = cfg[2] if len(cfg) > 2 else 0  # the weight chunks in their own ring (k3.cu WSTAGES)
    source = K.R / ("k3reorder.cu" if d == 512 else "k3.cu")
    body = source.read_text()
    for anchor in (
        "if (p.pv)",
        "if(p.mu && (lane&3)==0)" if d == 512 else "if (p.mu)",
        "if (p.ds)",
    ):
        assert body.count(anchor) == 1, anchor
        body = body.replace(anchor, "if constexpr (false)")
    old = "mw_b200style_k3reorder" if d == 512 else "mw_b200style_k3"
    name = "mw_b200style_k3_static" + ("_bal" if bal else "") + ("_t64" if t64 else "") + ("_tp" if tail else "")
    assert old in body
    body = body.replace(old, name)
    if d % bn:
        body = narrow_last_block(body, d, bn)
    if t64:
        assert not rowpad and not bal
        body = patch_t64(body)
    if tail:
        assert rowpad and not t64
        from .h100_b200style_tailpack import patch_k3 as _patch_tail

        body = _patch_tail(body)
    if bal:
        assert (tail or not rowpad) and not any("K3_XSPF=1" in e for e in extra)
        body = _BAL.patch_k3(body)
        if tail:   # the tail-packed tile body takes the unit's column-block run
            assert body.count(", 0, NCB);") == 2
            body = body.replace(", 0, NCB);", ", cb0, ncb);")
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        f"-I{K._headers()}",
        f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}",
        f"-DHIDDEN={h}",
        f"-DBLOCKN={bn}",
        f"-DSTAGES={stages}",
        *([f"-DWSTAGES={wstages}"] if wstages else []),
        "-DGFOLD=1",
        "-DTMN_SIGMOID_TANH=1",
        "-DMW_MINB=1",
        "-DMW_K1_STREAM=1",
        *(["-DROWPAD=1"] if rowpad else []),
        *([f"-DXBUF={xbuf}"] if xbuf != 1 else []),
        *extra,  # measurement builds only (e.g. -DK3_DIAG=1)
    ]
    kernel = T.load_unit(str(T.compile_text(body, flags)), "b200style_k3_static" + ("_bal" if bal else "") + ("_t64" if t64 else "") + ("_tp" if tail else "")).kernel(name)
    mt = 64 if t64 else 128
    if wstages:  # operand ring + weight ring + residual tiles + LN vectors / partials + barriers (k3.cu shared layout)
        smem = stages * mt * 128 + wstages * bn * 128 + xbuf * 2 * 64 * bn * 2 + 16 * d + 4096 + 3 * 512 + 16 * (stages + xbuf + wstages)
    # resident weights (k3.cu K3_WRES, one column block): the operand ring holds 16 KB chunks only
    elif any("K3_WRES=1" in e for e in extra):
        smem = stages * 128 * 128 + (d // 64 + h // 64) * bn * 128 + xbuf * 2 * 64 * bn * 2 + 16 * d + 4096 + 3 * 512 + 16 * (stages + xbuf + 1)
    else:
        smem = BI._k3_smem(d, bn, stages) + (xbuf - 1) * (2 * 64 * bn * 2 + 16)
    if any("K3_CSCALE=1" in e for e in extra):  # the channel-scale vector [h] fp32 (k3.cu K3_CSCALE)
        smem += 4 * h
    if smem > 232448:
        raise ValueError("K3 resources")
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


#: hidden != pair (``K.HIDDEN_NE_WIDTH``): (D, h) -> (BN, stages) of the software-pipelined K3 (k3pipe.cu), which serves both the
#: inference call and the training forward (``save``: + LN_out statistics, P, G) at that pair. Absent: k3.cu / k3d384_tmasave.cu.
#: Release shape D384 / h256, B4 L256 (H100): inference K3 290 -> 274 us, training-forward K3 484 -> 433 us; same y as k3.cu
#: bitwise, every gradient of a training step within 1e-7.
PIPELINED = {(384, 256): (192, 4), (384, 768): (192, 4)}  # (384, 768): the bidirectional pair of K.BIDIR_TUNED
#: k3pipe inference builds with K3OV_FOLD (P / 2, G / 2 carried: y = x + tanh(G / 2) (P / 2) + P / 2)
K3_FOLD = True


@T.device_cache
def pipelined_kernel(d, h, cfg, save=False, extra=()):
    """k3pipe.cu: the products of k3.cu with the previous work item's epilogue under the gate MMAs of the next (bf16 P / G
    carried in registers); ``save``: the training form; ``extra``: measurement-only -D flags (K3_DIAG, K3OV_HINT=0, ...)."""
    bn, stages = cfg
    flags = [
        "-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo",
        f"-I{K._headers()}", f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}", f"-DHIDDEN={h}", f"-DBLOCKN={bn}", f"-DSTAGES={stages}",
        "-DGFOLD=1", "-DTMN_SIGMOID_TANH=1", "-DMW_MINB=1", "-DMW_K1_STREAM=1",
        *(["-DK3OV_SAVE=1"] if save else []),
        *extra,
    ]
    kernel = T.load_unit(str(T.compile(K.R / "k3pipe.cu", flags)), "b200style_k3pipe").kernel("mw_b200style_k3pipe")
    smem = BI._k3_smem(d, bn, stages)   # the k3.cu layout: ring, x / y tiles, fold vectors, LN partials, barriers
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def patch_t64(body):
    """The ROWPAD K3 with a 64-token tile: one 64-token chunk of one pair row per CTA step, one consumer warpgroup (256 threads), operand slots of
    [64 tok x 64 k]. The per-token arithmetic and the order of every accumulation are the 128-token tile's (measurement route)."""

    def sub(old, new, count=1):
        nonlocal body
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)

    sub("MT = 128;", "MT = 64;")
    sub("__launch_bounds__(384, 1)", "__launch_bounds__(256, 1)")
    sub("i += 384", "i += 256", 2)
    sub("mbar_init(empty + s, 8)", "mbar_init(empty + s, 4)")
    sub("mbar_init(wempty + s, 8)", "mbar_init(wempty + s, 4)")
    sub("              tma_load_2d(a + 8192, &p.tri, full + s, tok0 + 64, k * 64);\n", "")
    return body
