"""Native 64-token D512 training fronts (``k1sssave_t64.cu``): the tile is 64 tokens by design, a cluster of two CTAs (two tiles) shares one multicast
weight stream, and the two consumer warpgroups of a CTA take alternate weight blocks of the tile (one's epilogue overlaps the other's mainloop).
Valid at every multiple of 64 tokens; there is no tail handling (the tile count m / 64 is even whenever L is a multiple of 8)."""
from foldjet_engine import _switches as _sw

import os

from foldjet_engine.kernels._device import num_sms
from . import _h100_runtime as T
from . import h100_uni_wide_inference as I


def _config(d, backward):
    """(tokens, ring stages, weight rows per block, wait depth, cached LN k blocks, cluster of two CTAs sharing a multicast weight stream)."""
    return (64, 8, 128, 1, 7, 0)


@T.device_cache
def _kernel(d, h, backward, cfg):
    tokens, stages, bn, wait, cache, cluster = cfg[:6]
    smem = tokens * d * 2 + stages * bn * 128 + 2 * 16384 + 512
    name = f"mw_b200style_k1sssave{'wb' if backward else ''}_t64_n{bn}s{stages}w{wait}c{cache}cl{int(cluster)}"
    extra = _sw.ENV.get("FJ_T64_FLAGS", "")  # development switches (-DT64_NOMC, -DT64_NOEPI)
    name += ("_" + "".join(c for c in extra if c.isalnum())) if extra else ""
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        f"-I{I._headers()}",
        f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}",
        f"-DHIDDEN={h}",
        f"-DBACKWARD={int(backward)}",
        f"-DTOKENS={tokens}",
        f"-DSTAGES={stages}",
        f"-DWAITN={wait}",
        f"-DCACHEK={cache}",
        f"-DT64_CLUSTER={int(cluster)}",
        "-DMW_MINB=1",
        "-DMW_K1_STREAM=1",
        "-DTMN_SIGMOID_TANH=1",
        f"-DBLOCKN={bn}",
        f"-DKERNEL_NAME={name}",
    ]
    flags += extra.split()
    if _sw.ENV.get("PP_DEV_PTXASV"):
        flags += ["-Xptxas", "-v"]
    path = T.compile(T.SOURCES / "b200style/k1sssave_t64.cu", flags)
    kernel = T.load_unit(str(path), "b200style_k1sssave_t64").kernel(name)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def front(x, w1, mask, gi, bi, ab, xs, dpl=None, dcat=None, xn=None, cfg=None):
    n, d, h = x.shape[1], x.shape[-1], ab.shape[0] // 2
    m = x.numel() // d
    backward = dcat is not None
    cfg = cfg or _config(d, backward)
    tokens, stages, bn = cfg[:3]
    kernel, smem = _kernel(d, h, backward, cfg)
    am = I._map(ab, [64, 32], [m, 2 * h], [m * 2])
    fields = [
        I._map(x, [64, tokens], [d, m], [d * 2]),
        I._map(w1, [64, bn // 2], [d, 4 * h], [d * 2]),
        am,
        I._map(dpl, [64, 64], [m, 2 * h], [m * 2]) if backward else am,
        I._map(dcat, [64, 64], [dcat.shape[1], m], [dcat.shape[1] * 2]) if backward else am,
        I._map(xn, [64, tokens], [d, m], [d * 2]) if xn is not None else am,
        mask,
        gi,
        bi,
        xs if backward else None,
        None if backward else xs,
        m,
        n,
        m // tokens,
        int(xn is not None),
    ]
    unit = 2 if cfg[5] else 1
    kernel.launch(
        (unit * min(m // tokens // unit, num_sms(x.device.index) // unit), 1, 1),
        (128 * 3, 1, 1),
        [T._launch_module().Struct(fields)],
        smem,
    )
    return xn is not None
