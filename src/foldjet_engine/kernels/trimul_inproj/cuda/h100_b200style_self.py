# SPDX-License-Identifier: Apache-2.0
"""The D128 one-direction inference K1 / K3 with self-paced warpgroups (``b200style/k1self.cu``, ``b200style/k3self.cu``).

Three independent warpgroups per CTA, each streaming 64-token tiles through its own shared-memory stages, the weights resident, no
producer warpgroup; the arithmetic of the direct K1 (``h100_b200style_direct``) and of the static K3 (``h100_b200style_static``) operation
for operation: planes, LN_in statistics and y are bit-identical to theirs.
"""

from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_uni_wide_inference as I
from foldjet_engine.kernels import _pdl

_FLAGS = (
    "-std=c++17",
    "-O3",
    "-arch=sm_90a",
    "--cubin",
    "-lineinfo",
    "-DMW_MINB=1",
    "-DMW_K1_STREAM=1",
    "-DTMN_MASK_TEMPLATE=1",
    "-DTMN_SIGMOID_TANH=1",
    "-DTMN_K1_BULK_STORE=1",
)
#: programmatic dependent launch of both kernels (the engine switch FOLDJET_ENGINE_H100_PDL): what they run before their
#: griddepcontrol.wait is listed in the sources; same values either way
PDL = _pdl.enabled()
#: extra nvcc flags of measurement builds (K1S_DIAG, K3S_DIAG)
K1_EXTRA, K3_EXTRA = (), ()
#: warpgroups per CTA / 16 KB tri stages per warpgroup of the K3
K3_NWG, K3_NTRI = 3, 1


@T.device_cache
def k1_kernel(extra=()):
    kernel = T.load_unit(str(T.compile(K.R / "k1self.cu", [*_FLAGS, f"-I{K._headers()}", *extra])), "b200style_k1self").kernel(
        "mw_b200style_k1_self"
    )
    smem = 3 * 2 * 16384 + 131072 + 1024 + 7 * 8
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


@T.device_cache
def k3_kernel(nwg, ntri, extra=()):
    flags = [*_FLAGS, f"-I{K._headers()}", f"-I{T.SOURCES / 'wide_forward'}", f"-DNWG={nwg}", f"-DNTRI={ntri}", *extra]
    kernel = T.load_unit(str(T.compile(K.R / "k3self.cu", flags)), "b200style_k3self").kernel("mw_b200style_k3_self")
    smem = nwg * (2 + ntri) * 16384 + 65536 + 2048 + nwg * (4 * 64 * 2 + 3 * 64) * 4 + 8 * (nwg * (2 + ntri) + 1)
    if smem > 232448:
        raise ValueError("K3 resources")
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def front(x, weights, token_mask, gi, bi, ab, xs, extra=(), pdl=True, transposed=False):
    """``h100_b200style_direct.front`` at D128 (one direction): planes ab [2 h, rows, np], np a multiple of 16.

    ``transposed`` (one sample): tile token (i, j) reads pair[j][i] and its LN_in statistics are stored at pair token (j, i): the planes
    are the exact transposes, so the incoming contraction runs in the outgoing form."""
    rows, n, d, h = x.shape[0] * x.shape[1], x.shape[1], x.shape[-1], ab.shape[0] // 2
    np_ = ab.shape[-1]
    prow = rows if rows != n else np_
    tj = -(-np_ // 64)
    tiles = prow * tj
    kernel, smem = k1_kernel((*K1_EXTRA, *extra, *(("-DK1S_TRANSPOSED=1",) if transposed else ())))
    null = T._launch_module().TensorMap(b"\0" * 128)
    fields = [
        I._map(x, [64, 64, 1], [d, n, rows], [n * d * 2, d * 2] if transposed else [d * 2, n * d * 2]),
        null,
        I._map(ab, [64, 1, 128], [np_, prow, 2 * h], [np_ * 2, prow * np_ * 2]),
        token_mask, gi, bi, ab, xs, None,
        n, np_, tj, tiles, 1, n, 1, 1e-5, n * d, d, 1, 1,
        0 if rows == n else rows,
        0,
        *[I._map(w, [64, 32], [d, h], [d * 2]) for w in weights],
    ]  # fmt: skip
    param = T._launch_module().Struct(fields)
    assert len(param.pack()) == 1024
    kernel.launch((min(tiles, num_sms(x)), 1, 1), (384, 1, 1), [param], smem, pdl=pdl and PDL)


def num_sms(x):
    from foldjet_engine.kernels._device import num_sms as sms

    return sms(x.device.index)


def output(x, tri, xs, vec, wpf, wgf, y, extra=(), pdl=True):
    """The K3 of ``h100_b200style.rowpad_k3`` at D128 / h128: tri [h, prow, np]; y written like x [B, n, n, d]."""
    bsz, n, d = x.shape[0], x.shape[1], x.shape[-1]
    h, np_ = wpf.shape[1], tri.shape[-1]
    prow = tri.numel() // (h * np_)
    rows, cj = bsz * n, -(-n // 64)
    kernel, smem = k3_kernel(K3_NWG, K3_NTRI, (*K3_EXTRA, *extra))
    pair = ([64, 64, 1], [d, n, rows], [d * 2, n * d * 2])
    fields = [
        I._map(tri, [64, 1, 64], [np_, prow, h], [np_ * 2, prow * np_ * 2]),
        I._map(x, *pair),
        I._map(wpf, [64, 128], [h, d], [h * 2]),
        I._map(wgf, [64, 128], [d, d], [d * 2]),
        I._map(y, *pair),
        vec, xs, rows, n, cj, rows * cj,
    ]  # fmt: skip
    kernel.launch((min(rows * cj, num_sms(x)), 1, 1), (128 * K3_NWG, 1, 1), [T._launch_module().Struct(fields)], smem, pdl=pdl and PDL)
    return y
