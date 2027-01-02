# SPDX-License-Identifier: Apache-2.0
"""Self-paced Hopper (sm_90a) bidirectional TriMul Forward K1 (D=128, H=256, C_ab=512).

Uses ``b200style/k1self_bidir.cu``:
- 4 self-paced compute warpgroups per CTA (512 threads, 127 regs/thr, 0B spill, no producer warpgroup).
- 24 KB SMEM per warpgroup (16 KB x stage + 8 KB ab stage) for double-buffered 8 KB [64, 1, 64] TMA plane stores
  and overlapped x prefetch across tiles.
- 128 KB cooperative weight ring (4 x 32 KB blocks, wgmma m64n128k16) reading row-major (wl, wlg, wr, wrg) in place.
- Wave-balanced tail splitting across idle SMs for partial last waves (L=384, L=768, etc.).
- Hopper PDL (griddepcontrol.wait) and optional TMA ``x_n = LN_in(x)`` save.
"""

import torch

from foldjet_engine.kernels import _pdl
from foldjet_engine.kernels._device import num_sms
from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_uni_wide_inference as I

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

PDL = _pdl.enabled()
D = 128
H = 256
C_AB = 512


@T.device_cache
def k1_bidir_kernel(save_xn=False, save_stats=False, nwg=4, nst=3, bw128=True, bal=True, nres=0, nring=4, mt=0, extra=()):
    flags = [
        *_FLAGS,
        f"-I{K._headers()}",
        f"-DK1SB_SAVE_XN={int(save_xn)}",
        f"-DK1SB_SAVE_STATS={int(save_stats)}",
        f"-DK1SB_NWG={int(nwg)}",
        f"-DK1SB_NST={int(nst)}",
        f"-DK1SB_BW128={int(bw128)}",
        f"-DK1SB_BAL={int(bal)}",
        f"-DK1SB_NRES={int(nres)}",
        f"-DK1SB_NRING={int(nring)}",
        f"-DK1SB_MT={int(mt)}",
        *extra,
    ]
    kernel = T.load_unit(str(T.compile(K.R / "k1self_bidir.cu", flags)), "b200style_k1self_bidir").kernel(
        "mw_b200style_k1_self_bidir"
    )
    blk_bytes = 32768 if bw128 else 16384
    wg_bytes = 24576 if nst == 3 else nst * 16384
    nbar_x = 1 if nst == 3 else nst
    smem = nwg * wg_bytes + (nres + nring) * blk_bytes + 2 * D * 4 + (nwg * nbar_x + 2 * nring) * 8
    assert smem <= 232448, f"SMEM {smem} > 232448"
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def front_bidir(
    x,
    mask,
    gi,
    bi,
    *,
    wq,
    ab=None,
    xn=None,
    stats=None,
    save_xn=False,
    save_stats=False,
    eps=1e-5,
    nwg=4,
    nst=3,
    bw128=True,
    bal=True,
    nres=0,
    nring=4,
    pdl=True,
    extra=(),
):
    """Run self-paced wave-balanced bidirectional TriMul Forward K1 (D=128, H=256, C_ab=512).

    Args:
        x: [B, N, N, 128] or [rows, N, 128] BF16 contiguous tensor.
        mask: None, 1D token mask [rows] (bool/uint8), or 2D pair mask [rows, N] (fp32/bf16/bool/uint8).
        gi, bi: [128] FP32 LayerNorm affine parameters.
        wq: tuple of 4 row-major [256, 128] BF16 weights (wl, wlg, wr, wrg) read in place (no weight-pack launch).
        ab: optional preallocated [512, rows, N] BF16 output planes.
        xn: optional preallocated [rows, N, 128] BF16 normalized input (used when ``save_xn=True``).
        stats: optional preallocated [rows * N, 2] FP32 LN_in (mean, rstd) (used when ``save_stats=True``).
        save_xn: emit ``x_n = LN_in(x)`` via TMA 3D store directly from K1.
        save_stats: emit LN_in (mean, rstd) per token.
    Returns:
        ``ab`` if ``not save_xn and not save_stats``, else tuple of requested outputs.
    """
    if len(wq) != 4 or any(w.shape != (H, D) or w.dtype != torch.bfloat16 or not w.is_contiguous() for w in wq):
        raise ValueError("wq must be 4 contiguous BF16 [256, 128] tensors (wl, wlg, wr, wrg)")
    if x.ndim == 4:
        bsz, n, n2, d = x.shape
        if n != n2 or d != D:
            raise ValueError(f"Expected x [B, N, N, 128], got {tuple(x.shape)}")
        rows = bsz * n
        x_3d = x.view(rows, n, D)
    elif x.ndim == 3:
        rows, n, d = x.shape
        if d != D:
            raise ValueError(f"Expected x [rows, N, 128], got {tuple(x.shape)}")
        x_3d = x
    else:
        raise ValueError(f"Expected 3D or 4D x, got {x.ndim}D")

    if ab is None:
        ab = x.new_empty((C_AB, rows, n))
    if save_xn and xn is None:
        xn = x.new_empty((rows, n, D))
    if save_stats and stats is None:
        stats = torch.empty((rows * n, 2), device=x.device, dtype=torch.float32)

    token_mask = False
    mt = 0
    if mask is not None:
        if mask.ndim == 1:
            token_mask = True
            if mask.dtype not in (torch.bool, torch.uint8):
                mask = mask.to(torch.uint8)
        else:
            mask = mask.reshape(rows, n)
            if mask.dtype == torch.float32:
                mt = 0
            elif mask.dtype == torch.bfloat16:
                mt = 1
            elif mask.dtype in (torch.bool, torch.uint8):
                mt = 2
            else:
                mask = mask.float()
                mt = 0
        mask = mask.contiguous()

    tj = -(-n // 64)
    tiles = rows * tj
    kernel, smem = k1_bidir_kernel(
        save_xn=save_xn,
        save_stats=save_stats,
        nwg=nwg,
        nst=nst,
        bw128=bw128,
        bal=bal,
        nres=nres,
        nring=nring,
        mt=mt,
        extra=extra,
    )
    null = T._launch_module().TensorMap(b"\0" * 128)
    wq_box = [64, 64] if bw128 else [64, 32]
    tm_wq = [I._map(w, wq_box, [D, H], [D * 2]) for w in wq]
    tm_x = I._map(xn, [64, 64, 1], [D, n, rows], [D * 2, n * D * 2]) if save_xn else null
    ab_box = [64, 1, 64]

    fields = [
        I._map(x_3d, [64, 64, 1], [D, n, rows], [D * 2, n * D * 2]),
        null,
        I._map(ab, ab_box, [n, rows, C_AB], [n * 2, rows * n * 2]),
        mask,
        gi,
        bi,
        ab,
        stats if save_stats else None,
        xn if save_xn else None,
        n,
        n,
        tj,
        tiles,
        1,
        n,
        1,
        float(eps),
        n * D,
        D,
        1,
        int(token_mask),
        0 if rows == n else rows,
        0,
        None,
        None,
        *tm_wq,
        tm_x,
    ]
    param = T._launch_module().Struct(fields)
    assert len(param.pack()) == 1152, f"Unexpected K1ParamsBidir size: {len(param.pack())}"
    sms = num_sms(x.device.index)
    cta_rounds = -(-tiles // nwg)
    grid_x = sms if bal and cta_rounds < sms else min(cta_rounds, sms)
    # When bal=True and cta_rounds < sms, allow split waves across SMs:
    if bal and cta_rounds < sms:
        split = 4 if 4 * cta_rounds <= sms else (2 if 2 * cta_rounds <= sms else 1)
        grid_x = split * cta_rounds
    with T.native_context(x.device):
        kernel.launch((grid_x, 1, 1), (128 * nwg, 1, 1), [param], smem, pdl=pdl and PDL)

    if save_xn and save_stats:
        return ab, xn, stats
    if save_xn:
        return ab, xn
    if save_stats:
        return ab, stats
    return ab
