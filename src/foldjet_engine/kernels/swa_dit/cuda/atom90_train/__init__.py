"""Fused Hopper (sm_90a) multi-GEMM weight-gradient & vectorized split-K finalize kernels for AtomDiT training."""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

_DIR = Path(__file__).parent
_WG_SMEM = 3 * (2 * 64 * 64 * 2 + 2 * 64 * 64 * 2)  # 98,304 bytes (3 stages x 32 KB, 2 CTAs/SM)

_WNAMES = (
    "g1",
    "g2",
    "gkv",
    "sc1_w",
    "bi1_w",
    "sc2_w",
    "bi2_w",
    "kv_sc_w",
    "kv_bi_w",
)
_WIDX = {
    "g1": 0,
    "sc1_w": 1,
    "bi1_w": 3,
    "g2": 14,
    "sc2_w": 15,
    "bi2_w": 17,
    "gkv": 23,
    "kv_sc_w": 24,
    "kv_bi_w": 26,
}


class _Bf16GemmDesc(ctypes.Structure):
    _fields_ = [
        ("A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("lda", ctypes.c_int),
        ("ldb", ctypes.c_int),
    ]


class _WgradBf16Args(ctypes.Structure):
    _fields_ = [
        ("gemms", _Bf16GemmDesc * 11),
        ("partials", ctypes.c_void_p),
        ("tile_gemm", ctypes.c_uint8 * 24),
        ("tile_tm128", ctypes.c_uint8 * 24),
        ("tile_tn128", ctypes.c_uint8 * 24),
        ("tile_sub0", ctypes.c_uint8 * 24),
        ("tile_sub1", ctypes.c_uint8 * 24),
        ("M", ctypes.c_int),
        ("total_subtiles", ctypes.c_int),
        ("split_k", ctypes.c_int),
    ]


class _WgradCondF32Args(ctypes.Structure):
    _fields_ = [
        ("dmod", ctypes.c_void_p),
        ("dmkv", ctypes.c_void_p),
        ("nc", ctypes.c_void_p),
        ("c2g", ctypes.c_void_p),
        ("partials", ctypes.c_void_p),
        ("N", ctypes.c_int),
        ("split_k", ctypes.c_int),
    ]


class _FinReduceArgs(ctypes.Structure):
    _fields_ = [
        ("act_partials", ctypes.c_void_p),
        ("cond_partials", ctypes.c_void_p),
        ("gamma_parts", ctypes.c_void_p),
        ("S_act", ctypes.c_int),
        ("act_stride_tiles", ctypes.c_int),
        ("S_cond", ctypes.c_int),
        ("cond_stride_tiles", ctypes.c_int),
        ("cond_tile_off", ctypes.c_int),
        ("has_up", ctypes.c_int),
        ("cs_sc1", ctypes.c_void_p),
        ("cs_bq", ctypes.c_void_p),
        ("cs_so", ctypes.c_void_p),
        ("cs_sc2", ctypes.c_void_p),
        ("cs_st", ctypes.c_void_p),
        ("cs_bs", ctypes.c_void_p),
        ("dgamma_pair", ctypes.c_void_p),
        ("dwb", ctypes.c_void_p),
        ("g1", ctypes.c_void_p),
        ("g2", ctypes.c_void_p),
        ("gkv", ctypes.c_void_p),
        ("sc1_w", ctypes.c_void_p),
        ("bi1_w", ctypes.c_void_p),
        ("sc2_w", ctypes.c_void_p),
        ("bi2_w", ctypes.c_void_p),
        ("kv_sc_w", ctypes.c_void_p),
        ("kv_bi_w", ctypes.c_void_p),
        ("out", ctypes.c_void_p * 27),
        ("out_dwu", ctypes.c_void_p),
        ("bf", ctypes.c_uint32),
        ("wbf", ctypes.c_uint32),
    ]


class _GammaFinArgs(ctypes.Structure):
    _fields_ = [
        ("gamma_parts", ctypes.c_void_p),
        ("out0", ctypes.c_void_p),
        ("out14", ctypes.c_void_p),
        ("out23", ctypes.c_void_p),
        ("bf_mask", ctypes.c_uint32),
    ]


@functools.lru_cache(maxsize=None)
def _cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = ("-std=c++17", "-O3", "-arch=sm_90a", "-cubin", "-lineinfo", f"-I{_DIR}")
    return str(_nvcc.cubin("atom90_train/wgrad_sm90_v2", flags, source=_DIR / "wgrad_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _kernel(name: str, device_index: int):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    smem = _WG_SMEM if name == "wgrad_bf16_sm90" else 0
    with torch.cuda.device(device_index):
        return driver.Kernel(_cubin(), name, smem, pdl=True)


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _choose_split_k(cta_tiles: int, M: int, k_unit: int, target_ctas: int, cap: int = 24) -> int:
    max_sk = max(1, (M + k_unit - 1) // k_unit)
    sk = max(1, (target_ctas + cta_tiles - 1) // cta_tiles)
    return min(sk, max_sk, cap)


def wgrad_and_finalize_bf16(
    *,
    dp: torch.Tensor,
    x1: torch.Tensor,
    xkv: torch.Tensor,
    du: torch.Tensor,
    gated: torch.Tensor,
    dab: torch.Tensor,
    x2: torch.Tensor,
    dt: torch.Tensor,
    hh: torch.Tensor,
    dmod: torch.Tensor,
    dmkv: torch.Tensor,
    nc: torch.Tensor,
    c2g: torch.Tensor,
    shared: bool,
    up: bool,
    cs_sc1: torch.Tensor,
    cs_bq: torch.Tensor,
    cs_so: torch.Tensor,
    cs_sc2: torch.Tensor,
    cs_st: torch.Tensor,
    cs_bs: torch.Tensor,
    dgamma_pair: torch.Tensor,
    dwb: torch.Tensor,
    weights: list[torch.Tensor],
    outs: list[torch.Tensor],
    out_dwu: torch.Tensor | None,
    device_index: int,
) -> None:
    """Compute all 10 (+ optional dwu) weight-gradient GEMMs and finalize all 27 (+ optional dwu) parameter gradients."""
    dev = dp.device
    M = dp.shape[0]
    sms = _sm_count(device_index)

    # 2-WG 128x128 CTA tiles (each writes 2 consecutive 64x128 subtiles; for dwd [128, 256], tn=0 writes subtiles 18,20 and tn=1 writes 19,21):
    #   (aptr, bptr, lda, ldb, n_tm128, n_tn128)
    gemm_specs: list[tuple[int, int, int, int, int, int]] = [
        (dp.data_ptr(), x1.data_ptr(), dp.stride(0), x1.stride(0), 2, 1),          # dwgq: subtiles 0..3
        (dp.data_ptr() + 256 * 2, xkv.data_ptr(), dp.stride(0), xkv.stride(0), 2, 1),  # dwkv: 4..7
        (du.data_ptr(), gated.data_ptr(), du.stride(0), gated.stride(0), 1, 1),    # dwo:  8..9
        (dab.data_ptr(), x2.data_ptr(), dab.stride(0), x2.stride(0), 4, 1),        # dwab: 10..17
        (dt.data_ptr(), hh.data_ptr(), dt.stride(0), hh.stride(0), 1, 2),          # dwd:  18..21
    ]
    if up:
        gemm_specs.append((dab.data_ptr() + 512 * 2, x2.data_ptr(), dab.stride(0), x2.stride(0), 2, 1))  # dwu: 22..25

    act_subtiles = 26 if up else 22

    if not shared:
        gemm_specs.extend(
            [
                (dmod.data_ptr(), nc.data_ptr(), dmod.stride(0), nc.stride(0), 2, 1),            # dc1
                (dmod.data_ptr() + 384 * 2, nc.data_ptr(), dmod.stride(0), nc.stride(0), 2, 1),  # dc2
                (dmkv.data_ptr(), nc.data_ptr(), dmkv.stride(0), nc.stride(0), 2, 1),            # dckv
                (dmod.data_ptr() + 256 * 2, c2g.data_ptr(), dmod.stride(0), c2g.stride(0), 1, 1),  # dwso
                (dmod.data_ptr() + 640 * 2, c2g.data_ptr(), dmod.stride(0), c2g.stride(0), 1, 1),  # dwst
            ]
        )

    args_bf = _WgradBf16Args()
    cta_idx = 0
    sub_base = 0
    for gid, (aptr, bptr, lda, ldb, ntm128, ntn128) in enumerate(gemm_specs):
        args_bf.gemms[gid] = _Bf16GemmDesc(aptr, bptr, lda, ldb)
        for tm in range(ntm128):
            for tn in range(ntn128):
                args_bf.tile_gemm[cta_idx] = gid
                args_bf.tile_tm128[cta_idx] = tm
                args_bf.tile_tn128[cta_idx] = tn
                # Subtile layout matches finalize_reduce90: (tm_64 * ntn128 + tn)
                args_bf.tile_sub0[cta_idx] = sub_base + (2 * tm) * ntn128 + tn
                args_bf.tile_sub1[cta_idx] = sub_base + (2 * tm + 1) * ntn128 + tn
                cta_idx += 1
        sub_base += 2 * ntm128 * ntn128

    total_cta_tiles = cta_idx
    total_subtiles = sub_base
    s_act = _choose_split_k(total_cta_tiles, M, 64, 2 * sms, cap=24)
    act_partials = torch.empty(s_act, total_subtiles, 64, 128, device=dev, dtype=torch.float32)

    args_bf.partials = act_partials.data_ptr()
    args_bf.M = M
    args_bf.total_subtiles = total_subtiles
    args_bf.split_k = s_act

    _kernel("wgrad_bf16_sm90", device_index)((total_cta_tiles, s_act, 1), (256, 1, 1), args_bf)

    if shared:
        N = nc.shape[0]
        s_cond = _choose_split_k(16, N, 16, 2 * sms, cap=16)
        cond_partials = torch.empty(s_cond, 16, 64, 128, device=dev, dtype=torch.float32)
        args_c = _WgradCondF32Args(
            dmod.data_ptr(),
            dmkv.data_ptr(),
            nc.data_ptr(),
            c2g.data_ptr(),
            cond_partials.data_ptr(),
            N,
            s_cond,
        )
        _kernel("wgrad_cond_f32_sm90", device_index)((16, s_cond, 1), (256, 1, 1), args_c)
        cond_stride_tiles = 16
        cond_tile_off = 0
    else:
        s_cond = s_act
        cond_partials = act_partials
        cond_stride_tiles = total_subtiles
        cond_tile_off = act_subtiles

    gamma_parts = torch.empty(3, 4, 128, device=dev, dtype=torch.float32)

    fin = _FinReduceArgs()
    fin.act_partials = act_partials.data_ptr()
    fin.cond_partials = cond_partials.data_ptr()
    fin.gamma_parts = gamma_parts.data_ptr()
    fin.S_act = s_act
    fin.act_stride_tiles = total_subtiles
    fin.S_cond = s_cond
    fin.cond_stride_tiles = cond_stride_tiles
    fin.cond_tile_off = cond_tile_off
    fin.has_up = int(up)
    fin.cs_sc1 = cs_sc1.data_ptr()
    fin.cs_bq = cs_bq.data_ptr()
    fin.cs_so = cs_so.data_ptr()
    fin.cs_sc2 = cs_sc2.data_ptr()
    fin.cs_st = cs_st.data_ptr()
    fin.cs_bs = cs_bs.data_ptr()
    fin.dgamma_pair = dgamma_pair.data_ptr()
    fin.dwb = dwb.data_ptr()

    wbf = 0
    for j, name in enumerate(_WNAMES):
        w = weights[_WIDX[name]]
        setattr(fin, name, w.data_ptr())
        wbf |= int(w.dtype == torch.bfloat16) << j
    fin.wbf = wbf

    bf = 0
    for i, t in enumerate(outs):
        fin.out[i] = t.data_ptr()
        bf |= int(t.dtype == torch.bfloat16) << i
    if up and out_dwu is not None:
        fin.out_dwu = out_dwu.data_ptr()
        bf |= int(out_dwu.dtype == torch.bfloat16) << 27
    fin.bf = bf

    n_fin_ctas = 43 if up else 39
    _kernel("finalize_reduce90", device_index)((n_fin_ctas, 1, 1), (256, 1, 1), fin)

    gf = _GammaFinArgs(
        gamma_parts.data_ptr(),
        outs[0].data_ptr(),
        outs[14].data_ptr(),
        outs[23].data_ptr(),
        ((bf >> 0) & 1) | (((bf >> 14) & 1) << 1) | (((bf >> 23) & 1) << 2),
    )
    _kernel("finalize_gamma90", device_index)((3, 1, 1), (128, 1, 1), gf)
