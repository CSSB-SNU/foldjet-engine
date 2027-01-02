"""Fused Hopper (sm_90a) multi-GEMM weight-gradient & vectorized split-K finalize kernels for AtomDiT training."""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

_DIR = Path(__file__).parent
_WG_SMEM = 3 * (2 * 64 * 64 * 2 + 2 * 64 * 64 * 2)  # 98,304 bytes (3 stages x 32 KB, 2 CTAs/SM)
_WG_FP8_SMEM = 3 * 24576 + 2 * 32768  # 139,264 bytes (3 raw cp.async + 2 FP16 compute stages, co-resides w/ cond)
_ATTN_FWD_SMEM = 64 * 132 * 4 + 2 * (64 + 160 + 160) * 32 * 2  # 82,944 bytes (2 CTAs/SM)
_ATTN_DQ_SMEM = 64 * 132 * 4 + 2 * ((64 * 2 + 160 * 2) * 32 * 2 + 2 * 64 * 4)  # 92,160 bytes (2 CTAs/SM)
_ATTN_DKV_SMEM = 4 * 16 * 132 * 4 + 2 * ((192 * 2 + 64 * 2) * 32 * 2 + 2 * 192 * 4)  # 102,400 bytes (2 CTAs/SM)
_TR_BWD_SMEM = 4 * 32768 + 4 * 16384 + 4 * 32 * 128 + 16  # 213,008 bytes
_POST_BWD_SMEM = 5 * 32768 + 8 * 32 * 128 + 16 + 3 * 8192 + 2 * 32 * 128  # 229,392 bytes
_PRE_BWD_SMEM_32G = 4 * 32768 + 8 * 32 * 128 + 16  # 163,856 bytes
_EDGE_FWD_SMEM = 32 * 132 * 4 + (32 + 128 + 128) * 32 * 2  # 35,328 bytes
_EDGE_BWD_SMEM = 32 * 132 * 4 + 32 * 128 * 4 + (32 * 2 + 128 * 2) * 32 * 2 + 2 * 32 * 136 * 2  # 71,168 bytes
_POST_FWD_SMEM_32 = 3 * (32768 + 16384) + 2 * 5 * 32 * 128 + 16 * 3  # 188,464 bytes
_POST_FWD_SMEM_40 = 3 * (32768 + 16384) + 2 * 5 * 40 * 128 + 16 * 3  # 198,704 bytes
_PRE_FWD_SMEM_64P = 4 * 32768 + 8 * 64 * 128 + 16  # 196,624 bytes
_SM90_ATOM_DIR = _DIR.parent.parent.parent / "augmented_attention" / "cuda" / "sm90_atom"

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


class _Fp8GemmDesc(ctypes.Structure):
    _fields_ = [
        ("A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("lda", ctypes.c_int),
        ("ldb", ctypes.c_int),
        ("a_fp8", ctypes.c_uint8),
        ("b_fp8", ctypes.c_uint8),
        ("a_use_dysc", ctypes.c_uint8),
        ("b_use_dysc", ctypes.c_uint8),
        ("a_inv_sc", ctypes.c_float),
        ("b_inv_sc", ctypes.c_float),
    ]


class _WgradFp8Args(ctypes.Structure):
    _fields_ = [
        ("gemms", _Fp8GemmDesc * 11),
        ("partials", ctypes.c_void_p),
        ("dy_sc", ctypes.c_void_p),
        ("tile_gemm", ctypes.c_uint8 * 24),
        ("tile_tm128", ctypes.c_uint8 * 24),
        ("tile_tn128", ctypes.c_uint8 * 24),
        ("tile_sub0", ctypes.c_uint8 * 24),
        ("tile_sub1", ctypes.c_uint8 * 24),
        ("M", ctypes.c_int),
        ("total_subtiles", ctypes.c_int),
        ("split_k", ctypes.c_int),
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


class _DkvArgs(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("dout", ctypes.c_void_p),
        ("bias", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("dd", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("partial", ctypes.c_void_p),
        ("ldd", ctypes.c_int),
        ("N", ctypes.c_int),
        ("A", ctypes.c_int),
        ("spc", ctypes.c_int),
    ]


class _CondBwdShArgs(ctypes.Structure):
    _fields_ = [
        ("dmodp", ctypes.c_void_p),
        ("dmkvp", ctypes.c_void_p),
        ("c", ctypes.c_void_p),
        ("w", ctypes.c_void_p * 8),
        ("g", ctypes.c_void_p * 3),
        ("ds_out", ctypes.c_void_p),
        ("dk_out", ctypes.c_void_p),
        ("n_out", ctypes.c_void_p),
        ("dcond_exp", ctypes.c_void_p),
        ("N", ctypes.c_int),
        ("n0", ctypes.c_int),
        ("P", ctypes.c_int),
        ("A", ctypes.c_int),
        ("eps", ctypes.c_float),
        ("inv_a", ctypes.c_float),
        ("wbf_mask", ctypes.c_uint32),
        ("ident", ctypes.c_int),
        ("dc_acc", ctypes.c_void_p),
        ("acc_mode", ctypes.c_int),
    ]


@functools.lru_cache(maxsize=None)
def _cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = ("-std=c++17", "-O3", "-arch=sm_90a", "-cubin", "-lineinfo", f"-I{_DIR}")
    return str(_nvcc.cubin("atom90_train/wgrad_sm90_v14", flags, source=_DIR / "wgrad_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _attn_cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = ("-std=c++17", "-O3", "-arch=sm_90a", "-cubin", "-lineinfo", f"-I{_DIR}")
    return str(_nvcc.cubin("atom90_train/attn_sm90_v4", flags, source=_DIR / "attn_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _cond_cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = ("-std=c++17", "-O3", "-arch=sm_90a", "-cubin", "-lineinfo", f"-I{_DIR}")
    return str(_nvcc.cubin("atom90_train/cond_bwd_sm90_v3", flags, source=_DIR / "cond_bwd_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _row_bwd_cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = (
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "-cubin",
        "-lineinfo",
        "-DNWARP=4",
        "-DMINB=1",
        f"-I{_DIR}",
        f"-I{_SM90_ATOM_DIR}",
    )
    return str(_nvcc.cubin("atom90_train/row_bwd_sm90_v11", flags, source=_DIR / "row_bwd_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _edge_cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = ("-std=c++17", "-O3", "-arch=sm_90a", "-cubin", "-lineinfo", f"-I{_DIR}")
    return str(_nvcc.cubin("atom90_train/edge_sm90_v2", flags, source=_DIR / "edge_sm90.cu"))


def launch_wgrad_subset_fp8(
    act_partials: torch.Tensor,
    M: int,
    s_act: int,
    act_subtiles: int,
    subset_specs: list[tuple[int, int, int, int, int, int, int, int, int, int, int, float, float]],
    device_index: int,
) -> None:
    args_f8 = _WgradFp8Args()
    cta_idx = 0
    for gid, (aptr, bptr, lda, ldb, ntm128, ntn128, sub_base, af8, bf8, ady, bdy, ainv, binv) in enumerate(subset_specs):
        args_f8.gemms[gid] = _Fp8GemmDesc(aptr, bptr, lda, ldb, af8, bf8, ady, bdy, ainv, binv)
        for tm in range(ntm128):
            for tn in range(ntn128):
                args_f8.tile_gemm[cta_idx] = gid
                args_f8.tile_tm128[cta_idx] = tm
                args_f8.tile_tn128[cta_idx] = tn
                args_f8.tile_sub0[cta_idx] = sub_base + (2 * tm) * ntn128 + tn
                args_f8.tile_sub1[cta_idx] = sub_base + (2 * tm + 1) * ntn128 + tn
                cta_idx += 1
    args_f8.partials = act_partials.data_ptr()
    args_f8.dy_sc = 0
    args_f8.M = M
    args_f8.total_subtiles = act_subtiles
    args_f8.split_k = s_act
    _kernel("wgrad_fp8_sm90", device_index)((cta_idx, s_act, 1), (256, 1, 1), args_f8)


@functools.lru_cache(maxsize=None)
def _pre_fwd_cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = (
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "-cubin",
        "-lineinfo",
        "-DNWARP=4",
        "-DMINB=1",
        f"-I{_DIR}",
        f"-I{_SM90_ATOM_DIR}",
    )
    return str(_nvcc.cubin("atom90_train/pre_fwd_sm90_v5", flags, source=_DIR / "pre_fwd_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _pre_fwd_kernel(device_index: int, fp8_io: bool = False):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    kname = "pre90t_v2_64p_f8io" if fp8_io else "pre90t_v2_64p"
    with torch.cuda.device(device_index):
        return driver.Kernel(_pre_fwd_cubin(), kname, _PRE_FWD_SMEM_64P, pdl=True)


def pre_fwd_bf16(
    x: torch.Tensor,
    mod: torch.Tensor,
    mkv: torch.Tensor,
    p: dict,
    *,
    save: bool,
    eps: float,
    nmod: int,
    parallel_kv: int = 0,
    fp8_io: bool = False,
):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    M = x.shape[0]
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    q = torch.empty(M, 128, device=dev, dtype=x.dtype)
    sg = torch.empty(M, 128, device=dev, dtype=x.dtype)
    k = torch.empty(M, 128, device=dev, dtype=x.dtype)
    v = torch.empty(M, 128, device=dev, dtype=x.dtype)
    s_dt = torch.uint8 if fp8_io else x.dtype
    x1 = torch.empty(M, 128, device=dev, dtype=s_dt) if save else None
    xkv = torch.empty(M, 128, device=dev, dtype=s_dt) if (save and int(parallel_kv) != 2) else None
    tm = p.get("_pre_t")
    if tm is None:
        tm = p["_pre_t"] = driver.TensorMap(p["pre"], [128, 128, 4], [256, 256 * 128], [64, 128, 1])
    ntile = (M + 63) // 64
    _pre_fwd_kernel(dev_idx, fp8_io)(
        (min(ntile, sms), 1, 1),
        (512, 1, 1),
        tm,
        x,
        mod,
        mkv,
        p["bq"],
        p["bs"],
        q,
        sg,
        k,
        v,
        x1,
        xkv,
        int(M),
        int(nmod or M),
        float(eps),
        int(save),
        int(parallel_kv),
        int(not p.pop("_fresh", False)),
    )
    if save:
        return q, sg, k, v, x1, x1 if int(parallel_kv) == 2 else xkv
    return q, sg, k, v


@functools.lru_cache(maxsize=None)
def _post_fwd_cubin() -> str:
    from foldjet_engine.kernels import _nvcc

    flags = (
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "-cubin",
        "-lineinfo",
        "-DNWARP=4",
        "-DMINB=1",
        f"-I{_DIR}",
        f"-I{_SM90_ATOM_DIR}",
    )
    return str(_nvcc.cubin("atom90_train/post_fwd_sm90_v6", flags, source=_DIR / "post_fwd_sm90.cu"))


@functools.lru_cache(maxsize=None)
def _post_fwd_kernel(na: int, device_index: int, fp8_io: bool = False):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    smem = _POST_FWD_SMEM_32 if na == 32 else _POST_FWD_SMEM_40
    kname = f"post90t_v2_{na}_f8io" if fp8_io else f"post90t_v2_{na}"
    with torch.cuda.device(device_index):
        return driver.Kernel(_post_fwd_cubin(), kname, smem, pdl=True)


def post_fwd_bf16(
    a: torch.Tensor,
    o: torch.Tensor,
    sg: torch.Tensor,
    mod: torch.Tensor,
    p: dict,
    *,
    save: bool,
    eps: float,
    nmod: int,
    fp8_io: bool = False,
):
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90

    M = a.shape[0]
    dev = a.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    na = 40 if M > sms * 64 else 32
    out = torch.empty(M, 128, device=dev, dtype=a.dtype)
    x2_dt = torch.uint8 if fp8_io else a.dtype
    u, a2, x2, t = (
        (
            torch.empty(M, 128, device=dev, dtype=a.dtype),
            torch.empty(M, 128, device=dev, dtype=a.dtype),
            torch.empty(M, 128, device=dev, dtype=x2_dt),
            torch.empty(M, 128, device=dev, dtype=a.dtype),
        )
        if save
        else (None, None, None, None)
    )
    mo, mab, _, md = k90._post_t_maps(p, False)
    tiles = (M + 2 * na - 1) // (2 * na)
    _post_fwd_kernel(na, dev_idx, fp8_io)(
        (min(tiles, sms), 1, 1),
        (384, 1, 1),
        mo,
        mab,
        md,
        a,
        o,
        sg,
        mod,
        out,
        u,
        a2,
        x2,
        t,
        int(M),
        int(nmod or M),
        float(eps),
        int(save),
    )
    return (out, u, a2, x2, t) if save else out


@functools.lru_cache(maxsize=None)
def _edge_kernel(name: str, device_index: int):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    smem = {
        "swa_edge_fwd_sm90": _EDGE_FWD_SMEM,
        "swa_edge_bwd_compute_sm90": _EDGE_BWD_SMEM,
        "swa_edge_bwd_apply_sm90": 0,
    }[name]
    with torch.cuda.device(device_index):
        return driver.Kernel(_edge_cubin(), name, smem, pdl=True)


def edge_attn_fwd_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    keys: torch.Tensor,
    widx: torch.Tensor,
    ebias: torch.Tensor,
    o: torch.Tensor,
) -> None:
    A, N, _ = q.shape
    dev = q.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sp = min(A, 16)
    spc = (A + sp - 1) // sp
    sp = (A + spc - 1) // spc
    _edge_kernel("swa_edge_fwd_sm90", dev_idx)(
        (5, 4, sp), (64, 1, 1), q, k, v, keys, widx, ebias, o, int(N), int(A), int(spc)
    )


def edge_bwd_compute_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    dd: torch.Tensor,
    keys: torch.Tensor,
    widx: torch.Tensor,
    ebias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    A, N, _ = q.shape
    dev = q.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sp = min(A, 12)
    spc = (A + sp - 1) // sp
    sp = (A + spc - 1) // spc
    dqe = torch.empty(A, 5, 32, 128, device=dev, dtype=torch.bfloat16)
    dke = torch.empty(A, 5, 128, 128, device=dev, dtype=torch.bfloat16)
    dve = torch.empty(A, 5, 128, 128, device=dev, dtype=torch.bfloat16)
    dbp = torch.empty(sp, 5, 4, 32, 128, device=dev, dtype=torch.float32)
    _edge_kernel("swa_edge_bwd_compute_sm90", dev_idx)(
        (5, 4, sp), (128, 1, 1), q, k, v, do, dd, keys, widx, ebias, dqe, dke, dve, dbp, int(N), int(A), int(spc)
    )
    return dqe, dke, dve, dbp


def edge_bwd_apply_bf16(
    dkv: torch.Tensor,
    keys: torch.Tensor,
    widx: torch.Tensor,
    dqe: torch.Tensor,
    dke: torch.Tensor,
    dve: torch.Tensor,
    a: int,
    n: int,
) -> None:
    dev = dkv.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    _edge_kernel("swa_edge_bwd_apply_sm90", dev_idx)(
        (a * 8, 1, 1), (128, 1, 1), dkv, int(dkv.stride(0)), keys, widx, dqe, dke, dve, int(n)
    )


def reduce_f32_dim0(partial: torch.Tensor) -> torch.Tensor:
    """Fast vectorized float4 dim-0 reduction [sp, ...] -> [...] fp32 (replaces 14 us PyTorch sum(0))."""
    sp = partial.shape[0]
    if sp == 1:
        return partial[0]
    out = torch.empty(partial.shape[1:], device=partial.device, dtype=torch.float32)
    total_f4 = out.numel() // 4
    dev_idx = partial.device.index if partial.device.index is not None else torch.cuda.current_device()
    red_ctas = min((total_f4 + 255) // 256, 4 * _sm_count(dev_idx))
    _attn_kernel("swa_dbias_reduce_sm90", dev_idx)(
        (red_ctas, 1, 1), (256, 1, 1), partial, out, int(sp), int(total_f4), 0, 0
    )
    return out


@functools.lru_cache(maxsize=None)
def _row_bwd_kernel(name: str, device_index: int):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    smem = (
        0
        if name == "colpart_sum_sm90"
        else (
            _TR_BWD_SMEM
            if name.startswith("tr_bwd90t_v2")
            else (_PRE_BWD_SMEM_32G if name.startswith("pre_bwd90t_v2_32g") else _POST_BWD_SMEM)
        )
    )
    with torch.cuda.device(device_index):
        return driver.Kernel(_row_bwd_cubin(), name, smem, pdl=True)


def pre_bwd_bf16(
    dp: torch.Tensor,
    x1: torch.Tensor,
    x: torch.Tensor,
    mod: torch.Tensor,
    mkv: torch.Tensor,
    da2: torch.Tensor,
    pb: dict,
    p: dict,
    dmod: torch.Tensor,
    *,
    eps: float,
    nmod: int,
    shared: tuple[int, int, int],
    parallel_kv: int = 0,
):
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90

    M = x.shape[0]
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    _, natoms, _ = shared
    dx = torch.empty(M, 128, device=dev, dtype=x.dtype)
    dmkv = (torch.zeros if int(parallel_kv) == 2 else torch.empty)(M // (4 * natoms), natoms, 256, device=dev, dtype=x.dtype)
    ntile = (M + 31) // 32
    ctas = min(ntile // 2, sms)
    colpart = torch.empty(ctas, 384, device=dev, dtype=torch.float32)
    kname = "pre_bwd90t_v2_32g_f8io" if x1.dtype == torch.uint8 else "pre_bwd90t_v2_32g"
    _row_bwd_kernel(kname, dev_idx)(
        (ctas, 1, 1),
        (512, 1, 1),
        k90._bwd_t_map(pb, "wbt"),
        dp,
        x1,
        x,
        mod,
        mkv,
        da2,
        p["bs"],
        dmod,
        dmkv,
        dx,
        colpart,
        int(M),
        int(nmod or M),
        float(eps),
        int(natoms),
        int(parallel_kv),
    )
    cs = torch.empty(384, device=dev, dtype=torch.float32)
    _row_bwd_kernel("colpart_sum_sm90", dev_idx)((12, 1, 1), (256, 1, 1), colpart, cs, int(ctas), 384)
    return dx, dmkv, cs[:128], cs[128:256], cs[256:]


def tr_bwd_bf16(
    dy: torch.Tensor,
    t: torch.Tensor,
    mod: torch.Tensor,
    x2: torch.Tensor,
    p: dict,
    pb: dict,
    *,
    nmod: int,
    shared: tuple[int, int, int] | None,
    dy_sc: torch.Tensor | None = None,
):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    M = dy.shape[0]
    dev = dy.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    fp8_io = x2.dtype == torch.uint8
    o_dt = torch.uint8 if fp8_io else dy.dtype
    dt = torch.empty(M, 128, device=dev, dtype=o_dt)
    hh = torch.empty(M, 256, device=dev, dtype=o_dt)
    dab = torch.empty(M, 512, device=dev, dtype=o_dt)
    _, natoms, _ = shared or (0, 0, 1)
    dmod = (
        torch.empty(M // (4 * natoms), natoms, 768, device=dev, dtype=dy.dtype)
        if shared
        else torch.empty(M, 768, device=dev, dtype=dy.dtype)
    )
    maps = p.setdefault("_tr_t", {})
    if "tr" not in maps:
        tm = driver.TensorMap
        maps["tr"] = (
            tm(p["wab"], [128, 128, 4], [256, 256 * 128], [64, 128, 1]),
            tm(pb["wdt"], [128, 64, 4], [256, 256 * 64], [64, 64, 1]),
        )
    ntile = (M + 31) // 32
    ctas = min(ntile // 2 if shared else ntile, sms)
    colpart = torch.empty(ctas, 128, device=dev, dtype=torch.float32)
    if fp8_io:
        kname = "tr_bwd90t_v2_32g_f8io" if shared else "tr_bwd90t_v2_32_f8io"
        _row_bwd_kernel(kname, dev_idx)(
            (ctas, 1, 1), (512, 1, 1), *maps["tr"], dy, t, mod, x2, dt, dmod, hh, dab, colpart, dy_sc, int(M), int(nmod or M), int(natoms)
        )
    else:
        kname = "tr_bwd90t_v2_32g" if shared else "tr_bwd90t_v2_32"
        _row_bwd_kernel(kname, dev_idx)(
            (ctas, 1, 1), (512, 1, 1), *maps["tr"], dy, t, mod, x2, dt, dmod, hh, dab, colpart, int(M), int(nmod or M), int(natoms)
        )
    cs_st = torch.empty(128, device=dev, dtype=torch.float32)
    _row_bwd_kernel("colpart_sum_sm90", dev_idx)((4, 1, 1), (256, 1, 1), colpart, cs_st, int(ctas), 128)
    return dt, hh, dab, dmod, cs_st


def post_bwd_bf16(
    dab: torch.Tensor,
    dy: torch.Tensor,
    a2: torch.Tensor,
    mod: torch.Tensor,
    u: torch.Tensor,
    sg: torch.Tensor,
    o: torch.Tensor,
    pb: dict,
    dmod: torch.Tensor,
    dp: torch.Tensor,
    n: int,
    *,
    eps: float,
    nmod: int,
    shared: tuple[int, int, int],
    dy_sc: torch.Tensor | None = None,
):
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90

    M = dy.shape[0]
    dev = dy.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    fp8_io = dab.dtype == torch.uint8
    o_dt = torch.uint8 if fp8_io else dy.dtype
    da2 = torch.empty(M, 128, device=dev, dtype=dy.dtype)
    du = torch.empty(M, 128, device=dev, dtype=o_dt)
    gated = torch.empty(M, 128, device=dev, dtype=o_dt)
    do = torch.empty(M, 128, device=dev, dtype=dy.dtype)
    dd = torch.empty(M // n, 4, n, device=dev, dtype=torch.float32)
    _, natoms, _ = shared
    ntile = (M + 31) // 32
    ctas = min(ntile // 2, sms)
    colpart = torch.empty(ctas, 256, device=dev, dtype=torch.float32)
    if fp8_io:
        _row_bwd_kernel("post_bwd90t_v2_32g_f8io", dev_idx)(
            (ctas, 1, 1), (512, 1, 1), k90._bwd_t_map(pb, "wabt"), k90._bwd_t_map(pb, "wot"),
            dab, dy, a2, mod, u, sg, o, da2, du, gated, do, dp, dmod, dd, colpart, dy_sc,
            int(M), int(nmod or M), int(n), float(eps), int(natoms),
        )
    else:
        _row_bwd_kernel("post_bwd90t_v2_32g", dev_idx)(
            (ctas, 1, 1), (512, 1, 1), k90._bwd_t_map(pb, "wabt"), k90._bwd_t_map(pb, "wot"),
            dab, dy, a2, mod, u, sg, o, da2, du, gated, do, dp, dmod, dd, colpart,
            int(M), int(nmod or M), int(n), float(eps), int(natoms),
        )
    cs = torch.empty(256, device=dev, dtype=torch.float32)
    _row_bwd_kernel("colpart_sum_sm90", dev_idx)((8, 1, 1), (256, 1, 1), colpart, cs, int(ctas), 256)
    return da2, du, gated, do, dd, cs[:128], cs[128:]


@functools.lru_cache(maxsize=None)
def _kernel(name: str, device_index: int):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    smem = _WG_SMEM if name == "wgrad_bf16_sm90" else (_WG_FP8_SMEM if name == "wgrad_fp8_sm90" else 0)
    with torch.cuda.device(device_index):
        return driver.Kernel(_cubin(), name, smem, pdl=True)


@functools.lru_cache(maxsize=None)
def _attn_kernel(name: str, device_index: int):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    smem = {
        "swa_attn_fwd_sm90": _ATTN_FWD_SMEM,
        "swa_attn_dq_sm90": _ATTN_DQ_SMEM,
        "swa_attn_dkv_sm90": _ATTN_DKV_SMEM,
        "swa_dbias_reduce_sm90": 0,
    }[name]
    with torch.cuda.device(device_index):
        return driver.Kernel(_attn_cubin(), name, smem, pdl=True)


@functools.lru_cache(maxsize=None)
def _cond_kernel(device_index: int, name: str = "cond_bwd_sh90_v2"):
    from foldjet_engine.kernels.augmented_attention.cuda.sm100 import driver

    with torch.cuda.device(device_index):
        return driver.Kernel(_cond_cubin(), name, 0, pdl=True)


_COND_W_IDXS = (1, 3, 15, 17, 24, 26, 12, 21)  # sc1_w, bi1_w, sc2_w, bi2_w, kv_sc_w, kv_bi_w, so_w, st_w
_COND_G_IDXS = (0, 14, 23)  # g1, g2, gkv


def cond_bwd_shared_bf16(
    dmodp: torch.Tensor,
    dmkvp: torch.Tensor,
    c2: torch.Tensor,
    weights: list[torch.Tensor],
    *,
    a: int,
    n0: int,
    eps: float = 1e-5,
    ident: bool = False,
    dc_acc: torch.Tensor | None = None,
    acc_mode: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared conditioning backward + fused vectorized dcond[A, 1, n0, 128] bf16 expand (or fp32 dc_acc accumulation)."""
    P, N = dmodp.shape[0], dmodp.shape[1]
    dev = c2.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ds = torch.empty(N, 768, device=dev, dtype=torch.float32)
    dk = torch.empty(N, 256, device=dev, dtype=torch.float32)
    nrm = torch.empty(N, 128, device=dev, dtype=torch.float32)
    dcond_exp = torch.empty(a, 1, n0, 128, device=dev, dtype=torch.bfloat16) if acc_mode in (0, 3) else None

    args = _CondBwdShArgs()
    args.dmodp = dmodp.data_ptr()
    args.dmkvp = dmkvp.data_ptr()
    args.c = c2.data_ptr()
    wbf = 0
    for i, idx in enumerate(_COND_W_IDXS):
        w = weights[idx]
        args.w[i] = w.data_ptr()
        wbf |= int(w.dtype == torch.bfloat16) << i
    for i, idx in enumerate(_COND_G_IDXS):
        g = weights[idx]
        args.g[i] = g.data_ptr()
        wbf |= int(g.dtype == torch.bfloat16) << (8 + i)
    args.ds_out = ds.data_ptr()
    args.dk_out = dk.data_ptr()
    args.n_out = nrm.data_ptr()
    args.dcond_exp = dcond_exp.data_ptr() if dcond_exp is not None else 0
    args.N = int(N)
    args.n0 = int(n0)
    args.P = int(P)
    args.A = int(a)
    args.eps = float(eps)
    args.inv_a = float(1.0 / a)
    args.wbf_mask = wbf
    args.ident = int(ident)
    args.dc_acc = dc_acc.data_ptr() if dc_acc is not None else 0
    args.acc_mode = int(acc_mode)

    _cond_kernel(dev_idx)((N // 16, 1, 1), (256, 1, 1), args)
    return dcond_exp, nrm, ds, dk


def pair_bias_bwd_bf16(
    z: torch.Tensor,
    gamma: torch.Tensor,
    wb: torch.Tensor,
    dbias: torch.Tensor,
    dz_out: torch.Tensor,
    *,
    accum: bool = False,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair bias backward for bf16 trunked pair with optional in-place accumulation into ``dz_out``."""
    dev = z.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    rows = z.numel() // 16
    nb = min(2 * _sm_count(dev_idx), (rows + 255) // 256)
    part = torch.empty(nb, 64, device=dev, dtype=torch.float32)
    dgamma = torch.empty(16, device=dev, dtype=torch.float32)
    dwb = torch.empty(4, 16, device=dev, dtype=torch.float32)
    wbf = wb.float().contiguous()
    gf = gamma.float().contiguous()
    _cond_kernel(dev_idx, "pair_bias_bwd_acc_sm90")(
        (nb, 1, 1),
        (256, 1, 1),
        z,
        wbf,
        gf,
        dbias.contiguous(),
        dz_out,
        part,
        int(rows),
        float(eps),
        int(accum),
    )
    _cond_kernel(dev_idx, "pair_bias_fin_sm90")((1, 1, 1), (64, 1, 1), part, int(nb), wbf, gf, dgamma, dwb)
    return dgamma, dwb


def _choose_attn_spc(A: int, base_ctas: int, target_ctas: int, min_spc: int = 2) -> int:
    if A <= min_spc:
        return A
    # Pick sp so grid = base_ctas * sp is close to target_ctas (e.g. 6*132 = 792 -> 3 full waves of 264)
    # without overshooting into a partial 4th wave or creating uneven sample splits.
    max_sp = max(1, A // min_spc)
    sp = max(1, min(max_sp, target_ctas // max(base_ctas, 1)))
    if sp < max_sp and base_ctas * (sp + 1) <= target_ctas + base_ctas // 4:
        sp += 1
    return (A + sp - 1) // sp


def attn_fwd_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias2: torch.Tensor,
    *,
    groups: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    A, N, _ = q.shape
    dev = q.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    out = torch.empty_like(q)
    lse = torch.empty(A, 4, N, device=dev, dtype=torch.float32)
    Ag = A // groups
    base_ctas = (N // 64) * 4 * groups
    spc = _choose_attn_spc(Ag, base_ctas, 6 * sms, min_spc=4)
    sp = (Ag + spc - 1) // spc
    grid = (N // 64, 4, groups * sp)
    _attn_kernel("swa_attn_fwd_sm90", dev_idx)(
        grid, (256, 1, 1), q, k, v, bias2, out, lse, int(N), int(A), int(spc), int(groups)
    )
    return out, lse


def attn_bwd_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    bias2: torch.Tensor,
    lse: torch.Tensor,
    dd: torch.Tensor,
    dkvq_out: torch.Tensor,
) -> torch.Tensor:
    A, N, _ = q.shape
    dev = q.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev_idx)
    ldd = dkvq_out.stride(0)
    nwin = N // 32
    base_ctas = (N // 64) * 4

    # dQ: 2-WG shared bias, 2 CTAs/SM -> wave-balanced (768 CTAs = 2.91 waves at N=3072)
    spc_q = _choose_attn_spc(A, base_ctas, 6 * sms, min_spc=4)
    sp_q = (A + spc_q - 1) // spc_q
    _attn_kernel("swa_attn_dq_sm90", dev_idx)(
        (N // 64, 4, sp_q), (256, 1, 1), q, k, v, do, bias2, lse, dd, dkvq_out, int(ldd), int(N), int(A), int(spc_q)
    )

    # dKV + dbias: 2-WG Split-Q double-buffered, 0B stack/spill, 2 CTAs/SM = 25% Occ -> wave-balanced (768 CTAs at N=3072!)
    spc_kv = _choose_attn_spc(A, base_ctas, 6 * sms, min_spc=4)
    sp_kv = (A + spc_kv - 1) // spc_kv
    dkv_args = _DkvArgs(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        do.data_ptr(),
        bias2.data_ptr(),
        lse.data_ptr(),
        dd.data_ptr(),
        dkvq_out.data_ptr(),
        0,
        int(ldd),
        int(N),
        int(A),
        int(spc_kv),
    )
    if sp_kv == 1:
        dbias = torch.zeros(4, nwin, 32, 128, device=dev, dtype=torch.float32)
        dkv_args.partial = dbias.data_ptr()
        _attn_kernel("swa_attn_dkv_sm90", dev_idx)((N // 64, 4, 1), (256, 1, 1), dkv_args)
        return dbias
    partial = torch.empty(sp_kv, 4, nwin, 32, 128, device=dev, dtype=torch.float32)
    dkv_args.partial = partial.data_ptr()
    _attn_kernel("swa_attn_dkv_sm90", dev_idx)((N // 64, 4, sp_kv), (256, 1, 1), dkv_args)
    dbias = torch.empty(4, nwin, 32, 128, device=dev, dtype=torch.float32)
    total_f4 = (4 * nwin * 32 * 128) // 4
    red_ctas = min((total_f4 + 255) // 256, 4 * sms)
    _attn_kernel("swa_dbias_reduce_sm90", dev_idx)(
        (red_ctas, 1, 1), (256, 1, 1), partial, dbias, int(sp_kv), int(total_f4), int(nwin), int(N)
    )
    return dbias


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _choose_split_k(cta_tiles: int, M: int, k_unit: int, target_ctas: int, cap: int = 24) -> int:
    max_sk = max(1, (M + k_unit - 1) // k_unit)
    sk = max(1, (target_ctas + cta_tiles - 1) // cta_tiles)
    return min(sk, max_sk, cap)


_WGRAD_STREAMS: dict[int, torch.cuda.Stream] = {}


def wgrad_side_stream(device_index: int) -> torch.cuda.Stream:
    s = _WGRAD_STREAMS.get(device_index)
    if s is None:
        with torch.cuda.device(device_index):
            s = torch.cuda.Stream(device=device_index)
        _WGRAD_STREAMS[device_index] = s
    return s


def alloc_wgrad_act_partials(
    M: int, up: bool, device: torch.device, device_index: int, target_waves: int = 1
) -> tuple[torch.Tensor, int, int]:
    sms = _sm_count(device_index)
    total_cta_tiles = 13 if up else 11
    act_subtiles = 26 if up else 22
    s_act = _choose_split_k(total_cta_tiles, M, 64, target_waves * sms, cap=24)
    act_partials = torch.empty(s_act, act_subtiles, 64, 128, device=device, dtype=torch.float32)
    return act_partials, s_act, act_subtiles


def launch_wgrad_subset_bf16(
    act_partials: torch.Tensor,
    M: int,
    s_act: int,
    act_subtiles: int,
    subset_specs: list[tuple[int, int, int, int, int, int, int]],
    device_index: int,
) -> None:
    args_bf = _WgradBf16Args()
    cta_idx = 0
    for gid, (aptr, bptr, lda, ldb, ntm128, ntn128, sub_base) in enumerate(subset_specs):
        args_bf.gemms[gid] = _Bf16GemmDesc(aptr, bptr, lda, ldb)
        for tm in range(ntm128):
            for tn in range(ntn128):
                args_bf.tile_gemm[cta_idx] = gid
                args_bf.tile_tm128[cta_idx] = tm
                args_bf.tile_tn128[cta_idx] = tn
                args_bf.tile_sub0[cta_idx] = sub_base + (2 * tm) * ntn128 + tn
                args_bf.tile_sub1[cta_idx] = sub_base + (2 * tm + 1) * ntn128 + tn
                cta_idx += 1
    args_bf.partials = act_partials.data_ptr()
    args_bf.M = M
    args_bf.total_subtiles = act_subtiles
    args_bf.split_k = s_act
    _kernel("wgrad_bf16_sm90", device_index)((cta_idx, s_act, 1), (256, 1, 1), args_bf)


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
    precomputed_act: tuple[torch.Tensor, int, int, torch.cuda.Event] | None = None,
    defer_finalize_on_ws: bool = False,
) -> None:
    """Compute all 10 (+ optional dwu) weight-gradient GEMMs and finalize all 27 (+ optional dwu) parameter gradients."""
    dev = dp.device
    M = dp.shape[0]
    sms = _sm_count(device_index)

    act_subtiles = 26 if up else 22
    if precomputed_act is not None:
        act_partials, s_act, total_subtiles, ev_wgrad_done = precomputed_act
    else:
        ev_wgrad_done = None
        gemm_specs: list[tuple[int, int, int, int, int, int]] = [
            (dp.data_ptr(), x1.data_ptr(), dp.stride(0), x1.stride(0), 2, 1),          # dwgq: subtiles 0..3
            (dp.data_ptr() + 256 * 2, xkv.data_ptr(), dp.stride(0), xkv.stride(0), 2, 1),  # dwkv: 4..7
            (du.data_ptr(), gated.data_ptr(), du.stride(0), gated.stride(0), 1, 1),    # dwo:  8..9
            (dab.data_ptr(), x2.data_ptr(), dab.stride(0), x2.stride(0), 4, 1),        # dwab: 10..17
            (dt.data_ptr(), hh.data_ptr(), dt.stride(0), hh.stride(0), 1, 2),          # dwd:  18..21
        ]
        if up:
            gemm_specs.append((dab.data_ptr() + 512 * 2, x2.data_ptr(), dab.stride(0), x2.stride(0), 2, 1))  # dwu: 22..25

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
        s_cond = _choose_split_k(16, N, 16, 4 * sms, cap=32)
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
        _kernel("wgrad_cond_f32_sm90", device_index)((16, s_cond, 1), (128, 1, 1), args_c)
        cond_stride_tiles = 16
        cond_tile_off = 0
    else:
        s_cond = s_act
        cond_partials = act_partials
        cond_stride_tiles = total_subtiles
        cond_tile_off = act_subtiles

    if ev_wgrad_done is not None and not defer_finalize_on_ws:
        torch.cuda.current_stream(dev).wait_event(ev_wgrad_done)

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
    gf = _GammaFinArgs(
        gamma_parts.data_ptr(),
        outs[0].data_ptr(),
        outs[14].data_ptr(),
        outs[23].data_ptr(),
        ((bf >> 0) & 1) | (((bf >> 14) & 1) << 1) | (((bf >> 23) & 1) << 2),
    )
    if defer_finalize_on_ws and ev_wgrad_done is not None:
        ws = wgrad_side_stream(device_index)
        ev_cond = torch.cuda.Event()
        ev_cond.record(torch.cuda.current_stream(dev))
        ws.wait_event(ev_cond)
        for _t in (
            act_partials,
            cond_partials,
            gamma_parts,
            cs_sc1,
            cs_bq,
            cs_so,
            cs_sc2,
            cs_st,
            cs_bs,
            dgamma_pair,
            dwb,
            *outs,
        ):
            _t.record_stream(ws)
        if out_dwu is not None:
            out_dwu.record_stream(ws)
        with torch.cuda.stream(ws):
            _kernel("finalize_reduce90", device_index)((n_fin_ctas, 1, 1), (256, 1, 1), fin)
            _kernel("finalize_gamma90", device_index)((3, 1, 1), (128, 1, 1), gf)
    else:
        _kernel("finalize_reduce90", device_index)((n_fin_ctas, 1, 1), (256, 1, 1), fin)
        _kernel("finalize_gamma90", device_index)((3, 1, 1), (128, 1, 1), gf)
