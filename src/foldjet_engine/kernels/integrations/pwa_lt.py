"""The MSAPairWeightedAveraging key contraction o[H, N, S C] = w[H, N, N] . v[H, N, S C] (bf16, fp32 accumulation, head-major) on H100 through a
measured cuBLASLt configuration of algorithm 66 (no split-K: the same fp32 accumulation order per output, bitwise equal to the default ``torch.bmm``
pick, checked on every entry). cuBLAS's default heuristic is 10-30 % slower than another configuration of the same kernel family at most
N >= 512; which one wins changes from length to length (the N = 832 default picks a 320-row tile), so the table lists the lengths measured.
Key: (N, S C) -> (tile id, cta swizzling, custom option, stages id, cluster shape id) as cublasLtMatmulAlgoConfigGetAttribute names them. The
algorithms keep a 4-byte tile counter in the workspace: each call hands them a fresh zeroed 256-byte buffer (a memset node, as the default pick's).
Anything not listed, or a configuration the library no longer offers: ``torch.bmm``."""
# history: docs/version_history/kernels.integrations.pwa_lt.md

from __future__ import annotations

import ctypes

import torch

_CUDA_R_16BF = 14
_COMPUTE_32F = 68
_WS_BYTES = 256

#: (N, S C) -> (tile, swizzle, custom, stages, cluster); filled from the sweeps (tools/v6/ltall.py, ltmod.py)
LT_PWA: dict[tuple[int, int], tuple[int, int, int, int, int]] = {
    # N 448, inference: cuBLAS's default pick (a 512-row tile) is up to 2x slower
    (448, 8192): (403, 1, 1, 35, 5),  # sweep 0.644
    (448, 12288): (472, 0, 5, 35, 5),  # sweep 0.744
    (448, 16384): (403, 0, 3, 35, 5),  # sweep 0.561
    (448, 32768): (472, 1, 7, 35, 5),  # sweep 0.504
    (448, 65536): (472, 0, 5, 35, 5),  # sweep 0.493
    (512, 32768): (409, 0, 1, 35, 2),  # sweep 0.888
    (512, 65536): (409, 1, 3, 35, 3),  # sweep 0.886
    (576, 12288): (406, 0, 1, 35, 5),  # sweep 0.836
    (576, 16384): (406, 0, 3, 35, 5),  # sweep 0.806
    (576, 32768): (406, 1, 1, 35, 5),  # sweep 0.808
    (576, 65536): (406, 0, 1, 35, 5),  # sweep 0.808
    (640, 12288): (408, 0, 1, 35, 5),  # sweep 0.845
    (640, 16384): (29, 1, 3, 35, 3),  # sweep 0.834
    (640, 65536): (408, 0, 1, 35, 3),  # sweep 0.83
    (704, 12288): (409, 0, 3, 35, 3),  # sweep 0.776
    (704, 16384): (409, 0, 3, 35, 5),  # sweep 0.727
    (704, 32768): (409, 1, 1, 35, 3),  # sweep 0.746
    (704, 65536): (409, 0, 1, 35, 3),  # sweep 0.72
    (768, 12288): (30, 0, 2, 35, 5),  # sweep 0.83
    (768, 16384): (29, 1, 1, 35, 3),  # sweep 0.819
    (768, 32768): (29, 0, 1, 35, 3),  # sweep 0.837
    (768, 65536): (29, 0, 1, 35, 3),  # sweep 0.798
    (832, 12288): (459, 0, 1, 35, 5),  # sweep 0.752
    (832, 16384): (409, 1, 1, 35, 3),  # sweep 0.768
    (832, 32768): (408, 0, 1, 35, 3),  # sweep 0.781
    (832, 65536): (408, 0, 1, 35, 3),  # sweep 0.727
    (896, 12288): (407, 1, 1, 35, 3),  # sweep 0.807
    (896, 16384): (407, 0, 1, 35, 3),  # sweep 0.789
    (896, 32768): (407, 1, 1, 35, 3),  # sweep 0.843
    (896, 65536): (407, 0, 1, 35, 3),  # sweep 0.8
    (960, 12288): (29, 0, 1, 35, 5),  # sweep 0.785
    (960, 16384): (29, 1, 1, 35, 3),  # sweep 0.792
    (960, 32768): (29, 0, 1, 35, 3),  # sweep 0.781
    (960, 65536): (29, 0, 1, 35, 3),  # sweep 0.805
    (1024, 16384): (409, 1, 1, 35, 3),  # sweep 0.873
    (1024, 65536): (409, 0, 1, 35, 3),  # sweep 0.884
    (1536, 32768): (409, 0, 1, 35, 3),  # sweep 0.874
    (1536, 65536): (409, 0, 1, 35, 3),  # sweep 0.896
}

ENABLED = True  # False = torch.bmm everywhere (A/B)
_state = None
_plans: dict = {}


class _Heur(ctypes.Structure):
    _fields_ = [
        ("algo", ctypes.c_uint64 * 8),
        ("ws", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _lt():
    global _state
    if _state is None:
        try:
            lib = ctypes.CDLL("libcublasLt.so.12", mode=ctypes.RTLD_GLOBAL)
            _state = (lib, {})
        except OSError:
            _state = False
    return _state or None


def _set(fn, obj, attr, value, ctype):
    v = ctype(value)
    if fn(obj, attr, ctypes.byref(v), ctypes.sizeof(v)):
        raise RuntimeError(f"cuBLASLt attribute {attr}")


def _layout(lib, rows, cols, ld, batch, stride):
    lay = ctypes.c_void_p()
    if lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), _CUDA_R_16BF, ctypes.c_uint64(rows), ctypes.c_uint64(cols), ctypes.c_int64(ld)):
        raise RuntimeError("layout")
    _set(lib.cublasLtMatrixLayoutSetAttribute, lay, 5, batch, ctypes.c_int32)
    _set(lib.cublasLtMatrixLayoutSetAttribute, lay, 6, stride, ctypes.c_int64)
    return lay


def _plan(lib, handle, heads, n, sc, cfg):
    """(descriptor, layouts, algo) of the contraction at ``cfg``, or None when the library does not offer it (then torch.bmm runs)."""
    try:
        desc, pref = ctypes.c_void_p(), ctypes.c_void_p()
        if lib.cublasLtMatmulDescCreate(ctypes.byref(desc), _COMPUTE_32F, 0):
            return None
        # column-major out^T [S C, N] = v^T [S C, N (k)] . w^T [N (k), N]: the first operand is v's memory, the second w's
        a_lay = _layout(lib, sc, n, sc, heads, n * sc)
        b_lay = _layout(lib, n, n, n, heads, n * n)
        c_lay = _layout(lib, sc, n, sc, heads, n * sc)
        if lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)):
            return None
        _set(lib.cublasLtMatmulPreferenceSetAttribute, pref, 1, 0, ctypes.c_uint64)
        res = (_Heur * 64)()
        cnt = ctypes.c_int(0)
        if lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, a_lay, b_lay, c_lay, c_lay, pref, 64, res, ctypes.byref(cnt)) or not cnt.value:
            return None
        template = None  # algorithm 66's hidden fields come from the library (the first heuristic of that algorithm: the default pick may be another)
        for i in range(cnt.value):
            aid, got = ctypes.c_int32(0), ctypes.c_size_t(0)
            lib.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(res[i].algo), 0, ctypes.byref(aid), 4, ctypes.byref(got))
            if aid.value == 66:
                template = res[i].algo
                break
        if template is None:
            return None
        algo = (ctypes.c_uint64 * 8)(*template)
        tile, swz, custom, stages, cluster = cfg
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, custom, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (8, cluster, ctypes.c_uint16)):
            x = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(x), ctypes.sizeof(x)):
                return None
        chk = _Heur()
        if lib.cublasLtMatmulAlgoCheck(handle, desc, a_lay, b_lay, c_lay, c_lay, ctypes.byref(algo), ctypes.byref(chk)) or chk.state or chk.ws > _WS_BYTES:
            return None
        return desc, a_lay, b_lay, c_lay, algo
    except RuntimeError:
        return None


_caps: dict = {}


def _h100(dev: int) -> bool:
    if dev not in _caps:
        _caps[dev] = torch.cuda.get_device_capability(dev) == (9, 0)
    return _caps[dev]


def bmm(w16: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``torch.bmm(w16, v)`` ([H, N, N] x [H, N, S C], contiguous bf16) through the measured configuration for (N, S C); bit-identical output."""
    heads, n, sc = v.shape
    cfg = LT_PWA.get((n, sc)) if ENABLED and w16.is_cuda and w16.dtype == v.dtype == torch.bfloat16 and w16.is_contiguous() and v.is_contiguous() and w16.shape == (heads, n, n) else None
    state = _lt() if cfg is not None else None
    if state is None:
        return torch.bmm(w16, v)
    lib, handles = state
    dev = v.device.index if v.device.index is not None else torch.cuda.current_device()
    if _h100(dev) is False:
        return torch.bmm(w16, v)
    handle = handles.get(dev)
    if handle is None:
        handle = ctypes.c_void_p()
        if lib.cublasLtCreate(ctypes.byref(handle)):
            return torch.bmm(w16, v)
        handles[dev] = handle
    pkey = (dev, heads, n, sc, cfg)
    if pkey not in _plans:
        _plans[pkey] = _plan(lib, handle, heads, n, sc, cfg)
    plan = _plans[pkey]
    if plan is None:
        return torch.bmm(w16, v)
    desc, a_lay, b_lay, c_lay, algo = plan
    out = torch.empty_like(v)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device=v.device)
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    status = lib.cublasLtMatmul(
        handle, desc, ctypes.byref(one), ctypes.c_void_p(v.data_ptr()), a_lay, ctypes.c_void_p(w16.data_ptr()), b_lay, ctypes.byref(zero),
        ctypes.c_void_p(out.data_ptr()), c_lay, ctypes.c_void_p(out.data_ptr()), c_lay, ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()),
        ctypes.c_size_t(_WS_BYTES), ctypes.c_void_p(torch.cuda.current_stream(v.device).cuda_stream),
    )
    if status:
        raise RuntimeError(f"cublasLtMatmul failed: {status}")
    return out
