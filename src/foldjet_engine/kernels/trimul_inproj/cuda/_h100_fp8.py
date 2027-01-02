"""EXPERIMENTAL (opt-in, off by default): FP8 (e4m3) storage of the TriMul planes between K1 and the contraction, H100 only.

The contraction ``t[c] = sum_k a[c, i, k] b[c, j, k]`` is per channel, so a per-channel scale of each operand factors out exactly:
``t = sa[c] sb[c] sum_k qa qb``. Scales here are powers of two: ``q * 2^e`` is exact in bf16 and the scaling of ``t`` is exact, so
(``mode="store"``) storage-only error can be measured on the unchanged bf16 contraction, and (``mode="native"``) the contraction
runs as a cuBLASLt batched e4m3 GEMM (bf16 output, scale pointers = 1, no FAST_ACCUM: cuBLAS promotes the tensor-core accumulator
to fp32 periodically) with ``t`` rescaled per channel afterwards.

Nothing here runs unless ``CONFIG`` is set; the bf16 route is bit-identical with it unset.
"""
from foldjet_engine import _switches as _sw

import foldjet_engine._envcompat  # noqa: F401  (old MINIWORLD_* environment names)
import ctypes
import os
from dataclasses import dataclass, field
from typing import Callable

import torch

E4M3_MAX = 448.0
SCALE_FLOOR = 2.0**-30


@dataclass
class Fp8Config:
    mode: str = "native"  # "store": quantize + dequantize to bf16, bf16 contraction; "native": cuBLASLt e4m3 contraction
    #: (planes [2h, P, n] bf16) -> per-channel power-of-two scales [2h] fp32 (shape of ``amax``); None = dynamic per-channel amax
    scale_fn: Callable | None = None
    stats: list = field(default_factory=list)  # per call: dict(amax=[2h], scale=[2h], clip=int)
    record: bool = True


CONFIG: Fp8Config | None = None


def pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Smallest 2^e with amax / 2^e <= 448 (1 where the channel is all zero), never below 2^-30: a channel whose amax is a denormal-sized
    ~0 (or the 1e-30 clamp) must not get a scale of 2^-99..-107, which would saturate the e4m3 cast on any later input (OpenDDE end-level
    runs). Channels with amax > 448 x 2^-30 (4e-7) are unchanged."""
    s = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30) / E4M3_MAX)))
    return torch.where(amax > 0, s.clamp_min(SCALE_FLOOR), torch.ones_like(s))


def channel_amax(ab: torch.Tensor, chunk: int = 16) -> torch.Tensor:
    return torch.cat([ab[i : i + chunk].abs().amax(dim=(1, 2)).float() for i in range(0, ab.shape[0], chunk)])


def quantize(ab: torch.Tensor, scale: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """e4m3 planes of ``ab / scale`` (saturating), same shape."""
    q = torch.empty(ab.shape, dtype=torch.float8_e4m3fn, device=ab.device)
    for i in range(0, ab.shape[0], chunk):
        q[i : i + chunk] = (
            (ab[i : i + chunk].float() / scale[i : i + chunk, None, None]).clamp_(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        )
    return q


# ---------------------------------------------------------------------------------------------------------------------- cuBLASLt e4m3
_lt = None
REQUESTED = 8  # heuristic candidates kept (algo sweeps ask for more)
# Measured H100 cuBLASLt e4m3 heuristic picks (fast_accum=True, cold-L2):
#   (1024, 128): idx 3 = 220.8 us vs idx 0 = 231.6 us (-10.8 us / call)
#   (1280, 128): idx 3 = 380.4 us vs idx 0 = 420.2 us (-39.8 us / call)
ALGO_INDEX: dict = {
    (1024, 128): 3,
    (1280, 128): 3,
}  # (n, batch) -> index of the heuristic candidate used (default 0)
FAST_ACCUM = (
    _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_FP8_FASTACC") == "1"
    # cuBLASLt fast accumulation (opt-in: contraction 1.07-1.08x at L>=1024, error vs fp32 +0.03% on top of the 0.17% bf16 output rounding;
    # plans are keyed on it)
)


class _Heur(ctypes.Structure):
    _fields_ = [
        ("algo", ctypes.c_uint64 * 8),
        ("ws", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _lib():
    global _lt
    if _lt is None:
        lib = ctypes.CDLL("libcublasLt.so.12", mode=ctypes.RTLD_GLOBAL)
        _lt = (lib, {}, {})
    return _lt


def _set(fn, obj, attr, value, ct):
    v = ct(value)
    if fn(obj, attr, ctypes.byref(v), ctypes.sizeof(v)):
        raise RuntimeError("cuBLASLt attribute %d" % attr)


class _Plan:
    def __init__(self, dev, n, batch):
        lib, handles, _ = _lib()
        if dev not in handles:
            h = ctypes.c_void_p()
            if lib.cublasLtCreate(ctypes.byref(h)):
                raise RuntimeError("cublasLtCreate")
            handles[dev] = h
        self.handle = handles[dev]
        self.one = torch.ones(1, device=f"cuda:{dev}", dtype=torch.float32)  # keeps the scale pointers alive
        desc = ctypes.c_void_p()
        lib.cublasLtMatmulDescCreate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0)
        for attr in (3, 4):
            pass
        _set(lib.cublasLtMatmulDescSetAttribute, desc, 3, 1, ctypes.c_int32)  # A (= our b) transposed: K-major
        _set(lib.cublasLtMatmulDescSetAttribute, desc, 4, 0, ctypes.c_int32)
        if FAST_ACCUM:
            _set(lib.cublasLtMatmulDescSetAttribute, desc, 25, 1, ctypes.c_int8)  # CUBLASLT_MATMUL_DESC_FAST_ACCUM
        for attr in (17, 18):  # A_SCALE_POINTER, B_SCALE_POINTER
            _set(lib.cublasLtMatmulDescSetAttribute, desc, attr, self.one.data_ptr(), ctypes.c_void_p)
        self.desc = desc

        def layout(dt, rows, cols, ld, stride):
            lay = ctypes.c_void_p()
            lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), dt, ctypes.c_uint64(rows), ctypes.c_uint64(cols), ctypes.c_int64(ld))
            _set(lib.cublasLtMatrixLayoutSetAttribute, lay, 5, batch, ctypes.c_int32)
            _set(lib.cublasLtMatrixLayoutSetAttribute, lay, 6, stride, ctypes.c_int64)
            return lay

        self.lq = layout(28, n, n, n, n * n)  # CUDA_R_8F_E4M3, column-major (k x n) == row-major [n, k]
        self.lc = layout(14, n, n, n, n * n)  # CUDA_R_16BF
        pref = ctypes.c_void_p()
        lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        _set(lib.cublasLtMatmulPreferenceSetAttribute, pref, 1, 32 << 20, ctypes.c_uint64)
        self.ws = torch.empty(32 << 20, dtype=torch.uint8, device=f"cuda:{dev}")
        res = (_Heur * REQUESTED)()
        cnt = ctypes.c_int(0)
        r = lib.cublasLtMatmulAlgoGetHeuristic(
            self.handle, desc, self.lq, self.lq, self.lc, self.lc, pref, REQUESTED, res, ctypes.byref(cnt)
        )
        if r or cnt.value == 0:
            raise RuntimeError("no cuBLASLt e4m3 algorithm for n=%d batch=%d" % (n, batch))
        self.algos = [(ctypes.c_uint64 * 8)(*res[i].algo) for i in range(cnt.value)]
        self.algo = self.algos[min(ALGO_INDEX.get((n, batch), 0), cnt.value - 1)]


def contract_e4m3(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """out[c, i, j] = sum_k left[c, i, k] right[c, j, k] (e4m3 operands, K contiguous; bf16 output, fp32 promotion)."""
    lib, _, plans = _lib()
    dev = left.device.index
    batch, n = left.shape[0], left.shape[-1]
    key = (dev, n, batch, FAST_ACCUM)
    if key not in plans:
        plans[key] = _Plan(dev, n, batch)
    p = plans[key]
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    r = lib.cublasLtMatmul(
        p.handle,
        p.desc,
        ctypes.byref(one),
        ctypes.c_void_p(right.data_ptr()),
        p.lq,
        ctypes.c_void_p(left.data_ptr()),
        p.lq,
        ctypes.byref(zero),
        ctypes.c_void_p(out.data_ptr()),
        p.lc,
        ctypes.c_void_p(out.data_ptr()),
        p.lc,
        p.algo,
        ctypes.c_void_p(p.ws.data_ptr()),
        ctypes.c_size_t(p.ws.numel()),
        ctypes.c_void_p(torch.cuda.current_stream(left.device).cuda_stream),
    )
    if r:
        raise RuntimeError("cublasLtMatmul e4m3 failed: %d" % r)
    return out


def contract_e4m3_scaled(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    scale_left: torch.Tensor,
    scale_right: torch.Tensor,
    fast_accum: bool = True,
) -> torch.Tensor:
    """out[c, i, j] = (scale_left * scale_right) * sum_k left[c, i, k] right[c, j, k] (e4m3 K-major -> bf16, fused epilogue scale)."""
    global FAST_ACCUM
    old_fa = FAST_ACCUM
    FAST_ACCUM = fast_accum
    try:
        lib, _, plans = _lib()
        dev = left.device.index
        batch, n = left.shape[0], left.shape[-1]
        key = (dev, n, batch, fast_accum)
        if key not in plans:
            plans[key] = _Plan(dev, n, batch)
        p = plans[key]
        _set(lib.cublasLtMatmulDescSetAttribute, p.desc, 17, scale_right.data_ptr(), ctypes.c_void_p)
        _set(lib.cublasLtMatmulDescSetAttribute, p.desc, 18, scale_left.data_ptr(), ctypes.c_void_p)
        one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
        r = lib.cublasLtMatmul(
            p.handle,
            p.desc,
            ctypes.byref(one),
            ctypes.c_void_p(right.data_ptr()),
            p.lq,
            ctypes.c_void_p(left.data_ptr()),
            p.lq,
            ctypes.byref(zero),
            ctypes.c_void_p(out.data_ptr()),
            p.lc,
            ctypes.c_void_p(out.data_ptr()),
            p.lc,
            p.algo,
            ctypes.c_void_p(p.ws.data_ptr()),
            ctypes.c_size_t(p.ws.numel()),
            ctypes.c_void_p(torch.cuda.current_stream(left.device).cuda_stream),
        )
        if r:
            raise RuntimeError("cublasLtMatmul e4m3 scaled failed: %d" % r)
        return out
    finally:
        FAST_ACCUM = old_fa


_quant_ext = None
_DELAYED_SCALES: dict = {}


def _quant_mod():
    global _quant_ext
    if _quant_ext is None:
        from pathlib import Path
        from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension

        ensure_cuda_home()
        src = Path(__file__).resolve().parent / "_h100_fp8_quant.cu"
        _quant_ext = load_extension(
            name="trimul_h100_fp8_quant_v2",
            sources=[str(src)],
            extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
            verbose=False,
        )
    return _quant_ext


_K1_FP8_SCALES: dict = {}


def get_k1_fp8_state(site_key):
    """Return (scale [1], qinv_vec [C], scaled_amax [1]) if calibrated for site_key, else None."""
    return _K1_FP8_SCALES.get(site_key)


def init_k1_fp8_state(site_key, device, channels: int = 512):
    """Create initial (scale=1, qinv=1, scaled_amax=0) state for direct-FP8 K1."""
    s = torch.ones(1, dtype=torch.float32, device=device)
    qinv = torch.ones(channels, dtype=torch.float32, device=device)
    amax = torch.zeros(1, dtype=torch.float32, device=device)
    state = (s, qinv, amax)
    _K1_FP8_SCALES[site_key] = state
    return state


def update_k1_fp8_scale(state) -> None:
    s, qinv, amax = state
    _quant_mod().update_k1_fp8_scale(amax, s, qinv)


def quant_dual_e4m3_delayed(x: torch.Tensor, site_key) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass BF16 [B, L, L] -> (q e4m3, q^T e4m3, scale fp32[1]) using delayed scaling (100% CUDA-Graph safe)."""
    mod = _quant_mod()
    state = _DELAYED_SCALES.get(site_key)
    if state is None:
        amax = x.abs().amax().float().clamp_min(1e-12)
        s = pow2_scale(amax * 2.0).reshape(1).contiguous()
        inv_s = (1.0 / s).contiguous()
        next_amax = torch.zeros(1, dtype=torch.float32, device=x.device)
        _DELAYED_SCALES[site_key] = (s, inv_s, next_amax)
        q, qt = mod.quant_dual_e4m3(x, s, inv_s, next_amax, False)
        return q, qt, s
    s, inv_s, next_amax = state
    q, qt = mod.quant_dual_e4m3(x, s, inv_s, next_amax, True)
    return q, qt, s


def get_delayed_scale_state(site_key):
    """Return (scale, inv_scale, next_amax) if already calibrated for site_key, else None."""
    return _DELAYED_SCALES.get(site_key)


def update_delayed_scale(state) -> None:
    s, inv_s, next_amax = state
    _quant_mod().update_fp8_scale(next_amax, s, inv_s)


def transpose_e4m3(q: torch.Tensor) -> torch.Tensor:
    return _quant_mod().transpose_e4m3(q)


def contract(ab: torch.Tensor, d: int, direction: int, bf16_contract) -> torch.Tensor:
    """Planes [2d, P, n] (single direction) -> t [d, P, n] with the FP8 route of ``CONFIG``; ``bf16_contract(planes, d, direction)`` is the
    engine's contraction (used by mode "store")."""
    cfg = CONFIG
    n = ab.shape[-1]
    planes = ab.view(2 * d, -1, n)
    amax = channel_amax(planes)
    scale = pow2_scale(amax) if cfg.scale_fn is None else cfg.scale_fn(planes, amax)
    if cfg.record:
        cfg.stats.append({"amax": amax.cpu(), "scale": scale.cpu(), "n": n, "direction": direction})
    q = quantize(planes, scale)
    if cfg.mode == "store":
        for i in range(0, 2 * d, 8):
            planes[i : i + 8] = (q[i : i + 8].float() * scale[i : i + 8, None, None]).to(planes.dtype)
        return bf16_contract(ab, d, direction)
    samples = planes.shape[1] // n
    a, b = q[:d].view(d * samples, n, n), q[d:].view(d * samples, n, n)
    if direction == 2:  # incoming: contraction over the row index: K-major operands need the transposed planes (K1 would write them so)
        a, b = a.transpose(1, 2).contiguous(), b.transpose(1, 2).contiguous()
    t = torch.empty((d * samples, n, n), dtype=torch.bfloat16, device=ab.device)
    contract_e4m3(a, b, t)
    rescale = (scale[:d] * scale[d:]).repeat_interleave(samples)
    for i in range(0, t.shape[0], 16):
        t[i : i + 16] = (t[i : i + 16].float() * rescale[i : i + 16, None, None]).to(t.dtype)
    return t.view(d, *ab.shape[1:])
