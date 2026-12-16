"""The A100 (sm_80) bf16 GEMMs of the token DiT block with their elementwise tails in the epilogue (``sm80/gemm_epi_sm80.cu``):

* :func:`swiglu_expand`  h = silu(x Wa^T) (x Wb^T)               the transition's expand: the [M, 2H] pre-activation is never stored
                                                                 (the weight read 8-row interleaved, :func:`pack_swiglu`)
* :func:`gated_residual` out = res + sigmoid(g[r % P]) (x W^T)   after the attention's to_out and after the transition's squeeze: the
                                                                 GEMM output is never stored before the gate

fp32 accumulators, one rounding at the store (the unfused paths -- cuBLAS writing bf16, then a row pass -- round twice). bf16 inference on
the A100 only (``serves``); everything else takes the caller's unfused function. Prebuilt for sm_80 (the conditioned_transition and
dit_variants recipes), never built at import. The H100 / B200
token blocks have their own fused kernels.

A100 timings (CUDA graph, K 768 / H 1536 / d 768; unfused = cuBLAS + the row pass):

=================  ========  ==========  ========  ==========
GEMM               M 2560              M 5120
-----------------  --------------------  --------------------
pass               unfused   fused       unfused   fused
=================  ========  ==========  ========  ==========
expand + SwiGLU    84.2 us   68.2 us     149.5 us  133.8 us
to_out + gate      32.8 us   27.6 us     74.6 us   53.0 us
squeeze + gate     51.8 us   43.3 us     102.4 us  82.1 us
=================  ========  ==========  ========  ==========
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import device_constant
from ..._nvcc import build_failed, ensure_cuda_home, host_flags, load_extension

_dir = Path(__file__).parent / "sm80"
_tile_dir = Path(__file__).resolve().parents[2] / "trimul_inproj" / "cuda" / "sm80"  # wide_gemm.cuh, sm80_common.cuh

GATE_RES, SWIGLU, GATE_RES_F32X = 2, 3, 4
#: the tiles (``gemm_epi_sm80.cu``): 0 = 128 x 128, 1 = 128 x 64, 2 = 64 x 96
_TILE_N = (128, 64, 96)


@functools.lru_cache(maxsize=1)
def _ext():
    ensure_cuda_home()
    return load_extension(
        name="gemm_epi_sm80",
        sources=[str(_dir / "gemm_epi_sm80.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            "-gencode=arch=compute_80,code=sm_80",
            f"-I{_tile_dir}",
        ],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )


@device_constant
def _loads() -> bool:
    """Builds (first call) or loads the extension; a failure raises (``_nvcc.KernelBuildError``), never a fallback."""
    try:
        _ext()
    except Exception as exc:
        build_failed("sm_80 fused-epilogue GEMM", exc)
        return False
    return True


@functools.lru_cache(maxsize=8)
def _is_a100(index: int) -> bool:
    return torch.cuda.get_device_capability(index) == (8, 0)


def _aligned(t: torch.Tensor) -> bool:
    return t.dim() == 2 and t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0


def serves(x: torch.Tensor, w: torch.Tensor, *others: torch.Tensor | None) -> bool:
    """bf16 inference on an A100: x [M, K] and the ``others`` with unit column stride and 16-byte aligned rows, w [N, K] contiguous, K a
    multiple of 32 (the tile width divides N: the callers check), no gradient recorded through any operand."""
    ts = (x, w, *(t for t in others if t is not None))
    if not all(t.is_cuda and t.dtype is torch.bfloat16 and _aligned(t) for t in ts):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in ts):
        return False
    if w.shape[1] != x.shape[1] or x.shape[1] % 32 or not w.is_contiguous():
        return False
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _is_a100(idx) and _loads()


def pack_swiglu(w_ab: torch.Tensor) -> torch.Tensor:
    """``[Wa; Wb]`` [2H, K] in alternating blocks of 8 rows (the SwiGLU epilogue's layout), one copy per weight version."""
    from foldjet_engine.kernels import shared_forms

    def build():
        w = w_ab.detach().contiguous()
        w8 = torch.empty_like(w)
        _ext().interleave8(w, w8)
        return w8

    return shared_forms.inference_forms("gemm_epi_sm80_w8", (w_ab,), build)


def _gemm(x: torch.Tensor, w: torch.Tensor, epi: int, cfg: int, res=None, gate=None) -> torch.Tensor:
    out = torch.empty(x.shape[0], w.shape[0] // 2 if epi == SWIGLU else w.shape[0], device=x.device, dtype=x.dtype)
    _ext().gemm_epi(x, w, out, epi, res, gate, cfg)
    return out


def swiglu_expand(
    x: torch.Tensor, w_ab: torch.Tensor, unfused: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], cfg: int = 0
) -> torch.Tensor:
    """``h = silu(a) b`` with ``[a | b] = x w_ab^T``: fused where ``serves`` takes the call, else ``unfused(x, w_ab)``."""
    if not serves(x, w_ab) or w_ab.shape[0] % 256:
        return unfused(x, w_ab)
    return _gemm(x, pack_swiglu(w_ab), SWIGLU, cfg)


def gated_residual_cfg(x: torch.Tensor, w: torch.Tensor, res: torch.Tensor, gate: torch.Tensor) -> int | None:
    """The tile :func:`gated_residual` runs this call on, or None when the fused kernel does not take it (reads shapes and layouts only: it
    may be asked before ``gate``'s values are ready)."""
    m, n = x.shape[0], w.shape[0]
    if res.shape != (m, n) or gate.dim() != 2 or gate.shape[1] != n or gate.shape[0] == 0 or m % gate.shape[0]:
        return None
    if gate.stride(1) != 1 or not serves(x, w, res, gate):  # serves: 16-byte aligned rows (a row slice of a wider table is fine)
        return None
    cfg = 1 if (x.shape[1] >= 1536 and m >= 4096) else 2  # measured: 128 x 64 for the squeeze at M 5120, else 64 x 96
    return cfg if n % _TILE_N[cfg] == 0 else None


def gated_residual(
    x: torch.Tensor,
    w: torch.Tensor,
    res: torch.Tensor,
    gate: torch.Tensor,
    unfused: Callable[[], torch.Tensor],
    cfg: int | None = None,
) -> torch.Tensor:
    """``res + sigmoid(gate[r % P]) (x w^T)`` (gate [P, N], P | M): fused where :func:`gated_residual_cfg` takes the call (or on ``cfg``),
    else ``unfused()``."""
    cfg = gated_residual_cfg(x, w, res, gate) if cfg is None else cfg
    return unfused() if cfg is None else _gemm(x, w, GATE_RES, cfg, res, gate)


def gated_residual_f32(
    x: torch.Tensor, w: torch.Tensor, res: torch.Tensor, gate: torch.Tensor, unfused: Callable[[], torch.Tensor], cfg: int = 1
) -> torch.Tensor:
    """``bf16(res + sigmoid(gate[r % P]) (x w^T))`` on an fp32 residual stream ``res`` [M, N] (gate [P, N] bf16, P | M, any row stride):
    fused where the kernel takes the call (A100, bf16 x / w, 16-byte aligned rows), else ``unfused()``."""
    m, n = x.shape[0], w.shape[0]
    ok = (
        res.is_cuda
        and res.dtype is torch.float32
        and res.shape == (m, n)
        and res.stride(1) == 1
        and res.stride(0) % 4 == 0
        and res.data_ptr() % 16 == 0
        and gate.dim() == 2
        and gate.shape[1] == n
        and gate.shape[0] > 0
        and m % gate.shape[0] == 0
        and gate.stride(1) == 1
        and n % _TILE_N[cfg] == 0
        and serves(x, w, gate)
    )
    return _gemm(x, w, GATE_RES_F32X, cfg, res, gate) if ok else unfused()
