"""h = bf16(silu(a) b), [a | b] = X [Wa; Wb]^T on A100 (sm_80): the transition's expand GEMM with the SwiGLU in its epilogue
(``sm80/gemm_swiglu_sm80.cu``), so the [M, 2H] bf16 pre-activation is never written and read back (the unfused path: a cuBLAS GEMM, then
``sm80.swiglu_fwd``). The H100 / B200 paths have their own fused kernels (``gemm_swiglu_sm90.cu`` / ``gemm_swiglu2_sm100.cu``).

The kernel reads the weight 8-row interleaved (``pack``: one copy per weight version, ``shared_forms.inference_forms``). Inference only
(bf16, no gradient): the training forward keeps [a | b] for the backward and stays on the unfused path. Built on first use, never at import.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from ..._nvcc import build_failed, ensure_cuda_home, host_flags, load_extension

_dir = Path(__file__).parent / "sm80"
_tile_dir = Path(__file__).resolve().parents[2] / "trimul_inproj" / "cuda" / "sm80"  # wide_gemm.cuh, sm80_common.cuh

#: tile configurations of the kernel (``gemm_swiglu_sm80.cu``): 0 = 128 x 128 (2 x 2 warps, 4 stages, 2 CTAs / SM), 1 = 64 x 128,
#: 2 = 64 x 256 (1 x 4 warps)
CONFIGS = (0, 1, 2)
#: the configuration ``gemm_swiglu`` launches when none is given: 0, the fastest of ten measured on the A100 at M 2560 / 5120 / 10240
#: (K 768, H 1536): 74.8 / 131.1 / 246.8 us against 101.4 / 159.7 / 312.3 us for cuBLAS + the SwiGLU row pass (the cuBLAS GEMM
#: alone: 85.0 / 130.0 / 248.8 us)
DEFAULT_CFG = 0


def swiglu_expand(xa: torch.Tensor, w_ab: torch.Tensor, unfused) -> torch.Tensor:
    """``h = silu(a) b`` with ``[a | b] = xa w_ab^T``: the fused kernel where ``serves`` takes the call, else ``unfused(xa, w_ab)`` (the
    caller's GEMM + SwiGLU row pass: fp32 / TF32, training, other cards)."""
    return gemm_swiglu(xa, w_ab) if serves(xa, w_ab) else unfused(xa, w_ab)


@functools.lru_cache(maxsize=1)
def _ext():
    ensure_cuda_home()
    return load_extension(
        name="gemm_swiglu_sm80",
        sources=[str(_dir / "gemm_swiglu_sm80.cu")],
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


@torch.compiler.assume_constant_result
def _loads() -> bool:
    """Builds (first call) or loads the extension; a failure raises (``_nvcc.KernelBuildError``), never a fallback."""
    try:
        _ext()
    except Exception as exc:
        build_failed("sm_80 fused SwiGLU GEMM", exc)
        return False
    return True


@functools.lru_cache(maxsize=8)
def _is_a100(index: int) -> bool:
    return torch.cuda.get_device_capability(index) == (8, 0)


def serves(x: torch.Tensor, w_ab: torch.Tensor) -> bool:
    """bf16 inference on an A100: x [M, K], w_ab [2H, K] with K a multiple of 32 and H of 128, no gradient through them."""
    if not (x.is_cuda and x.dtype is torch.bfloat16 and w_ab.dtype is torch.bfloat16 and x.dim() == 2 and w_ab.dim() == 2):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or w_ab.requires_grad):
        return False
    K, H2 = x.shape[1], w_ab.shape[0]
    if w_ab.shape[1] != K or K % 32 != 0 or H2 % 256 != 0:
        return False
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _is_a100(idx) and _loads()


def pack(w_ab: torch.Tensor) -> torch.Tensor:
    """The kernel's weight: ``[Wa; Wb]`` [2H, K] in alternating blocks of 8 rows (one copy per weight version)."""
    from foldjet_engine.kernels import shared_forms

    def build():
        w = w_ab.detach().contiguous()
        w8 = torch.empty_like(w)
        _ext().interleave8(w, w8)
        return w8

    return shared_forms.inference_forms("gemm_swiglu_sm80_w8", (w_ab,), build)


def gemm_swiglu(x: torch.Tensor, w_ab: torch.Tensor, cfg: int | None = None) -> torch.Tensor:
    """``h [M, H] = bf16(silu(a) b)`` with ``[a | b] = x w_ab^T`` (fp32 accumulators, one rounding). ``serves`` is the caller's gate."""
    x = x.contiguous()
    h = torch.empty(x.shape[0], w_ab.shape[0] // 2, device=x.device, dtype=x.dtype)
    _ext().gemm_swiglu(x, pack(w_ab), h, DEFAULT_CFG if cfg is None else cfg)
    return h


def gemm_swiglu_w8(x: torch.Tensor, w8: torch.Tensor, cfg: int | None = None) -> torch.Tensor:
    """``gemm_swiglu`` over an already interleaved weight (benchmarks, tests)."""
    x = x.contiguous()
    h = torch.empty(x.shape[0], w8.shape[0] // 2, device=x.device, dtype=x.dtype)
    _ext().gemm_swiglu(x, w8, h, DEFAULT_CFG if cfg is None else cfg)
    return h
