"""The pair-track glue of the RFD4-Proteina native sampler's step on the GPU (``step_glue.cu``): see the file header.

``pair_init`` / ``recycle_norm`` / ``recycle_add`` replace, over the [B, N, N, D] pair tensor, the chains PyTorch runs under bf16 autocast
as five and three elementwise / norm launches (``reference_*`` below are those statements: the fallback and the test's baseline)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch
import torch.nn.functional as F

_dir = Path(__file__).parent


@functools.lru_cache(maxsize=None)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name="rfd4_step_glue_sm90", sources=[str(_dir / "step_glue.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes("90a"), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def serves(x: torch.Tensor, w: torch.Tensor) -> bool:
    """x bf16 [..., D] contiguous on an H100 (D a multiple of 8, at most 4096), w bf16 [D]."""
    return (x.is_cuda and torch.cuda.get_device_capability(x.device) == (9, 0) and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
            and x.is_contiguous() and w.is_contiguous() and x.shape[-1] % 8 == 0 and x.shape[-1] <= 4096 and w.numel() == x.shape[-1])


def pair_init(x: torch.Tensor, w: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, out: torch.Tensor, *, state: bool, eps: float = 1e-5
              ) -> torch.Tensor | None:
    """``rms_norm(x, w) * gamma[:, :, None] + beta[:, :, None]`` (x [B, N, N, D] bf16, gamma / beta [B, N, D] bf16) written once into the bf16
    ``out`` (the trunk graph's pair input, contiguous [B, N, N, D]); with ``state`` also returned as an fp32 tensor (what the recycles add
    to). One rounding of the fp32 result to each output."""
    x2 = x.view(-1, x.shape[-1])
    o32 = torch.empty(x2.shape, device=x.device, dtype=torch.float32) if state else x2.new_empty((0,), dtype=torch.float32)
    ext().rms_mod(x2, w, gamma.contiguous(), beta.contiguous(), out.view(-1, x.shape[-1]), o32, x.shape[2], float(eps))
    return o32.view(x.shape) if state else None


def recycle_norm(x: torch.Tensor, w: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    """``rms_norm(x, w)`` of a bf16 [..., D] tensor as bf16 (the input of the recycle projection's GEMM), one rounding."""
    x2 = x.view(-1, x.shape[-1])
    out = torch.empty_like(x2)
    ext().rms_mod(x2, w, x2.new_empty((0,)), x2.new_empty((0,)), out, x2.new_empty((0,), dtype=torch.float32), 1, float(eps))
    return out.view(x.shape)


def recycle_add(state: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """``out = bf16(state + y)`` (state fp32, y bf16, out the trunk graph's bf16 pair input), one rounding."""
    ext().add_cast(state, y, out)


# the statements PyTorch runs (bf16 autocast): the fallback and the baseline of the tests
def reference_pair_init(x, w, gamma, beta, *, eps: float = 1e-5):
    z = F.rms_norm(x, (x.shape[-1],), w, eps)
    return z * gamma[:, :, None, :] + beta[:, :, None, :]


def reference_recycle_norm(x, w, *, eps: float = 1e-5):
    return F.rms_norm(x, (x.shape[-1],), w, eps)
