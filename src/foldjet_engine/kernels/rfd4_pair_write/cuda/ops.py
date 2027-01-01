"""RFD4-Proteina PairReprUpdate's hadamard single-to-pair write on H100 (``pair_write.cu``): see the file header."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_dir = Path(__file__).parent


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name=f"rfd4_pair_write_{arch}", sources=[str(_dir / "pair_write.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_HALF_OPERATORS__",
                                                          "-U__CUDA_NO_HALF_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def serves_inference(z: torch.Tensor, pp: torch.Tensor, mask: torch.Tensor) -> bool:
    """The forward alone (no autograd): any N, which its row-flat kernel takes (``serves`` adds the backward's column tile)."""
    if not (z.is_cuda and torch.cuda.get_device_capability(z.device) in ((9, 0), (8, 6))):
        return False
    if z.dtype != torch.bfloat16 or pp.dtype != torch.bfloat16 or mask.dtype != torch.bool or z.ndim != 4:
        return False
    b, n, d = z.shape[0], z.shape[1], z.shape[-1]
    return (z.shape[2] == n and d % 8 == 0 and d <= 3072 and tuple(pp.shape) == (b, n, 2 * d) and mask.numel() == b * n
            and z.is_contiguous() and pp.is_contiguous() and mask.is_contiguous())


def serves(z: torch.Tensor, pp: torch.Tensor, mask: torch.Tensor) -> bool:
    """bf16 z [B, N, N, D] (D a multiple of 8, at most 384 lanes x 8; N a multiple of the backward's 64-column tile), pp [B, N, 2D]
    bf16, a bool [B, N] mask, all contiguous on H100 / sm_86."""
    if not (z.is_cuda and torch.cuda.get_device_capability(z.device) in ((9, 0), (8, 6))):
        return False
    if z.dtype != torch.bfloat16 or pp.dtype != torch.bfloat16 or mask.dtype != torch.bool or z.ndim != 4:
        return False
    b, n, d = z.shape[0], z.shape[1], z.shape[-1]
    if z.shape[2] != n or d % 8 or d > 3072 or tuple(pp.shape) != (b, n, 2 * d) or mask.numel() != b * n:
        return False
    slots = max(1, 384 // (d // 8))
    return n % (8 * slots) == 0 and z.is_contiguous() and pp.is_contiguous() and mask.is_contiguous()


class _Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, pp, mask):  # noqa: ANN001, ANN205
        ctx.save_for_backward(pp, mask)
        return ext().fwd(z, pp, mask)

    @staticmethod
    def backward(ctx, dz1):  # noqa: ANN001, ANN205
        pp, mask = ctx.saved_tensors
        dz, dpp = ext().bwd(dz1.contiguous(), pp, mask)
        return dz, dpp, None


def pair_write(z: torch.Tensor, pp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``(z + pi[:, None] * pj[:, :, None]) * m_i m_j`` with ``pi, pj = pp.chunk(2, -1)`` (see ``serves``); differentiable in z and pp."""
    return _Write.apply(z, pp, mask)
