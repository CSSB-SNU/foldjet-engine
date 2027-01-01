"""The CUDA kernel of the pair prologue (``modules/pair_prologue.py``, ``pair_prologue.cu``): ONE source, built as ``pair_prologue_sm90`` (H100, sm_90a),
``pair_prologue_sm80`` (A100) and ``pair_prologue_sm120`` / ``pair_prologue_sm100``. Launched on torch's current stream (CUDA-graph capturable); built ahead
of time by the prebuild (:func:`prebuild`), never at import."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import opaque

_dir = Path(__file__).parent
_ARCH = {"sm90": "90a", "sm80": "80", "sm86": "86", "sm120": "120a", "sm100": "100a"}


@functools.lru_cache(maxsize=None)
def ext(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name=f"pair_prologue_{arch}",
        sources=[str(_dir / "pair_prologue.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _device_ext(device: torch.device):
    return ext({(8, 0): "sm80", (8, 6): "sm86", (12, 0): "sm120", (10, 0): "sm100"}.get(torch.cuda.get_device_capability(device), "sm90"))


def _forward_fake(chain, left, right, want_cast):
    return [torch.empty_like(chain), chain.new_empty(chain.shape, dtype=torch.bfloat16) if want_cast else chain.new_empty(0, dtype=torch.bfloat16)]


@opaque(fake=_forward_fake, name="pair_prologue_cuda_forward")
def forward(chain: torch.Tensor, left: torch.Tensor, right: torch.Tensor, want_cast: bool) -> list[torch.Tensor]:
    """``[chain + (left_i + right_j) (fp32), bf16(that)]`` (contiguous, 16-byte aligned fp32 ``chain`` [B, N, N, C], ``left`` / ``right`` [B, N, C])."""
    return _device_ext(chain.device).forward(chain, left, right, bool(want_cast))


def prebuild(target, rows):
    """The ``pair_prologue`` family's build (kernels/_prebuild.py): the target card's extension, once, when a requirements row needs it."""
    if rows and target.arch in _ARCH:
        yield functools.partial(ext, target.arch)
