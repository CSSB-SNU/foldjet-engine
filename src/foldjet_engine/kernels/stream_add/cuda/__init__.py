"""The CUDA kernels of the fp32 residual stream's add (``modules/stream.py``, ``stream_add.cu``): ONE source, built as ``stream_add_sm90`` (H100,
sm_90a), ``stream_add_sm80`` (A100) and ``stream_add_sm120`` / ``stream_add_sm100``. Launched on torch's current stream (CUDA-graph capturable);
built ahead of time by the prebuild (:func:`prebuild`), never at import."""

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
        name=f"stream_add_{arch}",
        sources=[str(_dir / "stream_add.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _device_ext(device: torch.device):
    return ext({(8, 0): "sm80", (8, 6): "sm86", (12, 0): "sm120", (10, 0): "sm100"}.get(torch.cuda.get_device_capability(device), "sm90"))


def _forward_fake(chain, update, keep, want_cast):
    return [torch.empty_like(chain), torch.empty_like(update) if want_cast else update.new_empty(0)]


def _backward_fake(g_new, g_cast, keep):
    return [torch.empty_like(g_new), g_new.new_empty(g_new.shape, dtype=torch.bfloat16)]


@opaque(fake=_forward_fake, name="stream_add_cuda_forward")
def forward(chain: torch.Tensor, update: torch.Tensor, keep: torch.Tensor, want_cast: bool) -> list[torch.Tensor]:
    """``[chain + keep * update (fp32), bf16(that)]`` (contiguous, 16-byte aligned; ``keep`` uint8 ``[rows]`` or empty)."""
    return _device_ext(chain.device).forward(chain, update, keep, bool(want_cast))


@opaque(fake=_backward_fake, name="stream_add_cuda_backward")
def backward(g_new: torch.Tensor, g_cast: torch.Tensor, keep: torch.Tensor) -> list[torch.Tensor]:
    """``[g_new + g_cast (fp32), bf16(keep * that)]``."""
    return _device_ext(g_new.device).backward(g_new, g_cast, keep)


def prebuild(target, rows):
    """The ``stream_add`` family's build (kernels/_prebuild.py): the target card's extension, once, when a requirements row needs it."""
    if rows and target.arch in _ARCH:
        yield functools.partial(ext, target.arch)
