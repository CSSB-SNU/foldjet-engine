"""The CUDA kernel of the pair prologue (``modules/backbone_update.py``, ``backbone_update.cu``): ONE source, built as ``backbone_update_sm90`` (H100, sm_90a),
``backbone_update_sm80`` (A100) and ``backbone_update_sm120`` / ``backbone_update_sm100``. Launched on torch's current stream (CUDA-graph capturable); built ahead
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
        name=f"backbone_update_{arch}",
        sources=[str(_dir / "backbone_update.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _device_ext(device: torch.device):
    return ext({(8, 0): "sm80", (8, 6): "sm86", (12, 0): "sm120", (10, 0): "sm100"}.get(torch.cuda.get_device_capability(device), "sm90"))


def _forward_fake(s, w, bias, rots, trans):
    return [torch.empty_like(rots), torch.empty_like(trans)]


@opaque(fake=_forward_fake, name="backbone_update_cuda_forward")
def forward(s: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, rots: torch.Tensor, trans: torch.Tensor) -> list[torch.Tensor]:
    """``[R' = R quat_to_rot(q), t' = R shift + t]`` of the frame update ``(q, shift) = s W^T + b`` (contiguous, 16-byte aligned fp32)."""
    return _device_ext(s.device).forward(s, w, bias, rots, trans)


def prebuild(target, rows):
    """The ``backbone_update`` family's build (kernels/_prebuild.py): the target card's extension, once, when a requirements row needs it."""
    if rows and target.arch in _ARCH:
        yield functools.partial(ext, target.arch)
