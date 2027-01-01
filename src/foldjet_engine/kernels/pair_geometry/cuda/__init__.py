"""The CUDA kernel of the pair prologue (``modules/pair_geometry.py``, ``pair_geometry.cu``): ONE source, built as ``pair_geometry_sm90`` (H100, sm_90a),
``pair_geometry_sm80`` (A100) and ``pair_geometry_sm120`` / ``pair_geometry_sm100``. Launched on torch's current stream (CUDA-graph capturable); built ahead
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
        name=f"pair_geometry_{arch}",
        sources=[str(_dir / "pair_geometry.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _device_ext(device: torch.device):
    return ext({(8, 0): "sm80", (8, 6): "sm86", (12, 0): "sm120", (10, 0): "sm100"}.get(torch.cuda.get_device_capability(device), "sm90"))


def _forward_fake(xl, frame_c, frame_l, frame_r, tmask, lo, size, n_bins):
    b, n = xl.shape[:2]
    return [xl.new_empty(b, n, 3, 3), xl.new_empty(b, n, 3), xl.new_empty(b, n, n, dtype=torch.int64), xl.new_empty(b, n, n, 4)]


@opaque(fake=_forward_fake, name="pair_geometry_cuda_forward")
def forward(xl: torch.Tensor, frame_c: torch.Tensor, frame_l: torch.Tensor, frame_r: torch.Tensor, tmask: torch.Tensor, lo: float, size: float, n_bins: int) -> list[torch.Tensor]:
    """``[rots, trans, bins, quat]``: the masked Frenet frames, their translations, the distance-bin index and the pair quaternion (see ``pair_geometry.cu``)."""
    return _device_ext(xl.device).forward(xl, frame_c, frame_l, frame_r, tmask, float(lo), float(size), int(n_bins))


def prebuild(target, rows):
    """The ``pair_geometry`` family's build (kernels/_prebuild.py): the target card's extension, once, when a requirements row needs it."""
    if rows and target.arch in _ARCH:
        yield functools.partial(ext, target.arch)
