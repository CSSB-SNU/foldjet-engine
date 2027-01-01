"""The CUDA kernel of the pair input (``modules/pair_input.py``, ``pair_input.cu``): ONE source, built as ``pair_input_sm90`` (H100, sm_90a),
``pair_input_sm80`` (A100) and ``pair_input_sm120`` / ``pair_input_sm100``. Launched on torch's current stream (CUDA-graph capturable); built ahead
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
        name=f"pair_input_{arch}",
        sources=[str(_dir / "pair_input.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _device_ext(device: torch.device):
    return ext({(8, 0): "sm80", (8, 6): "sm86", (12, 0): "sm120", (10, 0): "sm100"}.get(torch.cuda.get_device_capability(device), "sm90"))


def _forward_fake(zi, zj, base, mask, bins, quat, table, wq, front, back):
    b, n, _, c = base.shape
    return base.new_empty(b, n + front + back, n + front + back, c)


@opaque(fake=_forward_fake, name="pair_input_cuda_forward")
def forward(
    zi: torch.Tensor, zj: torch.Tensor, base: torch.Tensor, mask: torch.Tensor, bins: torch.Tensor, quat: torch.Tensor, table: torch.Tensor, wq: torch.Tensor, front: int, back: int
) -> torch.Tensor:
    """The padded pair input ``[B, N + front + back, N + front + back, C]`` (see ``pair_input.cu``); fp32 operands, ``bins`` int64, all contiguous and 16-byte aligned."""
    return _device_ext(base.device).forward(zi, zj, base, mask, bins, quat, table, wq, int(front), int(back))


def prebuild(target, rows):
    """The ``pair_input`` family's build (kernels/_prebuild.py): the target card's extension, once, when a requirements row needs it."""
    if rows and target.arch in _ARCH:
        yield functools.partial(ext, target.arch)
