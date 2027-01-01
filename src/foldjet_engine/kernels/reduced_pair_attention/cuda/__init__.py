"""The CUDA kernel of the pair prologue (``modules/reduced_pair_attention.py``, ``reduced_pair_attention.cu``): ONE source, built as ``reduced_pair_attention_sm90`` (H100, sm_90a),
``reduced_pair_attention_sm80`` (A100) and ``reduced_pair_attention_sm120`` / ``reduced_pair_attention_sm100``. Launched on torch's current stream (CUDA-graph capturable); built ahead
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
        name=f"reduced_pair_attention_{arch}",
        sources=[str(_dir / "reduced_pair_attention.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def _device_ext(device: torch.device):
    return ext({(8, 0): "sm80", (8, 6): "sm86", (12, 0): "sm120", (10, 0): "sm100"}.get(torch.cuda.get_device_capability(device), "sm90"))


def _forward_fake(q, kv, z, w, bias, mask, sc_qk, sc_b, inf):
    return z.new_empty(z.shape[0], z.shape[1], q.shape[2] * (q.shape[3] + z.shape[3]))


@opaque(fake=_forward_fake, name="reduced_pair_attention_cuda_forward")
def forward(q: torch.Tensor, kv: torch.Tensor, z: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor, sc_qk: float, sc_b: float, inf: float) -> torch.Tensor:
    """``[B, N, H * (C + Cz)]``: the value read-out then the pair read-out of the reduced IPA (fp32, contiguous, 16-byte aligned)."""
    return _device_ext(z.device).forward(q, kv, z, w, bias, mask, float(sc_qk), float(sc_b), float(inf))


def prebuild(target, rows):
    """The ``reduced_pair_attention`` family's build (kernels/_prebuild.py): the target card's extension, once, when a requirements row needs it."""
    if rows and target.arch in _ARCH:
        yield functools.partial(ext, target.arch)
