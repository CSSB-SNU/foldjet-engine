"""The hand-written CUDA kernels of invariant point attention (``modules/ipa.py``, ``ipa_attention.cu``): ONE source built as
``ipa_attention_sm90`` for the H100 (sm_90a). Launched on torch's current stream (CUDA-graph capturable); built ahead of time by the
prebuild (:func:`prebuild`), never at import.

H100 only: the structure module's widths (12 heads of 16 scalar channels and 4 query/key points) are small and the kernel's shape is the
one the card's L2 serves; the other cards run the portable ``triton`` backend, which is never deleted.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import opaque

_dir = Path(__file__).parent
_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name=f"ipa_attention_{arch}",
        sources=[str(_dir / "ipa_attention.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def ext(arch: str | None = None):
    """The extension of ``arch`` (``"sm90"`` or ``"sm86"``; defaults to the active device/build arch)."""
    return _ext_for(_default_arch() if arch is None else arch)


def _forward_fake(qf, kf, bias, maskf, w, d_hidden, scalar_weight, logit_scale):
    b, _, length, _ = qf.shape
    return torch.empty((b, length, length, bias.shape[-1]), dtype=torch.float32, device=qf.device)


def _backward_fake(attn, dattn, logit_scale):
    return torch.empty_like(attn, memory_format=torch.contiguous_format)


@opaque(fake=_forward_fake, name="ipa_attention_cuda_forward")
def forward(qf: torch.Tensor, kf: torch.Tensor, bias: torch.Tensor, maskf: torch.Tensor, w: torch.Tensor, d_hidden: int,
            scalar_weight: float, logit_scale: float) -> torch.Tensor:
    """``attn`` ``[B, Q, K, H]``: the fused logits and the softmax over the keys (see ``ipa_attention.cu``)."""
    return ext().forward(qf, kf, bias, maskf, w, int(d_hidden), float(scalar_weight), float(logit_scale))


@opaque(fake=_backward_fake, name="ipa_attention_cuda_backward")
def backward(attn: torch.Tensor, dattn: torch.Tensor, logit_scale: float) -> torch.Tensor:
    """``logit_scale * attn * (d_attn - sum_k attn d_attn)``: the gradient of the scaled logits."""
    return ext().backward(attn, dattn, float(logit_scale))


def prebuild(target):
    """The build of the ``ipa`` family (kernels/_prebuild.py): the H100 extensions (attention and the fused read-out / projection side), once,
    when a requirements row of the module that launches them needs it. The family has no requirements_kernel.csv row of its own, so the
    rows are the module's: ``InvariantPointAttention`` in requirements_module.csv (``requirement_dims``)."""
    from foldjet_engine.kernels._prebuild import requirement_dims

    if target.arch in _ARCH and requirement_dims("InvariantPointAttention"):
        yield functools.partial(ext, target.arch)
        yield functools.partial(fused_ext, target.arch)


@functools.lru_cache(maxsize=None)
def _fused_ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name=f"ipa_tc_{arch}",
        sources=[str(_dir / "ipa_tc.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(_ARCH[arch])],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def fused_ext(arch: str | None = None):
    """The fused read-out / projection-side extension of ``arch`` (``ipa_tc.cu``; ``"sm90"`` or ``"sm86"``)."""
    return _fused_ext_for(_default_arch() if arch is None else arch)
