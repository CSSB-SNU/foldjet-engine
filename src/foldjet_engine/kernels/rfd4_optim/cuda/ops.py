"""Fused GroupedMuon step pieces on H100 (``optim.cu``): see the file header for the arithmetic."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_dir = Path(__file__).parent


@functools.lru_cache(maxsize=None)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name="rfd4_optim_sm90", sources=[str(_dir / "optim.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes("90a"), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def supported(parameters: list[torch.Tensor]) -> str | None:
    """None when the fused Muon pieces serve these same-shape parameters, else the reason."""
    p0 = parameters[0]
    if not (p0.is_cuda and torch.cuda.get_device_capability(p0.device) == (9, 0)):
        return "H100 (sm_90) only"
    for p in parameters:
        if p.dtype != torch.float32 or p.dim() != 2 or not p.is_contiguous() or p.numel() % 4 or p.data_ptr() % 16:
            return "fp32 contiguous 2-D parameters, numel % 4 == 0, 16-byte aligned"
    return None


def pointers(tensors: list[torch.Tensor]) -> torch.Tensor:
    """The device table of the tensors' addresses (their storage must stay where it is)."""
    return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device=tensors[0].device)


def muon_prep(grads, buffers, out, momentum, nesterov, on, factor, zero=True):
    ext().muon_prep(grads, buffers, out, float(momentum), float(1 - momentum), bool(nesterov), on, factor, bool(zero))


def muon_apply(params, orth, shape, transposed, on, rate, weight_decay, ratio):
    ext().muon_apply(params, orth, shape[0], shape[1], bool(transposed), on, rate, float(weight_decay), float(ratio))
