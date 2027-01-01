"""Fused optimizer passes on H100 (``optim.cu``): see the file header for the arithmetic."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_dir = Path(__file__).parent
CHUNK = 4096  # elements per block of the Adam kernel (ADAM_CHUNK in optim.cu)


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name=f"rfd4_optim_{arch}", sources=[str(_dir / "optim.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"], extra_ldflags=["-lcublasLt"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def supported(parameters: list[torch.Tensor]) -> str | None:
    """None when the fused Muon pieces serve these same-shape parameters, else the reason."""
    p0 = parameters[0]
    if not (p0.is_cuda and torch.cuda.get_device_capability(p0.device) in ((9, 0), (8, 6))):
        return "H100 (sm_90) or Ampere (sm_86) only"
    for p in parameters:
        if p.dtype != torch.float32 or p.dim() != 2 or not p.is_contiguous() or p.numel() % 4 or p.data_ptr() % 16:
            return "fp32 contiguous 2-D parameters, numel % 4 == 0, 16-byte aligned"
    return None


def adam_supported(tensors: list[torch.Tensor]) -> str | None:
    """None when :func:`adam` serves these tensors (fp32, contiguous, on H100 / sm_86)."""
    if not (tensors[0].is_cuda and torch.cuda.get_device_capability(tensors[0].device) in ((9, 0), (8, 6))):
        return "H100 (sm_90) or Ampere (sm_86) only"
    if any(t.dtype != torch.float32 or not t.is_contiguous() for t in tensors):
        return "fp32 contiguous tensors only"
    return None


def pointers(tensors: list[torch.Tensor]) -> torch.Tensor:
    """The device table of the tensors' addresses (their storage must stay where it is)."""
    return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device=tensors[0].device)


def muon_prep(grads, buffers, out, part, momentum, nesterov, on, factor, zero=True):
    ext().muon_prep(grads, buffers, out, part, float(momentum), float(1 - momentum), bool(nesterov), on, factor, bool(zero))


def partials(out: torch.Tensor) -> torch.Tensor:
    """The buffer of ``muon_prep``'s per-block sums of squares for the stack ``out`` [B, M, N]."""
    n4 = out[0].numel() // 4
    return torch.empty(out.shape[0], (n4 + 255) // 256, device=out.device, dtype=torch.float32)


def ns_norm(out, part, eps):
    ext().ns_norm(out, part, torch.empty(out.shape[0], device=out.device, dtype=torch.float32), float(eps))


def muon_apply(params, orth, shape, transposed, on, rate, weight_decay, ratio, ema=None, ema_weight=0.0):
    """``ema``: the address table of the parameters' EMA averages (same order), updated as lerp(average, new p, ema_weight)."""
    ext().muon_apply(params, orth, shape[0], shape[1], bool(transposed), on, rate, float(weight_decay), float(ratio), _table(ema, params),
                     float(ema_weight))


class AdamTable:
    """Address and chunk tables of one Adam bucket (tensors with one step count)."""

    def __init__(self, params, grads, firsts, seconds, emas=None):
        dev = params[0].device
        self.p, self.g, self.m, self.v = (pointers(t) for t in (params, grads, firsts, seconds))
        sizes = [p.numel() for p in params]
        self.sizes = torch.tensor(sizes, dtype=torch.int64, device=dev)
        starts = [0]
        for n in sizes:
            starts.append(starts[-1] + -(-n // CHUNK))
        self.starts = torch.tensor(starts, dtype=torch.int32, device=dev)
        self.blocks = starts[-1]
        #: the EMA averages of the parameters (same order), updated by adam(..., ema_weight)
        self.e = pointers(emas) if emas else torch.empty(0, dtype=torch.int64, device=dev)


def adam(table: AdamTable, on, factor, rate, count, beta1, beta2, eps, ema_weight=0.0):
    ext().adam(table.p, table.g, table.m, table.v, table.sizes, table.starts, table.blocks, on, factor, rate, count, float(beta1), float(beta2),
               float(eps), table.e, float(ema_weight))


def _table(ema, params: torch.Tensor) -> torch.Tensor:
    """An EMA address table (a tensor from :func:`pointers`), or the empty table: no EMA."""
    if ema is None:
        return torch.empty(0, dtype=torch.int64, device=params.device)
    if ema.numel() != params.numel():
        msg = "one EMA average per parameter"
        raise ValueError(msg)
    return ema


def gemm_beta(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, alpha: float = 1.0, beta: float = 1.0) -> torch.Tensor:
    """``torch.baddbmm(c, a, b, beta=beta, alpha=alpha)`` (bf16 stacks, fp32 accumulation and epilogue) into a new tensor, reading c in
    place of the copy of c into the result that ``torch.baddbmm`` makes before its GEMM. a / b: views with unit-stride rows or columns."""
    out = torch.empty((a.shape[0], a.shape[1], b.shape[2]), dtype=torch.bfloat16, device=a.device)
    ext().gemm_beta(a, b, c.contiguous(), out, float(alpha), float(beta))
    return out
