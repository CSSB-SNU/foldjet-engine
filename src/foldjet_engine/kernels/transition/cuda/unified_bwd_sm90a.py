"""Breakthrough A: Zero-Redundant-Recompute Unified H100 (sm_90a) Transition Backward
(D=128, H=512, pure BF16).

Exposes the exact same ``_bwd_launch(dy, x, xn, rstd, c1, gamma, wa, wb, ws, fp32_dw=False)``
signature as ``fused_sm90a.py``.

Environment switches:
  - ``FJE_UNIFIED_BWD_DXN_MODE``:
      ``4`` (default): Hopper TMA ``cp.reduce.async.bulk.tensor.2d`` BF16 (1.20x faster at L=768, 1.14x at L=384).
      ``1``: Hopper TMA ``cp.reduce.async.bulk.tensor.2d`` FP32 (identical FP64 error to ``fused_sm90a``).
  - ``FJE_UNIFIED_BWD_REPL``: replica count per hidden slice (default ``16`` -> 128 unified CTAs).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

from ..._compile import opaque
from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

_dir = Path(__file__).parent


def _is_fake(*tensors) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return any(isinstance(t, FakeTensor) for t in tensors)


@functools.lru_cache(maxsize=16)
def _ext(dxn_mode: int = 4, repl: int = 16):
    ensure_cuda_home()
    return load_extension(
        name=f"transition_bwd_unified_sm90a_m{dxn_mode}_r{repl}_v6",
        sources=[str(_dir / "transition_bwd_unified_sm90a.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            f"-I{_dir / 'anthropic_v5'}",
            f"-DDXN_MODE={dxn_mode}",
            f"-DUNIFIED_REPL={repl}",
            "-DSIGMOID_TANH=1",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def _bwd_launch_fake(dy, x, xn, rstd, c1, gamma, wa, wb, ws, fp32_dw=False):
    return (
        torch.empty_like(x),
        torch.empty_like(gamma),
        torch.empty_like(gamma),
        *(torch.empty(w.shape, device=w.device, dtype=torch.float32 if fp32_dw else w.dtype) for w in (wa, wb, ws)),
    )


@opaque(fake=_bwd_launch_fake, name="transition_bwd_unified_sm90a")
def _bwd_launch(
    dy: torch.Tensor,
    x: torch.Tensor,
    xn: torch.Tensor,
    rstd: torch.Tensor,
    c1: torch.Tensor,
    gamma: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    ws: torch.Tensor,
    fp32_dw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (dx, dgamma, dbeta, dWa, dWb, dWs); ``dx`` already carries the residual branch."""
    if _is_fake(dy, x):
        return _bwd_launch_fake(dy, x, xn, rstd, c1, gamma, wa, wb, ws, fp32_dw)
    dxn_mode = int(os.environ.get("FJE_UNIFIED_BWD_DXN_MODE", "4"))
    repl = int(os.environ.get("FJE_UNIFIED_BWD_REPL", "16"))
    return tuple(_ext(dxn_mode, repl).transition_bwd_unified_sm90a(dy, x, xn, rstd, c1, gamma, wa, wb, ws, fp32_dw))
