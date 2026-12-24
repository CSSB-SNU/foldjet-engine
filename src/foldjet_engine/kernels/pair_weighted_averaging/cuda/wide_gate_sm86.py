"""RTX A5000 / A6000 (sm_86): the BIG-width MSAPairWeightedAveraging inference contraction and gate in one kernel (``sm80/wide_gate_sm86.cu``, L = 128):
u = sigmoid(g) * (w v) from the natural [v | g] projection, in place of the head-major copy of v, the CUTLASS contraction and the gate pass.
Used by ``integrations/pwa_wide_sm80`` on the sm_86 cards only."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_dir = Path(__file__).parent / "sm80"
#: the length the kernel is built for (w [128, 128] per head is held in registers)
LENGTH = 128
#: MSA rows a CTA walks (the CTAs: 8 heads x S / SPB)
SPB = 8


@functools.lru_cache(maxsize=1)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="pwa_wide_gate_sm86",
        sources=[str(_dir / "wide_gate_sm86.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86"],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )


def contract_gate(w: torch.Tensor, vg: torch.Tensor, gcol: int, depth: int, spb: int = SPB) -> torch.Tensor:
    """w [8, 128, 128] bf16, vg [S 128, gcol + 256 or more] bf16 ([v | g], g at gcol) -> u [S 128, 256] bf16 = sigmoid(g) (w v)."""
    u = torch.empty(depth * LENGTH, 256, device=w.device, dtype=torch.bfloat16)
    ext().contract_gate(w, vg, gcol, u, depth, spb)
    return u
