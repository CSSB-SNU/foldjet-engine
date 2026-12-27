"""The token DiT's q|k|v|g, out and squeeze GEMMs on sm_90a (``gemm_bf16_persist_sm90.cu``: colabfold-cuda's DiT GEMM tile forms re-instantiated in
bf16, f32 accumulate, one rounding; device bodies in ``denoisegemm_bf16_cf.cuh``).

The tile table (which form serves which row count) and the fall-back to cuBLAS live in ``dit_gemm_route.py``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from foldjet_engine.kernels._device import num_sms

_dir = str(Path(__file__).parent)

#: variant ids of ``gemm_bf16_persist_sm90.cu``: 0 = 64 x 128 (1 warpgroup), 1 = 192 x 96 (3 warpgroups), 2 = 192 x 192 persistent
ZY1W, ZY192, WS192 = 0, 1, 2


def perm32(w: torch.Tensor) -> torch.Tensor:
    """``w`` [N, K] (N a multiple of 32) with every 32-row block permuted for the kernels; a contiguous copy."""
    n, k = w.shape
    r = torch.arange(32, device=w.device)  # (capture-safe: no host copy)
    idx = ((r & 6) << 2) | ((r >> 3) << 1) | (r & 1)
    return w.view(n // 32, 32, k).index_select(1, idx).reshape(n, k).contiguous()




def supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype is torch.bfloat16
        and w.dtype is torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.shape[1] == x.shape[1]
        and x.shape[1] in (768, 1536)
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


class DitGemm:
    """The loaded extension of one device; ``__call__(x, wp, out, bias, variant)`` with ``wp`` = ``perm32(W)``."""

    def __init__(self, device_index: int):
        from ..._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

        ensure_cuda_home()
        self.ext = load_extension(
            name="gemm_bf16_persist_sm90",
            sources=[str(Path(_dir) / "gemm_bf16_persist_sm90.cu")],
            extra_cuda_cflags=[
                *host_flags(),
                "-O3",
                "-std=c++17",
                *gencodes("90a"),
                "--expt-relaxed-constexpr",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            ],
            extra_cflags=["-std=c++17"],
            verbose=False,
        )
        self.nsm = num_sms(device_index)

    def __call__(self, x, wp, out, bias, variant: int, pdl: bool = False):
        self.ext.gemm_bf16(x, wp, out, bias, variant, self.nsm, pdl)
        return out


__all__ = ["DitGemm", "perm32", "supported", "ZY1W", "ZY192", "WS192"]
