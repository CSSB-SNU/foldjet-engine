"""CUDA neighbour-list attention (``nbr_attn.cu``): one warp per atom, K = 32 neighbours, 8 heads x 32 channels, 64 pair features, 16 pair
values per head (the RefineNet / NbrBlock shapes), bf16 q / k / v, bf16 or fp32 pair features, fp32 accumulation, o and op in bf16."""

from __future__ import annotations

import functools
from pathlib import Path

K, HEADS, HD, DP, PV = 32, 8, 256, 64, 128


@functools.lru_cache(maxsize=1)
def _ext():
    import torch

    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    major, minor = torch.cuda.get_device_capability()
    return load_extension(
        name=f"nbr_attn_sm{major}{minor}_v3",
        sources=[str(Path(__file__).with_name("nbr_attn.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", "--use_fast_math", *gencodes(f"{major}{minor}")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def supported(q, nbr, pair, w_bias, w_value) -> bool:
    import torch

    return (q.is_cuda and q.dtype == torch.bfloat16 and q.shape[-1] == HD and nbr.shape[-1] == K and pair.shape[-1] == DP
            and tuple(w_bias.shape) == (HEADS, DP) and tuple(w_value.shape) == (PV, DP) and pair.dtype in (torch.bfloat16, torch.float32)
            and w_bias.dtype == w_value.dtype and w_bias.dtype in (torch.bfloat16, torch.float32))


def neighbor_attention_cuda(q, k, v, nbr, valid, pair, w_bias, w_value):
    """q, k, v [rows, 256] bf16; nbr [N, 32] int64 rows of k / v; valid [N, 32] bool; pair [N, 32, 64]; w_bias [8, 64]; w_value [128, 64].
    Returns o [N, 256], op [N, 128] in bf16 (same contract as the Triton ``neighbor_attention_fwd``)."""
    o, op = _ext().neighbor_attention(q, k, v, nbr, valid, pair, w_bias, w_value, (HD // HEADS) ** -0.5)
    return o, op


__all__ = ["neighbor_attention_cuda", "supported"]
