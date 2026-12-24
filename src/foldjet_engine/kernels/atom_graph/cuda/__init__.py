"""CUDA K-nearest-neighbour search (``knn.cu``), any CUDA GPU."""

from __future__ import annotations

import functools
from pathlib import Path


@functools.lru_cache(maxsize=1)
def _ext():
    import torch

    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    major, minor = torch.cuda.get_device_capability()
    return load_extension(
        name=f"atom_knn_sm{major}{minor}_v3",
        sources=[str(Path(__file__).with_name("knn.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(f"{major}{minor}")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def knn(x, amask, bonded, k: int):
    return tuple(_ext().knn(x, amask, bonded, k))


@functools.lru_cache(maxsize=1)
def _pair_ext():
    import torch

    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    major, minor = torch.cuda.get_device_capability()
    return load_extension(
        name=f"atom_pair_sm{major}{minor}_v7",
        sources=[str(Path(__file__).with_name("pair.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes(f"{major}{minor}")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def pair_supported(x, nbr, bonded, excl, excl_sep, res, chain, seq, weights) -> bool:
    """H100 (sm90) only; K = 32 neighbours, 64 pair features, fp32 weights, int64 neighbour tables."""
    import torch

    if not (x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 9 and x.dtype == torch.float32):
        return False
    w1, _, w2, _, wr, _, seq_emb, sep_emb, _, _ = weights
    return (nbr.shape[-1] == 32 and nbr.dtype == torch.int64 and bonded.dtype == torch.int64 and excl.dtype == torch.int64
            and excl_sep.dtype == torch.int64 and res.dtype == chain.dtype == seq.dtype and res.dtype in (torch.int64, torch.int32)
            and tuple(w1.shape) == (64, 73) and tuple(w2.shape) == (64, 64) and tuple(wr.shape) == (64, 33)
            and seq_emb.shape[1] == 64 and sep_emb.shape[1] == 64 and all(w.dtype == torch.float32 for w in weights))


def atom_pair_features_cuda(x, x_in, obs, res, chain, seq, ref_xyz, ref_ok, bonded, excl, excl_sep, nbr, weights, *, clip: int):
    """Same contract as the Triton `atom_pair_features_fwd`: pair [B, P, K, 64] bf16."""
    import torch

    tensors = [x, x_in, ref_xyz, obs.view(torch.uint8), ref_ok.view(torch.uint8), res, chain, seq, bonded, excl, excl_sep, nbr, *weights]
    return _pair_ext().atom_pair([t.contiguous() for t in tensors], clip)


__all__ = ["knn", "atom_pair_features_cuda", "pair_supported"]
