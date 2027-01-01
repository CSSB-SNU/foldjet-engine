"""K-nearest-neighbour graph of atoms and the features of its pairs (forward only; training keeps the model's torch code)."""

from __future__ import annotations

import torch


@torch.compiler.disable
def knn_graph(x, amask, bonded, k: int):
    """x [B, P, 3] fp32; amask [B, P] bool; bonded [B, P, M] int64 (-1 = none). Returns (nbr [B, P, k] int64, valid [B, P, k]):
    the k nearest atoms of the same sample, bonded ones always among them. Order is arbitrary."""
    from foldjet_engine.kernels.atom_graph.cuda import knn

    return knn(x.contiguous(), amask.contiguous(), bonded.contiguous(), min(k, x.shape[1]))


def atom_pair_features(*args, backend: str = "auto", **kwargs):
    """backend "auto": the CUDA kernel on H100 (sm90) and Ampere (sm86) for the K = 32 / 64-feature shapes, else Triton; "cuda" / "triton" force one."""
    if backend in ("auto", "cuda"):
        from foldjet_engine.kernels.atom_graph.cuda import pair_supported

        x, nbr, bonded, excl, excl_sep, res, chain, seq = args[0], args[11], args[8], args[9], args[10], args[3], args[4], args[5]
        if pair_supported(x, nbr, bonded, excl, excl_sep, res, chain, seq, args[12]):
            return _pair_cuda(*args, **kwargs)
    from foldjet_engine.kernels.atom_graph.triton import atom_pair_features_fwd

    return atom_pair_features_fwd(*args, **kwargs)


@torch.compiler.disable
def _pair_cuda(*args, **kwargs):
    from foldjet_engine.kernels.atom_graph.cuda import atom_pair_features_cuda

    return atom_pair_features_cuda(*args, **kwargs)
