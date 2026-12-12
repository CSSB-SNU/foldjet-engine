"""RFD4-Proteina's initial pair representation (upstream ``PairReprBuilder``) on the engine's H100 kernels (``kernels/rfd4_embed/cuda``).

``connect(builder)`` makes a built upstream ``PairReprBuilder`` compute its pair tensor ::

    z = adaln(ln_out(linear_out(mask * cat(pair features))) * mask, cond_factory(batch), mask)      # [B, N, N, H]

with one kernel forward and one backward (plus a small reduce), instead of building the dense [B, N, N, K] feature tensor. Every
pair feature upstream's ``FeatureFactory`` offers in pair mode here is one-hot (distance bins, bond orders, path lengths) or one
value per pair (flags, orderings, equality of per-token ids), so the Linear is a sum of a few of its weight columns. The
per-example conditioning (time embeddings, ``norm_cond``, ``to_gamma``, ``to_beta``: [B, ...] tensors) stays upstream's.
A call the kernels do not serve (not an H100, no bf16 autocast, a feature without a kernel form, a LayerNorm norm type) runs
upstream's ``forward``. The gradients land in upstream's own parameters.
"""

from __future__ import annotations

import torch

#: distance bin limits per (min, max, count, device): upstream's ``torch.linspace`` on that device, read once
_LIMITS: dict = {}


def _ops():
    from foldjet_engine.kernels.rfd4_embed.cuda import ops

    return ops


def _limits(lo: float, hi: float, count: int, device: torch.device) -> list[float]:
    key = (lo, hi, count, str(device))
    if key not in _LIMITS:
        _LIMITS[key] = torch.linspace(lo, hi, count, device=device).tolist()
    return _LIMITS[key]


def _features(factory: torch.nn.Module, batch: dict):
    """The kernel form of ``factory``'s pair features for ``batch``, or the name of the first feature without one."""
    from rfproteina.conditions import C_IDXGRP

    ops = _ops()
    sources, kinds, columns, widths, limits = [], [], [], [], []
    column = 0

    def add(source, kind, col, width):
        if source is None:
            return  # upstream's zeros: no contribution
        if not (source.is_cuda and source.is_contiguous()):
            raise LookupError("non-contiguous pair feature source")
        sources.append(source)
        kinds.append(kind)
        columns.append(col)
        widths.append(width)

    for creator in factory.feat_creators:
        name, width = type(creator).__name__, creator.get_dim()
        if name == "XtBBCAPairwiseDistancesPairFeat":
            coords = batch["x_t"]["bb_ca"]
            if limits:
                return name  # one set of bin limits per call
            limits = _limits(creator.min_dist, creator.max_dist, width - 1, coords.device)
            add(coords, ops.DIST, column, width)
        elif name == "CaCoorsNanometersPairwiseDistancesPairFeat" and "ca_coors_nm" in batch:
            if limits:
                return name
            limits = _limits(creator.min_dist, creator.max_dist, width - 1, batch["ca_coors_nm"].device)
            add(batch["ca_coors_nm"], ops.DIST, column, width)
        elif name in ("BondMaskPairFeat", "IsAromaticPairFeat", "CanonicalPolymerOrderingPairFeat"):
            key = {"BondMaskPairFeat": "bond_mask", "IsAromaticPairFeat": "is_aromatic"}.get(name, "canonical_polymer_ordering")
            add(batch.get(key), ops.VALUE, column, 1)
        elif name == "BondOrderPairFeat":
            add(batch.get("bond_order"), ops.ONEHOT, column, width)
        elif name == "TokenBondPathLengthPairFeat":
            add(batch["token_bond_path_length"], ops.ONEHOT, column, width)
        elif name in ("IndexGroupPairFeat", "MoleculeIdxPairFeat", "MoleculeEntityPairFeat"):
            key = {"IndexGroupPairFeat": C_IDXGRP.full_name, "MoleculeIdxPairFeat": "molecule_iid"}.get(name, "molecule_entity_id")
            add(batch[key], ops.EQUAL, column, 1)
        elif name == "NucleicSecondaryStructurePairFeat":
            if "na_ss_pair" in batch and "na_ss_pair_mask" in batch:
                add(batch["na_ss_pair"], ops.VALUE, column, 1)
                add(batch["na_ss_pair_mask"], ops.VALUE, column + 1, 1)
        else:
            return name
        column += width
    return ops.PairFeatures(sources, kinds, columns, widths, limits)


def _rms(norm: torch.nn.Module) -> bool:
    return isinstance(norm, torch.nn.RMSNorm)


def _eps(norm: torch.nn.Module) -> float:
    return norm.eps if norm.eps is not None else torch.finfo(torch.bfloat16).eps


def why_not(builder: torch.nn.Module) -> str | None:
    """None when :func:`connect` can serve ``builder`` (a built upstream ``PairReprBuilder``) at all, else the reason."""
    factory = getattr(builder, "init_repr_factory", None)
    if factory is None or getattr(factory, "ret_zero", True) or factory.mode != "pair":
        return "no pair features"
    if builder.cond_factory is None:
        return "no per-example conditioning"
    ada = builder.adaln
    if not (_rms(factory.ln_out) and factory.ln_out.weight is not None and _rms(ada.norm) and ada.norm.weight is None):
        return "RMSNorm norm type only"
    if not ada.preserve_dtype:
        return "AdaLN without preserve_dtype"
    if len(factory.feat_creators) > 16:
        return "more than 16 pair features"
    return None


def connect(builder: torch.nn.Module) -> bool:
    """Compute an upstream ``PairReprBuilder``'s pair tensor on the engine kernels; False if it is not served at all."""
    if why_not(builder) is not None:
        return False
    if getattr(builder, "_foldjet_upstream_forward", None) is not None:
        return True
    upstream = builder.forward
    factory, ada = builder.init_repr_factory, builder.adaln
    ops = _ops()

    def fallback(batch_nn: dict, reason: str) -> torch.Tensor:
        builder._foldjet_fallback = reason  # noqa: SLF001
        return upstream(batch_nn)

    def forward(batch_nn: dict) -> torch.Tensor:
        mask = batch_nn["padding_mask"]
        weight = factory.linear_out.weight
        if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return fallback(batch_nn, "no bf16 autocast")
        reason = ops.supported(weight, mask)
        if reason is not None:
            return fallback(batch_nn, reason)
        try:
            features = _features(factory, batch_nn)
        except LookupError as e:
            return fallback(batch_nn, str(e))
        if isinstance(features, str):
            return fallback(batch_nn, f"pair feature {features}")
        normed = ada.norm_cond(builder.cond_factory(batch_nn))
        gamma, beta = ada.to_gamma(normed), ada.to_beta(normed)
        if gamma.dim() != 2 or gamma.dtype != torch.bfloat16 or beta.dtype != torch.bfloat16:
            return fallback(batch_nn, f"gamma {tuple(gamma.shape)} {gamma.dtype} / beta {beta.dtype}")
        builder._foldjet_fallback = None  # noqa: SLF001
        return ops.pair_embed(weight, factory.ln_out.weight, gamma, beta, mask, features, _eps(factory.ln_out), _eps(ada.norm))

    builder.forward = forward
    builder._foldjet_upstream_forward = upstream  # noqa: SLF001
    return True
