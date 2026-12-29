"""RFD4-Proteina's per-token features (upstream ``FeatureFactory`` in seq mode) and conditioning ``Transition`` on the engine's
H100 kernels (``kernels/rfd4_seqfeat/cuda``).

Upstream builds every per-token feature on the GPU at every step (a few elementwise kernels per feature, the casts, the concat
and the mask: ~300 kernels forward, ~90 backward), although most of them depend on the data only. Here:

* :func:`host_inputs` runs upstream's own creators of the data-only features on the host batch (before it goes to the GPU), in
  bf16 and in their final columns, and the embedding row indices; the batch carries them as two extra tensors per factory;
* the connected factory (:func:`connect`) writes the whole feature row in one kernel (the host columns, the noisy coordinates /
  latents / aligned chirality, the time embeddings, the recycle one-hot, the embedding rows) and projects it with one GEMM;
  backward: the weight gradient GEMM, one GEMM for the feature gradients and one kernel for the embedding tables;
* a connected ``Transition`` (:func:`connect_transition`) is GEMM, SwiGLU (masked), GEMM.

A batch without the host tensors, a creator without a kernel form, no bf16 autocast or not an H100: upstream's ``forward``.
The gradients land in upstream's own parameters.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator

import torch

#: creators whose output depends on the batch data only (upstream computes them on the host, see host_inputs)
_HOST = frozenset({
    "SequenceProbabilitiesSeqFeat", "ConditionalAtom37NanometersCoorsSeqFeat", "RasaBinnedSeqFeat", "ModernizedHydrogenBondSeqFeat",
    "PiStackingSeqFeat", "PiCationSeqFeat", "SaltBridgeSeqFeat", "HydrophobicSeqFeat", "MetalCoordinationSeqFeat",
    "HotspotSeqFeat", "NucleicSecondaryStructureStateSeqFeat", "ChainCentroidXyzSeqFeat",
})
#: creators returning a GPU tensor at call time (no kernel of their own when read from the batch or hosted)
#: ``CoordGroupSeqFeat`` relabels the coordinate groups by a ``torch.randperm`` on the GPU at every step: made on the host, it would
#: draw from the CPU generator and leave the CUDA one where upstream does not (every later noise draw would differ). The host gives
#: its group ranks and group count (:func:`host_inputs`, :func:`group_counts`); the GPU draws upstream's permutation
_DENSE = frozenset({"XtBBCASeqFeat", "XtLocalLatentsSeqFeat", "CoordGroupSeqFeat"})
#: per factory name: the batch keys of its host tensors
_KEYS = {}
#: batch key of the coordinate-group ranks (int32 [B, N, 37], -1: unknown coordinates) and of its group count (an int, never moved to
#: the GPU: see group_counts)
_GROUP_RANKS = "_foldjet_seqfeat_coord_group_ranks"
_GROUP_COUNT = "_foldjet_count_coord_groups"
#: the group counts of the batch being run (group_counts)
_COUNTS: list = [None]


def _ops():
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    return ops


def _aligned(creator: torch.nn.Module) -> bool:
    """Chirality / internal coordinates aligned to the noisy state: computed on the GPU (upstream's code), read as a dense source."""
    return bool(getattr(creator, "noise_align", False) or getattr(creator, "translate", False))


def _tables(creator: torch.nn.Module) -> list[torch.nn.Embedding]:
    name = type(creator).__name__
    if name == "TokenTypeSeqFeat":
        return [creator.embedding]
    if name == "SecondaryStructureSeqFeat":
        return [creator.ss_embedding]
    if name in ("AtomChargeSeqFeat", "AtomicElementSeqFeat"):
        return [creator.embedding]
    if name == "FoldEmbeddingSeqFeat":
        return [creator.embedding_C, creator.embedding_A, creator.embedding_T]
    return []


def plan(factory: torch.nn.Module) -> list[tuple] | str:
    """Per creator (kind, column, width, creator), kind in host / dense / emb / time / one; or the first creator without a form."""
    if getattr(factory, "ret_zero", True) or factory.mode != "seq" or getattr(factory, "compact", False):
        return "not a seq FeatureFactory"
    if not isinstance(factory.ln_out, torch.nn.Identity) or factory.linear_out.bias is not None:
        return "ln_out / Linear bias"
    out, column = [], 0
    for creator in factory.feat_creators:
        name, width = type(creator).__name__, creator.get_dim()
        if name in _HOST or (name in ("ChiralitySeqFeat", "ConditionalAtom37NanometersInternalCoorsSeqFeat") and not _aligned(creator)):
            kind = "host"
        elif name in _DENSE or name in ("ChiralitySeqFeat", "ConditionalAtom37NanometersInternalCoorsSeqFeat"):
            kind = "dense"
        elif _tables(creator):
            kind = "emb"
            if any(t.embedding_dim > 64 for t in _tables(creator)):
                return f"{name}: embedding width over 64"
        elif name == "TimeEmbeddingBatchFeat":
            kind = "time"
        elif name == "RecycleRemainingBatchFeat":
            kind = "one"
        else:
            return name
        out.append((kind, column, width, creator))
        column += width
    return out


def _indices(creator: torch.nn.Module, batch: dict, mask: torch.Tensor) -> list[torch.Tensor]:
    """The embedding rows of ``creator`` (one [B, N] long tensor per table; -1: a zero row), with upstream's range checks."""
    from rfproteina.nn import feature_factory as ff

    name = type(creator).__name__
    b, n = mask.shape
    none = torch.full((b, n), -1, dtype=torch.long)

    def checked(idx: torch.Tensor, size: int, what: str) -> torch.Tensor:
        bad = (idx < 0) | (idx >= size)
        if bool((bad & mask).any()):
            msg = f"{what}: indices outside 0..{size - 1}: {idx[bad & mask].tolist()[:20]}"
            raise ValueError(msg)
        return idx

    if name == "TokenTypeSeqFeat":
        return [checked(batch["token_type"].long(), creator.embedding.num_embeddings, name)]
    if name == "SecondaryStructureSeqFeat":
        if ff.C_SEC.full_name not in batch:
            return [none]
        return [checked(batch[ff.C_SEC.full_name].long(), 4, name)]
    if name == "AtomChargeSeqFeat":
        if "charge" not in batch or "token_type" not in batch:
            return [none]
        idx = (batch["charge"][:, :, 1].long() + creator._CHARGE_OFFSET).clamp(0, creator._NUM_CLASSES - 1)  # noqa: SLF001
        return [torch.where(batch["token_type"] == ff.TokenType.ATOMIZED, idx, none)]
    if name == "AtomicElementSeqFeat":
        if "element" not in batch or "token_type" not in batch:
            return [none]
        idx = batch["element"][:, :, 1].long().clamp(0, creator.max_atomic_num - 1)
        return [torch.where(batch["token_type"] == ff.TokenType.ATOMIZED, idx, none)]
    if name == "FoldEmbeddingSeqFeat":
        codes = batch[ff.C_CATH.full_name].long() + 1
        return [checked(codes[:, :, i], t.num_embeddings, name) for i, t in enumerate(_tables(creator))]
    raise LookupError(name)


def host_inputs(network: torch.nn.Module, batch: dict) -> dict:
    """The host tensors of the connected factories of ``network`` for a host (CPU) ``batch``: {key: tensor}; {} when there are none
    (or a creator cannot run on the host batch: the factory then runs upstream's forward on the GPU)."""
    out = {}
    groups = False
    for factory in network.modules():
        spec = factory.__dict__.get("_foldjet_seqfeat")
        if spec is None:
            continue
        name, entries, kp = spec
        groups |= any(type(creator).__name__ == "CoordGroupSeqFeat" for *_, creator in entries)
        try:
            out.update(_host(name, entries, kp, batch))
        except (KeyError, LookupError, OSError):
            continue
    if groups:
        out.update(_group_ranks(batch))
    return out


@torch.no_grad()
def _group_ranks(batch: dict) -> dict:
    """Upstream ``CoordGroupSeqFeat``'s ``torch.unique(..., return_inverse=True)`` on the host batch: {ranks key: int32 ranks (-1 where
    the coordinates are unknown), count key: number of groups (an int)}; {} without coordinate groups."""
    from rfproteina.nn import feature_factory as ff

    key = ff.C_CRDGRP.full_name
    if key not in batch or not isinstance(batch[key], torch.Tensor) or batch[key].is_cuda:
        return {}
    group = batch[key].long()
    known = group != ff.C_CRDGRP.UNKNOWN_COORDS
    unique, inverse = torch.unique(group[known], return_inverse=True)
    ranks = torch.full(group.shape, -1, dtype=torch.int32)
    ranks[known] = inverse.to(torch.int32)
    return {_GROUP_RANKS: ranks, _GROUP_COUNT: int(unique.numel())}


@contextlib.contextmanager
def group_counts(counts: dict | None) -> Iterator[None]:
    """While the network runs one batch: the ints :func:`host_inputs` returned for it (the caller keeps them on the host: moved to the
    GPU, a count would cost a synchronization to read)."""
    previous, _COUNTS[0] = _COUNTS[0], counts
    try:
        yield
    finally:
        _COUNTS[0] = previous


def _connect_coord_group(creator: torch.nn.Module) -> None:
    """``CoordGroupSeqFeat`` from the host's group ranks: upstream's ``torch.randperm`` (same generator, same length: same draw, same
    values) and one gather, without the ``unique`` and the masked writes that wait for the GPU. Upstream's code without the ranks."""
    if getattr(creator, "_foldjet_upstream_forward", None) is not None:
        return
    from rfproteina.nn import feature_factory as ff

    upstream, unknown = creator.forward, float(ff.C_CRDGRP.UNKNOWN_COORDS)

    def forward(batch: dict) -> torch.Tensor:
        counts = _COUNTS[0]
        ranks = batch[_GROUP_RANKS] if _GROUP_RANKS in batch else None
        if counts is None or _GROUP_COUNT not in counts or ranks is None or not ranks.is_cuda:
            return upstream(batch)
        k = counts[_GROUP_COUNT]
        if k == 0:
            torch.randperm(0, device=ranks.device)  # upstream's (empty) draw
            return torch.full(ranks.shape, unknown, device=ranks.device)
        perm = torch.randperm(k, device=ranks.device)
        known = ranks >= 0
        return torch.where(known, perm[ranks.clamp_min(0).long()].float(), unknown)

    creator.forward = forward
    creator._foldjet_upstream_forward = upstream  # noqa: SLF001


@torch.no_grad()
def _host(name: str, entries: list, kp: int, batch: dict) -> dict:
    mask = batch["padding_mask"].bool()
    b, n = mask.shape
    keys = _KEYS[name]
    out = {}
    if any(kind == "host" for kind, *_ in entries):
        row = torch.zeros(b, n, kp, dtype=torch.bfloat16)
        for kind, col, width, creator in entries:
            if kind == "host":
                feature = creator(batch)
                if feature.dim() == 2:
                    feature = feature[:, None, :].expand(b, n, width)
                row[:, :, col : col + width] = feature.to(torch.bfloat16)
        row *= mask[..., None]
        out[keys[0]] = row
    idx = [i for kind, _c, _w, creator in entries if kind == "emb" for i in _indices(creator, batch, mask)]
    if idx:
        idx = torch.stack(idx, dim=-1)
        out[keys[1]] = torch.where(mask[..., None], idx, -1).to(torch.int32)
    return out


def connect(factory: torch.nn.Module, name: str) -> bool:
    """Run a seq ``FeatureFactory`` on the engine kernels when the batch carries its host tensors (:func:`host_inputs`)."""
    entries = plan(factory)
    if isinstance(entries, str):
        factory._foldjet_fallback = entries  # noqa: SLF001
        return False
    if getattr(factory, "_foldjet_upstream_forward", None) is not None:
        return True
    ops = _ops()
    upstream = factory.forward
    kp = ops.padded(factory.linear_out.in_features)
    _KEYS[name] = (f"_foldjet_seqfeat_{name}_row", f"_foldjet_seqfeat_{name}_idx")
    row_key, idx_key = _KEYS[name]
    needs_row = any(kind == "host" for kind, *_ in entries)
    needs_idx = any(kind == "emb" for kind, *_ in entries)

    def fallback(batch: dict, reason: str) -> torch.Tensor:
        factory._foldjet_fallback = reason  # noqa: SLF001
        return upstream(batch)

    def forward(batch: dict) -> torch.Tensor:
        mask = batch["padding_mask"]
        if (needs_row and row_key not in batch) or (needs_idx and idx_key not in batch):
            return fallback(batch, "no host tensors in the batch")
        if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return fallback(batch, "no bf16 autocast")
        reason = ops.supported(mask.device)
        if reason is not None or mask.dtype != torch.bool:
            return fallback(batch, reason or "mask dtype")
        b, n = mask.shape
        rows = b * n
        srcs, kinds, cols, widths, aux, divs, fs, gs = [], [], [], [], [], [], [], []
        emb, tables, e = [], [], 0

        def seg(src, kind, col, width, a=0, div=1, f=0.0, g=0.0):  # noqa: ANN001, ANN202
            srcs.append(src); kinds.append(kind); cols.append(col); widths.append(width); aux.append(a); divs.append(div)
            fs.append(f); gs.append(g)

        for kind, col, width, creator in entries:
            if kind == "dense":
                v = creator(batch).float().contiguous()
                if v.shape[:2] == (b, n) and v.numel() == rows * width:
                    seg(v, ops.DENSE, col, width)
                elif v.shape == (b, width):
                    seg(v, ops.DENSE, col, width, div=n)
                else:
                    return fallback(batch, f"{type(creator).__name__} shape {tuple(v.shape)}")
            elif kind == "emb":
                for table in _tables(creator):
                    emb.append((len(srcs), -1 if table.padding_idx is None else int(table.padding_idx)))
                    tables.append(table.weight)
                    seg(None, ops.EMB, col, table.embedding_dim, a=e)
                    col += table.embedding_dim
                    e += 1
            elif kind == "time":
                t = batch["t"][creator.data_mode_use].float().contiguous()
                half = width // 2
                maxpos = 2000
                g = -float(torch.tensor(math.log(maxpos) / (half - 1), dtype=torch.float32)) if half > 1 else 0.0
                seg(t, ops.TIME, col, width, div=n, f=float(maxpos), g=g)
            elif kind == "one":
                remaining = batch.get("recycle_remaining")
                if remaining is not None:
                    seg(None, ops.ONE, col, width, a=min(int(remaining), width - 1))
        segs = ops.Segments(srcs, kinds, cols, widths, aux, divs, fs, gs)
        base = batch[row_key].reshape(rows, kp) if needs_row else None
        idx = batch[idx_key].reshape(rows, -1) if needs_idx else None
        factory._foldjet_fallback = None  # noqa: SLF001
        y = ops.feature_rows(factory.linear_out.weight, base, mask.reshape(rows), idx, segs, tuple(emb), tables)
        return y.view(b, n, -1)

    factory.forward = forward
    factory._foldjet_upstream_forward = upstream  # noqa: SLF001
    factory.__dict__["_foldjet_seqfeat"] = (name, entries, kp)
    for kind, _c, _w, creator in entries:
        if kind == "host":
            creator._foldjet_on_host = True  # noqa: SLF001 - FoldJet's graph runner then leaves it to the host
        elif kind == "dense" and type(creator).__name__ == "ChiralitySeqFeat":
            _connect_chirality(creator)
        elif kind == "dense" and type(creator).__name__ == "CoordGroupSeqFeat":
            _connect_coord_group(creator)
    return True


def _connect_chirality(creator: torch.nn.Module) -> None:
    """An aligned ``ChiralitySeqFeat`` on the engine's ``align_chirality`` kernel (no host round trip: it may run inside a CUDA graph,
    ``_foldjet_graph_safe``); upstream's code for a batch the kernel does not serve."""
    if getattr(creator, "_foldjet_graph_safe", False):
        return
    upstream = creator.forward
    rotate, translate = bool(getattr(creator, "noise_align", False)), bool(getattr(creator, "translate", False))

    def forward(batch: dict) -> torch.Tensor:
        def get(d, key):  # noqa: ANN001, ANN202 - the batch may be a dict-like dataclass without .get
            return d[key] if d is not None and key in d else None

        chir, frames, owners = get(batch, "chirality"), get(batch, "chiral_frame_atoms"), get(batch, "chiral_slot_owner")
        valid, xt = get(batch, "padding_mask"), get(get(batch, "x_t"), "bb_ca")
        if (chir is None or frames is None or owners is None or valid is None or xt is None or not chir.is_cuda or _ops().supported(chir.device)
                or frames.dtype != torch.int64 or owners.dtype != torch.int64 or valid.dtype != torch.bool or frames.dim() != 4
                or frames.shape[-1] > 8 or chir.dim() != 3 or chir.shape[-1] != 3 * frames.shape[2]):
            return upstream(batch)
        return _ops().align_chirality(chir.float().contiguous(), xt.float().contiguous(), valid.contiguous(), frames.contiguous(),
                                      owners.contiguous(), rotate, translate)

    creator.forward = forward
    creator._foldjet_upstream_forward = upstream  # noqa: SLF001
    creator._foldjet_graph_safe = True  # noqa: SLF001 - FoldJet's graph runner may then leave it inside the graph


def connect_transition(module: torch.nn.Module) -> bool:
    """Run an upstream ``Transition`` (no LayerNorm) as GEMM, masked SwiGLU, GEMM on the engine."""
    if getattr(module, "use_layer_norm", True) or getattr(module, "_foldjet_upstream_forward", None) is not None:
        return getattr(module, "_foldjet_upstream_forward", None) is not None
    lin1, lin2 = module.swish_linear[0], module.linear_out
    if lin1.bias is not None or lin2.bias is not None or (lin1.out_features // 2) % 8:
        return False
    ops = _ops()
    upstream = module.forward

    def forward(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16 or x.dtype != torch.bfloat16
                or mask.dtype != torch.bool or ops.supported(x.device) is not None):
            return upstream(x, mask)
        shape = x.shape
        y = ops.transition(x.reshape(-1, shape[-1]).contiguous(), mask.reshape(-1).contiguous(), lin1.weight, lin2.weight)
        return y.view(*shape[:-1], -1)

    module.forward = forward
    module._foldjet_upstream_forward = upstream  # noqa: SLF001
    return True


def connect_network(network: torch.nn.Module) -> dict:
    """Connect a ``LocalLatentsTransformer``'s two seq factories and conditioning Transitions; {part: connected?}."""
    out = {}
    for name in ("init_repr_factory", "cond_factory"):
        factory = getattr(network, name, None)
        out[name] = factory is not None and connect(factory, "seq" if name == "init_repr_factory" else "cond")
    for name in ("transition_c_1", "transition_c_2"):
        module = getattr(network, name, None)
        out[name] = module is not None and connect_transition(module)
    return out
