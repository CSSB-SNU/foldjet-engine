"""Card-independent host-side forms and tables, for every card's integration.

What a module's call derives from its weights (bf16 casts, concatenations, stacked norms) or from a fold's inputs (the conditioning, the
pair, the key mask) does not depend on the GPU: an H100, an A100, an RTX 5090 and a B200 path all need it made once and reused, not remade
at every sampler step. Until 2026-12 each card's integration carried its own copy of that logic (or none: the A100 atom path remade its
AdaLN tables, pair biases and weight casts at every step -- FoldJet OpenFold3 5I28 on the A100 lost ~0.3 s of 2.6 s a seed to it). The
helpers here are the one implementation; a card's integration keeps only what is truly card-specific (its pack layouts, its kernels).

* :func:`inference_forms` -- weight forms (``build()`` from ``params``), cached per parameter version while no gradient is recorded, and
  served to a CUDA-graph capture from the eager entry (``_capture.param_forms(capture_reads_eager=True)``): a replay casts nothing.
* :func:`hoisted` -- a table made from a per-item input (``_capture.hoisted_table``): once per (tensor, version, key), shared by a sampler's
  steps and refreshed with the fold under ``static_inputs()``.
* :func:`autocast_build` -- a build run under the autocast of the call that made the entry (a refresh runs it outside that autocast).
* :func:`tkey` / :func:`wkey` -- tensor / weight identities for cache keys.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from foldjet_engine.kernels import _capture

#: The per-item tables of the integrations that use :func:`hoisted` without a store of their own.
TABLES: dict = _capture.weight_cache("shared_forms.tables")


def tkey(t: torch.Tensor | None) -> tuple | None:
    """A tensor's identity for a cache key: live storage, address, in-place version, shape, dtype, device (None for None)."""
    return None if t is None else (*_capture.tensor_id(t), tuple(t.shape), t.dtype, t.device)


def wkey(*params: torch.Tensor) -> tuple:
    """Weights' identities for a cache key: live storage, address, in-place version (``_capture.tensor_id``), dtype."""
    return tuple((*_capture.tensor_id(p), p.dtype) for p in params)


def autocast_build(fn: Callable[[], Any]) -> Callable[[], Any]:
    """``fn`` run without grad under the autocast of the call that made the entry: a refresh (``refresh_static_inputs``) calls the build
    outside that autocast, and the rebuilt table must have the captured one's dtype."""
    on, dt = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")

    def build():
        with torch.no_grad(), torch.autocast("cuda", enabled=on, dtype=dt):
            return fn()

    return build


def hoisted(tensor: torch.Tensor, key, build: Callable[[], Any], *, also: Iterable[torch.Tensor | None] = (), store: dict | None = None):
    """``build()`` made from the per-item input ``tensor`` once per (tensor, version, ``key``) (``_capture.hoisted_table``). ``build`` must read
    only ``tensor``, the tensors in ``also`` (named by ``key``) and weights (the refresh contract); ``key`` names the weights it reads.
    Traced by Dynamo the table is made in the graph (a cache keyed on tensor identity cannot be traced; ``param_forms`` does the same)."""
    if torch.compiler.is_compiling():
        return build()
    return _capture.hoisted_table(
        TABLES if store is None else store,
        tensor,
        key,
        build,
        limit=_capture.BLOCK_CACHE_LIMIT,
        also=tuple(t for t in also if t is not None),
    )


def inference_forms(tag, params: Iterable[torch.Tensor], build: Callable[[], Any]):
    """``build()`` -- forms of ``params`` -- cached per parameter version when no gradient is recorded through them, else made now (a
    training step needs the forms of the current weights in its autograd graph). ``tag`` names the form (any hashable; include what else
    ``build`` depends on, e.g. the target dtype)."""
    params = tuple(params)
    if torch.is_grad_enabled() and any(p.requires_grad for p in params):
        return build()
    return _capture.param_forms(tag, params, build, capture_reads_eager=True)
