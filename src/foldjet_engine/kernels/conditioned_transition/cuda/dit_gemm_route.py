"""Routing of the H100 bf16 token DiT's q|k|v|g, out and squeeze GEMMs onto colabfold-cuda's tile forms (``gemm_bf16_persist``).

``token_inference`` (``conditioned_transition/cuda/__init__.py``) calls :func:`for_call` once per block call and, at each of its three cuBLAS
products, ``route.qkvg(...)`` / ``route.out(...)`` / ``route.down(...)``; a method returns None where the table has no form for the shape
(the caller then runs its cuBLAS line, unchanged). Nothing else of ``token_inference`` knows about this module.

Switch ``FOLDJET_ENGINE_TOKEN_H100_DIT_GEMM``: ``1`` (default) the table below, ``0`` cuBLAS everywhere (the A / B control), ``force<v>``
(0 / 1 / 2) one tile form wherever it fits (sweeps only).
"""

from __future__ import annotations

import functools
import os

import torch

from foldjet_engine.kernels import _capture

from . import gemm_bf16_persist as G

_MODE = os.environ.get("FOLDJET_ENGINE_TOKEN_H100_DIT_GEMM", "1")
#: the permuted weights of a block's pack (``gemm_bf16_persist.perm32``): made with the pack, scoped to the capture like it
_PERM: dict = _capture.weight_cache("conditioned_transition.dit_gemm_perm")

# The tile table: the form for (M rows, N, K, bias) where one beat cuBLAS in the sweeps (``scratch a5 sweep``: graph of 12 products with distinct,
# L2-cold weights, PDL launches; us). None = cuBLAS. M = samples x tokens.
#   out  (768, 768):  M <= 1280 -> 64 x 128;  1600..2880 -> 192 x 96;  6144..18432 -> 192 x 192
#   down (768, 1536): M <= 1280 -> 64 x 128;  2240..2880 -> 192 x 96;  6144 -> 192 x 192
#   qkvg (3072, 768, bias): 128..320 -> 64 x 128;  576..768 -> 192 x 96;  1280 and 6144 -> 192 x 192;  2240 -> 192 x 96



def pick(M: int, N: int, K: int, bias: bool) -> int | None:
    """The tile form of ``gemm_bf16_persist`` for this product, or None for cuBLAS."""
    if _MODE == "0":
        return None
    name = "qkvg" if (N, K) == (3072, 768) else "out" if (N, K) == (768, 768) else "down" if (N, K) == (768, 1536) else None
    if name is None or M % 64:
        return None
    if _MODE.startswith("force"):
        v = int(_MODE[5:])
        return v if ((N % 128 == 0, N % 96 == 0, N % 192 == 0)[v]) else None
    if _MODE.startswith("only") and name not in _MODE[4:].split(","):
        return None
    if name == "out":
        if M <= 1280:
            return G.ZY1W
        if 1600 <= M <= 2880:
            return G.ZY192
        if 6144 <= M <= 18432:
            return G.WS192
    elif name == "down":
        if M <= 1280:
            return G.ZY1W
        if 2240 <= M <= 2880:
            return G.ZY192
        if M == 6144:
            return G.WS192
    elif bias:  # q | k | v | g
        if 128 <= M <= 320:
            return G.ZY1W
        if 576 <= M <= 768 or M == 2240:
            return G.ZY192
        if 1280 <= M <= 1600 or M == 6144:
            return G.WS192
    return None


@functools.lru_cache(maxsize=8)
def _gemm(device_index: int) -> G.DitGemm:
    return G.DitGemm(device_index)


class Route:
    """One block call's routing: the permuted weights and the three product methods."""

    __slots__ = ("g", "wqkvg", "wo", "ws")

    def __init__(self, g, wqkvg, wo, ws):
        self.g, self.wqkvg, self.wo, self.ws = g, wqkvg, wo, ws

    def _run(self, x, wp, bias, N):
        v = pick(x.shape[0], N, x.shape[1], bias is not None)
        if v is None or not G.supported(x, wp):
            return None
        out = torch.empty(x.shape[0], N, device=x.device, dtype=torch.bfloat16)
        return self.g(x, wp, out, bias, v, pdl=True)

    def qkvg(self, xa, bqkvg):
        """xa [M, 768] x [4 D, 768]^T + bias, or None."""
        return self._run(xa, self.wqkvg, bqkvg, self.wqkvg.shape[0])

    def out(self, o):
        """o [M, 768] (a column view of the q | k | v | g buffer) x [768, 768]^T, or None."""
        return self._run(o, self.wo, None, self.wo.shape[0])

    def down(self, h):
        """h [M, 1536] x [768, 1536]^T, or None."""
        return self._run(h, self.ws, None, self.ws.shape[0])


def for_call(single, key, wqkvg, wo, ws, *, fp32: bool, b200: bool, f8) -> Route | None:
    """The route of one ``token_inference`` call (bf16, H100, d_single 768, no fp8), or None. ``key``: the call's weight-pack key (tensor ids of its
    weights); ``wqkvg`` / ``wo`` / ``ws``: the pack's q|k|v|g, out and squeeze weights."""
    if _MODE == "0" or fp32 or b200 or f8 or single.dtype is not torch.bfloat16 or single.shape[-1] != 768:
        return None
    if torch.compiler.is_compiling() or torch.cuda.get_device_capability(single.device) != (9, 0):
        return None
    if tuple(wo.shape) != (768, 768) or tuple(ws.shape) != (768, 1536) or wqkvg.shape[0] != 3072 or wqkvg.dtype is not torch.bfloat16:
        return None
    from foldjet_engine.kernels._nvcc import build_failed

    idx = single.device.index if single.device.index is not None else torch.cuda.current_device()
    try:
        g = _gemm(idx)
    except Exception as exc:  # a build / load failure is an error, never a fallback
        build_failed("DiT GEMM", exc)
        return None
    wp = _capture.lookup(
        _PERM, ("dit_gemm_cf", key), lambda: (G.perm32(wqkvg), G.perm32(wo), G.perm32(ws)), limit=_capture.BLOCK_CACHE_LIMIT
    )
    return Route(g, *wp)
