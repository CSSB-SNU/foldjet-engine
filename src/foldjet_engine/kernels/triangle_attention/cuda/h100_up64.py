"""H100 TriangleAttention TRAINING at a length that is a multiple of 64 and not of 128 (192 / 320 / 448 / ...): the masked-tail-tile kernels.

``triattn_h100_sm90`` used to zero-pad such a pair to the next multiple of 128 (``L = 192`` ran as 256: 1.78x the rows, a padded copy of
the pair and of ``dy``, a cut of the output and of ``dx``).  The kernels here (``h100_sources/*_up_sm90.cu``, the existing front / tail /
core / backward sources with the tail handled) run the pair as it is:

* tiles stay 128 wide; the last tile of a pair row of ``L = 128 n + 64`` holds 64 live rows, the rest reads the next row of the tensor
  (TMA zero fill past its end) and is never stored; the out-of-range keys of the core are masked by the bias, which the front stores with
  its rows padded to ``Lp`` columns (``-inf`` past ``L``, ``sbias`` is ``[B, H, L, Lp]``);
* the output / LSE stores of the core are guarded by ``q < L``; the dead 64-key half of the tail key tile is exponentiated like the live
  half (its bias is ``-inf``: p = 0), so the arithmetic of the live part is the padded kernels' (same tile order, same reductions).

A call at a multiple of 128 never reaches them (the original kernels serve it, unchanged).  Only the fused d_pair = d_hidden = 128, four
heads of 32 channels, training path is here (``triattn_h100_sm90._train_kind``).
"""
# history: docs/version_history/kernels.triangle_attention.cuda.h100_up64.md

import functools
import os

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension
from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90 import _SRC, _flags, C, D, H


#: False (``FJE_UP64=0``, or set before a graph is captured: the A/B switch): every length is padded to a multiple of 128 as before
ENABLED = os.environ.get("FJE_UP64", "1") != "0"


def odd64(length: int) -> bool:
    """A length served by the masked-tail kernels: a multiple of 64 that is not a multiple of 128."""
    return ENABLED and length > 0 and length % 64 == 0 and length % 128 != 0


def padded_cols(length: int) -> int:
    return -(-length // 128) * 128


def _ext(stem: str, name: str, defs: tuple[str, ...] = ()):
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_{name}{tag}_v1",
        sources=[str(_SRC / f"{stem}_up_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def front_tail():
    """front / tail / gate backward / head backward / parameter gradients for any L % 64 == 0 (``triattn_front_up_sm90.cu``)."""
    return _ext("triattn_front", "front_up64")


@functools.lru_cache(maxsize=None)
def core_t64(defs: tuple[str, ...] = ()):
    """The bf16 training forward core, 128-query / 128-key tiles with the 64-wide tail (``triattn_t64_up_sm90.cu``)."""
    return _ext("triattn_t64", "core_up64", defs)


@functools.lru_cache(maxsize=None)
def bwd(defs: tuple[str, ...] = ()):
    """delta / key side / query side for any S % 64 == 0 (``triattn_bwd_up_sm90.cu``)."""
    return _ext("triattn_bwd", "bwd_up64", defs)


def train_forward(pair, lnw, lnb, wq, wk, wv, wg, wb, wo, mask, eps, drop, need=True, trans=False):
    """``h100_sm90.train_forward`` for any L % 64 == 0, nothing padded -> (out, (q, k, v, g, sbias, o, lse)); sbias is [B, 4, L, Lp]
    (the columns past L are -inf)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    B, L, _, _ = pair.shape
    x = pair.contiguous().view(-1, C)
    m = front_tail()
    w4, wb16, wo16 = hs._pack_params(wq, wk, wv, wg, wb, wo)
    lw, lb = lnw.float().contiguous(), lnb.float().contiguous()
    empty = torch.empty(0, device=pair.device)
    q, k, v, g, sbias = m.tri_front(
        x, lw, lb, eps, w4, wb16, mask if mask is not None else empty.bool(), B, L, D**-0.5, trans, False, True, True
    )
    shp = (B, L, L, H, D)
    o, lse, _, _ = core_t64().triattn_fwd(q.view(shp), k.view(shp), v.view(shp), sbias, D**-0.5, need)
    drop = drop if drop is not None else empty.bfloat16()
    out = m.tri_tail(g, o.view(-1, C), x, wo16, drop, L, trans)
    return out.view(B, L, L, C), (q, k, v, g, sbias, o, lse)


def train_backward(dy, pair, lnw, lnb, wq, wk, wv, wg, wb, wo, eps, drop, saved, trans=False, wgrad=True):
    """``h100_sm90.train_backward`` for any L % 64 == 0 (the saved tensors are ``train_forward``'s here); ``wgrad`` False: the
    parameter gradients are not made (frozen weights): dpair first, then empty tensors."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    q, k, v, g, sbias, o, lse = saved
    B, L, _, _ = pair.shape
    x = pair.contiguous().view(-1, C)
    m, bw = front_tail(), bwd()
    w4, _, wo16 = hs._pack_params(wq, wk, wv, wg, wb, wo)
    lw, lb = lnw.float().contiguous(), lnb.float().contiguous()
    empty = torch.empty(0, device=pair.device)
    drop = drop if drop is not None else empty.bfloat16()
    dbias = torch.zeros(B, H, L, L, device=x.device, dtype=torch.float32)
    dy = dy.contiguous().view(-1, C)
    do, dg, delta, dpair, dwo_part = m.tri_gate_bwd(dy, g, o.view(-1, C), wo16, drop, B, L, trans)
    shp = (B, L, L, H, D)
    q5, k5, v5, do5 = q.view(shp), k.view(shp), v.view(shp), do.view(shp)
    dk, dv = bw.triattn_bwd_kv(q5, k5, v5, sbias, do5, lse, delta, D**-0.5)
    dq = bw.triattn_bwd_q(q5, k5, v5, sbias, do5, lse, delta, D**-0.5, dbias)
    dq, dk, dv = dq.view(-1, C), dk.view(-1, C), dv.view(-1, C)
    m.tri_head_bwd(dq, dk, dv, dg, dbias, x, w4, wb, lw, eps, dpair, B, L, trans)
    if not wgrad:
        return (dpair.view(B, L, L, C), *(t.new_empty(0) for t in (lnw, lnb, wq, wk, wv, wg, wb, wo)))
    fp32 = wq.dtype == torch.float32 or lnw.dtype == torch.float32
    dwq, dwk, dwv, dwg, dgamma, dbeta, dwb, dwo = m.tri_wgrad(dq, dk, dv, dg, dbias, x, eps, B, L, w4, wb, lw, lb, dwo_part, fp32, trans)
    return (
        dpair.view(B, L, L, C),
        dgamma.to(lnw.dtype),
        dbeta.to(lnb.dtype),
        dwq.to(wq.dtype),
        dwk.to(wk.dtype),
        dwv.to(wv.dtype),
        dwg.to(wg.dtype),
        dwb.to(wb.dtype),
        dwo.to(wo.dtype),
    )
