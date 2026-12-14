"""H100 TriangleAttention at lengths that are multiples of 64 but not of 128 (the odd 64-multiples 64 / 192 / 320 / ...): the loaders of the
tail-tile copies of the H100 kernels (``h100_sources/*_t64_sm90.cu``).  A call at a multiple of 128 never reaches them (the original kernels
serve it, unchanged); a tail kernel at a multiple of 128 computes the same as the original.

The tail convention: a pair of length L (a multiple of 64) is NOT padded.  Tiles are 128 wide; the last tile of a row of L is half full.  The
tail tile's out-of-range rows read the next rows of the tensor (or TMA zero fill past its end) and are never stored; the out-of-range keys of
the attention core are masked by the bias, which is stored with its rows padded to a multiple of 128 columns (:func:`pad_bias`: ``-inf``).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension
from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90 import _flags

_SRC = Path(__file__).with_name("h100_sources")


def odd64(length: int) -> bool:
    """A length served natively by the tail kernels: a multiple of 64, not of 128."""
    return length > 0 and length % 64 == 0 and length % 128 != 0


def padded_cols(length: int) -> int:
    return -(-length // 128) * 128


def pad_bias(sbias: torch.Tensor) -> torch.Tensor:
    """fp16 [B, H, L, L] -> [B, H, L, Lp] with the columns past L set to -inf (the key tail of the core's last tile); returns ``sbias`` itself at L % 128 == 0."""
    L = sbias.shape[-1]
    lp = padded_cols(L)
    if lp == L:
        return sbias
    out = sbias.new_full((*sbias.shape[:-1], lp), float("-inf"))
    out[..., :L] = sbias
    return out


@functools.lru_cache(maxsize=None)
def _core_h16(defs: tuple[str, ...] = ()):
    """The inference core on fp16 operands for any S % 64 == 0 (``triattn_h16_t64_sm90.cu``); sbias [B, H, S, Sp]."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_h16_t64{tag}_v1",
        sources=[str(_SRC / "triattn_h16_t64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


def core_h16():
    return _core_h16()


@functools.lru_cache(maxsize=None)
def _front_tail():
    """The d_pair-128 front / tail for any L % 64 == 0 (``triattn_front_t64_sm90.cu``)."""
    ensure_cuda_home()
    return load_extension(
        name="triattn_h100_front_t64_v1",
        sources=[str(_SRC / "triattn_front_t64_sm90.cu")],
        extra_cuda_cflags=[*_flags()],
        verbose=True,
    )


def inference(pair, lnw, lnb, w4, wb16, wo16, mask=None, eps=1e-5, trans=False, out=None, flip=False, gate_bias=None, out_bias=None):
    """``h100_sm90.inference`` (d_pair 128, 4 heads x 32, fp16 core, the gate projected in the tail) for any L % 64 == 0: no padding of the
    pair; the front writes the bias with its rows padded for the core's key tail."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    B, L, _, C = pair.shape
    D = hs.D
    x = pair.contiguous().view(-1, C)
    m = _front_tail()
    empty = torch.empty(0, device=pair.device)
    q, k, v, _g, sbias = m.tri_front(
        x, lnw, lnb, eps, w4, wb16, mask if mask is not None and not flip else empty.bool(), B, L, D**-0.5, trans, True, False, not flip
    )
    if flip:
        sbias = pad_bias(hs.flip_bias(sbias, mask))
    shp = (B, L, L, hs.H, D)
    o = core_h16().triattn_fwd_h16(q.view(shp), k.view(shp), v.view(shp), sbias, D**-0.5, False, **hs.key_args(mask, L))[0]
    fp32 = lambda t: None if t is None else t.float().contiguous()  # noqa: E731
    return m.tri_tail(
        empty.bfloat16(), o.view(-1, C), x, wo16, empty.bfloat16(), L, trans, out, bo=fp32(out_bias), gb=fp32(gate_bias), wg=w4[3 * C :], lnw=lnw, lnb=lnb, eps=eps
    ).view(B, L, L, C)


@functools.lru_cache(maxsize=None)
def _glue():
    """The width-generic path's bias kernel at 64-token blocks (``triattn_generic_t64_sm90.cu``)."""
    ensure_cuda_home()
    return load_extension(
        name="triattn_h100_generic_t64_v1",
        sources=[str(_SRC / "triattn_generic_t64_sm90.cu")],
        extra_cuda_cflags=[*_flags()],
        verbose=True,
    )


def front_bias(qkvb, mask, B, L, H, bias_col, scale, pad=True):
    return _glue().front_bias(qkvb, mask, B, L, H, bias_col, scale, pad)
