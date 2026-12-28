"""CUDA kernels that fuse two updates of one PairformerBlock across their boundary (H100, sm_90a, bf16, d_pair 128).

- ``tail_front_sm90.cu``: the starting-node TriangleAttention TAIL (gate from LN(x), out-projection, residual) and the ending node's
  FRONT (LN, q | k | v, bias), one kernel (:func:`tail_front`).
- ``tail_transition_sm90.cu``: the ending node's TAIL and the pair TRANSITION that follows it, one kernel: the tail's output pair never
  reaches HBM (:func:`tail_transition`).

Launched on torch's current stream (CUDA-graph capturable); built ahead of time by the prebuild (:func:`prebuild`), never at import.  The
numerics are the engine's own module kernels' (``tri_tail_sm90<true>``, ``tri_front_sm90<3>``, the fragment-LayerNorm
``transition_fwd_fused``), statement for statement; the module routing is ``kernels/integrations/pair_block_h100_sm90.py``."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import opaque

_dir = Path(__file__).parent
_TA_SRC = Path(__file__).resolve().parents[2] / "triangle_attention" / "cuda" / "h100_sources"
#: tail_transition_sm90's schedule: 1 = the gate GEMM as two n64 halves (sigmoid(g) o O of half 0 and Wo's first four k blocks under half 1)
#: (0.5-1.5 % faster from L 384, no faster below; same bits)
SPLIT_MIN_LENGTH = 384
#: tail_front_sm90's schedule: the next tile's x taken into registers mid-tile (its buffer then stages q / k / v); same bits either way
PREFETCH = True


def split(length: int) -> int:
    """``tail_transition``'s ``split`` argument for a pair of this length."""
    return int(length >= SPLIT_MIN_LENGTH)


def _load(name: str, source: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name=name,
        sources=[str(_dir / source)],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            "--use_fast_math",
            "-DNDEBUG",
            f"-I{_TA_SRC}",
            "-Xptxas=-v",
        ],
        extra_cflags=["-std=c++17"],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def ext():
    return _load("pair_block_tail_transition_sm90_v1", "tail_transition_sm90.cu")


@functools.lru_cache(maxsize=None)
def ext_tail_front():
    return _load("pair_block_tail_front_sm90_v1", "tail_front_sm90.cu")


def _tail_transition_fake(x, o, wg, wo, lnw, lnb, wa, wb, wst, tgw, tgb, length, eps_tail, eps_tr, split):
    return torch.empty_like(x)


@opaque(fake=_tail_transition_fake, name="pair_block_tail_transition_sm90")
def tail_transition(
    x: torch.Tensor,
    o: torch.Tensor,
    wg: torch.Tensor,
    wo: torch.Tensor,
    lnw: torch.Tensor,
    lnb: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wst: torch.Tensor,
    tgw: torch.Tensor,
    tgb: torch.Tensor,
    length: int,
    eps_tail: float,
    eps_tr: float,
    split: int = 0,
) -> torch.Tensor:
    """``x'`` = bf16(x + tail); ``out`` = bf16(x' + Transition(x')) for the pair ``x`` [B, L, L, 128] and the ending node's core output
    ``o`` [B L L, 128] (the transposed frame).  ``wg`` / ``wo`` [128, 128] bf16, ``wa`` / ``wb`` / ``wst`` [512, 128] bf16 (``wst`` = Ws^T),
    the four LayerNorm vectors fp32 [128]."""
    return ext().tail_transition(x, o, wg, wo, lnw, lnb, wa, wb, wst, tgw, tgb, int(length), float(eps_tail), float(eps_tr), int(split))


def tail_front(x, o, wg1, wo1, lnw1, lnb1, w4, wb16, lnw2, lnb2, mask, length: int, eps1: float, eps2: float, scale: float, flip: bool):
    """The starting node's tail and the ending node's front: ``(y, q, k, v, sbias)`` for the pair ``x`` [B, L, L, 128] and the starting node's
    core output ``o`` [B L L, 128].  ``y`` = bf16(x + tail) OVERWRITES ``o`` (the caller owns it); ``q`` / ``k`` / ``v`` fp16 [B L L, 128] in the ending
    node's frame; ``sbias`` fp16 [B, 4, L, L] = the bias of pair (i, j) at [i, j]: the core's plain orientation with ``flip`` (AlphaFold 3's
    ending node), else to be read transposed.  The key mask is applied.  Called inside an opaque op (it writes an argument)."""
    return ext_tail_front().tail_front(
        x, o, wg1, wo1, lnw1, lnb1, w4, wb16, lnw2, lnb2, mask, int(length), float(eps1), float(eps2), float(scale), bool(flip), PREFETCH
    )


def prebuild(target, rows):
    """The builds of the ``pair_block`` family (kernels/_prebuild.py): the H100 extensions, once, when a requirements row of a module that
    launches them (``PairformerBlock``) needs the family."""
    if rows and target.arch == "sm90":
        yield ext
        yield ext_tail_front
