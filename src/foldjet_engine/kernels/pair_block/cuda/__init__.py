"""CUDA kernels that fuse two modules of one PairformerBlock across their boundary (H100, sm_90a, bf16, d_pair 128).

``tail_transition_sm90.cu``: the ending-node TriangleAttention TAIL (gate from LN(x), out-projection, residual) and the pair
TRANSITION that follows it, one kernel: the tail's output pair never reaches HBM (:func:`tail_transition`).  Launched on torch's
current stream (CUDA-graph capturable); built ahead of time by the prebuild (:func:`prebuild`), never at import.  Its numerics are the
two engine kernels' (``tri_tail_sm90<true>`` and the fragment-LayerNorm ``transition_fwd_fused``), statement for statement; the module
routing is ``kernels/integrations/pair_block_h100_sm90.py``."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import opaque

_dir = Path(__file__).parent
_TA_SRC = Path(__file__).resolve().parents[2] / "triangle_attention" / "cuda" / "h100_sources"
#: tail_transition_sm90's schedule: 1 = the gate GEMM as two n64 halves (sigmoid(g) o O of half 0 and Wo's first four k blocks under half 1)
SPLIT = 0


@functools.lru_cache(maxsize=None)
def ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="pair_block_tail_transition_sm90_v1",
        sources=[str(_dir / "tail_transition_sm90.cu")],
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


def prebuild(target, rows):
    """The build of the ``pair_block`` family (kernels/_prebuild.py): the H100 extension, once, when a requirements row of a module that
    launches it (``PairformerBlock``) needs the family."""
    if rows and target.arch == "sm90":
        yield ext
