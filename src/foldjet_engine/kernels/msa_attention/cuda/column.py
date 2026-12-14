"""The H100 core of AlphaFold 2's MSA COLUMN attention: :file:`col_attn_sm90.cu`, a kernel of its own.

Why not the engine's sm_90a pair-bias core (``kernels/augmented_attention/cuda``, which :mod:`.h100` wires for the row attention): that
core is a 288-thread CTA holding ~100 KB of shared memory at two CTAs an SM, written for the token DiT's L 768-2048 where one CTA streams
12-32 key blocks and its TMA pipeline reaches steady state. A column attention hands it L = the MSA depth (2 to 8 key blocks) over
hundreds of independent residue columns -- a latency-bound shape where that CTA spends its life in a prologue, and where a portable
Triton core measurably beat it. This one is the other design point: a 128-thread CTA, ~37 KB of shared memory, cp.async + ldmatrix +
``mma.sync.m16n8k16``, 16 queries a warp, no bias anywhere in it (``docs/h100/msa_attention.md``).

The operands are the module's own: ``[A, L, H, D]`` bf16 contiguous, with A the independent attention rows (the residue columns), L the
MSA depth (the queries AND the keys), and AlphaFold 2's additive key mask as fp32 ``[A, L]`` in log2 units. Nothing is reshaped and q is
not pre-scaled -- ``log2(e) / sqrt(D)`` is applied inside the kernel.
"""

from __future__ import annotations

import functools

import torch

from foldjet_engine.kernels._device import capability as _devcap

#: OPT-IN until this kernel's module-level accuracy and its speed against `triton` are measured and landed: with it off,
#: :func:`.h100.attention` keeps taking the shared pair-bias core for a bias-free call, which is what every measured cell of
#: `MSAColumnAttention` was taken on. The jobs that measure THIS kernel set it to True explicitly, so their numbers cannot be the old
#: path's by accident. It flips to True in the commit that lands the measurements.
ENABLED = False
#: How many calls this kernel has served since import -- a module may print it to say which path a call took.
CALLS = 0
#: Head widths built here (the Evoformer's 8 heads of 32; the extra-MSA stack's 8 of 8 pad to 16).
HEAD_DIMS = (16, 32, 48, 64)
#: Queries (and keys) a CTA owns: the kernel's tiles. L must be a multiple of this.
QUERY_TILE = 64


#: Tiles the shipped build uses: warps a CTA (16 queries each), the forward's key tile, dK / dV's streamed query tile, and dQ's streamed
#: key tile. Measured, not guessed -- `docs/h100/msa_attention.md` carries the sweeps. ``BN_DQ`` is separate from ``BN_B`` because the
#: first sweep moved them together and so could not say which kernel wanted which.
NW, BN_F, BN_B, BN_DQ = 4, 64, 32, 32


@functools.lru_cache(maxsize=None)
def _ext(d_head: int, nw: int = 0, bn_f: int = 0, bn_b: int = 0, bn_dq: int = 0):
    from pathlib import Path

    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    nw, bn_f, bn_b = nw or NW, bn_f or BN_F, bn_b or BN_B
    bn_dq = bn_dq or BN_DQ
    ensure_cuda_home()
    return load_extension(
        name=f"msacol_sm90_d{d_head}_w{nw}_f{bn_f}_b{bn_b}_q{bn_dq}",
        sources=[str(Path(__file__).parent / "col_attn_sm90.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            f"-DCOL_HD={d_head}",
            f"-DCOL_NW={nw}",
            f"-DCOL_BN_F={bn_f}",
            f"-DCOL_BN_B={bn_b}",
            f"-DCOL_BN_DQ={bn_dq}",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def refusal(x: torch.Tensor, *, rows: int, length: int, n_head: int, d_head: int) -> str | None:
    """Why this core does not serve the call, or ``None``. ``rows`` the independent attention rows, ``length`` the MSA depth."""
    if not x.is_cuda:
        return "the kernels run on CUDA tensors only"
    if _devcap(x.device) != (9, 0):
        return "the MSA column attention core is the H100 (sm_90a) one"
    if x.dtype != torch.bfloat16:
        return f"dtype {x.dtype}: the column core is bf16 only"
    if d_head not in HEAD_DIMS:
        return f"head width {d_head}: the column core is built for {HEAD_DIMS}"
    if length % QUERY_TILE:
        return f"MSA depth {length}: the column core takes a multiple of {QUERY_TILE}"
    if rows < 1 or n_head < 1:
        return "no attention rows"
    return None


class _ColumnAttention(torch.autograd.Function):
    """``o = softmax_k(q . k / sqrt(D) + kmask) v`` over A independent rows, no bias.

    ``q`` / ``k`` / ``v`` ``[A, L, H, D]`` bf16 contiguous, ``kpen`` fp32 ``[A, L]`` in LOG2 units (or ``None``).
    """

    @staticmethod
    def forward(ctx, q, k, v, kpen):
        A, L, H, D = q.shape
        o = torch.empty_like(q)
        lse = torch.empty(A, H, L, device=q.device, dtype=torch.float32)
        _ext(D).col_fwd(q, k, v, kpen, o, lse)
        ctx.save_for_backward(q, k, v, o, lse, kpen if kpen is not None else q.new_empty(0, dtype=torch.float32))
        ctx.has_pen = kpen is not None
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, pen = ctx.saved_tensors
        A, L, H, D = q.shape
        do = do.contiguous()
        delta = torch.empty(A, H, L, device=q.device, dtype=torch.float32)
        ext = _ext(D)
        ext.col_delta(o, do, delta)
        dq, dk, dv = (torch.empty_like(q) for _ in range(3))
        ext.col_bwd(q, k, v, do, lse, delta, pen if ctx.has_pen else None, dq, dk, dv)
        return dq, dk, dv, None


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kpen: torch.Tensor | None) -> torch.Tensor:
    """The column core on ``[A, L, n_head, d_head]`` bf16 operands; ``kpen`` the additive key mask, fp32 ``[A, L]`` log2 units."""
    global CALLS
    q, k, v = (t if t.is_contiguous() else t.contiguous() for t in (q, k, v))
    if kpen is not None and not kpen.is_contiguous():
        kpen = kpen.contiguous()  # the module's mask is a transposed view; the kernel reads a raw row-major plane
    CALLS += 1
    return _ColumnAttention.apply(q, k, v, kpen)
