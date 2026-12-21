"""OuterProductMean of a SHALLOW MSA (1-4 rows; a design run has 1-2), AlphaFold 2's form, forward AND backward (sm_80+, bf16 WMMA).

AlphaFold 2: ``pair = (W_out vec(sum_s a_s (x) b_s) + b_out) / (n + eps)`` with ``a = mask (W_l LN(m) + b_l)``, ``b`` alike, d_hidden 32, d_pair 128.
The deep-MSA kernels (``integrations/opm_train``) form the [L, L, 1024] outer product, which at S = 2 is almost all of the cost. Folding the
out-projection into the left factor instead,

    T[i, (s, e), z] = sum_c a[s, i, c] W_out[z, c * 32 + e]          (one [S L, 32] x [32, 4096] GEMM)
    pair[i, j, z]   = (sum_{s, e} b[j, (s, e)] T[i, (s, e), z] + b_out[z]) / (n_ij + eps)

contracts over K = 32 S per pair instead of 1024 and never writes the outer product. The three CUDA kernels of ``cuda/small_s.cu`` are the
only passes over the [L, L, 128] tensors (forward: the update in fp32, one write; backward: dpair read twice, ``dT`` / ``db_out`` and the
``db`` partials). The projections, the mask, the LayerNorm and the small GEMMs stay torch ops (so autograd carries the prologue's gradients).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

CH, CZ = 32, 128
MAX_ROWS = 4
#: i-splits of the ``db`` kernel (partials summed by torch in a fixed order: the gradient is bit-reproducible)
NSPLIT: int | None = None  # None: 64 up to L 384, 32 beyond (measured on an H100: more CTAs for the short loops, fewer partials for the long)


@functools.lru_cache(maxsize=None)
def ext():
    """The extension (built on first use)."""
    ensure_cuda_home()
    return load_extension(
        name="opm_small_s",
        sources=[str(Path(__file__).parent / "cuda" / "small_s.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "90", "100")],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def refusal(msa: torch.Tensor, d_hidden: int, d_pair: int) -> str | None:
    """None if this path serves the call, else why it does not."""
    if msa.dim() != 4 or msa.shape[0] != 1:
        return f"one MSA stack per call, got {tuple(msa.shape)}"
    if not msa.is_cuda or msa.dtype != torch.bfloat16:
        return f"bf16 CUDA activations, got {msa.dtype} on {msa.device}"
    if not 1 <= msa.shape[1] <= MAX_ROWS:
        return f"MSA depth {msa.shape[1]} (this path is the shallow-MSA one: 1..{MAX_ROWS} rows)"
    if (d_hidden, d_pair) != (CH, CZ):
        return f"d_hidden {d_hidden}, d_pair {d_pair}: the kernels take ({CH}, {CZ})"
    if torch.cuda.get_device_capability(msa.device)[0] < 8:
        return "sm_80 or newer"
    return None


class _Core(torch.autograd.Function):
    """``pair = (b T + b_out) / (n + eps)`` over [L, L, 128] fp32 (forward kernel); the gradients w.r.t. ``T``, ``b`` and ``b_out``."""

    @staticmethod
    def forward(ctx, T, bm, bo, mask, eps):
        out = ext().opm_small_fwd(T, bm, bo, mask, eps)
        ctx.save_for_backward(T, bm, mask)
        ctx.eps = eps
        ctx.bo_dtype = bo.dtype
        return out

    @staticmethod
    def backward(ctx, g):
        T, bm, mask = ctx.saved_tensors
        g = g.contiguous()
        dT, dbo = ext().opm_small_bwd_a(g, bm, mask, ctx.eps)
        dbp = ext().opm_small_bwd_b(g, T, mask, NSPLIT or (64 if T.shape[0] <= 384 else 32), ctx.eps)
        db = dbp.sum(0)[: bm.shape[0]]
        return dT.to(T.dtype), db.to(bm.dtype), dbo.sum(0).to(ctx.bo_dtype), None, None


def pair_update(a: torch.Tensor, b: torch.Tensor, w_out: torch.Tensor, b_out: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
    """The AF2 pair update of the projected rows.

    ``a``, ``b`` ``[S, L, 32]`` bf16 (masked projections), ``w_out`` ``[128, 1024]`` (bf16 compute copy of the master, differentiable),
    ``b_out`` ``[128]`` fp32, ``mask`` ``[S, L]`` bool -> ``[L, L, 128]`` fp32."""
    s, n, _ = a.shape
    wo2 = w_out.view(CZ, CH, CH).permute(1, 2, 0).reshape(CH, CH * CZ)  # [c, (e, z)]
    t = (a.transpose(0, 1).reshape(n * s, CH) @ wo2).view(n, s * CH, CZ)  # rows (i, s), columns (e, z)
    bm = b.transpose(0, 1).reshape(n, s * CH)
    return _Core.apply(t.contiguous(), bm.contiguous(), b_out.float().contiguous(), mask.to(torch.uint8).contiguous(), float(eps))
