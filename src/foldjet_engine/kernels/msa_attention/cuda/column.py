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

#: ON: :func:`.h100.attention` takes this kernel for a bias-free call it serves, instead of the shared pair-bias core.
#:
#: What it replaces and why. The alternative that shipped on an H100 was the pair-bias core in its bias-free build, which measured
#: **0.82-0.98x of the portable Triton backend** on this module -- a Triton selection on an H100 is a defect in this project, not an
#: outcome. This kernel is accuracy-IDENTICAL to that core (same worst ratio to the bf16 input-rounding floor, core 1.11x and module
#: 1.00-2.10x, in one process on one seed) and **1.13-1.32x faster than it** on the graph-timed cells, which puts it at or ahead of
#: `triton` on five of the six (128/256/512 MSA rows x eval/train).
#:
#: It is NOT a pass of the 1.05x-against-`triton` bar those rounds reported to: 0.993x to 1.039x is parity, not a win, and the reason is
#: measured rather than guessed -- 79-86 % of every eval cell and 70-85 % of every training cell is module plumbing (LayerNorm, the four
#: projections, the gate, the residual) that both backends run identically, so a zero-cost attention would score 1.16-1.48x and no more
#: (`docs/h100/msa_attention.md`, "The floor"). Shipping the faster of the two kernels is a separate question from that bar.
ENABLED = True
#: How many calls this kernel has served since import -- a module may print it to say which path a call took.
CALLS = 0
#: Head widths this core serves. The requirements table has exactly ONE ``MSAColumnAttention`` row and it is ``d_hidden=32`` (the
#: Evoformer's 8 heads of 32); the extra-MSA stack's column attention is :class:`MSAColumnGlobalAttention`, a different module with no
#: kernel here. Widths this module cannot reach were listed for a while, which meant shipping code (``col_delta_vec<16>``,
#: ``col_delta_vec<64>``, the scalar fallback for 48) that no test could run and no row could call. A width is added back the day a row
#: needs it, together with the test that drives it; the kernel's templates are general, so that is an edit of this tuple.
HEAD_DIMS = (32,)
#: Queries (and keys) a CTA owns: the kernel's tiles. L must be a multiple of this.
QUERY_TILE = 64


#: Tiles the shipped build uses: warps a CTA (16 queries each), the forward's key tile, dK / dV's streamed query tile, and dQ's streamed
#: key tile. Measured, not guessed -- `docs/h100/msa_attention.md` carries the sweeps. ``BN_DQ`` is separate from ``BN_B`` because the
#: first sweep moved them together and so could not say which kernel wanted which.
NW, BN_F, BN_B, BN_DQ = 4, 64, 32, 32
#: CTAs a multiprocessor must be able to hold (``__launch_bounds__``'s second argument): a FLOOR on residency that the register allocator
#: enforces, not a cap. These kernels are latency bound (24 % of their memory roofline, 45 % of their compute one), so what they want is
#: work in flight. Swept on the timeline of the real call, 4 is worth 147 us over 2 across the four kernels; 3 changes nothing and 6 is
#: past the cliff. ``cuobjdump -res-usage`` on the builds says what the knob actually did (registers a thread / spill bytes):
#:
#:     COL_OCC      col_fwd      col_dkv       col_dq
#:           2      121 / 0      150 / 0      115 / 0
#:           4      123 / 0      128 / 0      109 / 0
#:           6      80 / 64     80 / 104      80 / 16
#:
#: At 6 the allocator is squeezed to 80 registers and SPILLS, which is dK/dV going to 644 us. At 4 nothing spills and dK/dV drops from
#: 150 registers to 128, taking it from three resident CTAs an SM to four (65536 registers / (128 threads x REG)).
#:
#: The honest verdict on this knob is SMALL, and it is the graph-timed module cell that says so, not the trace. The sweep credited the
#: forward with 341 -> 227 us, which would have been worth ~110 us to every eval cell; re-running the gate on COL_OCC 4 moved those cells
#: by nothing at all (512 eval 1.425 ms against 1.424 at COL_OCC 2, 256 eval 0.662 against 0.662). So that 227 us was an artefact of a
#: sweep that rebuilt the extension between measurements, and the forward did not get faster. What survives is one cell: 512-row train,
#: 4.473 -> 4.439 ms, just outside its spread. 4 is kept because it costs nothing and spills nothing, not because it won anything.
#:
#: The standing lesson, now paid for twice: a per-kernel CUPTI trace LOCATES a cost, and only the graph-timed module cell CREDITS a fix.
OCC = 4
#: Issue the forward's two GEMMs as sm_90a warpgroup MMA (``wgmma``) instead of per-warp ``mma.sync``. The layout it needs (64-byte pitch,
#: 64-byte swizzle, descriptor k-steps, which operand is transposed) was read out of Triton's own compiled kernel for this op rather than
#: guessed -- ``docs/h100/msa_attention.md`` carries the decode.
#:
#: A BITMASK, one bit a kernel -- 1 = ``col_fwd``, 2 = ``col_dq``, 4 = ``col_dkv`` -- so that each port could be measured against the
#: ``mma.sync`` build of the other two instead of all three moving at once.
#:
#: 7, all three, because that is the build the RECORDED cells were taken on (jobs 81026 and 81062): accuracy identical to the
#: ``mma.sync`` build to four digits at every quantity, and on the graph-timed cells 512-row train 4.439 -> 4.225 ms, 512 eval 1.425 ->
#: 1.360, 256 train 2.292 -> 2.250, 256 eval 0.662 -> 0.654. Registers a thread, which is what the port is actually for
#: (``cuobjdump -res-usage``, nothing spilling): ``col_dq`` 109 -> 80, ``col_dkv`` 128 -> 99, ``col_fwd`` 123 -> 117, i.e. four resident
#: CTAs an SM going to six and five.
#:
#: The ``mma.sync`` path stays in the file as the fallback and as the reference any later port is judged against; ``WGMMA = 0`` selects
#: it. The wgmma builds serve ``COL_HD`` 32 with the 64-key forward tile and the 32-wide streamed backward tiles only -- any other tile
#: fails the kernels' ``static_assert`` at build time, loudly, rather than computing something wrong.
WGMMA = 7


@functools.lru_cache(maxsize=None)
def _ext(d_head: int, nw: int = 0, bn_f: int = 0, bn_b: int = 0, bn_dq: int = 0, occ: int = 0, wgmma: int = -1):
    from pathlib import Path

    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    nw, bn_f, bn_b = nw or NW, bn_f or BN_F, bn_b or BN_B
    bn_dq, occ = bn_dq or BN_DQ, occ or OCC
    wgmma = WGMMA if wgmma < 0 else wgmma
    ensure_cuda_home()
    return load_extension(
        name=f"msacol_sm90_d{d_head}_w{nw}_f{bn_f}_b{bn_b}_q{bn_dq}_o{occ}_g{wgmma}",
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
            f"-DCOL_OCC={occ}",
            f"-DCOL_WGMMA={wgmma}",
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
