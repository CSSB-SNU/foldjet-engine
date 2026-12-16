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

import os


def _skipdefs() -> tuple[str, ...]:
    """FJE_T64_NOSKIP=1 (experiments): the tail-tile skips off (T64_SKIPK / T64_SKIPQ)."""
    return ("T64_SKIPK=0", "T64_SKIPQ=0") if os.environ.get("FJE_T64_NOSKIP") == "1" else ()

_SRC = Path(__file__).with_name("h100_sources")


def odd64(length: int) -> bool:
    """A length served by the 64-granular kernels: by default a multiple of 64 that is not a multiple of 128; with FJE_T64_ALL=1 every multiple of 64
    (the all-64 route: the 128-multiples take the t64 front / tail / core kernels too)."""
    if os.environ.get("FJE_T64_ALL") == "1":
        return length > 0 and length % 64 == 0
    return length > 0 and length % 64 == 0 and length % 128 != 0


# Per-length route table (measured ladders, d128 and d64, H100): the lengths where the native-64 kernel beats the tail-merged t64 kernel of the same part.
# Everything else (every 128-multiple, odd lengths not listed, lengths past the ladder) keeps the old kernel.  FJE_T64_FWD / FJE_T64_KV = native / old force a route.
_NATIVE_FWD = frozenset({64, 192, 320, 448, 576})   # the 64-key-step native core (every tile 64 x 64); the 128-key-step variant (a half-empty last tile at odd counts) is env-only
_NATIVE_KV = frozenset({192, 320, 448})


def native(piece: str, length: int | None = None) -> bool:
    """Whether PIECE (FWD, KV) of the 64-granular route runs its native-64 kernel at LENGTH (env force, else the table)."""
    v = os.environ.get(f"FJE_T64_{piece}")
    if v in ("native", "old"):
        return v == "native"
    table = {"FWD": _NATIVE_FWD, "KV": _NATIVE_KV}[piece]
    return length in table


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
    defs = (*defs, *_skipdefs())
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
    o = fwd_odd(q.view(shp), k.view(shp), v.view(shp), sbias, D**-0.5, False, **hs.key_args(mask, L))[0]
    fp32 = lambda t: None if t is None else t.float().contiguous()  # noqa: E731
    return m.tri_tail(
        empty.bfloat16(),
        o.view(-1, C),
        x,
        wo16,
        empty.bfloat16(),
        L,
        trans,
        out,
        bo=fp32(out_bias),
        gb=fp32(gate_bias),
        wg=w4[3 * C :],
        lnw=lnw,
        lnb=lnb,
        eps=eps,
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


@functools.lru_cache(maxsize=None)
def _core_native(defs: tuple[str, ...] = ()):
    """The native-64 bf16 training forward core (``triattn_n64_sm90.cu``): every tile 64 queries x 64 keys, no tail; sbias [B, H, S, Sp]."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_n64{tag}_v1",
        sources=[str(_SRC / "triattn_n64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def _core_n64d(defs: tuple[str, ...] = ()):
    """The pair-kind native-64 forward (``triattn_n64d_sm90.cu``): both warpgroups share one K / V ring; every tile 64 x 64, no dead half."""
    ensure_cuda_home()
    return load_extension(
        name=f"triattn_h100_core_n64p{''.join('_' + d.replace('=', '').lower() for d in defs)}_v1",
        sources=[str(_SRC / "triattn_n64d_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


def _core_native128():
    """The native-64 forward with 128-key steps (a 64-key last step when the 64-tile count is odd)."""
    return _core_native(("N64_BN=128",))


def core_fwd(length: int | None = None):
    if not native("FWD", length):
        return _core_bf16()
    return {"n64d": _core_n64d, "n128": _core_native128}.get(os.environ.get("FJE_T64_FWDCORE", ""), _core_native)()


@functools.lru_cache(maxsize=None)
def _core_bf16(defs: tuple[str, ...] = ()):
    defs = (*defs, *_skipdefs())
    """The bf16 training forward core for any S % 64 == 0 (``triattn_t64_sm90.cu``); sbias [B, H, S, Sp]."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_t64{tag}_v1",
        sources=[str(_SRC / "triattn_t64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def _bwd(defs: tuple[str, ...] = ()):
    """The core backward kernels for any S % 64 == 0 (``triattn_bwd_t64_sm90.cu``): delta, key side, query side; sbias [B, H, S, Sp]."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_bwd_t64{tag}_v1",
        sources=[str(_SRC / "triattn_bwd_t64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


def train_forward(pair, lnw, lnb, wq, wk, wv, wg, wb, wo, mask, eps, drop, need=True, trans=False):
    """``h100_sm90.train_forward`` (d_pair 128, 4 heads x 32) for any L % 64 == 0, nothing padded -> (out, (q, k, v, g, sbias, o, lse));
    sbias is [B, 4, L, Lp] (the columns past L -inf)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    B, L, _, C = pair.shape
    D = hs.D
    x = pair.contiguous().view(-1, C)
    m = _front_tail()
    w4, wb16, wo16 = hs._pack_params(wq, wk, wv, wg, wb, wo)
    lw, lb = lnw.float().contiguous(), lnb.float().contiguous()
    empty = torch.empty(0, device=pair.device)
    q, k, v, g, sbias = m.tri_front(
        x, lw, lb, eps, w4, wb16, mask if mask is not None else empty.bool(), B, L, D**-0.5, trans, False, True, True
    )
    shp = (B, L, L, hs.H, D)
    o, lse, _, _ = core_fwd(L).triattn_fwd(q.view(shp), k.view(shp), v.view(shp), sbias, D**-0.5, need)
    drop = drop if drop is not None else empty.bfloat16()
    out = m.tri_tail(g, o.view(-1, C), x, wo16, drop, L, trans)
    return out.view(B, L, L, C), (q, k, v, g, sbias, o, lse)


def train_backward(dy, pair, lnw, lnb, wq, wk, wv, wg, wb, wo, eps, drop, saved, trans=False):
    """``h100_sm90.train_backward`` for any L % 64 == 0 (the saved tensors are ``train_forward``'s here)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    q, k, v, g, sbias, o, lse = saved
    B, L, _, C = pair.shape
    D = hs.D
    x = pair.contiguous().view(-1, C)
    m, bw = _front_tail(), _bwd()
    w4, _, wo16 = hs._pack_params(wq, wk, wv, wg, wb, wo)
    lw, lb = lnw.float().contiguous(), lnb.float().contiguous()
    empty = torch.empty(0, device=pair.device)
    drop = drop if drop is not None else empty.bfloat16()
    dbias = torch.zeros(B, hs.H, L, L, device=x.device, dtype=torch.float32)
    dy = dy.contiguous().view(-1, C)
    do, dg, delta, dpair, dwo_part = m.tri_gate_bwd(dy, g, o.view(-1, C), wo16, drop, B, L, trans)
    shp = (B, L, L, hs.H, D)
    q5, k5, v5, do5 = q.view(shp), k.view(shp), v.view(shp), do.view(shp)
    dk, dv = bw.triattn_bwd_kv(q5, k5, v5, sbias, do5, lse, delta, D**-0.5, None, None, native("KV", L))
    dq = bw.triattn_bwd_q(q5, k5, v5, sbias, do5, lse, delta, D**-0.5, dbias)
    dq, dk, dv = dq.view(-1, C), dk.view(-1, C), dv.view(-1, C)
    m.tri_head_bwd(dq, dk, dv, dg, dbias, x, w4, wb, lw, eps, dpair, B, L, trans)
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


@functools.lru_cache(maxsize=None)
def front3(defs: tuple[str, ...] = (), y16: bool = False):
    """The one-kernel front (LN + q | k | v | g | bias; ``front_fused3_t64_sm90.cu`` = ``front_fused3_sm90.cu`` with the length check relaxed to
    L % 64 == 0: its tiles are 64-row warpgroup blocks inside one pair row); ``y16``: the fp16-exact variant (``MW_F3_Y16``).  The bias comes out
    [B, H, L, L]: :func:`pad_bias` makes the core's key tail."""
    from foldjet_engine.kernels._nvcc import cutlass_include, gencodes, host_flags

    ensure_cuda_home()
    return load_extension(
        name="triattn_h100_front3"
        + ("y16" if y16 else "")
        + "".join(f"_{d.replace(chr(61), chr(95)).lower()}" for d in defs)
        + "_t64_sm90_v1",
        sources=[str(_SRC / "front_fused3_t64_sm90.cu")],
        extra_include_paths=[str(_SRC), str(_SRC.parent), str(cutlass_include())],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            *host_flags(),
            *gencodes("90a"),
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            *(["--use_fast_math", "-DMW_F3_Y16"] if y16 else []),
            *(f"-D{d}" for d in defs),
            "-lineinfo",
        ],
        verbose=False,
    )


@functools.lru_cache(maxsize=None)
def core_w64(defs: tuple[str, ...] = ()):
    """The inference core with 64 as the native query and key granularity (``triattn_w64_sm90.cu``): sbias [B, H, S, S], nothing padded;
    ``triattn_fwd_w64(.., bias_transposed, cw)``, cw = consumer warpgroups per CTA."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_w64{tag}_v1",
        sources=[str(_SRC / "triattn_w64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def core_o64(defs: tuple[str, ...] = ()):
    """The inference core for L % 128 == 64 (``triattn_h16_o64_sm90.cu``): the base core's task layout and ring with a 64-key tail sub-pipeline and four-row
    tail tasks for the last 64 queries; ``triattn_fwd_o64(q, k, v, sbias, scale, want_lse, gate, want_out, key_tiles, key_mask)``, sbias [B, H, L, Lp]."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_o64{tag}_v1",
        sources=[str(_SRC / "triattn_h16_o64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def core_n64(defs: tuple[str, ...] = ()):
    """The inference core with native 64-granular tiles (``triattn_h16_n64_sm90.cu``), any L % 64 == 0: no main part / tail, three-stage per-tile pipeline;
    ``triattn_fwd_n64(q, k, v, sbias, scale, want_lse, gate, want_out, key_tiles, key_mask)``, sbias [B, H, L, Lp >= L]."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_n64h{tag}_v1",
        sources=[str(_SRC / "triattn_h16_n64_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


def _core_n64h():
    """The prebuild plan's loader of the fp16 native-64 inference core (no arguments)."""
    return core_n64(())


#: head dims the native-64 inference core is routed for (32: the d128 module; 16: the compact AF3 heads, d64)
N64_DH = (32, 16)
#: the native-64 core serves the odd 64-multiples up to this length per head dim (measured faster than the tail-tile core on 64..960 for dh 32 and dh 16)
N64_MAXL = {32: 960, 16: 960}
#: the 128-multiples the native-64 core serves (inclusive): it ties or beats the base core from L=256 to L=768 for both head dims (L=128: 1.08 / 1.17 of it, L=896: 1.005 / 1.008)
N64_EVEN = (0, -1)  # route switch pending (the judge round and the module-level cliff table decide); (256, 768) once switched


def infer_route(length: int, dh: int = 32) -> str:
    """'n64' or 'tail' for the fp16 inference core at a pair length that is a multiple of 64.  FJE_T64_INFER = auto (default: the native-64 core at the
    odd 64-multiples up to N64_MAXL and at the 128-multiples N64_EVEN, the tail-tile / base core elsewhere) | n64 (native-64 at every multiple of 64) | tail."""
    mode = os.environ.get("FJE_T64_INFER", "auto")
    if dh not in N64_DH or mode == "tail":
        return "tail"
    if mode == "n64":
        return "n64"
    if length % 128 == 64:
        return "n64" if length <= N64_MAXL[dh] else "tail"
    return "n64" if N64_EVEN[0] <= length <= N64_EVEN[1] else "tail"


def fwd_odd(q, k, v, sbias, scale, want_lse=False, gate=None, want_out=True, **key_args):
    """The fp16 inference core call of the 64-granular lengths: ``(out, lse, flags, u)`` of ``triattn_fwd_h16`` / ``triattn_fwd_n64`` per ``infer_route``.
    q [B, N, S, H, dh]; sbias padded to a key tile (``pad_bias``) or not (the native core reads the first S columns)."""
    if infer_route(q.shape[2], q.shape[4]) == "n64":
        lo, hi = N64Q_L[q.shape[4]]
        core = core_n64q() if lo <= q.shape[2] <= hi else core_n64d()
        return core.triattn_fwd_n64(q, k, v, sbias, scale, want_lse, gate, want_out, **key_args)
    return core_h16().triattn_fwd_h16(q, k, v, sbias, scale, want_lse, gate, want_out, **key_args)


@functools.lru_cache(maxsize=None)
def core_n64d(defs: tuple[str, ...] = ()):
    """The two-warpgroup-shared-stage native-64 core (``triattn_h16_n64d_sm90.cu``): 128-query pair tasks (one K | V | ones stage for both warpgroups) and, for
    an odd number of 64-query blocks, row-split single-block tasks; same entry point as ``core_n64`` (``triattn_fwd_n64``)."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_n64d{tag}_v1",
        sources=[str(_SRC / "triattn_h16_n64d_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


#: the odd 64-multiples on which ``core_n64q`` is the faster build (bit-identical outputs), per channels per head: an inclusive length range
#: (16: none -- core_n64d has the 16-channel epilogue without the quad transpose and the transposed-bias read)
N64Q_L = {32: (192, 960), 16: (0, -1)}


@functools.lru_cache(maxsize=None)
def core_n64q(defs: tuple[str, ...] = ()):
    """``core_n64d`` with the last three of an odd number of 64-query blocks as two-row x three-block tasks (six tiles on one K | V stage, like a pair task; no single-block
    tasks, which load twice the K / V a tile), Q tiles double-buffered, stmatrix epilogue (``triattn_h16_n64q_sm90.cu``).  Bit-identical outputs; same entry point."""
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_core_n64q{tag}_v1",
        sources=[str(_SRC / "triattn_h16_n64q_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


def fwd_even(q, k, v, sbias, scale, want_lse=False, gate=None, want_out=True, bias_transposed=False, **key_args):
    """``h100_sm90.core_h16().triattn_fwd_h16`` for a pair length that is a multiple of 128: the native-64 core where ``infer_route`` says so (not with the FP8-PV stand-in
    or a flipped bias, which only the base core serves), else the base core."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    base = hs.core_h16()
    if not bias_transposed and base is not hs._F8Core and infer_route(q.shape[2], q.shape[4]) == "n64":
        return core_n64d().triattn_fwd_n64(q, k, v, sbias, scale, want_lse, gate, want_out, **key_args)
    if bias_transposed:
        return base.triattn_fwd_h16(q, k, v, sbias, scale, want_lse, gate, want_out, bias_transposed=True, **key_args)
    return base.triattn_fwd_h16(q, k, v, sbias, scale, want_lse, gate, want_out, **key_args)
