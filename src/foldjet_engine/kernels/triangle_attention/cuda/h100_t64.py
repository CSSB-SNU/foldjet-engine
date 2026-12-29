"""H100 TriangleAttention at lengths that are multiples of 64 but not of 128 (the odd 64-multiples 64 / 192 / 320 / ...): the loaders of the
tail-tile copies of the H100 kernels (``h100_sources/*_t64_sm90.cu``).  Inference only: training runs at multiples of 128 (a call at another
length is padded to the next one).  A call at a multiple of 128 never reaches them (the original kernels serve it, unchanged); a tail kernel at a multiple of 128 computes the same as the original.

The tail convention: a pair of length L (a multiple of 64) is NOT padded.  Tiles are 128 wide; the last tile of a row of L is half full.  The
tail tile's out-of-range rows read the next rows of the tensor (or TMA zero fill past its end) and are never stored; the out-of-range keys of
the attention core are masked by the bias, which is stored with its rows padded to a multiple of 128 columns (:func:`pad_bias`: ``-inf``).
"""

from __future__ import annotations
from foldjet_engine import _switches as _sw

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension
from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90 import _flags

import os


def _skipdefs() -> tuple[str, ...]:
    """FJE_T64_NOSKIP=1 (experiments): the tail-tile skips off (T64_SKIPK / T64_SKIPQ)."""
    return ("T64_SKIPK=0", "T64_SKIPQ=0") if _sw.ENV.get("FJE_T64_NOSKIP") == "1" else ()

_SRC = Path(__file__).with_name("h100_sources")


def odd64(length: int) -> bool:
    """A length served (inference only) by the 64-granular kernels: by default a multiple of 64 that is not a multiple of 128; with FJE_T64_ALL=1 every multiple of 64
    (the all-64 route: the 128-multiples take the t64 front / tail / core kernels too)."""
    if _sw.ENV.get("FJE_T64_ALL") == "1":
        return length > 0 and length % 64 == 0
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
        sbias = hs.flip_bias(sbias, mask)
        sbias = sbias if stream_serves(L, B) else pad_bias(sbias)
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
    mode = _sw.ENV.get("FJE_T64_INFER", "auto")
    if dh not in N64_DH or mode == "tail":
        return "tail"
    if mode == "n64":
        return "n64"
    if length % 128 == 64:
        return "n64" if length <= N64_MAXL[dh] else "tail"
    return "n64" if N64_EVEN[0] <= length <= N64_EVEN[1] else "tail"


@functools.lru_cache(maxsize=None)
def core_stream(expf: int = 0):
    """The inference core of 4 pair rows x 3 query tiles a task (``triattn_stream_cf_sm90.cu``, colabfold-cuda's 4-row streaming kernel with fp32 P V sums):
    ``triattn_stream(q, k, v, sbias, scale, key_mask, bias_transposed)`` -> O, 32-channel heads, any L % 64 == 0 from 128; the bias rows need no padding."""
    ensure_cuda_home()
    return load_extension(
        name="triattn_h100_core_stream_v1" if expf == 0 else f"triattn_h100_core_stream_expf{expf}_v1",
        sources=[str(_SRC / "triattn_stream_cf_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *((f"-DCF_EXPF={expf}",) if expf else ())],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def core_short(expf: int = 0):
    """The inference core for pairs of 64 - 256 tokens (``triattn_short_cf_sm90.cu``, colabfold-cuda's resident-bias kernel): a block keeps the bias of one head
    x 1 or 2 query tiles and streams K / V past it; ``triattn_short(q, k, v, sbias, scale, key_mask, bias_transposed, query_tiles)`` -> O."""
    ensure_cuda_home()
    return load_extension(
        name="triattn_h100_core_short_v1" if expf == 0 else f"triattn_h100_core_short_expf{expf}_v1",
        sources=[str(_SRC / "triattn_short_cf_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *((f"-DCF_EXPF={expf}",) if expf else ())],
        verbose=True,
    )


#: the shortest pair ``core_stream`` / ``core_short`` serve (measured faster than the fp16 cores at every multiple of 64 from here to 1408)
STREAM_MINL = 64
#: up to this length ``core_short`` serves instead of ``core_stream`` (not a batch at 192, where the 3-query-tile tasks of ``core_stream`` are faster)
SHORT_MAXL = 256


#: colabfold-cuda's approximate exponentials in core_short / core_stream (``triattn_cf_expf.cuh``), opt-in for measurement only
CF_EXPF_FORMS = (1, 2, 3, 6, 14, 16, 24, 25, 28)


def cf_expf() -> int:
    """FJE_TRIATTN_CF_EXPF: 0 (default, the exact cores) or one of ``CF_EXPF_FORMS`` (upstream's EXP_FMA number; a separate extension build)."""
    v = int(os.environ.get("FJE_TRIATTN_CF_EXPF", "0") or 0)
    if v and v not in CF_EXPF_FORMS:
        raise ValueError(f"FJE_TRIATTN_CF_EXPF={v}: one of {CF_EXPF_FORMS} or 0")
    return v


#: the gated (width-generic) calls on core_stream up to this length keep the exact exponentials: form 25 was measured 0 - 6 % SLOWER there in the module
#: (L 128 / 192 / 320, d_pair 256 - 512 and 64 x 4 heads; e1), though faster on the core alone with random inputs
CF_EXPF_GATED_STREAM_MAXL = 320


def cf_expf_for(length: int, batch: int, heads: int, gated: bool) -> int:
    """The CF_EXPF form for one call: ``cf_expf()``, or 0 where it was measured slower (``CF_EXPF_GATED_STREAM_MAXL``)."""
    e = cf_expf()
    if e and gated and length <= CF_EXPF_GATED_STREAM_MAXL and cf_route(length, batch, heads, gated) == "stream":
        return 0
    return e


def cf_route(length: int, batch: int, heads: int, gated: bool = False) -> str | None:
    """'short' (``core_short``), 'stream' (``core_stream``) or None (the fp16 cores) for a 32-channel-head inference call, as measured.  ``gated``: the gate in
    the core's epilogue (the width-generic path and the wide front, 2 - 16 heads)."""
    if length < STREAM_MINL or length % 64:
        return None
    if length > SHORT_MAXL:
        return "stream"
    planes = batch * heads
    if length == 192:
        return "stream" if planes >= 8 else "short"
    if gated and length == 128:  # 4 heads: 2 - 3 % slower than the fp16 core
        return "stream" if planes >= 8 else "short" if planes <= 2 else None
    return "short"


def stream_serves(length: int, batch: int, dh: int = 32, heads: int = 4, gated: bool = False) -> bool:
    """Whether an fp16 inference core call (no lse) of this shape runs on ``core_short`` / ``core_stream``.  FJE_T64_INFER other than auto: no (the core
    it names)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    auto = os.environ.get("FJE_T64_INFER", "auto") == "auto"
    return auto and dh == 32 and batch <= hs.KEY_MASK_MAXB and cf_route(length, batch, heads, gated) is not None


def _stream(q, k, v, sbias, scale, want_lse, gate, want_out, key_args, bias_transposed=False):
    """``core_short`` / ``core_stream``: ``(out, None, None, u)`` for a ``fwd_even`` / ``fwd_odd`` call (u = sigmoid(gate) o out; with a gate, out is None), or
    None when neither serves it."""
    B, N, L, H, dh = q.shape
    gated = gate is not None
    if want_lse or gated == want_out or N != L or q.dtype != torch.half or not stream_serves(L, B, dh, H, gated):
        return None
    if not sbias.is_contiguous():
        return None
    args = (q, k, v, sbias, scale, key_args.get("key_mask"), bias_transposed)
    expf = cf_expf_for(L, B, H, gated)
    if cf_route(L, B, H, gated) == "short":
        o = (core_short(expf) if expf else core_short()).triattn_short(*args, gate=gate)
    else:
        o = (core_stream(expf) if expf else core_stream()).triattn_stream(*args, gate=gate)
    return (None, None, None, o) if gated else (o, None, None, None)


def fwd_odd(q, k, v, sbias, scale, want_lse=False, gate=None, want_out=True, **key_args):
    """The fp16 inference core call of the 64-granular lengths: ``(out, lse, flags, u)`` of ``triattn_fwd_h16`` / ``triattn_fwd_n64`` per ``infer_route``.
    q [B, N, S, H, dh]; sbias padded to a key tile (``pad_bias``) or not (the native core reads the first S columns)."""
    if (o := _stream(q, k, v, sbias, scale, want_lse, gate, want_out, key_args, key_args.get("bias_transposed", False))) is not None:
        return o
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
    """``h100_sm90.core_h16().triattn_fwd_h16`` for a pair length that is a multiple of 128: the native-64 core where ``infer_route`` says so (not where the FP8-PV core serves
    or a flipped bias, which only the base core serves), else the base core."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    base = hs.core_h16()
    f8 = base is hs._F8Core and hs.f8_serves(q.shape[4], q.shape[3], q.shape[2])  # (below its S gate: the default cores)
    if not f8:
        if (o := _stream(q, k, v, sbias, scale, want_lse, gate, want_out, key_args, bias_transposed)) is not None:
            return o
    if not bias_transposed and not f8 and infer_route(q.shape[2], q.shape[4]) == "n64":
        return core_n64d().triattn_fwd_n64(q, k, v, sbias, scale, want_lse, gate, want_out, **key_args)
    if bias_transposed:
        return base.triattn_fwd_h16(q, k, v, sbias, scale, want_lse, gate, want_out, bias_transposed=True, **key_args)
    return base.triattn_fwd_h16(q, k, v, sbias, scale, want_lse, gate, want_out, **key_args)
