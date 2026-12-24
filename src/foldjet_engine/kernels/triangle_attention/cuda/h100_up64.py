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
heads of 32 channels, training path is here (with AlphaFold 2's gate / out-projection biases and its update-only form: ``train_forward`` / ``train_backward``
keyword arguments) (``triattn_h100_sm90._train_kind``).
"""
from foldjet_engine import _switches as _sw
# history: docs/version_history/kernels.triangle_attention.cuda.h100_up64.md

import contextlib
import functools
import os
from collections.abc import Iterator

import torch

from foldjet_engine.kernels._nvcc import ensure_cuda_home, load_extension
from foldjet_engine.kernels.triangle_attention.cuda.h100_sm90 import _SRC, _flags, C, D, H


#: False (``FJE_UP64=0``, or set before a graph is captured: the A/B switch): every length is padded to a multiple of 128 as before
ENABLED = _sw.ENV.get("FJE_UP64", "1") != "0"


#: True (`FJE_TRIATTN_AF2_FUSED_128=1`; default OFF: opt-in, set before a graph is captured): the AlphaFold 2 form (gate / out-projection bias, update-only) at a MULTIPLE OF 128 also runs
#: on these kernels (it takes the width-generic route otherwise: a judged route).  The Boltz-flavour call (no biases, with residual) at a multiple of 128 never does
#: (the original fused kernels serve it).
#: True (`FJE_TRIATTN_NOFILL=1`; default OFF: opt-in, read at TRACE time): the granule-16 kernels (`FINE`) take the forward's LSE rows and the gate backward's delta rows (their padded columns
#: +inf / 0) from chunks filled once per CUDA-graph capture instead of one fill launch per call (`h100_sources/*_ugn_sm90.cu`, `nofill.cuh`); same kernels, bit-identical results.
def nofill() -> bool:
    return _sw.ENV.get("FJE_TRIATTN_NOFILL", "0") == "1"


def kvsplit() -> int:
    """`FJE_TRIATTN_KVSPLIT` (default 0 = OFF: opt-in, read at TRACE time): the granule-16 key-side backward is `triattn_bwd_ugs_sm90.cu`: the last key tile of a length off the 128 granule is a masked
    128-key task (no 64-key tail tasks); 1: the last partial wave of 2-pair-row tasks is also cut into 1-row tasks (when they fit one half-length wave); 2: the masked tile only."""
    return int(_sw.ENV.get("FJE_TRIATTN_KVSPLIT", "0"))


AF2_FUSED_128 = _sw.ENV.get("FJE_TRIATTN_AF2_FUSED_128", "0") == "1"


#: the pair rows a consumer warpgroup of the query-side backward owns: "auto" (the shorter critical path of ``q8_plan``), or 4 / 3 (``FJE_Q8_RW``: the A/B switch)
Q8_RW = _sw.ENV.get("FJE_Q8_RW", "auto")


#: False (``FJE_FRESH_DBIAS=0``, or set before a graph is captured: the A/B switch): the dbias slabs are zero-filled, added to by every group and summed by
#: torch (a fill, a reduction and an add launch); True: the slabs are written by their first group (TMA store), summed by one kernel into dbias
FRESH_DBIAS = _sw.ENV.get("FJE_FRESH_DBIAS", "1") != "0"


#: False (``FJE_UP64_SHARE_PACK=0``, or set before a graph is captured: the A/B switch): the backward packs the parameters again
SHARE_PACK = _sw.ENV.get("FJE_UP64_SHARE_PACK", "1") != "0"


#: > 0 (``FJE_Q8_SLABS``; experiments, with a fixed ``Q8_RW``): the number of dbias slabs
Q8_SLABS = int(_sw.ENV.get("FJE_Q8_SLABS", "0"))


#: cost model of the query-side backward (microseconds; fitted to 60 measured (L, B, rows per group, slabs) points of the Mosaic / BoltzDesign1 shapes,
#: 5 % rms): per row of a group  A + C_KS x key steps + C_MB x slab megabytes (+ C_RW4 with the 8-row groups: no doubled Q / dO buffers), and the slab
#: sum kernel  S0 + S_MB x slab megabytes
_A, _C_RW4, _C_KS, _C_MB, _S0, _S_MB = 1.1, 0.58, 0.29, 0.02, 0.5, 0.4


def q8_plan(batch: int, rows: int, length: int, sms: int = 132) -> tuple[int, int]:
    """(rw, slabs) of the query-side backward: a task is a 64-query tile of one (b, h) x ``slabs`` slabs of groups of ``2 rw`` pair rows; the persistent
    grid runs ``waves`` rounds of tasks of ``groups`` groups each, so the time is about waves x groups x 2 rw rows, each row costing more with the key steps
    and with the size of the slabs (their reduce-adds spill the L2 past ~16 MB), plus the slab sum.  rw 4 = the original 8-row group, rw 3 = 6-row groups
    with doubled Q / dO buffers (finer: 12 (b, h, tile) units x 11 slabs fill 132 SMs at L = 192; cheaper per row)."""
    tiles = batch * 4 * (-(-length // 64))
    if Q8_SLABS > 0 and Q8_RW != "auto":  # experiments: both fixed
        return int(Q8_RW), min(Q8_SLABS, -(-rows // (2 * int(Q8_RW))))
    best = None
    for rw in (3, 4) if Q8_RW == "auto" else (int(Q8_RW),):
        qr, ng = 2 * rw, -(-rows // (2 * rw))
        for p in range(1, min(16, ng) + 1):
            waves, groups = -(-tiles * p // sms), -(-ng // p)
            mb = p * batch * 4 * length * length * 4 / 1e6
            cost = waves * groups * qr * (_A + (_C_RW4 if rw == 4 else 0.0) + _C_KS * length / 64 + _C_MB * mb) + (
                (_S0 + _S_MB * mb) if p > 1 else 0.0
            )
            if best is None or cost < best[0] - 1e-9:
                best = (cost, rw, p)
    return best[1], best[2]


#: True (`FJE_TRIATTN_FINE=1`; default OFF: opt-in, set before a graph is captured): a TRAINING length that is a multiple of 16 and not of 64 (160 / 224 / 144 ...) also runs on
#: the masked-tail kernels, nothing padded (the granule-16 copies `*_ug_sm90.cu` of the sources below).  A caller whose pair extent is tight inside the 64 bucket
#: (`connector.tight_rows`) passes such a length; without the switch it is padded to the next multiple of 128 as before.
FINE = int(_sw.ENV.get("FJE_TRIATTN_FINE", "0"))  # 2 (experiments): the odd 64-multiples (192 / 320 ...) also take the granule-16 copies



@contextlib.contextmanager
def fine_granule(level: int = 1) -> Iterator[None]:
    """Run the block with the granule-16 kernels on (``FJE_TRIATTN_FINE=1``, scoped): a length that is a multiple of 16 and not of 64 runs at its own extent instead of
    the next 128.  The default stays OFF (judged routes); a caller whose pair extent is tight inside the 64 bucket (the AlphaFold 2 design connector) turns it on for its
    own captures.  ``FINE`` is read at TRACE time (a graph captured inside the block keeps the route)."""
    global FINE
    old = FINE
    FINE = level
    try:
        with _sw.override(FJE_TRIATTN_FINE=str(level)):
            yield
    finally:
        FINE = old

def odd64(length: int) -> bool:
    """A length served by the masked-tail kernels: a multiple of 64 that is not a multiple of 128."""
    return ENABLED and length > 0 and length % 64 == 0 and length % 128 != 0


def fine(length: int) -> bool:
    """A length served by the granule-16 kernels: a multiple of 16 that is not a multiple of 64 (opt-in, ``FINE``)."""
    return ENABLED and FINE > 0 and length > 0 and length % 16 == 0 and (length % 64 != 0 or (FINE >= 2 and length % 128 != 0))


def served(length: int) -> bool:
    """A length the masked-tail training kernels take at its own extent (``odd64``, or the opt-in ``fine``)."""
    return odd64(length) or fine(length)


def af2_route(length: int) -> bool:
    """A length where the AlphaFold 2 form is served by these kernels: off the 128 granule, or at a multiple of 64 / 128 with ``AF2_FUSED_128``."""
    return served(length) or (ENABLED and AF2_FUSED_128 and length > 0 and length % 128 == 0)


def af2_form(update, gate_bias, out_bias) -> bool:
    return bool(update) or gate_bias.numel() > 0 or out_bias.numel() > 0


def padded_cols(length: int) -> int:
    return -(-length // 128) * 128


def _ext(stem: str, name: str, defs: tuple[str, ...] = (), fine: bool = False, nofill_: bool = False, split_: bool = False):
    ensure_cuda_home()
    tag = "".join(f"_{d.replace('=', '').lower()}" for d in defs)
    return load_extension(
        name=f"triattn_h100_{name}{tag}{('_g16n' if nofill_ else '_g16s' if split_ else '_g16') if fine else ''}_v1",
        sources=[str(_SRC / f"{stem}_{('ugn' if nofill_ else 'ugs' if split_ else 'ug') if fine else 'up'}_sm90.cu")],
        extra_cuda_cflags=[*_flags(), *(f"-D{d}" for d in defs)],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def front_tail(fine: bool = False, nofill_: bool = False):
    """front / tail / gate backward / head backward / parameter gradients for any L % 64 == 0 (``triattn_front_up_sm90.cu``)."""
    return _ext("triattn_front", "front_up64", (), fine, nofill_)


@functools.lru_cache(maxsize=None)
def core_t64(defs: tuple[str, ...] = (), fine: bool = False, nofill_: bool = False):
    """The bf16 training forward core, 128-query / 128-key tiles with the 64-wide tail (``triattn_t64_up_sm90.cu``)."""
    return _ext("triattn_t64", "core_up64", defs, fine, nofill_)


@functools.lru_cache(maxsize=None)
def bwd(defs: tuple[str, ...] = (), fine: bool = False, split_: bool = False):
    """delta / key side / query side for any S % 64 == 0 (``triattn_bwd_up_sm90.cu``)."""
    return _ext("triattn_bwd", "bwd_up64", defs, fine, False, split_)


def _vec32(t, like):
    return None if t is None or t.numel() == 0 else t.detach().float().contiguous().view(-1)


def train_forward(
    pair, lnw, lnb, wq, wk, wv, wg, wb, wo, mask, eps, drop, need=True, trans=False, gate_bias=None, out_bias=None, update=False
):
    """``h100_sm90.train_forward`` for any L % 64 == 0, nothing padded -> (out, (q, k, v, g, sbias, o, lse)); sbias is [B, 4, L, Lp]
    (the columns past L are -inf).  ``gate_bias`` / ``out_bias`` (AlphaFold 2's, [128] each): the gate bias is added to g in fp32 with one
    rounding (the saved g carries it: the backward reads g as it is), the out bias is the tail's own epilogue term (fp32, before the
    dropout scale, one rounding); ``update``: the update alone without the residual (the tail's residual operand is a zero pair)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    B, L, _, _ = pair.shape
    x = pair.contiguous().view(-1, C)
    fine_ = fine(L)
    m = front_tail(fine_)
    w4, wb16, wo16 = hs._pack_params(wq, wk, wv, wg, wb, wo)
    lw, lb = lnw.float().contiguous(), lnb.float().contiguous()
    empty = torch.empty(0, device=pair.device)
    q, k, v, g, sbias = m.tri_front(
        x, lw, lb, eps, w4, wb16, mask if mask is not None else empty.bool(), B, L, D**-0.5, trans, False, True, True
    )
    shp = (B, L, L, H, D)
    o, lse, _, _ = core_t64((), fine_, fine_ and nofill()).triattn_fwd(q.view(shp), k.view(shp), v.view(shp), sbias, D**-0.5, need)
    drop = drop if drop is not None else empty.bfloat16()
    gb, bo = _vec32(gate_bias, x), _vec32(out_bias, x)
    if gb is not None:
        _add_gate_bias(g, gate_bias)  # bf16 += fp32: computed in fp32, rounded once
    out = m.tri_tail(g, o.view(-1, C), torch.zeros_like(x) if update else x, wo16, drop, L, trans, None, bo)
    if not SHARE_PACK:
        return out.view(B, L, L, C), (q, k, v, g, sbias, o, lse)
    # the backward reads the same bf16 packs (w4, wo16): it gets them instead of packing the parameters again (one launch less); a pack that is
    # the parameter itself (the torch fallback of an already bf16 wo) is copied, since a saved tensor of a custom op is a fresh allocation
    return out.view(B, L, L, C), (q, k, v, g, sbias, o, lse, w4, wo16.clone() if wo16.data_ptr() == wo.data_ptr() else wo16)


def train_backward(
    dy, pair, lnw, lnb, wq, wk, wv, wg, wb, wo, eps, drop, saved, trans=False, wgrad=True, gate_bias=None, out_bias=None, update=False
):
    """``h100_sm90.train_backward`` for any L % 64 == 0 (the saved tensors are ``train_forward``'s here); ``wgrad`` False: the
    parameter gradients are not made (frozen weights): dpair first, then empty tensors.  With ``gate_bias`` / ``out_bias`` (the saved g
    carries the gate bias): the nine gradients are followed by (d gate bias, d out bias) fp32 -> the biases' dtypes (an empty tensor for an
    absent one): d gate bias = the column sums of dg, d out bias = those of dy o drop (torch reductions, one pass each).  ``update``: dpair is
    dx alone (no residual share: the reduce-add goes into zeros)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    q, k, v, g, sbias, o, lse, *packs = saved
    B, L, _, _ = pair.shape
    x = pair.contiguous().view(-1, C)
    rw, slabs = q8_plan(B, L, L, torch.cuda.get_device_properties(pair.device).multi_processor_count)
    fine_ = fine(L)
    ksplit = kvsplit() if fine_ else 0
    m, bw = front_tail(fine_), bwd(() if rw == 4 else (f"TB_RW={rw}",), fine_, ksplit > 0)
    w4, wo16 = packs if packs else hs._pack_params(wq, wk, wv, wg, wb, wo)[::2]
    lw, lb = lnw.float().contiguous(), lnb.float().contiguous()
    empty = torch.empty(0, device=pair.device)
    drop = drop if drop is not None else empty.bfloat16()
    dbias = (torch.empty if FRESH_DBIAS else torch.zeros)(B, H, L, L, device=x.device, dtype=torch.float32)
    dy = dy.contiguous().view(-1, C)
    do, dg, delta, dpair, dwo_part = (front_tail(fine_, True) if fine_ and nofill() else m).tri_gate_bwd(dy, g, o.view(-1, C), wo16, drop, B, L, trans)
    if update:
        dpair = torch.zeros_like(dpair)
    shp = (B, L, L, H, D)
    q5, k5, v5, do5 = q.view(shp), k.view(shp), v.view(shp), do.view(shp)
    dk, dv = bw.triattn_bwd_kv(q5, k5, v5, sbias, do5, lse, delta, D**-0.5, *((None, None, False, 1 if ksplit == 1 else 0) if ksplit else ()))
    dq = bw.triattn_bwd_q(q5, k5, v5, sbias, do5, lse, delta, D**-0.5, dbias, slabs=slabs, fresh=FRESH_DBIAS)
    dq, dk, dv = dq.view(-1, C), dk.view(-1, C), dv.view(-1, C)
    m.tri_head_bwd(dq, dk, dv, dg, dbias, x, w4, wb, lw, eps, dpair, B, L, trans)
    biased = gate_bias is not None or out_bias is not None
    if not wgrad:
        return (dpair.view(B, L, L, C), *(t.new_empty(0) for t in (lnw, lnb, wq, wk, wv, wg, wb, wo, *((gate_bias, out_bias) if biased else ()))))
    fp32 = wq.dtype == torch.float32 or lnw.dtype == torch.float32
    dwq, dwk, dwv, dwg, dgamma, dbeta, dwb, dwo = m.tri_wgrad(dq, dk, dv, dg, dbias, x, eps, B, L, w4, wb, lw, lb, dwo_part, fp32, trans)
    extra = ()
    if biased:
        dgb = None if gate_bias is None else _column_sum(dg, L).to(gate_bias.dtype)
        dbo = None if out_bias is None else _out_bias_grad(dy, drop, B, L, trans).to(out_bias.dtype)
        extra = tuple(t if t is not None else empty for t in (dgb, dbo))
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
        *extra,
    )



def _add_gate_bias(g, gate_bias):
    """g += gate_bias in place, computed in fp32 and rounded once to bf16 (the bits of ``g.add_(gate_bias)``) as one K = 2 GEMM: g + 1 hi + 1 lo, the
    bias split into two bf16 halves (hi + lo = the fp32 bias to 2^-17).  The broadcast add of a bf16 tensor and an fp32 vector is a generic
    non-vectorized elementwise kernel (45 us at L 256, 3x the GEMM)."""
    from foldjet_engine.kernels import _capture

    def build():
        gb = gate_bias.detach().float().view(1, -1)
        hi = gb.to(torch.bfloat16)
        return torch.cat([hi, (gb - hi.float()).to(torch.bfloat16)]).contiguous()

    w = _capture.param_forms(("triattn_up64_gate_bias",), (gate_bias,), build)
    torch.addmm(g, torch.ones(g.shape[0], 2, device=g.device, dtype=g.dtype), w, out=g)


def _column_sum(t, length):
    """fp32 column sums of the [R, 128] tensor ``t`` (R a multiple of ``length``), two-stage over [R / length, length, 128]
    (``t.sum(0)`` of the flat tensor is a 70 us reduction at L 256, this 7)."""
    return t.view(-1, length, t.shape[-1]).sum(1, dtype=torch.float32).sum(0)


def _out_bias_grad(dy, drop, B, L, trans):
    """sum over the rows (b, i, j) of dy o drop[b, j] (fp32 [128]): the dropout scale belongs to the row's last index in the kernels' row order
    (the ending node's pair rows are transposed: j is the pair's first index there)."""
    s = dy.view(B, L, L, C).sum(2 if trans else 1, dtype=torch.float32)  # [B, L (j), C]
    if drop.numel():
        s = s * drop.view(B, L, C).float()
    return s.sum((0, 1))
