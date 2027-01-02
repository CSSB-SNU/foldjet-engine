"""The AF3 atom transformer block on H100 (sm_90a): tensor-core row kernels on wgmma (the A operand from registers; bf16 or TF32) and
the mma.sync window attention, no tcgen05, cuBLAS only for the weight gradients.

The gate is ``AtomDiT._supports_cuda`` (modules/atom_dit.py). fp32 activations and parameters (no autocast)
run the TF32 kernels; operands are rounded to nearest tf32, the residual stream, LayerNorms, softmax and every stored activation stay fp32.

    inference  cond90 (hoisted) -> pre90 -> window attention -> post90
    training   the same forward saving its activations; tr_bwd90 -> post_bwd90 -> window attention backward -> pre_bwd90 (pre_bwd90_par:
               the parallel K / V AdaLN) -> cond_bwd90 -> finalize90. The slid window (AF3 "slide", IntelliFold2 "slide_qblock"): the clipped
               kernels for every window, the five edge windows recomputed and differentiated by the edge kernels (dit_variants edge.cu), and
               the TAIL windows (every query window past the last real one; they all read the last 128 real atoms) by its tail kernels.
"""

# history: docs/version_history/kernels.integrations.local_dit_h100.md

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable
from typing import cast

import torch
from torch.autograd.function import once_differentiable

from foldjet_engine.fp8 import env as _fp8_env
from foldjet_engine.kernels import _capture
from foldjet_engine.kernels import shared_forms as _sf
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._tf32 import tf32_matmul
from foldjet_engine.kernels.integrations import local_dit as _ld

#: EXPERIMENTAL, opt-in (default off): the bf16 inference forward runs row-kernel GEMMs on e4m3 wgmma (``sm90_atom.f8``). The kernels it
#: covers:
#: ``"pre"`` (q | gate | k | v projections, pre90_f8) and / or ``"post"`` (out-projection, SwiGLU, squeeze, post90_f8). Set by
#: ``FOLDJET_ENGINE_ATOMDIT_FP8`` at import (``1`` / ``all``: both; ``pre``; ``post``) or ``enable_fp8()``. Training, fp32 and the options
#: outside
#: ``sm90_atom.f8.OPTIONS`` keep the bf16 / TF32 kernels. docs/fp8.md, "Atom DiT".
_FP8_PARTS = ("pre", "post")


def _fp8_parts(value: bool | str | Iterable[str] | None) -> frozenset:
    if value is True or value in ("1", "all"):
        return frozenset(_FP8_PARTS)
    if not value or value == "0":
        return frozenset()
    parts = frozenset(str(value).split(",")) if isinstance(value, str) else frozenset(value)
    if not parts <= set(_FP8_PARTS):
        raise ValueError(f"FP8 parts must be among {_FP8_PARTS}, got {sorted(parts)}")
    return parts


FP8_ROWS: frozenset = _fp8_parts(_fp8_env("FOLDJET_ENGINE_ATOMDIT_FP8", ""))
#: Route call counters (``foldjet_engine.fp8.route_stats()``; plain ints at Python call time, never inside a kernel or graph replay):
#: ``calls`` = forward calls that took the e4m3 row kernels, ``pre`` / ``post`` = of those, per part; ``fallbacks`` = calls the route is on
#: for
#: (``FP8_ROWS`` set) that ran bf16 instead, with the first failing gate counted in ``why_save`` (training forward) / ``why_tf32`` /
#: ``why_opts``
#: (options outside ``f8.OPTIONS``) / ``why_cond`` (per-sample conditioning).
STATS = {"calls": 0, "pre": 0, "post": 0, "fallbacks": 0, "why_save": 0, "why_tf32": 0, "why_opts": 0, "why_cond": 0}
#: EXPERIMENTAL, opt-in (default 0 = off): colabfold-cuda's approximate atom attention forms on the inference forward
#: (``sm100_atom_local/lattn90_cfa.cu``, MODE bits ``CFA_*`` there; ``FOLDJET_CF_ATOM_APPROX`` at import, or set ``CF_APPROX[0]``).
#: With CFA_F16 the bf16 pre kernels store q / k / v as f16 (``QKV_F16``); where that producer cannot (fp32 blocks, a slid key window,
#: the e4m3 pre) they are converted in torch, an accuracy-only route. ``CF_OVF[0]``: an optional int32 [1] counter of PVH redos.
CF_APPROX: list = [int(__import__("os").environ.get("FOLDJET_CF_ATOM_APPROX", "0") or 0)]
CF_OVF: list = [None]
#: the route serves padded atom counts N >= CF_MIN_N only (FOLDJET_CF_ATOM_APPROX_MIN_N; measured: see c3/reports/e6.md)
CF_MIN_N: list = [int(__import__("os").environ.get("FOLDJET_CF_ATOM_APPROX_MIN_N", "2048") or 0)]
#: Boltz-2 (UP, ``post90_f8up``): the route needs at least this many (padded) atoms per sample. H100, CUDA graph, A = 5: the e4m3 block
#: is 4 % slower at 512 / 1024 atoms (35.2 / 38.1 against 33.8 / 36.8 us), 24 / 16 / 18 % faster at 2048 / 4096 / 8192
#: (49.0 / 83.9 / 143.0 against 64.2 / 99.9 / 175.1 us)
FP8_UP_MIN_N = 2048


def _pack8_on(p: dict, weights: list, f8mod) -> dict:
    """The e4m3 pack of the block whose bf16 pack is ``p``. An eager call keeps it in ``p`` (the bf16 entry of the same weights at the same
    version, so the same lifetime): a sampler's next calls read one dict key instead of a second pack lookup and the 27-tensor key of
    ``f8.pack8`` (eager AF3 FoldBench, 2400 calls per forward: ~0.06 s of host time at 28 tokens). A capture always asks
    ``pack8`` (its scope rules: a capture with grad off reads the eager entry)."""
    if _capture._graph_capture_id() is not None:
        return f8mod.pack8(weights)
    p8 = p.get("_f8")
    if p8 is None:
        p8 = p["_f8"] = f8mod.pack8(weights)
    return p8


def enable_fp8(on: bool | str | Iterable[str] = True) -> frozenset:
    """Switch the e4m3 row-kernel route: True / "all" (both kernels), "pre", "post", an iterable of those, or False; returns the previous parts."""
    global FP8_ROWS
    prev, FP8_ROWS = FP8_ROWS, _fp8_parts(on)
    return prev


DS, DC, DP, NH = 128, 128, 16, 4
_NW = 27  # the canonical leaves (local_dit.WEIGHTS + CROSS_WEIGHTS); a model's option leaves follow them (KQLN: wq bq wk bk)
F32 = torch.float32
BF = torch.bfloat16
_HOIST_COND: dict = _capture.weight_cache("local_dit_h100.hoist_cond")
_HOIST_BIAS: dict = _capture.weight_cache("local_dit_h100.hoist_bias")
_HOIST_EDGES: dict = _capture.weight_cache(
    "local_dit_h100.hoist_edges"
)  # (pair tensor, LN / bias weights) -> the slid edge windows' indices, key mask and pair bias


def _edge_ext():
    """The slid edge window kernels (kernels/dit_variants/cuda/edge.cu, sm_90a; the A100 atom path builds the same source for sm_80)."""
    from foldjet_engine.kernels.dit_variants import cuda

    return cuda.edge_ext()


def _edge_tables(z, gamma, wb, n, kmask, n0, qblock=False, uid=None):
    """What the slid edge windows read that does not change between the steps of a fold: the five window indices [5], their key positions
    [5, 128] and their pair bias [5, h, 32, 128] (fp32, natural units, -inf off the valid keys: ``edge_bias_fwd``, the pair LayerNorm and
    projection of those windows only). It depends on the real atom count, the pair and the block's LN / bias weights, so inference builds it
    once per pair (``_HOIST_EDGES``) and reads it at every step."""
    # one small kernel (edge.cu ``edge_index``): the indices, key positions and key validity (conformer mask included) of the five windows
    # --
    # not the ~20 torch int64 launches of the same arithmetic, which a graph that remakes the tables at every replay paid every time
    idx, keys, valid = _edge_ext().edge_index(kmask, uid, n, n0, qblock, z)
    ebias = _edge_ext().edge_bias_fwd(z[idx].contiguous(), gamma.float().contiguous(), wb.float().contiguous(), valid, _ld.EPS)
    return idx, keys.contiguous(), ebias


def tail_info(kmask, n0: int, qblock: bool, like: torch.Tensor) -> torch.Tensor:
    """[t0, s, n_real] (int64, on the device; one small kernel, ``tail_info`` of edge.cu) of the slid window's TAIL: the query windows
    ``w >= t0 = max(last + 1, 2)`` (``last = (n_real - 1) // 32``, the last window holding a real atom; windows 0 and 1 are edge windows) hold
    padding queries only and all read the same keys ``[s, s + 128)``, ``s = max(n_rule - 128, 0)`` (``n_rule``: ``n_real``, or rounded up to a
    whole query window for ``slide_qblock``), the valid ones those below ``n_real`` (``atom_dit._window_positions``; a padding query is spared
    the conformer mask). ``kmask``: the bool valid keys [n], real atoms first (None: ``n0`` real atoms); ``like``: a tensor on the device. No
    host read."""
    return _edge_ext().tail_info(kmask, n0, qblock, like)


def tail_loop(n0: int) -> int:
    """The query windows the tail kernels run over: those of the caller's ``n0`` atoms (the kernels' own padding to a multiple of 128 is cut
    from the output, so its windows are not computed)."""
    return (n0 + 31) // 32


def _tail_tables(zs, gamma, wb, kmask, n0, qblock=False):
    """The tail of the slid window (``tail_info``): (info [3], the tail windows' pair bias tb [G, nloop, h, 32, 128] fp32, natural units, -inf
    off the valid keys; ``tail_bias_fwd``, written for the windows from t0 on only), one bias per pair ``zs[g]``. Inference hoists it with the
    edge tables."""
    info = tail_info(kmask, n0, qblock, zs[0])
    tb = torch.empty(len(zs), tail_loop(n0), NH, 32, DS, device=zs[0].device, dtype=F32)
    ext = _edge_ext()
    for g, z in enumerate(zs):
        ext.tail_bias_fwd(z, gamma.float().contiguous(), wb.float().contiguous(), info, _ld.EPS, tb[g])
    return info, tb


def _slid_tail(o, q, k, v, tail, a, n):
    """Overwrite the attention output ``o`` [A, N, 128] of the tail windows (``tail_info``) with the attention over their slid keys
    (``tail_attn_fwd``; sample ``i`` reads pair ``i % G``). The window count is read on the device: a call without a padding window launches
    and returns."""
    info, tb = tail
    _edge_ext().tail_attn_fwd(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), info, tb, o.view(a, n, DS))


def tail_chunks(a: int, nloop: int) -> tuple[int, int]:
    """(SC, WC): the sample chunks of the tail dq / d bias kernel (up to 8; the partial d bias [SC, nloop, h, 32, 128] fp32 kept under 64 MB)
    and the window chunks of its dk / dv kernel (CTAs (sample, head, chunk): about 512 of them, up to 16 chunks; partials [WC, A, 128, 256])."""
    return max(1, min(a, 8, 1024 // max(nloop, 1))), max(1, min(16, nloop, 512 // (a * NH)))


def _slid_tail_bwd(do, dd, q, k, v, tail, a, n):
    """The tail windows' backward before the window kernels (after ``_slid_edges_bwd``; one pair, training): ``tail_bwd`` takes their dq
    (``dqt``), the dk / dv of the shared keys (``dkvt`` fp32) and d bias (``dtbp``, sample-chunk partials), then zeroes their rows of ``do`` /
    ``dd`` so the kernels give them nothing. -> what ``_slid_tail_add`` adds."""
    info, tb = tail
    nloop = tb.shape[1]
    dev = q.device
    dqt = torch.empty(a, n, DS, device=dev, dtype=q.dtype)
    sc, wc = tail_chunks(a, nloop)
    dkvt = torch.empty(wc, a, DS, 2 * DS, device=dev, dtype=F32)
    dtbp = torch.empty(sc, nloop, NH, 32, DS, device=dev, dtype=F32)
    _edge_ext().tail_bwd(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), do.view(a, n, DS), dd, info, tb, dqt, dkvt, dtbp)
    return dqt, dkvt, dtbp


def _slid_tail_add(tails, tail, dp, dz, z, gamma, wb, a, n):
    """Add ``_slid_tail_bwd``'s gradients: dq of the tail rows and dk / dv of the shared keys into ``dp[:, 128:512]`` (``tail_bwd_apply``, after
    ``edge_bwd_apply``), and the tail windows' pair LayerNorm / projection backward into ``dz`` (in place, ``tail_bias_bwd``). -> the extra
    d gamma_pair [16] and d Wb [h, 16]."""
    info, tb = tail
    dqt, dkvt, dtbp = tails
    ext = _edge_ext()
    ext.tail_bwd_apply(dp[:, DS:], info, dqt, dkvt, a, n, tb.shape[1])
    part = ext.tail_bias_bwd(z, gamma.float().contiguous(), wb.float().contiguous(), dtbp, info, dz, _ld.EPS)
    tot = part.sum(0)
    return tot[:DP], tot[DP:].view(NH, DP)


def _slid_edges(o, q, k, v, tables, a, groups, n):
    """Overwrite the attention output ``o`` [A, N, 128] of the windows whose slid key window is not the clipped one with the attention
    over their slid key windows. Those are windows 0 and 1 and the last three real windows (a window ends at ``32 w + 80``, so at most three
    end past the last real atom): five windows chosen on the device from the real atom count, so there is no host read and the call can be
    captured. A window chosen twice is computed twice with the same result.

    One pair: ``edge_attn_fwd`` (fp32 in the kernel). ``a`` samples laid out [a / G][G] over G > 1 pairs (bf16 inference only): the kernel
    once per pair on that pair's samples (strided [a / G] rows: a contiguous copy in and out). The five windows and their key positions
    depend on the real atom count only, which the G pairs of one input share; only the bias differs. ``tables``: one ``_edge_tables`` per
    pair."""
    idx, keys, _ = tables[0]
    if groups == 1:
        if q.dtype == BF and os.environ.get("FOLDJET_ATOM90_R2_EDGE", "1") != "0":
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            atom90_train.edge_attn_fwd_bf16(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), keys, idx, tables[0][2], o.view(a, n, DS))
        else:
            _edge_ext().edge_attn_fwd(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), keys, idx, tables[0][2], o.view(a, n, DS))
        return
    ext = _edge_ext()
    ag = a // groups
    for g, t in enumerate(tables):
        qg, kg, vg = (x.view(ag, groups, n, DS)[:, g].contiguous() for x in (q, k, v))
        og = o.view(ag, groups, n, DS)[:, g].contiguous()
        ext.edge_attn_fwd(qg, kg, vg, keys, idx, t[2], og)
        o.view(ag, groups, n, DS)[:, g].copy_(og)


def _slid_edges_bwd(do, dd, q, k, v, tables, a, n):
    """The edge windows' backward before the window kernels (one pair, training): ``edge_bwd_compute`` takes their dq / dk / dv (fp32 side
    buffers) and d bias (per sample) and zeroes their rows of ``do`` / ``dd``, so the kernels give them no dq / dk / dv / dbias (their
    forward output was replaced). A window chosen twice counts once. -> what ``_slid_edges_add`` adds once the kernels wrote dp and dz."""
    idx, keys, ebias = tables
    if q.dtype == BF and os.environ.get("FOLDJET_ATOM90_R2_EDGE", "1") != "0":
        from foldjet_engine.kernels.swa_dit.cuda import atom90_train

        return atom90_train.edge_bwd_compute_bf16(
            q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), do.view(a, n, DS), dd, keys, idx, ebias
        )
    dev = q.device
    dqe = torch.empty(a, 5, 32, DS, device=dev, dtype=F32)
    dke = torch.empty(a, 5, DS, DS, device=dev, dtype=F32)
    dve = torch.empty(a, 5, DS, DS, device=dev, dtype=F32)
    dbp = torch.empty(a, 5, NH, 32, DS, device=dev, dtype=F32)
    _edge_ext().edge_bwd_compute(
        q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), do.view(a, n, DS), dd, keys, idx, ebias, dqe, dke, dve, dbp
    )
    return dqe, dke, dve, dbp


def _slid_edges_add(edges, tables, dp, dz, z, gamma, wb, a, n, *, z_edge=None):
    """Add ``_slid_edges_bwd``'s gradients: dq / dk / dv into ``dp[:, 128:512]`` (``edge_bwd_apply``: one CTA per (sample, head, 8 columns)
    adds the five windows in order, deterministic), and the pair LayerNorm / projection backward of the edge windows' bias
    (``edge_bias_bwd``) into ``dz`` at the edge windows. -> dz, the extra d gamma_pair [16] and d Wb [h, 16]."""
    idx, keys, _ = tables
    dqe, dke, dve, dbp = edges
    ext = _edge_ext()
    if dqe.dtype == BF:
        from foldjet_engine.kernels.swa_dit.cuda import atom90_train

        atom90_train.edge_bwd_apply_bf16(dp[:, DS:], keys, idx, dqe, dke, dve, a, n)
        dbp_sum = atom90_train.reduce_f32_dim0(dbp)
    else:
        ext.edge_bwd_apply(dp[:, DS:], keys, idx, dqe, dke, dve, a, n)
        dbp_sum = dbp.sum(0)
    ze = z[idx].contiguous() if z_edge is None else z_edge
    dz_e, part = ext.edge_bias_bwd(ze, gamma.float().contiguous(), wb.float().contiguous(), dbp_sum, _ld.EPS)
    dz.index_add_(0, idx, dz_e.to(dz.dtype))
    tot = part.sum(0)
    return dz, tot[:DP], tot[DP:].view(NH, DP)


# --------------------------------------------------------------------------------------------------------------------- the ops
def _shared(cond) -> bool:
    """One conditioning for every sample: an expanded view (stride 0 over the samples) of [1, 1, N, 128]. The modulation tables are made
    once per atom instead of once per atom and sample, and read modulo N."""
    return cond.shape[0] > 1 and cond.stride(0) == 0 and cond.stride(2) == DC and cond.stride(3) == 1


def _dims(single):
    """(samples, real atoms, padded atoms, rows): the samples are the A x G rows of ``single`` [A, G, N, d] (G distinct pairs, one per
    trunk_seed; G = 1 for every training call), laid out [A][G]."""
    a, g, n0, _ = single.shape
    n = _ld._padded_length(n0)
    return a * g, n0, n, a * g * n


def _padded_keys(mask, uid, n0, n):
    """(the valid-key bytes [n] or None, the conformer ids [n] padded with -1 or None) of the caller's [1, N] ``mask`` / ``uid``."""
    u = None
    if uid is not None:
        u = (uid[0] if n == n0 else torch.nn.functional.pad(uid[0], (0, n - n0), value=-1)).contiguous()
    return _ld._keys(mask, n0, n), u


def _fwd_fake(
    single,
    cond,
    pair,
    mask,
    weights,
    save,
    parallel_kv=0,
    slide=False,
    qblock=False,
    ident=False,
    pars=False,
    noout=False,
    up=False,
    kqln=False,
    kq_eps=1e-5,
    eps=1e-5,
    uid=None,
):
    out = torch.empty_like(single)
    if not save:
        return [out]
    a, _n0, n, m = _dims(single)
    dt, dev = single.dtype, single.device
    t = lambda *shape, d=dt: torch.empty(*shape, device=dev, dtype=d)
    return [
        out,
        t(NH, n // 32, 32, 128, d=F32),
        t(n if _shared(cond) else m, 768),
        t(n if _shared(cond) else m, 256),
        t(m, DS),
        t(m, DS),
        t(m, DS),
        t(m, DS),
        t(m, DS),
        t(0 if parallel_kv == 2 else m, DS),  # xkv (one AdaLN: x1, an empty slot)
        t(m, DS),
        t(a, NH, n, d=F32),
        t(m, DS),
        t(m, DS),
        t(m, DS),
        t(m, DS),
        t(m if kqln else 0, 2 * DS),  # qkr: the raw q | k (KQLN)
        t(5 if slide else 0, d=torch.int64),  # e_idx
        t(5 if slide else 0, DS, d=torch.int64),  # e_keys
        t(5 if slide else 0, NH, 32, DS, d=F32),  # e_bias
        t(3 if (slide and mask is not None) else 0, d=torch.int64),  # t_info
        t(1 if (slide and mask is not None) else 0, tail_loop(_n0) if (slide and mask is not None) else 0, NH, 32, DS, d=F32),  # t_tb
    ]


@opaque(fake=_fwd_fake, name="local_dit_h100_fwd")
def _fwd(
    single: torch.Tensor,
    cond: torch.Tensor,
    pair: torch.Tensor,
    mask: torch.Tensor | None,
    weights: list[torch.Tensor],
    save: bool,
    parallel_kv: int = 0,
    slide: bool = False,
    qblock: bool = False,
    ident: bool = False,
    pars: bool = False,
    noout: bool = False,
    up: bool = False,
    kqln: bool = False,
    kq_eps: float = 1e-5,
    eps: float = 1e-5,
    uid: torch.Tensor | None = None,
    out16: bool = False,
) -> list[torch.Tensor]:
    """``single`` fp32 with a bf16 ``cond`` is the SF32 route (bf16 operands, the residual stream in fp32: ``sm90_atom`` option SF32), the
    output then fp32 and, with ``out16``, followed by its bf16 copy.
    ``mask`` / ``uid``: the CALLER's bool key mask / conformer ids [1, N] (unpadded): the hoisted tables are keyed on them and pad them in
    their builds (a padded copy made per call is a new tensor every call: the tables missed at every call of an N that is not a multiple of
    128, and a captured step remade them in every replay).
    ``parallel_kv``: the K / V source (0 chained, 1 AF3 parallel, 2 one AdaLN); ``ident`` / ``pars`` / ``eps`` / ``uid``: the model options
    (``options``, ``run_block``); ``slide``: its slid key window (``qblock``: IntelliFold2's rule); the
    saved ``o`` holds the slid edge windows' output, ``lse`` the clipped kernel's (``_bwd`` takes those windows from torch).
    The block output [A, 1, N, 128] and, when ``save``, the tensors the backward reads (bias2, mod, mkv, q, k, v, sg, x1, xkv, o, lse, u, a2,
    x2, t): fresh tensors."""
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90
    from foldjet_engine.kernels.augmented_attention.cuda import (
        sm100_atom_local as local,
    )

    sf32 = single.dtype == F32 and cond.dtype == BF
    tf32 = single.dtype == F32 and not sf32
    a, _n0, n, m = _dims(single)
    groups = single.shape[1]
    if sf32 and save:
        raise ValueError("an fp32 stream beside bf16 conditioning: inference only")
    if groups > 1 and (tf32 or sf32 or save):
        raise ValueError("G distinct pairs: bf16 inference only (the TF32 twin and the backward keep one bias)")
    attn = local.attn_fwd_mma32 if tf32 else local.attn_fwd_mma
    opts = (
        (("IDENT",) if ident else ())
        + (("PARS",) if pars else ())
        + (("NOOUT",) if noout else ())
        + (("KQLN",) if kqln else ())
        + (("UP",) if up else ())
    )
    sopts = (*opts, "SF32") if sf32 else opts  # pre90 / post90 read the fp32 stream
    wup = weights[_NW + (4 if kqln else 0)] if up else None  # the up-gate weight, after the flat q / k LN leaves
    kq = None  # [wq | bq | wk | bk] of the flat q / k LN (RF3): one stacked fp32 form per weight version at inference
    if kqln:
        kqw = tuple(weights[_NW : _NW + 4])

        def _stack():
            return torch.stack([w.float() for w in kqw]).contiguous()

        kq = _stack() if save else _sf.inference_forms("h100_atom_kq_ln", kqw, _stack)
    weights = weights[:_NW]
    with torch.cuda.device(single.device):
        p = k90.pack([*weights, wup] if up else weights, tf32)  # UP: + W_u chunks beside [Wa_j; Wb_j]
        from foldjet_engine.kernels.augmented_attention.cuda.sm90_atom import f8 as f8mod

        # the opt-in e4m3 row kernels (FP8_ROWS): bf16 inference, options inside f8.OPTIONS only, a conditioning shared by the samples (the
        # sampler step; with per-sample tables the route measured slower: A = 1, 4096 atoms 1.09x)
        f8 = (
            FP8_ROWS
            if (
                FP8_ROWS
                and not save
                and not tf32
                and not sf32
                and set(opts) <= f8mod.OPTIONS
                and _shared(cond)
                and (not up or n >= FP8_UP_MIN_N)
            )
            else frozenset()
        )
        if f8:  # observability only (fp8.route_stats())
            STATS["calls"] += 1
            for _p in f8:
                STATS[_p] += 1
        elif FP8_ROWS:
            STATS["fallbacks"] += 1
            STATS["why_save" if save else "why_tf32" if tf32 else "why_opts" if not set(opts) <= f8mod.OPTIONS else "why_cond"] += 1
        p8 = _pack8_on(p, [*weights, wup] if up else weights, f8mod) if f8 else None
        s2 = _ld._padded(single, n).reshape(m, DS).contiguous()
        shared = _shared(cond)
        nmod = groups * n if shared else m  # shared: one conditioning per (group, atom), read modulo G N (rows are [A][G][N])
        hoist = not save
        wkey = (_capture.tensor_ids(weights), parallel_kv, ident, pars, eps) if hoist else None
        # the kernels' key bytes / conformer ids at the padded length: made once per call without the hoist, inside the builds with it
        padded_keys = None if hoist else _padded_keys(mask, uid, _n0, n)

        def keys():
            return padded_keys if padded_keys is not None else _padded_keys(mask, uid, _n0, n)

        # The hoisted tables' builds derive everything from the inputs they are keyed on (cond, pair) and the weights: a hit skips the
        # padding copies too, and kernels._capture.refresh_static_inputs can remake them in place from a new item's inputs.
        def tables():
            c2 = (_ld._padded(cond[:1], n).reshape(groups * n, DC) if shared else _ld._padded(cond, n).reshape(m, DC)).contiguous()
            return k90.cond_fwd(c2, p, tf32, options=opts)

        mod, mkv = _ld._hoisted(_HOIST_COND, cond, (wkey, n), tables) if hoist else tables()

        def trunks():
            return [_ld._trunk(pair[g : g + 1], n).contiguous() for g in range(groups)]

        # the opt-in approximate attention (default 0: off): bf16 inference only (fp32 blocks and training keep main's path), padded N >= CF_MIN_N
        cfm = 0 if (save or tf32 or sf32 or n < CF_MIN_N[0]) else CF_APPROX[0]  # sf32 (design: fp32 stream): not measured with the cf forms
        cf16 = bool(cfm & local.CFA_F16) and not tf32 and not slide and "pre" not in f8  # q / k / v stored f16 by the pre kernel
        pb = local.pair_bias_mma_h if cfm & local.CFA_B16 else local.pair_bias_mma

        def pair_bias():
            kmask, u = keys()
            biases = [pb(zg, p["gamma"], p["wbias"], kmask, n) for zg in trunks()]
            if u is not None:  # Chai-1: a real query sees only the keys of its own conformer
                same = _same_conformer(u, kmask, n)
                for b in biases:
                    b.masked_fill_(~same[None], float("-inf"))
            return biases[0] if groups == 1 else torch.stack(biases).contiguous()  # [G, 4, nwin, 32, 128]

        # keyed on the caller's mask / uid (and N): stable across the calls of a sampler and its captured steps
        mk = (_n0, None if mask is None else _ld._tkey(mask), None if uid is None else _ld._tkey(uid)) if hoist else None
        also = tuple(t for t in (mask, uid) if t is not None)
        bkey = (wkey, n, mk) if not cfm & local.CFA_B16 else (wkey, n, mk, "cfa_b16", local.CFA_PB[0])
        bias2 = _ld._hoisted(_HOIST_BIAS, pair, bkey, pair_bias, also) if hoist else pair_bias()
        use_fp8_train = (
            save
            and (not tf32)
            and (not sf32)
            and (not up)
            and (not ident)
            and (not noout)
            and (not pars)
            and (not kqln)
            and shared
            and (a % 4 == 0)
            and (n % 32 == 0)
            and (m >= 4096)
            and (os.environ.get("FJE_ATOM_DIT_FP8", "0") == "1")
        )
        use_r4_prefwd = (
            (not tf32)
            and (not sf32)
            and (not kqln)
            and (not ident)
            and (m >= 8192 or use_fp8_train)
            and ("pre" not in f8)
            and os.environ.get("FOLDJET_ATOM90_R4_PREFWD", "1") != "0"
        )
        if save:
            if use_r4_prefwd:
                from foldjet_engine.kernels.swa_dit.cuda import atom90_train

                q, sg, k, v, x1, xkv = atom90_train.pre_fwd_bf16(
                    s2, mod, mkv, p, save=True, eps=eps, nmod=nmod, parallel_kv=parallel_kv, fp8_io=use_fp8_train
                )
                qkr = s2.new_empty(0, 2 * DS)
            else:
                q, sg, k, v, x1, xkv, *rest = cast(
                    "tuple[torch.Tensor, ...]",
                    k90.pre_fwd(
                        s2, mod, mkv, p, tf32, save=True, eps=eps, nmod=nmod, parallel_kv=parallel_kv, options=opts, kq=kq, kq_eps=kq_eps
                    ),
                )
                qkr = rest[0] if kqln else s2.new_empty(0, 2 * DS)
        elif "pre" in f8:
            q, sg, k, v = f8mod.pre_fwd8(s2, mod, mkv, p8, eps=eps, nmod=nmod, parallel_kv=parallel_kv, options=opts, kq=kq, kq_eps=kq_eps)
        elif use_r4_prefwd:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            q, sg, k, v = atom90_train.pre_fwd_bf16(
                s2, mod, mkv, p, save=False, eps=eps, nmod=nmod, parallel_kv=parallel_kv
            )
        else:
            q, sg, k, v = cast(
                "tuple[torch.Tensor, ...]",
                k90.pre_fwd(
                    s2,
                    mod,
                    mkv,
                    p,
                    tf32,
                    eps=eps,
                    nmod=nmod,
                    parallel_kv=parallel_kv,
                    options=sopts + (("QKV_F16",) if cf16 else ()),
                    kq=kq,
                    kq_eps=kq_eps,
                ),
            )
        use_r2_attn = (not cfm) and (not tf32) and (not sf32) and (a >= 2) and os.environ.get("FOLDJET_ATOM90_R2_ATTN", "1") != "0"
        if cfm:
            want = torch.float16 if cfm & local.CFA_F16 else torch.bfloat16
            qkv = [t.view(a, n, DS) for t in (q, k, v)]
            qkv = [t.view(torch.float16) if cf16 else t.to(want) for t in qkv]
            o, lse = local.attn_fwd_cfa(*qkv, bias2, cfm, groups, CF_OVF[0])
            if tf32:
                o = o.float()
        elif use_r2_attn:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            o, lse = atom90_train.attn_fwd_bf16(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), bias2, groups=groups)
        else:
            o, lse = attn(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), bias2, **({"groups": groups} if groups > 1 else {}))
        e_idx = s2.new_empty(0, dtype=torch.int64)
        e_keys = s2.new_empty(0, DS, dtype=torch.int64)
        e_bias = s2.new_empty(0, NH, 32, DS, dtype=F32)
        t_info = s2.new_empty(0, dtype=torch.int64)
        t_tb = s2.new_empty(0, 0, NH, 32, DS, dtype=F32)
        if slide:
            opt_on = os.environ.get("FOLDJET_ATOM90_FUSED_WGRAD", "1") != "0"
            has_tail = (mask is not None) or (not opt_on)

            def edges():
                kmask, u = keys()
                zs = trunks()
                gamma, wb = weights[_ld._GAMMA], weights[_ld._WBIAS]
                return (
                    [_edge_tables(zg, gamma, wb, n, kmask, _n0, qblock, u) for zg in zs],
                    _tail_tables(zs, gamma, wb, kmask, _n0, qblock) if has_tail else None,
                )

            edge_tables, tail = _ld._hoisted(_HOIST_EDGES, pair, (wkey, n, mk, qblock), edges, also) if hoist else edges()
            _slid_edges(o, q, k, v, edge_tables, a, groups, n)
            if tail is not None:
                _slid_tail(o, q, k, v, tail, a, n)
            if save:
                e_idx, e_keys, e_bias = edge_tables[0]
                if tail is not None:
                    t_info, t_tb = tail
        o = o.view(m, DS)
        if "post" in f8:
            out8 = f8mod.post_fwd8(s2, o, sg, mod, p8, eps=eps, nmod=nmod, options=opts)
            return [_ld._unpadded(out8.view(a // groups, groups, n, DS), single.shape)]
        if not save and sf32:
            res = k90.post_fwd(s2, o, sg, mod, p, tf32, eps=eps, nmod=nmod, options=sopts, out16=out16)
            outs = res if out16 else (res,)
            return [_ld._unpadded(t.view(a // groups, groups, n, DS), single.shape) for t in outs]
        use_r2_postfwd = (
            (not tf32)
            and (not sf32)
            and (not up)
            and (not noout)
            and (not pars)
            and (m >= 8192 or use_fp8_train)
            and os.environ.get("FOLDJET_ATOM90_R2_POSTFWD", "1") != "0"
        )
        if not save:
            if use_r2_postfwd:
                from foldjet_engine.kernels.swa_dit.cuda import atom90_train

                pout = atom90_train.post_fwd_bf16(s2, o, sg, mod, p, save=False, eps=eps, nmod=nmod)
            else:
                pout = cast(torch.Tensor, k90.post_fwd(s2, o, sg, mod, p, tf32, eps=eps, nmod=nmod, options=opts))
            return [_ld._unpadded(pout.view(a // groups, groups, n, DS), single.shape)]
        if use_r2_postfwd:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            out, u, a2, x2, t = atom90_train.post_fwd_bf16(s2, o, sg, mod, p, save=True, eps=eps, nmod=nmod, fp8_io=use_fp8_train)
        else:
            out, u, a2, x2, t = cast(
                "tuple[torch.Tensor, ...]", k90.post_fwd(s2, o, sg, mod, p, tf32, save=True, eps=eps, nmod=nmod, options=opts)
            )
        if parallel_kv == 2:  # one AdaLN: xkv is x1 (custom-op outputs may not alias: an empty slot, the backward reads x1)
            xkv = x1.new_empty(0, DS)
    return cast(
        "list[torch.Tensor]",
        [  # save: every slot was set above
            _ld._unpadded(out.view(a // groups, groups, n, DS), single.shape),
            bias2,
            mod,
            mkv,
            q,
            k,
            v,
            sg,
            x1,
            xkv,
            o,
            lse,
            u,
            a2,
            x2,
            t,
            qkr,
            e_idx,
            e_keys,
            e_bias,
            t_info,
            t_tb,
        ],
    )


def _bwd_fake(
    dy,
    single,
    cond,
    pair,
    kmask,
    weights,
    saved,
    parallel_kv=0,
    slide=False,
    qblock=False,
    ident=False,
    pars=False,
    noout=False,
    up=False,
    kqln=False,
    kq_eps=1e-5,
    eps=1e-5,
    uid=None,
):
    return [
        torch.empty_like(single),
        torch.empty_like(cond),
        torch.empty_like(pair),
        *(torch.empty_like(w) for w in weights),
    ]


@opaque(fake=_bwd_fake, name="local_dit_h100_bwd")
def _bwd(
    dy: torch.Tensor,
    single: torch.Tensor,
    cond: torch.Tensor,
    pair: torch.Tensor,
    kmask: torch.Tensor | None,
    weights: list[torch.Tensor],
    saved: list[torch.Tensor],
    parallel_kv: int = 0,
    slide: bool = False,
    qblock: bool = False,
    ident: bool = False,
    pars: bool = False,
    noout: bool = False,
    up: bool = False,
    kqln: bool = False,
    kq_eps: float = 1e-5,
    eps: float = 1e-5,
    uid: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """d single, d cond, d pair, then one gradient per parameter (its dtype). The flags: the forward's (``_fwd``)."""
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90
    from foldjet_engine.kernels.augmented_attention.cuda import (
        sm100_atom_local as local,
    )

    bias2, mod, mkv, q, k, v, sg, x1, xkv, o, lse, u, a2, x2, t, qkr, e_idx, e_keys, e_bias, t_info, t_tb = saved
    if parallel_kv == 2:  # one AdaLN for q and k / v: xkv is x1
        xkv = x1
    opts = (
        (("IDENT",) if ident else ())
        + (("PARS",) if pars else ())
        + (("NOOUT",) if noout else ())
        + (("KQLN",) if kqln else ())
        + (("UP",) if up else ())
    )
    wup = weights[_NW + (4 if kqln else 0)] if up else None  # the up-gate weight, after the flat q / k LN leaves
    kq = torch.stack([w.float() for w in weights[_NW : _NW + 4]]).contiguous() if kqln else None  # [wq | bq | wk | bk] of the flat q / k LN
    kq_leaves = weights[_NW : _NW + 4] if kqln else []
    weights = weights[:_NW]
    tf32 = single.dtype == F32
    a, _n0, n, m = _dims(single)
    dev = single.device
    # autocast off: a ``.backward()`` called inside an autocast region runs this under the caller's autocast state (autograd carries it to
    # the backward), and autocast would make the weight-gradient GEMMs below (``_mmT``, ``_cond_bwd_shared``) bf16 -- finalize90 reads
    # them as fp32 [rows, 128]: out of bounds (FoldJet R20: CUDA_ERROR_ILLEGAL_ADDRESS in finalize, Protenix v1 training step)
    with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
        s2 = _ld._padded(single, n).reshape(m, DS).contiguous()
        shared = _shared(cond)
        c2 = (_ld._padded(cond[:1], n).reshape(n, DC) if shared else _ld._padded(cond, n).reshape(m, DC)).contiguous()
        nmod = n if shared else m
        z = _ld._trunk(pair, n).contiguous()
        pw = [*weights, wup] if up else weights  # UP: + W_u chunks (tr_bwd90) and the [Wa; Wb; Wu]^T blocks 4, 5 (post_bwd90)
        p, pb = k90.pack(pw, tf32), k90.pack_bwd(pw, tf32)
        dyp = _ld._padded(dy.to(s2.dtype).contiguous(), n).reshape(m, DS).contiguous()
        fp8_io = x1.dtype == torch.uint8
        sh = (4, n, 1) if (shared and a % 4 == 0 and n % 32 == 0) else None  # grouped-sample reduction (4 samples per CTA group)
        use_r2_rowbwd = (
            (not tf32)
            and (not up)
            and (not ident)
            and (not noout)
            and (not pars)
            and (m >= 4096)
            and os.environ.get("FOLDJET_ATOM90_R2_ROWBWD", "1") != "0"
        )
        if use_r2_rowbwd:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            dt, hh, dab, dmod, cs_st = atom90_train.tr_bwd_bf16(dyp, t, mod, x2, p, pb, nmod=nmod, shared=sh)
        else:
            dt, hh, dab, dmod, cs_st = k90.tr_bwd(dyp, t, mod, x2, p, pb, tf32, nmod=nmod, shared=sh, options=opts)
        dp = torch.empty(m, 512, device=dev, dtype=s2.dtype)  # [dg | dq | dk | dv]
        if use_r2_rowbwd and sh is not None:
            da2, du, gated, do, dd, cs_so, cs_sc2 = atom90_train.post_bwd_bf16(
                dab, dyp, a2, mod, u, sg, o, pb, dmod, dp, n, eps=eps, nmod=nmod, shared=sh
            )
        else:
            da2, du, gated, do, dd, cs_so, cs_sc2 = k90.post_bwd(
                dab, dyp, s2 if pars else a2, mod, u, sg, o, pb, dmod, dp, n, tf32, eps=eps, nmod=nmod, shared=sh, options=opts
            )
        opt_on = os.environ.get("FOLDJET_ATOM90_FUSED_WGRAD", "1") != "0"
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        use_fused_wgrad = (not tf32) and opt_on
        wgrad_ovl_mode = (
            os.environ.get("FOLDJET_ATOM90_R4_WGRAD_OVERLAP", "cond_s12")
            if (use_fused_wgrad and shared and m >= 8192)
            else "0"
        )
        precomputed_act = None
        has_tail = slide and ((t_info.numel() > 0) or (not opt_on))
        if (
            slide
        ):  # the edge and tail windows: their do / dd rows zeroed for the window kernels, their gradients from the edge / tail kernels
            etab = (
                (e_idx, e_keys, e_bias)
                if (opt_on and e_idx.numel() > 0)
                else _edge_tables(z, weights[_ld._GAMMA], weights[_ld._WBIAS], n, kmask, _n0, qblock, uid)
            )
            edges = _slid_edges_bwd(do, dd, q, k, v, etab, a, n)
            if has_tail:
                ttab = (
                    (t_info, t_tb)
                    if (opt_on and t_info.numel() > 0)
                    else _tail_tables([z], weights[_ld._GAMMA], weights[_ld._WBIAS], kmask, _n0, qblock)
                )
                tails = _slid_tail_bwd(do, dd, q, k, v, ttab, a, n)
        use_r2_attn = (not tf32) and (a >= 2) and os.environ.get("FOLDJET_ATOM90_R2_ATTN", "1") != "0"
        if use_r2_attn:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            dbias = atom90_train.attn_bwd_bf16(
                q.view(a, n, DS),
                k.view(a, n, DS),
                v.view(a, n, DS),
                do.view(a, n, DS),
                bias2,
                lse,
                dd,
                dp[:, DS:],
            )
        else:
            dbias = local.attn_bwd_mma(
                q.view(a, n, DS),
                k.view(a, n, DS),
                v.view(a, n, DS),
                do.view(a, n, DS),
                bias2,
                lse,
                dd,
                dp[:, DS:],
                tf32,
            )
        dzk, dgamma_pair, dwb = local.pair_bias_bwd_mma(z, p["gamma"], p["wbias"], dbias)
        if slide:  # after the kernels wrote dp and dz: add the edge windows' dq / dk / dv / d z, then the tail windows'
            dz, dg_e, dwb_e = _slid_edges_add(edges, etab, dp, dzk, z, weights[_ld._GAMMA], weights[_ld._WBIAS], a, n)
            if has_tail:
                dg_t, dwb_t = _slid_tail_add(tails, ttab, dp, dz, z, weights[_ld._GAMMA], weights[_ld._WBIAS], a, n)
                dgamma_pair, dwb = dgamma_pair + dg_e + dg_t, dwb + dwb_e + dwb_t
            else:
                dgamma_pair, dwb = dgamma_pair + dg_e, dwb + dwb_e
        else:
            dz = dzk
        if kqln:  # the flat q / k LayerNorm backward on dp's dq / dk (after the attention backward and the edge windows)
            cs_kq = k90.kqln_bwd(dp, qkr, kq, tf32, kq_eps)
        use_r4_prebwd = (
            (not tf32)
            and (not ident)
            and (sh is not None)
            and (m >= 4096)
            and os.environ.get("FOLDJET_ATOM90_R4_PREBWD", "1") != "0"
        )
        if use_r4_prebwd:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            dx, dmkv, cs_sc1, cs_bs, cs_bq = atom90_train.pre_bwd_bf16(
                dp, x1, s2, mod, mkv, da2, pb, p, dmod, eps=eps, nmod=nmod, shared=sh, parallel_kv=parallel_kv
            )
        else:
            dx, dmkv, cs_sc1, cs_bs, cs_bq = k90.pre_bwd(
                dp, x1, s2, mod, mkv, da2, pb, p, dmod, tf32, eps=eps, nmod=nmod, shared=sh, parallel_kv=parallel_kv, options=opts
            )
        if wgrad_ovl_mode != "0" or fp8_io:
            # Launch unified 11-tile wgrad (BF16 or FP8 HBM transport) on side stream so it co-resides on all 132 SMs
            # with cond_bwd_sh90_v2 and wgrad_cond_f32_sm90.
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            act_partials, s_act, act_subtiles = atom90_train.alloc_wgrad_act_partials(m, up, dev, dev_idx, target_waves=1)
            ws = atom90_train.wgrad_side_stream(dev_idx)
            main_stream = torch.cuda.current_stream(dev)
            ev_ready = torch.cuda.Event()
            ev_ready.record(main_stream)
            ws.wait_event(ev_ready)
            if fp8_io:
                f8_specs = [
                    # (A, B, lda, ldb, ntm128, ntn128, sub_base, af8[0=bf16,1=e4m3,2=e5m2], bf8, ady, bdy, ainv, binv)
                    (dp.data_ptr(), x1.data_ptr(), dp.stride(0), x1.stride(0), 2, 1, 0, 0, 1, 0, 0, 1.0, 0.25),
                    (dp.data_ptr() + 256 * 2, xkv.data_ptr(), dp.stride(0), xkv.stride(0), 2, 1, 4, 0, 1, 0, 0, 1.0, 0.25),
                    (du.data_ptr(), gated.data_ptr(), du.stride(0), gated.stride(0), 1, 1, 8, 2, 1, 0, 0, 1.0, 0.25),
                    (dab.data_ptr(), x2.data_ptr(), dab.stride(0), x2.stride(0), 4, 1, 10, 2, 1, 0, 0, 1.0, 0.25),
                    (dt.data_ptr(), hh.data_ptr(), dt.stride(0), hh.stride(0), 1, 2, 18, 2, 1, 0, 0, 1.0, 0.25),
                ]
                for _t in (act_partials, dp, x1, xkv, du, gated, dab, x2, dt, hh):
                    _t.record_stream(ws)
                with torch.cuda.stream(ws):
                    atom90_train.launch_wgrad_subset_fp8(act_partials, m, s_act, act_subtiles, f8_specs, dev_idx)
            else:
                all_specs = [
                    (dp.data_ptr(), x1.data_ptr(), dp.stride(0), x1.stride(0), 2, 1, 0),
                    (dp.data_ptr() + 256 * 2, xkv.data_ptr(), dp.stride(0), xkv.stride(0), 2, 1, 4),
                    (du.data_ptr(), gated.data_ptr(), du.stride(0), gated.stride(0), 1, 1, 8),
                    (dab.data_ptr(), x2.data_ptr(), dab.stride(0), x2.stride(0), 4, 1, 10),
                    (dt.data_ptr(), hh.data_ptr(), dt.stride(0), hh.stride(0), 1, 2, 18),
                ]
                if up:
                    all_specs.append((dab.data_ptr() + 512 * 2, x2.data_ptr(), dab.stride(0), x2.stride(0), 2, 1, 22))
                for _t in (act_partials, dp, x1, xkv, du, gated, dab, x2, dt, hh):
                    _t.record_stream(ws)
                with torch.cuda.stream(ws):
                    atom90_train.launch_wgrad_subset_bf16(act_partials, m, s_act, act_subtiles, all_specs, dev_idx)
            ev_wgrad_done = torch.cuda.Event()
            ev_wgrad_done.record(ws)
            precomputed_act = (act_partials, s_act, act_subtiles, ev_wgrad_done)
        dcond_fused = None
        if shared:
            use_r2_cond = (
                (not tf32)
                and (cond.dtype == BF)
                and (n % 16 == 0)
                and os.environ.get("FOLDJET_ATOM90_R2_COND", "1") != "0"
            )
            if use_r2_cond:
                from foldjet_engine.kernels.swa_dit.cuda import atom90_train

                dcond_fused, nc, dmod, dmkv = atom90_train.cond_bwd_shared_bf16(
                    dmod.view(-1, n, 768),
                    dmkv.view(-1, n, 256),
                    c2,
                    weights,
                    a=a,
                    n0=_n0,
                    eps=_ld.EPS,
                    ident=ident,
                )
                c2g = c2.float()
            elif n % k90.ROWS == 0:  # one kernel: partial sums, the six products, LN backward
                dc, nc, dmod, dmkv = k90.cond_bwd_shared(dmod.view(-1, n, 768), dmkv.view(-1, n, 256), c2, pb, tf32, a, options=opts)
                c2g = c2.float()
            else:  # (unreached: n is a multiple of 128; the default block's conditioning only)
                dc, nc, dmod, dmkv, c2g = _cond_bwd_shared(dmod, dmkv, c2, weights, a, n)
        else:
            dc, nc = k90.cond_bwd(dmod, dmkv, c2, pb, tf32, options=opts)
            c2g = c2
        outs = [torch.empty(w.shape, device=dev, dtype=w.dtype) for w in weights]
        if use_fused_wgrad:
            from foldjet_engine.kernels.swa_dit.cuda import atom90_train

            out_dwu = torch.empty(wup.shape, device=dev, dtype=wup.dtype) if up and wup is not None else None
            atom90_train.wgrad_and_finalize_bf16(
                dp=dp,
                x1=x1,
                xkv=xkv,
                du=du,
                gated=gated,
                dab=dab,
                x2=x2,
                dt=dt,
                hh=hh,
                dmod=dmod,
                dmkv=dmkv,
                nc=nc,
                c2g=c2g,
                shared=shared,
                up=up,
                cs_sc1=cs_sc1,
                cs_bq=cs_bq,
                cs_so=cs_so,
                cs_sc2=cs_sc2,
                cs_st=cs_st,
                cs_bs=cs_bs,
                dgamma_pair=dgamma_pair,
                dwb=dwb,
                weights=weights,
                outs=outs,
                out_dwu=out_dwu,
                device_index=dev_idx,
                precomputed_act=precomputed_act,
            )
            dwu = out_dwu
        else:
            mm = lambda x, y: _mmT(x, y, tf32)
            dwgq = mm(dp[:, 0:256], x1)  # [dg | dq]^T x1 -> Wg, Wq
            dwkv = mm(dp[:, 256:512], xkv)  # [dk | dv]^T xkv -> Wk, Wv
            dwo = mm(du, gated)
            dwab = mm(dab[:, :512], x2)  # [Wa; Wb]
            dwu = mm(dab[:, 512:], x2) if up else None  # W_u (the up-gate)
            dwd = mm(dt, hh)
            dc1 = mm(dmod[:, 0:256], nc)  # d W' of (Ws1', Wb1')
            dc2 = mm(dmod[:, 384:640], nc)  # (Ws2', Wb2')
            dckv = mm(dmkv, nc)  # (Wkp', Wks')
            dwso = mm(dmod[:, 256:384], c2g)
            dwst = mm(dmod[:, 640:768], c2g)
            k90.finalize(
                {
                    "dwgq": dwgq,
                    "dwkv": dwkv,
                    "dwo": dwo,
                    "dwab": dwab,
                    "dwd": dwd,
                    "dc1": dc1,
                    "dc2": dc2,
                    "dckv": dckv,
                    "dwso": dwso,
                    "dwst": dwst,
                    "cs_sc1": cs_sc1,
                    "cs_bq": cs_bq,
                    "cs_so": cs_so,
                    "cs_sc2": cs_sc2,
                    "cs_st": cs_st,
                    "cs_bs": cs_bs,
                    "dgamma_pair": dgamma_pair,
                    "dwb": dwb,
                },
                weights,
                outs,
                dev_idx,
            )
    dsingle = _ld._unpadded(dx.view(a, 1, n, DS), single.shape)
    if dcond_fused is not None:
        dcond = dcond_fused
    elif shared:  # the gradient of the one shared row set, split evenly over the expanded view's A copies (autograd sums them back)
        dcond = _ld._unpadded(
            dc.view(1, 1, n, DC).to(cond.dtype).expand(a, 1, n, DC).contiguous(),
            cond.shape,
        )
    else:
        dcond = _ld._unpadded(dc.view(a, 1, n, DC), cond.shape)
    dpair = dz[: pair.shape[1]].reshape(pair.shape).to(pair.dtype)
    kq_grads = [cs_kq[128 * i : 128 * (i + 1)].to(w.dtype).clone() for i, w in enumerate(kq_leaves)] if kqln else []
    up_grads = [cast(torch.Tensor, dwu).to(cast(torch.Tensor, wup).dtype)] if (up and not use_fused_wgrad) else ([cast(torch.Tensor, dwu)] if up else [])
    return [dsingle, dcond, dpair, *outs, *kq_grads, *up_grads]


def _cond_bwd_shared(dmod, dmkv, c2, weights, a, n):
    """The conditioning backward on the N shared rows: the per-sample modulation gradients are summed over the samples (fp32), then one
    fp32 pass on [N, 128] rows (small: torch ops). -> dc / A (the A copies of the expanded input each get 1 / A of it), LN(c), the summed
    dmod / dmkv (fp32, the weight-gradient GEMM operands) and c in fp32."""
    f32 = torch.float32
    w = {nm: x.detach().float() for nm, x in zip(_NAMES, weights, strict=True)}
    ds = dmod.view(-1, n, 768).sum(0, dtype=f32)
    dk = dmkv.view(-1, n, 256).sum(0, dtype=f32)
    c = c2.float()
    mean = c.mean(-1, keepdim=True)
    var = ((c - mean) ** 2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(var + _ld.EPS)
    nrm = (c - mean) * rstd
    with _fp32_exact():
        d1 = ds[:, 0:128] @ w["sc1_w"] + ds[:, 128:256] @ w["bi1_w"]
        d2 = ds[:, 384:512] @ w["sc2_w"] + ds[:, 512:640] @ w["bi2_w"]
        dkv = dk[:, 0:128] @ w["kv_sc_w"] + dk[:, 128:256] @ w["kv_bi_w"]
        raw = ds[:, 256:384] @ w["so_w"] + ds[:, 640:768] @ w["st_w"]
    dn = d1 * w["g1"] + d2 * w["g2"] + dkv * w["gkv"]
    dc = rstd * (dn - dn.mean(-1, keepdim=True) - nrm * (dn * nrm).mean(-1, keepdim=True)) + raw
    return dc / a, nrm, ds, dk, c


@contextlib.contextmanager
def _fp32_exact():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _mmT(a, b, tf32):
    """a^T b -> fp32 (a, b [M, *] views; TF32 tensor cores for the fp32 path, bf16 products with fp32 accumulation otherwise)."""
    if a.dtype == F32 and not tf32:  # the shared-conditioning path's fp32 operands under a bf16 block: exact fp32
        with _fp32_exact():
            return torch.mm(a.t(), b)
    if tf32:
        with tf32_matmul():
            return torch.mm(a.t(), b)
    return torch.mm(a.t(), b, out_dtype=torch.float32)


_NAMES = (
    "g1",
    "sc1_w",
    "sc1_b",
    "bi1_w",
    "wq",
    "bq",
    "wk",
    "wv",
    "ln_pair",
    "wb",
    "wg",
    "wo",
    "so_w",
    "so_b",
    "g2",
    "sc2_w",
    "sc2_b",
    "bi2_w",
    "wa",
    "wb2",
    "wd",
    "st_w",
    "st_b",
    "gkv",
    "kv_sc_w",
    "kv_sc_b",
    "kv_bi_w",
)
_IDX = {n: i for i, n in enumerate(_NAMES)}


class _H100Block(torch.autograd.Function):
    """The whole block: forward saving what the backward kernels read, backward on the same warp-level kernels."""

    @staticmethod
    def forward(ctx, mask, uid, flags, single, cond, pair, *weights):
        out, *saved = _fwd(single, cond, pair, mask, list(weights), True, *flags, uid=uid)
        ctx.flags = flags
        ctx.save_for_backward(mask, uid, single, cond, pair, *saved, *weights)
        ctx.n_saved = len(saved)
        if out._is_view():  # the kernels' rows reshaped: hand back a tensor of its own (same storage, no copy), so a caller may write
            # into the block output in place while autograd records (a Function output that is a view refuses in-place writes)
            out = torch.empty(0, dtype=out.dtype, device=out.device).set_(
                out.untyped_storage(), out.storage_offset(), out.size(), out.stride()
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        mask, uid, single, cond, pair, *rest = ctx.saved_tensors
        saved, weights = rest[: ctx.n_saved], rest[ctx.n_saved :]
        n0 = single.shape[2]
        kmask, u = _padded_keys(mask, uid, n0, _ld._padded_length(n0))
        grads = _bwd(dy, single, cond, pair, kmask, list(weights), list(saved), *ctx.flags, uid=u)
        return (None, None, None, *grads)


# ------------------------------------------------------------------------------------------------ the models' options
# ONE atom DiT implementation for every block-local atom model (AtomDiTProtenix / OpenFold3 and the variants moved onto it): a model's
# differences are options of these kernels, read off the block's modules (``options``), and its parameters are mapped onto the 27 canonical
# leaves (``_leaf``; a part the model lacks is a cached constant leaf):
#   K / V source       kvm 0 chained (Protenix), 1 parallel (AF3), 2 one AdaLN for q and k / v (Boltz-2, RF3, Chai-1: pre90 par 2,
#                      pre_bwd90_sh; the K / V AdaLN leaves are zeros)
#   identity AdaLN     IDENT (Chai-1): tables of the raw c, scale 1 + W c (ln_cond leaf 1, scale bias leaf 1)
#   parallel block     PARS (RF3, Chai-1): the transition's AdaLN normalises the block input
#   no gating query    gate weight leaf 0: sigmoid(0) = 0.5 exactly ...
#   no out projection  ... and out-projection leaf 2 I (Chai-1): u = o exactly (bf16 and TF32: products by 0.5 and 2), du -> do exactly
#   conformer mask     uid (Chai-1): the other-conformer keys -inf in the pair bias (and in the slid edge windows)
#   AdaLN eps          the activations' AdaLN epsilon (Chai-1: 0.1)
_CONST: dict = {}


def _const(kind: str, shape, device) -> torch.Tensor:
    key = (kind, tuple(shape), str(device))
    t = _CONST.get(key)
    if t is None:
        if kind == "two_eye":
            t = 2.0 * torch.eye(shape[0], dtype=F32, device=device)
        else:
            t = torch.full(tuple(shape), 1.0 if kind == "one" else 0.0, dtype=F32, device=device)
        _CONST[key] = t
    return t


def _identity_adaln(ada) -> bool:
    return not hasattr(ada, "ln_cond")  # IdentityAdaptiveLayerNorm


def options(module) -> tuple | None:
    """(kvm, IDENT, PARS, NOOUT, UP, KQLN, its eps, AdaLN eps) of a block-local atom block, or None when the block is outside the kernels (mixed
    AdaLN forms or epsilons, a per-head q / k norm, a gating query with no out projection)."""
    a, t = module.attention, module.transition
    ident = _identity_adaln(a.ada_ln_in)
    adalns = [a.ada_ln_in, t.ada_ln_in] + ([a.ada_ln_kv] if hasattr(a, "ada_ln_kv") else [])
    if any(_identity_adaln(x) != ident for x in adalns) or len({x.ln_in.eps for x in adalns}) != 1:
        return None
    if not ident and any(x.ln_cond.eps != _ld.EPS for x in adalns):
        return None
    if a.use_qk_norm:
        return None  # the per-head q / k RMSNorm (no atom model)
    up = hasattr(t, "up")  # Boltz-2's up-gate transition silu(x Wa^T) (x Wb^T) (x Wu^T)
    if up and (t.up.bias is not None or tuple(t.up.weight.shape) != (256, DS)):
        return None
    kqln = hasattr(a, "norm_query")  # RoseTTAFold3's affine LayerNorm of the flat q / k
    if kqln and (a.norm_query.eps != a.norm_key.eps or a.norm_query.bias is None or a.norm_key.bias is None):
        return None
    if hasattr(a, "to_gate") and isinstance(a.to_out, torch.nn.Identity):
        return None
    kvm = {"chained": 0, "parallel": 1, "shared": 2}[module.kv_norm]
    noout = not hasattr(a, "to_gate") and isinstance(a.to_out, torch.nn.Identity)
    return (kvm, ident, bool(module.parallel), noout, up, kqln, float(a.norm_query.eps) if kqln else 1e-5, float(a.ada_ln_in.ln_in.eps))


def _leaf(module, name):
    """The parameter ``name`` of WEIGHTS / CROSS_WEIGHTS, or the constant leaf of a part the block does not have."""
    a = module.attention
    dev = a.to_query.weight.device
    part, _, rest = name.partition(".")
    owner = getattr(module, part)
    if rest.startswith("ada_ln_kv."):
        if not hasattr(a, "ada_ln_kv"):  # one AdaLN for q and k / v: zero K / V AdaLN leaves (never read by the kernels)
            return _const(
                "one" if rest == "ada_ln_kv.ln_cond.weight" else "zero",
                (DC,) if rest.endswith("ln_cond.weight") else (DS,) if rest.endswith(".bias") else (DS, DC),
                dev,
            )
        return module.get_parameter(name)
    if rest.startswith("ada_ln_in.") and _identity_adaln(owner.ada_ln_in):
        if rest == "ada_ln_in.ln_cond.weight":
            return _const("one", (DC,), dev)
        if rest == "ada_ln_in.to_scale.bias":
            return _const("one", (DS,), dev)
    if rest == "to_query.bias" and a.to_query.bias is None:
        return _const("zero", (DS,), dev)
    if rest == "to_gate.weight" and not hasattr(a, "to_gate"):
        return _const("zero", (DS, DS), dev)
    if rest == "to_out.weight" and isinstance(a.to_out, torch.nn.Identity):
        return _const("two_eye", (DS, DS), dev)
    return module.get_parameter(name)


def _weights_of(module):
    """The 27 canonical leaves, then the option leaves (the flat q / k LayerNorm's wq, bq, wk, bk)."""
    names = (*_ld.WEIGHTS, *_ld.CROSS_WEIGHTS)
    out = [_leaf(module, n) for n in names]
    a = module.attention
    if hasattr(a, "norm_query") and not a.use_qk_norm:
        out += [a.norm_query.weight, a.norm_query.bias, a.norm_key.weight, a.norm_key.bias]
    if hasattr(module.transition, "up"):
        out.append(module.transition.up.weight)
    return out


def _same_conformer(uid, kmask, n):
    """[nwin, 32, 128] bool: key j of query window w's clipped window (position 32 w - 48 + j) is of the query's conformer, or the query is
    a padding atom (it keeps every valid key). ``uid`` [n] (padded with -1)."""
    nwin = n // 32
    idx = (32 * torch.arange(nwin, device=uid.device) - 48)[:, None] + torch.arange(128, device=uid.device)
    same = uid.view(nwin, 32, 1) == uid[idx.clamp(0, n - 1)][:, None, :]
    if kmask is not None:
        same = same | ~kmask.view(nwin, 32, 1)
    return same


def run_block(module, single, cond, pair, mask=None, uid=None):
    """The block's output stream on the H100 warp-level kernels; ``AtomDiT._supports_cuda`` must have accepted the call. ``uid`` [1, N]:
    the conformer ids (Chai-1)."""
    weights = _weights_of(module)
    opts = options(module)
    assert opts is not None  # AtomDiT._supports_cuda accepted the block
    kvm, ident, pars, noout, up, kqln, kq_eps, eps = opts
    # the caller's mask / uid go down unpadded: ``_fwd`` keys its hoisted tables on them and pads them in the builds
    flags = (
        kvm,
        module.key_window in ("slide", "slide_qblock"),
        module.key_window == "slide_qblock",
        ident,
        pars,
        noout,
        up,
        kqln,
        kq_eps,
        eps,
    )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (single, cond, pair, *weights)):
        return _H100Block.apply(mask, uid, flags, single, cond, pair, *weights)
    return _fwd(single, cond, pair, mask, weights, False, *flags, uid=uid)[0]


# ------------------------------------------------------------------------------------------------ multi-block H100 stack training
TRAIN_STACK: bool = True


def _block_flags(module) -> tuple:
    opts = options(module)
    assert opts is not None
    kvm, ident, pars, noout, up, kqln, kq_eps, eps = opts
    return (
        kvm,
        module.key_window in ("slide", "slide_qblock"),
        module.key_window == "slide_qblock",
        ident,
        pars,
        noout,
        up,
        kqln,
        kq_eps,
        eps,
    )


def serves_stack(blocks, single, cond, pair, mask=None, uid=None) -> bool:
    """Whether ``run_stack`` serves this multi-block H100 bf16 training call."""
    if not TRAIN_STACK or len(blocks) < 2 or not torch.is_grad_enabled():
        return False
    if not (single.is_cuda and torch.cuda.get_device_capability(single.device) == (9, 0)):
        return False
    if (single.dtype, cond.dtype, pair.dtype) != (BF, BF, BF):
        return False
    if single.ndim != 4 or single.shape[1] != 1:
        return False
    if any(b._supports_cuda(single, cond, pair, mask, uid) is not None for b in blocks):
        return False
    if not (
        any(t.requires_grad for t in (single, cond, pair))
        or any(p.requires_grad for b in blocks for p in b.parameters())
    ):
        return False
    f0 = _block_flags(blocks[0])
    return not any(_block_flags(b) != f0 for b in blocks[1:])


def _launch_act_wgrad_on_ws(
    dp, x1, xkv, du, gated, dab, x2, dt, hh, *, m: int, up: bool, fp8_io: bool, dev: torch.device, dev_idx: int, ws
):
    from foldjet_engine.kernels.swa_dit.cuda import atom90_train

    act_partials, s_act, act_subtiles = atom90_train.alloc_wgrad_act_partials(m, up, dev, dev_idx, target_waves=1)
    if fp8_io:
        f8_specs = [
            (dp.data_ptr(), x1.data_ptr(), dp.stride(0), x1.stride(0), 2, 1, 0, 0, 1, 0, 0, 1.0, 0.25),
            (dp.data_ptr() + 256 * 2, xkv.data_ptr(), dp.stride(0), xkv.stride(0), 2, 1, 4, 0, 1, 0, 0, 1.0, 0.25),
            (du.data_ptr(), gated.data_ptr(), du.stride(0), gated.stride(0), 1, 1, 8, 2, 1, 0, 0, 1.0, 0.25),
            (dab.data_ptr(), x2.data_ptr(), dab.stride(0), x2.stride(0), 4, 1, 10, 2, 1, 0, 0, 1.0, 0.25),
            (dt.data_ptr(), hh.data_ptr(), dt.stride(0), hh.stride(0), 1, 2, 18, 2, 1, 0, 0, 1.0, 0.25),
        ]
        for _t in (act_partials, dp, x1, xkv, du, gated, dab, x2, dt, hh):
            _t.record_stream(ws)
        with torch.cuda.stream(ws):
            atom90_train.launch_wgrad_subset_fp8(act_partials, m, s_act, act_subtiles, f8_specs, dev_idx)
    else:
        all_specs = [
            (dp.data_ptr(), x1.data_ptr(), dp.stride(0), x1.stride(0), 2, 1, 0),
            (dp.data_ptr() + 256 * 2, xkv.data_ptr(), dp.stride(0), xkv.stride(0), 2, 1, 4),
            (du.data_ptr(), gated.data_ptr(), du.stride(0), gated.stride(0), 1, 1, 8),
            (dab.data_ptr(), x2.data_ptr(), dab.stride(0), x2.stride(0), 4, 1, 10),
            (dt.data_ptr(), hh.data_ptr(), dt.stride(0), hh.stride(0), 1, 2, 18),
        ]
        if up:
            all_specs.append((dab.data_ptr() + 512 * 2, x2.data_ptr(), dab.stride(0), x2.stride(0), 2, 1, 22))
        for _t in (act_partials, dp, x1, xkv, du, gated, dab, x2, dt, hh):
            _t.record_stream(ws)
        with torch.cuda.stream(ws):
            atom90_train.launch_wgrad_subset_bf16(act_partials, m, s_act, act_subtiles, all_specs, dev_idx)
    ev_wgrad_done = torch.cuda.Event()
    ev_wgrad_done.record(ws)
    return act_partials, s_act, act_subtiles, ev_wgrad_done


class _H100Stack(torch.autograd.Function):
    """Fused multi-block H100 AtomDiT training stack.

    Eliminates cross-block boundaries:
    - Pads ``single``, ``cond``, ``pair``, ``mask``/``uid`` once and keeps ``s2`` / ``dyp`` padded across all K blocks.
    - Computes ``slide`` ``edge_index``, ``z_edge = z[e_idx]``, and ``tail_info`` once and shares them across all K blocks.
    - Accumulates ``dpair`` in-place via ``pair_bias_bwd_acc_sm90`` (zero autograd ``dpair`` adds).
    - Accumulates shared ``dcond`` in fp32 across K blocks and expands to ``[A, 1, n0, 128]`` bf16 once on block 0.
    - Overlaps Block ``i``'s ``wgrad`` + ``finalize`` on the side stream into Block ``i-1``'s backward.
    """

    @staticmethod
    def forward(ctx, mask, uid, flags, n_blocks: int, n_w_per_block: int, single, cond, pair, *all_weights):
        from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90
        from foldjet_engine.kernels.augmented_attention.cuda import sm100_atom_local as local
        from foldjet_engine.kernels.swa_dit.cuda import atom90_train

        parallel_kv, slide, qblock, ident, pars, noout, up, kqln, kq_eps, eps = flags
        opts = (
            (("IDENT",) if ident else ())
            + (("PARS",) if pars else ())
            + (("NOOUT",) if noout else ())
            + (("KQLN",) if kqln else ())
            + (("UP",) if up else ())
        )
        a, n0, n, m = _dims(single)
        dev = single.device
        shared = _shared(cond)
        nmod = n if shared else m
        opt_on = os.environ.get("FOLDJET_ATOM90_FUSED_WGRAD", "1") != "0"
        has_tail = slide and ((mask is not None) or (not opt_on))

        use_fp8_train = (
            (not up)
            and (not ident)
            and (not noout)
            and (not pars)
            and (not kqln)
            and shared
            and (a % 4 == 0)
            and (n % 32 == 0)
            and (m >= 4096)
            and (os.environ.get("FJE_ATOM_DIT_FP8", "0") == "1")
        )
        use_r4_prefwd = (
            (not kqln)
            and (not ident)
            and (m >= 8192 or use_fp8_train)
            and os.environ.get("FOLDJET_ATOM90_R4_PREFWD", "1") != "0"
        )
        use_r2_attn = (a >= 2) and os.environ.get("FOLDJET_ATOM90_R2_ATTN", "1") != "0"
        use_r2_postfwd = (
            (not up)
            and (not noout)
            and (not pars)
            and (m >= 8192 or use_fp8_train)
            and os.environ.get("FOLDJET_ATOM90_R2_POSTFWD", "1") != "0"
        )

        with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
            s2 = _ld._padded(single.contiguous(), n).reshape(m, DS).contiguous()
            c2 = (_ld._padded(cond[:1], n).reshape(n, DC) if shared else _ld._padded(cond, n).reshape(m, DC)).contiguous()
            z = _ld._trunk(pair.contiguous(), n).contiguous()
            kmask, u = _padded_keys(mask, uid, n0, n)
            same_conf = _same_conformer(u, kmask, n) if u is not None else None

            if slide:
                ext = _edge_ext()
                e_idx, e_keys, e_valid = ext.edge_index(kmask, u, n, n0, qblock, z)
                e_keys = e_keys.contiguous()
                z_edge = z[e_idx].contiguous()
                t_info = tail_info(kmask, n0, qblock, z) if has_tail else s2.new_empty(0, dtype=torch.int64)
            else:
                e_idx = s2.new_empty(0, dtype=torch.int64)
                e_keys = s2.new_empty(0, DS, dtype=torch.int64)
                e_valid = None
                z_edge = s2.new_empty(0, 32, DS, DP, dtype=z.dtype)
                t_info = s2.new_empty(0, dtype=torch.int64)

            use_fwd_ovl = (
                (os.environ.get("FOLDJET_ATOM90_STACK_FWD_OVL", "1") != "0")
                and (n_blocks > 1)
                and (m >= 8192)
            )
            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            ws = atom90_train.wgrad_side_stream(dev_idx) if use_fwd_ovl else None
            main_stream = torch.cuda.current_stream(dev) if use_fwd_ovl else None
            ev_shared = None
            if use_fwd_ovl:
                ev_shared = torch.cuda.Event()
                ev_shared.record(main_stream)
                for _t in (c2, z, kmask, same_conf, e_idx, e_keys, e_valid, z_edge, t_info):
                    if _t is not None:
                        _t.record_stream(ws)

            def _prep_block(bi_idx: int):
                bw_i = list(all_weights[bi_idx * n_w_per_block : (bi_idx + 1) * n_w_per_block])
                wup_i = bw_i[_NW + (4 if kqln else 0)] if up else None
                kq_i = torch.stack([w.float() for w in bw_i[_NW : _NW + 4]]).contiguous() if kqln else None
                w27_i = bw_i[:_NW]
                p_i = k90.pack([*w27_i, wup_i] if up else w27_i, False)
                mod_i, mkv_i = k90.cond_fwd(c2, p_i, False, options=opts)
                bias2_i = local.pair_bias_mma(z, p_i["gamma"], p_i["wbias"], kmask, n)
                if same_conf is not None:
                    bias2_i.masked_fill_(~same_conf[None], float("-inf"))
                if slide:
                    ext_i = _edge_ext()
                    gamma_f = w27_i[_ld._GAMMA].float().contiguous()
                    wb_f = w27_i[_ld._WBIAS].float().contiguous()
                    e_bias_i = ext_i.edge_bias_fwd(z_edge, gamma_f, wb_f, e_valid, _ld.EPS)
                    if has_tail:
                        t_tb_i = torch.empty(1, tail_loop(n0), NH, 32, DS, device=dev, dtype=F32)
                        ext_i.tail_bias_fwd(z, gamma_f, wb_f, t_info, _ld.EPS, t_tb_i[0])
                    else:
                        t_tb_i = s2.new_empty(0, 0, NH, 32, DS, dtype=F32)
                else:
                    e_bias_i = s2.new_empty(0, NH, 32, DS, dtype=F32)
                    t_tb_i = s2.new_empty(0, 0, NH, 32, DS, dtype=F32)
                return p_i, kq_i, mod_i, mkv_i, bias2_i, e_bias_i, t_tb_i

            prefetched = None
            ev_pref = None
            if use_fwd_ovl:
                assert ws is not None and main_stream is not None and ev_shared is not None
                ws.wait_event(ev_shared)
                # Block 0 prep on main_stream; Block 1..K-1 prefetched on ws during previous block's compute
                cur_prep = _prep_block(0)
                with torch.cuda.stream(ws):
                    prefetched = _prep_block(1)
                    for _t in prefetched[1:]:
                        if isinstance(_t, torch.Tensor):
                            _t.record_stream(main_stream)
                ev_pref = torch.cuda.Event()
                ev_pref.record(ws)
            else:
                cur_prep = None

            per_block_saved: list[torch.Tensor] = []
            for bi in range(n_blocks):
                if use_fwd_ovl:
                    assert ws is not None and main_stream is not None
                    if bi == 0:
                        p, kq, mod, mkv, bias2, e_bias, t_tb = cast("tuple", cur_prep)
                    else:
                        assert ev_pref is not None
                        main_stream.wait_event(ev_pref)
                        p, kq, mod, mkv, bias2, e_bias, t_tb = cast("tuple", prefetched)
                        if bi + 1 < n_blocks:
                            with torch.cuda.stream(ws):
                                prefetched = _prep_block(bi + 1)
                                for _t in prefetched[1:]:
                                    if isinstance(_t, torch.Tensor):
                                        _t.record_stream(main_stream)
                            ev_pref = torch.cuda.Event()
                            ev_pref.record(ws)
                else:
                    p, kq, mod, mkv, bias2, e_bias, t_tb = _prep_block(bi)

                s2_in = s2
                if use_r4_prefwd:
                    q, sg, k, v, x1, xkv = atom90_train.pre_fwd_bf16(
                        s2_in, mod, mkv, p, save=True, eps=eps, nmod=nmod, parallel_kv=parallel_kv, fp8_io=use_fp8_train
                    )
                    qkr = s2_in.new_empty(0, 2 * DS)
                else:
                    q, sg, k, v, x1, xkv, *rest = cast(
                        "tuple[torch.Tensor, ...]",
                        k90.pre_fwd(
                            s2_in, mod, mkv, p, False, save=True, eps=eps, nmod=nmod, parallel_kv=parallel_kv, options=opts, kq=kq, kq_eps=kq_eps
                        ),
                    )
                    qkr = rest[0] if kqln else s2_in.new_empty(0, 2 * DS)

                if use_r2_attn:
                    o, lse = atom90_train.attn_fwd_bf16(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), bias2, groups=1)
                else:
                    o, lse = local.attn_fwd_mma(q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), bias2)

                if slide:
                    _slid_edges(o, q, k, v, [(e_idx, e_keys, e_bias)], a, 1, n)
                    if has_tail:
                        _slid_tail(o, q, k, v, (t_info, t_tb), a, n)

                o = o.view(m, DS)
                if use_r2_postfwd:
                    out, u_act, a2, x2, t_act = atom90_train.post_fwd_bf16(
                        s2_in, o, sg, mod, p, save=True, eps=eps, nmod=nmod, fp8_io=use_fp8_train
                    )
                else:
                    out, u_act, a2, x2, t_act = cast(
                        "tuple[torch.Tensor, ...]",
                        k90.post_fwd(s2_in, o, sg, mod, p, False, save=True, eps=eps, nmod=nmod, options=opts),
                    )
                if parallel_kv == 2:
                    xkv = x1.new_empty(0, DS)

                per_block_saved.extend(
                    [s2_in, bias2, mod, mkv, q, k, v, sg, x1, xkv, o, lse, u_act, a2, x2, t_act, qkr, e_bias, t_tb]
                )
                s2 = out

            y = _ld._unpadded(s2.view(a, 1, n, DS), single.shape)

        ctx.flags = flags
        ctx.n_blocks = n_blocks
        ctx.n_w_per_block = n_w_per_block
        ctx.single_shape = single.shape
        ctx.cond_shape = cond.shape
        ctx.pair_shape = pair.shape
        ctx.shared = shared
        ctx.has_tail = has_tail
        ctx.save_for_backward(c2, z, e_idx, e_keys, z_edge, t_info, *per_block_saved, *all_weights)
        if y._is_view():
            y = torch.empty(0, dtype=y.dtype, device=y.device).set_(
                y.untyped_storage(), y.storage_offset(), y.size(), y.stride()
            )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90
        from foldjet_engine.kernels.augmented_attention.cuda import sm100_atom_local as local
        from foldjet_engine.kernels.swa_dit.cuda import atom90_train

        parallel_kv, slide, _qblock, ident, pars, noout, up, kqln, kq_eps, eps = ctx.flags
        opts = (
            (("IDENT",) if ident else ())
            + (("PARS",) if pars else ())
            + (("NOOUT",) if noout else ())
            + (("KQLN",) if kqln else ())
            + (("UP",) if up else ())
        )
        n_blocks = ctx.n_blocks
        n_w_per_block = ctx.n_w_per_block
        shared = ctx.shared
        has_tail = ctx.has_tail
        single_shape = ctx.single_shape
        cond_shape = ctx.cond_shape
        pair_shape = ctx.pair_shape

        saved_all = ctx.saved_tensors
        c2, z, e_idx, e_keys, z_edge, t_info = saved_all[:6]
        n_per_blk = 19
        blk_start = 6
        w_start = blk_start + n_blocks * n_per_blk
        all_weights = saved_all[w_start:]

        a = single_shape[0]
        n0 = single_shape[2]
        n = _ld._padded_length(n0)
        m = a * n
        nmod = n if shared else m
        dev = dy.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

        opt_on = os.environ.get("FOLDJET_ATOM90_FUSED_WGRAD", "1") != "0"
        use_fused_wgrad = opt_on
        sh = (4, n, 1) if (shared and a % 4 == 0 and n % 32 == 0) else None
        use_r2_rowbwd = (
            (not up)
            and (not ident)
            and (not noout)
            and (not pars)
            and (m >= 4096)
            and os.environ.get("FOLDJET_ATOM90_R2_ROWBWD", "1") != "0"
        )
        use_r2_attn = (a >= 2) and os.environ.get("FOLDJET_ATOM90_R2_ATTN", "1") != "0"
        use_r4_prebwd = (
            (not ident)
            and (sh is not None)
            and (m >= 4096)
            and os.environ.get("FOLDJET_ATOM90_R4_PREBWD", "1") != "0"
        )
        use_r2_cond = shared and (c2.dtype == BF) and (n % 16 == 0) and os.environ.get("FOLDJET_ATOM90_R2_COND", "1") != "0"
        ovl_mode = (
            os.environ.get("FOLDJET_ATOM90_STACK_OVL", "full")
            if (use_fused_wgrad and shared and m >= 8192)
            else "0"
        )
        wgrad_ovl_mode = (
            os.environ.get("FOLDJET_ATOM90_R4_WGRAD_OVERLAP", "cond_s12")
            if (use_fused_wgrad and shared and m >= 8192)
            else "0"
        )

        all_w_grads: list[list[torch.Tensor] | None] = [None] * n_blocks

        with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
            dyp = _ld._padded(dy.to(BF).contiguous(), n).reshape(m, DS).contiguous()
            dz_acc = torch.empty_like(z)
            dc_acc = torch.empty(n0, DC, device=dev, dtype=F32) if use_r2_cond else None
            dc_fallback_acc: torch.Tensor | None = None
            dcond_fused: torch.Tensor | None = None
            ws = atom90_train.wgrad_side_stream(dev_idx)
            main_stream = torch.cuda.current_stream(dev)
            ws_used = False
            ev_dc_ws: torch.cuda.Event | None = None

            for bi in range(n_blocks - 1, -1, -1):
                off = blk_start + bi * n_per_blk
                s2, bias2, mod, mkv, q, k, v, sg, x1, xkv, o, lse, u_act, a2, x2, t_act, qkr, e_bias, t_tb = saved_all[
                    off : off + n_per_blk
                ]
                if parallel_kv == 2:
                    xkv = x1
                bw = list(all_weights[bi * n_w_per_block : (bi + 1) * n_w_per_block])
                wup = bw[_NW + (4 if kqln else 0)] if up else None
                kq = torch.stack([w.float() for w in bw[_NW : _NW + 4]]).contiguous() if kqln else None
                kq_leaves = bw[_NW : _NW + 4] if kqln else []
                weights = bw[:_NW]
                pw = [*weights, wup] if up else weights
                p, pb = k90.pack(pw, False), k90.pack_bwd(pw, False)
                fp8_io = x1.dtype == torch.uint8

                if use_r2_rowbwd:
                    dt, hh, dab, dmod, cs_st = atom90_train.tr_bwd_bf16(dyp, t_act, mod, x2, p, pb, nmod=nmod, shared=sh)
                else:
                    dt, hh, dab, dmod, cs_st = k90.tr_bwd(dyp, t_act, mod, x2, p, pb, False, nmod=nmod, shared=sh, options=opts)

                dp = torch.empty(m, 512, device=dev, dtype=BF)
                if use_r2_rowbwd and sh is not None:
                    da2, du, gated, do, dd, cs_so, cs_sc2 = atom90_train.post_bwd_bf16(
                        dab, dyp, a2, mod, u_act, sg, o, pb, dmod, dp, n, eps=eps, nmod=nmod, shared=sh
                    )
                else:
                    da2, du, gated, do, dd, cs_so, cs_sc2 = k90.post_bwd(
                        dab, dyp, s2 if pars else a2, mod, u_act, sg, o, pb, dmod, dp, n, False, eps=eps, nmod=nmod, shared=sh, options=opts
                    )

                if slide:
                    etab = (e_idx, e_keys, e_bias)
                    edges = _slid_edges_bwd(do, dd, q, k, v, etab, a, n)
                    if has_tail:
                        ttab = (t_info, t_tb)
                        tails = _slid_tail_bwd(do, dd, q, k, v, ttab, a, n)

                if use_r2_attn:
                    dbias = atom90_train.attn_bwd_bf16(
                        q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), do.view(a, n, DS), bias2, lse, dd, dp[:, DS:]
                    )
                else:
                    dbias = local.attn_bwd_mma(
                        q.view(a, n, DS), k.view(a, n, DS), v.view(a, n, DS), do.view(a, n, DS), bias2, lse, dd, dp[:, DS:], False
                    )

                dgamma_pair, dwb = atom90_train.pair_bias_bwd_bf16(
                    z, p["gamma"], p["wbias"], dbias, dz_acc, accum=(bi < n_blocks - 1), eps=_ld.EPS
                )
                if slide:
                    _, dg_e, dwb_e = _slid_edges_add(
                        edges, etab, dp, dz_acc, z, weights[_ld._GAMMA], weights[_ld._WBIAS], a, n, z_edge=z_edge
                    )
                    if has_tail:
                        dg_t, dwb_t = _slid_tail_add(tails, ttab, dp, dz_acc, z, weights[_ld._GAMMA], weights[_ld._WBIAS], a, n)
                        dgamma_pair, dwb = dgamma_pair + dg_e + dg_t, dwb + dwb_e + dwb_t
                    else:
                        dgamma_pair, dwb = dgamma_pair + dg_e, dwb + dwb_e

                if kqln:
                    cs_kq = k90.kqln_bwd(dp, qkr, kq, False, kq_eps)

                if use_r4_prebwd:
                    dx, dmkv, cs_sc1, cs_bs, cs_bq = atom90_train.pre_bwd_bf16(
                        dp, x1, s2, mod, mkv, da2, pb, p, dmod, eps=eps, nmod=nmod, shared=sh, parallel_kv=parallel_kv
                    )
                else:
                    dx, dmkv, cs_sc1, cs_bs, cs_bq = k90.pre_bwd(
                        dp, x1, s2, mod, mkv, da2, pb, p, dmod, False, eps=eps, nmod=nmod, shared=sh, parallel_kv=parallel_kv, options=opts
                    )

                # Feed dx directly as dyp to block bi-1 (zero pad/unpad copy!)
                dyp = dx

                outs = [torch.empty(w.shape, device=dev, dtype=w.dtype) for w in weights]
                out_dwu = torch.empty(wup.shape, device=dev, dtype=wup.dtype) if up and wup is not None else None
                acc_mode = 1 if bi == n_blocks - 1 else (3 if bi == 0 else 2)

                run_full_on_ws = (ovl_mode == "full") and (bi > 0) and use_r2_cond and use_fused_wgrad
                if run_full_on_ws:
                    ev_ready = torch.cuda.Event()
                    ev_ready.record(main_stream)
                    ws.wait_event(ev_ready)
                    ws_used = True
                    precomputed_act = _launch_act_wgrad_on_ws(
                        dp, x1, xkv, du, gated, dab, x2, dt, hh, m=m, up=up, fp8_io=fp8_io, dev=dev, dev_idx=dev_idx, ws=ws
                    )
                    for _t in (dmod, dmkv, c2, dc_acc, cs_sc1, cs_bq, cs_so, cs_sc2, cs_st, cs_bs, dgamma_pair, dwb, *outs):
                        if _t is not None:
                            _t.record_stream(ws)
                    if out_dwu is not None:
                        out_dwu.record_stream(ws)
                    with torch.cuda.stream(ws):
                        _, nc, dmod_f, dmkv_f = atom90_train.cond_bwd_shared_bf16(
                            dmod.view(-1, n, 768),
                            dmkv.view(-1, n, 256),
                            c2,
                            weights,
                            a=a,
                            n0=n0,
                            eps=_ld.EPS,
                            ident=ident,
                            dc_acc=dc_acc,
                            acc_mode=acc_mode,
                        )
                        if bi == 1:
                            ev_dc_ws = torch.cuda.Event()
                            ev_dc_ws.record(ws)
                        c2g = c2.float()
                        atom90_train.wgrad_and_finalize_bf16(
                            dp=dp,
                            x1=x1,
                            xkv=xkv,
                            du=du,
                            gated=gated,
                            dab=dab,
                            x2=x2,
                            dt=dt,
                            hh=hh,
                            dmod=dmod_f,
                            dmkv=dmkv_f,
                            nc=nc,
                            c2g=c2g,
                            shared=True,
                            up=up,
                            cs_sc1=cs_sc1,
                            cs_bq=cs_bq,
                            cs_so=cs_so,
                            cs_sc2=cs_sc2,
                            cs_st=cs_st,
                            cs_bs=cs_bs,
                            dgamma_pair=dgamma_pair,
                            dwb=dwb,
                            weights=weights,
                            outs=outs,
                            out_dwu=out_dwu,
                            device_index=dev_idx,
                            precomputed_act=precomputed_act,
                            defer_finalize_on_ws=False,
                        )
                    dwu = out_dwu
                else:
                    precomputed_act = None
                    if wgrad_ovl_mode != "0" or fp8_io:
                        ev_ready = torch.cuda.Event()
                        ev_ready.record(main_stream)
                        ws.wait_event(ev_ready)
                        ws_used = True
                        precomputed_act = _launch_act_wgrad_on_ws(
                            dp, x1, xkv, du, gated, dab, x2, dt, hh, m=m, up=up, fp8_io=fp8_io, dev=dev, dev_idx=dev_idx, ws=ws
                        )

                    if use_r2_cond:
                        if bi == 0 and ev_dc_ws is not None:
                            main_stream.wait_event(ev_dc_ws)
                        dcond_out, nc, dmod, dmkv = atom90_train.cond_bwd_shared_bf16(
                            dmod.view(-1, n, 768),
                            dmkv.view(-1, n, 256),
                            c2,
                            weights,
                            a=a,
                            n0=n0,
                            eps=_ld.EPS,
                            ident=ident,
                            dc_acc=dc_acc,
                            acc_mode=acc_mode,
                        )
                        if bi == 0:
                            dcond_fused = dcond_out
                        c2g = c2.float()
                    elif shared:
                        if n % k90.ROWS == 0:
                            dc, nc, dmod, dmkv = k90.cond_bwd_shared(dmod.view(-1, n, 768), dmkv.view(-1, n, 256), c2, pb, False, a, options=opts)
                            c2g = c2.float()
                        else:
                            dc, nc, dmod, dmkv, c2g = _cond_bwd_shared(dmod, dmkv, c2, weights, a, n)
                        dc_fallback_acc = dc.float() if dc_fallback_acc is None else dc_fallback_acc.add_(dc)
                    else:
                        dc, nc = k90.cond_bwd(dmod, dmkv, c2, pb, False, options=opts)
                        c2g = c2
                        dc_fallback_acc = dc if dc_fallback_acc is None else dc_fallback_acc.add_(dc)

                    if use_fused_wgrad:
                        defer_fin = (ovl_mode == "finalize") and (bi > 0) and (precomputed_act is not None)
                        atom90_train.wgrad_and_finalize_bf16(
                            dp=dp,
                            x1=x1,
                            xkv=xkv,
                            du=du,
                            gated=gated,
                            dab=dab,
                            x2=x2,
                            dt=dt,
                            hh=hh,
                            dmod=dmod,
                            dmkv=dmkv,
                            nc=nc,
                            c2g=c2g,
                            shared=shared,
                            up=up,
                            cs_sc1=cs_sc1,
                            cs_bq=cs_bq,
                            cs_so=cs_so,
                            cs_sc2=cs_sc2,
                            cs_st=cs_st,
                            cs_bs=cs_bs,
                            dgamma_pair=dgamma_pair,
                            dwb=dwb,
                            weights=weights,
                            outs=outs,
                            out_dwu=out_dwu,
                            device_index=dev_idx,
                            precomputed_act=precomputed_act,
                            defer_finalize_on_ws=defer_fin,
                        )
                        dwu = out_dwu
                    else:
                        mm = lambda x, y: _mmT(x, y, False)
                        dwgq = mm(dp[:, 0:256], x1)
                        dwkv = mm(dp[:, 256:512], xkv)
                        dwo = mm(du, gated)
                        dwab = mm(dab[:, :512], x2)
                        dwu = mm(dab[:, 512:], x2) if up else None
                        dwd = mm(dt, hh)
                        dc1 = mm(dmod[:, 0:256], nc)
                        dc2 = mm(dmod[:, 384:640], nc)
                        dckv = mm(dmkv, nc)
                        dwso = mm(dmod[:, 256:384], c2g)
                        dwst = mm(dmod[:, 640:768], c2g)
                        k90.finalize(
                            {
                                "dwgq": dwgq,
                                "dwkv": dwkv,
                                "dwo": dwo,
                                "dwab": dwab,
                                "dwd": dwd,
                                "dc1": dc1,
                                "dc2": dc2,
                                "dckv": dckv,
                                "dwso": dwso,
                                "dwst": dwst,
                                "cs_sc1": cs_sc1,
                                "cs_bq": cs_bq,
                                "cs_so": cs_so,
                                "cs_sc2": cs_sc2,
                                "cs_st": cs_st,
                                "cs_bs": cs_bs,
                                "dgamma_pair": dgamma_pair,
                                "dwb": dwb,
                            },
                            weights,
                            outs,
                            dev_idx,
                        )

                kq_grads = [cs_kq[128 * i : 128 * (i + 1)].to(w.dtype).clone() for i, w in enumerate(kq_leaves)] if kqln else []
                up_grads = (
                    [cast(torch.Tensor, dwu).to(cast(torch.Tensor, wup).dtype)]
                    if (up and not use_fused_wgrad)
                    else ([cast(torch.Tensor, dwu)] if up else [])
                )
                all_w_grads[bi] = [*outs, *kq_grads, *up_grads]

            if ws_used:
                ev_ws_end = torch.cuda.Event()
                ev_ws_end.record(ws)
                main_stream.wait_event(ev_ws_end)

            dsingle = _ld._unpadded(dyp.view(a, 1, n, DS), single_shape)
            if dcond_fused is not None:
                dcond = dcond_fused
            elif shared:
                dcond = _ld._unpadded(
                    cast(torch.Tensor, dc_fallback_acc).view(1, 1, n, DC).to(BF).expand(a, 1, n, DC).contiguous(),
                    cond_shape,
                )
            else:
                dcond = _ld._unpadded(cast(torch.Tensor, dc_fallback_acc).view(a, 1, n, DC), cond_shape)
            dpair = dz_acc[: pair_shape[1]].reshape(pair_shape)

        flat_w_grads: list[torch.Tensor] = []
        for g_list in all_w_grads:
            assert g_list is not None
            flat_w_grads.extend(g_list)
        return (None, None, None, None, None, dsingle, dcond, dpair, *flat_w_grads)


def run_stack(blocks, single, cond, pair, mask=None, uid=None):
    """Run ``blocks`` through the fused multi-block H100 training stack; ``serves_stack`` must have accepted the call."""
    flags = _block_flags(blocks[0])
    if not (cond.is_contiguous() or _shared(cond)):
        cond = cond.contiguous()
    if mask is not None and mask.shape[0] > 1:
        mask = mask[:1]
    if uid is not None and uid.shape[0] > 1:
        uid = uid[:1]
    all_weights: list[torch.Tensor] = []
    n_w_per_block = 0
    for b in blocks:
        bw = _weights_of(b)
        n_w_per_block = len(bw)
        all_weights.extend(bw)
    with torch.autocast("cuda", enabled=False):
        return _H100Stack.apply(
            None if mask is None else mask.contiguous(),
            uid,
            flags,
            len(blocks),
            n_w_per_block,
            single.contiguous(),
            cond,
            pair.contiguous(),
            *all_weights,
        )
