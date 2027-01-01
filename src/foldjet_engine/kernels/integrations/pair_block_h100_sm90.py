"""H100 (sm_90a) PairformerBlock boundary fusions, inference, bf16, d_pair 128 x 4 heads: two neighbouring updates of the pair in ONE kernel
where the second one reads what the first one writes, row by row (``kernels/pair_block/cuda``).

- ``B``: the incoming triangle multiplication's TAIL + the starting node's FRONT (``trimul_tail_front_sm90_cf.cu``), where the multiplication runs
  its any-L route and ``C`` serves the two attentions.
- ``C``: the starting-node TriangleAttention's TAIL + the ending node's FRONT (``tail_front_sm90_cf.cu``): the ending node's strided,
  transposed read of the whole pair disappears, and with AlphaFold 3's bias orientation the bias transpose between front and core too.
- ``D``: the ending node's TAIL + the pair Transition (``tail_transition_sm90_cf.cu``): the attention's output pair never reaches HBM.

:func:`tail_front_refusal` and :func:`refusal` say why a call is not served (every condition of the modules' own fused paths, and no
gradient, dropout, sample
chunks or row blocks); a call outside keeps the modules' own paths.  The kernels are colabfold-cuda's
(``*_cf.cu``): fp16 weights with the LayerNorms folded in, a smaller error against fp64 than the modules' composition, not its bits
(tests/gpu/test_pair_block_cf.py). ``c`` / ``d``, and a LayerNorm eps other than 1e-5, take the engine's own bf16 kernels, equal to the composition
bit for bit (tests/gpu/test_pair_block_tail_*.py).  Training keeps the unfused path (its backward reads the pairs the fused kernels do not write)."""

# history: docs/version_history/kernels.integrations.pair_block_h100_sm90.md

from __future__ import annotations

import os

import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.integrations import triattn_h100_sm90 as ta

#: the fusions in use, switch for tests and benchmarks (an unfused comparison in the same process); never read from the environment.  ``c`` / ``d`` =
#: boundary ``C`` / ``D`` in the engine's own bf16 form (``tail_front_sm90.cu``, ``tail_transition_sm90.cu``) instead of colabfold-cuda's (``*_cf.cu``)
FUSE = "BCD"
#: Training Boundary C cross-module fusion (starting TriAttn tail + ending TriAttn front in one BF16 kernel, bit-exact).
TRAIN_FUSE = os.environ.get("FJE_PAIR_BLOCK_TRAIN_FUSE", "1") != "0"


def _transition_refusal(trans, pair: torch.Tensor) -> str | None:
    """Why the pair ``Transition`` is not the d 128 / n 4 sm_90a forward of ``kernels/transition/cuda/fused_sm90a`` (None: it is)."""
    from foldjet_engine.kernels.transition.cuda import fp8_sm90a, fused_generic_sm90a, fused_sm90a

    if trans.dead or trans.d_hidden != 128 or trans.n != 4:
        return "the pair Transition is d 128 / n 4 and alive"
    if getattr(trans, "backend", "pytorch") != "cuda":
        return "the pair Transition is not on the cuda backend"
    if trans.ln_in.weight is None or trans.ln_in.bias is None:
        return "the Transition's LayerNorm has no affine"
    mats = (trans.expand_a.weight, trans.expand_b.weight, trans.squeeze.weight)
    if any(p.dtype not in (torch.bfloat16, torch.float32) for p in mats) or len({p.dtype for p in mats}) != 1:
        return "the Transition's projections must share one dtype, bfloat16 or float32"
    if fp8_sm90a.POLICY is not None:
        return "the opt-in FP8 Transition route is armed"
    if fused_generic_sm90a.prefers_generic(pair, False, trans.n):
        return "the generic Transition build is the faster pick for this call"
    rows = pair.numel() // pair.shape[-1]
    if not fused_sm90a.supported(pair, mats[0], mats[2]) or rows % fused_sm90a.ROWS:
        return "the fused sm90a Transition does not take this call"
    if fused_sm90a.t64_applies(rows, False, trans.n):
        return "a native 64-row Transition build takes this call"
    return None


def _attention_refusal(attn, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """Why ``attn``'s call is not front -> core -> tail on the fused d 128 x 4 heads kernels in one launch, inference (None: it is)."""
    if torch.is_grad_enabled() and (pair.requires_grad or any(p.requires_grad for p in attn.parameters())):
        return "autograd is recording (the fused kernels have no saving variant)"
    if getattr(attn, "dead", False) or attn.backend != "cuda":
        return "a live TriangleAttention on the cuda backend"
    if attn.training and attn.p_drop > 0.0:
        return "live dropout"
    route, why = attn._cuda_route(pair, mask)
    if route != "sm90":
        return why or "not the sm90 route"
    if ta._kind(attn, pair, mask) != ta.FUSED:
        return "not the fused d 128 x 4 heads path"
    if ta._variant(attn) & (ta.UNTRANSPOSED | ta.DUAL) or any(b is not None for b in ta._biases(attn)):
        return "a variant with its own output layout / projection biases"
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

    if hs.FP8_PV or not (hs.INFERENCE_FP16 and hs.INFERENCE_TAIL_GATE):
        return "the opt-in FP8 PV route / a non-default core is armed"
    length = pair.shape[1]
    if length % 64:
        return "L a multiple of 64"
    if ta._rows_blocks(ta.FUSED, pair, attn.n_head) != 1:
        return "the sample's working set needs blocks of pair rows"
    index = pair.device.index if pair.device.index is not None else torch.cuda.current_device()
    chunk, _ = ta.plan(ta.FUSED, pair.shape[0], length, 128, attn.n_head, False, ta._total_memory(index), 32, length % 128 != 0)
    if chunk < pair.shape[0]:
        return "the call runs in sample chunks"
    return None


def _pair_refusal(pair: torch.Tensor) -> str | None:
    if pair.dim() != 4 or not pair.is_cuda or pair.dtype != torch.bfloat16 or pair.shape[-1] != 128:
        return "pair: bf16 [B, L, L, 128] on CUDA"
    return None


def refusal(attn, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when fusion ``D`` serves ``attn`` (the ending ``TriangleAttention``) + ``trans`` (the pair ``Transition``) on ``pair`` /
    ``mask``; else the reason (the caller runs the modules one after another)."""
    if "D" not in FUSE and "d" not in FUSE:
        return "disabled"
    if (why := _pair_refusal(pair)) is not None:
        return why
    if attn.starting:
        return "an ending-node TriangleAttention"
    if torch.is_grad_enabled() and any(p.requires_grad for p in trans.parameters()):
        return "autograd is recording (the fused kernels have no saving variant)"
    return _attention_refusal(attn, pair, mask) or _transition_refusal(trans, pair)


def tail_front_refusal(starting, ending, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when fusion ``C`` serves the starting + the ending ``TriangleAttention`` on ``pair`` / ``mask``, else the reason."""
    if "C" not in FUSE and "c" not in FUSE:
        return "disabled"
    if (why := _pair_refusal(pair)) is not None:
        return why
    if not starting.starting or ending.starting:
        return "a starting-node, then an ending-node TriangleAttention"
    return _attention_refusal(starting, pair, mask) or _attention_refusal(ending, pair, mask)


def trimul_front_refusal(incoming, starting, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when fusion ``B`` (the incoming triangle multiplication's tail + the starting node's front) serves ``incoming`` on ``pair`` /
    ``mask``, else the reason; the two attentions must be served by ``C`` (:func:`tail_front_refusal` on a pair of the same shape)."""
    if "B" not in FUSE:
        return "disabled"
    if (why := _pair_refusal(pair)) is not None:
        return why
    from foldjet_engine.kernels.integrations import trimul_h100
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_fp8
    from foldjet_engine.modules.triangle import TriangleMultiplication

    if not isinstance(incoming, TriangleMultiplication) or incoming.outgoing or incoming.dead:
        return "a live incoming TriangleMultiplication"
    if incoming.backend != "cuda" or h100_b200style_fp8.POLICY is not None or getattr(incoming, "skip_masked_rows", False):
        return "not the cuda backend's plain any-L route"
    if torch.is_grad_enabled() and (pair.requires_grad or any(p.requires_grad for p in incoming.parameters())):
        return "autograd is recording"
    if incoming.training and incoming.p_drop > 0.0:
        return "live dropout"
    if incoming.d_hidden != 128 or pair.shape[1] % 64 or starting.ln_pair.eps != _CF_EPS:
        return "d_hidden 128, LayerNorm eps 1e-5, L a multiple of 64"
    if not trimul_h100.serves_any_length(incoming, pair, mask):
        return "not the any-L K1 / K3 route in one launch"
    return None


def _fake(args, *_):
    return torch.empty_like(args[0])


def _core(q, k, v, sbias, mask, length: int, transposed: bool = False) -> torch.Tensor:
    """The fp16 attention core as the modules' own inference paths call it: O [B, L, L, 4, 32] bf16.  ``transposed``: ``sbias`` is [b, h, key,
    query] (the key mask already in it)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    shp = (q.shape[0] // (length * length), length, length, hs.H, hs.D)
    qkv = (q.view(shp), k.view(shp), v.view(shp))
    keys = hs.key_args(mask, length)
    if h100_t64.odd64(length):  # the 64-granular cores take the plain orientation
        if h100_t64.stream_serves(length, shp[0]):  # reads either orientation, unpadded
            return h100_t64.fwd_odd(*qkv, sbias, hs.D**-0.5, False, **keys, **({"bias_transposed": True} if transposed else {}))[0]
        if transposed:
            sbias = sbias.transpose(-1, -2).contiguous()
        return h100_t64.fwd_odd(*qkv, h100_t64.pad_bias(sbias), hs.D**-0.5, False, **keys)[0]
    return h100_t64.fwd_even(*qkv, sbias, hs.D**-0.5, False, bias_transposed=transposed, **keys)[0]


def _attend(attn: list[torch.Tensor], x: torch.Tensor, mask, eps: float, trans: bool, flip: bool) -> torch.Tensor:
    """One node's front and core on the pair ``x`` [B, L, L, 128] (``h100_sm90.inference`` / ``h100_t64.inference`` up to the tail)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    lnw, lnb, *weights = attn
    B, L, _, C = x.shape
    w4, wb16, _ = ta._packed(ta.FUSED, tuple(weights))
    odd = h100_t64.odd64(L)
    m = h100_t64._front_tail() if odd else hs._mod()
    empty = torch.empty(0, device=x.device).bool()
    args = (x.view(-1, C), lnw.float().contiguous(), lnb.float().contiguous(), eps, w4, wb16, empty if mask is None or flip else mask)
    # the 64-granular front writes the bias padded to the core's key tile unless it is flipped first (h100_t64.inference)
    q, k, v, _g, sbias = m.tri_front(*args, B, L, hs.D**-0.5, trans, True, False, *((not flip,) if odd else ()))
    if flip:
        sbias = hs.flip_bias(sbias, mask)
    return _core(q, k, v, sbias, mask, L)


def _transition_forms(wa, wb, ws):
    from foldjet_engine.kernels.transition.cuda import _weights, fused_sm90a

    if all(w.dtype == torch.bfloat16 for w in (wa, wb, ws)):
        return wa, wb, ws, _weights.transposed_contiguous(ws)
    return _capture.param_forms(
        "transition_d128_bf16_forms", (wa, wb, ws), lambda: fused_sm90a._cuda_prepare(wa, wb, ws), capture_reads_eager=True
    )


def _finish_folds(attn: list[torch.Tensor], t_args: list[torch.Tensor]):
    from foldjet_engine.kernels.pair_block import cuda as pbc

    return pbc.tail_transition_folds([attn[7], attn[5], *attn[:2]], t_args)


def _finish(x, o, attn: list[torch.Tensor], t_args: list[torch.Tensor], eps: float, eps_tr: float, split: int, folds) -> torch.Tensor:
    """The ending node's tail on its core output ``o`` and the pair Transition, one kernel (``D``); ``folds``:
    :func:`_finish_folds` for colabfold-cuda's form, None for the engine's."""
    from foldjet_engine.kernels.pair_block import cuda as pbc

    if folds is not None:
        return pbc.tail_transition_cf(x, o.reshape(-1, x.shape[-1]), folds, x.shape[1])
    lnw, lnb, *weights = attn
    C = x.shape[-1]
    w4, _, wo16 = ta._packed(ta.FUSED, tuple(weights))
    gamma, beta, *mats = t_args
    wa, wb, _, wst = _transition_forms(*mats)
    return pbc.tail_transition(
        x, o.view(-1, C), w4[3 * C :], wo16, lnw.float().contiguous(), lnb.float().contiguous(), wa.contiguous(), wb.contiguous(), wst,
        gamma.float().contiguous(), beta.float().contiguous(), x.shape[1], eps, eps_tr, split,
    )  # fmt: skip


@opaque(fake=_fake, name="pair_block_ending_transition_sm90")
def _ending_transition_op(
    args: list[torch.Tensor], t_args: list[torch.Tensor], eps: float, eps_tr: float, flip: bool, split: int, cf: bool
) -> torch.Tensor:
    x, *attn, mask = args
    folds = _finish_folds(attn, t_args) if cf else None  # before the core, see _attention_pair_op
    o = _attend(attn, x, mask if mask.numel() else None, eps, True, flip)
    return _finish(x, o, attn, t_args, eps, eps_tr, split, folds)


#: the LayerNorm eps the colabfold-cuda-derived kernels carry
_CF_EPS = 1e-5


def _front_forms(attn: list[torch.Tensor]) -> list[torch.Tensor]:
    """(ln weight, ln bias, Wq, Wk, Wv, Wb) of a node's parameters (``triattn_h100_sm90._params`` order)."""
    return [*attn[:5], attn[6]]


def _trimul_attend(x, b_args: list[torch.Tensor], s_args: list[torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The incoming triangle multiplication and the starting node's front and core on the pair ``x``, the boundary fused (``B``): (the pair after
    the multiplication, the core's output).  ``mask`` bool [B, L] or empty."""
    from foldjet_engine.kernels.pair_block import cuda as pbc
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style

    wg, wo, gi, bi, go, bo = b_args[4:]
    # before K1: when a parameter was just written, the folds are the ordinary launch K1's pre-wait weight loads need (h100_b200style._folded)
    folds = pbc.trimul_folds([wo, go, bo, wg, gi, bi], _front_forms(s_args), b_args[:4])
    tri = h100_b200style.contraction([x, *b_args], mask, 2)
    y, q, k, v, sbias = pbc.trimul_tail_front(x, tri, folds, mask, hs.D**-0.5)
    del tri
    return y, _core(q, k, v, sbias, mask if mask.numel() else None, x.shape[1])


@opaque(fake=_fake, name="pair_block_attention_pair_sm90")
def _attention_pair_op(
    args: list[torch.Tensor],
    e_args: list[torch.Tensor],
    t_args: list[torch.Tensor],
    b_args: list[torch.Tensor],
    eps: list[float],
    flip: bool,
    split: int,
    cf: list[bool],
) -> torch.Tensor:
    """[incoming triangle multiplication, with ``b_args`` ->] starting node -> ending node [-> pair Transition, with ``t_args``]; ``eps``: the
    LayerNorms' (starting, ending, transition); ``cf``: colabfold-cuda's form for the boundary between the two nodes, for the one before the
    Transition."""
    from foldjet_engine.kernels.pair_block import cuda as pbc
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    x, *s_args, mask = args
    B, L, _, C = x.shape
    m = mask if mask.numel() else None
    # Every fold before the first kernel: the _cf kernels load their weights BEFORE griddepcontrol.wait, so a fold made in this call has to be
    # complete by another launch between it and them (_pdl.cuh).
    folds = pbc.tail_front_folds([s_args[7], s_args[5], *s_args[:2]], _front_forms(e_args)) if cf[0] else None
    t_folds = _finish_folds(e_args, t_args) if t_args and cf[1] else None
    if b_args:
        x, o = _trimul_attend(x, b_args, s_args, mask)
    else:
        o = _attend(s_args, x, m, eps[0], False, False)
    scale = hs.D**-0.5
    if folds is not None:
        y, q, k, v, sbias = pbc.tail_front_cf(x, o.reshape(-1, C), folds, mask, L, scale, flip)
    else:
        s4, _, so16 = ta._packed(ta.FUSED, tuple(s_args[2:]))
        e4, eb16, _ = ta._packed(ta.FUSED, tuple(e_args[2:]))
        ln = [t.float().contiguous() for t in (*s_args[:2], *e_args[:2])]
        y, q, k, v, sbias = pbc.tail_front(
            x, o.reshape(-1, C), s4[3 * C :], so16, ln[0], ln[1], e4, eb16, ln[2], ln[3], mask, L, eps[0], eps[1], scale, flip
        )
    del x, o
    o = _core(q, k, v, sbias, m, L, transposed=not flip)
    del q, k, v, sbias
    if t_args:
        return _finish(y, o, e_args, t_args, eps[1], eps[2], split, t_folds)
    tail = (h100_t64._front_tail() if h100_t64.odd64(L) else hs._mod()).tri_tail
    e4, _, eo16 = ta._packed(ta.FUSED, tuple(e_args[2:]))
    none = torch.empty(0, device=y.device, dtype=torch.bfloat16)
    gate = {"wg": e4[3 * C :], "lnw": e_args[0].float().contiguous(), "lnb": e_args[1].float().contiguous(), "eps": eps[1]}
    return tail(none, o.view(-1, C), y.view(-1, C), eo16, none, L, True, None, bo=None, gb=None, **gate).view(B, L, L, C)


def _transition_args(trans) -> list[torch.Tensor]:
    return [trans.ln_in.weight, trans.ln_in.bias, trans.expand_a.weight, trans.expand_b.weight, trans.squeeze.weight]


def forward(attn, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``trans(attn(pair, mask))`` for an ending ``TriangleAttention`` and the pair ``Transition`` (``D``).  Call :func:`refusal` first."""
    from foldjet_engine.kernels.pair_block import cuda as pbc

    args = [pair.contiguous(), *ta._params(attn), mask if mask is not None else pair.new_empty(0, dtype=torch.bool)]
    eps, eps_tr = attn.ln_pair.eps, trans.ln_in.eps
    cf = "D" in FUSE and eps == eps_tr == _CF_EPS
    return _ending_transition_op(args, _transition_args(trans), eps, eps_tr, not attn.transposed_bias, pbc.split(pair.shape[1]), cf)


def forward_attention_pair(starting, ending, trans, pair: torch.Tensor, mask: torch.Tensor | None, incoming=None) -> torch.Tensor:
    """``ending(starting(pair, mask), mask)`` with the boundary fused (``C``), then ``trans`` (``D``) unless it is None.  Call
    :func:`tail_front_refusal` (and :func:`refusal` with ``trans``) first.  ``incoming``: the triangle multiplication before them, ``pair`` its
    input, its boundary fused too (``B``, :func:`trimul_front_refusal`)."""
    from foldjet_engine.kernels.integrations import trimul_h100
    from foldjet_engine.kernels.pair_block import cuda as pbc

    args = [pair.contiguous(), *ta._params(starting), mask.contiguous() if mask is not None else pair.new_empty(0, dtype=torch.bool)]
    eps = [starting.ln_pair.eps, ending.ln_pair.eps, trans.ln_in.eps if trans is not None else 0.0]
    t_args = _transition_args(trans) if trans is not None else []
    b_args = trimul_h100.any_length_leaves(incoming) if incoming is not None else []
    cf = ["C" in FUSE and eps[0] == eps[1] == _CF_EPS, "D" in FUSE and eps[1] == eps[2] == _CF_EPS]
    split = pbc.split(pair.shape[1])
    return _attention_pair_op(args, list(ta._params(ending)), t_args, b_args, eps, not ending.transposed_bias, split, cf)


# --------------------------------------------------------------------------------------------- Training Boundary C Fusion
def _train_attn_refusal(attn, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    if getattr(attn, "dead", False) or attn.backend != "cuda":
        return "not a live cuda TriangleAttention"
    if attn.training and attn.p_drop > 0.0:
        return "live dropout"
    route, why = attn._cuda_route(pair, mask)
    if route != "sm90":
        return why or "not the sm90 route"
    if ta._kind(attn, pair, mask) != ta.FUSED:
        return "not the fused d_pair 128 x 4 heads path"
    if ta._variant(attn) & (ta.UNTRANSPOSED | ta.DUAL | ta.UPDATE) or any(b is not None for b in ta._biases(attn)):
        return "variant with custom output layout / projection biases"
    return None


def train_attention_pair_refusal(starting, ending, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when training Boundary C fusion serves ``ending(starting(pair, mask), mask)``."""
    if not TRAIN_FUSE:
        return "disabled"
    if not torch.is_grad_enabled():
        return "not training"
    if not (
        pair.requires_grad
        or any(p.requires_grad for p in starting.parameters())
        or any(p.requires_grad for p in ending.parameters())
    ):
        return "no gradients required"
    if (why := _pair_refusal(pair)) is not None:
        return why
    if not starting.starting or ending.starting:
        return "requires starting then ending TriangleAttention"
    bsz, length = pair.shape[0], pair.shape[1]
    if length % 128 != 0 or bsz > ta.max_batch(ta.FUSED, length):
        return "L must be a multiple of 128 within max_batch"
    if ta._rows_blocks(ta.FUSED, pair, starting.n_head) != 1:
        return "row-blocked path"
    index = pair.device.index if pair.device.index is not None else torch.cuda.current_device()
    chunk, _ = ta.plan(ta.FUSED, bsz, length, 128, starting.n_head, True, ta._total_memory(index), 32, False)
    if chunk < bsz:
        return "sample-chunked path"
    return _train_attn_refusal(starting, pair, mask) or _train_attn_refusal(ending, pair, mask)


def _train_core_fwd(hs, q, k, v, sbias, B: int, L: int):
    shp = (B, L, L, hs.H, hs.D)
    if hs.SPARSE_TOPK > 0 and 128 <= L <= 2048 and L % 64 == 0 and hs.SPARSE_TOPK < L // 64 and q.dtype == torch.bfloat16:
        sp = hs._bwd_qkv_sparse()
        ak, nak, aq, naq = sp.select_sparse_tiles(sbias, min(hs.SPARSE_TOPK, 6))
        hs._cache_sparse_bwd_tiles(sbias, aq, naq)
        return sp.triattn_fwd_sparse(q.view(shp), k.view(shp), v.view(shp), sbias, hs.D**-0.5, ak, nak)
    if hs.TRAIN_CF_CORE and L <= hs.TRAIN_CF_MAX_L and L % 64 == 0 and B <= 64 and q.dtype == torch.bfloat16:
        cf = hs._core_train_cf()
        if L <= 256:
            return cf.triattn_short_train(q.view(shp), k.view(shp), v.view(shp), sbias, hs.D**-0.5, True, None, False)
        return cf.triattn_stream_train(q.view(shp), k.view(shp), v.view(shp), sbias, hs.D**-0.5, True, None, False)
    o, lse, _, _ = hs._core().triattn_fwd(q.view(shp), k.view(shp), v.view(shp), sbias, hs.D**-0.5, True)
    return o, lse


class _AttentionPairTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eps_s: float, eps_e: float, flip_e: bool, pair: torch.Tensor, mask: torch.Tensor, *params):
        from foldjet_engine.kernels.pair_block import cuda as pbc
        from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

        s_params = params[:8]
        e_params = params[8:16]
        B, L, _, C = pair.shape
        x = pair.contiguous()
        m = hs._mod()
        sw4, swb16, swo16 = hs._pack_params(*s_params[2:])
        ew4, ewb16, ewo16 = hs._pack_params(*e_params[2:])
        slw, slb = s_params[0].float().contiguous(), s_params[1].float().contiguous()
        elw, elb = e_params[0].float().contiguous(), e_params[1].float().contiguous()
        empty = torch.empty(0, device=x.device)
        m_arg = mask.contiguous() if mask.numel() > 0 else empty.bool()

        # 1. Starting front + core
        q1, k1, v1, g1, sbias1 = m.tri_front(x.view(-1, C), slw, slb, eps_s, sw4, swb16, m_arg, B, L, hs.D**-0.5, False)
        o1, lse1 = _train_core_fwd(hs, q1, k1, v1, sbias1, B, L)

        # 2. Fused Boundary C: starting tail + ending front (bit-exact BF16, eliminates 256 MB transposed read of y1)
        y1, q2, k2, v2, g2, sbias2 = pbc.tail_front_train(
            x, o1.view(-1, C), g1, swo16, ew4, ewb16, elw, elb, m_arg, L, eps_e, hs.D**-0.5, flip_e
        )

        # 3. Ending core + tail
        o2, lse2 = _train_core_fwd(hs, q2, k2, v2, sbias2, B, L)
        out = m.tri_tail(g2, o2.view(-1, C), y1.view(-1, C), ewo16, empty.bfloat16(), L, True).view(B, L, L, C)

        ctx.cfg = (eps_s, eps_e, flip_e)
        ctx.save_for_backward(
            x, y1, *s_params, *e_params,
            q1, k1, v1, g1, sbias1, o1, lse1, sw4, swo16,
            q2, k2, v2, g2, sbias2, o2, lse2, ew4, ewo16,
        )
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

        eps_s, eps_e, flip_e = ctx.cfg
        saved = ctx.saved_tensors
        x, y1 = saved[0], saved[1]
        s_params = saved[2:10]
        e_params = saved[10:18]
        saved_s = saved[18:27]
        saved_e = saved[27:36]
        need_e = any(ctx.needs_input_grad[13:21])
        need_s = any(ctx.needs_input_grad[5:13])

        e_grads = hs.train_backward(
            dy, y1, *e_params, eps_e, None, saved_e, trans=True, flip=flip_e, wgrad=need_e
        )
        dy1 = e_grads[0]
        s_grads = hs.train_backward(
            dy1, x, *s_params, eps_s, None, saved_s, trans=False, flip=False, wgrad=need_s
        )
        dx = s_grads[0]
        s_pgrads = [g if g.numel() else None for g in s_grads[1:]]
        e_pgrads = [g if g.numel() else None for g in e_grads[1:]]
        return (None, None, None, dx, None, *s_pgrads, *e_pgrads)


def forward_attention_pair_train(starting, ending, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Training ``ending(starting(pair, mask), mask)`` with Boundary C fused via ``tail_front_train_sm90``."""
    m = mask if mask is not None else pair.new_empty(0, dtype=torch.bool)
    return _AttentionPairTrainFn.apply(
        starting.ln_pair.eps,
        ending.ln_pair.eps,
        not ending.transposed_bias,
        pair.contiguous(),
        m,
        *ta._params(starting),
        *ta._params(ending),
    )


# --------------------------------------------------------------------------------------------- Training MiniWorld TriMul K3 + Transition Fusion
TRAIN_TRIMUL_TRANS_FUSE = os.environ.get("FJE_PAIR_BLOCK_TRAIN_TRIMUL_TRANS_FUSE", "1") != "0"
TRAIN_TRIMUL_TRANS_BWD_FUSE = os.environ.get("FJE_PAIR_BLOCK_TRAIN_TRIMUL_TRANS_BWD_FUSE", "1") != "0"
_ZT_FP8_STATES: dict = {}


def _get_zt_fp8_state(key, device):
    st = _ZT_FP8_STATES.get(key)
    if st is None:
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8

        if len(_ZT_FP8_STATES) >= 64:
            _ZT_FP8_STATES.pop(next(iter(_ZT_FP8_STATES)))
        st = F8.BidirFP8State.create(device, headroom=1.25, fast_accum=True)
        _ZT_FP8_STATES[key] = st
    return st


def train_trimul_transition_refusal(tri_multi, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when MiniWorld training fusion serves ``trans(tri_multi(pair, mask))``."""
    if not (TRAIN_FUSE and TRAIN_TRIMUL_TRANS_FUSE):
        return "disabled"
    if not torch.is_grad_enabled():
        return "not training"
    if not (
        pair.requires_grad
        or any(p.requires_grad for p in tri_multi.parameters())
        or any(p.requires_grad for p in trans.parameters())
    ):
        return "no gradients required"
    if (why := _pair_refusal(pair)) is not None:
        return why
    if not pair.is_contiguous() or pair.shape[1] != pair.shape[2] or pair.shape[1] % 64 != 0:
        return "pair must be contiguous square [B, L, L, 128] with L % 64 == 0"
    if getattr(tri_multi, "dead", False) or getattr(tri_multi, "backend", "pytorch") != "cuda":
        return "not a live cuda BidirectionalTriangleMultiplication"
    if tri_multi.training and tri_multi.p_drop > 0.0:
        return "live dropout"
    if tri_multi.d_hidden != 128 or tri_multi.ln_pair.eps != 1e-5 or tri_multi.ln_out.eps != 1e-5:
        return "d_hidden 128 and LayerNorm eps 1e-5 required"
    if mask is not None and mask.ndim != 2:
        return "only 2D token mask supported"
    from foldjet_engine.kernels.integrations import trimul_h100

    if not trimul_h100.serves(tri_multi, pair):
        return "trimul_h100 does not serve this call"
    chunk, _ = trimul_h100._plan(tri_multi, pair, False)
    if chunk < pair.shape[0]:
        return "sample-chunked trimul path"
    if trans.dead or trans.d_hidden != 128 or trans.n != 4 or getattr(trans, "backend", "pytorch") != "cuda":
        return "pair Transition must be live d 128 / n 4 on cuda backend"
    if trans.ln_in.weight is None or trans.ln_in.bias is None:
        return "Transition LayerNorm has no affine"
    mats = (trans.expand_a.weight, trans.expand_b.weight, trans.squeeze.weight)
    if any(p.dtype not in (torch.bfloat16, torch.float32) for p in mats) or len({p.dtype for p in mats}) != 1:
        return "Transition projections must share one dtype, bfloat16 or float32"
    from foldjet_engine.kernels.transition.cuda import fp8_sm90a, fused_sm90a

    if fp8_sm90a.POLICY is not None:
        return "opt-in FP8 Transition route is armed"
    if not fused_sm90a.supported(pair, mats[0], mats[2]):
        return "fused sm90a Transition does not support this call"
    return None


class _TriMulTransitionTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eps_tm: float, eps_tr: float, pair: torch.Tensor, mask: torch.Tensor, *params):
        from foldjet_engine.kernels.pair_block import cuda as pbc
        from foldjet_engine.kernels.transition.cuda import fused_sm90a
        from foldjet_engine.kernels.trimul_inproj.cuda import _h100_pack as HP
        from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_training as HT

        # params[:10]: wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo
        # params[10:15]: tgw, tgb, wa, wb, ws
        tm_orig = params[:10]
        tgw, tgb, wa_orig, wb_orig, ws_orig = params[10:15]
        x = pair.contiguous()
        B, n, _, C = x.shape
        rows = B * n

        if mask.numel() == 0:
            pair_mask = torch.ones(rows, device=x.device, dtype=torch.bool)
        else:
            pair_mask = mask.reshape(-1)
            if pair_mask.dtype != torch.bool:
                pair_mask = pair_mask != 0

        tm_weights = list(tm_orig[:6])
        tm_master = any(w.dtype == torch.float32 for w in tm_weights)
        tm_native = T.preserve_training(C) or T.d128_training(x, bidirectional=True)
        unit_scale = HP.training_unit_scale(x) if tm_native else x.new_ones((rows, C))

        if tm_native:
            tm_w_bf16 = list(HP.cast_training_weights(tm_weights))
        elif tm_master:
            tm_w_bf16 = [torch.empty_like(w, dtype=x.dtype) for w in tm_weights]
            torch._foreach_copy_(tm_w_bf16, tm_weights)
        else:
            tm_w_bf16 = [w.contiguous() for w in tm_weights]

        gi, bi, go, bo = [t.float().contiguous() for t in tm_orig[6:10]]
        tm_leaves_bf16 = [x, *tm_w_bf16, gi, bi, go, bo]

        # 1. TriMul K1 + contraction (Zero-Transpose FP8 when FJE_TRIMUL_FP8=1 at L=384/768, else pure BF16)
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as _S

        use_zt_fp8 = bool(_S.TRIMUL_FP8 and B == 1 and pair_mask.ndim == 1 and n in (384, 768))
        fp8_key = (tm_orig[5].data_ptr(), n, x.device.index) if use_zt_fp8 else None
        with T.native_context(x.device), T.preserved_d128_context(T.d128_training(x, bidirectional=True)):
            d = HT._data(tm_leaves_bf16, pair_mask, unit_scale)
            if use_zt_fp8:
                from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8
                from foldjet_engine.kernels.trimul_inproj.cuda import h100_tc8_bidir as TC8

                st = _get_zt_fp8_state(fp8_key, x.device)
                ab = F8.front_bidir_fp8(
                    x,
                    d["mask"],
                    d["gi"],
                    d["bi"],
                    wq=tm_w_bf16[:4],
                    inv_scale=st.inv_scale[:4],
                    amax=st.amax[:4],
                    save_xn=False,
                )
                tri = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
                s_lo, s_li, s_ro, s_ri = st.scale[0, 0:1], st.scale[1, 0:1], st.scale[2, 0:1], st.scale[3, 0:1]
                TC8.contract_tc8_bidir(ab[:128], ab[256:384], tri[:128], s_lo, s_ro, "nt", fast_accum=st.fast_accum)
                TC8.contract_tc8_bidir(ab[128:256], ab[384:], tri[128:], s_li, s_ri, "tn", fast_accum=st.fast_accum)
            else:
                ab = HT._front(d)
                tri = HT._contract(ab, n, 0, site_ptr=d["wp"].data_ptr())
            w1 = d["w1"]

        # 2. Transition weight prep
        wa, wb, ws, wst = fused_sm90a._cuda_prepare(wa_orig, wb_orig, ws_orig)
        wa, wb, ws = wa.contiguous(), wb.contiguous(), ws.contiguous()
        tgw_f, tgb_f = tgw.float().contiguous(), tgb.float().contiguous()

        # 3. Fused TriMul K3 + Transition forward
        out, y, xn_tm, ro_tm, xn_tr, rstd_tr, c1_tr = pbc.trimul_k3_transition_train(
            x, tri, tm_w_bf16[4], tm_w_bf16[5], gi, bi, go, bo,
            wa, wb, wst, tgw_f, tgb_f, eps_tm, eps_tr,
        )

        ctx.cfg = (eps_tm, eps_tr, tm_master, tm_native, (tgw.dtype, tgb.dtype, wa_orig.dtype, wb_orig.dtype, ws_orig.dtype), fp8_key)
        ctx.tm_orig_dtypes = [x.dtype, *(p.dtype for p in tm_orig)]
        ctx.save_for_backward(
            x, pair_mask, unit_scale, *tm_orig, *tm_w_bf16,
            ab, tri, xn_tm, ro_tm, w1,
            y, xn_tr, rstd_tr, c1_tr, tgw_f, wa, wb, ws,
        )
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from foldjet_engine.kernels.transition.cuda import fused_sm90a
        from foldjet_engine.kernels.trimul_inproj.cuda import _h100_pack as HP
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_training as HT

        _eps_tm, _eps_tr, tm_master, tm_native, tr_dtypes, fp8_key = ctx.cfg
        gdt, bdt, adt, bwdt, sdt = tr_dtypes
        s = ctx.saved_tensors
        x, pair_mask, unit_scale = s[0], s[1], s[2]
        tm_orig = list(s[3:13])
        tm_w_bf16 = list(s[13:19])
        ab, tri, xn_tm, ro_tm, w1 = s[19:24]
        y, xn_tr, rstd_tr, c1_tr, tgw_f, wa, wb, ws = s[24:32]
        n = x.shape[1]

        dy_flat = dy.reshape(-1, dy.shape[-1]).contiguous()
        tm_leaves_bf16 = [x, *tm_w_bf16, *tm_orig[6:10]]
        empty_f32 = x.new_empty((0,), dtype=torch.float32)

        # Fused Backward Boundary: Transition unified dxn_only -> fused (Transition LN_bwd + TriMul B1[BF16/FP8]) -> contracts -> B7
        if (
            TRAIN_TRIMUL_TRANS_BWD_FUSE
            and fused_sm90a.UNIFIED_BWD
            and HT.BIDIR_B1_V2
            and HT.BIDIR_B7_V2
            and ((fp8_key is not None and n in (384, 768)) or (fp8_key is None and n >= 768))
            and n % 64 == 0
            and any(ctx.needs_input_grad[14:19])
            and wa.shape == (512, 128)
        ):
            from foldjet_engine.kernels.transition.cuda import unified_bwd_sm90a as UBWD
            from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
            from foldjet_engine.kernels.trimul_inproj.cuda import h100_b7_v2 as B7V2

            dxn_mode = int(os.environ.get("FJE_UNIFIED_BWD_DXN_MODE", "4"))
            repl = int(os.environ.get("FJE_UNIFIED_BWD_REPL", "16"))
            dxn_buf, dwa, dwb, dws = UBWD._ext(dxn_mode, repl).transition_bwd_unified_dxn_only(
                dy_flat, y, xn_tr, wa, wb, ws, adt == torch.float32
            )
            with T.native_context(x.device), T.preserved_d128_context(tm_native):
                d = HT._data(tm_leaves_bf16, pair_mask, unit_scale, packed=w1, for_backward=True)
                d["master_weights"] = tm_master
                use_b7_v4 = bool(
                    HT.BIDIR_B1B7_V4
                    and x.shape[0] == 1
                    and all(w.shape == (256, 128) and w.dtype == torch.bfloat16 and w.is_contiguous() for w in tm_w_bf16[:4])
                )
                if fp8_key is not None:
                    from foldjet_engine.kernels.pair_block.cuda import transition_ln_b1_fp8_bwd as TRB1F8
                    from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8
                    from foldjet_engine.kernels.trimul_inproj.cuda import h100_tc8_bidir as TC8

                    st = _get_zt_fp8_state(fp8_key, x.device)
                    dy_tm, dgam, dbeta, dg_or_dxn, dwg, dt8, dgo, dbo, dwp = TRB1F8.Plan(
                        dict(d, x=xn_tm),
                        dxn_buf,
                        y,
                        dy_flat,
                        rstd_tr,
                        c1_tr,
                        tgw_f,
                        tri,
                        ro_tm,
                        st.inv_scale[4:6],
                        st.amax[4:6],
                        emit_dxngate=use_b7_v4,
                        defines={"MASTER_FP32": int(tm_master)},
                    )()
                    dxn_buf.zero_()
                    dl = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
                    dr = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
                    s_lo, s_li, s_ro, s_ri = st.scale[0, 0:1], st.scale[1, 0:1], st.scale[2, 0:1], st.scale[3, 0:1]
                    s_dto, s_dti = st.scale[4, 0:1], st.scale[5, 0:1]
                    fa = st.fast_accum
                    TC8.contract_tc8_bidir(ab[384:], dt8[128:], dl[128:], s_ri, s_dti, "nt", fast_accum=fa)
                    TC8.contract_tc8_bidir(ab[128:256], dt8[128:], dr[128:], s_li, s_dti, "nn", fast_accum=fa)
                    TC8.contract_tc8_bidir(dt8[:128], ab[256:384], dl[:128], s_dto, s_ro, "nn", fast_accum=fa)
                    TC8.contract_tc8_bidir(dt8[:128], ab[:128], dr[:128], s_dto, s_lo, "tn", fast_accum=fa)
                    if use_b7_v4:
                        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b1_b7_v4 as V4

                        b7 = V4.B7V4Plan(d, dy_tm.reshape_as(x), dl, dr, dg_or_dxn, xn=xn_tm)
                    else:
                        b7 = B7V2.Plan(d, dy_tm.reshape_as(x), dl, dr, dg_or_dxn, xn=xn_tm)
                    dx, _dwl, _dwlg, _dwr, _dwrg, dgi, dbi = b7()
                    F8.update_scales_inplace(st.amax, st.scale, st.inv_scale, st.sat, headroom=st.headroom, length=n)
                else:
                    from foldjet_engine.kernels.pair_block.cuda import transition_ln_b1_bwd as TRB1

                    dy_tm, dgam, dbeta, dg_or_dxn, dwg, dt, dgo, dbo, dwp = TRB1.Plan(
                        dict(d, x=xn_tm),
                        dxn_buf,
                        y,
                        dy_flat,
                        rstd_tr,
                        c1_tr,
                        tgw_f,
                        tri,
                        ro_tm,
                        emit_dxngate=use_b7_v4,
                        defines={"MASTER_FP32": int(tm_master)},
                    )()
                    dxn_buf.zero_()
                    dl, dr = HT._contract_grads(ab, dt, n, 0, site_ptr=d["wp"].data_ptr())
                    if use_b7_v4:
                        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b1_b7_v4 as V4

                        b7 = V4.B7V4Plan(d, dy_tm.reshape_as(x), dl, dr, dg_or_dxn, xn=xn_tm)
                    else:
                        b7 = B7V2.Plan(d, dy_tm.reshape_as(x), dl, dr, dg_or_dxn, xn=xn_tm)
                    dx, _dwl, _dwlg, _dwr, _dwrg, dgi, dbi = b7()
                grads = [
                    dx.reshape_as(x),
                    *(w.t() for w in b7.dw.unbind()),
                    HP.dense_native(dwg.t()) if T.preserve_d128_training() else dwg.t().contiguous(),
                    dwp,
                    dgi,
                    dbi,
                    dgo,
                    dbo,
                ]
            tr_pgrads = (dgam.to(gdt), dbeta.to(bdt), dwa.to(adt), dwb.to(bwdt), dws.to(sdt))
        else:
            # 1. Transition backward
            if fused_sm90a.FROZEN_BWD and not any(ctx.needs_input_grad[14:19]):
                (dy_tm,) = fused_sm90a._bwd_frozen_launch(dy_flat, y, xn_tr, rstd_tr, c1_tr, tgw_f, wa, wb, ws)
                tr_pgrads = (None, None, None, None, None)
            else:
                dy_tm, dgam, dbeta, dwa, dwb, dws = fused_sm90a._bwd_launch(
                    dy_flat, y, xn_tr, rstd_tr, c1_tr, tgw_f, wa, wb, ws, adt == torch.float32
                )
                tr_pgrads = (dgam.to(gdt), dbeta.to(bdt), dwa.to(adt), dwb.to(bwdt), dws.to(sdt))

            # 2. TriMul backward
            if fp8_key is not None:
                from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
                from foldjet_engine.kernels.trimul_inproj.cuda import h100_tc8_bidir as TC8

                st = _get_zt_fp8_state(fp8_key, x.device)
                with T.native_context(x.device), T.preserved_d128_context(tm_native):
                    grads = TC8._zt_bidir_fp8_bwd(
                        tm_leaves_bf16,
                        pair_mask,
                        unit_scale,
                        (ab, tri, xn_tm, ro_tm, w1),
                        dy_tm.reshape_as(x),
                        st,
                        fp32_dw=tm_master,
                    )
            else:
                grads = HT.backward(
                    tm_leaves_bf16, pair_mask, unit_scale,
                    [ab, tri, xn_tm, ro_tm, w1, empty_f32],
                    dy_tm.reshape_as(x), tm_master, tm_native, 0,
                )
                grads = [grads[0], *(w.t() for w in grads[1].unbind()), *grads[2:]]

        orig_leaves = [x, *tm_orig]
        if tm_native:
            grads = HP.native_training_grads(grads, orig_leaves)
        else:
            grads = [g.to(t.dtype) for g, t in zip(grads, orig_leaves, strict=True)]
        return (None, None, grads[0], None, *grads[1:], *tr_pgrads)


def forward_trimul_transition_train(tri_multi, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Training ``trans(tri_multi(pair, mask))`` with K3 + Transition fused via ``trimul_k3_transition_train_sm90``."""
    m = mask.contiguous() if mask is not None else pair.new_empty(0, dtype=torch.bool)
    tm_params = (
        tri_multi.to_left.weight,
        tri_multi.to_left_gate.weight,
        tri_multi.to_right.weight,
        tri_multi.to_right_gate.weight,
        tri_multi.to_gate.weight,
        tri_multi.to_out.weight,
        tri_multi.ln_pair.weight,
        tri_multi.ln_pair.bias,
        tri_multi.ln_out.weight,
        tri_multi.ln_out.bias,
    )
    tr_params = (
        trans.ln_in.weight,
        trans.ln_in.bias,
        trans.expand_a.weight,
        trans.expand_b.weight,
        trans.squeeze.weight,
    )
    return _TriMulTransitionTrainFn.apply(
        float(tri_multi.ln_pair.eps),
        float(trans.ln_in.eps),
        pair.contiguous(),
        m,
        *tm_params,
        *tr_params,
    )


INFER_TRIMUL_TRANS_FUSE = os.environ.get("FJE_PAIR_BLOCK_INFER_TRIMUL_TRANS_FUSE", "1") != "0"


def infer_trimul_transition_refusal(tri_multi, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when MiniWorld inference fusion serves ``trans(tri_multi(pair, mask))`` via ``trimul_k3_trans_infer``."""
    if not INFER_TRIMUL_TRANS_FUSE:
        return "disabled"
    if torch.is_grad_enabled():
        return "training mode"
    if (why := _pair_refusal(pair)) is not None:
        return why
    if not pair.is_contiguous() or pair.shape[1] != pair.shape[2] or pair.shape[1] % 64 != 0 or pair.shape[1] < 256:
        return "pair must be contiguous square [B, L, L, 128] with L >= 256 and L % 64 == 0"
    if getattr(tri_multi, "dead", False) or getattr(tri_multi, "backend", "pytorch") != "cuda":
        return "not a live cuda BidirectionalTriangleMultiplication"
    if tri_multi.training and tri_multi.p_drop > 0.0:
        return "live dropout"
    if tri_multi.d_hidden != 128 or tri_multi.ln_pair.eps != 1e-5 or tri_multi.ln_out.eps != 1e-5:
        return "d_hidden 128 and LayerNorm eps 1e-5 required"
    if mask is not None and mask.ndim != 2:
        return "only 2D token mask supported"
    if trans.dead or trans.d_hidden != 128 or trans.n != 4 or getattr(trans, "backend", "pytorch") != "cuda":
        return "pair Transition must be live d 128 / n 4 on cuda backend"
    if trans.ln_in.weight is None or trans.ln_in.bias is None:
        return "Transition LayerNorm has no affine"
    mats = (trans.expand_a.weight, trans.expand_b.weight, trans.squeeze.weight)
    if any(p.dtype not in (torch.bfloat16, torch.float32) for p in mats) or len({p.dtype for p in mats}) != 1:
        return "Transition projections must share one dtype, bfloat16 or float32"
    from foldjet_engine.kernels.transition.cuda import fp8_sm90a, fused_sm90a

    if fp8_sm90a.POLICY is not None:
        return "opt-in FP8 Transition route is armed"
    if not fused_sm90a.supported(pair, mats[0], mats[2]):
        return "fused sm90a Transition does not support this call"
    return None


_INFER_WEIGHT_CACHE: dict[tuple, tuple] = {}
_INFER_WEIGHT_CACHE_MAX = 64
_INFER_ZT_FP8_STATES: dict[tuple, list] = {}
_INFER_ZT_FP8_STATES_MAX = 64


def _infer_trimul_trans_weights(tri_multi, trans):
    """Cache prepared BF16/FP32 inference weights keyed by (id, _version, data_ptr) with bounded LRU."""
    tm_raw = (
        tri_multi.to_left.weight,
        tri_multi.to_left_gate.weight,
        tri_multi.to_right.weight,
        tri_multi.to_right_gate.weight,
        tri_multi.to_gate.weight,
        tri_multi.to_out.weight,
        tri_multi.ln_pair.weight,
        tri_multi.ln_pair.bias,
        tri_multi.ln_out.weight,
        tri_multi.ln_out.bias,
    )
    tr_raw = (
        trans.expand_a.weight,
        trans.expand_b.weight,
        trans.squeeze.weight,
        trans.ln_in.weight,
        trans.ln_in.bias,
    )
    key = tuple((id(p), p._version, p.data_ptr()) for p in (*tm_raw, *tr_raw))
    cached = _INFER_WEIGHT_CACHE.pop(key, None)
    if cached is not None:
        _INFER_WEIGHT_CACHE[key] = cached
        return cached

    from foldjet_engine.kernels.transition.cuda import fused_sm90a

    wl, wlg, wr, wrg, wg, wp = (
        w.to(torch.bfloat16).contiguous() if w.dtype != torch.bfloat16 or not w.is_contiguous() else w
        for w in tm_raw[:6]
    )
    gi = tm_raw[6].float().contiguous()
    bi = tm_raw[7].float().contiguous()
    go = tm_raw[8].float().contiguous()
    bo = tm_raw[9].float().contiguous()

    wa, wb, _ws, wst = fused_sm90a._cuda_prepare(tr_raw[0], tr_raw[1], tr_raw[2])
    wa = wa.contiguous()
    wb = wb.contiguous()
    wst = wst.contiguous()
    tgw_f = tr_raw[3].float().contiguous()
    tgb_f = tr_raw[4].float().contiguous()

    entry = ((wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo), (wa, wb, wst, tgw_f, tgb_f))
    if not torch.cuda.is_current_stream_capturing():
        if len(_INFER_WEIGHT_CACHE) >= _INFER_WEIGHT_CACHE_MAX:
            _INFER_WEIGHT_CACHE.pop(next(iter(_INFER_WEIGHT_CACHE)))
        _INFER_WEIGHT_CACHE[key] = entry
    return entry


def _get_infer_zt_fp8_state(key, device):
    entry = _INFER_ZT_FP8_STATES.pop(key, None)
    if entry is not None:
        _INFER_ZT_FP8_STATES[key] = entry
        return entry
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8

    if len(_INFER_ZT_FP8_STATES) >= _INFER_ZT_FP8_STATES_MAX:
        _INFER_ZT_FP8_STATES.pop(next(iter(_INFER_ZT_FP8_STATES)))
    entry = [F8.BidirFP8State.create(device, headroom=1.25, fast_accum=True), False]
    _INFER_ZT_FP8_STATES[key] = entry
    return entry


def forward_trimul_transition_infer(tri_multi, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Inference ``trans(tri_multi(pair, mask))`` via BF16 ``k1self_bidir`` + ``LT_BIDIR`` or Zero-Transpose FP8 + ``trimul_k3_trans_infer``."""
    from foldjet_engine.kernels.pair_block.cuda import trimul_k3_trans_k1_infer as K3TI
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as _S

    x = pair.contiguous()
    B, n, _, _C = x.shape
    rows = B * n
    pair_mask = None if mask is None else (mask.reshape(-1).contiguous() if mask.dtype == torch.bool else (mask.reshape(-1) != 0).contiguous())

    (wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo), (wa, wb, wst, tgw_f, tgb_f) = _infer_trimul_trans_weights(tri_multi, trans)

    if _S.TRIMUL_FP8 and B == 1 and n in (384, 768):
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_tc8_bidir as TC8

        fp8_key = (id(tri_multi.to_out.weight), tri_multi.to_out.weight.data_ptr(), n, x.device.index)
        st_entry = _get_infer_zt_fp8_state(fp8_key, x.device)
        st, calibrated = st_entry
        ab = None
        if not calibrated:
            ab = F8.front_bidir_fp8(
                x,
                pair_mask,
                gi,
                bi,
                wq=(wl, wlg, wr, wrg),
                inv_scale=st.inv_scale[:4],
                amax=st.amax[:4],
                save_xn=False,
                eps=tri_multi.ln_pair.eps,
            )
            F8.update_scales_inplace(st.amax, st.scale, st.inv_scale, None, headroom=st.headroom, length=n)
            if not torch.cuda.is_current_stream_capturing():
                st_entry[1] = True
        ab = F8.front_bidir_fp8(
            x,
            pair_mask,
            gi,
            bi,
            wq=(wl, wlg, wr, wrg),
            inv_scale=st.inv_scale[:4],
            amax=st.amax[:4],
            ab8=ab,
            save_xn=False,
            eps=tri_multi.ln_pair.eps,
        )
        tri = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
        s_lo, s_li, s_ro, s_ri = st.scale[0, 0:1], st.scale[1, 0:1], st.scale[2, 0:1], st.scale[3, 0:1]
        TC8.contract_tc8_bidir(ab[:128], ab[256:384], tri[:128], s_lo, s_ro, "nt", fast_accum=st.fast_accum)
        TC8.contract_tc8_bidir(ab[128:256], ab[384:], tri[128:], s_li, s_ri, "tn", fast_accum=st.fast_accum)
        out = K3TI.trimul_k3_trans_infer(
            x, tri, wg, wp, gi, bi, go, bo, wa, wb, wst, tgw_f, tgb_f, tri_multi.ln_pair.eps, trans.ln_in.eps
        )
        F8.update_scales_inplace(st.amax, st.scale, st.inv_scale, st.sat, headroom=st.headroom, length=n)
        return out

    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as _H100_BMM
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_front_v2 as K1V2
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_bmm_lt_bidir import LT_BIDIR

    ab = K1V2.front_bidir(x, pair_mask, gi, bi, wq=(wl, wlg, wr, wrg), save_xn=False)
    tri = ab.new_empty((256, rows, n))
    _H100_BMM.contract(ab[:128].view(-1, n, n), ab[256:384].view(-1, n, n).transpose(-1, -2), tri[:128].view(-1, n, n), table=LT_BIDIR)
    _H100_BMM.contract(ab[128:256].view(-1, n, n).transpose(-1, -2), ab[384:].view(-1, n, n), tri[128:].view(-1, n, n), table=LT_BIDIR)

    return K3TI.trimul_k3_trans_infer(
        x, tri, wg, wp, gi, bi, go, bo, wa, wb, wst, tgw_f, tgb_f, tri_multi.ln_pair.eps, trans.ln_in.eps
    )
