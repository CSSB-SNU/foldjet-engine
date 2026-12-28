"""H100 (sm_90a) PairformerBlock boundary fusions, inference, bf16, d_pair 128 x 4 heads: two neighbouring updates of the pair in ONE kernel
where the second one reads what the first one writes, row by row (``kernels/pair_block/cuda``).

- ``C``: the starting-node TriangleAttention's TAIL + the ending node's FRONT (``tail_front_sm90.cu``): the ending node's strided,
  transposed read of the whole pair disappears, and with AlphaFold 3's bias orientation the bias transpose between front and core too.
- ``D``: the ending node's TAIL + the pair Transition (``tail_transition_sm90.cu``): the attention's output pair never reaches HBM.

:func:`tail_front_refusal` and :func:`refusal` say why a call is not served (every condition of the modules' own fused paths, and no
gradient, dropout, sample
chunks or row blocks); a call outside keeps the modules' own paths.  Every result equals the modules' composition bit for bit
(tests/gpu/test_pair_block_*.py).  Training keeps the unfused path (its backward reads the pairs the fused kernels do not write)."""

# history: docs/version_history/kernels.integrations.pair_block_h100_sm90.md

from __future__ import annotations

import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.integrations import triattn_h100_sm90 as ta

#: the fusions in use, switch for tests and benchmarks (an unfused comparison in the same process); never read from the environment
FUSE = "CD"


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
    if "D" not in FUSE:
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
    if "C" not in FUSE:
        return "disabled"
    if (why := _pair_refusal(pair)) is not None:
        return why
    if not starting.starting or ending.starting:
        return "a starting-node, then an ending-node TriangleAttention"
    return _attention_refusal(starting, pair, mask) or _attention_refusal(ending, pair, mask)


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


def _finish(x, o, attn: list[torch.Tensor], t_args: list[torch.Tensor], eps: float, eps_tr: float, split: int) -> torch.Tensor:
    """The ending node's tail on its core output ``o`` and the pair Transition, one kernel (``D``)."""
    from foldjet_engine.kernels.pair_block.cuda import tail_transition

    lnw, lnb, *weights = attn
    C = x.shape[-1]
    w4, _, wo16 = ta._packed(ta.FUSED, tuple(weights))
    gamma, beta, *mats = t_args
    wa, wb, _, wst = _transition_forms(*mats)
    return tail_transition(
        x, o.view(-1, C), w4[3 * C :], wo16, lnw.float().contiguous(), lnb.float().contiguous(), wa.contiguous(), wb.contiguous(), wst,
        gamma.float().contiguous(), beta.float().contiguous(), x.shape[1], eps, eps_tr, split,
    )  # fmt: skip


@opaque(fake=_fake, name="pair_block_ending_transition_sm90")
def _ending_transition_op(
    args: list[torch.Tensor], t_args: list[torch.Tensor], eps: float, eps_tr: float, flip: bool, split: int
) -> torch.Tensor:
    x, *attn, mask = args
    o = _attend(attn, x, mask if mask.numel() else None, eps, True, flip)
    return _finish(x, o, attn, t_args, eps, eps_tr, split)


@opaque(fake=_fake, name="pair_block_attention_pair_sm90")
def _attention_pair_op(
    args: list[torch.Tensor], e_args: list[torch.Tensor], t_args: list[torch.Tensor], eps: list[float], flip: bool, split: int
) -> torch.Tensor:
    """starting node -> ending node [-> pair Transition, with ``t_args``]; ``eps``: the LayerNorms' (starting, ending, transition)."""
    from foldjet_engine.kernels.pair_block.cuda import tail_front
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    x, *s_args, mask = args
    B, L, _, C = x.shape
    m = mask if mask.numel() else None
    o = _attend(s_args, x, m, eps[0], False, False)
    s4, _, so16 = ta._packed(ta.FUSED, tuple(s_args[2:]))
    e4, eb16, eo16 = ta._packed(ta.FUSED, tuple(e_args[2:]))
    ln = [t.float().contiguous() for t in (*s_args[:2], *e_args[:2])]
    y, q, k, v, sbias = tail_front(
        x, o.reshape(-1, C), s4[3 * C :], so16, ln[0], ln[1], e4, eb16, ln[2], ln[3], mask, L, eps[0], eps[1], hs.D**-0.5, flip
    )
    del o
    o = _core(q, k, v, sbias, m, L, transposed=not flip)
    del q, k, v, sbias
    if t_args:
        return _finish(y, o, e_args, t_args, eps[1], eps[2], split)
    tail = (h100_t64._front_tail() if h100_t64.odd64(L) else hs._mod()).tri_tail
    none = torch.empty(0, device=x.device, dtype=torch.bfloat16)
    gate = {"wg": e4[3 * C :], "lnw": ln[2], "lnb": ln[3], "eps": eps[1]}
    return tail(none, o.view(-1, C), y.view(-1, C), eo16, none, L, True, None, bo=None, gb=None, **gate).view(B, L, L, C)


def _transition_args(trans) -> list[torch.Tensor]:
    return [trans.ln_in.weight, trans.ln_in.bias, trans.expand_a.weight, trans.expand_b.weight, trans.squeeze.weight]


def forward(attn, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``trans(attn(pair, mask))`` for an ending ``TriangleAttention`` and the pair ``Transition`` (``D``).  Call :func:`refusal` first."""
    from foldjet_engine.kernels.pair_block import cuda as pbc

    args = [pair.contiguous(), *ta._params(attn), mask if mask is not None else pair.new_empty(0, dtype=torch.bool)]
    return _ending_transition_op(
        args, _transition_args(trans), attn.ln_pair.eps, trans.ln_in.eps, not attn.transposed_bias, pbc.split(pair.shape[1])
    )


def forward_attention_pair(starting, ending, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``ending(starting(pair, mask), mask)`` with the boundary fused (``C``), then ``trans`` (``D``) unless it is None.  Call
    :func:`tail_front_refusal` (and :func:`refusal` with ``trans``) first."""
    from foldjet_engine.kernels.pair_block import cuda as pbc

    args = [pair.contiguous(), *ta._params(starting), mask if mask is not None else pair.new_empty(0, dtype=torch.bool)]
    eps = [starting.ln_pair.eps, ending.ln_pair.eps, trans.ln_in.eps if trans is not None else 0.0]
    t_args = _transition_args(trans) if trans is not None else []
    return _attention_pair_op(args, list(ta._params(ending)), t_args, eps, not ending.transposed_bias, pbc.split(pair.shape[1]))
