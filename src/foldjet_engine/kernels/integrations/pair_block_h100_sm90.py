"""H100 (sm_90a) PairformerBlock boundary fusion: the ending-node TriangleAttention (front -> core as ``triattn_h100_sm90``) with its TAIL
and the pair Transition that follows it in ONE kernel (``kernels/pair_block/cuda/tail_transition_sm90.cu``): the tail's output pair
(``tri_tail_sm90<true>``) never reaches HBM.

Inference only (no grad, no live dropout): the call the fused ops serve is exactly the call ``triattn_h100_sm90.forward`` serves on its
FUSED kind at one launch (``_forward_one``) followed by ``Transition`` on ``kernels/transition/cuda/fused_sm90a``; :func:`serves` is
every condition of both, and a call outside it keeps the two modules' own paths.  The result equals their composition bit for bit
(tests/gpu/test_pair_block_tail_transition.py).  Training keeps the unfused path (the backward of both modules needs the pair after the
attention tail, which the fused kernel does not write; v1 has no saving variant)."""

# history: docs/version_history/kernels.integrations.pair_block_h100_sm90.md

from __future__ import annotations

import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.integrations import triattn_h100_sm90 as ta

#: switch for tests and benchmarks (an unfused comparison in the same process); never read from the environment
ENABLED = True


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


def refusal(attn, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """None when the fused boundary kernel serves ``attn`` (the ending ``TriangleAttention``) + ``trans`` (the pair ``Transition``) on
    ``pair`` / ``mask``; else the reason (the caller runs the modules one after another)."""
    if not ENABLED:
        return "disabled"
    if pair.dim() != 4 or not pair.is_cuda or pair.dtype != torch.bfloat16 or pair.shape[-1] != 128:
        return "pair: bf16 [B, L, L, 128] on CUDA"
    if torch.is_grad_enabled() and (
        pair.requires_grad or any(p.requires_grad for p in attn.parameters()) or any(p.requires_grad for p in trans.parameters())
    ):
        return "autograd is recording (the fused kernel has no saving variant)"
    if attn.starting or getattr(attn, "dead", False) or attn.backend != "cuda":
        return "an ending-node TriangleAttention on the cuda backend"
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
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    if hs.FP8_PV or not (hs.INFERENCE_FP16 and hs.INFERENCE_TAIL_GATE):
        return "the opt-in FP8 PV route / a non-default core is armed"
    length = pair.shape[1]
    if length % 128 or h100_t64.odd64(length):
        return "L a multiple of 128 (the 64-granular kernels keep their own path)"
    if ta._rows_blocks(ta.FUSED, pair, attn.n_head) != 1:
        return "the sample's working set needs blocks of pair rows"
    chunk, _ = ta.plan(ta.FUSED, pair.shape[0], length, 128, attn.n_head, False, ta._total_memory(pair.device.index or 0), 32, False)
    if chunk < pair.shape[0]:
        return "the call runs in sample chunks"
    return _transition_refusal(trans, pair)


def _fake(args, t_args, eps, eps_tr, flip, split):
    return torch.empty_like(args[0])


@opaque(fake=_fake, name="pair_block_ending_transition_sm90")
def _ending_transition_op(
    args: list[torch.Tensor], t_args: list[torch.Tensor], eps: float, eps_tr: float, flip: bool, split: int
) -> torch.Tensor:
    from foldjet_engine.kernels.pair_block.cuda import tail_transition
    from foldjet_engine.kernels.transition.cuda import _weights, fused_sm90a
    from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    pair, lnw, lnb, *weights = args[:9]
    mask = args[9] if args[9].numel() else None
    B, L, _, C = pair.shape
    w4, wb16, wo16 = ta._packed(ta.FUSED, tuple(weights))
    x = pair.contiguous()
    m = hs._mod()
    empty = torch.empty(0, device=pair.device)
    # the ending node's front and core: hs.inference, verbatim up to the tail
    q, k, v, _g, sbias = m.tri_front(
        x.view(-1, C), lnw.float().contiguous(), lnb.float().contiguous(), eps, w4, wb16, mask if mask is not None and not flip else empty.bool(),
        B, L, hs.D**-0.5, True, hs.INFERENCE_FP16, not hs.INFERENCE_TAIL_GATE,
    )  # fmt: skip
    if flip:
        sbias = hs.flip_bias(sbias, mask)
    shp = (B, L, L, hs.H, hs.D)
    o = h100_t64.fwd_even(q.view(shp), k.view(shp), v.view(shp), sbias, hs.D**-0.5, False, **hs.key_args(mask, L))[0]
    gamma, beta, wa, wb, ws = t_args
    if all(w.dtype == torch.bfloat16 for w in (wa, wb, ws)):
        wst = _weights.transposed_contiguous(ws)
    else:
        wa, wb, ws, wst = _capture.param_forms(
            "transition_d128_bf16_forms", (wa, wb, ws), lambda: fused_sm90a._cuda_prepare(wa, wb, ws), capture_reads_eager=True
        )
    return tail_transition(
        x, o.view(-1, C), w4[3 * C :], wo16, lnw.float().contiguous(), lnb.float().contiguous(), wa.contiguous(), wb.contiguous(), wst,
        gamma.float().contiguous(), beta.float().contiguous(), L, eps, eps_tr, split,
    )  # fmt: skip


def forward(attn, trans, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``trans(attn(pair, mask))`` for an ending ``TriangleAttention`` and the pair ``Transition``, one kernel after the attention core.
    Call :func:`refusal` first."""
    from foldjet_engine.kernels.pair_block import cuda as pbc

    flip = not attn.transposed_bias
    args = [pair.contiguous(), *ta._params(attn), mask if mask is not None else pair.new_empty(0, dtype=torch.bool)]
    t_args = [trans.ln_in.weight, trans.ln_in.bias, trans.expand_a.weight, trans.expand_b.weight, trans.squeeze.weight]
    return _ending_transition_op(args, t_args, attn.ln_pair.eps, trans.ln_in.eps, flip, pbc.SPLIT)
