"""H100: ``transition(attention(msa, pair, mask))`` of an MSA block with the boundary between the two modules fused, inference, bf16
(``kernels/pair_weighted_averaging/cuda/out_transition.py``). The averaging's own kernels run up to its contraction ``o = w . v``; its gated output
projection, the residual and the whole transition are the one kernel. :func:`refusal` says why a call is not served."""

from __future__ import annotations

import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.integrations import pwa_wide as _wide

#: A/B switch of tests and benchmarks (False: every call refuses, the caller runs the two modules)
ENABLED = True


def refusal(attention, transition, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """Why the fused kernel does not take the call (None: it does)."""
    if not ENABLED:
        return "switched off"
    if not msa.is_cuda or torch.cuda.get_device_capability(msa.device) != (9, 0):
        return "H100 only"
    if attention.backend != "cuda" or transition.backend != "cuda":
        return "both modules must be on the cuda backend"
    if attention.dead or transition.dead:
        return "a dead module"
    if attention.training and attention.drop_msa.p_drop > 0.0:
        return "live dropout"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (msa, pair, *attention.parameters(), *transition.parameters())):
        return "autograd is recording"
    if msa.dim() != 4 or msa.shape[0] != 1 or msa.dtype != torch.bfloat16 or pair.dtype != torch.bfloat16:
        return "one bf16 sample"
    if (msa.shape[3], attention.to_value.weight.shape[0], transition.d_hidden, transition.n) != (64, 64, 64, 4):
        return "d_msa 64, 8 heads x 8, transition n 4"
    if attention.n_head != 8 or transition.ln_in.weight is None or transition.ln_in.bias is None:
        return "8 heads and an affine LayerNorm"
    from foldjet_engine.kernels.integrations import pwa_fp8

    if pwa_fp8.serves_wide(64, 8, msa.shape[1], msa.shape[2]):
        return "the opt-in FP8 route is armed"
    return attention._supports_cuda(msa, pair, mask)


def _fake(args, tr, eps_m, eps_z, eps_t):
    return torch.empty_like(args[0][0])


@opaque(fake=_fake, name="msa_attention_transition_h100")
def _op(args: list[torch.Tensor], tr: list[torch.Tensor], eps_m: float, eps_z: float, eps_t: float) -> torch.Tensor:
    from foldjet_engine.kernels.pair_weighted_averaging.cuda.out_transition import ext

    m = args[0][0]
    o, (lnw, lnb, wg16, wo16) = _wide.contraction(args, eps_m, eps_z)

    def forms():
        bf = torch.bfloat16
        gw, gb, wa, wb, ws = (t.detach() for t in tr)
        return (
            gw.float().contiguous(),
            gb.float().contiguous(),
            wa.to(bf).contiguous(),
            wb.to(bf).contiguous(),
            ws.to(bf).t().contiguous(),
        )

    gw, gb, wa, wb, wst = _capture.param_forms("msa_attention_transition", tr, forms, capture_reads_eager=True)
    return ext().pwa_out_transition(o, m, wg16, wo16, lnw, lnb, eps_m, wa, wb, wst, gw, gb, eps_t)


def forward(attention, transition, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``transition(attention(msa, pair, mask))``. Call :func:`refusal` first."""
    args, n = _wide.inference_args(attention, msa, pair, mask)
    tr = [transition.ln_in.weight, transition.ln_in.bias, transition.expand_a.weight, transition.expand_b.weight, transition.squeeze.weight]
    eps = [float(getattr(m, "eps", 1e-5)) for m in (attention.ln_msa, attention.ln_pair, transition.ln_in)]
    out = _op(args, tr, *eps)[None]
    return out[:, :, :n] if out.shape[2] != n else out
