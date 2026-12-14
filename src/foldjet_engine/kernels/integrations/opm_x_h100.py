"""H100 (sm_90a) OuterProductMean at the widths the sm_90a kernels (``opm_train``) have no build for: d_msa 192 / d_pair 448 (Mol-1, any
pairing with the shipped widths), forward and backward.

The A100 extra-widths kernels (``outer_product_mean/cuda/sm80/ops_x.cu``, mma.sync) built for sm_90a (``sm80.ext_x_sm90``): prologue
(LayerNorm + both projections + mask -> A, B [S, 32 L], s-major) -> O = A^T B (cuBLAS) -> mask counts n = mask^T mask (a bf16 GEMM with fp32
accumulation: exact) -> epilogue (O / n, the 1024 -> d_pair projection, bias, pair residual). The same statements and roundings as the A100
path (``integrations/opm_sm80.inference``), so the same accuracy. Projection biases, both normalisation orders and ``count_offset`` are taken;
no groups, no interchain mask, batch 1.
"""

from __future__ import annotations

import torch

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._nvcc import build_failed


def _sm80():
    from foldjet_engine.kernels.outer_product_mean.cuda import sm80

    return sm80


@torch.compiler.assume_constant_result
def _loads() -> bool:
    try:
        _sm80().ext_x_sm90()
    except Exception as exc:  # a build / load failure is an error, never a fallback
        build_failed("sm_90a OuterProductMean extra widths", exc)
        return False
    return True


def refusal(module, msa: torch.Tensor, mask: torch.Tensor | None, token_asym_id: torch.Tensor | None, residual: torch.Tensor | None) -> str | None:
    """Why this path cannot run the call (or ``None``)."""
    if not msa.is_cuda or torch.cuda.get_device_capability(msa.device) != (9, 0):
        return "the H100 extra-widths path is sm_90a"
    if getattr(module, "groups", 1) > 1:
        return "grouped OPM: no extra-widths build"
    if module.mask_interchain and token_asym_id is not None:
        return "the interchain mask: no extra-widths build"
    ch, d_msa = module.to_left.weight.shape
    cz = module.to_out.weight.shape[0]
    sm = _sm80()
    if not sm.extra(d_msa, ch, cz) or module.ln_msa.weight is None or module.ln_msa.bias is None or module.to_out.weight.shape[1] != ch * ch:
        return f"d_msa {d_msa}, d_hidden {ch}, d_pair {cz}: not an extra width (d_hidden 32, d_msa {sm.X_MSA} or d_pair {sm.X_PAIR})"
    if msa.dtype != torch.bfloat16 or msa.ndim != 4 or msa.shape[3] != d_msa or msa.shape[0] != 1 or msa.shape[1] < 1:
        return "msa must be a bfloat16 [1, S, L, d_msa]"
    length = msa.shape[2]
    if residual is not None and (residual.dtype != torch.bfloat16 or tuple(residual.shape) != (1, length, length, cz)):
        return "the pair residual must be a bfloat16 [1, L, L, d_pair]"
    if mask is not None and (tuple(mask.shape) != tuple(msa.shape[:3]) or mask.dtype != torch.bool):
        return "mask must be a bool [1, S, L] mask"
    if not _loads():
        return "the sm_90a extra-widths extension failed to build"
    return None


def _fake(msa, mask, residual, leaves, eps, norm_first, dmin=1.0, doff=0.0):
    length = msa.shape[2]
    return msa.new_empty((1, length, length, leaves[4].shape[0]))


@opaque(fake=_fake, name="opm_x_h100_inference")
def inference(
    msa: torch.Tensor,
    mask: torch.Tensor | None,
    residual: torch.Tensor | None,
    leaves: list[torch.Tensor],
    eps: float,
    norm_first: bool,
    dmin: float = 1.0,
    doff: float = 0.0,
) -> torch.Tensor:
    """residual + OuterProductMean(msa) (no autograd)."""
    from foldjet_engine.kernels.integrations import opm_sm80

    sm = _sm80()
    lnw, lnb, wl, wr, wo, bo, *pb = opm_sm80._kernel_leaves(leaves)
    with torch.cuda.device(msa.device):
        m = msa[0]
        mk = None if mask is None else mask[0].contiguous().view(torch.uint8)
        a, b, _ = sm.prologue(m, mk, lnw, lnb, wl, wr, eps, False, None, *pb)
        o = torch.mm(a.t(), b)
        del a, b
        if mk is None:
            norm, nconst = None, float(m.shape[0])
        else:
            mf = mask[0].to(torch.bfloat16)
            norm, nconst = torch.mm(mf.t(), mf, out_dtype=torch.float32), 1.0
        out = sm.epilogue(o, norm, nconst, wo, bo, None if residual is None else residual[0].contiguous(), norm_first, dmin=dmin, doff=doff)
    return out.unsqueeze(0)


def update_inference(module, msa: torch.Tensor, mask: torch.Tensor | None, residual: torch.Tensor | None) -> torch.Tensor:
    from foldjet_engine.kernels.integrations import opm_sm80

    return inference(
        msa.contiguous(), mask, residual, opm_sm80._leaves(module), float(module.ln_msa.eps), bool(module.normalize_before_proj),
        *opm_sm80._divisor(module),
    )


def update_train(module, msa: torch.Tensor, mask: torch.Tensor | None, residual: torch.Tensor | None) -> torch.Tensor:
    """Training: ``integrations/opm_sm80``'s autograd composition (prologue with the LayerNorm statistics, cuBLAS products, epilogue; dgrad,
    dWo, prologue backward) on the sm_90a build of ops_x.cu."""
    from foldjet_engine.kernels.integrations import opm_sm80

    return opm_sm80.update_train(module, msa, mask, residual)
