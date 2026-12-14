"""A100 (sm_80) MSAPairWeightedAveraging at 8 heads x 8 outside ``pwa_sm80``'s fused builds, inference only: OpenDDE-v2 (d_msa 128,
d_pair 512) and Mol-1 (d_msa 192, d_pair 448). The structure of ``pwa_wide_sm80``'s inference path (every product a cuBLAS GEMM, the
engine's row LayerNorm between them) with the 8-channel heads' layout / gate kernels and a d_pair-templated pair-logit pass
(``pair_weighted_averaging/cuda/sm80/extra_ops.cu``)::

    pair   logits = bf16(LN(z)) Wb^T      pair_logits (one pass over the pair; d_pair 448 / 512)   [L L, 8]   (side stream)
           w = masked softmax over keys   softmax_keys (pwa_wide_sm80's extension)                [8, L, L] bf16
    msa    y = LN(m)                      glue ln_fwd                                             [S L, d_msa]
           vg = y [Wv; Wg]^T              cublasLt                                                [S L, 128] = [v | g]
           v_hm                           to_hm                                                   [8, L, S 8]
           o_hm = w v_hm                  batched GEMM (M = L, N = S 8, K = L)
           u = bf16(sigmoid(g)) o         gate_fwd                                                [S L, 64]
           out = m + u Wo^T               cublasLt with the residual as C

Contract (``refusal``): capability 8.0 (the RTX 5090 is not served by this path), bf16 msa [1, S, L, d_msa] and pair [1, L, L, d_pair],
an optional bool key mask [1, L], no grad and no live row dropout.
"""

from __future__ import annotations

import torch

from foldjet_engine.kernels._streams import record_stream as _record_stream

HEADS, D_HIDDEN, HC = 8, 8, 64
WIDTHS = ((128, 512), (192, 448))  # (d_msa, d_pair)


def supported(d_msa: int, d_pair: int, n_head: int, d_hidden: int) -> bool:
    return n_head == HEADS and d_hidden == D_HIDDEN and (d_msa, d_pair) in WIDTHS


def refusal(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    if torch.cuda.get_device_capability(msa.device) != (8, 0):
        return "the 8 x 8 extra widths (128 / 512, 192 / 448) are served on the A100 (capability 8.0) only"
    if torch.is_grad_enabled() or (module.training and module.drop_msa.p_drop > 0):
        return "the 8 x 8 extra widths (128 / 512, 192 / 448) are served in inference only (no grad, no live row dropout)"
    if module.ln_msa.weight is None or module.ln_pair.weight is None or module.to_bias.weight.shape != (HEADS, pair.shape[-1]):
        return "the kernels take the affine msa / pair LayerNorms and a bias-free [n_head, d_pair] logit projection"
    if msa.shape[0] != 1 or msa.shape[1] < 1:
        return f"batch {msa.shape[0]}: one sample (batch 1) with at least one MSA row"
    length = msa.shape[2]
    if tuple(pair.shape) != (1, length, length, pair.shape[-1]):
        return "pair must be [1, L, L, d_pair]"
    if mask is not None and (tuple(mask.shape) != (1, length) or mask.dtype != torch.bool):
        return "mask must be a bool [1, L] key mask"
    if 8 * msa.shape[1] * length >= 2**31 or length * length * 8 >= 2**31:
        return f"S {msa.shape[1]} x L {length}: the kernels' 32-bit row indices"
    return None


def _weights(module):
    from foldjet_engine.kernels import _capture

    bf, f32 = torch.bfloat16, torch.float32
    m = module
    params = (m.ln_msa.weight, m.ln_msa.bias, m.to_value.weight, m.to_gate.weight, m.ln_pair.weight, m.to_bias.weight, m.to_out.weight)
    lnm_w, lnm_b, wv, wg, lnz_w, wb, wo = params
    return _capture.param_forms(
        "pwa_extra_sm80",
        list(params),
        lambda: (
            lnm_w.detach().to(f32).contiguous(),
            lnm_b.detach().to(f32).contiguous(),
            torch.cat([wv.detach(), wg.detach()]).to(bf).contiguous(),
            lnz_w.detach().to(f32).contiguous(),
            torch.zeros(lnz_w.shape, dtype=f32, device=lnz_w.device),
            wb.detach().to(bf).contiguous(),
            wo.detach().to(bf).contiguous(),
        ),
        capture_reads_eager=True,
    )


def update_inference(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    from foldjet_engine.kernels.integrations import pwa_wide_sm80
    from foldjet_engine.kernels.pair_weighted_averaging.cuda import extra_sm80

    msa, pair = msa.contiguous(), pair.contiguous()
    with torch.cuda.device(msa.device), torch.autocast("cuda", enabled=False):
        g, e, x, lt = pwa_wide_sm80._glue(), pwa_wide_sm80._ext(), extra_sm80.ext(), pwa_wide_sm80._lt()
        lnm_w, lnm_b, wvg, lnz_w, lnz_b, wb, wo = _weights(module)
        _, S, L, d_msa = msa.shape
        d_pair = pair.shape[-1]
        zf = pair[0].reshape(L * L, d_pair)
        key = zf.new_empty((0,), dtype=torch.uint8) if mask is None else mask[0].contiguous().view(torch.uint8)
        main, side = torch.cuda.current_stream(), pwa_wide_sm80._side_stream(msa.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):  # the pair side beside the MSA side's LayerNorm and projection
            variant = PAIR_VARIANT_448 if d_pair == 448 else PAIR_VARIANT_512
            w = e.softmax_keys(x.pair_logits(zf, lnz_w, lnz_b, wb, float(module.ln_pair.eps), variant), key, L)
        _record_stream(w, main)
        mf = msa[0].reshape(S * L, d_msa)
        y, _, _ = g.ln_fwd(mf, lnm_w, lnm_b, float(module.ln_msa.eps), L, False)
        vg = lt.lt_mm(y, wvg, None, 0, False, None, None)  # [S L, 128] = [v | g]
        v_hm = torch.empty(HEADS, L, S * D_HIDDEN, device=msa.device, dtype=torch.bfloat16)
        x.to_hm(vg, v_hm, S, L)
        main.wait_stream(side)
        o_hm = torch.bmm(w, v_hm)
        u = torch.empty(S * L, HC, device=msa.device, dtype=torch.bfloat16)
        x.gate_fwd(o_hm, vg, HC, u, S, L)
        out = lt.lt_mm(u, wo, mf, 0, False, None, None)  # m + u Wo^T
    return out.view(1, S, L, d_msa)


#: pair_logits variant per d_pair (rows in flight per warp, CTAs per SM: 0 = (2, 2), 1 = (1, 3), 2 = (3, 2), 3 = (2, 1)); A100 sweep
#: (graph, N 256 / 512 / 1024): 448 -- 124 / 434 / 1651 us at 0, the fastest at N <= 512 (3: 144 / 447 / 1602); 512 -- 0 and 3 within 1 %
PAIR_VARIANT_448 = 0
PAIR_VARIANT_512 = 0
