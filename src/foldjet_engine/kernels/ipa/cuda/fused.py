"""The fused ``cuda`` path of invariant point attention: the whole module in one autograd Function (``ipa_tc.cu``).

Forward: ONE cuBLAS GEMM for the six projections, a prep kernel (frame transform into the global frame, packed features), the attention /
read-out kernel (pair bias, logits, softmax, the three aggregations, the return into the query's frame, the norms, written as the output
projection's input row), and the output projection's GEMM. Backward: the same in reverse (``ipa_tc.cu`` documents each kernel); the
gradients into every parameter, ``single``, ``pair`` and the frames come out of the one Function.
"""

from __future__ import annotations

import torch

from foldjet_engine.kernels.ipa.cuda import fused_ext

#: ``(n_head, d_pair)`` pairs the kernels are instantiated for, and the fixed per-head widths of AF2-Multimer.
SUPPORTED_SHAPES = ((12, 128), (4, 32))
D_HIDDEN, D_VALUE, N_POINT_QK, N_POINT_V = 16, 16, 4, 8
#: ``logits_k`` and ``dsoft_k`` hold 8 query rows of logits in shared memory: at L=2048, ``(8 * 40 + 8 * 2048) * 4 = 66.8 KB``,
#: fitting within both H100 (227 KB) and RTX A5000 / A6000 sm_86 (99 KB) dynamic shared memory limits and matching ``ipa_attention.cu``.
MAX_LENGTH = 2048


def supported(n_head: int, d_pair: int, d_hidden: int, d_value: int, n_point_qk: int, n_point_v: int, length: int) -> str | None:
    """``None`` when the fused kernels take this module's widths and this token count, else why not."""
    if (n_head, d_pair) not in SUPPORTED_SHAPES:
        return f"(n_head, d_pair) = ({n_head}, {d_pair}) is not one of {SUPPORTED_SHAPES}"
    if (d_hidden, d_value, n_point_qk, n_point_v) != (D_HIDDEN, D_VALUE, N_POINT_QK, N_POINT_V):
        return "the fused kernels are written for 16 scalar channels and 4 / 8 query-key / value points"
    if length > MAX_LENGTH:
        return f"the fused kernels take L <= {MAX_LENGTH}"
    return None


class _IPAFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, single, pair, mask, rot, trans, wqs, wks, wvs, wqp, bqp, wkp, bkp, wvp, bvp, wb, bb, wraw, wout, bout, n_head, sw, scale, pw, bqs=None, bks=None, bvs=None):
        ext = fused_ext()
        need = ctx.needs_input_grad
        wcat = torch.cat([wqs, wks, wvs, wqp, wkp, wvp], 0)
        proj = torch.matmul(single, wcat.t())
        if bqs is not None:  # the scalar projections' biases (``scalar_bias``): on the GEMM's output, ahead of the six-way split the kernels read
            n_scalar = bqs.shape[0] + bks.shape[0] + bvs.shape[0]
            proj[..., :n_scalar] += torch.cat([bqs, bks, bvs])
        feats, qf, kf, vf, attn, rpg = ext.forward(
            proj, bqp, bkp, bvp, pair, wb, bb, mask, wraw, rot, trans, n_head, sw, scale, pw, any(need)
        )
        out = torch.matmul(feats, wout.t())
        out += bout
        ctx.save_for_backward(single, pair, mask, rot, trans, wcat, proj, bqp, bkp, bvp, wb, wraw, wout, qf, kf, vf, attn, feats, rpg)
        ctx.consts = (n_head, sw, scale, pw)
        ctx.sizes = tuple(w.shape[0] for w in (wqs, wks, wvs, wqp, wkp, wvp))
        ctx.scalar_bias = bqs is not None
        return out

    @staticmethod
    def backward(ctx, dout):
        single, pair, mask, rot, trans, wcat, proj, bqp, bkp, bvp, wb, wraw, wout, qf, kf, vf, attn, feats, rpg = ctx.saved_tensors
        n_head, sw, scale, pw = ctx.consts
        need = ctx.needs_input_grad
        ext = fused_ext()
        dout = dout.contiguous()
        d_feats = torch.matmul(dout, wout)
        d_wout = torch.matmul(dout.reshape(-1, dout.shape[-1]).t(), feats.reshape(-1, feats.shape[-1]))
        d_bout = dout.sum((0, 1))
        dproj, d_rot, d_trans, d_wb, d_bb, d_wraw, d_pair = ext.backward(
            proj, bqp, bkp, bvp, pair, wb, wraw, rot, trans, qf, kf, vf, attn, feats, rpg, d_feats, n_head, sw, scale, pw, bool(need[1])
        )
        d_single = torch.matmul(dproj, wcat)
        d_wcat = torch.matmul(dproj.reshape(-1, dproj.shape[-1]).t(), single.reshape(-1, single.shape[-1]))
        n_scalar = sum(ctx.sizes[:3])
        d_bpts = dproj[..., n_scalar:].sum((0, 1))
        d_bscalar = torch.split(dproj[..., :n_scalar].sum((0, 1)), list(ctx.sizes[:3])) if ctx.scalar_bias else ()
        d_wqs, d_wks, d_wvs, d_wqp, d_wkp, d_wvp = torch.split(d_wcat, list(ctx.sizes), 0)
        d_bqp, d_bkp, d_bvp = torch.split(d_bpts, [ctx.sizes[3], ctx.sizes[4], ctx.sizes[5]], 0)
        return (d_single, d_pair if need[1] else None, None, d_rot, d_trans, d_wqs, d_wks, d_wvs, d_wqp, d_bqp, d_wkp, d_bkp, d_wvp, d_bvp,
                d_wb, d_bb, d_wraw, d_wout, d_bout, None, None, None, None, *d_bscalar)


def ipa_fused(single, pair, mask, rotations, translations, module) -> torch.Tensor:
    """The module's whole forward (``module`` is an :class:`InvariantPointAttention`) through :class:`_IPAFused`."""
    return _IPAFused.apply(
        single.contiguous(), pair.contiguous(), mask.contiguous(), rotations.contiguous(), translations.contiguous(),
        module.to_q_scalar.weight, module.to_k_scalar.weight, module.to_v_scalar.weight,
        module.to_q_point.weight, module.to_q_point.bias, module.to_k_point.weight, module.to_k_point.bias,
        module.to_v_point.weight, module.to_v_point.bias, module.to_bias.weight, module.to_bias.bias,
        module.trainable_point_weights, module.to_out.weight, module.to_out.bias,
        module.n_head, float(module.scalar_weight), float(module.logit_scale), float(module.point_weight),
        *((module.to_q_scalar.bias, module.to_k_scalar.bias, module.to_v_scalar.bias) if module.scalar_bias else ()),
    )


def linear_splitk(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, parts: int) -> torch.Tensor:
    """``x @ weight.T + bias`` for fp32 ``x`` ``[M, K]`` as ``parts`` batched GEMMs over K / parts, summed: cuBLAS' one-GEMM tiling of a long-K, 384-column product fills 84 of the
    H100's 132 SMs, the batch fills them (a long K only: ``K >= 1500``). The sum differs from the one GEMM's in the order of its terms."""
    m, k = x.shape
    n = weight.shape[0]
    if parts == 1 or k % parts:
        return torch.nn.functional.linear(x, weight, bias)
    out = torch.bmm(x.view(m, parts, k // parts).transpose(0, 1), weight.view(n, parts, k // parts).permute(1, 2, 0)).sum(0)
    out += bias
    return out


def _glue_cache(module) -> tuple:
    """The six projections' weights concatenated and the three scalar biases, rebuilt when a parameter changes (inference: the concatenation is a constant)."""
    params = (
        module.to_q_scalar.weight, module.to_k_scalar.weight, module.to_v_scalar.weight, module.to_q_point.weight, module.to_k_point.weight, module.to_v_point.weight,
        *((module.to_q_scalar.bias, module.to_k_scalar.bias, module.to_v_scalar.bias) if module.scalar_bias else ()),
    )
    key = tuple((p.data_ptr(), p._version) for p in params)  # noqa: SLF001
    cached = getattr(module, "_glue_cache_entry", None)
    if cached is None or cached[0] != key:
        wcat = torch.cat([p.detach() for p in params[:6]], 0)
        bcat = torch.cat([p.detach() for p in params[6:]]) if module.scalar_bias else None
        cached = (key, wcat, bcat)
        module._glue_cache_entry = cached  # noqa: SLF001
    return cached


def ipa_fused_inference(single, pair, mask, rotations, translations, module, out_parts: int = 1) -> torch.Tensor:
    """:func:`ipa_fused`'s forward without autograd, for a module whose parameters are constants (``module.inference_glue``): the concatenated projection weights and biases are built once,
    and the output projection runs as ``out_parts`` batched GEMMs over K (:func:`linear_splitk`). Same kernels, same results up to the order of the output projection's sums."""
    ext = fused_ext()
    _, wcat, bcat = _glue_cache(module)
    single, pair, rot, trans = single.contiguous(), pair.contiguous(), rotations.contiguous(), translations.contiguous()
    proj = torch.matmul(single, wcat.t())
    if bcat is not None:
        proj[..., : bcat.shape[0]] += bcat
    feats, _qf, _kf, _vf, _attn, _rpg = ext.forward(
        proj, module.to_q_point.bias, module.to_k_point.bias, module.to_v_point.bias, pair, module.to_bias.weight, module.to_bias.bias, mask.contiguous(), module.trainable_point_weights,
        rot, trans, module.n_head, float(module.scalar_weight), float(module.logit_scale), float(module.point_weight), False,
    )
    b, n = single.shape[:2]
    return linear_splitk(feats.reshape(b * n, -1), module.to_out.weight, module.to_out.bias, out_parts).view(b, n, -1)
