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
#: The key-side backward kernel holds a head's query features and read-out gradients (68 floats a token) in shared memory.
MAX_LENGTH = 700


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
