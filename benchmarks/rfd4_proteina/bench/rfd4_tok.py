"""The token side of RFD4-Proteina's trunk attention blocks on the engine's H100 kernels (``kernels/rfd4_token/cuda``).

``use_engine_token_block(blocks)`` gives every upstream ``MultiheadAttnAndTransition`` (sequential, both residuals, pair-bias attention with
q / k norm, rmsnorm_torch_fused) a forward that runs the whole block -- both AdaLNs, the node / q / k RMSNorms, the fused q|k|v|g projection,
the pair-bias attention core with its gate, the output projection, both adaptive output scales, the SwiGLU transition, both residuals and every
mask -- as one autograd Function (``ops.TokBlock``: 8 row / attention kernels + 4 cuBLAS GEMMs forward). Call after
``rfd4_engine.use_engine_attn_bias`` + ``use_trunk_shared_bias``: the block takes its precomputed bias [B, H, N, N] (fp32 in training, bf16 in eval) in place of the pair::

    s = block(s, bias, cond, mask)              # cond [B, N, C]: the block runs its own cond GEMMs
    s = block(s, bias, mods[i], mask)           # mods = cond_mods(blocks, cond): every block's cond-only factors in two GEMMs

Parameters and state-dict keys are the upstream ones (only ``forward`` is replaced). bf16-mixed only (bf16 activations; the residual stream
leaves the block in bf16, as upstream's does for a bf16 input).
"""

import types

import torch
import torch.nn.functional as F


def _ops():
    from foldjet_engine.kernels.rfd4_token.cuda import ops

    return ops


def _cond_params(blk):
    out = []
    for ada, sc in ((blk.mhba.adaln, blk.mhba.scale_output), (blk.transition.adaln, blk.transition.scale_output)):
        lin = sc.to_adaln_zero_gamma[0]
        out.append((ada.norm_cond.weight, ada.to_gamma[0].weight, ada.to_gamma[0].bias, ada.to_beta.weight, lin.weight, lin.bias))
    return out


def cond_mods(blocks, cond):
    """Every block's cond-only pre-activations from one cond (``ops.CondMods``: one row pass for the 2 L norm_conds, one batched GEMM for
    the AdaLN gamma | beta Linears, one GEMM for the output scales): a list of (ya, yb, ys) [B, N, 2D] bf16, one per block."""
    eps = blocks[0].mhba.adaln.norm_cond.eps
    return _ops().cond_mods([_cond_params(b) for b in blocks], cond, eps if eps is not None else 1e-5)


def _eps(norm):
    return norm.eps if norm.eps is not None else 1e-5


def _tok_forward(self, x, bias, cond, mask):
    mh, tr = self.mhba, self.transition
    pba = mh.mha
    ya, yb, ys = cond if isinstance(cond, (tuple, list)) else cond_mods([self], cond)[0]
    ops = _ops()
    why = ops.supported(x, bias, pba.heads, pba.dim_head)
    if why is not None:
        raise RuntimeError(f"rfd4_tok: the engine token block does not serve this call ({why})")
    eps = {_eps(n) for n in (mh.adaln.norm, pba.node_norm, pba.q_layer_norm, pba.k_layer_norm, tr.adaln.norm)}
    assert len(eps) == 1, eps
    out = ops.tok_block(x, bias, ya, yb, ys, mh.adaln.to_gamma[0].bias, tr.adaln.to_gamma[0].bias, mask.bool(), pba.node_norm.weight, pba.q_layer_norm.weight, pba.k_layer_norm.weight,
                        pba.to_qkv.weight, pba.to_qkv.bias, pba.to_g.weight, pba.to_g.bias, pba.to_out_node.weight, pba.to_out_node.bias,
                        tr.transition.swish_linear[0].weight, tr.transition.linear_out.weight, eps.pop())
    return out if x.dtype == torch.bfloat16 else out.to(x.dtype)


def use_engine_token_block(blocks) -> int:
    """Patch every block (see the module docstring); returns how many."""
    import rfd4_engine

    rfd4_engine.install_fused_optimizer_hook()   # fused optimizers: bump the versions the bf16 weight cache is keyed on
    n = 0
    for blk in blocks:
        assert type(blk).__name__ == "MultiheadAttnAndTransition", type(blk)
        assert not blk.parallel and blk.residual_mha and blk.residual_transition and blk.use_attn_pair_bias
        pba = blk.mhba.mha
        assert isinstance(pba.q_layer_norm, torch.nn.RMSNorm) and isinstance(blk.mhba.adaln.norm, torch.nn.RMSNorm), "rmsnorm_torch_fused only"
        assert pba.to_qkv.bias is not None and pba.to_out_node.bias is not None
        blk.forward = types.MethodType(_tok_forward, blk)
        n += 1
    return n
