"""RFD4-Proteina's frozen AE encoder trunk on the engine's H100 kernels (``kernels/rfd4_ae/cuda``), eval / no-grad only.

``ae = use_engine_ae(blocks)`` takes the encoder's upstream ``MultiheadAttnAndTransition`` list (norm type ``layer_norm``, no pair bias,
q / k LayerNorm, sequential, both residuals) and returns a callable running all of them::

    seqs = ae(seqs, c, attn_mask)          # == for blk in blocks: seqs = blk(seqs, None, c, attn_mask)   (bf16 out)

Every block's cond-only factors come from one LayerNorm pass + two GEMMs for the whole list; each block is 7 row / attention kernels +
4 cuBLAS GEMMs. The weights are cast to bf16 once and kept (the AE is frozen; a changed parameter is picked up by its version counter).
``connect(encoder)`` does that wiring on a built upstream ``EncoderTransformer``. In ``EncoderTransformer.forward`` (no pair track) the trunk loop ``for i in range(self.nlayers): seqs = self.transformer_layers[i](seqs,
pair_rep, c, attn_mask)`` becomes ``seqs = self._engine_ae(seqs, c, attn_mask)`` with ``self._engine_ae = use_engine_ae(self.transformer_layers)``
built once after the weights are loaded.
"""


import torch


def _ops():
    from foldjet_engine.kernels.rfd4_ae.cuda import ops

    return ops


def _block_params(blk):
    mh, tr = blk.mhba, blk.transition
    pba = mh.mha
    p = {}
    for pre, ada, sc in (("a", mh.adaln, mh.scale_output), ("t", tr.adaln, tr.scale_output)):
        lin = sc.to_adaln_zero_gamma[0]
        p.update({f"{pre}_nc_w": ada.norm_cond.weight, f"{pre}_nc_b": ada.norm_cond.bias, f"{pre}_g_w": ada.to_gamma[0].weight,
                  f"{pre}_g_b": ada.to_gamma[0].bias, f"{pre}_b_w": ada.to_beta.weight, f"{pre}_s_w": lin.weight, f"{pre}_s_b": lin.bias})
    p.update(nn_w=pba.node_norm.weight, nn_b=pba.node_norm.bias, q_w=pba.q_layer_norm.weight, q_b=pba.q_layer_norm.bias,
             k_w=pba.k_layer_norm.weight, k_b=pba.k_layer_norm.bias, qkv_w=pba.to_qkv.weight, qkv_b=pba.to_qkv.bias,
             g_w=pba.to_g.weight, g_b=pba.to_g.bias, o_w=pba.to_out_node.weight, o_b=pba.to_out_node.bias,
             in_w=tr.transition.swish_linear[0].weight, out_w=tr.transition.linear_out.weight)
    return p


def _check(blk):
    LN = torch.nn.LayerNorm
    assert type(blk).__name__ == "MultiheadAttnAndTransition", type(blk)
    assert not blk.parallel and blk.residual_mha and blk.residual_transition and not blk.use_attn_pair_bias
    mh, tr = blk.mhba, blk.transition
    pba = mh.mha
    assert type(pba).__name__ == "PairBiasAttention" and pba.to_bias is None
    for n in (mh.adaln.norm, tr.adaln.norm):
        assert isinstance(n, LN) and not n.elementwise_affine, "layer_norm AdaLN norm (no affine) only"
    for n in (mh.adaln.norm_cond, tr.adaln.norm_cond, pba.node_norm, pba.q_layer_norm, pba.k_layer_norm):
        assert isinstance(n, LN) and n.weight is not None and n.bias is not None, "layer_norm with weight + bias only (use_qkln)"
    eps = {n.eps for n in (mh.adaln.norm, tr.adaln.norm, mh.adaln.norm_cond, tr.adaln.norm_cond, pba.node_norm, pba.q_layer_norm,
                           pba.k_layer_norm)}
    assert len(eps) == 1, eps
    assert pba.heads * pba.dim_head == 768 and pba.dim_head == 64
    assert pba.to_qkv.bias is not None and pba.to_out_node.bias is not None and tr.transition.use_layer_norm is False
    return eps.pop()


class EngineAE:
    def __init__(self, blocks):
        eps = {_check(b) for b in blocks}
        assert len(eps) == 1, eps
        self.blocks = list(blocks)
        self.enc = _ops().AEEncoder([_block_params(b) for b in blocks], eps.pop())

    def __call__(self, x, cond, mask):
        why = _ops().supported(x, cond, 12, 64)
        if why is not None:
            raise RuntimeError(f"rfd4_ae: the engine AE path does not serve this call ({why})")
        if torch.is_grad_enabled() and (x.requires_grad or cond.requires_grad):
            raise RuntimeError("rfd4_ae: eval / no-grad only (the AE encoder is frozen)")
        out = self.enc(x, cond, mask)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)


def use_engine_ae(blocks) -> EngineAE:
    return EngineAE(blocks)


def connect(encoder: torch.nn.Module) -> bool:
    """Run an upstream ``EncoderTransformer``'s block loop on :class:`EngineAE`; False if its blocks are not served.

    The first block's ``forward`` runs the whole list and the encoder's loop is cut to that one block, so no module or parameter
    moves. A call the kernels do not serve (not an H100, a length that is no multiple of 64, grad through the frozen encoder)
    runs the upstream blocks."""
    blocks = list(encoder.transformer_layers)
    if getattr(encoder, "pair_rep_factory", None) is not None or getattr(encoder, "update_pair_repr", False):
        return False
    try:
        engine = use_engine_ae(blocks)
    except (AssertionError, AttributeError):
        return False
    upstream = [block.forward for block in blocks]

    def run(seqs, pair_rep, cond, mask):
        grad = torch.is_grad_enabled() and (seqs.requires_grad or cond.requires_grad)
        if pair_rep is None and not grad and _ops().supported(seqs, cond, 12, 64) is None:
            return engine(seqs, cond, mask)
        for forward in upstream:
            seqs = forward(seqs, pair_rep, cond, mask)
        return seqs

    blocks[0].forward = run
    encoder.nlayers = 1
    return True



def _trunk_parameters(blocks) -> list[dict]:
    return [_block_params(b) for b in blocks]


def connect_trainable(module: torch.nn.Module) -> bool:
    """Run an upstream AE ``EncoderTransformer`` / ``DecoderTransformer``'s block loop on the engine, forward and backward.

    ``module.transformer_layers`` is the same ``MultiheadAttnAndTransition`` list in both (no pair track). The first block's
    ``forward`` runs the whole list and the loop is cut to that one block; no module or parameter moves, and the gradients land in
    upstream's own parameters. A call with gradients runs :func:`~foldjet_engine.kernels.rfd4_ae.cuda.train_ops.ae_trunk`, one without
    runs :class:`EngineAE`, and one the kernels do not serve (not an H100, a length that is no multiple of 64) the upstream blocks.
    False if the blocks are not served at all."""
    from foldjet_engine.kernels.rfd4_ae.cuda import train_ops

    blocks = list(module.transformer_layers)
    if getattr(module, "pair_rep_factory", None) is not None or getattr(module, "update_pair_repr", False):
        return False
    try:
        engine = use_engine_ae(blocks)
    except (AssertionError, AttributeError):
        return False
    eps = _check(blocks[0])
    parameters = _trunk_parameters(blocks)
    flat = [p for block in parameters for p in block.values()]
    upstream = [block.forward for block in blocks]

    def run(seqs, pair_rep, cond, mask):
        if pair_rep is None and train_ops.supported(seqs, cond, 12, 64) is None:
            if torch.is_grad_enabled() and (seqs.requires_grad or cond.requires_grad or any(p.requires_grad for p in flat)):
                out = train_ops.ae_trunk(parameters, seqs, cond, mask, eps)
                return out if seqs.dtype == torch.bfloat16 else out.to(seqs.dtype)
            if not torch.is_grad_enabled():
                return engine(seqs, cond, mask)
        for forward in upstream:
            seqs = forward(seqs, pair_rep, cond, mask)
        return seqs

    blocks[0].forward = run
    module.nlayers = 1
    return True
