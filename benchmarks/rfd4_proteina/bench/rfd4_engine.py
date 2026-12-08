"""Engine TriMul inside an RFD4-Proteina model.

``use_engine_trimul(model, backend="cuda")`` swaps every upstream ``TriangleMultiplicationOutgoing`` / ``Incoming`` in each
``PairReprUpdate`` (``tri_mult_out`` / ``tri_mult_in``) for :class:`EngineTriMul`, which holds the engine's
``TriangleMultiplication(d_pair=c_z, d_hidden=c_hidden, p_drop=0)`` on the same weights, and gives that ``PairReprUpdate`` a forward that
calls the engine module's residual form directly::

    upstream   z = z + tri(z, pair_mask); z = z * pair_mask
    here       z = tri.engine(z, residue_mask); z = z * pair_mask          # the engine adds the residual in its epilogue

The math is the upstream forward's (``rfproteina/nn/modules/pair_update.py``), statement for statement; only the TriMul call changes.
Only bias-free upstream modules (``tri_mult_bias: false``, the release) map exactly; the engine's LayerNorm biases are frozen at zero.
State-dict keys stay the upstream ones (an upstream checkpoint loads after the swap; a saved state dict loads into the upstream model).
"""

import types

import torch
from torch import nn

NAME_MAP = {
    "linear_a_p.weight": "to_left.weight",
    "linear_a_g.weight": "to_left_gate.weight",
    "linear_b_p.weight": "to_right.weight",
    "linear_b_g.weight": "to_right_gate.weight",
    "linear_g.weight": "to_gate.weight",
    "linear_z.weight": "to_out.weight",
    "layer_norm_in.weight": "ln_pair.weight",
    "layer_norm_out.weight": "ln_out.weight",
}
_ZERO_BIASES = ("ln_pair.bias", "ln_out.bias")


class EngineTriMul(nn.Module):
    """The engine TriangleMultiplication under the upstream module's state-dict keys."""

    def __init__(self, upstream: nn.Module, backend: str = "cuda", master_weights: bool = True) -> None:
        super().__init__()
        from foldjet_engine.modules import TriangleMultiplication

        if any(getattr(m, "bias", None) is not None for m in upstream.modules() if m is not upstream):
            raise ValueError("only a bias-free upstream TriMul maps exactly (tri_mult_bias: false)")
        dev = upstream.linear_z.weight.device
        self.direction = upstream._direction
        self.c_z, self.c_hidden = upstream.c_z, upstream.c_hidden
        eng = TriangleMultiplication(self.c_z, d_hidden=self.c_hidden, outgoing=self.direction == "outgoing", p_drop=0.0).to(dev).float()
        src = upstream.state_dict()
        sd = {e: src[u].float() for u, e in NAME_MAP.items()}
        sd.update({b: torch.zeros(self.c_z if b == "ln_pair.bias" else self.c_hidden, device=dev) for b in _ZERO_BIASES})
        eng.load_state_dict(sd)
        for b in _ZERO_BIASES:
            eng.get_parameter(b).requires_grad_(False)
        # exact masked-row tile skipping (kernels/trimul_inproj/cuda/h100_b200style_mskip): valid because ln_out.bias is zero and frozen
        # (a masked pair row then has t = 0, LN_out(t) = 0, P = 0, y = x; dx = dy and no weight-gradient term there)
        eng.skip_masked_rows = True
        if master_weights:
            eng.set_master_weights()
        self.engine = eng.set_backend(backend)
        self._register_state_dict_hook(EngineTriMul._save_upstream_keys)
        self._register_load_state_dict_pre_hook(EngineTriMul._load_upstream_keys, with_module=True)

    @staticmethod
    def _save_upstream_keys(module, state_dict, prefix, local_metadata):
        for u, e in NAME_MAP.items():
            state_dict[prefix + u] = state_dict.pop(prefix + "engine." + e)
        for b in _ZERO_BIASES:
            state_dict.pop(prefix + "engine." + b, None)
        return state_dict

    @staticmethod
    def _load_upstream_keys(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for u, e in NAME_MAP.items():
            if prefix + u in state_dict:
                state_dict[prefix + "engine." + e] = state_dict.pop(prefix + u)
        for b in _ZERO_BIASES:
            state_dict.setdefault(prefix + "engine." + b, torch.zeros_like(module.engine.get_parameter(b)))

    def residual(self, z: torch.Tensor, residue_mask: torch.Tensor | None) -> torch.Tensor:
        """``z + update(z)`` (the engine module's own output)."""
        if torch.is_autocast_enabled("cuda") and z.dtype == torch.float32:
            z = z.to(torch.get_autocast_dtype("cuda"))   # the H100 kernels take bf16 activations next to the fp32 masters
        return self.engine(z, residue_mask)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """The upstream call form ``update(z, pair_mask)`` (no residual), for a caller that is not patched."""
        residue = None if mask is None else torch.diagonal(mask, dim1=-2, dim2=-1) > 0
        return self.residual(z, residue) - z


def _pair_write_fused(self, x, pair_rep, residue):
    """``tri_mult_out.residual(mask (pair_rep + pi_j pj_i))`` with the hadamard write inside the engine TriMul's K1
    (``kernels/trimul_inproj/cuda/h100_b200style_pairwrite``) when :func:`use_engine_pair_write` enabled it and the call qualifies; else
    None (the caller runs the plain statements). ``x`` is already masked."""
    if not (getattr(self, "_engine_pair_write", False) and self.use_tri_mult and self.pair_write == "hadamard"
            and isinstance(self.tri_mult_out, EngineTriMul)
            and (torch.is_grad_enabled() or getattr(self, "_engine_pair_write_eval", False))):
        # eval keeps the plain statements by default: K1 with the write (464 us in graph) costs what the write kernel (132 us) saved
        # (graph 2.379 -> 2.426 ms); training gains (9.861 -> 9.579 ms)
        return None
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_pairwrite as PW

    pp = self.linear_x(self.layer_norm_in(x))                     # (pi | pj), [B, N, 2 c_z]
    z = pair_rep
    if torch.is_autocast_enabled("cuda") and z.dtype == torch.float32:
        z = z.to(torch.get_autocast_dtype("cuda"))
    eng = self.tri_mult_out.engine
    if pp.dtype != z.dtype or not PW.serves(eng, z, pp, residue):
        return None
    return PW.trimul_pair_write(eng, z, pp, residue)


def use_engine_pair_write(model: nn.Module) -> int:
    """After :func:`use_engine_trimul`: every hadamard ``PairReprUpdate``'s single-to-pair write runs inside its outgoing engine TriMul
    (H100, pair 384 / hidden 256; other shapes keep the plain statements). Parameters and state-dict keys unchanged."""
    n = 0
    for module in list(model.modules()):
        if type(module).__name__ == "PairReprUpdate" and isinstance(getattr(module, "tri_mult_out", None), EngineTriMul):
            module._engine_pair_write = True
            module.forward = types.MethodType(_pair_update_forward, module)
            n += 1
    return n


def _pair_update_forward(self, x, pair_rep, mask):
    """``PairReprUpdate.forward`` with the engine TriMul's residual form (see the module docstring)."""
    pair_mask = mask[:, None, :] * mask[:, :, None]
    x = x * mask[..., None]
    residue = mask.bool()
    fused = _pair_write_fused(self, x, pair_rep, residue)
    if fused is not None:
        pair_rep = self.tri_mult_in.residual(fused, residue)
    else:
        pair_rep = self._write_single(x, pair_rep)
        pair_rep = self._apply_mask(pair_rep, pair_mask)
    if self.use_tri_mult and fused is None:
        if isinstance(self.tri_mult_out, EngineTriMul):
            # no mask pass after the engine TriMul: with a masked input (above) and no biases (EngineTriMul: bias-free, LN biases frozen
            # at zero) a padded row's a / b are masked to 0, so t = 0, LN_out(0) = 0, W_o 0 = 0 and y = x + 0 = 0 there -- the upstream
            # mask multiply is an exact no-op (one pair-sized read + write each, forward and backward)
            pair_rep = self.tri_mult_out.residual(pair_rep, residue)
            pair_rep = self.tri_mult_in.residual(pair_rep, residue)
        else:
            pair_rep = self._apply_mask(pair_rep + self.tri_mult_out(pair_rep, pair_mask), pair_mask)
            pair_rep = self._apply_mask(pair_rep + self.tri_mult_in(pair_rep, pair_mask), pair_mask)
    if getattr(self, "_engine_pair_transition", False) and pair_rep.dtype == torch.bfloat16 and pair_rep.is_cuda:
        # mask * (z + PairTransition(z)) on the engine's H100 PairTransition kernels (LN, bias + ReLU GEMM, bias + mask + residual GEMM)
        from foldjet_engine.kernels.rfd4_pair_transition.cuda.ops import pair_transition

        t = self.transition_out
        return pair_transition(pair_rep, pair_mask, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                               t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)
    if self.checkpoint_tri_mult:
        from torch.utils.checkpoint import checkpoint

        update = checkpoint(self.transition_out, pair_rep, pair_mask, use_reentrant=False)
    else:
        update = self.transition_out(pair_rep, pair_mask)
    return self._apply_mask(pair_rep + update, pair_mask)


def use_engine_pair_transition(model: nn.Module) -> int:
    """Run every ``PairReprUpdate``'s PairTransition (and its residual + mask) on the engine's H100 kernels; the TriMuls stay as they are
    (upstream, or the engine's after :func:`use_engine_trimul`). Parameters and state-dict keys are the upstream ones."""
    n = 0
    for module in list(model.modules()):
        if type(module).__name__ != "PairReprUpdate":
            continue
        module._engine_pair_transition = True
        module.forward = types.MethodType(_pair_update_forward, module)
        n += 1
    return n


def use_engine_trimul(model: nn.Module, backend: str = "cuda", master_weights: bool = True) -> int:
    """Swap every upstream TriMul pair inside ``model`` (see the module docstring); returns how many TriMul modules were swapped."""
    install_fused_optimizer_hook()
    n = 0
    for module in list(model.modules()):
        if type(module).__name__ != "PairReprUpdate" or not module.use_tri_mult:
            continue
        module.tri_mult_out = EngineTriMul(module.tri_mult_out, backend=backend, master_weights=master_weights)
        module.tri_mult_in = EngineTriMul(module.tri_mult_in, backend=backend, master_weights=master_weights)
        module.forward = types.MethodType(_pair_update_forward, module)
        n += 2
    return n


def _pba_forward(self, node_feats, pair_feats, mask):
    """``PairBiasAttention.forward`` with the pair bias (pair_norm, to_bias, both masked fills) on the engine's one-pass CUDA kernel
    (``kernels/rfd4_pair_bias/cuda/attn_ops.py``); the token path and SDPA are the upstream statements."""
    import torch.nn.functional as F
    from einops import rearrange
    from foldjet_engine.kernels.rfd4_pair_bias.cuda.attn_ops import attn_bias, supported

    bias_in = getattr(self, "_bias_input", False) and pair_feats is not None and pair_feats.dim() == 4 and pair_feats.shape[1] == self.heads
    if not bias_in and (pair_feats is None or self.to_bias is None or mask is None or not supported(pair_feats, self.heads)):
        return self._upstream_forward(node_feats, pair_feats, mask)
    target_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else node_feats.dtype
    node_feats = self.node_norm(node_feats)
    h = self.heads
    q, k, v = self.to_qkv(node_feats).chunk(3, dim=-1)
    q = self.q_layer_norm(q)
    k = self.k_layer_norm(k)
    g = self.to_g(node_feats)
    q, k, v, g = (rearrange(t, "b n (h d) -> b h n d", h=h) for t in (q, k, v, g))
    if bias_in:   # the trunk computed this block's bias already (shared_trunk_biases)
        attn_bias_t = pair_feats
    else:
        tok = torch.diagonal(mask, dim1=-2, dim2=-1) > 0          # pair_mask = m_i m_j: its diagonal is the token mask
        attn_bias_t = attn_bias(pair_feats, tok, self.pair_norm.weight, self.to_bias.weight, _eps(self, pair_feats), self.training)
    attn_dtype = torch.float32 if attn_bias_t.dtype == torch.float32 else target_dtype   # training: fp32 logits and softmax
    with torch.autocast("cuda", enabled=False):
        o = F.scaled_dot_product_attention(q.contiguous().to(attn_dtype), k.contiguous().to(attn_dtype), v.contiguous().to(attn_dtype),
                                           attn_mask=attn_bias_t.to(attn_dtype)).to(target_dtype)
    o_gated = torch.sigmoid(g) * o
    out = rearrange(o_gated, "b h n d -> b n (h d)", h=h)
    return self.to_out_node(out)


def use_engine_attn_bias(model: nn.Module) -> int:
    """Every upstream ``PairBiasAttention`` (SDPA path) computes its pair bias on the engine kernel; parameters / keys unchanged."""
    install_fused_optimizer_hook()
    n = 0
    for module in list(model.modules()):
        if type(module).__name__ != "PairBiasAttention" or getattr(module, "to_bias", None) is None:
            continue
        if not hasattr(module, "_upstream_forward"):
            module._upstream_forward = module.forward
        module.forward = types.MethodType(_pba_forward, module)
        n += 1
    return n


def _eps(pba, z):
    return pba.pair_norm.eps if pba.pair_norm.eps is not None else torch.finfo(z.dtype).eps


def _pba_of(block):
    """The PairBiasAttention inside an upstream MultiheadAttnAndTransition."""
    return block.mhba.mha


def use_trunk_shared_bias(blocks) -> None:
    """The attention blocks take their pair bias precomputed (``shared_biases``) in place of the pair: call with the trunk's
    MultiheadAttnAndTransition list after :func:`use_engine_attn_bias`."""
    for blk in blocks:
        _pba_of(blk)._bias_input = True


def shared_biases(z, seq_mask, blocks):
    """Biases of the attention blocks ``blocks`` (1 or 2, all reading this z) in one pass over z, and z to use downstream (its gradient
    from the later consumers is added inside the bias backward kernel)."""
    from foldjet_engine.kernels.rfd4_pair_bias.cuda.attn_ops import shared_bias

    pbas = [_pba_of(b) for b in blocks]
    *biases, z = shared_bias(z, seq_mask.bool(), _eps(pbas[0], z), [(p.pair_norm.weight, p.to_bias.weight) for p in pbas],
                             pbas[0].training)
    return biases, z


def trunk_groups(nlayers: int, every: int = 2):
    """The attention blocks that read the same pair: a pair update follows block i when i % every == 0 and i < nlayers - 1."""
    groups, cur = [], []
    for i in range(nlayers):
        cur.append(i)
        if i < nlayers - 1 and i % every == 0:
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    return groups


# ---------------------------------------------------------------------------------------------------- cond modulations of all blocks
def _block_forward_mods(self, x, pair, mods, mask):
    """``MultiheadAttnAndTransition.forward`` (sequential, both residuals) with the cond-only factors precomputed by :func:`cond_mods`:
    mods = (gamma_1, beta_1, scale_1, gamma_2, beta_2, scale_2), each [B, N, D] (gammas / scales after their sigmoid). The statements are
    upstream's (AdaptiveLayerNorm: normed * gamma + beta, masked; AdaptiveOutputScale: x * gamma * mask)."""
    g1, b1, s1, g2, b2, s2 = mods
    m = mask[..., None]
    x = x * m
    mh = self.mhba
    pair_mask = mask[:, :, None] * mask[:, None, :]
    xa = (mh.adaln.norm(x) * g1 + b1) * m
    xa = mh.mha(node_feats=xa, pair_feats=pair, mask=pair_mask)
    xa = (xa * s1 * m) * m
    x = (xa + x) * m
    tr = self.transition
    xt = (tr.adaln.norm(x) * g2 + b2) * m
    xt = tr.transition(xt, mask)
    xt = (xt * s2 * m) * m
    x = (xt + x) * m
    return x * m


def use_block_mods(blocks) -> None:
    """The attention blocks take ``mods`` (from :func:`cond_mods`) in place of cond: ``block(x, pair_or_bias, mods, mask)``."""
    for blk in blocks:
        assert not blk.parallel and blk.residual_mha and blk.residual_transition
        blk.forward = types.MethodType(_block_forward_mods, blk)


def _mods_weights(blocks):
    """Folded weights: Wn [L 4 D, C] / bn (the four norm_cond-fed Linears per block, norm weight folded in: W diag(w)), Ws [L 2 D, C] / bs."""
    wn, bn, ws, bs = [], [], [], []
    for blk in blocks:
        for ada, sc in ((blk.mhba.adaln, blk.mhba.scale_output), (blk.transition.adaln, blk.transition.scale_output)):
            w = ada.norm_cond.weight
            lg, lb = ada.to_gamma[0], ada.to_beta
            wn += [lg.weight * w[None], lb.weight * w[None]]
            bn += [lg.bias, torch.zeros_like(lg.bias)]
            lin = sc.to_adaln_zero_gamma[0]
            ws.append(lin.weight); bs.append(lin.bias)
    return torch.cat(wn), torch.cat(bn), torch.cat(ws), torch.cat(bs)


_COND_MODS_C = {}


def cond_mods(blocks, cond):
    """:func:`cond_mods_eager` under one torch.compile per block list (weights fold + both GEMMs + the sigmoids fused)."""
    key = tuple(id(b) for b in blocks)
    fn = _COND_MODS_C.get(key)
    if fn is None:
        fn = _COND_MODS_C[key] = torch.compile(lambda c: cond_mods_eager(blocks, c), dynamic=False)
    return fn(cond)


def cond_mods_eager(blocks, cond):
    """Per block (gamma_1, beta_1, scale_1, gamma_2, beta_2, scale_2) of every attention block from one cond: two GEMMs over all blocks
    (cond's RMSNorm statistics are shared: each norm_cond differs only by its weight, folded into the Linear)."""
    import torch.nn.functional as F

    eps = blocks[0].mhba.adaln.norm_cond.eps
    Wn, bn, Ws, bs = _mods_weights(blocks)
    ch = F.rms_norm(cond, (cond.shape[-1],), None, eps).to(cond.dtype)
    yn = F.linear(ch, Wn, bn)                              # [B, N, L 4 D]
    ys = torch.sigmoid(F.linear(cond, Ws, bs))             # [B, N, L 2 D]
    D = blocks[0].mhba.adaln.to_beta.weight.shape[0]
    yn = yn.unflatten(-1, (len(blocks), 2, 2, D))          # [.., block, adaln k, (gamma, beta), D]
    ys = ys.unflatten(-1, (len(blocks), 2, D))
    out = []
    for i in range(len(blocks)):
        g1, b1 = torch.sigmoid(yn[..., i, 0, 0, :]), yn[..., i, 0, 1, :]
        g2, b2 = torch.sigmoid(yn[..., i, 1, 0, :]), yn[..., i, 1, 1, :]
        out.append((g1, b1, ys[..., i, 0, :], g2, b2, ys[..., i, 1, :]))
    return out


# ------------------------------------------------------------------------------- fused optimizers and the weight caches
_FUSED_HOOK = None


def install_fused_optimizer_hook() -> None:
    """The RFD4 engine paths cache bf16 weight copies keyed on each parameter's ``_version`` (rfd4_tok, rfd4_ae, the engine's own packs).
    torch's fused optimizers (``fused=True``) write the weights without a version bump, so the next forward would read the OLD weights
    (measured: a token block 5 % off after one fused AdamW step). The engine's contract is ``weights_changed(optimizer)`` after such a
    step; this installs it once, globally: after every optimizer step whose param groups say ``fused``, the versions are bumped (a host
    counter, no kernel). Non-fused optimizers (the release's Adam / GroupedMuon) bump the versions themselves and are left alone."""
    global _FUSED_HOOK
    if _FUSED_HOOK is not None:
        return
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from foldjet_engine.kernels._capture import weights_changed

    def _after_step(optimizer, args, kwargs):
        if any(group.get("fused") for group in optimizer.param_groups):
            weights_changed(optimizer)

    _FUSED_HOOK = register_optimizer_step_post_hook(_after_step)
