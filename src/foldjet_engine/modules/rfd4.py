# SPDX-License-Identifier: BSD-3-Clause AND MIT AND Apache-2.0
# Modified from RFD4-Proteina (commit 6805869; BSD-3-Clause, Copyright (c) 2026, Institute for Protein Design, University of
# Washington): the trunk restates its PairBiasAttention (MIT, Copyright (c) 2022 MattMcPartlon) and its OpenFold PairTransition /
# triangle-multiplication parameter layout (Apache-2.0, Copyright 2021 AlQuraishi Laboratory, Copyright 2021 DeepMind Technologies
# Limited). Changed: rewritten as BackendModules with kernel backends; see licenses/THIRD_PARTY_NOTICES.md.
"""RFD4-Proteina's flow-model trunk (RosettaCommons/RFD4-Proteina, 6805869; BSD-3-Clause): pair-biased token blocks with a pair update
after every even block but the last.

Parameter names are the upstream ``LocalLatentsTransformer``'s (``transformer_layers.*`` / ``pair_update_layers.*``), so a released
checkpoint loads through :func:`load_rfd4_trunk_state_dict` with nothing converted. Features, conditioning, recycling and output heads
stay with the caller. Release recipe only: RMSNorm, q / k norm, hadamard single-to-pair write, bias-free triangle multiplication.

Backends (``"pytorch"`` is the reference: upstream's statements; kernel backends take CUDA bf16 autocast with fp32 parameters, and cast
``s`` / ``z`` to bf16 on entry):

* ``"triton"`` (tuned for the RTX 5090): the pair bias (one pass over ``z``) with the pair-biased attention core, PairTransition and
  TriangleMultiplication. The rest of the token path is the reference's. ``trimul_backend="cuda"`` runs the triangle multiplications on
  their CUDA kernels instead (faster on that card; N a multiple of 16).
* ``"cuda"`` (H100 only): every piece on hand-written kernels. The two blocks between pair updates share one pass over ``z``, all blocks'
  conditioning Linears run together, and in training the single-to-pair write runs inside the outgoing TriangleMultiplication. N a
  multiple of 64 without autograd and of 128 with it, at most 512.

Attention logits (pair bias) are fp32 whenever the module is in training mode, bf16 under autocast in eval, as upstream.

With a fused optimizer call ``foldjet_engine.capture.weights_changed(optimizer)`` after each step; before capturing a no-grad pass of a
``cuda`` backend in a CUDA graph, after an eager warm-up, call ``foldjet_engine.capture.clear_weight_caches()``. Either omission leaves the
kernels reading old weights.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from foldjet_engine.modules.primitives import BackendModule
from foldjet_engine.modules.triangle import BidirectionalTriangleMultiplication, TriangleMultiplication

_NEG_INF = -1e4  # upstream's additive mask value


@dataclass(frozen=True)
class RFD4TrunkConfig:
    """The release recipe (``configs/releases/flow/2026_10_19_hero_pretrain.yaml``)."""

    token_dim: int = 768
    pair_dim: int = 384
    tri_hidden: int = 256
    heads: int = 12
    cond_dim: int = 256
    layers: int = 14
    pair_every: int = 2
    eps: float = 1e-5
    #: an architecture variant, not the release: one bidirectional TriMul (outgoing and incoming on split hidden channels,
    #: ``tri_hidden`` each) in place of the outgoing-then-incoming pair; its upstream keys are ``tri_mult.*``
    bidir_trimul: bool = False

    def __post_init__(self) -> None:
        if self.token_dim % self.heads:
            raise ValueError("token_dim must be a multiple of heads")


def _autocast_bf16() -> bool:
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


def _kernel_unsupported(s: torch.Tensor) -> str | None:
    if not s.is_cuda:
        return "CUDA only"
    if not _autocast_bf16():
        return "the kernels run under bf16 autocast (fp32 parameters)"
    return None


def _is_h100(x: torch.Tensor) -> bool:
    return x.is_cuda and torch.cuda.get_device_capability(x.device) == (9, 0)


def _is_sm86(x: torch.Tensor) -> bool:
    return x.is_cuda and torch.cuda.get_device_capability(x.device) == (8, 6)


def _mask_bias(bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pair_mask = (mask[:, :, None] & mask[:, None, :])[:, None]
    bias = bias.masked_fill(~pair_mask, _NEG_INF)
    return bias.masked_fill(~pair_mask.any(-1, keepdim=True), 0.0).contiguous()


class _RMSNorm(nn.RMSNorm):
    """RMSNorm returning the input's dtype (upstream ``CompiledRMSNorm``)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps).to(x.dtype)


class _AdaLN(nn.Module):
    def __init__(self, dim: int, cond_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = _RMSNorm(dim, eps=eps, elementwise_affine=False)
        self.norm_cond = _RMSNorm(cond_dim, eps=eps)
        self.to_gamma = nn.Sequential(nn.Linear(cond_dim, dim), nn.Sigmoid())
        self.to_beta = nn.Linear(cond_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        cond = self.norm_cond(cond)
        return (self.norm(x) * self.to_gamma(cond) + self.to_beta(cond)) * mask[..., None]


class _OutputScale(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        linear = nn.Linear(cond_dim, dim)
        nn.init.zeros_(linear.weight)
        nn.init.constant_(linear.bias, -2.0)
        self.to_adaln_zero_gamma = nn.Sequential(linear, nn.Sigmoid())

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return x * self.to_adaln_zero_gamma(cond) * mask[..., None]


class _PairBiasAttention(nn.Module):
    def __init__(self, config: RFD4TrunkConfig) -> None:
        super().__init__()
        dim, eps = config.token_dim, config.eps
        self.heads, self.dim_head = config.heads, dim // config.heads
        self.node_norm = _RMSNorm(dim, eps=eps)
        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_g = nn.Linear(dim, dim)
        self.q_layer_norm = _RMSNorm(dim, eps=eps)
        self.k_layer_norm = _RMSNorm(dim, eps=eps)
        self.to_out_node = nn.Linear(dim, dim)
        self.to_bias = nn.Linear(config.pair_dim, config.heads, bias=False)
        self.pair_norm = _RMSNorm(config.pair_dim, eps=eps)

    def qkvg(self, x: torch.Tensor):
        x = self.node_norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        return self.q_layer_norm(q), self.k_layer_norm(k), v, self.to_g(x)

    def reference(self, x: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        q, k, v, g = (t.unflatten(-1, (self.heads, self.dim_head)).transpose(1, 2) for t in self.qkvg(x))
        if self.training:  # fp32 logits and softmax
            attn_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32  # (an fp64 run stays fp64)
            with torch.autocast(x.device.type, enabled=False):
                normed = F.rms_norm(z.to(attn_dtype), (z.shape[-1],), self.pair_norm.weight.to(attn_dtype), self.pair_norm.eps)
                bias = F.linear(normed, self.to_bias.weight.to(attn_dtype))
        else:
            attn_dtype = dtype
            bias = self.to_bias(self.pair_norm(z))
        pair_mask = (mask[:, :, None] & mask[:, None, :])[:, None]
        bias = bias.permute(0, 3, 1, 2).to(attn_dtype).masked_fill(~pair_mask, _NEG_INF)
        bias = bias.masked_fill(~pair_mask.any(-1, keepdim=True), 0.0)  # no crash on a fully masked row
        with torch.autocast(x.device.type, enabled=False):
            o = F.scaled_dot_product_attention(*(t.contiguous().to(attn_dtype) for t in (q, k, v)), attn_mask=bias.contiguous())
        o = torch.sigmoid(g) * o.to(dtype)
        return self.to_out_node(o.transpose(1, 2).flatten(-2))


class _ConditionedAttention(nn.Module):
    def __init__(self, config: RFD4TrunkConfig) -> None:
        super().__init__()
        self.adaln = _AdaLN(config.token_dim, config.cond_dim, config.eps)
        self.mha = _PairBiasAttention(config)
        self.scale_output = _OutputScale(config.token_dim, config.cond_dim)


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x


class _SwiGLUTransition(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.swish_linear = nn.Sequential(nn.Linear(dim, 8 * dim, bias=False), _SwiGLU())
        self.linear_out = nn.Linear(4 * dim, dim, bias=False)


class _ConditionedTransition(nn.Module):
    def __init__(self, config: RFD4TrunkConfig) -> None:
        super().__init__()
        self.adaln = _AdaLN(config.token_dim, config.cond_dim, config.eps)
        self.transition = _SwiGLUTransition(config.token_dim)
        self.scale_output = _OutputScale(config.token_dim, config.cond_dim)


class RFD4AttentionBlock(BackendModule):
    """``forward(s [B, N, D], z [B, N, N, P], cond [B, N, C], mask [B, N] bool) -> s``."""

    # history: docs/version_history/modules.rfd4.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    # cuda:h100_sm90 2: the sigmoid / SiLU of the row and epilogue passes as ex2 + rcp (__fdividef)
    # cuda:h100_sm90 3: without autograd the bf16 weights of the token block and of its conditioning are cached forms (a captured replay re-runs no cast)
    backend_versions: ClassVar[dict[str, int]] = {"triton": 1, "cuda:h100_sm90": 3}
    backends = ("pytorch", "triton", "cuda")

    def __init__(self, config: RFD4TrunkConfig | None = None, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.config = config or RFD4TrunkConfig()
        self.mhba = _ConditionedAttention(self.config)
        self.transition = _ConditionedTransition(self.config)
        self.set_backend(backend)

    def _compose(self, s, cond, mask, attention, mods=None) -> torch.Tensor:
        """Upstream ``MultiheadAttnAndTransition.forward``; ``attention(x)`` is the pair-biased attention. ``mods``: this block's six
        conditioning pre-activations where the trunk has computed them for all blocks at once (``RFD4Trunk._cond_all``)."""
        m = mask[..., None]
        s = s * m
        mh, tr = self.mhba, self.transition

        def adaln(x, part, k):
            if mods is None:
                return part.adaln(x, cond, mask)
            return (part.adaln.norm(x) * torch.sigmoid(mods[k]) + mods[k + 1]) * m

        def scale(x, part, k):
            if mods is None:
                return part.scale_output(x, cond, mask)
            return x * torch.sigmoid(mods[k]) * m

        a = attention(adaln(s, mh, 0))
        s = (scale(a, mh, 2) * m + s) * m
        t = tr.transition
        h = t.linear_out(t.swish_linear(adaln(s, tr, 3))) * m
        s = (scale(h, tr, 5) * m + s) * m
        return s * m

    def _forward_pytorch(self, s: torch.Tensor, z: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._compose(s, cond, mask, lambda x: self.mhba.mha.reference(x, z, mask))

    def _supports_triton(self, s, z, cond, mask, mods=None) -> str | None:
        from foldjet_engine.kernels.rfd4_pair_bias.triton.main import supported

        why = _kernel_unsupported(s)
        if why is not None:
            return why
        if mask.dtype != torch.bool:
            return "mask must be bool"
        if not supported(z.to(torch.bfloat16) if z.dtype != torch.bfloat16 else z, self.config.heads):
            return f"pair bias kernel: pair {tuple(z.shape)}, {self.config.heads} heads"
        return None

    def _forward_triton(self, s: torch.Tensor, z: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor, mods=None) -> torch.Tensor:
        from foldjet_engine.kernels.augmented_attention.triton.main import triton_augmented_attention_pair_bias_head_major as core
        from foldjet_engine.kernels.rfd4_pair_bias.triton.main import pair_bias

        mha = self.mhba.mha
        z = z.to(torch.bfloat16)

        def attention(x: torch.Tensor) -> torch.Tensor:
            q, k, v, g = mha.qkvg(x)
            b, n = q.shape[:2]
            q, k, v = (t.contiguous().view(1, b, n, mha.heads, mha.dim_head).to(torch.bfloat16) for t in (q, k, v))
            bias = pair_bias(z, mha.pair_norm.weight, mha.to_bias.weight, mha.pair_norm.eps, self.training)
            with torch.autocast("cuda", enabled=False):
                o = core(q, k, v, bias.permute(0, 2, 3, 1), mask[None])
            # the core masks keys only; a masked query row differs from upstream and is zeroed by the block's token mask
            return mha.to_out_node(torch.sigmoid(g) * o.reshape(b, n, -1))

        return self._compose(s.to(torch.bfloat16), cond, mask, attention, mods)

    def _supports_cuda(self, s, z, cond, mask) -> str | None:
        why = _kernel_unsupported(s)
        if why is not None:
            return why
        if not (_is_h100(s) or _is_sm86(s)):
            return "the token and pair-bias kernels are built for the H100 (sm_90a) and Ampere (sm_86)"
        c = self.config
        if mask.dtype != torch.bool:
            return "mask must be bool"
        if c.token_dim != 768 or c.token_dim != 64 * c.heads or c.heads not in (12, 16) or c.pair_dim not in (256, 384):
            return "token 768, head width 64, 12 or 16 heads, pair 256 or 384"
        n = s.shape[1]
        if _is_sm86(s):
            from foldjet_engine.kernels.rfd4_pair_bias.triton.main import supported as pb_supported

            if not pb_supported(z.to(torch.bfloat16) if z.dtype != torch.bfloat16 else z, c.heads):
                return f"pair bias kernel: pair {tuple(z.shape)}, {c.heads} heads"
            step = 64 if torch.is_grad_enabled() else 16
        else:
            # the token forward (ragged tail) and the pair-bias forward take N in steps of 16; the pair-bias backward only in steps of 128
            step = 128 if torch.is_grad_enabled() else 16
        if n % step or n > 512:
            return f"N {n}: a multiple of {step} (training {64 if _is_sm86(s) else 128}, inference 16), at most 512"
        return None

    def cuda_cond_params(self):
        out = []
        for part in (self.mhba, self.transition):
            ada, linear = part.adaln, part.scale_output.to_adaln_zero_gamma[0]
            out.append((ada.norm_cond.weight, ada.to_gamma[0].weight, ada.to_gamma[0].bias, ada.to_beta.weight, linear.weight, linear.bias))
        return out

    def cuda_block(self, s: torch.Tensor, bias: torch.Tensor, mods, mask: torch.Tensor) -> torch.Tensor:
        """The whole block as one autograd function, from this block's pair bias ``[B, H, N, N]`` and conditioning pre-activations."""
        from foldjet_engine.kernels.rfd4_token.cuda import ops

        mha, tr = self.mhba.mha, self.transition
        why = ops.supported(s, bias, mha.heads, mha.dim_head)
        if why is not None:
            raise RuntimeError(f"RFD4AttentionBlock cuda: {why}")
        ya, yb, ys = mods
        return ops.tok_block(
            s, bias, ya, yb, ys, self.mhba.adaln.to_gamma[0].bias, tr.adaln.to_gamma[0].bias, mask,
            mha.node_norm.weight, mha.q_layer_norm.weight, mha.k_layer_norm.weight, mha.to_qkv.weight, mha.to_qkv.bias,
            mha.to_g.weight, mha.to_g.bias, mha.to_out_node.weight, mha.to_out_node.bias,
            tr.transition.swish_linear[0].weight, tr.transition.linear_out.weight, self.config.eps,
        )  # fmt: skip

    def _forward_cuda(self, s: torch.Tensor, z: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.rfd4_token.cuda import ops

        mha = self.mhba.mha
        if _is_sm86(s):
            from foldjet_engine.kernels.rfd4_pair_bias.triton.main import pair_bias

            bias = _mask_bias(pair_bias(z.to(torch.bfloat16), mha.pair_norm.weight, mha.to_bias.weight, mha.pair_norm.eps, self.training), mask)
        else:
            from foldjet_engine.kernels.rfd4_pair_bias.cuda.attn_ops import attn_bias

            bias = attn_bias(z.to(torch.bfloat16), mask, mha.pair_norm.weight, mha.to_bias.weight, mha.pair_norm.eps, self.training)
        mods = ops.cond_mods([self.cuda_cond_params()], cond, self.config.eps)[0]
        return self.cuda_block(s.to(torch.bfloat16), bias, mods, mask)


#: upstream triangle-multiplication parameter name -> the engine module's
_TRIMUL_NAMES = {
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


class _TriangleMultiplication(nn.Module):
    """The engine :class:`TriangleMultiplication` under the upstream module's state-dict keys; returns ``z + update``.

    The upstream LayerNorms have no bias: the engine's are zero and frozen, which also makes a padded row's update exactly zero (the
    property the masked-row skipping of the H100 kernels relies on, and why no mask pass follows)."""

    def __init__(self, config: RFD4TrunkConfig, outgoing: bool | None) -> None:
        """``outgoing=None``: the :class:`BidirectionalTriangleMultiplication` (``config.bidir_trimul``)."""
        super().__init__()
        if outgoing is None:
            engine = BidirectionalTriangleMultiplication(config.pair_dim, d_hidden=config.tri_hidden, p_drop=0.0)
        else:
            engine = TriangleMultiplication(config.pair_dim, d_hidden=config.tri_hidden, outgoing=outgoing, p_drop=0.0)
        engine.set_master_weights()
        with torch.no_grad():
            engine.to_out.weight.zero_()
            for name in _ZERO_BIASES:
                engine.get_parameter(name).zero_().requires_grad_(False)
        engine.skip_masked_rows = True
        self.engine = engine
        self._register_state_dict_hook(_TriangleMultiplication._save_upstream_keys)
        self._register_load_state_dict_pre_hook(_TriangleMultiplication._load_upstream_keys, with_module=True)

    @staticmethod
    def _save_upstream_keys(module, state_dict, prefix, local_metadata):
        for upstream, ours in _TRIMUL_NAMES.items():
            state_dict[prefix + upstream] = state_dict.pop(prefix + "engine." + ours)
        for name in _ZERO_BIASES:
            state_dict.pop(prefix + "engine." + name, None)
        return state_dict

    @staticmethod
    def _load_upstream_keys(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for upstream, ours in _TRIMUL_NAMES.items():
            if prefix + upstream in state_dict:
                state_dict[prefix + "engine." + ours] = state_dict.pop(prefix + upstream)
        for name in _ZERO_BIASES:
            state_dict.setdefault(prefix + "engine." + name, torch.zeros_like(module.engine.get_parameter(name)))

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled(z.device.type) and z.dtype == torch.float32:
            z = z.to(torch.get_autocast_dtype(z.device.type))
        return self.engine(z, mask)


class _PairTransition(nn.Module):
    def __init__(self, config: RFD4TrunkConfig) -> None:
        super().__init__()
        dim = config.pair_dim
        self.layer_norm = nn.LayerNorm(dim, eps=config.eps)
        self.linear_1 = nn.Linear(dim, 2 * dim)
        self.linear_2 = nn.Linear(2 * dim, dim)
        nn.init.kaiming_normal_(self.linear_1.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear_2.weight)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.relu(self.linear_1(self.layer_norm(z)))) * pair_mask[..., None]


class RFD4PairUpdate(BackendModule):
    """``forward(s [B, N, D], z [B, N, N, P], mask [B, N] bool) -> z``: the hadamard single-to-pair write, both triangle
    multiplications and the pair transition."""

    # history: docs/version_history/modules.rfd4.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {"triton": 3, "cuda:h100_sm90": 2}
    backends = ("pytorch", "triton", "cuda")

    def __init__(self, config: RFD4TrunkConfig | None = None, *, backend: str = "pytorch", trimul_backend: str | None = None) -> None:
        super().__init__()
        self.config = config or RFD4TrunkConfig()
        self.layer_norm_in = nn.LayerNorm(self.config.token_dim, eps=self.config.eps)
        self.linear_x = nn.Linear(self.config.token_dim, 2 * self.config.pair_dim, bias=False)
        if self.config.bidir_trimul:
            self.tri_mult = _TriangleMultiplication(self.config, outgoing=None)
        else:
            self.tri_mult_out = _TriangleMultiplication(self.config, outgoing=True)
            self.tri_mult_in = _TriangleMultiplication(self.config, outgoing=False)
        self.transition_out = _PairTransition(self.config)
        self.trimul_backend = trimul_backend
        self.set_backend(backend)

    def _trimuls(self) -> tuple[_TriangleMultiplication, ...]:
        return (self.tri_mult,) if self.config.bidir_trimul else (self.tri_mult_out, self.tri_mult_in)

    def _both_trimuls(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.config.bidir_trimul:
            return self.tri_mult(z, mask)
        return self.tri_mult_in(self.tri_mult_out(z, mask), mask)

    def set_backend(self, backend: str = "pytorch"):
        super().set_backend(backend)
        for tri in self._trimuls():
            tri.engine.set_backend(self.trimul_backend or backend)
        return self

    def _write(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor):
        pi, pj = self.linear_x(self.layer_norm_in(s * mask[..., None])).chunk(2, dim=-1)
        pair_mask = mask[:, None, :] & mask[:, :, None]
        return (z + pi[:, None, :, :] * pj[:, :, None, :]) * pair_mask[..., None], pair_mask

    def _forward_pytorch(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z, pair_mask = self._write(s, z, mask)
        z = self._both_trimuls(z, mask)
        return (z + self.transition_out(z, pair_mask)) * pair_mask[..., None]

    def _supports_triton(self, s, z, mask) -> str | None:
        why = _kernel_unsupported(s)
        if why is not None:
            return why
        return None if mask.dtype == torch.bool else "mask must be bool"

    def _forward_triton(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.rfd4_pair_transition.triton.main import pair_transition

        z, pair_mask = self._write(s, z.to(torch.bfloat16), mask)
        z = self._both_trimuls(z.to(torch.bfloat16), mask)
        t = self.transition_out
        return pair_transition(z, pair_mask, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                               t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)  # fmt: skip

    def _supports_cuda(self, s, z, mask) -> str | None:
        why = self._supports_triton(s, z, mask)
        if why is not None:
            return why
        if not (_is_h100(s) or _is_sm86(s)):
            return "the PairTransition kernels are built for the H100 (sm_90a) and Ampere (sm_86)"
        if _is_h100(s) and (z.shape[-1] % 128 or z.shape[-1] > 512):
            return f"pair width {z.shape[-1]}"
        return None

    def _pair_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """The [B, N, N] pair mask: the fp32 one the trunk made once for this pass (``_shared_pair_mask``), else built here (bool)."""
        shared = getattr(self, "_shared_pair_mask", None)
        if shared is not None and shared[0] is mask:
            return shared[1]
        return mask[:, None, :] & mask[:, :, None]

    def _pair_projection(self, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``linear_x(layer_norm_in(s * mask))``: in training on the engine's row kernel + GEMM (no autocast casts, gradients into .grad)."""
        ln, lin = self.layer_norm_in, self.linear_x
        params = (ln.weight, ln.bias, lin.weight)
        if (s.dtype == torch.bfloat16 and mask.dtype == torch.bool and lin.bias is None
                and all(p is not None and p.dtype == torch.float32 for p in params) and s.shape[-1] % 8 == 0 and s.shape[-1] <= 2048):
            from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops as seqfeat

            if torch.is_grad_enabled():
                return seqfeat.ln_linear(s, mask, ln.weight, ln.bias, lin.weight, ln.eps)
            return seqfeat.ln_linear_eval(s, mask, ln.weight, ln.bias, lin.weight, ln.eps)  # inference: the weight cast is a cached form
        return lin(ln(s * mask[..., None]))

    def _forward_cuda(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if _is_sm86(s):
            from foldjet_engine.kernels.rfd4_pair_transition.triton.main import pair_transition as triton_pair_transition
            from foldjet_engine.kernels.rfd4_pair_write.cuda import ops as write

            z = z.to(torch.bfloat16)
            pp = self._pair_projection(s, mask)
            ok = write.serves(z, pp, mask) if torch.is_grad_enabled() else write.serves_inference(z, pp, mask)
            if ok:
                z, pair_mask = write.pair_write(z, pp, mask), (mask[:, None, :] & mask[:, :, None])
            else:
                z, pair_mask = self._write(s, z, mask)
            z = self._both_trimuls(z.to(torch.bfloat16), mask)
            t = self.transition_out
            return triton_pair_transition(z, pair_mask, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                                          t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)  # fmt: skip
        from foldjet_engine.kernels.rfd4_pair_transition.cuda.ops import pair_transition
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_pairwrite as pairwrite

        z = z.to(torch.bfloat16)
        out = None
        if self.config.bidir_trimul:
            from foldjet_engine.kernels.rfd4_pair_write.cuda import ops as write

            pp = self._pair_projection(s, mask)
            if write.serves(z, pp, mask):  # the write as two kernels (forward, backward) instead of broadcast elementwise passes
                z, pair_mask = write.pair_write(z, pp, mask), self._pair_mask(mask)
            else:
                z, pair_mask = self._write(s, z, mask)
            z = self.tri_mult(z.to(torch.bfloat16), mask)
            t = self.transition_out
            return pair_transition(z, pair_mask, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                                   t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)  # fmt: skip
        # in training only: without autograd the fused write costs what it saves
        if torch.is_grad_enabled() and self.tri_mult_out.engine.backend == "cuda":
            pp = self._pair_projection(s, mask)
            if pairwrite.serves(self.tri_mult_out.engine, z, pp, mask):
                out = pairwrite.trimul_pair_write(self.tri_mult_out.engine, z, pp, mask)
                pair_mask = self._pair_mask(mask)
        if out is None:
            if not torch.is_grad_enabled():
                # inference: the write is the engine's row kernel + GEMM and one pass over z (not seven broadcast elementwise launches)
                from foldjet_engine.kernels.rfd4_pair_write.cuda import ops as write

                pp = self._pair_projection(s, mask)
                if write.serves_inference(z, pp, mask):   # (any N: the forward is row-flat)
                    z, pair_mask = write.pair_write(z, pp, mask), self._pair_mask(mask)
                else:
                    z, pair_mask = self._write(s, z, mask)
            else:
                z, pair_mask = self._write(s, z, mask)
            out = self.tri_mult_out(z.to(torch.bfloat16), mask)
        z = self.tri_mult_in(out, mask)
        t = self.transition_out
        return pair_transition(z, pair_mask, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                               t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)  # fmt: skip


class RFD4Trunk(BackendModule):
    """``forward(s [B, N, D], z [B, N, N, P], cond [B, N, C], mask [B, N] bool) -> (s, z)``: one trunk pass (see the module docstring)."""

    # history: docs/version_history/modules.rfd4.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    # cuda:h100_sm90 2: the sigmoid / SiLU of the row and epilogue passes as ex2 + rcp (__fdividef)
    # cuda:h100_sm90 3: without autograd the pair update writes the single-to-pair product as row kernel + GEMM + one pass over z, the token block's, conditioning's and PairTransition's weight forms are cached (a replay re-runs no cast), the skip plan and live row blocks are made once per pass
    backend_versions: ClassVar[dict[str, int]] = {"triton": 4, "cuda:h100_sm90": 3}
    backends = ("pytorch", "triton", "cuda")

    def __init__(self, config: RFD4TrunkConfig | None = None, *, backend: str = "pytorch", trimul_backend: str | None = None) -> None:
        super().__init__()
        self.config = c = config or RFD4TrunkConfig()
        self.transformer_layers = nn.ModuleList([RFD4AttentionBlock(c) for _ in range(c.layers)])
        # upstream's list has a None where no pair update follows the block (the state-dict indices depend on it)
        self.pair_update_layers = nn.ModuleList(
            [RFD4PairUpdate(c, trimul_backend=trimul_backend) if i % c.pair_every == 0 else None for i in range(c.layers - 1)]
        )
        self.set_backend(backend)

    def set_backend(self, backend: str = "pytorch"):
        super().set_backend(backend)
        for module in (*self.transformer_layers, *self.pair_update_layers):
            if module is not None:
                module.set_backend(backend)
        return self

    def _pair_after(self, index: int):
        return self.pair_update_layers[index] if index < len(self.pair_update_layers) else None

    def _forward_pytorch(self, s, z, cond, mask):
        for i, block in enumerate(self.transformer_layers):
            s = block(s, z, cond, mask)
            pair = self._pair_after(i)
            if pair is not None:
                z = pair(s, z, mask)
        return s, z

    def _supports_triton(self, s, z, cond, mask) -> str | None:
        return self.transformer_layers[0]._supports_triton(s, z, cond, mask)

    def _cond_all(self, cond: torch.Tensor) -> list[tuple[torch.Tensor, ...]]:
        """The conditioning Linears of every block as two matrix products: all blocks read the same ``cond``. Each block's conditioning
        RMSNorm weight is folded into its two Linears, so the norm itself is shared too. Per block: (gamma, beta, scale) pre-activations
        of the attention, then of the transition."""
        from foldjet_engine.kernels._capture import param_forms

        parts = [part for block in self.transformer_layers for part in (block.mhba, block.transition)]
        params = []
        for part in parts:
            ada, linear = part.adaln, part.scale_output.to_adaln_zero_gamma[0]
            params += (ada.norm_cond.weight, ada.to_gamma[0].weight, ada.to_gamma[0].bias, ada.to_beta.weight, linear.weight, linear.bias)

        def build():
            norm, gamma, gamma_b, beta, scale, scale_b = (params[k::6] for k in range(6))
            return (
                torch.cat([torch.cat((g, b)) * w for w, g, b in zip(norm, gamma, beta, strict=True)]).to(torch.bfloat16),
                torch.cat([torch.cat((b, torch.zeros_like(b))) for b in gamma_b]).to(torch.bfloat16),
                torch.cat(scale).to(torch.bfloat16),
                torch.cat(scale_b).to(torch.bfloat16),
            )

        weight, bias, scale_weight, scale_bias = param_forms("rfd4_trunk_cond", params, build, capture_reads_eager=True)
        c = self.config
        normed = F.rms_norm(cond, (c.cond_dim,), None, c.eps).to(cond.dtype)
        adaln = F.linear(normed, weight, bias).split(c.token_dim, dim=-1)
        scales = F.linear(cond, scale_weight, scale_bias).split(c.token_dim, dim=-1)
        return [
            (adaln[4 * i], adaln[4 * i + 1], scales[2 * i], adaln[4 * i + 2], adaln[4 * i + 3], scales[2 * i + 1])
            for i in range(len(self.transformer_layers))
        ]

    def _forward_triton(self, s, z, cond, mask):
        s, z = s.to(torch.bfloat16), z.to(torch.bfloat16)
        if torch.is_grad_enabled():
            return self._forward_pytorch(s, z, cond, mask)
        for i, (block, mods) in enumerate(zip(self.transformer_layers, self._cond_all(cond), strict=True)):
            s = block(s, z, cond, mask, mods=mods)
            pair = self._pair_after(i)
            if pair is not None:
                z = pair(s, z, mask)
        return s, z

    def _supports_cuda(self, s, z, cond, mask) -> str | None:
        return self.transformer_layers[0]._supports_cuda(s, z, cond, mask)

    def _forward_cuda(self, s, z, cond, mask):
        from foldjet_engine.kernels.rfd4_token.cuda import ops

        blocks = list(self.transformer_layers)
        s, z = s.to(torch.bfloat16), z.to(torch.bfloat16)
        if _is_sm86(s):
            from foldjet_engine.kernels.rfd4_pair_bias.triton.main import pair_bias

            mods = ops.cond_mods([b.cuda_cond_params() for b in blocks], cond, self.config.eps)
            for i, block in enumerate(blocks):
                mha = block.mhba.mha
                bias = _mask_bias(pair_bias(z, mha.pair_norm.weight, mha.to_bias.weight, mha.pair_norm.eps, self.training), mask)
                s = block.cuda_block(s, bias, mods[i], mask)
                pair = self._pair_after(i)
                if pair is not None:
                    z = pair(s, z, mask)
            return s, z
        from foldjet_engine.kernels.rfd4_pair_bias.cuda.attn_ops import shared_bias
        # one fp32 pair mask for every pair update of this pass (the pair transitions read fp32): not one bool and one fp32 per update
        pair_mask = (mask[:, None, :] & mask[:, :, None]).float() if mask.dtype == torch.bool else None
        pairs = [p for p in self.pair_update_layers if p is not None]
        for p in pairs:
            p._shared_pair_mask = (mask, pair_mask) if pair_mask is not None else None
        # without autograd every TriMul and PairTransition of the pass reads this one mask: their plans (the skip plan, the live row
        # blocks) are made once, not once per pair update
        scopes = contextlib.ExitStack()
        if mask.dtype == torch.bool and pair_mask is not None:
            from foldjet_engine.kernels.rfd4_pair_transition.cuda import ops as transition
            from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_mskip as mskip

            scopes.enter_context(mskip.shared_plan(mask))
            scopes.enter_context(transition.shared_live(pair_mask))
        try:
            mods = ops.cond_mods([b.cuda_cond_params() for b in blocks], cond, self.config.eps)
            group: list[int] = []
            for i in range(len(blocks)):
                group.append(i)
                pair = self._pair_after(i)
                if pair is None and i < len(blocks) - 1:
                    continue
                # the blocks of a group read the same z: their biases come from one pass, and the returned z carries the later consumers'
                # gradient into that pass's backward
                weights = [(blocks[j].mhba.mha.pair_norm.weight, blocks[j].mhba.mha.to_bias.weight) for j in group]
                chunks = [group[k : k + 2] for k in range(0, len(group), 2)]
                biases = []
                for chunk in chunks:
                    *part, z = shared_bias(z, mask, self.config.eps, weights[len(biases) : len(biases) + len(chunk)], self.training)
                    biases += part
                for j, bias in zip(group, biases, strict=True):
                    s = blocks[j].cuda_block(s, bias, mods[j], mask)
                if pair is not None:
                    z = pair(s, z, mask)
                group = []
        finally:
            scopes.close()
            for p in pairs:
                p._shared_pair_mask = None
        return s, z


def load_rfd4_trunk_state_dict(model: RFD4Trunk, state_dict: dict[str, torch.Tensor]) -> str:
    """Strict load of the trunk's parameters out of an upstream state dict (any prefix, e.g. a Lightning checkpoint's); returns that
    prefix. Keys outside ``transformer_layers.`` / ``pair_update_layers.`` are the caller's."""
    marker = "transformer_layers.0.mhba.mha.to_qkv.weight"
    prefixes = {k[: -len(marker)] for k in state_dict if k.endswith(marker)}
    if len(prefixes) != 1:
        raise ValueError(f"expected one RFD4 trunk in the state dict, found prefixes {sorted(prefixes)}")
    prefix = prefixes.pop()
    heads = (prefix + "transformer_layers.", prefix + "pair_update_layers.")
    model.load_state_dict({k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(heads)}, strict=True)
    return prefix
