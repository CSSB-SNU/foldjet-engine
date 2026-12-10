"""RFD4-Proteina (RosettaCommons/RFD4-Proteina, 6805869) trunk modules and the engine adapters, for the RTX 5090.

``RFD4_UPSTREAM`` points at the upstream clone. Only ``rfproteina.nn.modules`` is imported (the package ``__init__`` files pull the data
stack in), with random weights. Release recipe (``configs/releases/flow/2026_10_19_hero_pretrain.yaml``): token 768, pair 384,
triangle-multiplication hidden 256, 12 heads, 14 attention blocks, a pair update after every even block, TriMul ``cuequivariance``.

``use_engine_trimul`` swaps the two upstream TriMuls of every ``PairReprUpdate`` for the engine's ``TriangleMultiplication`` on the same
weights (state-dict keys stay the upstream ones; the engine's LayerNorm biases are frozen at zero: the release is bias-free).
``apply_arm`` adds the engine PairTransition and pair-bias attention (``kernels/rfd4_pair_transition/triton``, ``kernels/rfd4_pair_bias/triton``;
launch tables from ``sweep.py``). Neither keeps a weight cache.

In a training loop with the engine TriMul: a fused optimizer does not bump ``_version``, so call
``foldjet_engine.capture.weights_changed(optimizer)`` after its step; a ``cuda`` no-grad pass (the recycles) captured in a CUDA graph needs
``foldjet_engine.capture.clear_weight_caches()`` between the eager warm-up and the capture, or every replay keeps the warm-up weights
(``graph_check.py --keep-warmup-forms`` shows it). ``cuda`` takes lengths with L % 16 == 0.
"""

from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path

import torch
from torch import nn

D, DP, DHID, HEADS, DC, L_TRUNK, L_AE = 768, 384, 256, 12, 256, 14, 12


def _stub(name: str, path: Path | None = None, **attrs):
    mod = types.ModuleType(name)
    if path is not None:
        mod.__path__ = [str(path)]
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _tell_cueq_the_card() -> None:
    """cuEquivariance picks its Triton launch tables from NVML; where NVML is broken (cssb-rtx: driver / library mismatch) it assumes an
    RTX A6000 (sm_86). Hand it the card torch sees, so the baseline runs its own sm_120 tables."""
    try:
        from cuequivariance_ops.triton import cache_manager
    except ImportError:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return
    cache_manager.get_gpu_information = lambda: {"name": "NVIDIA GeForce RTX 5090", "total_memory": 32, "multi_processor_count": 170,
                                                 "power_limit": 575, "clock_rate": 3090, "major": 12, "minor": 0}  # fmt: skip


_tell_cueq_the_card()

_SRC = Path(os.environ.get("RFD4_UPSTREAM", Path.home() / "mwe/design/rfd4/upstream")) / "src" / "rfproteina"
_stub("rfproteina", _SRC)
_stub("rfproteina.utils", _SRC / "utils")
_stub("rfproteina.utils.common", exists=lambda o: o is not None, default=lambda o, d: o if o is not None else d)

from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402


def randomise(module: nn.Module, generator: torch.Generator) -> nn.Module:
    """Random weights in every parameter (the release's zero inits would make whole paths vanish)."""
    with torch.no_grad():
        for p in module.parameters():
            r = torch.randn(p.shape, generator=generator, device=p.device)
            p.copy_(r / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * r)
    return module


def attention_block(device) -> nn.Module:
    upnorm.set_norm_type("rmsnorm_torch_fused")
    return MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=HEADS, dim_cond=DC, residual_mha=True, residual_transition=True,
                                      parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True,
                                      attention_type="torch").to(device)  # fmt: skip


def ae_block(device) -> nn.Module:
    upnorm.set_norm_type("layer_norm")
    block = MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=HEADS, dim_cond=128, residual_mha=True, residual_transition=True,
                                       parallel_mha_transition=False, use_attn_pair_bias=False, use_qkln=True).to(device)  # fmt: skip
    upnorm.set_norm_type("rmsnorm_torch_fused")
    return block


def pair_update(device, backend: str = "cuequivariance") -> nn.Module:
    return PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=DHID, tri_mult_bias=False, pair_write="hadamard",
                          checkpoint_tri_mult=False, tri_mult_backend=backend).to(device)  # fmt: skip


# ------------------------------------------------------------------------------------------------------------------------------ TriMul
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

    def __init__(self, upstream: nn.Module, backend: str) -> None:
        super().__init__()
        from foldjet_engine.modules import TriangleMultiplication

        if any(getattr(m, "bias", None) is not None for m in upstream.modules() if m is not upstream):
            raise ValueError("only a bias-free upstream TriMul maps exactly (tri_mult_bias: false)")
        dev = upstream.linear_z.weight.device
        self.c_z, self.c_hidden = upstream.c_z, upstream.c_hidden
        eng = TriangleMultiplication(self.c_z, d_hidden=self.c_hidden, outgoing=upstream._direction == "outgoing", p_drop=0.0).to(dev)
        eng.set_master_weights()
        src = upstream.state_dict()
        sd = {e: src[u].float() for u, e in NAME_MAP.items()}
        sd.update({b: torch.zeros(self.c_z if b == "ln_pair.bias" else self.c_hidden, device=dev) for b in _ZERO_BIASES})
        eng.load_state_dict(sd)
        for b in _ZERO_BIASES:
            eng.get_parameter(b).requires_grad_(False)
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
        """``z + update(z)`` (the engine module's own output; the residual add sits in its epilogue)."""
        if torch.is_autocast_enabled("cuda") and z.dtype == torch.float32:
            z = z.to(torch.get_autocast_dtype("cuda"))  # the kernels take bf16 activations next to the fp32 masters
        return self.engine(z, residue_mask)


def _pair_update_forward(self, x, pair_rep, mask):
    """``PairReprUpdate.forward`` with the engine TriMul's residual form, statement for statement otherwise."""
    pair_mask = mask[:, None, :] * mask[:, :, None]
    x = x * mask[..., None]
    pair_rep = self._apply_mask(self._write_single(x, pair_rep), pair_mask)
    # no mask pass between / after the engine TriMuls: the input is masked and nothing carries a bias, so a padded row's a / b are 0,
    # t = 0, LN_out(0) = 0 and y = x = 0 there
    pair_rep = self.tri_mult_out.residual(pair_rep, mask.bool())
    pair_rep = self.tri_mult_in.residual(pair_rep, mask.bool())
    if getattr(self, "_engine_pair_transition", False) and pair_rep.dtype == torch.bfloat16:
        # mask * (z + PairTransition(z)) on the engine's Triton kernels
        from foldjet_engine.kernels.rfd4_pair_transition.triton.main import pair_transition

        t = self.transition_out
        return pair_transition(pair_rep, pair_mask, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                               t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)  # fmt: skip
    pair_rep = pair_rep + self.transition_out(pair_rep, pair_mask)
    return self._apply_mask(pair_rep, pair_mask)


def use_engine_trimul(model: nn.Module, backend: str) -> int:
    """Every ``PairReprUpdate`` of ``model`` (itself included) takes the engine TriMul on ``backend``."""
    n = 0
    for module in list(model.modules()):
        if type(module).__name__ == "PairReprUpdate":
            module.tri_mult_out = EngineTriMul(module.tri_mult_out, backend)
            module.tri_mult_in = EngineTriMul(module.tri_mult_in, backend)
            module.forward = types.MethodType(_pair_update_forward, module)
            n += 1
    return n


# ------------------------------------------------------------------------------------------------------------------- pair-bias attention
def _pair_bias_attention_forward(self, node_feats, pair_feats, mask):
    """``PairBiasAttention.forward`` with the pair bias (``pair_norm`` + ``to_bias``) on one Triton pass over the pair and the attention on
    the engine's Triton pair-bias core; the token path is the upstream statements. The bias is fp32 in every training pass (``self.training``:
    the logits and the softmax are not rounded), bf16 in eval as upstream. The core masks the keys; a masked query row's output differs
    from upstream's and is multiplied by the token mask right after this module."""
    from foldjet_engine.kernels.augmented_attention.triton.main import triton_augmented_attention_pair_bias_head_major as core
    from foldjet_engine.kernels.rfd4_pair_bias.triton.main import pair_bias, supported

    if pair_feats is None or self.to_bias is None or mask is None or not supported(pair_feats, self.heads):
        return self._upstream_forward(node_feats, pair_feats, mask)
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else node_feats.dtype
    node_feats = self.node_norm(node_feats)
    q, k, v = self.to_qkv(node_feats).chunk(3, dim=-1)
    q = self.q_layer_norm(q)
    k = self.k_layer_norm(k)
    g = self.to_g(node_feats)
    b, n = q.shape[:2]
    q, k, v = (t.contiguous().view(1, b, n, self.heads, self.dim_head).to(dtype) for t in (q, k, v))
    eps = self.pair_norm.eps if self.pair_norm.eps is not None else torch.finfo(pair_feats.dtype).eps
    bias = pair_bias(pair_feats, self.pair_norm.weight, self.to_bias.weight, eps, self.training)
    tokens = torch.diagonal(mask, dim1=-2, dim2=-1).bool()  # pair mask m_i m_j: its diagonal is the token mask
    with torch.autocast("cuda", enabled=False):
        o = core(q, k, v, bias.permute(0, 2, 3, 1), tokens[None])
    out = torch.sigmoid(g) * o.reshape(b, n, -1)
    return self.to_out_node(out)


def use_engine_pair_bias(model: nn.Module) -> int:
    """Every upstream ``PairBiasAttention`` of ``model`` with a pair bias; parameters and state-dict keys unchanged."""
    count = 0
    for module in list(model.modules()):
        if type(module).__name__ == "PairBiasAttention" and module.to_bias is not None:
            if not hasattr(module, "_upstream_forward"):
                module._upstream_forward = module.forward
            module.forward = types.MethodType(_pair_bias_attention_forward, module)
            count += 1
    return count


def apply_arm(arm: str, attn, pairs) -> None:
    """``arm``: ``release``, or the engine TriMul backend followed by the other engine pieces: ``cuda``, ``cuda+pt`` (PairTransition),
    ``cuda+pt+bias`` (the attention pair bias and the pair-biased attention core)."""
    backend, *extras = arm.split("+")
    if backend == "release":
        return
    unknown = set(extras) - {"pt", "bias"}
    if unknown:
        raise ValueError(f"arm {arm}: unknown {unknown}")
    if "bias" in extras:
        for m in attn:
            use_engine_pair_bias(m)
    for m in pairs:
        use_engine_trimul(m, backend)
        if "pt" in extras:
            for p in (x for x in m.modules() if type(x).__name__ == "PairReprUpdate"):
                p._engine_pair_transition = True


def trunk(s, z, cond, mask, attn, pairs):
    """The trunk of ``local_latents_transformer``: 14 attention blocks, a pair update after every even one but the last."""
    for i, block in enumerate(attn):
        s = block(s, z, cond, mask)
        if i < len(attn) - 1 and i % 2 == 0:
            z = pairs[i // 2](s, z, mask)
    return s, z
