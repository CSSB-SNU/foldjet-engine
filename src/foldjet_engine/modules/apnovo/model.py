"""The AlphaProtein Novo denoiser: conditioning embeddings, a 32-block transformer with self- and cross-attention over the unindexed motif, and the output heads.

Re-implementation (not a copy) of the network of ``github.com/google-deepmind/alphaprotein-novo`` (Apache-2.0, Copyright 2026 Google LLC), written
from its published source so that the parameter names are upstream's Flax scope paths (:func:`flax_names`): a checkpoint is read into these
tensors without Flax, JAX or ``alphafold3``. No weights are part of this package; the user downloads them under Google's terms.

Everything has a leading design axis ``B``: ``B`` designs of the same padded length run as one batch. Padding rows (``sequence_mask == 0``,
``atom_mask == 0``) are inert: they are masked out of every key and zeroed in every feature, so a design's real rows do not depend on the padding.

Numerics follow upstream: attention queries/keys/values, and the pair logits, in bfloat16 when ``use_bf16`` (logits accumulated in fp32, softmax
in fp32, the weighted average rounded to bfloat16), everything else in fp32.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from foldjet_engine.kernels._device import card_reason
from foldjet_engine.modules.primitives import BackendModule

#: Residue-type alphabet: 20 amino acids + UNK; ligand elements follow (``NUM_LIGAND_ELEMS``); the vocabulary adds one more token.
NUM_PROTEIN_TOKENS = 21
NUM_LIGAND_TOKENS = 43
NUM_TOKENS = NUM_PROTEIN_TOKENS + NUM_LIGAND_TOKENS + 1
ATOMS = 37


@dataclass(frozen=True)
class APNovoConfig:
    channel: int = 512
    pair_channel: int = 16
    seq_channel: int = 192
    max_relative_idx: int = 64
    blocks: int = 32
    heads: int = 8
    attn_dim: int = 32
    intermediate_factor: int = 2
    sigma_data: float = 14.4
    use_bf16: bool = True
    #: layers upstream runs at XLA's default precision use TF32 (as upstream does on this card); False: strict fp32 everywhere
    tf32: bool = True
    #: the prepared path's GEMMs go through cuBLASLt (its heuristics pick better kernels for the skinny M = L x K shapes of one design than cuBLAS's default; same TF32 math)
    cublaslt: bool = True
    #: ``jax.random.normal/uniform(PRNGKey(42))`` of ``random_fourier_encoding`` -- a fixed table of the network, not a parameter file.
    fourier_weight: tuple[float, ...] = field(default=(), repr=False)
    fourier_bias: tuple[float, ...] = field(default=(), repr=False)


@dataclass
class DenoiserInput:
    """One batch of designs. Shapes ``[B, L, ...]`` (keys ``[B, K, ...]``); masks are 0/1 numbers; ``t_*`` are ``[B]``."""

    atom_positions: Tensor  # [B, L, A, 3] the noised coordinates
    atom_mask: Tensor  # [B, L, A]
    aatype: Tensor  # [B, L] long
    residue_index: Tensor  # [B, L] long
    chain_index: Tensor  # [B, L] long
    sequence_mask: Tensor  # [B, L]
    fixed_atom_mask: Tensor  # [B, L, A]
    fixed_seq_mask: Tensor  # [B, L]
    crop_cond_aatype: Tensor  # [B, L] long
    crop_cond_positions: Tensor  # [B, L, A, 3]
    self_cond_positions: Tensor  # [B, L, A, 3]
    ligand_charge: Tensor  # [B, L]
    ligand_hybridization: Tensor  # [B, L] long (-1: none)
    t_struct: Tensor  # [B]
    t_seq: Tensor  # [B]
    unindexed_positions: Tensor  # [B, K, A, 3]
    unindexed_atom_mask: Tensor  # [B, K, A]
    unindexed_aatype: Tensor  # [B, K] long
    unindexed_aatype_mask: Tensor  # [B, K]
    unindexed_res_id: Tensor  # [B, K] long
    unindexed_chain: Tensor  # [B, K] long
    self_cond_aatype: Tensor | None = None  # [B, L, NUM_TOKENS]; None = zeros (what every sampler step passes)


@dataclass
class DenoiserOutput:
    coords: Tensor  # [B, L, A, 3]
    aatype_logits: Tensor  # [B, L, NUM_TOKENS]
    motif_logits: Tensor  # [B, L, 2]
    coords_uncertainty: Tensor  # [B, 1]
    seq_uncertainty: Tensor  # [B, 1]


@contextlib.contextmanager
def _tf32(on: bool):
    """Set the matmul TF32 flag for the ops dispatched inside (captured graphs bake it in per op)."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = on
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@contextlib.contextmanager
def _blas(lt: bool):
    """cuBLASLt as the matmul library for the ops dispatched inside (the choice is made at dispatch, so a captured graph bakes it in)."""
    previous = torch.backends.cuda.preferred_blas_library()
    if lt:
        torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(previous)


def _gelu(x: Tensor) -> Tensor:
    return F.gelu(x, approximate="tanh")  # jax.nn.gelu's default


#: Set by the cuda backend around its forward: the row LayerNorm of the fp32 tensors then runs as the engine kernel (``kernels/apnovo_step``).
_ENGINE_LN = [False]
#: With autograd on (training), the row LayerNorm is ``F.layer_norm``; False: the explicit formula (the A/B of ``tools/design_measure/apnovo_train_bench.py``).
_TORCH_LN_GRAD = [True]

#: Training-path fusions (autograd on, fp32 CUDA; ``kernels/apnovo_step/train_ops``), one switch each (the A/B of ``tools/design_measure/apnovo_train_ab.py``):
#: ``dense`` bias gradient by the column-sum kernel and a contiguous weight gradient, ``ada`` the adaptive LayerNorm modulation (the conditioning LayerNorm
#: shared and its affine folded into the projections; one forward + backward kernel for the modulation).
#: ``qkvg`` the projections of one activation as one GEMM, ``attn`` the training attention kernels, ``gattn`` attention + gate straight on the projection outputs, ``prep``
#: the weight preparation of a block (projection concatenation, folded conditioning weights, gradient scatter) in a few launches.
_TRAIN_FUSE = {"dense": True, "ada": True, "qkvg": True, "attn": True, "gattn": True, "prep": True, "attn_tc": True, "bank": True, "swiglu": True, "ln": True, "overlap": True, "resfuse": True}
#: Set around the no-grad first pass of a training step (self-conditioning): the training fusions serve it too (:func:`training_forward`).
_TRAIN_FORWARD = [False]


@contextlib.contextmanager
def training_forward(on: bool = True):
    """The training-path ops (fused modulation, attention, projections, F.layer_norm) also under ``torch.no_grad`` inside the block."""
    previous = _TRAIN_FORWARD[0]
    _TRAIN_FORWARD[0] = on
    try:
        yield
    finally:
        _TRAIN_FORWARD[0] = previous


def _fused(name: str, *tensors: Tensor) -> bool:
    """Whether the training op ``name`` serves these tensors now (autograd on, fp32 CUDA, a card the build covers)."""
    if not _TRAIN_FUSE[name] or not (torch.is_grad_enabled() or _TRAIN_FORWARD[0]):
        return False
    from foldjet_engine.kernels.apnovo_step import train_ops

    return train_ops.usable(*tensors)


def _folded_ok(cfg: APNovoConfig) -> bool:
    """The widths the folded modulation kernels serve (``train_ops.folded``)."""
    from foldjet_engine.kernels.apnovo_step import train_ops

    return train_ops.folded(cfg.channel, cfg.seq_channel)


def _ln(x: Tensor, scale: Tensor | None, bias: Tensor | None, eps: float = 1e-5) -> Tensor:
    """Flax LayerNorm with ``use_fast_variance``: ``var = E[x^2] - E[x]^2`` (clipped at 0), fp32 inside."""
    if _ENGINE_LN[0] and not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.float32 and eps == 1e-5 and x.is_contiguous():
        from foldjet_engine.kernels import apnovo_step

        return apnovo_step.ln_rows(x, scale, bias)
    if _TORCH_LN_GRAD[0] and (torch.is_grad_enabled() or _TRAIN_FORWARD[0]) and x.dtype == torch.float32 and eps == 1e-5:
        # training: torch's fused layer norm (one forward and one backward kernel) instead of ~10 elementwise ops each way; the two-pass variance differs from
        # Flax's fast variance by rounding only. Never reached under no_grad, so no inference result changes.
        if _fused("ln", x) and x.shape[-1] <= 256:  # the narrow pair-embedding LayerNorms (C = 16, 160): several rows per warp
            from foldjet_engine.kernels.apnovo_step import train_ops

            if train_ops.layer_norm_supported(x, scale, bias):
                return train_ops.layer_norm(x, scale, bias)
        return F.layer_norm(x, (x.shape[-1],), scale, bias, eps)
    dtype = x.dtype
    x = x.to(torch.promote_types(dtype, torch.float32))
    mean = x.mean(-1, keepdim=True)
    var = (x * x).mean(-1, keepdim=True) - mean * mean
    y = (x - mean) * torch.rsqrt(var.clamp_min(0) + eps)
    if scale is not None:
        y = y * scale
    if bias is not None:
        y = y + bias
    return y.to(dtype)


class LN(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x: Tensor) -> Tensor:
        return _ln(x, self.scale, self.bias)


class Dense(nn.Module):
    """Upstream ``Linear``: weights ``[in, out]`` (kept in upstream's layout), optional bias.

    ``highest`` marks the layers upstream runs at ``precision='highest'`` (true fp32); the others run at XLA's default, which is TF32 for fp32 on an
    Ampere or newer card, and do so here when ``APNovoConfig.tf32`` is on.
    """

    tf32: bool = True

    def __init__(self, i: int, o: int, bias: bool = True, highest: bool = False) -> None:
        super().__init__()
        self.highest = highest
        self.strict = False
        self.weights = nn.Parameter(torch.empty(i, o))
        self.bias = nn.Parameter(torch.zeros(o)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if (x.requires_grad or self.weights.requires_grad) and _fused("dense", x, self.weights):
            from foldjet_engine.kernels.apnovo_step import train_ops

            with contextlib.nullcontext() if self.strict else _tf32(self.tf32 and not self.highest):
                return train_ops.dense(x, self.weights, self.bias)
        if self.strict:
            return F.linear(x, self.weights.t().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        with _tf32(self.tf32 and not self.highest and x.dtype == torch.float32):
            return F.linear(x, self.weights.t().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class AdaLN(nn.Module):
    """``adaptive_layernorm``: ``sigmoid(scale(c)) * LN(x) + bias(c)``; ``cond`` is ``[B, N, Cc]`` and is aligned with ``x``'s second-to-last axis."""

    _prep: tuple[Tensor, Tensor] | None = None  # (Weff, beff) of this step (``_prepare_block``), set around the blocks of one forward
    _stash = None  # the residual-gradient hand-over of this call (``Block.forward``)
    _bank: tuple | None = None  # (sb slice, bank, index) of this step: the modulation comes from the batched GEMM of the whole transformer (``Transformer.forward``)

    def __init__(self, c: int, cond: int) -> None:
        super().__init__()
        self.single_cond_layer_norm = LN(cond)
        self.single_cond_scale = Dense(cond, c)
        self.single_cond_bias = Dense(cond, c, bias=False)

    def folded_modulation(self, normed: Tensor) -> Tensor:
        """``[scale | bias]`` ``[.., 2C]`` of the conditioning ``normed`` (already normalised, no affine): the conditioning LayerNorm's affine is folded into
        the weights and biases of the two projections (one GEMM; ``train_ops.fold_conditioning``)."""
        from foldjet_engine.kernels.apnovo_step import train_ops

        ln, sd, bd = self.single_cond_layer_norm, self.single_cond_scale, self.single_cond_bias
        weff, beff = self._prep or train_ops.fold_conditioning(ln.scale, ln.bias, sd.weights, bd.weights, sd.bias)
        with contextlib.nullcontext() if sd.strict else _tf32(sd.tf32 and not sd.highest):
            return train_ops.dense(normed, weff, beff)

    def forward(self, x: Tensor, cond: Tensor, normed: bool = False) -> Tensor:
        if normed:  # ``cond`` is the normalised conditioning (``Transformer.forward``)
            from foldjet_engine.kernels.apnovo_step import train_ops

            if self._bank is not None:
                return train_ops.ada_mod_bank(x, *self._bank, self._stash)

            return train_ops.ada_mod(x, self.folded_modulation(cond))
        x = _ln(x, None, None)
        cond = self.single_cond_layer_norm(cond)
        scale, bias = self.single_cond_scale(cond), self.single_cond_bias(cond)
        while scale.ndim < x.ndim:  # a pair tensor [B, L, L, C] takes the conditioning on its j axis, as upstream's broadcast does
            scale, bias = scale.unsqueeze(1), bias.unsqueeze(1)
        return torch.sigmoid(scale) * x + bias


class _Attn(nn.Module):
    _wcat: tuple | None = None  # the concatenated projection weights of this step (``_prepare_block``), set around the blocks of one forward

    def __init__(self, cfg: APNovoConfig, cross: bool) -> None:
        super().__init__()
        c, h, d = cfg.channel, cfg.heads, cfg.attn_dim
        self.cfg, self.cross = cfg, cross
        if cross:
            self.queries_layer_norm = AdaLN(c, cfg.seq_channel)
            self.keys_layer_norm = AdaLN(c, cfg.seq_channel)
        else:
            self.input_layer_norm = AdaLN(c, cfg.seq_channel)
        self.q_projection = Dense(c, h * d)
        self.k_projection = Dense(c, h * d, bias=False)
        self.v_projection = Dense(c, h * d, bias=False)
        self.gating_query = Dense(c, h * d)
        self.output_projection = Dense(h * d, c)

    def forward(
        self,
        act: Tensor,
        cond: Tensor,
        mask: Tensor,
        bias: Tensor | None,
        keys: Tensor | None = None,
        keys_cond: Tensor | None = None,
        normed: bool = False,
    ) -> Tensor:
        if self.cross:
            qa = self.queries_layer_norm(act, cond, normed)
            ka = self.keys_layer_norm(keys, keys_cond, normed)
        else:
            qa = ka = self.input_layer_norm(act, cond, normed)
        return self.attend(qa, ka, mask, bias)

    def _project_fused(self, qa: Tensor, ka: Tensor):
        """Training: the projections that read the same activation as ONE GEMM (``[q | k | v | gate]`` of the modulated input for self-attention,
        ``[q | gate]`` of the queries and ``[k | v]`` of the keys for cross-attention): fewer, larger GEMMs (the per-layer ones fill half the SMs). The
        gradients flow to each layer's own parameters (concatenated weights, split gradients). Returns the projection outputs: ``[q | k | v | gate]``
        and None (self-attention), or ``[q | gate]`` and ``[k | v]`` (cross-attention)."""
        from foldjet_engine.kernels.apnovo_step import train_ops

        h, d = self.cfg.heads, self.cfg.attn_dim
        n = h * d
        qp, kp, vp, gp = self.q_projection, self.k_projection, self.v_projection, self.gating_query
        zero = None if self._wcat else qp.bias.new_zeros(n)
        with _tf32(qp.tf32 and not qp.highest):
            pre = self._wcat
            if not self.cross:
                w, b = pre or (torch.cat([qp.weights, kp.weights, vp.weights, gp.weights], 1), torch.cat([qp.bias, zero, zero, gp.bias]))
                return train_ops.dense(qa, w, b), None
            (wq, bq), (wk, bk) = pre or (
                (torch.cat([qp.weights, gp.weights], 1), torch.cat([qp.bias, gp.bias])),
                (torch.cat([kp.weights, vp.weights], 1), torch.cat([zero, zero])),
            )
            qg = train_ops.dense(qa, wq, bq)
            kv = train_ops.dense(ka, wk, bk)
        return qg, kv

    def attend(self, qa: Tensor, ka: Tensor, mask: Tensor, bias: Tensor | None) -> Tensor:
        """The attention from the modulated inputs ``qa`` (queries, gate) and ``ka`` (keys, values) to the output projection."""
        cfg = self.cfg
        h, d = cfg.heads, cfg.attn_dim
        dt = torch.bfloat16 if cfg.use_bf16 else qa.dtype
        B, Lq = qa.shape[:2]
        Lk = ka.shape[1]
        if dt == torch.float32 and qa.dtype == dt and not self.q_projection.strict and _fused("qkvg", qa, self.q_projection.weights):
            first, second = self._project_fused(qa, ka)
            from foldjet_engine.kernels.apnovo_step import train_ops

            cols = (0, 3 * h * d, h * d, 2 * h * d) if second is None else (0, h * d, 0, h * d)
            if _fused("gattn", first) and train_ops.gated_attention_supported(first, second, bias, h):
                # one kernel pair for attention and the gate (no split of the projection, no sigmoid / multiply, no cat of the four gradients)
                avg = train_ops.gated_attention(first, second, bias, mask, d**-0.5, cols, h)
                return self.output_projection(avg.reshape(B, Lq, h * d))
            n = h * d
            if second is None:
                q, k, v, gate = first.split(n, dim=-1)
            else:
                (q, gate), (k, v) = first.split(n, dim=-1), second.split(n, dim=-1)
            q, gate = q.reshape(B, Lq, h, d), gate.reshape(B, Lq, h, d)
            k, v = k.reshape(B, Lk, h, d), v.reshape(B, Lk, h, d)
        else:
            q = self.q_projection(qa.to(dt)).view(B, Lq, h, d)
            k = self.k_projection(ka.to(dt)).view(B, Lk, h, d)
            v = self.v_projection(ka.to(dt)).view(B, Lk, h, d)
            gate = None
        avg = attention(q, k, v, bias, mask, d**-0.5, cfg.tf32).to(qa.dtype)
        if gate is None:
            gate = self.gating_query(qa).view(B, Lq, h, d)
        avg = avg * torch.sigmoid(gate)
        return self.output_projection(avg.reshape(B, Lq, h * d))


def attention(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None, mask: Tensor, scale: float, tf32: bool = False) -> Tensor:
    """tokamax's XLA ``dot_product_attention`` as the upstream calls it. ``q,k,v`` are ``[B, T, H, D]``; ``bias`` ``[B, H, T, t]`` or None; ``mask`` ``[B, t]``.

    Logits are the exact products accumulated in fp32, scaled, plus the bias; masked keys take the dtype's lowest value (a row with no
    valid key is uniform, not NaN); softmax in fp32; the fp32 weights multiply ``v`` and the result is rounded to ``q``'s dtype.
    """
    low = q.dtype
    wide = torch.promote_types(q.dtype, torch.float32)
    if low == wide == torch.float32 and _fused("attn", q, k, v):
        from foldjet_engine.kernels.apnovo_step import train_ops

        if train_ops.attention_supported(q, k, v, bias):
            return train_ops.attention(q, k, v, bias, mask, scale)  # training: forward + backward kernels, fp32 on the CUDA cores
    qf, kf, vf = q.to(wide).transpose(1, 2), k.to(wide).transpose(1, 2), v.to(wide).transpose(1, 2)
    with _tf32(tf32 and wide == torch.float32):
        logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if bias is not None:
        logits = logits + bias.to(wide)
    logits = torch.where(mask[:, None, None, :] > 0, logits, torch.finfo(wide).min)
    w = torch.softmax(logits, dim=-1)
    with _tf32(tf32 and wide == torch.float32):
        return torch.matmul(w, vf).transpose(1, 2).to(low)


class Transition(nn.Module):
    def __init__(self, cfg: APNovoConfig) -> None:
        super().__init__()
        c = cfg.channel
        n = c * cfg.intermediate_factor
        self.input_layer_norm = AdaLN(c, cfg.seq_channel)
        self.transition1 = Dense(c, n * 2)
        self.transition2 = Dense(n, c)

    def forward(self, act: Tensor, cond: Tensor, normed: bool = False) -> Tensor:
        t = self.transition1(self.input_layer_norm(act, cond, normed))
        if _fused("swiglu", t):
            from foldjet_engine.kernels.apnovo_step import train_ops

            return self.transition2(train_ops.swiglu(t))  # one forward and one backward kernel for silu(a) * b
        a, b = t.chunk(2, dim=-1)
        return self.transition2(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, cfg: APNovoConfig) -> None:
        super().__init__()
        self.SelfAttention_0 = _Attn(cfg, False)
        self.SelfAttention_1 = _Attn(cfg, False)
        self.CrossAttention_0 = _Attn(cfg, True)
        self.Transition_0 = Transition(cfg)

    def forward(self, act, keys, qmask, kmask, qcond, kcond, pair_logits, keys_pair_logits, normed: bool = False):
        """``normed``: ``qcond`` / ``kcond`` are the normalised conditioning (``Transformer.forward``; the folded training modulation)."""
        sa0, sa1, ca, tr = self.SelfAttention_0, self.SelfAttention_1, self.CrossAttention_0, self.Transition_0
        if (
            normed
            and torch.is_grad_enabled()
            and act.requires_grad
            and sa0.input_layer_norm._bank is not None
            and _fused("resfuse", act)
        ):
            from foldjet_engine.kernels.apnovo_step import train_ops

            def step(x, ada, branch):
                stash = train_ops.ResStash()
                ada._stash = stash
                try:
                    out = branch()
                finally:
                    ada._stash = None
                return train_ops.add_stash(x, out, stash)

            act = step(act, sa0.input_layer_norm, lambda: sa0(act, qcond, qmask, pair_logits, normed=normed))
            keys = step(keys, sa1.input_layer_norm, lambda: sa1(keys, kcond, kmask, keys_pair_logits, normed=normed))
            act = step(act, ca.queries_layer_norm, lambda: ca(act, qcond, kmask, None, keys, kcond, normed))
            return step(act, tr.input_layer_norm, lambda: tr(act, qcond, normed))
        act = act + sa0(act, qcond, qmask, pair_logits, normed=normed)
        keys = keys + sa1(keys, kcond, kmask, keys_pair_logits, normed=normed)
        act = act + ca(act, qcond, kmask, None, keys, kcond, normed)
        return act + tr(act, qcond, normed)


def _prepare_block(block: Block, with_folds: bool = True) -> None:
    """Training: the weight preparation of one block in a few launches (``train_ops.block_prep``): the projection weights concatenated, the conditioning
    weights folded; the results are set on the layers for the duration of the forward (:func:`_clear_block`)."""
    from foldjet_engine.kernels.apnovo_step import train_ops

    sa0, sa1, ca, tr = block.SelfAttention_0, block.SelfAttention_1, block.CrossAttention_0, block.Transition_0
    params: list[Tensor] = []

    def idx(p: Tensor | None) -> int | None:
        if p is None:
            return None
        params.append(p)
        return len(params) - 1

    def four(a: _Attn) -> tuple:
        q, k, v, g = a.q_projection, a.k_projection, a.v_projection, a.gating_query
        w = tuple(idx(x.weights) for x in (q, k, v, g))
        return w, (idx(q.bias), None, None, idx(g.bias))

    def two(a: _Attn) -> tuple[tuple, tuple]:
        q, k, v, g = a.q_projection, a.k_projection, a.v_projection, a.gating_query
        return (tuple(idx(x.weights) for x in (q, g)), (idx(q.bias), idx(g.bias))), (tuple(idx(x.weights) for x in (k, v)), None)

    cats = [four(sa0), four(sa1), *two(ca)]
    adas = [sa0.input_layer_norm, sa1.input_layer_norm, ca.queries_layer_norm, ca.keys_layer_norm, tr.input_layer_norm]
    folds = [
        tuple(idx(p) for p in (a.single_cond_layer_norm.scale, a.single_cond_layer_norm.bias, a.single_cond_scale.weights, a.single_cond_bias.weights, a.single_cond_scale.bias))
        for a in adas
    ] if with_folds else []
    out = train_ops.block_prep((tuple(cats), tuple(folds)), params)
    sa0._wcat, sa1._wcat = (out[0], out[1]), (out[2], out[3])
    zero = out[4].new_zeros(out[6].shape[1])  # the cross-attention keys / values carry no bias
    ca._wcat = ((out[4], out[5]), (out[6], zero))
    for i, a in enumerate(adas if with_folds else []):
        a._prep = (out[7 + 2 * i], out[8 + 2 * i])


def _bank_adas(blocks) -> tuple[list[AdaLN], list[AdaLN]]:
    """The adaptive LayerNorms of all blocks by the conditioning they read: ``(query side, key side)``."""
    q = [a for b in blocks for a in (b.SelfAttention_0.input_layer_norm, b.CrossAttention_0.queries_layer_norm, b.Transition_0.input_layer_norm)]
    k = [a for b in blocks for a in (b.SelfAttention_1.input_layer_norm, b.CrossAttention_0.keys_layer_norm)]
    return q, k


def _banks(blocks, qcond: Tensor, kcond: Tensor) -> bool:
    """Training: the folded modulations of every adaptive LayerNorm of every block as two batched GEMMs (the query-side and the key-side conditioning;
    ``train_ops.mod_bank``); the slices are set on the layers until :func:`_clear_banks`. False when a layer's widths do not fit (nothing set)."""
    from foldjet_engine.kernels.apnovo_step import train_ops

    sides = _bank_adas(blocks)
    for adas in sides:
        if not all(a.single_cond_scale.weights.shape == adas[0].single_cond_scale.weights.shape and not a.single_cond_scale.strict for a in adas):
            return False
    for adas, cond in zip(sides, (qcond, kcond), strict=True):
        params = [p for a in adas for p in (a.single_cond_layer_norm.scale, a.single_cond_layer_norm.bias, a.single_cond_scale.weights, a.single_cond_bias.weights, a.single_cond_scale.bias)]
        sd = adas[0].single_cond_scale
        with _tf32(sd.tf32 and not sd.highest):
            bank, sbs = train_ops.mod_bank(cond.reshape(-1, cond.shape[-1]), params)
        for i, (a, sb) in enumerate(zip(adas, sbs, strict=True)):
            a._bank = (sb, bank, i)
    return True


def _clear_banks(blocks) -> None:
    for adas in _bank_adas(blocks):
        for a in adas:
            a._bank = None


def _clear_block(block: Block) -> None:
    for a in (block.SelfAttention_0, block.SelfAttention_1, block.CrossAttention_0):
        a._wcat = None
    for a in (
        block.SelfAttention_0.input_layer_norm,
        block.SelfAttention_1.input_layer_norm,
        block.CrossAttention_0.queries_layer_norm,
        block.CrossAttention_0.keys_layer_norm,
        block.Transition_0.input_layer_norm,
    ):
        a._prep = None


class Transformer(nn.Module):
    def __init__(self, cfg: APNovoConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pair_input_layer_norm = AdaLN(cfg.pair_channel, cfg.seq_channel)
        self.keys_pair_input_layer_norm = AdaLN(cfg.pair_channel, cfg.seq_channel)
        self.pair_logits_projection = Dense(cfg.pair_channel, cfg.heads)
        self.keys_pair_logits_projection = Dense(cfg.pair_channel, cfg.heads)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.blocks))

    def forward(self, act, keys, qmask, kmask, qcond, kcond, pair_cond, keys_pair_cond):
        pa = self.pair_input_layer_norm(pair_cond, qcond)
        ka = self.keys_pair_input_layer_norm(keys_pair_cond, kcond)
        dt = torch.bfloat16 if self.cfg.use_bf16 else pa.dtype
        pl = self.pair_logits_projection(pa).permute(0, 3, 1, 2).to(dt)
        kl = self.keys_pair_logits_projection(ka).permute(0, 3, 1, 2).to(dt)
        if _fused("attn", pl, kl) and pl.dtype == torch.float32:
            # one copy to head-major for all blocks: the training attention kernel reads the logits [B, H, Lq, Lk] coalesced
            pl, kl = pl.contiguous(), kl.contiguous()
        normed = False
        if qcond.ndim == 3 and kcond.ndim == 3 and _fused("ada", qcond, kcond) and _folded_ok(self.cfg):
            # the conditioning LayerNorm of every adaptive LayerNorm is the same normalisation of the same tensor: once here, its affine is folded into
            # each projection (``AdaLN.folded_modulation``)
            qcond, kcond = (F.layer_norm(c, (c.shape[-1],)) for c in (qcond, kcond))
            normed = True
        prepared = normed and _fused("prep", qcond) and all(self._prep_ok(b) for b in self.blocks)
        banked = prepared and _fused("bank", qcond) and _banks(self.blocks, qcond, kcond)
        try:
            for block in self.blocks:
                if prepared:
                    _prepare_block(block, not banked)  # one block ahead of use: the layers hold the prepared weights only while the block runs
                act = block(act, keys, qmask, kmask, qcond, kcond, pl, kl, normed)
                if prepared:
                    _clear_block(block)
        finally:
            if prepared:
                for block in self.blocks:
                    _clear_block(block)
            if prepared:
                _clear_banks(self.blocks)
        return act

    @staticmethod
    def _prep_ok(block: Block) -> bool:
        from foldjet_engine.kernels.apnovo_step import train_ops

        ps = list(block.parameters())
        return train_ops.usable(*ps) and all(p.is_contiguous() and p.data_ptr() % 16 == 0 for p in ps)


def _dgram(centres: Tensor, edges: Tensor) -> Tensor:
    """``dgram_from_positions`` (15 bins of squared distance, edges linspace(0.2, 1.5, 15)^2, last bin open)."""
    lower = edges[:-1].to(centres.dtype)
    upper = edges[1:].to(centres.dtype)
    d2 = ((centres[..., :, None, :] - centres[..., None, :, :]) ** 2).sum(-1, keepdim=True)
    return ((d2 > lower) & (d2 < upper)).to(centres.dtype)


def _residue_centre(pos: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    pos = pos * mask[..., None]
    total = mask.sum(-1)
    return pos.sum(-2) / (total[..., None] + 1e-6), total > 0


def _masked_dgram(pos: Tensor, mask: Tensor, edges: Tensor) -> Tensor:
    centre, valid = _residue_centre(pos, mask)
    g = _dgram(centre, edges)
    v = valid.to(g.dtype)
    return g * v[..., :, None, None] * v[..., None, :, None]


def _centred_flat(pos: Tensor, mask: Tensor) -> Tensor:
    centre, _ = _residue_centre(pos, mask)
    return ((pos - centre[..., None, :]) * mask[..., None]).flatten(-2)


class _ResMLP(nn.Module):
    def __init__(self, c: int, layers: int = 2) -> None:
        super().__init__()
        self.norms = nn.ModuleList(LN(c) for _ in range(layers))
        self.up = nn.ModuleList(Dense(c, 4 * c) for _ in range(layers))
        self.down = nn.ModuleList(Dense(4 * c, c) for _ in range(layers))

    def forward(self, x: Tensor) -> Tensor:
        for n, u, d in zip(self.norms, self.up, self.down, strict=True):
            x = x + d(_gelu(u(n(x))))
        return x


@dataclass
class _StaticKeys:
    """The motif-rows side of the cuda forward, built once per batch of designs (:meth:`APNovoDenoiser.bind_static`)."""

    sig: tuple  # the identity and version of the motif tensors it was built from
    unindexed: tuple  # (usingle, upair inputs, useq, keys)
    khat: Tensor
    kl: Tensor  # the motif rows' attention logits
    cb: Tensor  # the cross-attention key mask as a bias
    kv: Tensor  # [NB, 2, B, H, K, D]: the keys / values of every block's cross-attention

    def compatible(self, other: _StaticKeys) -> bool:
        """Whether ``other`` has the same structure with tensors of the same shapes, dtypes and strides (what :meth:`copy_from` needs)."""
        return _same_layout(self.unindexed, other.unindexed) and all(
            _same_layout(getattr(self, name), getattr(other, name)) for name in ("khat", "kl", "cb", "kv")
        )

    def copy_from(self, other: _StaticKeys) -> None:
        """Overwrite this motif side with ``other``'s, in place: the tensors keep their memory (a captured CUDA graph reads them). Stream-ordered.

        ``sig`` is left alone (it names the motif tensors the forward is called with: :meth:`APNovoDenoiser.rebind_static` sets it)."""
        _copy_into(self.unindexed, other.unindexed)
        for name in ("khat", "kl", "cb", "kv"):
            _copy_into(getattr(self, name), getattr(other, name))


def _same_layout(a: object, b: object) -> bool:
    if isinstance(a, Tensor):
        return isinstance(b, Tensor) and a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride()
    if isinstance(a, (tuple, list)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(_same_layout(x, y) for x, y in zip(a, b, strict=True))
    return True


def _copy_into(dst: object, src: object) -> None:
    """Copy every tensor of ``src`` into the tensor of ``dst`` at the same place. An expanded view (stride 0) is written through its base."""
    if isinstance(dst, Tensor):
        if any(st == 0 and sz > 1 for st, sz in zip(dst.stride(), dst.shape, strict=True)):
            dst, src = dst._base, src._base
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)):
        for x, y in zip(dst, src, strict=True):
            _copy_into(x, y)


class APNovoDenoiser(BackendModule):
    """``Denoiser`` of upstream: ``forward(DenoiserInput) -> DenoiserOutput``.

    Backends: ``pytorch`` (the reference: the generic network, or after :meth:`prepare` the fused-weight math in plain torch ops) and ``cuda``
    (after :meth:`prepare`: the fused weights with the engine's step kernels, ``kernels/apnovo_step``, for the modulation, SwiGLU and attention of each
    block; the GEMMs are cuBLAS / cuBLASLt calls). Neither compiles anything in-process."""

    # history: docs/version_history/modules.apnovo.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 3}

    def __init__(self, cfg: APNovoConfig | None = None, *, backend: str = "pytorch") -> None:
        super().__init__()
        cfg = cfg or APNovoConfig()
        self.cfg = cfg
        self.set_backend(backend)
        c, p, s = cfg.channel, cfg.pair_channel, cfg.seq_channel
        rel = 2 * cfg.max_relative_idx + 2
        # ConditioningEmbedding
        self.pair_ln, self.pair_in, self.pair_mlp = LN(rel + 30), Dense(rel + 30, p), _ResMLP(p)
        self.f1d_ln, self.f1d_in = LN(537), Dense(537, s)
        self.noise_ln, self.noise_in, self.single_mlp = LN(512), Dense(512, s), _ResMLP(s)
        # Denoiser body
        self.in_proj = Dense(870, c)
        self.noise_ln2, self.noise_proj = LN(512), Dense(512, c)
        # UnindexedMotifConditioningEmbedding
        self.u_f1d_ln, self.u_f1d_in, self.u_single_mlp = LN(212), Dense(212, s), _ResMLP(s)
        self.u_pair_ln, self.u_pair_in, self.u_pair_mlp = LN(18), Dense(18, p), _ResMLP(p)
        self.keys_proj = Dense(323, c)
        self.transformer = Transformer(cfg)
        self.final_ln = LN(c)
        self.aatype_head, self.motif_head = Dense(c, NUM_TOKENS), Dense(c, 2)
        self.f_theta, self.skip = Dense(c, ATOMS * 3), Dense(c, ATOMS)
        self.coords_unc, self.seq_unc = Dense(512, 1), Dense(512, 1)
        lower = torch.linspace(0.2, 1.5, 15, dtype=torch.float64).float() ** 2
        self._fast = None
        self._static: _StaticKeys | None = None
        self._engine = None
        self.register_buffer("dgram_edges", torch.cat([lower, lower.new_tensor([1e8])]), persistent=False)
        self.register_buffer("hyb_range", torch.arange(3), persistent=False)
        self.register_buffer("fourier_w", torch.tensor(cfg.fourier_weight or [0.0] * 256), persistent=False)
        self.register_buffer("fourier_b", torch.tensor(cfg.fourier_bias or [0.0] * 256), persistent=False)
        for name in (
            "pair_in",
            "f1d_in",
            "noise_in",
            "in_proj",
            "noise_proj",
            "u_f1d_in",
            "u_pair_in",
            "keys_proj",
            "f_theta",
            "skip",
            "coords_unc",
            "seq_unc",
        ):
            getattr(self, name).highest = True  # upstream's precision='highest' layers
        for module in self.modules():
            if isinstance(module, Dense):
                module.tf32 = cfg.tf32

    # -- features -----------------------------------------------------------------------------------------------------------------------
    def _relative(self, res: Tensor, chain: Tensor, dtype: torch.dtype) -> Tensor:
        m = self.cfg.max_relative_idx
        same = chain[..., :, None] == chain[..., None, :]
        off = res[..., :, None] - res[..., None, :]
        final = torch.where(same, (off + m).clamp(0, 2 * m), torch.full_like(off, 2 * m + 1))
        return F.one_hot(final, 2 * m + 2).to(dtype)

    def _noise_embedding(self, t_struct: Tensor, t_seq: Tensor) -> Tensor:
        x = 0.25 * torch.log(t_struct / self.cfg.sigma_data)
        four = torch.cos(2 * math.pi * (x[:, None] * self.fourier_w + self.fourier_b))
        half = 128
        e = math.log(10000) / (half - 1)
        emb = (t_seq[:, None] * 1000) * torch.exp(-e * torch.arange(half, device=t_seq.device, dtype=t_seq.dtype))
        return torch.cat([four, torch.cos(emb), torch.sin(emb)], dim=-1)

    def _embed(self, x: DenoiserInput, engine: bool = False, static: tuple | None = None):
        """The conditioning embeddings. ``engine``: the two pair streams are not built; ``pair_cond`` / ``upair`` are then the inputs of the engine kernel that builds them
        and their attention logits in one launch (``(centre of the noised coordinates, centre of the self-conditioning, sequence mask, residue index, chain)``)."""
        cfg = self.cfg
        sd = cfg.sigma_data
        B, L = x.aatype.shape
        dt = x.atom_positions.dtype
        mask = x.atom_mask.to(dt)
        sigma = x.t_struct.to(dt)
        c_in = (1 / torch.sqrt(sd**2 + sigma**2)).view(B, 1, 1, 1)
        coords = c_in * (x.atom_positions * mask[..., None])
        self_cond = x.self_cond_positions
        crop = x.crop_cond_positions / sd
        seq_mask = (mask.sum(-1) > 0).to(dt)
        pair_mask = seq_mask[:, :, None] * seq_mask[:, None, :]

        # ConditioningEmbedding
        if engine:
            pair_cond = (
                _residue_centre(coords, mask)[0],
                _residue_centre(self_cond / sd, mask)[0],
                seq_mask,
                x.residue_index,
                x.chain_index,
            )
        else:
            rel = torch.cat(
                [
                    self._relative(x.residue_index, x.chain_index, dt),
                    _masked_dgram(coords, mask, self.dgram_edges),
                    _masked_dgram(self_cond / sd, mask, self.dgram_edges),
                ],
                dim=-1,
            )
            rel = rel * pair_mask[..., None]
            pair_cond = self.pair_mlp(self.pair_in(self.pair_ln(rel)))
        sc_aatype = x.self_cond_aatype if x.self_cond_aatype is not None else torch.zeros(B, L, NUM_TOKENS, device=mask.device, dtype=dt)
        crop_1h = F.one_hot(x.crop_cond_aatype, NUM_TOKENS).to(dt) * x.fixed_seq_mask.to(dt)[..., None]
        f1d = (
            torch.cat(
                [
                    mask,
                    F.one_hot(x.aatype, NUM_TOKENS).to(dt),
                    sc_aatype,
                    crop_1h,
                    x.fixed_atom_mask.to(dt),
                    _centred_flat(coords, mask),
                    _centred_flat(self_cond, mask),
                    x.ligand_charge.to(dt)[..., None],
                    F.one_hot(x.ligand_hybridization.clamp_min(-1) + 1, 9)[..., 1:].to(dt),  # one_hot(-1) is all zeros
                    torch.zeros_like(mask),
                ],
                dim=-1,
            )
            * seq_mask[..., None]
        )
        noise = self._noise_embedding(x.t_struct.to(dt), x.t_seq.to(dt))
        single = self.f1d_in(self.f1d_ln(f1d)) + self.noise_in(self.noise_ln(noise))[:, None]
        single = self.single_mlp(single)

        # input projection
        act = torch.cat([coords.flatten(2), self_cond.flatten(2), crop.flatten(2), f1d], dim=-1)
        act = self.in_proj(act) + self.noise_proj(self.noise_ln2(noise))[:, None]

        usingle, upair, useq, keys = static if static is not None else self._embed_unindexed(x, engine)

        return act, keys, single, usingle, pair_cond, upair, x.sequence_mask.to(dt), useq, coords, mask, noise

    def _embed_unindexed(self, x: DenoiserInput, engine: bool):
        """The unindexed-motif part of the embedding: it depends on the motif rows only, never on the noised state, so it is the same at every step of a sample."""
        sd = self.cfg.sigma_data
        dt = x.atom_positions.dtype
        # UnindexedMotifConditioningEmbedding
        um = x.unindexed_atom_mask.to(dt)
        upos = x.unindexed_positions / sd
        u1h = F.one_hot(x.unindexed_aatype, NUM_PROTEIN_TOKENS + NUM_LIGAND_TOKENS).to(dt) * x.unindexed_aatype_mask.to(dt)[..., None]
        uf1d = torch.cat([um, u1h, _centred_flat(upos, um)], dim=-1)
        useq = (um.sum(-1) > 0).to(dt)
        usingle = self.u_single_mlp(self.u_f1d_in(self.u_f1d_ln(uf1d))) * useq[..., None]
        if engine:
            upair = (_residue_centre(upos, um)[0], None, useq, x.unindexed_res_id, x.unindexed_chain)
        else:
            same = x.unindexed_chain[:, :, None] == x.unindexed_chain[:, None, :]
            off = x.unindexed_res_id[:, :, None] - x.unindexed_res_id[:, None, :]
            neigh = ((off[..., None] + 1) == self.hyb_range).to(dt)  # one_hot(offset + 1, 3): offsets outside {-1, 0, 1} are all zeros
            neigh = neigh * same[..., None]
            upair_mask = useq[:, :, None] * useq[:, None, :]
            urel = torch.cat([neigh, _masked_dgram(upos, um, self.dgram_edges)], dim=-1) * upair_mask[..., None]
            upair = self.u_pair_mlp(self.u_pair_in(self.u_pair_ln(urel))) * upair_mask[..., None]
        keys = self.keys_proj(torch.cat([upos.flatten(2), uf1d], dim=-1)) * useq[..., None]
        return usingle, upair, useq, keys

    def _head(self, act: Tensor, coords: Tensor, mask: Tensor, noise: Tensor) -> DenoiserOutput:
        sd = self.cfg.sigma_data
        B, L = act.shape[:2]
        act = self.final_ln(act)
        logits = self.aatype_head(act)
        motif = self.motif_head(act)
        f_theta = self.f_theta(act).view(B, L, ATOMS, 3)
        c_skip = torch.sigmoid(self.skip(act)).unsqueeze(-1)
        denoised = (c_skip * coords + (1 - c_skip) * f_theta) * sd * mask[..., None]
        return denoised, logits, motif, self.coords_unc(noise), self.seq_unc(noise)

    # -- forward -------------------------------------------------------------------------------------------------------------------------
    def _forward_pytorch(self, x: DenoiserInput) -> DenoiserOutput:
        if self._fast is not None:
            return self._forward_fast(x)
        act, keys, single, usingle, pair_cond, upair, qmask, useq, coords, mask, noise = self._embed(x)
        act = self.transformer(act, keys, qmask, useq, single, usingle, pair_cond, upair)
        return DenoiserOutput(*self._head(act, coords, mask, noise))

    # -- prepared path: folded / fused weights, one SDPA per attention, TF32 only where upstream's default precision applies ------------------
    @torch.no_grad()
    def prepare(self, *, compile: bool = False, backend: str | None = None) -> APNovoDenoiser:
        """Build the fused inference weights (``backend``: select it too). ``compile`` (``torch.compile`` of the regions, Inductor-Triton) is an
        experiment on the ``pytorch`` backend only, never the production path. Leaves the parameters untouched, so the generic path (:meth:`forward`
        before ``prepare``, used for the fp64 reference) stays available on another instance."""
        if backend is not None:
            self.set_backend(backend)
        cfg = self.cfg
        for module in self.modules():
            if isinstance(module, Dense):
                module.strict = True  # no TF32 flag juggling inside compiled regions: the regions are bracketed from outside
        folded = [_fold_block(b, cfg) for b in self.transformer.blocks]
        qs = [f[0] for f in folded]
        ks = [f[1] for f in folded]
        stack = lambda i, src: torch.stack([s[i] for s in src]).contiguous()
        shared = (
            stack(0, qs).transpose(1, 2).contiguous(), stack(1, qs)[:, None, :].contiguous(),  # [NB, 192, 3072], [NB, 1, 3072]
            torch.cat([k[0] for k in ks]).contiguous(), torch.cat([k[1] for k in ks]).contiguous(),
            stack(2, ks), stack(3, ks), stack(4, ks), stack(5, ks), stack(6, ks),
        )  # fmt: skip
        blocks = [q[2:] for q in qs]
        embed = self._embed_fast
        pre = _pre
        body = _fast_block
        head = self._head
        if compile:
            embed = torch.compile(embed, fullgraph=True, dynamic=False)
            pre = torch.compile(pre, fullgraph=True, dynamic=False)
            body = torch.compile(body, fullgraph=True, dynamic=False)
            head = torch.compile(head, fullgraph=True, dynamic=False)
        self._fast = (embed, pre, body, head, shared, blocks)
        self._engine = self._build_engine()
        return self

    def _embed_fast(self, x: DenoiserInput):
        act, keys, single, usingle, pair_cond, upair, qmask, useq, coords, mask, noise = self._embed(x)
        tr = self.transformer
        pa = tr.pair_input_layer_norm(pair_cond, single)
        ka = tr.keys_pair_input_layer_norm(upair, usingle)
        dt = torch.bfloat16 if self.cfg.use_bf16 else pa.dtype
        low = torch.finfo(dt).min
        pl = tr.pair_logits_projection(pa).permute(0, 3, 1, 2).to(dt)
        kl = tr.keys_pair_logits_projection(ka).permute(0, 3, 1, 2).to(dt)
        # the key mask folded into the logit bias: a masked key takes the dtype's lowest value, as upstream's ``where`` does
        pl = (
            pl + torch.where(qmask > 0, 0.0, low).to(dt)[:, None, None, :]
        ).contiguous()  # row-major: the fused attention kernels need a unit last stride
        kl = (kl + torch.where(useq > 0, 0.0, low).to(dt)[:, None, None, :]).contiguous()
        heads, length, k = self.cfg.heads, act.shape[1], keys.shape[1]
        cb = torch.where(useq > 0, 0.0, low).to(dt)[:, None, None, :].expand(-1, heads, length, k).contiguous()
        return act, keys, _ln(single, None, None), _ln(usingle, None, None), pl, kl, cb, coords, mask, noise

    def _build_engine(self) -> tuple:
        """What the cuda backend's embedding needs besides the fused block weights: the packed parameters of the two pair streams (``kernels/apnovo_step``
        ``pair_logits``) and the adaptive-LayerNorm conditioning weights of both, split into scale / bias GEMMs."""
        tr, cfg = self.transformer, self.cfg
        edges = self.dgram_edges.float()

        def pack(ln: LN, dense: Dense, mlp: _ResMLP, logits: Dense) -> Tensor:
            w, b = dense.weights.float(), dense.bias.float()
            table = ln.scale.float()[:, None] * w
            parts = [table.reshape(-1), table.sum(0), ln.bias.float() @ w + b]
            for n, u, d in zip(mlp.norms, mlp.up, mlp.down, strict=True):
                parts += [
                    n.scale.float(),
                    n.bias.float(),
                    u.weights.float().reshape(-1),
                    u.bias.float(),
                    d.weights.float().reshape(-1),
                    d.bias.float(),
                ]
            parts += [logits.weights.float().reshape(-1), logits.bias.float(), edges[:-1], edges[1:]]
            return torch.cat(parts).contiguous()

        def split(ada: AdaLN) -> tuple[Tensor, Tensor, Tensor, Tensor]:
            w, b = _fold_ada(ada)  # [cond, 2c], [2c]
            c = cfg.pair_channel
            return w[:, :c].t().contiguous(), b[:c].contiguous(), w[:, c:].t().contiguous(), b[c:].contiguous()

        return (
            pack(self.pair_ln, self.pair_in, self.pair_mlp, tr.pair_logits_projection),
            pack(self.u_pair_ln, self.u_pair_in, self.u_pair_mlp, tr.keys_pair_logits_projection),
            split(tr.pair_input_layer_norm),
            split(tr.keys_pair_input_layer_norm),
        )

    def _embed_engine(self, x: DenoiserInput, st: _StaticKeys | None = None):
        """:meth:`_embed_fast` with the two pair streams and their attention logits built by one engine kernel each. ``st``: the motif-rows side, built once
        (:meth:`bind_static`); the per-step work is then the query side only."""
        from foldjet_engine.kernels import apnovo_step as K

        act, keys, single, usingle, pair, upair, qmask, useq, coords, mask, noise = self._embed(x, engine=True, static=None if st is None else st.unindexed)
        p_pair, p_upair, (qsw, qsb, qbw, qbb), (ksw, ksb, kbw, kbb) = self._engine
        qhat = _ln(single, None, None)
        c1, c2, seq_mask, res, chain = pair
        m = self.cfg.max_relative_idx
        pl = K.pair_logits(
            0, res, chain, c1.contiguous(), c2.contiguous(), seq_mask, qmask, p_pair, F.linear(qhat, qsw, qsb), F.linear(qhat, qbw, qbb), m
        )
        if st is not None:
            return act, keys, qhat, st.khat, pl, st.kl, st.cb, coords, mask, noise
        khat = _ln(usingle, None, None)
        uc, _, _, ures, uchain = upair
        kl = K.pair_logits(
            1, ures, uchain, uc.contiguous(), uc.contiguous(), useq, useq, p_upair, F.linear(khat, ksw, ksb), F.linear(khat, kbw, kbb), m
        )
        low = torch.finfo(torch.bfloat16).min
        heads, length, k = self.cfg.heads, act.shape[1], keys.shape[1]
        cb = (
            torch.where(useq > 0, 0.0, low).to(torch.bfloat16)[:, None, None, :].expand(-1, heads, length, k)
        )  # stride 0 over heads and rows: no copy
        return act, keys, qhat, khat, pl, kl, cb, coords, mask, noise

    @staticmethod
    def _static_signature(x: DenoiserInput) -> tuple:
        ts = (x.unindexed_positions, x.unindexed_atom_mask, x.unindexed_aatype, x.unindexed_aatype_mask, x.unindexed_res_id, x.unindexed_chain)
        return tuple((t.data_ptr(), t._version, tuple(t.shape)) for t in ts)

    @torch.no_grad()
    def bind_static(self, x: DenoiserInput | None) -> _StaticKeys | None:
        """Build, once, what depends on the unindexed-motif rows of ``x`` only (their embedding, pair logits and the keys / values of every block's
        cross-attention) and serve it to every later forward whose motif tensors are the same objects with the same contents; ``None`` unbinds. The
        sampler calls it once per batch of designs, so the 1000 steps do not recompute it. Cuda backend only.

        The model holds one such motif side (the slot of the forward). Returns it (``None`` when unbound or unsupported): a caller that prepares the next
        batch's side beside a running one keeps the returned object, puts it back with :meth:`use_static` before the forwards that read it, and copies it
        into an older one's memory with :meth:`rebind_static`."""
        self._static = None
        if x is None or self._supports_cuda(x) is not None:
            return None
        previous, _ENGINE_LN[0] = _ENGINE_LN[0], True
        try:
            with _blas(self.cfg.cublaslt):
                self._static = self._build_static(x)
        finally:
            _ENGINE_LN[0] = previous
        return self._static

    def use_static(self, bound: _StaticKeys | None) -> None:
        """Make ``bound`` (what :meth:`bind_static` returned, or ``None``) the motif side the forwards serve: it matches a forward whose motif tensors are the ones it was signed for."""
        self._static = bound

    def rebind_static(self, bound: _StaticKeys, source: _StaticKeys, x: DenoiserInput) -> None:
        """Replace ``bound``'s contents by ``source``'s (another batch's motif side, built by :meth:`bind_static`) **in place**, and sign it for the motif
        tensors of ``x`` (the ones the forwards that read ``bound``'s memory are called with, e.g. a captured CUDA graph's inputs, which the caller has
        overwritten with the new batch's already). ``bound`` and ``source`` must be :meth:`_StaticKeys.compatible` (``ValueError`` otherwise)."""
        if not bound.compatible(source):
            msg = "rebind_static: the motif sides differ in structure, shape, dtype or stride"
            raise ValueError(msg)
        bound.copy_from(source)
        bound.sig = self._static_signature(x)

    def _build_static(self, x: DenoiserInput) -> _StaticKeys:
        cfg = self.cfg
        unindexed = self._embed_unindexed(x, True)
        usingle, upair, useq, keys = unindexed
        from foldjet_engine.kernels import apnovo_step as K

        _, _, _, (ksw, ksb, kbw, kbb) = self._engine
        _, p_upair, _, _ = self._engine
        with _tf32(False):
            khat = _ln(usingle, None, None)
            uc, _, _, ures, uchain = upair
            kl = K.pair_logits(
                1, ures, uchain, uc.contiguous(), uc.contiguous(), useq, useq, p_upair, F.linear(khat, ksw, ksb), F.linear(khat, kbw, kbb), cfg.max_relative_idx
            )
            low = torch.finfo(torch.bfloat16).min
            heads, k = cfg.heads, keys.shape[1]
            length = x.aatype.shape[1]
            cb = torch.where(useq > 0, 0.0, low).to(torch.bfloat16)[:, None, None, :].expand(-1, heads, length, k)
        shared = self._fast[4]
        with _tf32(cfg.tf32):
            kv = _keys_all(keys, khat, kl, shared[2:], cfg.attn_dim**-0.5, kl.dtype, cfg.heads, cfg.attn_dim)
        return _StaticKeys(self._static_signature(x), unindexed, khat, kl, cb, kv)

    def _forward_fast(self, x: DenoiserInput) -> DenoiserOutput:
        with _blas(self.cfg.cublaslt):
            return self._forward_fast_blas(x)

    def _forward_fast_blas(self, x: DenoiserInput) -> DenoiserOutput:
        embed, pre, body, head, shared, blocks = self._fast
        with _tf32(False):
            act, keys, qhat, khat, pl, kl, cb, coords, mask, noise = embed(x)
        scale = self.cfg.attn_dim**-0.5
        dt = pl.dtype
        with _tf32(self.cfg.tf32):
            mq, kv = pre(qhat, khat, keys, kl, shared, scale, dt)
            for b, w in enumerate(blocks):
                act = body(act, mq[b], kv[b], pl, cb, w, scale)
        with _tf32(False):
            return DenoiserOutput(*head(act, coords, mask, noise))

    # -- cuda backend -----------------------------------------------------------------------------------------------------------------------
    def _supports_cuda(self, x: DenoiserInput) -> str | None:
        cfg = self.cfg
        if self._fast is None:
            return "prepare() has not built the fused weights"
        if not x.atom_positions.is_cuda or x.atom_positions.dtype != torch.float32:
            return "CUDA fp32 inputs only"
        if (reason := card_reason(x.atom_positions.device)) is not None:
            return reason
        if not cfg.use_bf16 or cfg.attn_dim != 32 or cfg.channel != 512 or cfg.seq_channel % 4:
            return "bf16 attention with head dim 32 and channel 512 only"
        return None

    def _forward_cuda(self, x: DenoiserInput) -> DenoiserOutput:
        previous, _ENGINE_LN[0] = _ENGINE_LN[0], True
        try:
            with _blas(self.cfg.cublaslt):
                return self._run_cuda(x)
        finally:
            _ENGINE_LN[0] = previous

    def _run_cuda(self, x: DenoiserInput) -> DenoiserOutput:
        _, pre, _, head, shared, blocks = self._fast
        cfg = self.cfg
        st = self._static if self._static is not None and self._static.sig == self._static_signature(x) else None
        with _tf32(False):
            act, keys, qhat, khat, pl, kl, cb, coords, mask, noise = self._embed_engine(x, st)
        B, L, C = act.shape
        scale = cfg.attn_dim**-0.5
        act2d = act.reshape(B * L, C).contiguous()
        delta = None
        with _tf32(cfg.tf32):
            mode = _MQ_MODE[0]
            if mode == 0:
                if st is None:
                    mq, kv = pre(qhat, khat, keys, kl, shared, scale, pl.dtype)
                else:  # the motif rows' side was built once
                    mq, kv = torch.baddbmm(shared[1], qhat.reshape(1, B * L, qhat.shape[-1]).expand(shared[0].shape[0], -1, -1), shared[0]), st.kv
            else:
                kv = _keys_all(keys, khat, kl, shared[2:], scale, pl.dtype) if st is None else st.kv
                q2 = qhat.reshape(B * L, qhat.shape[-1])
                mq = None
                if mode == 3:  # one batched GEMM, no C input (the bias is added inside the modulation kernels)
                    mq = torch.bmm(q2.expand(shared[0].shape[0], -1, -1), shared[0])
                if mode == 1:
                    mq = torch.empty((shared[0].shape[0], B * L, shared[0].shape[-1]), device=act.device, dtype=torch.float32)
                    for b in range(mq.shape[0]):
                        torch.addmm(shared[1][b, 0], q2, shared[0][b], out=mq[b])
            for b, w in enumerate(blocks):
                mqb = mq[b] if mq is not None else torch.addmm(shared[1][b, 0], q2, shared[0][b])
                delta = _cuda_block(act2d, delta, mqb, kv[b], pl, cb, w, scale, (B, L, cfg.heads, cfg.attn_dim), shared[1][b, 0] if mode == 3 else None)
        if delta is not None:
            act2d.add_(delta)
        with _tf32(False):
            return DenoiserOutput(*head(act2d.view(B, L, C), coords, mask, noise))


#: more rows (B x L) than this: the attention runs on cuDNN's flash SDPA with the engine's layout and gate kernels around it; below it, the engine's
#: one-launch attention (a few rows leave the flash kernel's tiles mostly empty)
_ENGINE_ATTN_MAX_ROWS = 512
#: the self-attention launch of the engine kernel: tensor cores (``attn_tc_k``) or the CUDA-core kernel (the A/B of ``tools/design_measure``)
_TC_ATTN = [1]
#: How the conditioning modulation of the blocks is made (cuda backend; default 3): 0 one batched GEMM over all blocks with the bias as the GEMM's C input (``baddbmm``: PyTorch first
#: copies the broadcast bias into a [NB, B L, 3072] fp32 buffer, then the GEMM reads and rewrites it); 1 one GEMM per block into that buffer, the bias in the
#: cuBLAS epilogue (no copy); 3 one batched GEMM without bias, the bias added inside the three modulation kernels of a block (``mod_ln_bias``); 2 each block's GEMM just before its use (the 20 MB stay in L2 for the three modulation kernels). Same fp32 sums as 0 (fl(acc + bias)).
_MQ_MODE = [3]


def _attend_self(p: Tensor, pl: Tensor, scale: float) -> Tensor:
    """``p [B, L, 4, H, D]`` (q, k, v, gate) -> the gated attention ``[B, L, H * D]``."""
    from foldjet_engine.kernels import apnovo_step as K

    if p.shape[0] * p.shape[1] <= _ENGINE_ATTN_MAX_ROWS:
        return K.attn_self(p, pl, scale, _TC_ATTN[0])
    q, k, v = K.split_heads(p, 3).unbind(0)
    return K.gate_merge(F.scaled_dot_product_attention(q, k, v, attn_mask=pl, scale=scale).contiguous(), p, 3)


def _attend_cross(p: Tensor, kv: Tensor, cb: Tensor, scale: float) -> Tensor:
    """``p [B, L, 2, H, D]`` (q, gate), ``kv [2, B, H, K, D]`` -> ``[B, L, H * D]``."""
    from foldjet_engine.kernels import apnovo_step as K

    if p.shape[0] * p.shape[1] <= _ENGINE_ATTN_MAX_ROWS:
        return K.attn_cross(p, kv, cb, scale)
    q = K.split_heads(p, 1)[0]
    return K.gate_merge(F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=cb, scale=scale).contiguous(), p, 1)


def _cuda_block(
    act2d: Tensor, delta: Tensor | None, mq: Tensor, kv: Tensor, pl: Tensor, cb: Tensor, w, scale: float, shape: tuple[int, int, int], bias: Tensor | None = None
):
    """One block on the engine kernels: ``act2d [R, C]`` is updated in place (the previous block's transition output ``delta`` is added by the first
    modulation kernel); returns this block's transition output, which the next block (or the head) adds. Same math as :func:`_fast_block`."""
    from foldjet_engine.kernels import apnovo_step as K

    s0w, s0b, s0o, s0ob, cqw, cqb, co, cob, t1w, t1b, t2w, t2b = w
    B, L, heads, dim = shape
    mod = K.mod_ln if bias is None else (lambda a, d, m, off: K.mod_ln_bias(a, d, m, bias, off))   # bias: the block's [3072] conditioning bias, not yet in mq
    h = mod(act2d, delta, mq, 0)
    p = F.linear(h, s0w, s0b).view(B, L, 4, heads, dim)
    d = F.linear(_attend_self(p, pl, scale).view(B * L, heads * dim), s0o, s0ob)
    h = mod(act2d, d, mq, 1024)
    p = F.linear(h, cqw, cqb).view(B, L, 2, heads, dim)
    d = F.linear(_attend_cross(p, kv, cb, scale).view(B * L, heads * dim), co, cob)
    h = mod(act2d, d, mq, 2048)
    return F.linear(K.swiglu(F.linear(h, t1w, t1b)), t2w, t2b)


def flax_names(model: APNovoDenoiser) -> dict[str, str]:
    """``{model parameter name: upstream Flax scope path}``; the upstream path is what the checkpoint stores."""
    m: dict[str, str] = {}

    def lin(mod: str, path: str, bias: bool = True) -> None:
        m[f"{mod}.weights"] = f"{path}/weights"
        if bias:
            m[f"{mod}.bias"] = f"{path}/bias"

    def ln(mod: str, path: str) -> None:
        m[f"{mod}.scale"] = f"{path}/scale"
        m[f"{mod}.bias"] = f"{path}/bias"

    def mlp(mod: str, path: str, ln0: int, lin0: int) -> None:
        for i in range(2):
            ln(f"{mod}.norms.{i}", f"{path}/_LayerNorm_{ln0 + i}")
            lin(f"{mod}.up.{i}", f"{path}/Linear_{lin0 + 2 * i}")
            lin(f"{mod}.down.{i}", f"{path}/Linear_{lin0 + 2 * i + 1}")

    ce, ue = "ConditioningEmbedding_0", "UnindexedMotifConditioningEmbedding_0"
    ln("pair_ln", f"{ce}/_LayerNorm_0")
    lin("pair_in", f"{ce}/Linear_0")
    mlp("pair_mlp", ce, 1, 1)
    ln("f1d_ln", f"{ce}/_LayerNorm_3")
    lin("f1d_in", f"{ce}/Linear_5")
    ln("noise_ln", f"{ce}/_LayerNorm_4")
    lin("noise_in", f"{ce}/Linear_6")
    mlp("single_mlp", ce, 5, 7)
    lin("in_proj", "Linear_0")
    ln("noise_ln2", "_LayerNorm_0")
    lin("noise_proj", "Linear_1")
    ln("u_f1d_ln", f"{ue}/_LayerNorm_0")
    lin("u_f1d_in", f"{ue}/Linear_0")
    mlp("u_single_mlp", ue, 1, 1)
    ln("u_pair_ln", f"{ue}/_LayerNorm_3")
    lin("u_pair_in", f"{ue}/Linear_5")
    mlp("u_pair_mlp", ue, 4, 6)
    lin("keys_proj", "Linear_2")
    ln("final_ln", "_LayerNorm_1")
    for i, name in enumerate(("aatype_head", "motif_head", "f_theta", "skip", "coords_unc", "seq_unc")):
        lin(name, f"Linear_{3 + i}")
    tw = "TransformerWithCrossAttention_0"

    def ada(mod: str, path: str, prefix: str) -> None:
        ln(f"{mod}.single_cond_layer_norm", f"{path}/{prefix}single_cond_layer_norm")
        lin(f"{mod}.single_cond_scale", f"{path}/{prefix}single_cond_scale")
        lin(f"{mod}.single_cond_bias", f"{path}/{prefix}single_cond_bias", bias=False)

    ada("transformer.pair_input_layer_norm", tw, "pair_input_layer_norm")
    ada("transformer.keys_pair_input_layer_norm", tw, "keys_pair_input_layer_norm")
    lin("transformer.pair_logits_projection", f"{tw}/pair_logits_projection")
    lin("transformer.keys_pair_logits_projection", f"{tw}/keys_pair_logits_projection")
    for b in range(model.cfg.blocks):
        bp = f"{tw}/CheckpointTransformerBlockWithCrossAttention_{b}"
        for sa in ("SelfAttention_0", "SelfAttention_1"):
            mod, path = f"transformer.blocks.{b}.{sa}", f"{bp}/{sa}"
            ada(f"{mod}.input_layer_norm", path, "input_layer_norm")
            for n, bias in (
                ("q_projection", True),
                ("k_projection", False),
                ("v_projection", False),
                ("gating_query", True),
                ("output_projection", True),
            ):
                lin(f"{mod}.{n}", f"{path}/{n}", bias)
        mod, path = f"transformer.blocks.{b}.CrossAttention_0", f"{bp}/CrossAttention_0"
        ada(f"{mod}.queries_layer_norm", path, "queries_layer_norm")
        ada(f"{mod}.keys_layer_norm", path, "keys_layer_norm")
        for n, bias in (
            ("q_projection", True),
            ("k_projection", False),
            ("v_projection", False),
            ("gating_query", True),
            ("output_projection", True),
        ):
            lin(f"{mod}.{n}", f"{path}/{n}", bias)
        mod, path = f"transformer.blocks.{b}.Transition_0", f"{bp}/Transition_0"
        ada(f"{mod}.input_layer_norm", path, "input_layer_norm")
        lin(f"{mod}.transition1", f"{path}/transition1")
        lin(f"{mod}.transition2", f"{path}/transition2")
    return m


def load_flax_params(model: APNovoDenoiser, flat: dict[str, Tensor], *, strict: bool = True) -> list[str]:
    """Copy ``{flax scope path: array}`` into ``model`` (shapes reshaped from upstream's multi-axis layouts). Returns the unused paths."""
    names = flax_names(model)
    state = dict(model.named_parameters())
    used: set[str] = set()
    for mine, theirs in names.items():
        if theirs not in flat:
            if strict:
                raise KeyError(f"checkpoint has no {theirs}")
            continue
        src = torch.as_tensor(flat[theirs])
        dst = state[mine]
        if src.numel() != dst.numel():
            raise ValueError(f"{theirs}: checkpoint {tuple(src.shape)} vs model {tuple(dst.shape)}")
        with torch.no_grad():
            dst.copy_(src.reshape(dst.shape).to(dst.dtype))
        used.add(theirs)
    missing = [n for n in state if n not in names]
    if missing:
        raise KeyError(f"parameters without an upstream name: {missing[:5]}")
    return sorted(set(flat) - used)


def compile_blocks(model: APNovoDenoiser, **kwargs) -> APNovoDenoiser:
    """``torch.compile`` each transformer block in place (fusing its layer norms / gates / residuals): fewer, larger kernels per step."""
    for block in model.transformer.blocks:
        block.compile(fullgraph=True, dynamic=False, **kwargs)
    return model


# ---- the prepared (fast) path ---------------------------------------------------------------------------------------------------------
def _fold_ada(ada: AdaLN) -> tuple[Tensor, Tensor]:
    """``sigmoid(scale(LN(c))) , bias(LN(c))`` as one GEMM on the un-affine normalised conditioning: the LN affine folded into the weights."""
    g, b = ada.single_cond_layer_norm.scale, ada.single_cond_layer_norm.bias
    ws, wb = ada.single_cond_scale.weights, ada.single_cond_bias.weights
    w = torch.cat([g[:, None] * ws, g[:, None] * wb], dim=1)
    bias = torch.cat([b @ ws + ada.single_cond_scale.bias, b @ wb], dim=0)
    return w, bias


def _cat_linear(mods: list[Dense], zero_bias: list[bool] | None = None) -> tuple[Tensor, Tensor]:
    w = torch.cat([m.weights for m in mods], dim=1)
    bias = torch.cat([m.bias if m.bias is not None else torch.zeros(m.weights.shape[1], device=w.device, dtype=w.dtype) for m in mods])
    return w.t().contiguous(), bias.contiguous()


def _fold_block(block: Block, cfg: APNovoConfig) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
    """``(query-side weights, key-side weights)`` of one block, fused and with the LN affine folded into the conditioning GEMMs."""
    sa0, sa1, ca, tr = block.SelfAttention_0, block.SelfAttention_1, block.CrossAttention_0, block.Transition_0
    q = [_fold_ada(a) for a in (sa0.input_layer_norm, ca.queries_layer_norm, tr.input_layer_norm)]
    k = [_fold_ada(a) for a in (sa1.input_layer_norm, ca.keys_layer_norm)]

    def stack(parts: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
        return torch.cat([p[0] for p in parts], dim=1).t().contiguous(), torch.cat([p[1] for p in parts]).contiguous()

    mq_w, mq_b = stack(q)
    mk_w, mk_b = stack(k)
    s0w, s0b = _cat_linear([sa0.q_projection, sa0.k_projection, sa0.v_projection, sa0.gating_query])
    s1w, s1b = _cat_linear([sa1.q_projection, sa1.k_projection, sa1.v_projection, sa1.gating_query])
    cqw, cqb = _cat_linear([ca.q_projection, ca.gating_query])
    ckw, _ = _cat_linear([ca.k_projection, ca.v_projection])
    queries = (
        mq_w, mq_b, s0w, s0b, sa0.output_projection.weights.t().contiguous(), sa0.output_projection.bias.contiguous(),
        cqw, cqb, ca.output_projection.weights.t().contiguous(), ca.output_projection.bias.contiguous(),
        tr.transition1.weights.t().contiguous(), tr.transition1.bias.contiguous(), tr.transition2.weights.t().contiguous(), tr.transition2.bias.contiguous(),
    )  # fmt: skip
    keys = (mk_w, mk_b, s1w, s1b, sa1.output_projection.weights.t().contiguous(), sa1.output_projection.bias.contiguous(), ckw)
    return queries, keys


def _sdpa(q: Tensor, k: Tensor, v: Tensor, bias: Tensor, scale: float) -> Tensor:
    """``q, k, v`` head-major ``[B, H, T, D]`` in the bias dtype; ``bias`` ``[B, H, T, t]`` (mask folded in). fp32 logits + softmax inside the kernel;
    returns ``[B, T, H, D]`` fp32."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=scale).transpose(1, 2).to(torch.float32)


def _mod(x: Tensor, m: Tensor, i: int) -> Tensor:
    h = _ln(x, None, None)
    return torch.sigmoid(m[..., i * 1024 : i * 1024 + 512]) * h + m[..., i * 1024 + 512 : (i + 1) * 1024]


def _keys_all(
    keys: Tensor, khat: Tensor, kl: Tensor, kw: tuple[Tensor, ...], scale: float, dt: torch.dtype, heads: int = 8, dim: int = 32
) -> Tensor:
    """Everything the unindexed-motif rows contribute to the cross-attention of EVERY block, in one batched pass: upstream passes the same ``keys`` to
    each block (a block's keys update is local to it), so the key side does not depend on the activations at all. Returns ``[NB, 2, B, H, K, D]`` (k, v)."""
    mk_w, mk_b, s1w, s1b, s1o, s1ob, ckw = (
        kw  # stacked over blocks: [NB*2048, 192], [NB*2048], [NB, 1024, 512], [NB, 1024], [NB, 512, 256], [NB, 512], [NB, 512, 512]
    )
    nb = s1w.shape[0]
    B, K, C = keys.shape
    m = F.linear(khat, mk_w, mk_b).view(B, K, nb, 2048)  # [B, K, NB, 2048]
    h = _ln(keys, None, None)  # [B, K, C]
    s = torch.sigmoid(m[..., 0:512]) * h[:, :, None] + m[..., 512:1024]  # [B, K, NB, C]
    qa = s.permute(2, 0, 1, 3).reshape(nb, B * K, C)
    p = torch.baddbmm(s1b[:, None, :], qa, s1w.transpose(1, 2)).view(nb, B, K, 4, heads, dim)
    q, k, v, g = (p[:, :, :, i] for i in range(4))  # [NB, B, K, H, D]
    q, k, v = q.to(dt), k.to(dt), v.to(dt)
    logits = torch.einsum("nbqhd,nbkhd->nbhqk", q.float(), k.float()) * scale + kl.float()[None]
    w = torch.softmax(logits, dim=-1)
    o = torch.einsum("nbhqk,nbkhd->nbqhd", w, v.float()).to(dt).float() * torch.sigmoid(g)
    keys_local = keys[None] + torch.baddbmm(s1ob[:, None, :], o.reshape(nb, B * K, heads * dim), s1o.transpose(1, 2)).view(nb, B, K, C)
    h2 = _ln(keys_local, None, None)
    s2 = torch.sigmoid(m[..., 1024:1536].permute(2, 0, 1, 3)) * h2 + m[..., 1536:2048].permute(2, 0, 1, 3)
    kv = torch.bmm(s2.reshape(nb, B * K, C), ckw.transpose(1, 2)).view(nb, B, K, 2, heads, dim)
    return kv.to(dt).permute(0, 3, 1, 4, 2, 5).contiguous()  # [NB, 2, B, H, K, D] head-major


def _fast_block(act, mq, kv, pl, cb, w, scale, heads: int = 8, dim: int = 32):
    """``mq`` ``[B, L, 3072]`` conditioning modulation of this block, ``kv`` ``[2, B, H, K, D]`` its keys/values from the motif rows."""
    s0w, s0b, s0o, s0ob, cqw, cqb, co, cob, t1w, t1b, t2w, t2b = w
    mq = mq.view(act.shape[0], act.shape[1], 3072)
    B, L, _ = act.shape
    p = F.linear(_mod(act, mq, 0), s0w, s0b).view(B, L, 4, heads, dim)
    dt = pl.dtype
    hm = (
        p.permute(2, 0, 3, 1, 4).to(dt).contiguous()
    )  # [4, B, H, L, D] head-major, one fused layout+cast kernel instead of one per operand and per SDPA
    g = p[:, :, 3]
    o = _sdpa(hm[0], hm[1], hm[2], pl, scale) * torch.sigmoid(g)
    act = act + F.linear(o.reshape(B, L, heads * dim), s0o, s0ob)
    p = F.linear(_mod(act, mq, 1), cqw, cqb).view(B, L, 2, heads, dim)
    q, g = p[:, :, 0].transpose(1, 2).to(dt).contiguous(), p[:, :, 1]
    o = _sdpa(q, kv[0], kv[1], cb, scale) * torch.sigmoid(g)
    act = act + F.linear(o.reshape(B, L, heads * dim), co, cob)
    a, b = F.linear(_mod(act, mq, 2), t1w, t1b).chunk(2, dim=-1)
    return act + F.linear(F.silu(a) * b, t2w, t2b)


def _pre(qhat, khat, keys, kl, shared, scale, dt):
    """Per-step work that does not depend on the activations: the conditioning modulation of every block and the motif rows' k/v of every block."""
    mq_w, mq_b, mk_w, mk_b, s1w, s1b, s1o, s1ob, ckw = shared
    nb = mq_w.shape[0]
    B, L, C = qhat.shape
    mq = torch.baddbmm(mq_b, qhat.reshape(1, B * L, C).expand(nb, -1, -1), mq_w)  # [NB, B*L, 3072]
    kv = _keys_all(keys, khat, kl, (mk_w, mk_b, s1w, s1b, s1o, s1ob, ckw), scale, dt)
    return mq, kv
