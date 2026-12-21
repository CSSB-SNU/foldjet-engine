"""ESM-IF1 (GVP-Transformer, ``esm_if1_gvp4_t16_142M_UR50``): a GVP-GNN over the backbone, a 16-layer Transformer encoder, and a 16-layer
Transformer decoder that writes the sequence left to right.

The model of Hsu et al., "Learning inverse folding from millions of predicted structures" (ICML 2022; https://github.com/facebookresearch/esm,
MIT, Copyright (c) Meta Platforms, Inc. and affiliates), with its parameter names, so the released checkpoint's ``model`` state dict loads
into :class:`ESMIF1` as it is. Notice and licence: ``licenses/THIRD_PARTY_NOTICES.md``.

``_forward_pytorch`` is the teacher-forced pass (the score of a sequence). Sampling uses :meth:`ESMIF1.encode`, :meth:`ESMIF1Decoder.cross_cache`
and :meth:`ESMIF1Decoder.step`: the encoder runs once, the cross-attention keys and values once, and every token is a single-position step on
a preallocated key/value cache indexed by a device-side position, so the step can be captured in a CUDA graph. Eval only (no dropout).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from foldjet_engine.kernels import esm_if1_step as fused_ops
from foldjet_engine.kernels._device import card_reason, card_supported
from foldjet_engine.modules.esm_if1 import gvp
from foldjet_engine.modules.esm_if1.alphabet import MASK, PAD, TOKENS
from foldjet_engine.modules.primitives import BackendModule

#: Attention backends: not cuDNN's. Its flash kernel splits the key axis in a run-dependent way, so the same inputs gave different bits from call to call
#: (and a bf16 decoder turns that into different sequences); flash / memory-efficient / math are bitwise reproducible.
_SDPA_BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``F.scaled_dot_product_attention`` on a reproducible backend."""
    with sdpa_kernel(_SDPA_BACKENDS):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def decode_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, blocked: torch.Tensor) -> torch.Tensor:
    """Attention of ONE query per row over a cache.

    ``q [N, H, 1, d]`` is already multiplied by ``d ** -0.5``, ``k, v [N, H, L, d]`` are the cache, ``blocked`` (True = may not attend) broadcasts to
    ``[N, H, 1, L]``:
    two batched GEMMs and a softmax in fp32 (the scores are rounded to the cache dtype first). A flash / memory-efficient kernel tiles ``q`` in blocks of 64
    rows and idles 63 of them here; this reads the cache once at full bandwidth, and every kernel is bitwise reproducible.
    """
    scores = torch.matmul(q, k.transpose(-1, -2)).masked_fill(blocked, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype), v)


@dataclass(frozen=True)
class ESMIF1Config:
    """Architecture; the defaults are the released 142M model."""

    embed_dim: int = 512
    layers: int = 16
    heads: int = 8
    ffn_dim: int = 2048
    vocabulary: int = len(TOKENS)
    top_k_neighbors: int = 30
    node_scalar: int = 1024
    node_vector: int = 256
    edge_scalar: int = 32
    edge_vector: int = 1
    gvp_layers: int = 4

    @classmethod
    def from_args(cls, args) -> ESMIF1Config:
        """From the checkpoint's ``args`` namespace (or a dict of it)."""
        a = args if isinstance(args, dict) else vars(args)
        if a["encoder_embed_dim"] != a["decoder_embed_dim"] or a["encoder_layers"] != a["decoder_layers"]:
            raise ValueError("ESMIF1 takes equal encoder / decoder widths and depths")
        return cls(
            embed_dim=a["encoder_embed_dim"],
            layers=a["encoder_layers"],
            heads=a["encoder_attention_heads"],
            ffn_dim=a["encoder_ffn_embed_dim"],
            top_k_neighbors=a["gvp_top_k_neighbors"],
            node_scalar=a["gvp_node_hidden_dim_scalar"],
            node_vector=a["gvp_node_hidden_dim_vector"],
            edge_scalar=a["gvp_edge_hidden_dim_scalar"],
            edge_vector=a["gvp_edge_hidden_dim_vector"],
            gvp_layers=a["gvp_num_encoder_layers"],
        )


def sinusoid_table(rows: int, dim: int) -> torch.Tensor:
    half = dim // 2
    scale = math.log(10000) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float) * -scale)
    emb = torch.arange(rows, dtype=torch.float).unsqueeze(1) * freq.unsqueeze(0)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1).view(rows, -1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros(rows, 1)], dim=1)
    emb[PAD, :] = 0
    return emb


class Positions(nn.Module):
    """``SinusoidalPositionalEmbedding(dim, padding_idx)``: position ``i`` of a non-pad token is row ``i + PAD + 1``, a pad token's is zero."""

    def __init__(self, dim: int, rows: int = 8192) -> None:
        super().__init__()
        self.register_buffer("table", sinusoid_table(rows, dim), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        index = torch.arange(length, device=tokens.device) + PAD + 1
        index = torch.where(tokens != PAD, index, torch.full_like(index, PAD))
        return self.table[index].to(self.table.dtype)

    def at(self, position: torch.Tensor) -> torch.Tensor:
        """Row of a (device) position index ``[]``: ``[1, dim]``."""
        return self.table.index_select(0, (position + PAD + 1).view(1))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kdim: int | None = None) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        kdim = kdim or dim
        self.k_proj = nn.Linear(kdim, dim)
        self.v_proj = nn.Linear(kdim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return query (already multiplied by ``head_dim ** -0.5``), key and value of a self-attention (``kdim == dim``) from one GEMM.

        The packed weight is made on the first call (and again if the weights were moved to another dtype / device since).
        """
        q, k, v = self.qkv_packed(x).chunk(3, dim=-1)
        return q, k, v

    def qkv_packed(self, x: torch.Tensor) -> torch.Tensor:
        """The packed ``[q * head_dim ** -0.5 | k | v]`` projection ``[..., 3 * dim]`` of one GEMM (see :meth:`qkv`)."""
        weight = self.q_proj.weight
        stamp = (weight.dtype, weight.device, weight.data_ptr(), self.k_proj.weight.data_ptr(), self.v_proj.weight.data_ptr())
        if getattr(self, "_packed_stamp", None) != stamp:
            scale = self.head_dim**-0.5  # the attention scale is folded into the query rows (exact when head_dim is a power of 4, 64 here)
            self._packed = (
                torch.cat([self.q_proj.weight * scale, self.k_proj.weight, self.v_proj.weight]),
                torch.cat([self.q_proj.bias * scale, self.k_proj.bias, self.v_proj.bias]),
            )
            self._packed_stamp = stamp
        return F.linear(x, *self._packed)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def merge(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = x.shape
        return x.transpose(1, 2).reshape(batch, length, -1)

    def forward(self, query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """``mask`` is boolean, True where a key may be attended; broadcastable to ``[B, H, Lq, Lk]``."""
        q, k, v = self.split(self.q_proj(query)), self.split(self.k_proj(key)), self.split(self.v_proj(key))
        return self.out_proj(self.merge(sdpa(q, k, v, mask)))


class EncoderLayer(nn.Module):
    def __init__(self, c: ESMIF1Config) -> None:
        super().__init__()
        self.self_attn = Attention(c.embed_dim, c.heads)
        self.self_attn_layer_norm = nn.LayerNorm(c.embed_dim)
        self.fc1 = nn.Linear(c.embed_dim, c.ffn_dim)
        self.fc2 = nn.Linear(c.ffn_dim, c.embed_dim)
        self.final_layer_norm = nn.LayerNorm(c.embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.self_attn_layer_norm(x)
        x = x + self.self_attn(h, h, mask)
        return x + self.fc2(F.relu(self.fc1(self.final_layer_norm(x))))


class ESMIF1Encoder(nn.Module):
    def __init__(self, c: ESMIF1Config, embed_tokens: nn.Embedding) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.embed_scale = math.sqrt(c.embed_dim)
        self.embed_positions = Positions(c.embed_dim)
        self.embed_gvp_input_features = nn.Linear(15, c.embed_dim)
        self.embed_confidence = nn.Linear(16, c.embed_dim)
        self.embed_dihedrals = gvp.DihedralFeatures(c.embed_dim)
        self.gvp_encoder = gvp.GVPEncoder(c.top_k_neighbors, c.node_scalar, c.node_vector, c.edge_scalar, c.edge_vector, c.gvp_layers)
        self.embed_gvp_output = nn.Linear(c.node_scalar + 3 * c.node_vector, c.embed_dim)
        self.layers = nn.ModuleList(EncoderLayer(c) for _ in range(c.layers))
        self.layer_norm = nn.LayerNorm(c.embed_dim)

    def forward(self, coords: torch.Tensor, padding_mask: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        """``coords [B, T, 3, 3]`` (NaN / inf where missing), ``padding_mask [B, T]`` (True = padding), ``confidence [B, T]`` -> ``[B, T, dim]``."""
        coord_mask = torch.all(torch.all(torch.isfinite(coords), dim=-1), dim=-1)
        coords = gvp.nan_to_num(coords)
        tokens = torch.where(
            padding_mask, torch.full_like(padding_mask, PAD, dtype=torch.long), torch.full_like(padding_mask, MASK, dtype=torch.long)
        )
        frames = gvp.rotation_frames(coords)
        with torch.autocast(
            "cuda", enabled=False
        ):  # the GVP stack runs once per backbone and keeps fp32 (bf16 there costs most of the accuracy)
            out_s, out_v = (
                self.gvp_encoder(coords.float(), coord_mask, padding_mask, confidence.float())
                if coords.dtype != torch.float64
                else self.gvp_encoder(coords, coord_mask, padding_mask, confidence)
            )
        gvp_out = self.embed_gvp_output(torch.cat([out_s, gvp.to_local(out_v, frames).flatten(-2, -1)], dim=-1))
        scalar, vector = gvp.node_features(coords, coord_mask, with_coord_mask=False)
        features = torch.cat([scalar, gvp.to_local(vector, frames).flatten(-2, -1)], dim=-1)
        x = (
            self.embed_tokens(tokens) * self.embed_scale
            + self.embed_dihedrals(coords)
            + gvp_out
            + self.embed_confidence(gvp.rbf(confidence, 0.0, 1.0))
            + self.embed_gvp_input_features(features)
        )
        x = x + self.embed_positions(tokens)
        x = x * (~padding_mask).unsqueeze(-1).to(x.dtype)
        mask = (~padding_mask)[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        return self.layer_norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, c: ESMIF1Config) -> None:
        super().__init__()
        self.self_attn = Attention(c.embed_dim, c.heads)
        self.self_attn_layer_norm = nn.LayerNorm(c.embed_dim)
        self.encoder_attn = Attention(c.embed_dim, c.heads, kdim=c.embed_dim)
        self.encoder_attn_layer_norm = nn.LayerNorm(c.embed_dim)
        self.fc1 = nn.Linear(c.embed_dim, c.ffn_dim)
        self.fc2 = nn.Linear(c.ffn_dim, c.embed_dim)
        self.final_layer_norm = nn.LayerNorm(c.embed_dim)


class ESMIF1Decoder(nn.Module):
    def __init__(self, c: ESMIF1Config, embed_tokens: nn.Embedding) -> None:
        super().__init__()
        self.config = c
        self.embed_tokens = embed_tokens
        self.embed_scale = math.sqrt(c.embed_dim)
        self.embed_positions = Positions(c.embed_dim)
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(c.layers))
        self.layer_norm = nn.LayerNorm(c.embed_dim)
        self.output_projection = nn.Linear(c.embed_dim, c.vocabulary, bias=False)
        self.step_op = ESMIF1DecoderStep(self)  # the decoding step as a BackendModule: pytorch (reference) or cuda (kernels/esm_if1_step)

    def forward(self, tokens: torch.Tensor, encoder_out: torch.Tensor, encoder_padding: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits ``[B, L, vocabulary]`` of ``tokens [B, L]`` (the ``<cath>`` token first) given ``encoder_out [B, T, dim]``."""
        length = tokens.shape[1]
        x = self.embed_scale * self.embed_tokens(tokens) + self.embed_positions(tokens)
        causal = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()
        self_mask = causal[None, None] & (tokens != PAD)[:, None, None, :]
        cross_mask = (~encoder_padding)[:, None, None, :]
        for layer in self.layers:
            h = layer.self_attn_layer_norm(x)
            x = x + layer.self_attn(h, h, self_mask)
            x = x + layer.encoder_attn(layer.encoder_attn_layer_norm(x), encoder_out, cross_mask)
            x = x + layer.fc2(F.relu(layer.fc1(layer.final_layer_norm(x))))
        return self.output_projection(self.layer_norm(x))

    def cross_cache(self, encoder_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of the encoder output in every layer, ``[layers, B, H, T, head_dim]`` each."""
        ks, vs = [], []
        for layer in self.layers:
            ks.append(layer.encoder_attn.split(layer.encoder_attn.k_proj(encoder_out)))
            vs.append(layer.encoder_attn.split(layer.encoder_attn.v_proj(encoder_out)))
        return torch.stack(ks), torch.stack(vs)

    def new_self_cache(self, rows: int, length: int, *, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        shape = (c.layers, rows, c.heads, length, c.embed_dim // c.heads)
        return torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device)

    def step(self, token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit: int | None = None) -> torch.Tensor:
        """One decoding step through :attr:`step_op` (the BackendModule: its selected backend runs it); see :meth:`_step` for the arguments."""
        return self.step_op(token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit)

    def _step(
        self,
        token: torch.Tensor,
        position: torch.Tensor,
        self_k: torch.Tensor,
        self_v: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        cross_mask: torch.Tensor,
        limit: int | None = None,
        *,
        fused: bool = False,
    ) -> torch.Tensor:
        """Logits ``[B, R, vocabulary]`` of the token after ``token [B, R]`` at device position ``position`` ``[]``.

        ``self_k`` / ``self_v`` ``[layers, B * R, H, Lmax, head_dim]`` receive this position's key and value in place and are read up to it;
        ``cross_k`` / ``cross_v`` ``[layers, B, H, T, head_dim]``, ``cross_mask [B, 1, 1, T]`` True for real encoder positions. The R rows of a
        backbone are R samples of it: they are the queries of the cross-attention (no copy of the keys per sample). ``limit`` (a Python int, at most
        ``Lmax``): only the first ``limit`` cache slots are read, for a caller that knows the position is below it (one graph per length block).
        """
        batch, rows = token.shape
        c = self.config
        x = self.embed_scale * self.embed_tokens(token.reshape(-1, 1)) + self.embed_positions.at(position).to(
            self.embed_tokens.weight.dtype
        )  # [B*R, 1, D]
        limit = self_k.shape[3] if limit is None else limit
        blocked = (torch.arange(limit, device=token.device) > position).view(1, 1, 1, -1)
        index = position.view(1)
        use_fused = fused
        use_attention = fused
        bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        delta = None  # the residual branch not yet added to x: the fused kernel adds it in the norm's launch

        def norm(layer_norm: nn.LayerNorm) -> torch.Tensor:
            nonlocal x, delta
            if use_fused:
                h, delta = fused_ops.add_layernorm(x, delta, layer_norm, out_bf16=bf16), None
                return h
            if delta is not None:
                x, delta = x + delta, None
            return layer_norm(x)

        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            h = norm(layer.self_attn_layer_norm)
            qkv = attn.qkv_packed(h)  # [B*R, 1, 3 * D]
            if use_attention and fused_ops.attention_usable(qkv, self_k, limit):
                # one launch: this position's k / v into the cache, then the query over the slots up to it (fp32 scores and softmax)
                delta = attn.out_proj(
                    fused_ops.decode_attention(qkv.view(batch * rows, -1), self_k[i], self_v[i], position, limit).view(batch * rows, 1, -1)
                )
            else:
                q, k, v = qkv.chunk(3, dim=-1)
                q = attn.split(q)
                self_k[i].index_copy_(2, index, attn.split(k).to(self_k.dtype))
                self_v[i].index_copy_(2, index, attn.split(v).to(self_v.dtype))
                o = decode_attention(q, self_k[i, :, :, :limit].to(q.dtype), self_v[i, :, :, :limit].to(q.dtype), blocked)
                delta = attn.out_proj(attn.merge(o))
            cross = layer.encoder_attn
            h = norm(layer.encoder_attn_layer_norm)  # [B*R, 1, D]
            qp = cross.q_proj(h.reshape(batch * rows, -1))  # [B*R, D]
            if use_attention and fused_ops.cross_attention_usable(qp, cross_k[i]) and cross_mask.is_contiguous():
                # one launch: the R rows of a backbone over its encoder keys (fp32 scores and softmax, the key mask read in place)
                delta = cross.out_proj(fused_ops.cross_attention(qp, cross_k[i], cross_v[i], cross_mask.view(batch, -1), rows).view(batch * rows, 1, -1))
            else:
                q = cross.split(qp.view(batch, rows, -1))  # [B, H, R, hd]
                o = sdpa(q, cross_k[i].to(q.dtype), cross_v[i].to(q.dtype), cross_mask)
                delta = cross.out_proj(cross.merge(o).reshape(batch * rows, 1, -1))
            delta = layer.fc2(F.relu(layer.fc1(norm(layer.final_layer_norm))))
        return self.output_projection(norm(self.layer_norm)).reshape(batch, rows, c.vocabulary)


class ESMIF1DecoderStep(BackendModule):
    """The decoding step of :class:`ESMIF1Decoder` (``forward(token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit)`` ->
    logits ``[B, R, vocabulary]``) as a backend module.

    ``pytorch``: the reference, plain torch ops (``F.linear``, ``nn.LayerNorm``, two batched GEMMs + softmax for the one-query self-attention,
    memory-efficient SDPA for the cross-attention). ``cuda``: the same step with the residual add + LayerNorm + cast of every norm as one launch
    and the cache write + one-query self-attention and the cross-attention as one launch per layer each (``kernels/esm_if1_step``, prebuilt for sm80 / sm90 / sm100; the
    GEMMs stay cuBLAS). The module has no parameters: it reads the decoder's (held by plain attribute, so the state dict is the decoder's own).
    """

    # history: docs/version_history/modules.esm_if1.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda": 2}  # the cross-attention of the step in one launch (kernels/esm_if1_step/cross_attention.cu)

    def __init__(self, decoder: ESMIF1Decoder, backend: str = "pytorch") -> None:
        super().__init__()
        object.__setattr__(self, "_decoder", decoder)  # not a child module: no cycle in modules() / state_dict()
        self.set_backend(backend)

    def _forward_pytorch(self, token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit=None):
        return self._decoder._step(token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit, fused=False)

    def _supports_cuda(self, token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit=None) -> str | None:
        if not token.is_cuda:
            return "the kernels run on CUDA tensors only"
        if (reason := card_reason(token.device)) is not None:
            return reason
        d = self._decoder
        if d.embed_tokens.weight.dtype != torch.float32 or d.layer_norm.weight.dtype != torch.float32:
            return "the residual stream and the LayerNorm affines must be fp32"
        if d.config.embed_dim % 4 or d.config.embed_dim > 1024:
            return f"embed_dim {d.config.embed_dim}: the add + LayerNorm launch takes a multiple of 4 up to 1024"
        if not (self_k.is_contiguous() and self_v.is_contiguous()):
            return "the key / value cache must be contiguous"
        return None

    def _forward_cuda(self, token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit=None):
        return self._decoder._step(token, position, self_k, self_v, cross_k, cross_v, cross_mask, limit, fused=True)


class ESMIF1(BackendModule):
    """The released inverse-folding model: ``forward(coords, padding_mask, confidence, tokens)`` returns teacher-forced logits ``[B, L, vocab]``."""

    # history: docs/version_history/modules.esm_if1.md
    version = 2  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch",)

    def __init__(self, config: ESMIF1Config | None = None) -> None:
        super().__init__()
        c = config or ESMIF1Config()
        self.config = c

        def embedding() -> nn.Embedding:
            emb = nn.Embedding(c.vocabulary, c.embed_dim, PAD)
            nn.init.normal_(emb.weight, mean=0, std=c.embed_dim**-0.5)
            nn.init.constant_(emb.weight[PAD], 0)
            return emb

        self.encoder = ESMIF1Encoder(c, embedding())
        self.decoder = ESMIF1Decoder(c, embedding())
        self.set_backend("pytorch")

    def encode(self, coords: torch.Tensor, padding_mask: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        return self.encoder(coords, padding_mask, confidence)

    def connect(self, device: torch.device | str | None = None) -> str:
        """Select the backend of the decoding step for the card: ``cuda`` where ``kernels/esm_if1_step`` has an image (sm80 / sm90 / sm100),
        else ``pytorch``. Returns the backend selected."""
        device = torch.device(device) if device is not None else self.decoder.embed_tokens.weight.device
        backend = "cuda" if device.type == "cuda" and card_supported(device) else "pytorch"
        self.decoder.step_op.set_backend(backend)
        for module in self.encoder.gvp_encoder.modules():  # the GVP aggregation as a segmented sum (kernels/esm_if1_step/segment_mean.cu) where the step is on cuda
            if isinstance(module, gvp.GVPConv):
                module.fused = backend == "cuda"
        return backend

    def _forward_pytorch(
        self, coords: torch.Tensor, padding_mask: torch.Tensor, confidence: torch.Tensor, tokens: torch.Tensor
    ) -> torch.Tensor:
        return self.decoder(tokens, self.encoder(coords, padding_mask, confidence), padding_mask)
