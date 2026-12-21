"""Parts of the ESM3 trunk (EvolutionaryScale ESM3 open small, https://github.com/evolutionaryscale/esm; re-implemented, notice in
``licenses/THIRD_PARTY_NOTICES.md``): :class:`RotaryQK` (the rotary embedding of the query and the key) and :class:`SwiGLUGate` (``silu(gate) * up`` of the
SwiGLU feed-forward) and :class:`GeometricAttentionCore` (the attention core of the geometric attention). All have no parameters; the projections and LayerNorms around them stay with the caller (GEMMs: cuBLASLt, LayerNorm: the
engine's :class:`~foldjet_engine.modules.norm.LayerNorm`).

Each is a :class:`~foldjet_engine.modules.primitives.BackendModule`; ``_forward_pytorch`` is the reference (the torch statements of the release), the
``cuda`` backend (``kernels/esm3_trunk``, prebuilt for sm80 / sm90 / sm100) is one launch each; RotaryQK and SwiGLUGate reproduce the reference bit for bit, GeometricAttentionCore (online softmax) to fp32 rounding.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
import torch.nn.functional as F

from foldjet_engine.kernels import esm3_trunk as ops
from foldjet_engine.kernels._device import card_reason
from foldjet_engine.modules.primitives import BackendModule, key_mask, random_input, stream_shape, wide


def rotary_tables(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cos, sin)`` ``[length, head_dim]`` (fp32), the half-split layout of the release."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
    cos, sin = freqs.cos(), freqs.sin()
    return torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)


def _rotate(x: torch.Tensor, n_heads: int, d_head: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The rotary embedding of ``x [B, L, n_heads * d_head]`` -> ``[B, L, n_heads, d_head]`` (computed in the "at least fp32" dtype, rounded once)."""
    batch, length, _ = x.shape
    x = x.reshape(batch, length, n_heads, d_head)
    w = wide(x, cos)
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat([-second, first], dim=-1)
    out = x.to(w) * cos.to(w)[:, None, :] + rotated.to(w) * sin.to(w)[:, None, :]
    return out.to(x.dtype)


class RotaryQK(BackendModule):
    """Rotary embedding (half-split layout) of the query and the key of the ESM3 attention::

        out = x * cos + cat(-x[..., D/2:], x[..., :D/2]) * sin       # per head, fp32, rounded once to the input dtype

    ``forward(query, key, cos, sin)``: ``query`` / ``key`` ``[B, L, n_heads * d_head]`` (after the q / k LayerNorms, or a column block of the
    packed projection), ``cos`` / ``sin`` ``[L, d_head]`` fp32 (:func:`rotary_tables`). Returns both as ``[B, L, n_heads, d_head]``.

    ``"cuda"``: one launch for both (``kernels/esm3_trunk``); bf16 activations, no autograd.
    """

    # history: docs/version_history/modules.esm3.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "cuda")

    def __init__(self, n_heads: int = 24, d_head: int = 64, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        self.set_backend(backend)

    def _forward_pytorch(self, query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return _rotate(query, self.n_heads, self.d_head, cos, sin), _rotate(key, self.n_heads, self.d_head, cos, sin)

    def _supports_cuda(self, query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> str | None:
        if not query.is_cuda:
            return "the kernel runs on CUDA tensors only"
        if (reason := card_reason(query.device)) is not None:
            return reason
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
            return f"dtype {query.dtype} / {key.dtype}: the kernel takes bfloat16 activations"
        if cos.dtype != torch.float32 or sin.dtype != torch.float32:
            return "the tables must be fp32"
        if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad):
            return "no backward"
        if query.dim() != 3 or query.shape != key.shape or query.shape[-1] != self.n_heads * self.d_head or self.d_head % 2:
            return f"query / key must be [B, L, {self.n_heads * self.d_head}]"
        if cos.shape != (query.shape[1], self.d_head) or sin.shape != cos.shape or not (cos.is_contiguous() and sin.is_contiguous()):
            return "the tables must be contiguous [L, d_head]"
        for x in (query, key):
            if x.stride(2) != 1 or x.stride(0) != x.shape[1] * x.stride(1):
                return "rows of query / key must be evenly strided with a contiguous last dimension"
        return None

    def _forward_cuda(self, query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return ops.rotary_qk(query, key, cos, sin, self.n_heads)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = stream_shape(stream, samples=samples, length=length, depth=depth, width=self.n_heads * self.d_head)
        cos, sin = rotary_tables(length, self.d_head, device)
        return {
            "query": random_input(shape, dtype=dtype, device=device, generator=generator),
            "key": random_input(shape, dtype=dtype, device=device, generator=generator),
            "cos": cos,
            "sin": sin,
        }


class SwiGLUGate(BackendModule):
    """The gate of the SwiGLU feed-forward: ``forward(x [..., 2 * hidden])`` -> ``silu(x[..., :hidden]) * x[..., hidden:]`` ``[..., hidden]`` (the
    projection ``Linear(d, 2 * hidden)`` before it and ``Linear(hidden, d)`` after it stay with the caller).

    ``"cuda"``: one launch (``kernels/esm3_trunk``); bf16 or fp32, no autograd. The reference rounds the silu to the activation dtype before the
    product, and so does the kernel.
    """

    # history: docs/version_history/modules.esm3.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {"cuda": 2}  # 2: fp32 activations (the VQ-VAE networks) on the cuda backend

    backends = ("pytorch", "cuda")

    def __init__(self, hidden: int = 4096, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.hidden = hidden
        self.set_backend(backend)

    def _forward_pytorch(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up

    def _supports_cuda(self, x: torch.Tensor) -> str | None:
        if not x.is_cuda:
            return "the kernel runs on CUDA tensors only"
        if (reason := card_reason(x.device)) is not None:
            return reason
        if x.dtype not in (torch.bfloat16, torch.float32):
            return f"dtype {x.dtype}: the kernel takes bfloat16 or float32"
        if torch.is_grad_enabled() and x.requires_grad:
            return "no backward"
        if x.shape[-1] != 2 * self.hidden or self.hidden % 8:
            return f"the last dimension must be 2 * hidden = {2 * self.hidden} (hidden a multiple of 8)"
        if not x.is_contiguous():
            return "x must be contiguous"
        return None

    def _forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return ops.swiglu(x)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = stream_shape(stream, samples=samples, length=length, depth=depth, width=2 * self.hidden)
        return {"x": random_input(shape, dtype=dtype, device=device, generator=generator)}


class GeometricAttentionCore(BackendModule):
    """The attention core of ESM3's geometric attention (``esm.layers.geom_attn``): per head ``h`` the score of query ``i`` and key ``j`` of one design is
    ``rotation_weight[h] * (qr_i . kr_j) / sqrt(3)  -  distance_weight[h] * |qd_i - kd_j| / sqrt(3)`` (a masked key: the fp32 minimum), the output
    the softmax over ``j`` applied to the 3-vectors ``value_j``. fp32, no parameters; the projections, the rotation into the frames and the output
    projection stay with the caller.

    ``forward(query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight, valid)``: five ``[B, L, V, 3]`` tensors (last
    dimension contiguous, any other strides: slices of one rotated projection), the two weights ``[V]`` (``softplus`` already applied) and the key
    mask ``valid [B, L]``; returns ``[B, L, V, 3]``.

    ``pytorch``: the reference, heads in chunks of ``head_chunk`` so that the ``[B, chunk, L, L]`` fp32 scores never exist whole. ``cuda``
    (``kernels/esm3_trunk``): one launch, the scores never materialised (online softmax, one warp per query); ``L <= 1228``.
    """

    # history: docs/version_history/modules.esm3.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "cuda")

    def __init__(self, v_heads: int = 256, head_chunk: int = 64, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.v_heads, self.head_chunk = v_heads, head_chunk
        self.set_backend(backend)

    def _forward_pytorch(self, query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight, valid):
        v = self.v_heads
        masked = torch.finfo(torch.float32).min
        outputs = []
        for lo in range(0, v, self.head_chunk):
            hi = min(lo + self.head_chunk, v)

            def heads(t: torch.Tensor, lo: int = lo, hi: int = hi) -> torch.Tensor:
                return t[:, :, lo:hi].permute(0, 2, 1, 3).contiguous()  # [B, n, L, 3]

            q_d, k_d, q_r, k_r, val = heads(query_dist), heads(key_dist), heads(query_rot), heads(key_rot), heads(value)
            # direct distances (no |a|^2 + |b|^2 - 2ab cancellation), one coordinate at a time, so nothing larger than [B, n, L, L] is written
            squares = None
            for axis in range(3):
                delta = q_d[..., axis, None] - k_d[..., axis][:, :, None, :]
                squares = delta * delta if squares is None else torch.addcmul(squares, delta, delta)
            distance = squares.sqrt_() / math.sqrt(3)
            rotation = (q_r @ k_r.transpose(-1, -2)) / math.sqrt(3)
            weight = rotation * rotation_weight[lo:hi, None, None] - distance * distance_weight[lo:hi, None, None]
            weight = weight.masked_fill(~valid[:, None, None, :], masked)
            outputs.append(torch.softmax(weight, dim=-1) @ val)  # [B, n, L, 3]
        return torch.cat(outputs, dim=1).permute(0, 2, 1, 3)  # [B, L, V, 3]

    def _supports_cuda(self, query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight, valid) -> str | None:
        if not query_dist.is_cuda:
            return "the kernel runs on CUDA tensors only"
        if (reason := card_reason(query_dist.device)) is not None:
            return reason
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight)
        ):
            return "no backward"
        for t in (query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight):
            if t.dtype != torch.float32:
                return f"dtype {t.dtype}: the kernel is fp32"
        if query_dist.dim() != 4 or query_dist.shape[2:] != (self.v_heads, 3):
            return f"the tensors must be [B, L, {self.v_heads}, 3]"
        for t in (key_dist, query_rot, key_rot, value):
            if t.shape != query_dist.shape:
                return "the five tensors must have one shape"
        for t in (query_dist, key_dist, query_rot, key_rot, value):
            if t.stride(3) != 1:
                return "the last dimension must be contiguous"
        if 10 * query_dist.shape[1] * 4 > 48 * 1024:
            return f"length {query_dist.shape[1]}: the keys of a head must fit in 48 KB of shared memory (L <= 1228)"
        if not (
            rotation_weight.is_contiguous() and distance_weight.is_contiguous() and valid.is_contiguous() and valid.dtype == torch.bool
        ):
            return "the weights must be contiguous [V] and the mask a contiguous bool [B, L]"
        return None

    def _forward_cuda(self, query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight, valid):
        return ops.geometric_attention(query_dist, key_dist, query_rot, key_rot, value, rotation_weight, distance_weight, valid)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = (samples, length, self.v_heads, 3)
        weights = F.softplus(random_input((2, self.v_heads), dtype=torch.float32, device=device, generator=generator))
        return {
            "query_dist": random_input(shape, dtype=dtype, device=device, generator=generator, scale=3.0),
            "key_dist": random_input(shape, dtype=dtype, device=device, generator=generator, scale=3.0),
            "query_rot": random_input(shape, dtype=dtype, device=device, generator=generator),
            "key_rot": random_input(shape, dtype=dtype, device=device, generator=generator),
            "value": random_input(shape, dtype=dtype, device=device, generator=generator),
            "rotation_weight": weights[0].to(dtype).contiguous(),
            "distance_weight": weights[1].to(dtype).contiguous(),
            "valid": key_mask(samples, length, device=device),
        }


def _layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
    """LayerNorm over the last dimension with fp32 statistics (the "at least fp32" dtype of the operands), rounded to ``x.dtype``."""
    w = wide(x, weight)
    return F.layer_norm(x.to(w), (x.shape[-1],), weight.to(w), None if bias is None else bias.to(w), eps).to(x.dtype)


class QKNormRotary(BackendModule):
    """The LayerNorms of the query and the key and their rotary embedding, straight from the packed projection of the ESM3 attention::

        q, k, _ = qkv.chunk(3, -1);  q = RotaryQK(LayerNorm_q(q));  k = RotaryQK(LayerNorm_k(k))

    ``forward(qkv, q_weight, k_weight, cos, sin)``: ``qkv [B, L, 3 * n_heads * d_head]`` (the output of the ``Linear`` before the attention; the value
    block is left to the caller), the two LayerNorm weights ``[n_heads * d_head]`` (the LayerNorms have no bias in ESM3; the modules that own the
    weights stay with the caller), ``cos`` / ``sin`` ``[L, d_head]`` fp32 (:func:`rotary_tables`). Returns the query and the key ``[B, L, n_heads, d_head]``.

    ``pytorch``: the statements above (fp32 statistics, the LayerNorm result rounded to the activation dtype before the rotary). ``cuda``
    (``kernels/esm3_trunk``, ``esm3_fused.cu``): one launch for both, one warp per row; bf16 or fp32, fp32 weights, no autograd.
    """

    # history: docs/version_history/modules.esm3.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "cuda")

    def __init__(self, n_heads: int = 24, d_head: int = 64, eps: float = 1e-5, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.n_heads, self.d_head, self.eps = n_heads, d_head, eps
        self.set_backend(backend)

    def _forward_pytorch(self, qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        width = self.n_heads * self.d_head
        query, key = qkv[..., :width], qkv[..., width : 2 * width]
        query, key = _layer_norm(query, q_weight, None, self.eps), _layer_norm(key, k_weight, None, self.eps)
        return _rotate(query, self.n_heads, self.d_head, cos, sin), _rotate(key, self.n_heads, self.d_head, cos, sin)

    def _supports_cuda(
        self, qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> str | None:
        if not qkv.is_cuda:
            return "the kernel runs on CUDA tensors only"
        if (reason := card_reason(qkv.device)) is not None:
            return reason
        if qkv.dtype not in (torch.bfloat16, torch.float32):
            return f"dtype {qkv.dtype}: the kernel takes bfloat16 or float32 activations"
        if any(t.dtype != torch.float32 for t in (q_weight, k_weight, cos, sin)):
            return "the LayerNorm weights and the tables must be fp32"
        if torch.is_grad_enabled() and any(t.requires_grad for t in (qkv, q_weight, k_weight)):
            return "no backward"
        width = self.n_heads * self.d_head
        if qkv.dim() != 3 or qkv.shape[-1] != 3 * width or width % 256 or width // 256 not in (2, 3, 4, 5, 6, 8):
            return f"qkv must be [B, L, 3 * {width}] with {width} in 512 / 768 / 1024 / 1280 / 1536 / 2048"
        if self.d_head not in (32, 64, 128, 256):
            return f"head dimension {self.d_head}: the kernel takes 32 / 64 / 128 / 256"
        if cos.shape != (qkv.shape[1], self.d_head) or sin.shape != cos.shape or not (cos.is_contiguous() and sin.is_contiguous()):
            return "the tables must be contiguous [L, d_head]"
        if not (q_weight.is_contiguous() and k_weight.is_contiguous() and q_weight.numel() == width == k_weight.numel()):
            return "the LayerNorm weights must be contiguous [n_heads * d_head]"
        if qkv.stride(2) != 1 or qkv.stride(0) != qkv.shape[1] * qkv.stride(1) or qkv.stride(1) % 8:
            return "rows of qkv must be evenly strided, 16-byte aligned, with a contiguous last dimension"
        return None

    def _forward_cuda(self, qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return ops.qk_norm_rotary(qkv, q_weight, k_weight, cos, sin, self.n_heads, self.eps)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        width = self.n_heads * self.d_head
        shape = stream_shape(stream, samples=samples, length=length, depth=depth, width=3 * width)
        cos, sin = rotary_tables(length, self.d_head, device)
        return {
            "qkv": random_input(shape, dtype=dtype, device=device, generator=generator),
            "q_weight": 1.0 + 0.1 * random_input((width,), dtype=torch.float32, device=device, generator=generator),
            "k_weight": 1.0 + 0.1 * random_input((width,), dtype=torch.float32, device=device, generator=generator),
            "cos": cos,
            "sin": sin,
        }


class AddLayerNorm(BackendModule):
    """A scaled residual add and the LayerNorm that follows it::

        z = x + alpha * y                  # one rounding to the activation dtype (``torch.add(x, y, alpha=alpha)``)
        return z, LayerNorm(z)             # both are used: z is the residual stream, the LayerNorm feeds the next sub-layer

    ``forward(x, y, weight, bias=None)``: ``x`` / ``y`` ``[..., width]``, ``weight`` (and ``bias``) ``[width]`` (the module that owns them stays with the caller);
    ``alpha`` (ESM3: ``1 / sqrt(n_layers / 36)``) and ``eps`` are fixed at construction.

    ``pytorch``: the two statements (fp32 statistics). ``cuda`` (``kernels/esm3_trunk``, ``esm3_fused.cu``): one launch, one warp per row; bf16, fp32
    weights, no autograd.
    """

    # history: docs/version_history/modules.esm3.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "cuda")

    def __init__(self, width: int = 1536, alpha: float = 1.0, eps: float = 1e-5, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.width, self.alpha, self.eps = width, alpha, eps
        self.set_backend(backend)

    def _forward_pytorch(self, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
        z = torch.add(x, y, alpha=self.alpha)
        return z, _layer_norm(z, weight, bias, self.eps)

    def _supports_cuda(self, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> str | None:
        if not x.is_cuda:
            return "the kernel runs on CUDA tensors only"
        if (reason := card_reason(x.device)) is not None:
            return reason
        if x.dtype not in (torch.bfloat16, torch.float32) or y.dtype != x.dtype:
            return f"dtype {x.dtype} / {y.dtype}: the kernel takes bfloat16 or float32 activations (one dtype)"
        if weight.dtype != torch.float32 or (bias is not None and bias.dtype != torch.float32):
            return "the LayerNorm parameters must be fp32"
        if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, y, weight, bias)):
            return "no backward"
        if x.shape != y.shape or x.shape[-1] != self.width or self.width % 256 or self.width // 256 not in (2, 3, 4, 5, 6, 8):
            return f"x and y must be [..., {self.width}] (width 512 / 768 / 1024 / 1280 / 1536 / 2048)"
        if not (x.is_contiguous() and y.is_contiguous() and weight.is_contiguous() and (bias is None or bias.is_contiguous())):
            return "x, y and the parameters must be contiguous"
        return None

    def _forward_cuda(self, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
        return ops.add_layernorm(x, y, self.alpha, weight, bias, self.eps)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = stream_shape(stream, samples=samples, length=length, depth=depth, width=self.width)
        return {
            "x": random_input(shape, dtype=dtype, device=device, generator=generator),
            "y": random_input(shape, dtype=dtype, device=device, generator=generator),
            "weight": 1.0 + 0.1 * random_input((self.width,), dtype=torch.float32, device=device, generator=generator),
        }
