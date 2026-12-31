"""Invariant point attention (AlphaFold 2 / AlphaFold-Multimer structure module): :class:`InvariantPointAttention`.

AF2's structure module attends between residues with three logit terms -- a scalar query/key dot product, a *point* term that is the
squared euclidean distance between query and key points placed in the **global** frame, and a projection of the pair representation --
and reads out scalar values, point values (returned to the query's own local frame) and a pair aggregation. The point terms are what make
it invariant to a global rigid motion, and what makes the kernel carry a rotation and a translation per token.

``_forward_pytorch`` is the reference and is AlphaFold-Multimer's own statements, term for term (``folding_multimer.py``
``InvariantPointAttention`` / ``PointProjection``), so a released AF2 checkpoint loads into it (``load_af2_multimer_state_dict``).

The kernels do not evaluate the squared difference pairwise. Writing ``p = sqrt(w_h) q_point`` and ``r = sqrt(w_h) k_point`` (``w_h > 0``:
a softplus times a positive constant), the point logit is

    -0.5 sum_p w_h |q_p - k_p|^2  =  <p[q, h], r[k, h]> - 0.5 |p[q, h]|^2 - 0.5 |r[k, h]|^2

so the whole bilinear part of the logits -- scalar and point together -- is ONE contraction per head over ``d_scalar_qk + 3 n_point_qk``
channels, plus a row vector and a column vector. The same identity makes the backward into the points two contractions and a scaling
rather than an ``[L, L, H, P]`` materialisation. The reference keeps AF2's literal squared difference; the kernels are judged against the
fp64 reference, not bit-identity.

The monomer variant (``folding.py``) is the same function with the ``1 / sqrt(3)`` logit normalisation folded into the three per-term
weights instead of multiplying the summed logits; ``variant="monomer"`` selects it. The multimer release is the default.
"""

import math
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine.modules.primitives import BackendModule, Linear, MasterWeights, key_mask, master_linear, random_input, wide

#: ``softplus^{-1}(1)``: AF2's initial value of ``trainable_point_weights`` (every head starts at weight 1).
SOFTPLUS_INVERSE_ONE = math.log(math.e - 1.0)

#: AF2's epsilon for the norm of the local point values (``Vec3Array.norm``: ``sqrt(max(n2, eps^2))``).
POINT_NORM_EPSILON = 1e-8


def _af2_variance_weights(num_scalar_qk: int, num_point_qk: int, variant: str) -> tuple[float, float, float]:
    """``(scalar_weight, point_weight, logit_scale)`` of AF2's logit normalisation.

    Both variants give each of the three logit terms variance ``1/3``. ``"multimer"`` scales the scalar and point terms to unit variance
    and multiplies the summed logits by ``sqrt(1/3)``; ``"monomer"`` folds the ``1/3`` into each term's own weight (and the pair term's
    ``sqrt(1/3)``) and does not scale the sum. The returned ``logit_scale`` is 1 for the monomer.
    """
    scalar_variance = max(num_scalar_qk, 1) * 1.0
    point_variance = max(num_point_qk, 1) * 9.0 / 2.0
    if variant == "multimer":
        return math.sqrt(1.0 / scalar_variance), math.sqrt(1.0 / point_variance), math.sqrt(1.0 / 3.0)
    if variant == "monomer":
        return math.sqrt(1.0 / (3.0 * scalar_variance)), math.sqrt(1.0 / (3.0 * point_variance)), 1.0
    raise ValueError(f"variant must be 'multimer' or 'monomer', got {variant!r}")


class InvariantPointAttention(BackendModule, MasterWeights):
    """AF2's invariant point attention (Jumper et al. 2021, Suppl. Alg. 22; AlphaFold-Multimer ``folding_multimer.py``).

    ``forward(single, pair, mask, rotations, translations)``:

    * ``single`` ``[B, L, d_single]`` -- the structure module's activations (AF2-Multimer: 384);
    * ``pair`` ``[B, L, L, d_pair]`` -- the trunk's pair representation, layer-normalised by the caller (128);
    * ``mask`` ``[B, L]`` bool, **True = a real token** (the engine's convention; AF2 passes the same thing as a float ``[L, 1]``);
    * ``rotations`` ``[B, L, 3, 3]`` and ``translations`` ``[B, L, 3]`` -- each token's backbone frame, the rigid that takes a point from
      the token's local frame to the global one (``x_global = R x_local + t``). AF2 keeps the translations in units of
      ``position_scale`` nanometres inside the structure module and scales them only for the sidechain head, so these are the rigid's
      own (unscaled) translations.

    Returns ``[B, L, d_out]``, differentiable in ``single``, ``pair``, ``rotations``, ``translations`` and every parameter. ``mask`` is
    data.

    The frames are **not** assumed orthonormal by the math: ``rotations`` is applied as a matrix and its inverse as the transpose, which
    is what AF2 does (``Rot3Array.inverse`` is the transpose), so the gradient into ``rotations`` is the gradient of that expression.

    Parameters
    ----------
    d_single, d_pair : int
        Widths of the single and pair inputs (384 / 128 in AF2-Multimer v3).
    n_head : int
        Attention heads (12).
    d_hidden : int
        Scalar query/key channels a head, AF2's ``num_scalar_qk`` (16).
    d_value : int, optional
        Scalar value channels a head, AF2's ``num_scalar_v``; ``None`` = ``d_hidden`` (16).
    n_point_qk, n_point_v : int
        Query/key and value points a head (4 and 8). Each point is 3 channels.
    d_out : int, optional
        Output width, AF2's ``num_channel``; ``None`` = ``d_single`` (384).
    variant : str
        ``"multimer"`` (the default, AlphaFold-Multimer v3) or ``"monomer"``: where AF2 puts the ``1 / sqrt(3)`` logit normalisation.
    scalar_bias : bool
        A bias on the scalar query / key / value projections (AF2 has none; OpenFold-derived models such as Genie 3 do). The fused H100 path adds
        them to the projection GEMM's output; the default (``False``) is the module as it was.
    backend : str
        See :class:`BackendModule`.
    """

    # history: docs/version_history/modules.ipa.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 2}

    backends = ("pytorch", "cuda", "triton")

    #: ``cuda`` takes the fused path (``kernels/ipa/cuda/ipa_tc.cu``) where it supports the call; ``False`` = the attention-only kernel and
    #: torch read-out of the first release (kept for comparison, and for the widths the fused kernels do not take).
    fused: ClassVar[bool] = True

    #: ``None`` (the default): the autograd Function. A positive int: the constant-parameter inference path of ``kernels/ipa/cuda/fused.py`` (cached projection weights, the output projection as that many
    #: batched GEMMs over K); set by the model that wants it (Genie 3's structure module), so the judged cases keep the old route.
    inference_glue: int | None = None

    def __init__(
        self,
        d_single: int = 384,
        d_pair: int = 128,
        *,
        n_head: int = 12,
        d_hidden: int = 16,
        d_value: int | None = None,
        n_point_qk: int = 4,
        n_point_v: int = 8,
        d_out: int | None = None,
        variant: str = "multimer",
        scalar_bias: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.d_single, self.d_pair = d_single, d_pair
        self.n_head, self.d_hidden = n_head, d_hidden
        self.d_value = d_hidden if d_value is None else d_value
        self.n_point_qk, self.n_point_v = n_point_qk, n_point_v
        self.d_out = d_single if d_out is None else d_out
        self.variant = variant
        self.scalar_bias = scalar_bias
        self.scalar_weight, self.point_weight, self.logit_scale = _af2_variance_weights(d_hidden, n_point_qk, variant)

        # scalar query / key / value: AF2's q_scalar_projection, k_scalar_projection, v_scalar_projection (no bias)
        self.to_q_scalar = Linear(d_single, n_head * d_hidden, bias=scalar_bias, bias_init="zero" if scalar_bias else None)
        self.to_k_scalar = Linear(d_single, n_head * d_hidden, bias=scalar_bias, bias_init="zero" if scalar_bias else None)
        self.to_v_scalar = Linear(d_single, n_head * self.d_value, bias=scalar_bias, bias_init="zero" if scalar_bias else None)
        # point projections: AF2's PointProjection, out index = head * (3 * n_point) + coordinate * n_point + point
        self.to_q_point = Linear(d_single, n_head * 3 * n_point_qk)
        self.to_k_point = Linear(d_single, n_head * 3 * n_point_qk)
        self.to_v_point = Linear(d_single, n_head * 3 * n_point_v)
        # the pair term and the per-head trainable point weight
        self.to_bias = Linear(d_pair, n_head)
        self.trainable_point_weights = nn.Parameter(torch.full((n_head,), SOFTPLUS_INVERSE_ONE))
        # the output projection reads: scalar values, the 3 coordinates of the local point values, their norms, the pair aggregation
        d_final = n_head * (self.d_value + 4 * n_point_v + d_pair)
        self.d_final = d_final
        self.to_out = Linear(d_final, self.d_out, init="zero")
        self.set_backend(backend)

    def extra_repr(self) -> str:
        return (
            f"d_single={self.d_single}, d_pair={self.d_pair}, n_head={self.n_head}, d_hidden={self.d_hidden}, "
            f"d_value={self.d_value}, n_point_qk={self.n_point_qk}, n_point_v={self.n_point_v}, d_out={self.d_out}, "
            f"variant={self.variant!r}, backend={self.backend_name}"
        )

    # ------------------------------------------------------------------------------------------------------------------- the pieces
    def head_point_weights(self, dtype: torch.dtype) -> torch.Tensor:
        """``w_h`` ``[n_head]``: AF2's constant point weight times ``softplus(trainable_point_weights)``. Strictly positive."""
        raw = self.trainable_point_weights.to(dtype)
        return F.softplus(raw) * self.point_weight

    def _points(self, proj: Linear, single: torch.Tensor, rotations: torch.Tensor, translations: torch.Tensor, n_point: int):
        """``PointProjection``: the Linear's output read as ``[B, L, H, 3, P]`` local points, moved to the global frame.

        Returns ``[B, L, H, P, 3]`` (the trailing axis is x / y / z), in the compute dtype of the frames.
        """
        b, length = single.shape[:2]
        local = master_linear(proj, single).view(b, length, self.n_head, 3, n_point)
        dt = wide(local, rotations, translations)
        local = local.to(dt)
        # x_global = R x_local + t, with R [B, L, 3, 3] and the point axis last
        glob = torch.einsum("blij,blhjp->blhip", rotations.to(dt), local) + translations.to(dt)[:, :, None, :, None]
        return glob.permute(0, 1, 2, 4, 3).contiguous()  # [B, L, H, P, 3]

    def _logit_mask(self, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """AF2's ``-1e5 (1 - mask_q mask_k)`` additive penalty, ``[B, L, L, 1]``."""
        m2 = (mask[:, :, None] & mask[:, None, :]).to(dtype)
        return (-1e5 * (1.0 - m2)).unsqueeze(-1)

    def _read_out(
        self,
        attn: torch.Tensor,
        single: torch.Tensor,
        pair: torch.Tensor,
        rotations: torch.Tensor,
        translations: torch.Tensor,
        dt: torch.dtype,
    ) -> torch.Tensor:
        """The output half, shared by every backend: scalar values, point values returned to the query's local frame, their norms and
        the pair aggregation, concatenated head-major and projected. ``attn`` is ``[B, Q, K, H]``."""
        b, length = single.shape[:2]
        v_scalar = master_linear(self.to_v_scalar, single).view(b, length, self.n_head, self.d_value)
        v_point = self._points(self.to_v_point, single, rotations, translations, self.n_point_v)  # [B, L, H, P, 3]

        res_scalar = torch.einsum("bqkh,bkhc->bqhc", attn.to(v_scalar.dtype), v_scalar).reshape(b, length, -1)
        res_point_global = torch.einsum("bqkh,bkhpi->bqhpi", attn.to(dt), v_point)
        # back into the query's own frame: R^T (x - t)
        centred = res_point_global - translations.to(dt)[:, :, None, None, :]
        res_point_local = torch.einsum("blji,blhpj->blhpi", rotations.to(dt), centred)  # R^T, as AF2's Rot3Array.inverse
        norms = torch.sqrt(torch.clamp(res_point_local.square().sum(-1), min=POINT_NORM_EPSILON**2))
        res_pair = torch.einsum("bqkh,bqkc->bqhc", attn.to(pair.dtype), pair).reshape(b, length, -1)

        px, py, pz = (res_point_local[..., i].reshape(b, length, -1) for i in range(3))
        out_dtype = self.to_out.weight.dtype if single.dtype == torch.float64 else single.dtype
        feats = torch.cat(
            [res_scalar.to(out_dtype), px.to(out_dtype), py.to(out_dtype), pz.to(out_dtype),
             norms.reshape(b, length, -1).to(out_dtype), res_pair.to(out_dtype)],
            dim=-1,
        )
        return master_linear(self.to_out, feats)

    # ------------------------------------------------------------------------------------------------------------------ the reference
    def _forward_pytorch(self, single, pair, mask, rotations, translations):
        b, length = single.shape[:2]
        dt = wide(single, pair, rotations, translations)

        q_point = self._points(self.to_q_point, single, rotations, translations, self.n_point_qk)  # [B, L, H, P, 3]
        k_point = self._points(self.to_k_point, single, rotations, translations, self.n_point_qk)
        w = self.head_point_weights(dt)  # [H]
        # AF2's literal statement: the squared euclidean distance between every query and key point, in the global frame
        dist2 = (q_point[:, :, None] - k_point[:, None, :]).square().sum(-1)  # [B, Q, K, H, P]
        logits = -0.5 * (w[:, None] * dist2).sum(-1)  # [B, Q, K, H]

        q_scalar = master_linear(self.to_q_scalar, single).view(b, length, self.n_head, self.d_hidden) * self.scalar_weight
        k_scalar = master_linear(self.to_k_scalar, single).view(b, length, self.n_head, self.d_hidden)
        logits = logits + torch.einsum("bqhc,bkhc->bqkh", q_scalar, k_scalar).to(dt)

        logits = logits + master_linear(self.to_bias, pair).to(dt)
        logits = logits + self._logit_mask(mask, dt)
        logits = logits * self.logit_scale
        attn = torch.softmax(logits, dim=2)  # over the key axis, AF2's axis=-2
        return self._read_out(attn, single, pair, rotations, translations, dt)

    # -------------------------------------------------------------------------------------------------------------- measurement inputs
    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        """``samples`` token sets of ``length`` tokens: Gaussian ``single`` / ``pair`` in ``dtype``, random rotation matrices (QR of a
        Gaussian matrix, determinant made +1) and Gaussian translations in the structure module's own units."""
        single = random_input((samples, length, self.d_single), dtype=dtype, device=device, generator=generator)
        pair = random_input((samples, length, length, self.d_pair), dtype=dtype, device=device, generator=generator)
        a = torch.randn(samples, length, 3, 3, device=device, generator=generator, dtype=torch.float32)
        q, r = torch.linalg.qr(a)
        q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
        q = torch.where((torch.linalg.det(q) < 0).view(samples, length, 1, 1), q * torch.tensor([-1.0, 1.0, 1.0], device=device), q)
        return {
            "single": single,
            "pair": pair,
            "mask": key_mask(samples, length, device=device),
            "rotations": q.to(dtype if dtype.is_floating_point else torch.float32),
            "translations": random_input((samples, length, 3), dtype=dtype, device=device, generator=generator, scale=3.0),
        }

    # ------------------------------------------------------------------------------------------------------------------ engine kernels
    def _supports_kernels(self, single, pair, mask, rotations, translations) -> str | None:
        if single.device.type != "cuda":
            return "the kernels run on CUDA tensors only"
        tensors = (single, pair, rotations, translations)
        if any(t.dtype not in (torch.float32, torch.bfloat16) for t in tensors):
            return "single, pair, rotations and translations must be fp32 or bf16 (the kernels compute the geometry in fp32)"
        if single.dim() != 3 or single.shape[-1] != self.d_single:
            return f"single must be [B, L, {self.d_single}], got {tuple(single.shape)}"
        b, length = single.shape[:2]
        if tuple(pair.shape) != (b, length, length, self.d_pair):
            return f"pair must be [B, L, L, {self.d_pair}], got {tuple(pair.shape)}"
        if tuple(rotations.shape) != (b, length, 3, 3) or tuple(translations.shape) != (b, length, 3):
            return f"rotations [B, L, 3, 3] / translations [B, L, 3], got {tuple(rotations.shape)} / {tuple(translations.shape)}"
        if mask.dtype is not torch.bool or tuple(mask.shape) != (b, length):
            return f"mask must be a bool [B, L] = {(b, length)}, got {mask.dtype} {tuple(mask.shape)}"
        if self.d_hidden % 8 or self.n_point_qk % 2:
            return f"the kernels take d_hidden a multiple of 8 and an even n_point_qk (got {self.d_hidden} / {self.n_point_qk})"
        if single.numel() == 0:
            return "empty input"
        return None

    def _supports_cuda(self, single, pair, mask, rotations, translations) -> str | None:
        reason = self._supports_kernels(single, pair, mask, rotations, translations)
        if reason is not None:
            return reason
        if torch.cuda.get_device_capability(single.device) not in ((9, 0), (8, 6)):
            return "the IPA CUDA kernels support H100 (sm_90a) and RTX A5000 / A6000 (sm_86); other cards run the 'triton' backend"
        from foldjet_engine.kernels.ipa.cuda.function import MAX_LENGTH

        if single.shape[1] > MAX_LENGTH:
            return f"the H100 kernel holds a query's key row in registers: L <= {MAX_LENGTH} (got {single.shape[1]})"
        return None

    def _supports_triton(self, single, pair, mask, rotations, translations) -> str | None:
        reason = self._supports_kernels(single, pair, mask, rotations, translations)
        if reason is not None:
            return reason
        from foldjet_engine.kernels.ipa.triton.function import MAX_LENGTH

        if single.shape[1] > MAX_LENGTH:
            return f"the Triton kernel holds a query's whole key row in one tile: L <= {MAX_LENGTH} (got {single.shape[1]})"
        return None

    def _attention(self, single, pair, mask, rotations, translations, kernel) -> torch.Tensor:
        """``attn`` ``[B, Q, K, H]`` through one of the fused logit / softmax kernels: the bilinear form of the point term (see the module
        docstring), so the kernel never materialises ``[B, Q, K, H, P]``."""
        b, length = single.shape[:2]
        dt = torch.float32
        q_point = self._points(self.to_q_point, single, rotations, translations, self.n_point_qk)
        k_point = self._points(self.to_k_point, single, rotations, translations, self.n_point_qk)
        q_scalar = master_linear(self.to_q_scalar, single).view(b, length, self.n_head, self.d_hidden)
        k_scalar = master_linear(self.to_k_scalar, single).view(b, length, self.n_head, self.d_hidden)
        bias = master_linear(self.to_bias, pair)
        w = self.head_point_weights(dt)
        return kernel(
            q_scalar.to(dt).contiguous(),
            k_scalar.to(dt).contiguous(),
            q_point.reshape(b, length, self.n_head, 3 * self.n_point_qk).to(dt).contiguous(),
            k_point.reshape(b, length, self.n_head, 3 * self.n_point_qk).to(dt).contiguous(),
            bias.to(dt).contiguous(),
            mask,
            w,
            float(self.scalar_weight),
            float(self.logit_scale),
        )

    def _fused_unsupported(self, single, pair, rotations, translations) -> str | None:
        """Why the fused H100 path (``kernels/ipa/cuda/ipa_tc.cu``) cannot take this call, or ``None``: fp32 everywhere, AF2-Multimer's
        per-head widths, a token axis the key-side kernel's shared memory holds."""
        from foldjet_engine.kernels.ipa.cuda.fused import supported

        if any(t.dtype is not torch.float32 for t in (single, pair, rotations, translations, self.to_out.weight)):
            return "the fused path is fp32 only"
        return supported(self.n_head, self.d_pair, self.d_hidden, self.d_value, self.n_point_qk, self.n_point_v, single.shape[1])

    def _forward_cuda(self, single, pair, mask, rotations, translations):
        if self.fused and self._fused_unsupported(single, pair, rotations, translations) is None:
            if self.inference_glue is not None and not torch.is_grad_enabled():
                from foldjet_engine.kernels.ipa.cuda.fused import ipa_fused_inference

                return ipa_fused_inference(single, pair, mask, rotations, translations, self, self.inference_glue)
            from foldjet_engine.kernels.ipa.cuda.fused import ipa_fused

            return ipa_fused(single, pair, mask, rotations, translations, self)
        from foldjet_engine.kernels.ipa.cuda.function import ipa_attention_cuda

        attn = self._attention(single, pair, mask, rotations, translations, ipa_attention_cuda)
        return self._read_out(attn, single, pair, rotations, translations, torch.float32)

    def _forward_triton(self, single, pair, mask, rotations, translations):
        from foldjet_engine.kernels.ipa.triton.function import ipa_attention_triton

        attn = self._attention(single, pair, mask, rotations, translations, ipa_attention_triton)
        return self._read_out(attn, single, pair, rotations, translations, torch.float32)


def load_af2_multimer_state_dict(params: dict, prefix: str = "") -> dict:
    """A state dict for :class:`InvariantPointAttention` from AlphaFold-Multimer's own haiku parameters.

    ``params`` maps a haiku module path to its ``{"weights": ..., "bias": ...}``, as
    ``alphafold_multimer_v3_model_1/__layer_stack_no_state/structure_module/fold_iteration/invariant_point_attention/...``; ``prefix`` is
    the part before ``invariant_point_attention``. Every value may be a numpy array or a torch tensor. Haiku's Linear weight is
    ``[in, out...]``, torch's is ``[out, in]``, so each is flattened over its output axes and transposed; the point projections keep
    AF2's ``head * (3 * n_point) + coordinate * n_point + point`` output order.
    """
    base = f"{prefix}invariant_point_attention/"

    def w(name: str) -> torch.Tensor:
        t = torch.as_tensor(params[base + name]["weights"])
        return t.reshape(t.shape[0], -1).t().contiguous()

    def bias(name: str) -> torch.Tensor:
        return torch.as_tensor(params[base + name]["bias"]).reshape(-1).contiguous()

    out = {
        "to_q_scalar.weight": w("q_scalar_projection"),
        "to_k_scalar.weight": w("k_scalar_projection"),
        "to_v_scalar.weight": w("v_scalar_projection"),
        "to_q_point.weight": w("q_point_projection/point_projection"),
        "to_q_point.bias": bias("q_point_projection/point_projection"),
        "to_k_point.weight": w("k_point_projection/point_projection"),
        "to_k_point.bias": bias("k_point_projection/point_projection"),
        "to_v_point.weight": w("v_point_projection/point_projection"),
        "to_v_point.bias": bias("v_point_projection/point_projection"),
        "to_bias.weight": w("attention_2d"),
        "to_bias.bias": bias("attention_2d"),
        "to_out.weight": w("output_projection"),
        "to_out.bias": bias("output_projection"),
        "trainable_point_weights": torch.as_tensor(params[base.rstrip("/")]["trainable_point_weights"]).reshape(-1).contiguous(),
    }
    return {k: v.float() for k, v in out.items()}
