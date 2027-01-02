"""MSA -> pair and MSA <- pair: ``OuterProduct`` (single -> pair), ``OuterProductMean`` (MSA -> pair) and ``MSAPairWeightedAveraging``
(AlphaFold 3 Algorithm 10: pair-weighted averaging over the MSA, with the residual and the row dropout).

AlphaFold 2's own MSA attentions (Jumper et al. 2021, Suppl. Alg. 7 / 8 / 19), which AlphaFold 3's pair-weighted averaging replaced:
``MSARowAttentionWithPairBias``, ``MSAColumnAttention`` and the extra-MSA stack's ``MSAColumnGlobalAttention``.

Each is a :class:`~foldjet_engine.modules.primitives.BackendModule`; ``_forward_pytorch`` is the reference.
"""

from typing import ClassVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from foldjet_engine.kernels import _capture
from foldjet_engine.modules.functional import sigmoid_gate
from foldjet_engine.modules.norm import LayerNorm, a100, b200, sm86, sm120
from foldjet_engine.modules.primitives import BackendModule, Dropout, Linear, MasterWeights, key_mask, master_autocast, random_input, wide
from foldjet_engine.modules.transition import Transition

#: Release directories of the model kits' own MSA kernels (the ``"anthropic"`` backends; ``modules/_anthropic.load(..., path=...)``).
_AF3T_KERNELS = "af3_torch/opt/forward/af3t/kernels/third_party"  # af3t_opm.py: torch + triton only
_EF2_DRIVER = "esmfold2/opt/forward/fast_inference/driver"  # ef2_msa_v2.py: torch + triton only


def _h100_batch(msa: torch.Tensor) -> int:
    """B of a B > 1 MSA call on an H100, else 0: the H100 OPM / PWA kernels take one MSA stack per call, so the ``"cuda"`` backend runs
    such a call one sample at a time (each sample's output is its B == 1 call's)."""
    if msa.dim() != 4 or msa.shape[0] <= 1 or not msa.is_cuda or torch.cuda.get_device_capability(msa.device) != (9, 0):
        return 0
    return msa.shape[0]


def _sample(b: int, *tensors: torch.Tensor | None) -> tuple:
    """Sample ``b`` of each batched tensor (a view [1, ...]); a tensor of batch 1 is shared by every sample; None stays None."""
    return tuple(t if t is None or t.shape[0] == 1 else t[b : b + 1] for t in tensors)


def _tile_shape(msa: torch.Tensor, widths: tuple) -> tuple[int, int] | None:
    """``(S, N)`` padded to what the H100 pair-weighted-averaging kernels of the default widths take (N a multiple of 128, S even), or None
    when ``msa`` ``[1, S, N, d]`` already has it or the widths take any length (the wide path pads itself)."""
    if tuple(widths) != (64, 128, 8, 32) or msa.dim() != 4 or msa.shape[0] != 1:
        return None
    s, n = msa.shape[1], msa.shape[2]
    if n == 0 or s == 0 or (n % 128 == 0 and s % 2 == 0):
        return None
    return s + s % 2, -(-n // 128) * 128


def _pair_short(msa: torch.Tensor, pair: torch.Tensor, widths: tuple) -> bool:
    """``msa`` [1, S, N, d] is already whole tiles (:func:`_tile_shape` is None: a caller padded a stack of MSA blocks once, `pad_msa_stack`) and the pair is
    the real [1, L, L, d] with L < N: the call pads the pair to N (its key mask is N wide already)."""
    return (
        tuple(widths) == (64, 128, 8, 32) and msa.dim() == 4 and pair.dim() == 4 and msa.shape[0] == 1 and pair.shape[0] == 1 and pair.shape[1] == pair.shape[2]
        and pair.shape[1] < msa.shape[2] and _tile_shape(msa, widths) is None
    )


class OuterProduct(BackendModule):
    """Outer product single representation to pair representation.

    Parameters
    ----------
    d_single : int
        Dimension of single representation.
    d_pair : int
        Dimension of pair representation.
    d_hidden : int
        Dimension of hidden layer.

    """

    backends = ("pytorch",)

    def __init__(
        self,
        d_single: int,
        d_pair: int,
        d_hidden: int = 32,
        *,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()

        self.ln_single = nn.LayerNorm(d_single)
        self.to_left = Linear(d_single, d_hidden, bias=False, init="default")
        self.to_right = Linear(d_single, d_hidden, bias=False, init="default")
        self.to_out = Linear(d_hidden * d_hidden, d_pair, bias=True, init="zero")
        self.set_backend(backend)

    def _forward_pytorch(self, single: torch.Tensor) -> torch.Tensor:
        """``single`` ``[B, L, d_single]`` -> ``[B, L, L, d_pair]``."""
        single = self.ln_single(single)
        left = self.to_left(single)
        right = self.to_right(single)

        out = torch.einsum("bid,bje->bijde", left, right)
        out = rearrange(out, "B L1 L2 d1 d2 -> B L1 L2 (d1 d2)")
        return self.to_out(out)


class OuterProductMean(BackendModule, MasterWeights):
    """Outer product mean of MSA representation to pair representation::

        m = LN(msa); a = mask * W_l m (+ b_l); b = mask * W_r m (+ b_r)
        o[i, j] = sum_s a[s, i] (x) b[s, j]                 # [d_hidden * d_hidden]
        pair = W_out (o / n) + b_out                        # normalize_before_proj (AF3 SI Alg. 9 ordering, default; AF3 code
                                                            # divides after the projection: normalize_before_proj=False,
                                                            # count_offset=1e-3)
        pair = (W_out o + b_out) / n                        # normalize_before_proj=False (ESMFold2: the bias is divided too)

    ``n[i, j] = sum_s mask[s, i] mask[s, j]`` (fp32), as ``clamp(n, 1)`` (the Boltz approach) or, with ``count_offset``, AlphaFold 3's
    ``n + count_offset`` (``1e-3`` in the released code).

    ``projection_bias`` (RoseTTAFold3): the left / right projections carry a bias (masked rows lose it too). ``groups`` (Chai-1): ``groups``
    outer products of ``d_hidden / groups`` wide halves, their ``groups * (d_hidden / groups)**2`` products LayerNorm'd (``product_norm``,
    eps ``product_norm_eps``) before the out-projection, no division by the pair counts. ``mask_interchain``: pairs of different chains
    (``token_asym_id``) are zeroed.

    Parameters
    ----------
    d_msa : int
        Dimension of MSA representation.
    d_pair : int
        Dimension of pair representation.
    d_hidden : int
        Dimension of hidden layer.

    """

    # history: docs/version_history/modules.msa.md
    version = 4  # human-managed: bump when a change alters this class's accuracy or speed results

    #: A numerically dead instance of a checkpoint (set by a model's checkpoint loader): inference returns the residual input.
    dead: bool = False

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_hidden: int = 32,
        *,
        mask_interchain: bool = False,
        normalize_before_proj: bool = True,
        projection_bias: bool = False,
        groups: int = 1,
        product_norm_eps: float = 0.1,
        count_offset: float | None = None,
        master_weights: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        if count_offset is not None and groups > 1:
            raise ValueError("count_offset needs groups == 1: the grouped (Chai-1) form does not divide by the pair count")
        self.count_offset = count_offset
        self.mask_interchain = mask_interchain
        self.normalize_before_proj = normalize_before_proj
        self.ln_msa = LayerNorm(d_msa)
        if d_hidden % groups:
            raise ValueError(f"d_hidden ({d_hidden}) must be divisible by groups ({groups})")
        self.groups, self.group_width = groups, d_hidden // groups
        self.to_left = Linear(d_msa, d_hidden, bias=projection_bias)
        self.to_right = Linear(d_msa, d_hidden, bias=projection_bias)
        products = groups * self.group_width**2
        self.to_out = Linear(products, d_pair, bias=True, init="zero")
        if groups > 1:
            self.product_norm = nn.LayerNorm(products, eps=product_norm_eps)
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    def _forward_pytorch(
        self,
        msa: torch.Tensor,
        mask: torch.Tensor | None = None,
        token_asym_id: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``msa`` ``[B, M, L, d_msa]``, ``mask`` ``[B, M, L]`` (bool), ``token_asym_id`` ``[B, L]`` -> ``[B, L, L, d_pair]``.

        When ``residual`` (the running pair) is given, ALWAYS returns ``residual + OPM(msa)``: a CROSS-TENSOR residual, passed in explicitly
        by the block (``pair = opm(msa, ..., residual=pair)``); ``residual=None`` returns the raw OPM output."""
        if self.dead and residual is not None and not (self.training or torch.is_grad_enabled()):
            return residual
        with master_autocast(msa, self):
            B, S, N, _ = msa.shape
            G, K = self.groups, self.group_width
            m = self.ln_msa(msa)
            left, right = self.to_left(m), self.to_right(m)
            if mask is None:
                mask = torch.ones(msa.shape[:3], dtype=torch.bool, device=msa.device)
            left, right = left * mask[..., None], right * mask[..., None]
            if G > 1:
                prod = torch.einsum("bsigk,bsjgl->bijgkl", left.view(B, S, N, G, K), right.view(B, S, N, G, K)).reshape(B, N, N, -1)
                pair = self.to_out(self.product_norm(prod))
            else:
                out = rearrange(torch.einsum("bmid,bmje->bijde", left, right), "B L1 L2 D1 D2 -> B L1 L2 (D1 D2)")
                # the counts in at least fp32 (>256 counts are not bf16-exact); the normalized product goes back to the projection dtype
                norm = torch.einsum("bmi,bmj->bij", mask.to(wide(out)), mask.to(wide(out)))
                norm = (norm + self.count_offset if self.count_offset is not None else norm.clamp(min=1))[..., None]
                pair = self.to_out((out / norm).to(left.dtype)) if self.normalize_before_proj else (self.to_out(out) / norm).to(left.dtype)
            if self.mask_interchain and token_asym_id is not None:
                pair = pair * (token_asym_id[:, :, None] == token_asym_id[:, None, :])[..., None].to(pair.dtype)
            return residual + pair if residual is not None else pair

    # ------------------------------------------------------------------------------------------------------------- engine kernels
    #: ``"cuda"``: the H100 (sm_90a) kernels, bf16 activations (bf16 or fp32-master parameters), one call routed by the module's form:
    #:   standard (groups 1, no projection bias)  ``kernels.integrations.opm_train`` (WGMMA / TMA prologue,
    #:       cuBLAS contraction, CUDA epilogue;
    #:       forward + backward) at d_hidden 32, (d_msa, d_pair) in ``opm_train.SHAPES`` (``opm_train.TRAIN_ONLY``: training only), batch 1;
    #:       inference of other widths:
    #:       ``kernels.outer_product_mean.composed.inference`` (cuBLAS + the ``cuda.gather`` pass; d_hidden % 8, d_hidden^2 in 512 / 1024)
    #:   projection biases (RoseTTAFold3)  training: ``opm_train`` (biases in the prologue); inference: ``composed.biased_wide``
    #:       (S % 256, N % 64, d_msa 64 / 128, d_pair 128 / 256 / 384), else ``composed.inference``
    #:   groups (Chai-1, 8 x 8)  ``kernels.outer_product_mean.chai`` (fused CUDA passes, forward + backward; d_msa 64, N % 64)
    #: ``"triton"``: ``kernels.outer_product_mean.triton.main.triton_outer_product_mean`` (forward + backward, bf16 activations; d_msa /
    #: d_hidden powers of two >= 16, d_pair % 32; the pair divisor clamp(n, 1) or, with ``count_offset``, n + count_offset; no
    #: ``mask_interchain``). ``"anthropic"`` (inference only; the residual and the interchain mask are the module's): the model kit's own
    #: OPM kernel by the module's form (the module is model-agnostic: the kit of the models its rows serve):
    #:   normalize_before_proj, groups 1, d_pair 128 (Boltz-2, MiniWorld; RoseTTAFold3's biased projections in the same form)  the boltz2
    #:       kit's ``fpf_msa.boltz2.outer_product_mean`` (``opt_core.ops.msa_opm`` form ``mask_norm``: LN + a | b (+ bias) x mask prologue,
    #:       the outer GEMM over the depth, / clamp(n, 1) before the projection, proj_o + bias in its epilogue)
    #:   divide after the projection, d_msa 64, d_hidden 32, d_pair 128, no projection bias (AlphaFold 3, OpenFold3, Protenix-v1)  the
    #:       af3_torch kit's ``af3t_opm.ln_proj2`` + cuBLAS outer GEMM + ``af3t_opm.opm_out`` (the kit's ``af3t_msa.opm_kernels`` driver
    #:       restated: that module imports xfold); the kernel divides by ``bf16(norm + eps)`` of a caller-given norm, so the module's
    #:       ``clamp(n, 1)`` is handed in with eps 0 (``count_offset``: the unclamped n with eps = count_offset, AF3's own form)
    #:   divide after the projection, d_msa 128, d_hidden 32, d_pair % 256, no projection bias (ESMFold2, Protenix-v2)  the esmfold2 kit's
    #:       ``ef2_msa_v2.opm_fused`` (LN + W x row mask producer, cuBLAS, projection + bias / clamp(n, 1) + pair residual epilogue)
    backends = ("pytorch", "anthropic", "cuda", "triton")
    backend_versions: ClassVar[dict[str, int]] = {
        "cuda:a100_sm80": 5,  # Chai-1 products as the per-group skip launches where cuBLAS bmm / the batched launch are slower
        "cuda:h100_sm90": 9,  # a B > 1 call no path takes whole runs one sample at a time
        "triton": 2,
        "cuda:5090_sm120": 6,  # the masked projection epilogue on 64-pair CTAs
        "cuda:b200_sm100": 4,  # inference reads the bf16 parameter forms cast once per parameter version
        "cuda:a5000_sm86": 3,  # the dense outer product and the backward products on cuBLAS (the A5000 / A6000 trail with the CUTLASS skip kernel and the 5090 tiles); inference reads the bf16 parameter forms cast once per parameter version; Chai-1 training: dx returned without a copy, one reduction of the LayerNorm partials, the fused out-projection gradients -- 3: the forward outer product on a scanned cuBLASLt algorithm (kernels/outer_product_mean/cuda/lt_fwd_sm86) at S <= 512 and, on the A6000, at L 128
        "cuda:a6000_sm86": 3,
    }

    # ------------------------------------------------------------------------------------------------------------------ anthropic
    def _anthropic_route(self, msa, mask, residual) -> tuple[str | None, str | None]:
        """``(route, None)``: ``"boltz2"`` | ``"af3"`` | ``"ef2"``, else ``(None, reason)``."""
        from foldjet_engine.modules import _anthropic

        if torch.is_grad_enabled():
            return None, "inference only (no kit carries an OuterProductMean backward): call under torch.no_grad() / inference_mode"
        if not msa.is_cuda:
            return None, "the release's kernels run on CUDA tensors only"
        if msa.dtype != torch.bfloat16:
            return None, f"dtype {msa.dtype}: the kits' OPM kernels take bfloat16 activations (bf16 autocast)"
        if msa.dim() != 4:
            return None, f"msa must be [B, M, L, d_msa], got {tuple(msa.shape)}"
        if mask is not None and (mask.dtype != torch.bool or tuple(mask.shape) != tuple(msa.shape[:3])):
            return None, "mask must be a bool [B, M, L] mask"
        if residual is not None and residual.dtype != msa.dtype:
            return None, "the pair residual must be in the msa's dtype"
        if self.groups > 1:
            return None, (
                "grouped OPM (Chai-1: 8 groups, product LayerNorm, no count division): the chai1 kit has no OPM kernel (its eager "
                "trunk restates the TorchScript graph in torch) and no other kit computes the grouped form"
            )
        d_msa, d_hidden, d_pair = self.to_left.weight.shape[1], self.to_left.weight.shape[0], self.to_out.weight.shape[0]
        biased = self.to_left.bias is not None
        if self.normalize_before_proj:
            if self.count_offset is not None:
                return None, "count_offset with normalize_before_proj: the boltz2 kit's mask_norm form divides by clamp(n, 1) only"
            if (d_hidden, d_pair) != (32, 128):
                return None, f"d_hidden {d_hidden}, d_pair {d_pair}: the boltz2 kit pins its mask_norm cell to (c_hidden, c_z) = (32, 128)"
            if d_msa & (d_msa - 1) or d_msa < 16:
                return None, f"d_msa {d_msa}: the fused prologue takes a power-of-two width"
            return ("boltz2", None) if (why := _anthropic.missing("fpf_msa.boltz2", path="boltz2/opt/forward")) is None else (None, why)
        if biased:
            return None, (
                "projection biases with the division after the projection: the af3_torch / esmfold2 kernels have no projection bias, "
                "and RoseTTAFold3's kit divides by the MSA depth (a scalar) instead of the pair counts"
            )
        if (d_msa, d_hidden, d_pair) == (64, 32, 128):
            return ("af3", None) if (why := _anthropic.missing("af3t_opm", path=_AF3T_KERNELS)) is None else (None, why)
        if d_msa == 128 and d_hidden == 32 and d_pair % 256 == 0:
            if self.count_offset is not None:
                return None, "count_offset: the esmfold2 kernel divides by clamp(n, 1)"
            return ("ef2", None) if (why := _anthropic.missing("ef2_msa_v2", path=_EF2_DRIVER)) is None else (None, why)
        if d_pair % 256 == 0 and (d_hidden * d_hidden) % 64 == 0 and self.count_offset is None:
            # the other widths of this form (IntelliFold2 256 / 32 / 512: no kit of its own): the esmfold2 kit's T12 lever
            # (ef2_msa.opm_core_t12: the module's LN and a | b GEMM, the cuBLAS outer GEMM, the Triton projection + bias / clamp(n, 1)
            # epilogue)
            return ("ef2_t12", None) if (why := _anthropic.missing("ef2_msa", path=_EF2_DRIVER)) is None else (None, why)
        return None, (
            f"(d_msa, d_hidden, d_pair) = ({d_msa}, {d_hidden}, {d_pair}) dividing after the projection: the kits' kernels take "
            "(64, 32, 128) (af3_torch) or d_pair a multiple of 256 (esmfold2); OpenDDE's 384 has no kit"
        )

    def _supports_anthropic(self, msa, mask=None, token_asym_id=None, residual=None) -> str | None:
        return self._anthropic_route(msa, mask, residual)[1]

    def _anthropic_key(self) -> tuple:
        return tuple((*_capture.tensor_id(p), p.dtype) for p in self.parameters())

    def _forward_anthropic(self, msa, mask=None, token_asym_id=None, residual=None) -> torch.Tensor:
        if self.dead and residual is not None:  # inference only: a dead instance returns the residual input (as the reference does)
            return residual
        route, _ = self._anthropic_route(msa, mask, residual)
        if mask is None:
            mask = torch.ones(msa.shape[:3], dtype=torch.bool, device=msa.device)
        interchain = self._interchain(token_asym_id)
        if route == "boltz2":
            pair = self._anthropic_boltz2(msa, mask)
        elif route == "af3":
            pair = self._anthropic_af3(msa, mask)
        elif route == "ef2_t12":
            pair = self._anthropic_ef2_t12(msa, mask)
        else:
            pair = self._anthropic_ef2(msa, mask, None if interchain else residual)
            if not interchain and residual is not None:
                return pair
        if interchain:
            pair = pair * (cast(torch.Tensor, token_asym_id)[:, :, None] == cast(torch.Tensor, token_asym_id)[:, None, :])[..., None].to(
                pair.dtype
            )
        return residual + pair if residual is not None else pair

    def _anthropic_boltz2(self, msa, mask):
        """The boltz2 kit's entry point on a namespace of Boltz-2's attribute schema (norm / proj_a / proj_b / proj_o / c_hidden); the kit
        caches its weight pack on that object, so a new one is made when the parameters change."""
        from types import SimpleNamespace

        from foldjet_engine.modules import _anthropic

        kit = _anthropic.load("fpf_msa.boltz2", path="boltz2/opt/forward")
        key = self._anthropic_key()
        if getattr(self, "_anthropic_ns_key", None) != key:
            self._anthropic_ns = SimpleNamespace(
                norm=self.ln_msa, proj_a=self.to_left, proj_b=self.to_right, proj_o=self.to_out, c_hidden=self.group_width
            )
            self._anthropic_ns_key = key
        with master_autocast(msa, self):
            return kit.outer_product_mean(self._anthropic_ns, msa.contiguous(), mask.to(msa.dtype).contiguous(), None)

    def _anthropic_af3(self, msa, mask):
        """The af3_torch kit's OPM kernels, driven as its ``af3t_msa.opm_kernels`` does (per sample: ln_proj2, then per chunk of 256 left
        tokens one cuBLAS bf16 GEMM and opm_out)."""
        from foldjet_engine.modules import _anthropic

        ko = _anthropic.load("af3t_opm", path=_AF3T_KERNELS)
        key = self._anthropic_key()
        if getattr(self, "_anthropic_w_key", None) != key:
            with torch.no_grad():
                self._anthropic_w = {
                    "WT": torch.cat([self.to_left.weight, self.to_right.weight], 0).to(torch.bfloat16).t().contiguous(),  # [c_m, 2c]
                    "W16": self.to_out.weight.to(torch.bfloat16).t().contiguous(),  # [c*c, c_z], rows (c, e)
                    "bias": self.to_out.bias.float().contiguous(),
                    "lnw": self.ln_msa.weight.float().contiguous(),
                    "lnb": self.ln_msa.bias.float().contiguous(),
                }
            self._anthropic_w_key = key
        W = self._anthropic_w
        B, S, N, _ = msa.shape
        CO, F = self.group_width, self.to_out.weight.shape[0]
        rows = min(256, N)
        eps = 0.0 if self.count_offset is None else float(self.count_offset)
        outs = []
        with torch.autocast("cuda", enabled=False):
            for b in range(B):
                m_b = mask[b].to(torch.bfloat16).contiguous()
                LT, R = ko.ln_proj2(msa[b].contiguous(), W["lnw"], W["lnb"], W["WT"], m_b, float(self.ln_msa.eps), BA=64, num_warps=4)
                norm = torch.mm(m_b.t(), m_b)  # exact integer counts in bf16 (the kit's _mask_norm)
                norm16 = (norm.clamp(min=1) if self.count_offset is None else norm).contiguous()
                A, Bm = LT.view(N * CO, S), R.view(S, N * CO)
                T = torch.empty((rows * CO, N * CO), device=msa.device, dtype=torch.bfloat16)
                dst = torch.empty((N, N, F), device=msa.device, dtype=torch.float32)
                for b0 in range(0, N, rows):
                    nb = min(rows, N - b0)
                    torch.mm(A[b0 * CO : (b0 + nb) * CO], Bm, out=T[: nb * CO])
                    ko.opm_out(T[: nb * CO], W["W16"], W["bias"], norm16, eps, b0, nb, N, dst, False, BD=64, num_warps=4)
                outs.append(dst.to(msa.dtype))
        return torch.stack(outs, 0)

    def _anthropic_ef2_t12(self, msa, mask):
        """The esmfold2 kit's ``ef2_msa.opm_core_t12`` per sample on its token-major layout ([1, L, M, c_m]); ESMFold2's attribute schema
        (norm / W = [a | b] / Wout / d_hidden) on a namespace (the kit caches its bf16 Wout on it)."""
        from types import SimpleNamespace

        from foldjet_engine.modules import _anthropic

        kit = _anthropic.load("ef2_msa", path=_EF2_DRIVER)
        key = self._anthropic_key()
        if getattr(self, "_anthropic_t12_key", None) != key:
            with torch.no_grad():
                w = torch.cat([self.to_left.weight, self.to_right.weight], 0)  # ESMFold2's W: [a | b] rows
            self._anthropic_t12 = SimpleNamespace(
                W=lambda x, _w=w: F.linear(x, _w.to(x.dtype)), Wout=self.to_out, norm=self.ln_msa, d_hidden=self.group_width
            )
            self._anthropic_t12_key = key
        outs = []
        with master_autocast(msa, self):
            for b in range(msa.shape[0]):
                m_t = msa[b].transpose(0, 1).contiguous()[None]  # [1, L, M, c_m]
                mk = mask[b].transpose(0, 1).float().contiguous()[None]  # [1, L, M]
                outs.append(kit.opm_core_t12(self._anthropic_t12, m_t, mk))
        return torch.cat(outs, 0)

    def _anthropic_ef2(self, msa, mask, residual):
        """The esmfold2 kit's ``opm_fused`` on its token-major layout ([1, L, M, c_m]) per sample; the pair residual in its epilogue."""
        from types import SimpleNamespace

        from foldjet_engine.modules import _anthropic

        kit = _anthropic.load("ef2_msa_v2", path=_EF2_DRIVER)
        key = self._anthropic_key()
        if getattr(self, "_anthropic_ns_key", None) != key:
            with torch.no_grad():
                w = torch.cat([self.to_left.weight, self.to_right.weight], 0)  # ESMFold2's W: [a | b] rows
            self._anthropic_ns = SimpleNamespace(
                W=SimpleNamespace(weight=w, bias=None),
                Wout=self.to_out,
                norm=self.ln_msa,
                d_hidden=self.group_width,
                _chunk_size=None,
                divide_outer_before_proj=False,
            )
            self._anthropic_ns_key = key
        outs = []
        with master_autocast(msa, self):
            for b in range(msa.shape[0]):
                m_t = msa[b].transpose(0, 1).contiguous()[None]  # [1, L, M, c_m]
                mk = mask[b].transpose(0, 1).float().contiguous()[None]  # [1, L, M]
                pair = None if residual is None else residual[b : b + 1].contiguous()
                outs.append(kit.opm_fused(self._anthropic_ns, m_t, mk, pair))
        return torch.cat(outs, 0)

    def _interchain(self, token_asym_id) -> bool:
        return bool(self.mask_interchain and token_asym_id is not None)

    def _common_refusal(self, msa, mask, residual) -> str | None:
        if not msa.is_cuda:
            return "the kernels run on CUDA tensors only"
        if msa.dtype != torch.bfloat16:
            return f"dtype {msa.dtype}: the kernels take bfloat16 activations (no fp32 OuterProductMean kernel)"
        if msa.dim() != 4:
            return f"msa must be [B, M, L, d_msa], got {tuple(msa.shape)}"
        if mask is not None and (mask.dtype != torch.bool or tuple(mask.shape) != tuple(msa.shape[:3])):
            return "mask must be a bool [B, M, L] mask"
        if residual is not None and residual.dtype != msa.dtype:
            return "the pair residual must be in the msa's dtype"
        return None

    def _cuda_route(self, msa, mask, token_asym_id, residual):
        """``(kernel name, None)`` for the path that serves the call, or ``(None, why not)``. A B > 1 call on an H100 that no path
        takes whole runs one sample at a time (``"per_sample"``) when sample 0 is served (the samples have the same shapes)."""
        route, why = self._cuda_route_one(msa, mask, token_asym_id, residual)
        if route is None and _h100_batch(msa) and self._cuda_route_one(*_sample(0, msa, mask, token_asym_id, residual))[0] is not None:
            return "per_sample", None
        return route, why

    def _cuda_route_one(self, msa, mask, token_asym_id, residual):
        """``(kernel name, None)`` for the H100 path that serves the call, or ``(None, why not)``."""
        why = self._common_refusal(msa, mask, residual)
        if why is not None:
            return None, why
        if self._small_s_form(token_asym_id) and torch.cuda.get_device_capability(msa.device) == (9, 0):
            # AlphaFold 2's outer product mean of a SHALLOW MSA (a design run: 1-2 rows): the out-projection folded through the left
            # factor, three CUDA passes over the pair tensors, forward + backward (kernels.outer_product_mean.small_s)
            from foldjet_engine.kernels.outer_product_mean import small_s

            why = small_s.refusal(msa, self.to_left.weight.shape[0], self.to_out.weight.shape[0])
            if why is None:
                return "small_s", None
        if a100(msa) or sm120(msa) or sm86(
            msa
        ):  # A100 / RTX 5090 / A5000, A6000 (the sm_120a / sm_86 builds of the sm_80 sources): kernels.integrations.opm_sm80 (forward + backward)
            if self.groups > 1:  # Chai-1: kernels.outer_product_mean.chai on its sm_80 passes (cuda/chai_sm80)
                from foldjet_engine.kernels.outer_product_mean import chai

                if chai.serves(self, msa, mask, training=torch.is_grad_enabled(), interchain=self._interchain(token_asym_id)):
                    return "chai", None
                return None, (
                    f"grouped OPM (groups {self.groups} x {self.group_width}, d_msa {msa.shape[-1]}, d_pair {self.to_out.weight.shape[0]}, N "
                    f"{msa.shape[2]}, batch {msa.shape[0]}): the A100 / RTX 5090 Chai-1 passes take 8 x 8 groups, d_msa 64, d_pair a multiple of 256, N % 64, batch 1"
                )
            from foldjet_engine.kernels.integrations import opm_sm80

            why = opm_sm80.refusal(self, msa, mask, token_asym_id, residual)
            return ("sm80", None) if why is None else (None, f"opm_sm80: {why}")
        if b200(msa):  # B200: kernels.integrations.opm_sm100 (groups 1) / outer_product_mean.chai_sm100 (Chai-1)
            if self.groups > 1:
                from foldjet_engine.kernels.outer_product_mean import chai_sm100

                if chai_sm100.serves(self, msa, mask):
                    return "chai_sm100", None
                return None, (
                    f"grouped OPM (groups {self.groups} x {self.group_width}, d_msa {msa.shape[-1]}, d_pair {self.to_out.weight.shape[0]}): "
                    f"the B200 Chai-1 kernels take 8 x 8 groups, d_msa 64, d_pair in {chai_sm100.D_PAIR}, no projection bias"
                )
            from foldjet_engine.kernels.integrations import opm_sm100

            why = opm_sm100.refusal(msa, self.to_left.weight.shape[1], self.to_left.weight.shape[0], self.to_out.weight.shape[0])
            return ("sm100", None) if why is None else (None, f"opm_sm100: {why}")
        if torch.cuda.get_device_capability(msa.device) != (9, 0):
            return None, "the cuda backend is the H100 (sm_90a) kernels"
        from foldjet_engine.kernels.integrations import opm_train
        from foldjet_engine.kernels.outer_product_mean import chai, composed

        grad = torch.is_grad_enabled()
        interchain = self._interchain(token_asym_id)
        dims = (self.to_left.weight.shape[1], self.to_left.weight.shape[0], self.to_out.weight.shape[0])
        custom = self.count_offset is not None
        # composed.inference runs the module's own LayerNorm and torch.mm on the parameters: outside autocast they must be in msa's dtype
        same_dtype = torch.is_autocast_enabled("cuda") or self.to_left.weight.dtype == msa.dtype
        if self.groups > 1:
            if chai.serves(self, msa, mask, training=grad, interchain=interchain):
                return "chai", None
            return None, (
                f"grouped OPM (groups {self.groups} x {self.group_width}, d_msa {msa.shape[-1]}, N {msa.shape[2]}, batch {msa.shape[0]}"
                f", grad {grad}): the Chai-1 kernels take 8 x 8 groups, d_msa 64, N % 64, batch 1 (training without interchain)"
            )
        from foldjet_engine.kernels.integrations import opm_x_h100

        if opm_x_h100.refusal(self, msa, mask, token_asym_id, residual) is None:  # d_msa 192 / d_pair 448 (Mol-1)
            return "x_h100", None
        why = opm_train.refusal(
            msa,
            *dims,
            interchain=interchain if grad or self.to_left.bias is None else False,
            normalize_before_proj=self.normalize_before_proj,
            custom_divisor=custom,
        )
        if self.to_left.bias is None:
            if why is None:
                return "opm_train", None
            if not grad and same_dtype and composed.serves(self, msa, mask):
                return "composed", None
            return None, f"opm_train: {why}" + ("" if not grad else " (training: no other OPM backward on H100)")
        if grad:
            return ("opm_train", None) if why is None else (None, f"projection-bias OPM training: opm_train: {why}")
        if composed.biased_wide_serves(self, msa, mask):
            return "biased_wide", None
        if same_dtype and composed.serves(self, msa, mask):
            return "composed", None
        return None, "projection-bias OPM inference: neither the wide composition nor the composed path serves it"

    def _small_s_form(self, token_asym_id) -> bool:
        """AlphaFold 2's form: biased projections, the pair count (+ ``count_offset``) divided out AFTER the out-projection."""
        return (
            self.groups == 1
            and not self.normalize_before_proj
            and self.count_offset is not None
            and self.to_left.bias is not None
            and not self._interchain(token_asym_id)
        )

    #: dtype of the update the shallow-MSA route returns when it is not given a residual (``None``: the MSA's); the AF2 connector asks for
    #: float32, the dtype of the pair stream it is added into, so the update is rounded once (by the kernels' own bf16 operands) and not
    #: again to bf16
    update_dtype: torch.dtype | None = None

    def _forward_small_s(self, msa, mask, residual) -> torch.Tensor:
        """The shallow-MSA route: the module's own LayerNorm / projections / mask (torch, autograd), then ``small_s.pair_update``."""
        from foldjet_engine.kernels.outer_product_mean import small_s

        with master_autocast(msa, self):
            m = self.ln_msa(msa)
            left, right = self.to_left(m), self.to_right(m)
            if mask is None:
                mask = torch.ones(msa.shape[:3], dtype=torch.bool, device=msa.device)
            left, right = left * mask[..., None], right * mask[..., None]
            n = msa.shape[2]
            pair = small_s.pair_update(
                left[0], right[0], self.to_out.weight.to(left.dtype), self.to_out.bias, mask[0], float(self.count_offset or 0.0)
            ).view(1, n, n, -1)
        if residual is not None:
            return residual + pair.to(residual.dtype)
        return pair.to(self.update_dtype or msa.dtype)

    def _supports_cuda(self, msa, mask=None, token_asym_id=None, residual=None) -> str | None:
        return self._cuda_route(msa, mask, token_asym_id, residual)[1]

    def _forward_cuda(self, msa, mask=None, token_asym_id=None, residual=None) -> torch.Tensor:
        if self.dead and residual is not None and not (self.training or torch.is_grad_enabled()):
            return residual
        from foldjet_engine.kernels.integrations import opm_train
        from foldjet_engine.kernels.outer_product_mean import chai, composed

        route, _ = self._cuda_route(msa, mask, token_asym_id, residual)
        if route == "small_s":
            return self._forward_small_s(msa, mask, residual)
        if route == "per_sample":
            return torch.cat([self._forward_cuda(*_sample(b, msa, mask, token_asym_id, residual)) for b in range(msa.shape[0])])
        if route == "x_h100":
            from foldjet_engine.kernels.integrations import opm_x_h100

            if torch.is_grad_enabled():
                return opm_x_h100.update_train(self, msa, mask, residual)
            return opm_x_h100.update_inference(self, msa, mask, residual)
        if route == "sm80":
            from foldjet_engine.kernels.integrations import opm_sm80

            if torch.is_grad_enabled():
                return opm_sm80.update_train(self, msa, mask, residual)
            return opm_sm80.update_inference(self, msa, mask, residual)
        if route == "sm100":
            from foldjet_engine.kernels.integrations import opm_sm100

            return opm_sm100.outer_product_mean(self, msa, mask, residual, token_asym_id if self._interchain(token_asym_id) else None)
        if route == "chai_sm100":
            from foldjet_engine.kernels.outer_product_mean import chai_sm100

            return chai_sm100.forward(self, msa, mask, token_asym_id, residual)
        if route == "chai":
            return chai.forward(self, msa, mask, token_asym_id, residual)
        if route == "composed":
            return composed.inference(self, msa, mask, token_asym_id, residual)
        if route == "biased_wide":
            return composed.biased_wide(self, msa, mask, token_asym_id, residual)
        # opm_train (never with the interchain mask: _cuda_route refuses it there); the residual is fused in its epilogue
        full = mask if mask is not None else torch.ones(msa.shape[:3], dtype=torch.bool, device=msa.device)
        return opm_train.outer_product_mean(self, msa, full, residual=residual)

    def _supports_triton(self, msa, mask=None, token_asym_id=None, residual=None) -> str | None:
        why = self._common_refusal(msa, mask, residual)
        if why is not None:
            return why
        from foldjet_engine.kernels.outer_product_mean.triton.main import refusal

        return refusal(
            msa,
            self.to_left.weight.shape[0],
            self.to_out.weight.shape[0],
            interchain=self._interchain(token_asym_id),
            residual=residual,
            groups=self.groups,
        )

    def _forward_triton(self, msa, mask=None, token_asym_id=None, residual=None) -> torch.Tensor:
        if self.dead and residual is not None and not (self.training or torch.is_grad_enabled()):
            return residual
        from foldjet_engine.kernels.outer_product_mean.triton.main import triton_outer_product_mean

        options = {}
        if self.groups > 1:
            options = {
                "groups": self.groups,
                "product_norm_weight": self.product_norm.weight,
                "product_norm_bias": self.product_norm.bias,
                "product_norm_eps": float(self.product_norm.eps),
            }
        return triton_outer_product_mean(
            msa,
            mask,
            self.ln_msa.weight,
            self.ln_msa.bias,
            self.to_left.weight,
            self.to_right.weight,
            self.to_out.weight,
            self.to_out.bias,
            residual,
            eps=float(self.ln_msa.eps),
            normalize_before_proj=self.normalize_before_proj,
            b_left=self.to_left.bias,
            b_right=self.to_right.bias,
            count_offset=self.count_offset,
            **options,
        )

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        depth, d_msa = depth or 1, self.ln_msa.normalized_shape[0]
        return {
            "msa": random_input((samples, depth, length, d_msa), dtype=dtype, device=device, generator=generator),
            "mask": key_mask(samples * depth, length, device=device).view(samples, depth, length),
        }


class MSAPairWeightedAveraging(BackendModule, MasterWeights):
    """MSA pair-weighted averaging::

        v = W_v LN(msa)                                   # [B, M, L, H, D]
        w = softmax_j(W_b LN_p(pair) masked)              # [B, H, L, L], masked keys at the dtype's min
        o = sigmoid(W_g LN(msa)) * sum_j w[h, i, j] v[m, j, h]
        return msa + drop_msa(W_o o)                      # row-broadcast dropout (training, p_drop)

    ``ln_pair`` has no offset: it feeds only the softmax logits (``to_bias`` has no bias), and an offset beta adds the same ``Wb_h . beta``
    to every key's logit of head h, which softmax over keys cancels exactly.

    Parameters
    ----------
    d_msa : int
        Dimension of MSA representation.
    d_pair : int
        Dimension of pair representation.
    n_head : int
        Number of heads.
    d_hidden : int, optional
        Per-head hidden dimension. Defaults to ``d_msa // n_head``.
    p_drop : float
        Row dropout of the update (training only).

    """

    # history: docs/version_history/modules.msa.md
    version = 2  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {
        "cuda:a100_sm80": 4,  # the sigmoid / SiLU of the row and epilogue passes as ex2 + rcp (__fdividef); inference past L 2048 (bf16 logits staged in the output rows when the shared-memory row does not fit)
        "cuda:h100_sm90": 11,  # (merged: design 9 = the CUDA pair backward at every native training shape, no Triton pair backward on H100; B > 1 one sample at a time; padding of a length that is not a multiple of 128) + inference at N 192 / 320 / 448: pwa_fwd64 with a 6-slot ring, N 192 on it from S 512, N 448 on the split route from S 1024, measured cuBLASLt configurations of o at N 448, 4-warp pair softmax. Training unchanged
        "cuda:5090_sm120": 5,  # the sigmoid / SiLU of the row and epilogue passes as ex2 + rcp (__fdividef); inference past the shared-memory logit row up to the card memory (GLOB staging in the output rows)
        "cuda:b200_sm100": 21,  # N 128 inference: o = w . v and the gate pass in one launch (pwa_ctr_gate)
        "cuda:a5000_sm86": 1,  # the BIG width (d_msa 256, d_pair 512) at N 128 inference: o = w . v and the gate pass in one kernel on the natural [v | g] projection (pwa_wide_sm80 / wide_gate_sm86)
        "cuda:a6000_sm86": 1,
    }

    #: "cuda": the H100 kernels (kernels.integrations.pwa_train / pwa_wide); "triton": kernels.pair_weighted_averaging.triton (see the
    #: _supports_ docstrings for the ranges). "anthropic" (inference only): the model kits' own masked PWA kernels (see
    #: _supports_anthropic).
    backends = ("pytorch", "anthropic", "cuda", "triton")

    # ------------------------------------------------------------------------------------------------------------------ anthropic
    def _anthropic_route(self, msa, pair, mask) -> tuple[str | None, str | None]:
        """``("boltz2" | "ef2", None)`` or ``(None, reason)``. The module is model-agnostic: the masked kernels of the kits whose models its
        rows serve --
          d_msa 64, 8 heads x 32 (Boltz-2, RoseTTAFold3, MiniWorld)  the boltz2 kit's ``fpf_msa.boltz2.msa_pair_weighted_avg``
              (``opt_core.ops.msa_pwa`` form ``masked``: torch LN_z / proj_z / masked fp32 softmax, the fused LN_m -> v | sigmoid(g)
              prologue, the contraction + gate + proj_o kernel);
          d_msa 128, d_pair 256, 8 heads x 2^k (ESMFold2; Protenix-v2 at 8 x 8: its own kit's MSA cells take no mask)  the esmfold2 kit's
              ``ef2_msa_v2.pwa_fused`` (LN + Wv | Wg producer, LN_z + bias + key mask + fp32 softmax kernel, cuBLAS bmm, gate + Wout +
              residual epilogue).
        Not served: the af3_torch kit fuses only the LN prologues (the rest is stock torch), Protenix's / AF3's 8 x 8 core form takes no
        mask, Chai-1's kit has no PWA kernel."""
        from foldjet_engine.modules import _anthropic

        if torch.is_grad_enabled():
            return None, "inference only (no kit carries a pair-weighted-averaging backward): call under torch.no_grad() / inference_mode"
        if not msa.is_cuda:
            return None, "the release's kernels run on CUDA tensors only"
        if msa.dtype != torch.bfloat16 or pair.dtype != torch.bfloat16:
            return None, f"dtype {msa.dtype} / {pair.dtype}: the kits' PWA kernels take bfloat16 activations (bf16 autocast)"
        if msa.dim() != 4 or pair.dim() != 4:
            return None, "msa must be [B, M, L, d_msa] and pair [B, L, L, d_pair]"
        if mask is not None and (mask.dtype != torch.bool or tuple(mask.shape) != (msa.shape[0], msa.shape[2])):
            return None, "mask must be a bool [B, L] key mask"
        if self.training and self.drop_msa.p_drop > 0:
            return None, "the row dropout is live (training mode): inference only"
        d_msa, d_pair, H, D = self._widths()
        if self.anthropic_word == "exact" and (d_msa, d_pair, H, D) == (64, 128, 8, 32):
            # the exact tier: opt_core.ops.msa_pwa2 (the boltz2 kit's pwa2x cell: torch LN / proj_z / masked softmax, Triton v | g, the
            # K = N contraction in a cuBLAS summation structure, proj_o)
            return ("pwa2", None) if (why := _anthropic.missing("opt_core.ops.msa_pwa2")) is None else (None, why)
        if (d_msa, H, D) == (64, 8, 32):
            return ("boltz2", None) if (why := _anthropic.missing("fpf_msa.boltz2", path="boltz2/opt/forward")) is None else (None, why)
        if d_msa == 128 and d_pair == 256 and not (H * D) & (H * D - 1) and H * D <= 256 and not D & (D - 1):
            return ("ef2", None) if (why := _anthropic.missing("ef2_msa_v2", path=_EF2_DRIVER)) is None else (None, why)
        if d_msa == 64 and d_pair == 128 and H <= 16 and 2 * H * D >= 16 and not (2 * H * D) & (2 * H * D - 1):
            # AlphaFold 3 / OpenFold3 / Protenix-v1 (8 x 8): the af3_torch kit's MSAAttention path (levers pwa_lnl + pwa_msa:
            # lnl_fused.ln_linear for LN(pair) -> logits planes and LN(msa) -> v | gate; softmax, the weighted sum, the gate and the
            # out-projection its torch statements)
            return ("af3", None) if (why := _anthropic.missing("lnl_fused", path=_AF3T_KERNELS)) is None else (None, why)
        if D and not D & (D - 1) and D <= 64:
            # the other widths (OpenDDE 128 / 384, IntelliFold2 256 / 512: no kit of their own): the esmfold2 kit's T13 lever
            # (ef2_msa.pwa_core_t13: the module's LN / bias projection / masked fp32 softmax / v / gate, the Triton weighted-sum x gate
            # kernel, the module's out-projection)
            return ("ef2_t13", None) if (why := _anthropic.missing("ef2_msa", path=_EF2_DRIVER)) is None else (None, why)
        return None, (
            f"d_msa {d_msa}, d_pair {d_pair}, {H} heads x {D}: the kits' masked PWA kernels take d_msa 64 with 8 x 32 (boltz2), "
            "d_msa 64 / d_pair 128 (af3_torch's fused prologues), d_msa 128 / d_pair 256 (esmfold2 v2) or power-of-two heads <= 64 "
            "(esmfold2 T13)"
        )

    def _supports_anthropic(self, msa, pair, mask=None) -> str | None:
        return self._anthropic_route(msa, pair, mask)[1]

    def _anthropic_af3(self, msa, pair, mask):
        """af3_torch's ``_msaattn_forward`` with both fused prologues on (per sample: the kit's kernels are unbatched), the module's key
        mask added as the kit adds its MSA-derived one (``+ 1e9 * (mask - 1)``)."""
        from foldjet_engine.modules import _anthropic

        kit = _anthropic.load("lnl_fused", path=_AF3T_KERNELS)
        H, D = self.n_head, self._widths()[3]
        key = tuple((*_capture.tensor_id(p), p.dtype) for p in self.parameters())
        if getattr(self, "_anthropic_af3_key", None) != key:
            with torch.no_grad():
                C = self.to_bias.weight.shape[1]
                wb = torch.zeros(max(16, 1 << (H - 1).bit_length()), C, device=msa.device, dtype=torch.bfloat16)  # zero-padded logit planes
                wb[:H] = self.to_bias.weight.to(torch.bfloat16)
                self._anthropic_af3_w = {
                    "Wb": wb,
                    "lnw_z": self.ln_pair.weight.float().contiguous(),
                    "lnb_z": torch.zeros_like(self.ln_pair.weight, dtype=torch.float32),
                    "Wvg": torch.cat([self.to_value.weight, self.to_gate.weight], 0).to(torch.bfloat16).contiguous(),
                    "lnw_m": self.ln_msa.weight.float().contiguous(),
                    "lnb_m": self.ln_msa.bias.float().contiguous(),
                }
            self._anthropic_af3_key = key
        W = self._anthropic_af3_w
        HD = H * D
        outs = []
        with master_autocast(msa, self):
            for b in range(msa.shape[0]):
                _, planes = kit.ln_linear(pair[b].contiguous(), W["lnw_z"], W["lnb_z"], W["Wb"], eps=self.ln_pair.eps, planes=True)
                logits = planes[:H].float()
                if mask is not None:
                    logits = logits + 1e9 * (mask[b].float() - 1.0)
                weights = torch.softmax(logits, dim=-1)  # [H, i, j] over the keys j
                _, vg = kit.ln_linear(msa[b].contiguous(), W["lnw_m"], W["lnb_m"], W["Wvg"], eps=self.ln_msa.eps)  # [M, L, 2 H D] bf16
                v, gate = vg[..., :HD].unflatten(-1, (H, D)), vg[..., HD:]
                v_avg = torch.einsum("hqk,bkhc->bqhc", weights, v).reshape(*v.shape[:2], HD)
                outs.append(msa[b] + self.to_out(v_avg * torch.sigmoid(gate)))
        return torch.stack(outs, 0)

    #: The release tier the ``"anthropic"`` backend asks for: ``"fast"`` (default, the tier every anthropic backend takes) or ``"exact"``
    #: (the 64 / 128 / 8 x 32 cell on ``opt_core.ops.msa_pwa2``, the exact-tier replica of the stock statements).
    anthropic_word: str = "fast"

    def _anthropic_ef2_t13(self, msa, pair, mask):
        """The esmfold2 kit's ``ef2_msa.pwa_core_t13`` per sample on its token-major layout; ESMFold2's attribute schema on a namespace
        (compute_bias = LN_z + the bias projection); it returns the update (``Wout(o)``), the residual is the module's."""
        from types import SimpleNamespace

        from foldjet_engine.modules import _anthropic

        kit = _anthropic.load("ef2_msa", path=_EF2_DRIVER)
        if getattr(self, "_anthropic_t13", None) is None:
            self._anthropic_t13 = SimpleNamespace(
                n_heads=self.n_head,
                head_width=self._widths()[3],
                Wv=self.to_value,
                Wgate=self.to_gate,
                Wout=self.to_out,
                norm_single=self.ln_msa,
                compute_bias=lambda z: self.to_bias(self.ln_pair(z)),
            )
        B, _, L, _ = msa.shape
        if mask is None:
            mask = torch.ones((B, L), dtype=torch.bool, device=msa.device)
        outs = []
        with master_autocast(msa, self):
            for b in range(B):
                m_t = msa[b].transpose(0, 1).contiguous()[None]  # [1, L, M, c_m]
                pm = mask[b][None, None, :].expand(1, L, L)  # row i's keys j
                upd = kit.pwa_core_t13(self._anthropic_t13, m_t, pair[b : b + 1].contiguous(), pm)  # [1, L, M, c_m]
                outs.append(msa[b] + upd[0].transpose(0, 1))
        return torch.stack(outs, 0)

    def _anthropic_pwa2(self, msa, pair, pair_mask):
        """``opt_core.ops.msa_pwa2.pwa_forward`` per sample (Boltz-2's attribute schema; batch 1 per call), the unchunked path. The kit's
        adapter (boltz2 ``msa2.py`` pwa2x) picks the K = N summation structure by a run-time bit-compare against Boltz's stock statements
        and pins torch 2.12 / CUDA 13.0 as its vouch envelope; the kernels themselves are Triton JIT with no version check, and the
        structure here is the cell's own first candidate (``distinct_candidates(N)[0]``, cuBLAS's likeliest for the class)."""
        from foldjet_engine.modules import _anthropic

        P = _anthropic.load("opt_core.ops.msa_pwa2")
        ns = self._anthropic_ns("boltz2")
        kmode, R = P.distinct_candidates(int(msa.shape[2]))[0]
        outs = []
        with master_autocast(msa, self):
            for b in range(msa.shape[0]):
                upd = P.pwa_forward(
                    ns,
                    msa[b : b + 1].contiguous(),
                    pair[b : b + 1].contiguous(),
                    pair_mask[b : b + 1].to(torch.float32),
                    False,
                    kmode=kmode,
                    R=R,
                )
                outs.append(msa[b : b + 1] + upd)
        return torch.cat(outs, 0)

    def _anthropic_ns(self, kind: str):
        from types import SimpleNamespace

        key = (kind, *((*_capture.tensor_id(p), p.dtype) for p in self.parameters()))
        if getattr(self, "_anthropic_ns_key", None) != key:  # the kits cache their weight packs on this object: a new one per parameter set
            H, D = self.n_head, self._widths()[3]
            if kind == "boltz2":
                ns = SimpleNamespace(
                    norm_m=self.ln_msa,
                    proj_m=self.to_value,
                    proj_g=self.to_gate,
                    norm_z=self.ln_pair,
                    proj_z=self.to_bias,
                    proj_o=self.to_out,
                    inf=1e6,
                    num_heads=H,
                    c_h=D,
                )
            else:
                ns = SimpleNamespace(
                    n_heads=H,
                    head_width=D,
                    Wv=self.to_value,
                    Wgate=self.to_gate,
                    Wout=self.to_out,
                    compute_bias=(self.ln_pair, self.to_bias),
                    norm_single=self.ln_msa,
                )
            self._anthropic_ns_obj, self._anthropic_ns_key = ns, key
        return self._anthropic_ns_obj

    def _forward_anthropic(self, msa, pair, mask=None) -> torch.Tensor:
        if self.dead:  # inference only: a dead instance returns the residual input (as the reference does)
            return msa
        from foldjet_engine.modules import _anthropic

        route, _ = self._anthropic_route(msa, pair, mask)
        B, _, L, _ = msa.shape
        if mask is None:
            mask = torch.ones((B, L), dtype=torch.bool, device=msa.device)
        pair_mask = mask[:, None, :].expand(B, L, L)  # row i's keys j: the module's key mask
        if route == "af3":
            return self._anthropic_af3(msa, pair, mask)
        if route == "ef2_t13":
            return self._anthropic_ef2_t13(msa, pair, mask)
        if route == "pwa2":
            return self._anthropic_pwa2(msa, pair, pair_mask)
        ns = self._anthropic_ns(cast(str, route))  # a supported call has a route
        with master_autocast(msa, self):
            if route == "boltz2":
                kit = _anthropic.load("fpf_msa.boltz2", path="boltz2/opt/forward")
                return msa + kit.msa_pair_weighted_avg(ns, msa.contiguous(), pair.contiguous(), pair_mask.to(torch.float32), False)
            kit = _anthropic.load("ef2_msa_v2", path=_EF2_DRIVER)
            outs = []
            for b in range(B):  # the kit's token-major layout [1, L, M, c_m], batch 1; it returns m + pwa
                m_t = msa[b].transpose(0, 1).contiguous()[None]
                outs.append(kit.pwa_fused(ns, m_t, pair[b : b + 1].contiguous(), pair_mask[b : b + 1].contiguous())[0].transpose(0, 1))
            return torch.stack(outs, 0)

    #: A numerically dead instance of a checkpoint (set by a model's checkpoint loader): inference returns the residual input.
    dead: bool = False

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        n_head: int = 8,
        d_hidden: int | None = None,
        *,
        p_drop: float = 0.0,
        master_weights: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.drop_msa = Dropout(broadcast_dim=1, p_drop=p_drop)

        if d_hidden is None:
            d_hidden = d_msa // n_head

        self.ln_msa = LayerNorm(d_msa)
        self.to_value = Linear(d_msa, d_hidden * n_head, bias=False, init="glorot")
        self.ln_pair = LayerNorm(d_pair, bias=False)
        self.to_bias = Linear(d_pair, n_head, bias=False, init="default")
        self.to_gate = Linear(d_msa, d_hidden * n_head, bias=False, init="gating")
        self.to_out = Linear(d_hidden * n_head, d_msa, bias=False, init="zero")
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints written before the offset was removed carry ln_pair.bias; it had no effect on the output, so dropping it is exact
        state_dict.pop(prefix + "ln_pair.bias", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _forward_pytorch(
        self,
        msa: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``msa`` ``[B, M, L, d_msa]``, ``pair`` ``[B, L, L, d_pair]``, ``mask`` ``[B, L]`` (bool). ALWAYS returns the residual output
        ``msa + drop_msa(pwa(msa, pair))``."""
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            msa_res = msa  # residual == the ORIGINAL input (before ln_msa rebinds `msa`)
            msa = self.ln_msa(msa)
            value = self.to_value(msa)
            value = rearrange(value, "B M L (H D) -> B M L H D", H=self.n_head)

            pair = self.ln_pair(pair)
            bias = self.to_bias(pair)
            bias = rearrange(bias, "B L1 L2 H -> B H L1 L2")

            if mask is not None:
                bias = bias.masked_fill(~mask[:, None, None, :], torch.finfo(bias.dtype).min)

            attention = F.softmax(bias, dim=-1)
            out = torch.einsum("bhij,bmjhd->bmihd", attention, value)

            gate = self.to_gate(msa)
            out = rearrange(out, "B M L H D -> B M L (H D)")
            out = sigmoid_gate(gate, out)
            out = self.drop_msa(self.to_out(out))
            return msa_res + out

    # ------------------------------------------------------------------------------------------------------------- engine kernels
    def _widths(self) -> tuple[int, int, int, int]:
        """(d_msa, d_pair, n_head, d_hidden per head)."""
        return (self.to_value.weight.shape[1], self.to_bias.weight.shape[1], self.n_head, self.to_value.weight.shape[0] // self.n_head)

    def stack_tile_shape(self, msa: torch.Tensor) -> tuple[int, int] | None:
        """``(S, N)`` a STACK of MSA blocks should carry its MSA at on the H100 cuda route (one batch, bf16): the shape every block of the stack pads this
        module's call to anyway (N a multiple of 128, S even). A caller that pads the MSA ONCE (zero MSA, False key mask), runs the blocks on the padded MSA
        (this module pads only the pair, the MSA transition runs on the padded rows) and reads the real region through views, replaces a pad copy and a
        cut copy of every block by one pad; the kernels and the real region's results are the per-call padded route's. None: not that route, or no padding
        needed."""
        if (
            self.backend != "cuda" or not msa.is_cuda or msa.dtype != torch.bfloat16 or msa.dim() != 4 or msa.shape[0] != 1
            or torch.cuda.get_device_capability(msa.device) != (9, 0)
        ):
            return None
        tile = _tile_shape(msa, self._widths())
        return tile if tile is not None and tile[0] == msa.shape[1] else None  # an odd depth pads its own row per call (a pad row carried through the stack is not the zero row)

    def _trains(self) -> bool:
        """The call takes the kernels' autograd function: grad recording, or the live row dropout of training mode."""
        return torch.is_grad_enabled() or (self.training and self.drop_msa.p_drop > 0)

    def _common_refusal(self, msa, pair, mask) -> str | None:
        if not msa.is_cuda:
            return "the kernels run on CUDA tensors only"
        if msa.dtype != torch.bfloat16 or pair.dtype != torch.bfloat16:
            return f"dtype {msa.dtype} / {pair.dtype}: the kernels take bfloat16 activations (no fp32 MSAPairWeightedAveraging kernel)"
        if msa.dim() != 4 or pair.dim() != 4:
            return "msa must be [B, M, L, d_msa] and pair [B, L, L, d_pair]"
        if mask is not None and (mask.dtype != torch.bool or tuple(mask.shape) != (msa.shape[0], msa.shape[2])):
            return "mask must be a bool [B, L] key mask"
        return None

    def _supports_cuda(self, msa, pair, mask=None) -> str | None:
        """``kernels.integrations.pwa_train`` (d_msa 64, d_pair 128, 8 heads x 32: N % 128, S even, N <= 8192 inference / 1024 training;
        d_pair 256 / 384 / 512 with pwa_wide's pair kernels: N <= 1024 training / 8192 inference) and ``pwa_wide`` (d_msa 64 / 128, d_pair
        128 / 256 / 384, 8 heads x 8 / 16, (128, 512, 8 x 8), (192, 448, 8 x 8), or d_msa 256, d_pair 512, 8 heads x 32 (the BIG build);
        N <= 1024 training / 8192 inference):
        bf16 activations, batch 1 per kernel call (B > 1 runs one sample at a time), sm_90a, forward + backward (the residual and the row
        dropout in the kernels)."""
        why = self._common_refusal(msa, pair, mask)
        if why is not None:
            return why
        if (
            a100(msa) or sm120(msa) or sm86(msa)
        ):  # A100 / RTX A5000, A6000 (sm_86) / RTX 5090 (the sm_120a build of the sm_80 sources): kernels.integrations.pwa_sm80 (forward + backward)
            from foldjet_engine.kernels.integrations import pwa_sm80

            why = pwa_sm80.refusal(self, msa, pair, mask)
            return None if why is None else f"pwa_sm80: {why}"
        if b200(msa):  # B200: kernels.integrations.pwa_sm100 (forward + backward, the residual and the row dropout in the kernels)
            from foldjet_engine.kernels.integrations import pwa_sm100

            why = pwa_sm100.refusal(msa, pair, *self._widths())
            return None if why is None else f"pwa_sm100: {why}"
        if torch.cuda.get_device_capability(msa.device) != (9, 0):
            return "the cuda backend is the H100 (sm_90a) kernels"
        from foldjet_engine.kernels.integrations import pwa_train

        if _h100_batch(msa):  # B > 1: one sample at a time (forward_cuda), each as its B == 1 call
            msa0, pair0 = _sample(0, msa, pair)
            return pwa_train.refusal(msa0, pair0, *self._widths())
        if _pair_short(msa, pair, self._widths()):  # a stack-padded MSA: the pair is padded to its width by _forward_cuda (the padded keys must be masked)
            if mask is None:
                return "a pair shorter than the MSA (a stack-padded MSA) needs the key mask"
            pair = pair.new_empty((1, msa.shape[2], msa.shape[2], 1))
        tiled = _tile_shape(msa, self._widths())
        if tiled is not None:  # padded to whole tiles by _forward_cuda: judge the padded shape
            msa, pair = msa.new_empty((1, tiled[0], tiled[1], 1)), pair.new_empty((1, tiled[1], tiled[1], 1))
        return pwa_train.refusal(msa, pair, *self._widths())

    def _forward_cuda(self, msa, pair, mask=None) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        if a100(msa) or sm120(msa) or sm86(msa):
            from foldjet_engine.kernels.integrations import pwa_sm80

            if self._trains():
                return pwa_sm80.update_train(self, msa, pair, mask)
            return pwa_sm80.update_inference(self, msa, pair, mask)
        if b200(msa):
            from foldjet_engine.kernels.integrations import pwa_sm100

            return pwa_sm100.pair_weighted_averaging(self, msa, pair, mask, train=self._trains())
        if _h100_batch(msa):  # the H100 kernels take one MSA stack per call
            return torch.cat([self._forward_cuda(*_sample(b, msa, pair, mask)) for b in range(msa.shape[0])])
        from foldjet_engine.kernels.integrations import pwa_train

        if _pair_short(msa, pair, self._widths()):  # the MSA entered whole tiles (a stack padded once): only the pair and its key mask are short
            extra = msa.shape[2] - pair.shape[1]
            return self._forward_cuda(msa, F.pad(pair, (0, 0, 0, extra, 0, extra)), mask)
        tiled = _tile_shape(msa, self._widths())
        if tiled is not None:  # N a multiple of 64 (a design model's bucket) or an odd depth: padded keys are masked, padded rows dropped
            s, n = msa.shape[1], msa.shape[2]
            key = torch.ones((1, n), dtype=torch.bool, device=msa.device) if mask is None else mask
            out = self._forward_cuda(
                F.pad(msa, (0, 0, 0, tiled[1] - n, 0, tiled[0] - s)),
                F.pad(pair, (0, 0, 0, tiled[1] - n, 0, tiled[1] - n)),
                F.pad(key, (0, tiled[1] - n)),
            )
            return out[:, :s, :n]
        if self._trains():
            return pwa_train.pair_weighted_averaging(self, msa, pair, mask)
        return pwa_train.pair_weighted_averaging_inference(self, msa, pair, mask)

    def _supports_triton(self, msa, pair, mask=None) -> str | None:
        """``kernels.pair_weighted_averaging.triton.main`` (forward + backward, the residual and the row dropout fused): bf16 activations,
        d_msa a power of two >= 16, d_hidden 1..128, n_head * d_hidden % 16, d_pair >= 16."""
        why = self._common_refusal(msa, pair, mask)
        if why is not None:
            return why
        from foldjet_engine.kernels.pair_weighted_averaging.triton.main import refusal

        return refusal(msa, pair, self.n_head, self._widths()[3])

    def _forward_triton(self, msa, pair, mask=None) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        from foldjet_engine.kernels.pair_weighted_averaging.triton.main import triton_pair_weighted_averaging

        p_drop = float(self.drop_msa.p_drop) if self.training else 0.0
        keep = None
        if p_drop > 0:  # the keep-mask Dropout(broadcast_dim=1) draws, broadcast over the MSA rows
            keep = torch.rand((msa.shape[0], msa.shape[2], msa.shape[3]), device=msa.device, dtype=msa.dtype) > p_drop
        return triton_pair_weighted_averaging(
            msa,
            pair,
            mask,
            self.ln_msa.weight,
            self.ln_msa.bias,
            self.to_value.weight,
            self.to_gate.weight,
            self.ln_pair.weight,
            self.to_bias.weight,
            self.to_out.weight,
            eps_msa=float(self.ln_msa.eps),
            eps_pair=float(self.ln_pair.eps),
            keep=keep,
            p_drop=p_drop,
        )

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        d_msa, d_pair = self.ln_msa.normalized_shape[0], self.ln_pair.normalized_shape[0]
        return {
            "msa": random_input((samples, depth or 1, length, d_msa), dtype=dtype, device=device, generator=generator),
            "pair": random_input((samples, length, length, d_pair), dtype=dtype, device=device, generator=generator),
            "mask": key_mask(samples, length, device=device),
        }


# ================================================================================================ AlphaFold 2's MSA attentions
#: AlphaFold 2's additive key mask: a masked key's logit gets ``1e9 * (mask - 1)`` (``alphafold/model/modules.py``:
#: ``bias = (1e9 * (msa_mask - 1.))[:, None, None, :]``). AlphaFold 2 never fills the dtype's minimum.
AF2_MASK_BIAS = 1.0e9
#: :class:`MSAColumnAttention` on ``"cuda"``: the H100 core's query tile is 128 MSA rows, so a shallower stack is refused (a design
#: run's two rows would pad 2 -> 128). It runs on ``"pytorch"`` / ``"triton"`` there.
COLUMN_CUDA_MIN_DEPTH = 128


def _af2_key_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """AlphaFold 2's additive key mask ``1e9 * (mask - 1)`` of a bool mask, in ``dtype`` (0 at a real key)."""
    return torch.where(mask, mask.new_zeros((), dtype=dtype), mask.new_full((), -AF2_MASK_BIAS, dtype=dtype))


def _msa_mask(mask: torch.Tensor | None, msa: torch.Tensor) -> torch.Tensor | None:
    """The call's MSA mask as ``[B, M, L]`` bool: ``[B, M, L]`` as it is, ``[B, L]`` broadcast over the rows, ``None`` -> ``None``."""
    if mask is None:
        return None
    if mask.dim() == 2:
        return mask[:, None, :].expand(msa.shape[0], msa.shape[1], msa.shape[2])
    return mask


def _msa_mask_reason(mask: torch.Tensor | None, msa: torch.Tensor) -> str | None:
    """Why the call's mask is not an MSA mask of ``msa`` ``[B, M, L]`` (bool ``[B, M, L]`` or ``[B, L]``)."""
    if mask is None:
        return None
    if mask.dtype != torch.bool:
        return f"mask dtype {mask.dtype}: the MSA mask is bool (True = a real row / residue)"
    B, M, L = msa.shape[:3]
    if tuple(mask.shape) not in ((B, M, L), (B, L)):
        return f"mask {tuple(mask.shape)}: AlphaFold 2's MSA mask is bool [B, M, L] (or [B, L], one row's mask for every row)"
    return None


class _AF2MSAAttentionBase(BackendModule, MasterWeights):
    """What AlphaFold 2's two gated MSA attentions share: the parameters of ``modules.Attention`` (Jumper et al. 2021, Suppl. Alg. 7 / 8)
    and the residual with its shared dropout.

    AlphaFold 2's ``Attention`` carries a bias on the gate (``gating_b``, initialised to 1) and on the out-projection (``output_b``, 0),
    and none on the query / key / value projections; ``Linear(..., bias=True)`` holds them, as :class:`TriangleAttentionRF3` holds
    RoseTTAFold3's. ``key_dim`` / ``value_dim`` default to the MSA width, so a head is ``d_msa / n_head`` wide (Evoformer 256 / 8 = 32,
    extra-MSA stack 64 / 8 = 8).

    Masked keys take AlphaFold 2's additive ``1e9 * (mask - 1)``, never the dtype's minimum: a row with at least one real key gives the
    same softmax as an ``-inf`` fill, and a fully masked row gives the weights of its unmasked logits (colabdesign's released AF2 clips
    the logits to +/- 1e8 for jax > 0.3.25, which makes such a row exactly uniform; the clip binds on no real input and the engine does
    not reproduce it -- see ``logit_clip``).

    The forward ALWAYS returns the residual output ``msa + drop(update)``: AlphaFold 2's ``dropout_wrapper`` adds the module's output to
    its input with a shared dropout (``broadcast_dim`` 0 for ``per_row``, 1 for ``per_column``, over the [N_seq, N_res] MSA), which is the
    engine's ``Dropout(broadcast_dim=...)`` over ``[B, M, L, d]``.
    """

    #: AlphaFold 2's orientation word: the axis the attention runs over.
    orientation: ClassVar[str] = "per_row"
    #: colabdesign's released AF2 clips the logits to this before the softmax ("patch for jax > 0.3.25"); the engine keeps AlphaFold 2's
    #: own math (no clip), which differs only on a row whose every key is masked.
    logit_clip: ClassVar[float | None] = None

    #: A numerically dead instance of a checkpoint (set by a model's checkpoint loader): inference returns the residual input.
    dead: bool = False

    def __init__(
        self,
        d_msa: int,
        n_head: int,
        d_hidden: int | None,
        *,
        p_drop: float,
        master_weights: bool,
        backend: str,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        if d_hidden is None:
            if d_msa % n_head != 0:
                msg = f"d_msa ({d_msa}) must be divisible by n_head ({n_head})"
                raise ValueError(msg)
            d_hidden = d_msa // n_head
        self.d_hidden = d_hidden
        # per_row: one keep value per residue, shared by the MSA rows (broadcast_dim 1 of [B, M, L, d]); per_column: per row (dim 2)
        self.drop_msa = Dropout(broadcast_dim=1 if self.orientation == "per_row" else 2, p_drop=p_drop)

        self.ln_msa = LayerNorm(d_msa, eps=1e-5)  # AlphaFold 2 'query_norm' (scale + offset)
        self.to_query = Linear(d_msa, d_hidden * n_head, bias=False, init="glorot")
        self.to_key = Linear(d_msa, d_hidden * n_head, bias=False, init="glorot")
        self.to_value = Linear(d_msa, d_hidden * n_head, bias=False, init="glorot")
        self.to_gate = Linear(d_msa, d_hidden * n_head, bias=True, init="gating")  # gating_w zeros, gating_b ones
        self.to_out = Linear(d_hidden * n_head, d_msa, bias=True, init="zero")  # output_w zeros (zero_init), output_b zeros
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    # ------------------------------------------------------------------------------------------------------------------ reference
    def _logits_bias(self, pair: torch.Tensor | None, acc: torch.dtype) -> torch.Tensor | None:
        """The ``[B, 1, H, Q, K]`` nonbatched bias of the variant (``None``: no pair bias)."""
        return None

    def _attend(
        self,
        msa: torch.Tensor,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """AlphaFold 2's ``Attention`` over the KEY axis of ``msa`` ``[B, R, K, d_msa]`` (R rows of K queries = K keys), with the
        normalisation already applied; ``mask`` ``[B, R, K]`` bool, ``bias`` ``[B, 1, H, K, K]`` or None. -> ``[B, R, K, d_msa]``."""
        B, R, K, _ = msa.shape
        H, D = self.n_head, self.d_hidden
        acc = wide(msa)
        # AlphaFold 2's statement order: q is scaled right after its projection, the KEY MASK is the ``bias`` argument of
        # ``Attention`` (added to the raw products) and the pair bias is the ``nonbatched_bias`` added after it. At the 1e9 scale of a
        # masked key the two orders round differently, so the order is kept.
        query = self.to_query(msa).view(B, R, K, H, D) * D**-0.5
        key = self.to_key(msa).view(B, R, K, H, D)
        value = self.to_value(msa).view(B, R, K, H, D)
        logits = torch.einsum("brqhd,brkhd->brhqk", query.to(acc), key.to(acc))
        if mask is not None:
            logits = logits + _af2_key_bias(mask, acc)[:, :, None, None, :]
        if bias is not None:
            logits = logits + bias.to(acc)
        if self.logit_clip is not None:
            logits = logits.clamp(-self.logit_clip, self.logit_clip)
        weights = logits.softmax(-1)
        out = torch.einsum("brhqk,brkhd->brqhd", weights, value.to(acc)).reshape(B, R, K, H * D).to(msa.dtype)
        return self.to_out(sigmoid_gate(self.to_gate(msa), out))

    #: ``True``: the forward returns the UPDATE ``drop(update)`` and not the residual ``msa + drop(update)`` (a caller that keeps the stream
    #: in a wider dtype than the kernels' adds it itself, so the sum is not rounded to the kernels' dtype)
    update_only: bool = False

    def _residual(self, msa_res: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """``msa + drop(update)`` -- AlphaFold 2's ``dropout_wrapper`` (``update_only``: the dropped update)."""
        if self.update_only:
            return self.drop_msa(update)
        return msa_res + self.drop_msa(update)

    def _forward_pytorch(self, *args, **kwargs) -> torch.Tensor:
        """The reference; each variant defines its own (the base has no call signature of its own)."""
        raise NotImplementedError

    def _widths(self) -> tuple[int, int, int]:
        """``(d_msa, n_head, d_hidden per head)``."""
        return self.ln_msa.normalized_shape[0], self.n_head, self.d_hidden

    def _call_refusal(self, msa: torch.Tensor, mask: torch.Tensor | None) -> str | None:
        """What every engine backend needs from the call (shapes and the mask; the kernel's own range is its backend's)."""
        if msa.dim() != 4:
            return f"msa must be [B, M, L, d_msa], got {tuple(msa.shape)}"
        return _msa_mask_reason(mask, msa)

    def _trains(self) -> bool:
        """The call takes the kernels' autograd path: grad recording, or the live dropout of training mode."""
        return torch.is_grad_enabled() or (self.training and self.drop_msa.p_drop > 0)

    # ------------------------------------------------------------------------------------------------------------------ "cuda"
    def _core_refusal(self, x: torch.Tensor, rows: int, keys: int) -> str | None:
        """The H100 core's range for an attention of ``rows`` independent rows over ``keys`` queries = keys."""
        from foldjet_engine.kernels.msa_attention.cuda import h100

        return h100.refusal(x, rows=rows, length=h100.pad_to(keys), n_head=self.n_head, d_head=self.d_hidden, train=self._trains())

    def _cuda_core(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """AlphaFold 2's ``Attention`` with the core on the H100 kernels: ``x`` the NORMALISED MSA in the attended frame
        ``[B, R, K, d_msa]``, ``mask`` ``[B, R, K]`` bool key mask per row, ``bias`` ``[B, H, K, K]`` or None -> ``[B, R, K, d_msa]``.

        The core takes one bias plane per call, so B > 1 runs one sample at a time (each sample's output is its B == 1 call's); a key
        count below the core's 128-query tile is padded with zero keys, which the key mask drops.
        """
        from foldjet_engine.kernels.msa_attention.cuda import h100

        B, R, K, _ = x.shape
        H, D = self.n_head, self.d_hidden
        Kp = h100.pad_to(K)
        if Kp != K:
            x = F.pad(x, (0, 0, 0, Kp - K))
            keep = x.new_zeros((B, R, Kp), dtype=torch.bool)
            keep[:, :, :K] = True if mask is None else mask
            mask = keep
            if bias is not None:
                bias = F.pad(bias, (0, Kp - K, 0, Kp - K))
        query, key, value = (proj(x).view(B, R, Kp, H, D) for proj in (self.to_query, self.to_key, self.to_value))

        if bias is None:
            # No bias, no reason to take the samples one at a time: the column kernel's row axis is just "independent attentions", so
            # B and R fold into it and the call is ONE, on views. Indexing a sample out (``query[b]``) would cost its gradient a zero
            # tensor of the whole operand and a scatter into it, three times -- which is what put this path behind `triton` at the
            # module level while its core was ahead of Triton's at every depth.
            from foldjet_engine.kernels.msa_attention.cuda import column

            if column.ENABLED and column.refusal(x, rows=B * R, length=Kp, n_head=H, d_head=D) is None:
                km = None if mask is None else h100.key_bias(mask.reshape(B * R, Kp), B * R, Kp, x.device)
                flat = column.attention(
                    query.reshape(B * R, Kp, H, D),
                    key.reshape(B * R, Kp, H, D),
                    value.reshape(B * R, Kp, H, D),
                    km,
                )
                out = self.to_out(sigmoid_gate(self.to_gate(x), flat.reshape(B, R, Kp, H * D)))
                return out[:, :, :K] if Kp != K else out

        def one(b):
            km = h100.key_bias(None if mask is None else mask[b], R, Kp, x.device)
            return h100.attention(query[b], key[b], value[b], None if bias is None else bias[b], km, H, D)

        out = one(0)[None] if B == 1 else torch.stack([one(b) for b in range(B)])
        out = out.reshape(B, R, Kp, H * D)
        out = self.to_out(sigmoid_gate(self.to_gate(x), out))
        return out[:, :, :K] if Kp != K else out

    # ------------------------------------------------------------------------------------------------------------------ "triton"
    def _triton_core(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """The same composition with the core on the portable Triton kernel (``kernels/msa_attention/triton/main``)."""
        from foldjet_engine.kernels.msa_attention.triton.main import msa_attention_core

        B, R, K, _ = x.shape
        H, D = self.n_head, self.d_hidden
        query, key, value = (proj(x).view(B, R, K, H, D) for proj in (self.to_query, self.to_key, self.to_value))
        out = msa_attention_core(query, key, value, bias, mask, D**-0.5).reshape(B, R, K, H * D)
        return self.to_out(sigmoid_gate(self.to_gate(x), out))

    def _triton_refusal(self, x: torch.Tensor) -> str | None:
        from foldjet_engine.kernels.msa_attention.triton.main import refusal

        return refusal(x, self.d_hidden)

    @staticmethod
    def _cuda_norm(ln: LayerNorm, x: torch.Tensor) -> torch.Tensor:
        """``ln(x)`` on the ENGINE'S OWN LayerNorm kernel when it serves ``x``, the child's own (reference) statement otherwise.

        :class:`LayerNorm` is a :class:`BackendModule` and ``set_backend`` does not reach it, so a child ``LayerNorm`` stays on ``pytorch``
        inside a ``cuda`` call: ``F.layer_norm`` on an fp32 upcast of a bf16 operand (copy up, fp32 kernel, copy down). The child's
        SELECTED backend is deliberately left alone: ``triton`` / ``pytorch`` keep running the statement their cells were measured on."""
        return ln._forward_cuda(x) if ln._supports_cuda(x) is None else ln(x)


class MSARowAttentionWithPairBias(_AF2MSAAttentionBase):
    """AlphaFold 2's MSA per-row attention biased by the pair representation (Jumper et al. 2021, Suppl. Alg. 7)::

        m = LN_q(msa); z = LN_z(pair)                                  # 'query_norm' / 'feat_2d_norm' (scale + offset)
        b[h, i, j] = sum_c z[i, j, c] W_b[c, h]                        # 'feat_2d_weights', no bias
        logits[s, h, i, j] = q[s, i, h] . k[s, j, h] / sqrt(D) + b[h, i, j] + 1e9 (mask[s, j] - 1)
        o[s, i, h] = sum_j softmax_j(logits) v[s, j, h]
        return msa + drop_row(W_o (sigmoid(W_g m + b_g) * o) + b_o)

    One pair bias serves every MSA row, so the cost of the bias is paid once per call however deep the MSA is.

    Widths (AlphaFold 2 / AlphaFold-Multimer v3 ``config.py``): the Evoformer runs ``msa_channel`` 256, ``pair_channel`` 128,
    ``num_head`` 8 (heads of 256 / 8 = 32; ``key_dim`` / ``value_dim`` are absent from the config, so both default to the MSA width);
    the extra-MSA stack runs the SAME Evoformer config against ``extra_msa_channel`` 64 and the same pair width, so heads of 64 / 8 = 8.

    Parameters
    ----------
    d_msa : int
        Dimension of the MSA representation (``msa_channel`` 256, ``extra_msa_channel`` 64).
    d_pair : int
        Dimension of the pair representation (``pair_channel`` 128).
    n_head : int
        Number of attention heads (8).
    d_hidden : int, optional
        Per-head hidden dimension. Defaults to ``d_msa // n_head`` (AlphaFold 2's default ``key_dim`` / ``value_dim``).
    p_drop : float
        Row dropout of the update (training only; AlphaFold 2's ``dropout_rate`` 0.15 with ``shared_dropout``).

    """

    # history: docs/version_history/modules.msa.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda", "triton")
    #: the H100 wiring's own speed: dQ / dK / dV come back bf16 (``BWD_BF16=1``, no conversion pass), q is scaled in one bf16 pass, the
    #: key mask is one kernel and ``delta`` two. The values are the ones the fp32 builds gave; the TIMES move, so the cases are owed.
    #: 3: ``ln_msa`` and ``ln_pair`` run on the engine's own H100 LayerNorm inside this path (:meth:`_cuda_norm`) instead of ``F.layer_norm``
    #: on an fp32 upcast of a bf16 operand; the values are the LayerNorm kernel's rounding, so this backend's accuracy cells are owed.
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 4}  # 4: shallow MSA (<= 4 rows) = the module's own attention statements + the fused pair-bias pass

    orientation: ClassVar[str] = "per_row"

    def __init__(
        self,
        d_msa: int = 256,
        d_pair: int = 128,
        n_head: int = 8,
        d_hidden: int | None = None,
        *,
        p_drop: float = 0.15,
        master_weights: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__(d_msa, n_head, d_hidden, p_drop=p_drop, master_weights=False, backend="pytorch")
        self.ln_pair = LayerNorm(d_pair, eps=1e-5)  # AlphaFold 2 'feat_2d_norm' (scale AND offset; the offset is inert, see below)
        self.to_bias = Linear(d_pair, n_head, bias=False, init="normal")  # 'feat_2d_weights', RandomNormal(1 / sqrt(d_pair))
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    # ``ln_pair``'s offset beta adds W_b . beta to every (i, j) logit of a head -- one constant per head, the same for every key j --
    # which the softmax over j cancels exactly. The engine keeps it (AlphaFold 2 ships it, and a state dict maps 1:1), and a backend may
    # drop it without changing the function.

    def _pair_bias(self, pair: torch.Tensor, cuda_norm: bool = False) -> torch.Tensor:
        """``[B, H, L, L]`` pair bias: ``W_b LN_z(pair)``, head-major (``cuda_norm``: ``ln_pair`` on the engine's own LayerNorm, see
        :meth:`_cuda_norm`)."""
        z = self._cuda_norm(self.ln_pair, pair) if cuda_norm else self.ln_pair(pair)
        return self.to_bias(z).permute(0, 3, 1, 2)

    def _forward_pytorch(
        self,
        msa: torch.Tensor,
        pair: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``msa`` ``[B, M, L, d_msa]``, ``pair`` ``[B, L, L, d_pair]``, ``mask`` ``[B, M, L]`` (bool; ``[B, L]`` is broadcast over the
        rows). ALWAYS returns the residual output ``msa + drop_row(update)``."""
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            bias = self._pair_bias(pair)[:, None]  # [B, 1, H, L, L]
            update = self._attend(self.ln_msa(msa), _msa_mask(mask, msa), bias)
            return self._residual(msa, update)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        depth = depth or 1
        d_msa, d_pair = self.ln_msa.normalized_shape[0], self.ln_pair.normalized_shape[0]
        return {
            "msa": random_input((samples, depth, length, d_msa), dtype=dtype, device=device, generator=generator),
            "pair": random_input((samples, length, length, d_pair), dtype=dtype, device=device, generator=generator),
            "mask": key_mask(samples, length, device=device)[:, None, :].expand(samples, depth, length).contiguous(),
        }

    # --------------------------------------------------------------------------------------------------------------- engine kernels
    def _pair_refusal(self, msa: torch.Tensor, pair: torch.Tensor) -> str | None:
        if pair.dim() != 4 or tuple(pair.shape[:3]) != (msa.shape[0], msa.shape[2], msa.shape[2]):
            return f"pair must be [B, L, L, d_pair] of the msa's L, got {tuple(pair.shape)} against {tuple(msa.shape)}"
        if pair.dtype != msa.dtype and self._fused_bias_refusal(pair) is not None:
            return f"msa {msa.dtype} and pair {pair.dtype}: the kernels take one activation dtype"
        return None

    def _fused_bias_refusal(self, pair: torch.Tensor) -> str | None:
        """Why the fused pair-bias pass (``kernels.msa_attention.pair_bias``: LayerNorm + head projection in one read of the pair, any of
        fp32 / bf16) does not serve this call; ``None`` if it does (it also serves a pair wider in dtype than the MSA, an fp32 stream)."""
        from foldjet_engine.kernels.msa_attention import pair_bias

        if not pair.is_cuda or torch.cuda.get_device_capability(pair.device) != (9, 0):
            return "the H100 kernels"
        return pair_bias.refusal(pair, self.n_head)

    def _cuda_pair_bias(self, pair: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The ``[B, H, L, L]`` bias plane in ``dtype``: the fused pass when it serves the pair, else LayerNorm + projection.

        A batch takes the fused pass one sample at a time (its kernels take ``[1, L, L, 128]``): every sample's plane is the one
        ``B = 1`` call makes, so a batch equals its per-sample calls."""
        if self._fused_bias_refusal(pair[:1]) is None:
            from foldjet_engine.kernels.msa_attention import pair_bias

            planes = [
                pair_bias.pair_bias(pair[b : b + 1], self.ln_pair.weight, self.to_bias.weight, float(self.ln_pair.eps), self.ln_pair.bias)
                for b in range(pair.shape[0])
            ]
            return (planes[0] if len(planes) == 1 else torch.cat(planes)).to(dtype)
        return self._pair_bias(pair.to(dtype), cuda_norm=True)

    def _supports_cuda(self, msa, pair, mask=None) -> str | None:
        """``kernels.msa_attention.cuda.h100``: the attention core (forward + backward) on the engine's sm_90a pair-bias kernels, every
        other statement (the two LayerNorms, the projections, the bias plane, the gate, the out-projection, the residual and the row
        dropout) the module's own. bf16, heads of at most 64 channels, L padded to a multiple of 128, one MSA stack per core call."""
        why = self._call_refusal(msa, mask) or self._pair_refusal(msa, pair)
        if why is None and self._shallow(msa, pair):
            return None  # the shallow-MSA route below has no core range of its own
        return why if why is not None else self._core_refusal(msa, msa.shape[1], msa.shape[2])

    #: an MSA of at most this many rows (a design run: 1-2) is launch- and pair-bound, not core-bound: its attention is [rows, H, L, L] logits,
    #: which the module's own statements do in a few small kernels; what costs is the pair-bias plane (fused here), and the H100 core's
    #: 128-query tiles and its dbias pass are slower than those statements in the backward at these depths
    SHALLOW_ROWS = 4

    def _shallow(self, msa, pair) -> bool:
        return msa.shape[1] <= self.SHALLOW_ROWS and msa.shape[0] == 1 and self._fused_bias_refusal(pair) is None

    def _forward_cuda(self, msa, pair, mask=None) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            x, key, bias = self._cuda_norm(self.ln_msa, msa), _msa_mask(mask, msa), self._cuda_pair_bias(pair, msa.dtype)
            update = self._attend(x, key, bias[:, None]) if self._shallow(msa, pair) else self._cuda_core(x, key, bias)
            return self._residual(msa, update)

    def _supports_triton(self, msa, pair, mask=None) -> str | None:
        """``kernels.msa_attention.triton.main`` (forward + backward; the per-row additive key mask inside the kernel), the rest the
        module's statements."""
        why = self._call_refusal(msa, mask) or self._pair_refusal(msa, pair)
        return why if why is not None else self._triton_refusal(msa)

    def _forward_triton(self, msa, pair, mask=None) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            update = self._triton_core(self.ln_msa(msa), _msa_mask(mask, msa), self._pair_bias(pair))
            return self._residual(msa, update)


class MSAColumnAttention(_AF2MSAAttentionBase):
    """AlphaFold 2's MSA per-column attention (Jumper et al. 2021, Suppl. Alg. 8): the Evoformer's gated self-attention DOWN each column
    of the MSA, with no pair bias::

        m = LN_q(msa^T)                                                # the [N_res, N_seq, c] frame AlphaFold 2 attends in
        logits[i, h, s, t] = q[i, s, h] . k[i, t, h] / sqrt(D) + 1e9 (mask[t, i] - 1)
        o[i, s, h] = sum_t softmax_t(logits) v[i, t, h]
        return msa + drop_col(W_o (sigmoid(W_g m + b_g) * o) + b_o)^T

    The queries and the keys are the MSA rows, so the attention is M x M per residue: in a design run (2 rows) it is almost free, in a
    folding run with a real MSA it is the deepest contraction of the block.

    Widths: ``msa_channel`` 256 with ``num_head`` 8 (heads of 32); the extra-MSA stack does NOT run this module
    (:class:`MSAColumnGlobalAttention`).

    Parameters as :class:`MSARowAttentionWithPairBias` without ``d_pair`` (``dropout_rate`` 0.0).
    """

    # history: docs/version_history/modules.msa.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda", "triton")
    #: 5: a shallow MSA (<= 4 rows, a design run's two) takes the fused warp-per-(column, head) attention core instead of the module's two dozen tiny statements each way; deeper MSAs are unchanged.
    #: 4: ``ln_msa`` runs on the engine's own H100 LayerNorm inside this path (:meth:`_ln_cuda`) instead of ``F.layer_norm`` on an fp32
    #: upcast of a bf16 operand -- the same statement, 408 us -> 45 us at 512 MSA rows. The forward's accuracy is unchanged to four
    #: digits (1.697e-03, 1.00x the bf16 input-rounding floor) but the values are the LayerNorm kernel's rounding, not ``F.layer_norm``'s,
    #: so this backend's accuracy cells are owed again with it.
    #: 3: the ``cuda`` path took this module's OWN H100 attention kernel (``kernels/msa_attention/cuda/col_attn_sm90.cu``, warpgroup-MMA
    #: build) instead of the shared pair-bias core's bias-free build -- accuracy identical, so only speed was owed.
    #: 2: the bias-free build of the shared core, which measured 0.82-0.98x of `triton` on this module.
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 5}  # 5: shallow MSA (<= 4 rows) = the fused warp-per-(column, head) core (kernels.msa_attention.col_small)

    orientation: ClassVar[str] = "per_column"

    def __init__(
        self,
        d_msa: int = 256,
        n_head: int = 8,
        d_hidden: int | None = None,
        *,
        p_drop: float = 0.0,
        master_weights: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__(d_msa, n_head, d_hidden, p_drop=p_drop, master_weights=master_weights, backend=backend)

    def _forward_pytorch(self, msa: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """``msa`` ``[B, M, L, d_msa]``, ``mask`` ``[B, M, L]`` (bool; ``[B, L]`` is broadcast over the rows). ALWAYS returns the residual
        output ``msa + drop_col(update)``."""
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            m = _msa_mask(mask, msa)
            x = self.ln_msa(msa.transpose(1, 2))  # [B, L, M, d_msa]: AlphaFold 2's swapaxes(-2, -3)
            update = self._attend(x, None if m is None else m.transpose(1, 2), None)
            return self._residual(msa, update.transpose(1, 2))

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        depth, d_msa = depth or 1, self.ln_msa.normalized_shape[0]
        return {
            "msa": random_input((samples, depth, length, d_msa), dtype=dtype, device=device, generator=generator),
            "mask": key_mask(samples, depth, device=device)[:, :, None].expand(samples, depth, length).contiguous(),
        }

    # --------------------------------------------------------------------------------------------------------------- engine kernels
    def _frame(self, msa: torch.Tensor, mask: torch.Tensor | None, ln=None):
        """AlphaFold 2's ``swapaxes(-2, -3)``: the normalised ``[B, L, M, d_msa]`` and its ``[B, L, M]`` key mask over the MSA rows.

        ``ln`` overrides which implementation of ``ln_msa`` normalises (the ``cuda`` path hands its own; see :meth:`_ln_cuda`)."""
        m = _msa_mask(mask, msa)
        return (ln or self.ln_msa)(msa.transpose(1, 2)), None if m is None else m.transpose(1, 2)

    def _ln_cuda(self, x: torch.Tensor) -> torch.Tensor:
        """``ln_msa`` on the ENGINE'S OWN H100 LayerNorm kernel when it serves the row, and the reference statement otherwise.

        Why this exists. :class:`LayerNorm` is a :class:`BackendModule` in its own right and ``set_backend`` does not propagate to
        children, so ``ln_msa`` stayed on ``pytorch`` inside a ``cuda`` call: ``F.layer_norm`` on an fp32 UPCAST of a bf16 operand, then
        the cast back. On the 512-row cell the CUPTI timeline charges that 105 us of bf16 -> fp32 copy, 236 us of fp32 LayerNorm and
        67 us of the cast down -- 408 us for a statement whose operands are 33.5 MB, where the engine's kernel reads bf16 and writes
        bf16 with the same fp32 statistics. The affine is fp32-pinned in both, so this is the same statement, not a cheaper one.

        The child's SELECTED backend is deliberately not changed: ``triton`` and ``pytorch`` must keep running the statement their cells
        were measured on, and mutating ``ln_msa.backend`` here would follow the module into those paths.
        """
        return self.ln_msa._forward_cuda(x) if self.ln_msa._supports_cuda(x) is None else self.ln_msa(x)

    def _supports_cuda(self, msa, mask=None) -> str | None:
        """``kernels.msa_attention.cuda.h100``: the attention core (forward + backward) over the MSA rows of each residue, every other
        statement the module's own. The queries and the keys are the MSA rows, so the core's 128-query tile sets the padding: a shallow
        MSA (a design run's two rows) would be almost all padding and is refused -- it runs on ``pytorch`` / ``triton``."""
        why = self._call_refusal(msa, mask)
        if why is not None:
            return why
        if self._shallow(msa):
            return None  # the shallow-MSA route below has no core range of its own
        if msa.shape[1] < COLUMN_CUDA_MIN_DEPTH:
            return (
                f"MSA depth {msa.shape[1]}: the H100 core attends over the MSA rows in tiles of 128, so a stack below "
                f"{COLUMN_CUDA_MIN_DEPTH} rows would be mostly padding"
            )
        return self._core_refusal(msa, msa.shape[2], msa.shape[1])

    #: an MSA of at most this many rows (a design run: 2) attends in one fused warp-per-(column, head) kernel
    #: (``kernels.msa_attention.col_small``) in place of the module's two dozen tiny statements each way
    SHALLOW_ROWS = 4

    def _shallow(self, msa) -> bool:
        from foldjet_engine.kernels.msa_attention import col_small

        if not msa.is_cuda or torch.cuda.get_device_capability(msa.device) != (9, 0):
            return False
        return (
            msa.dtype == torch.bfloat16
            and msa.shape[1] <= self.SHALLOW_ROWS
            and (self.n_head, self.d_hidden) == (col_small.N_HEAD, col_small.D_HEAD)
        )

    def _attend_small(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """:meth:`_attend` with the core (scale excepted) in the fused shallow kernel; ``x`` the normalised ``[B, L, M, d_msa]``."""
        from foldjet_engine.kernels.msa_attention import col_small

        B, R, K, _ = x.shape
        H, D = self.n_head, self.d_hidden
        query = self.to_query(x).view(B, R, K, H, D) * D**-0.5
        key = self.to_key(x).view(B, R, K, H, D)
        value = self.to_value(x).view(B, R, K, H, D)
        bias = None if mask is None else _af2_key_bias(mask, torch.float32)
        out = col_small.attention(query, key, value, bias).reshape(B, R, K, H * D)
        return self.to_out(sigmoid_gate(self.to_gate(x), out))

    def _forward_cuda(self, msa, mask=None) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            if self._shallow(msa):
                x, m = self._frame(msa, mask, self._ln_cuda)
                return self._residual(msa, self._attend_small(x, m).transpose(1, 2))
            x, m = self._frame(msa, mask, self._ln_cuda)
            return self._residual(msa, self._cuda_core(x, m, None).transpose(1, 2))

    def _supports_triton(self, msa, mask=None) -> str | None:
        """``kernels.msa_attention.triton.main`` over the MSA rows (forward + backward), the rest the module's statements."""
        why = self._call_refusal(msa, mask)
        return why if why is not None else self._triton_refusal(msa)

    def _forward_triton(self, msa, mask=None) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            x, m = self._frame(msa, mask)
            return self._residual(msa, self._triton_core(x, m, None).transpose(1, 2))


class MSAColumnGlobalAttention(BackendModule, MasterWeights):
    """AlphaFold 2's MSA per-column GLOBAL attention (Jumper et al. 2021, Suppl. Alg. 19): the extra-MSA stack's column attention, where
    one averaged query per residue attends over the column's rows with a SINGLE shared key / value head::

        x = LN_q(msa^T)                                                 # [B, L, M, c], AlphaFold 2's swapaxes(-2, -3)
        q_avg[i] = sum_s mask[s, i] x[i, s] / (sum_s mask[s, i] + 1e-10)        # utils.mask_mean, eps 1e-10
        q[i, h] = (q_avg[i] W_q)[h] / sqrt(D);  k[i, s] = x[i, s] W_k;  v[i, s] = x[i, s] W_v     # k, v have NO head axis
        w[i, h, s] = softmax_s(q[i, h] . k[i, s] + 1e9 (mask[s, i] - 1))
        a[i, h] = sum_s w[i, h, s] v[i, s]
        return msa + drop_col((W_o (sigmoid(W_g x + b_g) * a[:, None]) + b_o)^T)

    ``EvoformerIteration(is_extra_msa=True)`` builds this in place of :class:`MSAColumnAttention`, and AlphaFold-Multimer's extra-MSA
    stack is exactly ``modules.EvoformerIteration(c.evoformer, gc, is_extra_msa=True)`` (``modules_multimer.py``), so the answer to
    "does Multimer use it" is yes -- on ``extra_msa_channel`` 64 against the same ``pair_channel`` 128, with the Evoformer's own
    ``msa_column_attention`` config (``num_head`` 8, ``gating`` True), i.e. 8 heads of 8 channels and a single 8-wide key / value.

    Parameters
    ----------
    d_msa : int
        Dimension of the extra-MSA representation (``extra_msa_channel`` 64).
    n_head : int
        Number of query heads (8).
    d_hidden : int, optional
        Per-head hidden dimension; also the width of the single key / value head. Defaults to ``d_msa // n_head`` (8).
    gating : bool
        AlphaFold 2's ``gating`` (True in every released config).
    p_drop : float
        Column dropout of the update (training only; 0.0 in the released configs).

    """

    # history: docs/version_history/modules.msa.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    #: No kernel backend: there is no contraction to fuse. The attention itself is a MATVEC per (residue, head) -- one averaged query
    #: against M keys of 8 channels -- while the work of the op is the gate and out-projection GEMMs over [B L M, d_msa], which are
    #: cuBLAS on any backend. The stack it belongs to is the extra-MSA stack (4 blocks), and colabdesign's AlphaFold-Multimer design
    #: config runs it with ``num_extra_msa`` = 1 row.
    backends = ("pytorch",)
    backend_versions: ClassVar[dict[str, int]] = {}

    #: A numerically dead instance of a checkpoint (set by a model's checkpoint loader): inference returns the residual input.
    dead: bool = False
    #: AlphaFold 2's ``utils.mask_mean`` epsilon.
    mask_mean_eps: ClassVar[float] = 1e-10

    def __init__(
        self,
        d_msa: int = 64,
        n_head: int = 8,
        d_hidden: int | None = None,
        *,
        gating: bool = True,
        p_drop: float = 0.0,
        master_weights: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.n_head = n_head
        if d_hidden is None:
            if d_msa % n_head != 0:
                msg = f"d_msa ({d_msa}) must be divisible by n_head ({n_head})"
                raise ValueError(msg)
            d_hidden = d_msa // n_head
        self.d_hidden = d_hidden
        self.gating = gating
        self.drop_msa = Dropout(broadcast_dim=2, p_drop=p_drop)  # per_column: one keep value per MSA row

        self.ln_msa = LayerNorm(d_msa, eps=1e-5)
        self.to_query = Linear(d_msa, d_hidden * n_head, bias=False, init="glorot")
        self.to_key = Linear(d_msa, d_hidden, bias=False, init="glorot")  # one shared key head
        self.to_value = Linear(d_msa, d_hidden, bias=False, init="glorot")  # one shared value head
        if gating:
            self.to_gate = Linear(d_msa, d_hidden * n_head, bias=True, init="gating")
        self.to_out = Linear(d_hidden * n_head, d_msa, bias=True, init="zero")
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    def _core(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """AlphaFold 2's ``GlobalAttention`` lines 2-7 on the normalised ``x`` ``[B, L, M, c]`` with ``mask`` ``[B, L, M]`` ->
        ``a`` ``[B, L, H, D]`` (the per-head weighted average, before the gate)."""
        B, L, M, _ = x.shape
        H, D = self.n_head, self.d_hidden
        acc = wide(x)
        if mask is None:
            q_avg = x.to(acc).sum(2) / (float(M) + self.mask_mean_eps)
        else:
            w = mask.to(acc)[..., None]
            q_avg = (w * x.to(acc)).sum(2) / (w.sum(2) + self.mask_mean_eps)
        q = self.to_query(q_avg.to(x.dtype)).view(B, L, H, D).to(acc) * D**-0.5
        key = self.to_key(x).to(acc)  # [B, L, M, D]
        value = self.to_value(x).to(acc)
        logits = torch.einsum("blhd,blmd->blhm", q, key)
        if mask is not None:
            logits = logits + _af2_key_bias(mask, acc)[:, :, None, :]
        return torch.einsum("blhm,blmd->blhd", logits.softmax(-1), value)

    def _forward_pytorch(self, msa: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """``msa`` ``[B, M, L, d_msa]``, ``mask`` ``[B, M, L]`` (bool; ``[B, L]`` is broadcast over the rows). ALWAYS returns the residual
        output ``msa + drop_col(update)``."""
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return msa
        with master_autocast(msa, self):
            m = _msa_mask(mask, msa)
            x = self.ln_msa(msa.transpose(1, 2))  # [B, L, M, d_msa]
            avg = self._core(x, None if m is None else m.transpose(1, 2))  # [B, L, H, D]
            out = avg[:, :, None].to(x.dtype).expand(*x.shape[:3], self.n_head, self.d_hidden)
            out = out.reshape(*x.shape[:3], self.n_head * self.d_hidden)
            if self.gating:
                out = sigmoid_gate(self.to_gate(x), out)
            update = self.to_out(out).transpose(1, 2)
            return msa + self.drop_msa(update)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        depth, d_msa = depth or 1, self.ln_msa.normalized_shape[0]
        return {
            "msa": random_input((samples, depth, length, d_msa), dtype=dtype, device=device, generator=generator),
            "mask": key_mask(samples, depth, device=device)[:, :, None].expand(samples, depth, length).contiguous(),
        }


# ------------------------------------------------------------------------------------------- AlphaFold 2 / Multimer state dicts
def _af2_linear(params: dict, path: str, key: str) -> torch.Tensor:
    """A haiku projection ``[in, out...]`` as a torch ``Linear`` weight ``[prod(out), in]``."""
    t = torch.as_tensor(params[path][key])
    return t.reshape(t.shape[0], -1).t().float().contiguous().clone()


def _af2_out_linear(params: dict, path: str, key: str) -> torch.Tensor:
    """AlphaFold 2's ``output_w`` ``[num_head, value_dim, out]`` -- the INPUT axes are the leading ones -- as ``[out, num_head * value_dim]``."""
    t = torch.as_tensor(params[path][key])
    return t.reshape(-1, t.shape[-1]).t().float().contiguous().clone()


def _af2_vec(params: dict, path: str, key: str) -> torch.Tensor:
    return torch.as_tensor(params[path][key]).reshape(-1).float().contiguous().clone()


def _af2_attention(params: dict, base: str, *, global_attention: bool = False) -> dict:
    """The shared part of AlphaFold 2's ``Attention`` / ``GlobalAttention`` parameters (``<base>/attention``) as a state dict."""
    a = f"{base}/attention"
    out = {
        "ln_msa.weight": _af2_vec(params, f"{base}/query_norm", "scale"),
        "ln_msa.bias": _af2_vec(params, f"{base}/query_norm", "offset"),
        "to_query.weight": _af2_linear(params, a, "query_w"),
        "to_key.weight": _af2_linear(params, a, "key_w"),
        "to_value.weight": _af2_linear(params, a, "value_w"),
        "to_out.weight": _af2_out_linear(params, a, "output_w"),
        "to_out.bias": _af2_vec(params, a, "output_b"),
    }
    if "gating_w" in params[a]:
        out["to_gate.weight"] = _af2_linear(params, a, "gating_w")
        out["to_gate.bias"] = _af2_vec(params, a, "gating_b")
    _ = global_attention  # key_w / value_w are already [c_m, D] there: the same transpose
    return out


def load_af2_msa_attention_state_dict(params: dict, prefix: str = "", *, kind: str = "row") -> dict:
    """A state dict for one of this module's AlphaFold 2 MSA attentions from AlphaFold-Multimer's own haiku parameters.

    ``params`` maps a haiku module path to its parameter dict, as
    ``alphafold_multimer_v3_model_1/evoformer/__layer_stack_no_state/evoformer_iteration/msa_row_attention_with_pair_bias/...``;
    ``prefix`` is the part before the module's own name. ``kind``: ``"row"`` (:class:`MSARowAttentionWithPairBias`), ``"column"``
    (:class:`MSAColumnAttention`) or ``"column_global"`` (:class:`MSAColumnGlobalAttention`).

    Haiku's projection weight is ``[in, out...]`` and torch's is ``[out, in]``, so each is flattened over its output axes and
    transposed; ``gating_b`` ``[H, D]`` and ``output_b`` ``[c]`` are flattened.
    """
    names = {
        "row": "msa_row_attention_with_pair_bias",
        "column": "msa_column_attention",
        "column_global": "msa_column_global_attention",
    }
    if kind not in names:
        raise ValueError(f"kind {kind!r}: one of {sorted(names)}")
    base = f"{prefix}{names[kind]}"
    out = _af2_attention(params, base, global_attention=kind == "column_global")
    if kind == "row":
        out["ln_pair.weight"] = _af2_vec(params, f"{base}/feat_2d_norm", "scale")
        out["ln_pair.bias"] = _af2_vec(params, f"{base}/feat_2d_norm", "offset")
        out["to_bias.weight"] = torch.as_tensor(params[base]["feat_2d_weights"]).t().contiguous().float()
    return out

def msa_attention_transition(
    attention: MSAPairWeightedAveraging, transition: Transition, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """``transition(attention(msa, pair, mask))``: an MSA block's pair-weighted averaging and the MSA :class:`Transition` behind it.

    Opt-in entry for a caller that owns both modules and does not need the msa between them: where both run on the ``cuda`` backend of an H100
    (inference, bf16, d_msa 64, 8 heads x 8, n 4: ``kernels.integrations.msa_attention_transition_h100``) the averaging's gated output projection and
    the transition are one kernel. Every other call runs the two modules."""
    if msa.is_cuda and attention.backend == "cuda" and transition.backend == "cuda":
        from foldjet_engine.kernels.integrations import msa_attention_transition_h100 as fused

        if fused.refusal(attention, transition, msa, pair, mask) is None:
            return fused.forward(attention, transition, msa, pair, mask)
    return transition(attention(msa, pair, mask))


def msa_block(
    opm: OuterProductMean,
    attention: MSAPairWeightedAveraging,
    transition: Transition,
    msa: torch.Tensor,
    pair: torch.Tensor,
    msa_mask: torch.Tensor | None = None,
    pair_mask: torch.Tensor | None = None,
    *,
    pair_transition: Transition | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full MSA block: ``z = opm(m, msa_mask, residual=z); m = transition(attention(m, z, pair_mask));``
    and when ``pair_transition`` is given, ``z = pair_transition(z)``; returns ``(m, z)``.

    On H100 CUDA training (bf16, ``d_msa=64, d_pair=128, c in {8, 32}, S <= 128``), routes through
    ``kernels.integrations.msa_attention_transition_h100.msa_block_forward`` to fuse the ``dz_out + dz_pwa`` +
    ``opm_prescale_dz_dbo`` boundary into ``pair_bwd3_opm``, fuse ``dm_pwa + dm_opm`` into ``opm_prologue_bwd``,
    overlap independent MSA/pair backward streams, and (when ``pair_transition`` is provided) fuse the
    ``pair_transition`` boundary directly into the block autograd function.
    In inference, routes ``attention -> transition`` through :func:`msa_attention_transition`.
    """
    if msa.is_cuda and opm.backend == "cuda" and attention.backend == "cuda":
        from foldjet_engine.kernels.integrations import msa_attention_transition_h100 as fused

        if fused.msa_block_refusal(opm, attention, transition, msa, pair, msa_mask, pair_mask, pair_transition=pair_transition) is None:
            return fused.msa_block_forward(opm, attention, transition, msa, pair, msa_mask, pair_mask, pair_transition=pair_transition)
    z1 = opm(msa, msa_mask, residual=pair)
    m2 = msa_attention_transition(attention, transition, msa, z1, pair_mask)
    if pair_transition is not None:
        z1 = pair_transition(z1)
    return m2, z1
