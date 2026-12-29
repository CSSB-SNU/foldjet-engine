"""Transitions: ``Transition`` (LayerNorm + SwiGLU expand / squeeze + residual), ``TransitionAF2`` (AlphaFold 2's LayerNorm + ReLU MLP with
biases, ``Transition(model="af2")``), ``ConditionedTransition`` (AlphaFold 3 Algorithm 25: AdaLN + SwiGLU + sigmoid conditioning gate +
residual) and Boltz-2's ``UpGatedConditionedTransition`` (a third, up-gate projection).

Each is a :class:`~foldjet_engine.modules.primitives.BackendModule`; ``_forward_pytorch`` is the reference.
"""

from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from foldjet_engine.kernels import _capture
from foldjet_engine.modules.functional import swish_gate
from foldjet_engine.modules.norm import (
    AdaptiveLayerNorm,
    LayerNorm,
    _activation_dtype_reason,
    _as_rows3,
    _wants_grad,
    a100,
    b200,
    h100_unsupported,
    sm86,
    sm120,
    triton_unsupported,
)
from foldjet_engine.modules.primitives import BackendModule, Linear, MasterWeights, master_linear, random_input, stream_shape

#: The OpenDDE kit's transition composition (``fpf_transition_odde``), a release directory for ``modules/_anthropic.load``.
_ODDE_ARMT = "opendde/opt/forward/fast_inference/levers/ARMT/third_party"


class Transition(BackendModule, MasterWeights):
    """Transition layer with SwiGLU activation::

        h = LN(x)                                  # ln_in
        y = x + W_s (silu(W_a h) * (W_b h))        # expand_a, expand_b, squeeze (no biases)

    Parameters
    ----------
    d_hidden : int
        Dimension of the input and output features.
    n : int
        Expansion factor.
    master_weights : bool
        Keep fp32 master parameters under a bf16 cast (:class:`MasterWeights`).
    backend : str
        See :class:`BackendModule`. ``"anthropic"``: the shared core's transition provider (``opt_core.kernels.transition``, the af3_torch
        kit's lever ``transition``) by its ``fast`` tier word -- LayerNorm + SwiGLU + output projection in its fused rows (the residual
        added after, as the reference does), bfloat16 / float32 cells, inference only, where the provider's measured row for the cell is one
        of its kernels. ``"cuda"`` (H100): the engine's sm_90a Transition kernels (``kernels/transition/cuda.transition_sm90a``: LayerNorm +
        SwiGLU expand + squeeze with the residual in its epilogue, forward and backward): ``fused_sm90a`` (d 128, n 2 / 4),
        ``fused_wide_sm90a`` (d 64 / 256 / 384 / 512 with n 2 / 4, d 768 with n 2; whole 128-row tiles) and ``fused_generic_sm90a`` (d a
        multiple of 64 up to 1024, hidden a multiple of 128, any row count; fp32 activations on TF32 tensor cores, so only where torch
        allows TF32); fp32 with TF32 off (IEEE products) runs the engine's IEEE fp32 chain (``kernels/ieee_f32``: FFMA GEMMs with fused
        SwiGLU / residual epilogues and LayerNorm row kernels, forward and backward, d a multiple of 4 up to 1024); fp32 at d 64 / 128 (n 2
        / 4), 256 / 512 (n 2) inference and d 128 / 256 / 512 (n 2) training runs ``fused_wide_sm90a.transition_f32_sm90a`` instead (the
        bf16 builds' fused forwards with fp16 products at TF32's rounding; the generic TF32 backward). bf16 / fp32 parameters (fp32 masters
        cast inside, their gradients fp32). ``"triton"``: the Triton split Transition
        (``kernels/transition/triton/residual.transition_residual``: the LayerNorm that also hands back the residual, the expand-SwiGLU, the
        squeeze with the residual in its epilogue, and their backward), any width, bf16 / fp16 / fp32 (fp32 dots IEEE unless torch allows
        TF32), the parameters cast to the activation dtype.

    """

    # history: docs/version_history/modules.transition.md
    version = 2  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "anthropic", "cuda", "triton")
    backend_versions: ClassVar[dict[str, int]] = {
        "triton": 2,  # 2 (2026-12-29): the Triton LayerNorm one-pass statistics shifted by the first tile's mean, single-tile rows two-pass (cf da15199c; outputs change)
        "anthropic": 3,
        "anthropic:a100_sm80": 4,  # the pair_c256_n4 exclusion is capability 9.0 only (A100: the provider cell serves)
        "cuda:h100_sm90": 12,  # inference: D 256 forward on 96-row tiles and the hidden-split D 512 fp32 expand where 128-row blocks leave a part-filled last wave (192^2 rows)
        "cuda:a100_sm80": 10,  # the sigmoid / SiLU of the row and epilogue passes as ex2 + rcp (__fdividef); bf16 wide-chain training: bf16 d_xn GEMM into a bf16-reading ln_bwd on the high-priority stream
        "triton:a100_sm80": 3,  # 3: as "triton" 2
        "cuda:5090_sm120": 12,  # the sigmoid / SiLU of the row and epilogue passes as ex2 + rcp (__fdividef); cuda:a100_sm80 9's backward streams; folded-LayerNorm inference tile choice by rows
        "cuda:b200_sm100": 67,  # fp32 with TF32 off runs on the IEEE fp32 CUDA chain (kernels/ieee_f32)
        "triton:b200_sm100": 23,  # 23: as "triton" 2
        "cuda:a5000_sm86": 4,  # as 3; fp32 training at few rows (token-single, up to 4096 rows, rows a multiple of 32): the forward saves a / b and h, the backward skips the a / b recompute and the transposing copies (as a6000_sm86 6); as 2; no stats side stream; the LayerNorm folded into the dual GEMM from D 256 (late-fold kernel, transition_dual_sm86.cu: row and column terms loaded after the mainloop)
        "cuda:a6000_sm86": 6,  # as 5; fp32 training at few rows (token-single, up to 4096 rows, rows a multiple of 32): the forward saves a / b (fp32) and h, the dh GEMM is the only GEMM of the gate backward, the weight-gradient GEMMs read the saves without transposing copies (bit-identical outputs; D 768 / n 2 L384 0.2775 -> 0.220 ms, Triton 0.252); as 4 (the saved-activation backward on one stream from 262144 rows); as 3; no stats side stream; late-fold dual GEMM from D 256 on every call above 1024 rows (D 256 / n 2 bf16 eval at L 384 and above within 2 % of Triton)
    }

    #: A numerically dead instance of a checkpoint (set by a model's checkpoint loader): inference returns the residual input.
    dead: bool = False

    def __new__(cls, *args, model: str | None = None, **kwargs):
        target = cls if model is None else TRANSITION_MODELS.get(model, Transition)
        if cls is Transition and target is not Transition:
            return target(*args, **kwargs)  # not a Transition: Python does not call __init__ on it again
        return super().__new__(cls)

    def __init__(
        self,
        d_hidden: int = 128,
        n: int = 4,
        master_weights: bool = False,
        *,
        model: str | None = None,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.n = n
        self.ln_in = LayerNorm(d_hidden, dtype=torch.bfloat16)
        self.expand_a = Linear(d_hidden, d_hidden * n, bias=False, init="relu", dtype=torch.bfloat16)
        self.expand_b = Linear(d_hidden, d_hidden * n, bias=False, init="relu", dtype=torch.bfloat16)
        self.squeeze = Linear(d_hidden * n, d_hidden, bias=False, init="zero", dtype=torch.bfloat16)
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    def _forward_pytorch(self, x: torch.Tensor) -> torch.Tensor:
        """ALWAYS returns the residual output ``y = x + transition(x)`` (the residual is this module's own input ``x``)."""
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return x
        # The norm affine is fp32-pinned and the projections may be fp32 masters: every parameter is cast to the activation dtype.
        h = F.layer_norm(
            x,
            (self.d_hidden,),
            self.ln_in.weight.to(x.dtype),
            self.ln_in.bias.to(x.dtype),
            self.ln_in.eps,
        )
        a = F.linear(h, self.expand_a.weight.to(x.dtype))
        b = F.linear(h, self.expand_b.weight.to(x.dtype))
        h = swish_gate(a, b)
        return F.linear(h, self.squeeze.weight.to(x.dtype)) + x

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = stream_shape(stream, samples=samples, length=length, depth=depth, width=self.d_hidden)
        return {"x": random_input(shape, dtype=dtype, device=device, generator=generator)}

    # ------------------------------------------------------------------------------------------------------------------ anthropic
    #: The activation dtypes the provider has transition cells for (its cell table: bf16 | fp32).
    _ANTHROPIC_DTYPES = (torch.bfloat16, torch.float32)
    #: Provider cells of capability 9.0 that dump core below a CUDA-13 driver (H100: driver 575 / CUDA 12.9), refused by name: pair_c256_n4
    #: (its serving call engages the cell's esm_t16 cubin, an sm_90a binary built with nvrtc 13.0, at every size measured: L 128 and 384).
    #: The same cell name on capability 8.0 (A100) is a portable Triton row (pf / v1): never excluded there.
    _ANTHROPIC_EXCLUDED_CELLS: tuple[str, ...] = ("|pair_c256_n4|",)

    @staticmethod
    def _anthropic_family(x: torch.Tensor) -> str:
        """The provider's cell family of the call: ``pair`` ([B, L, L, c]: L^2 rows), ``single`` ([B, L, c]), ``rows`` (an MSA [B, S, L,
        c])."""
        if x.dim() == 4 and x.shape[1] == x.shape[2]:
            return "pair"
        return "single" if x.dim() == 3 else "rows"

    def _anthropic_select(self, x: torch.Tensor) -> tuple[Any, tuple[Any, str | None]]:
        from foldjet_engine.modules import _anthropic

        prov = _anthropic.load("opt_core.kernels.transition")
        return prov, _anthropic.kernel_selection(
            prov,
            "fast",
            c=self.d_hidden,
            hidden=self.d_hidden * self.n,
            n_tokens=int(x.shape[-2]),
            dtype={torch.bfloat16: "bf16", torch.float32: "fp32"}[x.dtype],
            family=self._anthropic_family(x),
            residual=self._anthropic_family(x) == "pair",
            cc="{}.{}".format(*torch.cuda.get_device_capability(x.device)),
            rows_count=x.numel() // self.d_hidden,
        )

    def _anthropic_core_refusal(self, x: torch.Tensor) -> str | None:
        sel, why = self._anthropic_select(x)[1]
        from foldjet_engine.modules import _anthropic

        if (
            sel is not None
            and str(sel.cell_key).startswith("9.")
            and not _anthropic.cuda13_cubins_load()
            and any(c in str(sel.cell_key) for c in self._ANTHROPIC_EXCLUDED_CELLS)
        ):
            return f"the provider cell {sel.cell_key} dumps core below a CUDA-13 driver (its sm_90a cubin): refused by name"
        return why

    #: Where the shared core's provider has no cell for the call, the kits' own transition kernels of that form (the module is
    #: model-agnostic: the kit of the models the row serves):
    #:   ``"ef2"``  an MSA stream of width 128, bf16 (ESMFold2 / OpenDDE / Protenix-v2 rows): the esmfold2 kit's ``ef2_msa_v2.mtr_fused``
    #:              (LN + W12 + silu(x1) * x2 + W3 + the residual in one Triton kernel per row block; hidden a multiple of 64)
    #:   ``"pf"``   otherwise: ``opt_core.attn.pair_fused.transition`` (impl fpf, LN in the kernel; the pair transition the Boltz-2
    #:              pairfuse and OpenFold3 kits install), served where its cell table / safe settings take (C, n*C)
    def _anthropic_route(self, x: torch.Tensor) -> tuple[str | None, str | None]:
        from foldjet_engine.modules import _anthropic

        if (
            self._anthropic_family(x) == "pair"
            and (self.d_hidden, self.d_hidden * self.n) == (384, 1536)
            and x.dtype == torch.bfloat16
            and not self.training
        ):
            # the pair transition of OpenDDE (c_z 384 x 4; the row is OpenDDE's alone): its kit's own composition (fpf_transition_odde
            # sep16: the module's LN -> bf16, two cuBLAS GEMMs, the Triton silu(a) * b kernel, the out GEMM)
            why = _anthropic.missing("fpf_transition_odde", path=_ODDE_ARMT)
            if why is None:
                return "odde", None
        why_core = self._anthropic_core_refusal(x)
        if why_core is None:
            return "core", None
        if (
            x.dtype == torch.bfloat16
            and self._anthropic_family(x) == "rows"
            and self.d_hidden == 128
            and (self.d_hidden * self.n) % 64 == 0
        ):
            why = _anthropic.missing("ef2_msa_v2", path="esmfold2/opt/forward/fast_inference/driver")
            if why is None:
                return "ef2", None
            why_core += f"; esmfold2 mtr_fused: {why}"
        why = _anthropic.missing("opt_core.attn.pair_fused")
        if why is None:
            ok, why = _anthropic.load("opt_core.attn.pair_fused").supported_transition(
                x, self._anthropic_pf_weights(x), impl="fpf", ln="fused", residual=False
            )
            if ok:
                return "pf", None
        return None, f"{why_core}; pair_fused.transition: {why}"

    def _anthropic_pf_weights(self, x: torch.Tensor):
        from foldjet_engine.modules import _anthropic

        params = (self.expand_a.weight, self.expand_b.weight, self.squeeze.weight, self.ln_in.weight, self.ln_in.bias)
        key = (x.device, *((*_capture.tensor_id(p), p.dtype) for p in params))
        if getattr(self, "_anthropic_pf_key", None) != key:
            self._anthropic_pf = _anthropic.load("opt_core.attn.pair_fused").pack_transition_weights(
                w_out=params[2], ln_w=params[3], ln_b=params[4], w_a=params[0], w_b=params[1], eps=self.ln_in.eps, device=x.device
            )
            self._anthropic_pf_key = key
        return self._anthropic_pf

    def _supports_anthropic(self, x: torch.Tensor) -> str | None:
        from foldjet_engine.modules import _anthropic

        why = _anthropic.unavailable("opt_core.kernels.transition", x.device)
        if why is not None:
            return why
        if x.dtype not in self._ANTHROPIC_DTYPES:
            return f"dtype {x.dtype}: the provider has bfloat16 / float32 cells only"
        if x.dim() < 2:
            return "x must be [..., L, d_hidden]"
        if torch.is_grad_enabled():
            if any(p.requires_grad for p in self.parameters()):
                return (
                    "training with parameter gradients: the kits' differentiable transitions (opt_core transition_autograd rows esm_kd3*, "
                    "ef2inv LNLinearSwiGLUFrozen) are dX-only with frozen weights; freeze the parameters or call under torch.no_grad()"
                )
            return self._anthropic_autograd_select(x)[1][1]
        return self._anthropic_route(x)[1]

    def _anthropic_autograd_select(self, x: torch.Tensor):
        """The provider's differentiable row (``transition_autograd``: esm_kd3 / esm_t15_kd3 / esm_t16_kd3, forward + dX backward, frozen
        weights) for a frozen module whose input takes a gradient."""
        from foldjet_engine.modules import _anthropic

        prov = _anthropic.load("opt_core.kernels.transition")
        return prov, _anthropic.kernel_selection(
            prov,
            "fast",
            c=self.d_hidden,
            hidden=self.d_hidden * self.n,
            n_tokens=int(x.shape[-2]),
            dtype={torch.bfloat16: "bf16", torch.float32: "fp32"}[x.dtype],
            direction="fwdbwd",
            family="esmpair",
            residual=True,
            cc="{}.{}".format(*torch.cuda.get_device_capability(x.device)),
            rows_count=x.numel() // self.d_hidden,
        )

    def _forward_anthropic(self, x: torch.Tensor) -> torch.Tensor:
        if self.dead:  # inference only: a dead instance returns the residual input (as the reference does)
            return x
        if torch.is_grad_enabled():  # a frozen module, the input takes a gradient: the provider's differentiable row (dX backward)
            prov, (sel, _why) = self._anthropic_autograd_select(x)
            with torch.no_grad():
                pack = prov.pack(
                    w_a=self.expand_a.weight.to(x.dtype),
                    w_b=self.expand_b.weight.to(x.dtype),
                    w_o=self.squeeze.weight.to(x.dtype),
                    ln_w=self.ln_in.weight.to(x.dtype),
                    ln_b=self.ln_in.bias.to(x.dtype),
                    eps=self.ln_in.eps,
                )
            return prov.transition_autograd(x.contiguous(), pack, word="fast", n_tokens=int(x.shape[-2]), _sel=sel)[0]
        route, _ = self._anthropic_route(x)
        if route == "odde":
            from types import SimpleNamespace

            from foldjet_engine.modules import _anthropic

            kit = _anthropic.load("fpf_transition_odde", path=_ODDE_ARMT)
            if getattr(self, "_anthropic_odde", None) is None:  # OpenDDE's attribute schema; the kit caches its bf16 weights by version
                self._anthropic_odde = SimpleNamespace(
                    c_in=self.d_hidden,
                    linear_no_bias_a=self.expand_a,
                    linear_no_bias_b=self.expand_b,
                    linear_no_bias=self.squeeze,
                    layernorm1=self.ln_in,
                    training=False,
                )
            return kit.forward_sep16(self._anthropic_odde, x.contiguous()).to(x.dtype) + x
        if route == "ef2":
            from types import SimpleNamespace

            from foldjet_engine.modules import _anthropic

            kit = _anthropic.load("ef2_msa_v2", path="esmfold2/opt/forward/fast_inference/driver")
            key = tuple(_capture.tensor_id(p) for p in self.parameters())
            if getattr(self, "_anthropic_ef2_key", None) != key:  # the kit caches W12^T / W3^T on this object by the weights' identity
                with torch.no_grad():
                    w12 = torch.cat([self.expand_a.weight, self.expand_b.weight], 0)  # [x1 | x2] rows: x1 the silu branch
                self._anthropic_ef2 = SimpleNamespace(
                    norm=self.ln_in, ffn=SimpleNamespace(w12=SimpleNamespace(weight=w12), w3=self.squeeze)
                )
                self._anthropic_ef2_key = key
            return kit.mtr_fused(self._anthropic_ef2, x.contiguous())  # x + transition(x), bf16
        if route == "pf":
            from foldjet_engine.modules import _anthropic

            PF = _anthropic.load("opt_core.attn.pair_fused")
            x = x.contiguous()
            return PF.transition(x, self._anthropic_pf_weights(x), residual=False, ln="fused", impl="fpf").to(x.dtype) + x
        prov, (sel, _why) = self._anthropic_select(x)
        if sel.row in (
            "engine_module",
            "compile",
        ):  # the provider measured the caller's own module fastest for this cell: the release runs it
            return self._forward_pytorch(x)
        params = (self.expand_a.weight, self.expand_b.weight, self.squeeze.weight, self.ln_in.weight, self.ln_in.bias)
        key = (x.dtype, *((*_capture.tensor_id(p), p.dtype) for p in params))
        if getattr(self, "_anthropic_pack_key", None) != key:
            # the reference casts every parameter to the activation dtype (fp32 masters, the fp32-pinned LayerNorm affine): the same values
            # here
            self._anthropic_pack = prov.pack(
                w_a=params[0].to(x.dtype),
                w_b=params[1].to(x.dtype),
                w_o=params[2].to(x.dtype),
                ln_w=params[3].to(x.dtype),
                ln_b=params[4].to(x.dtype),
                eps=self.ln_in.eps,
            )
            self._anthropic_pack_key = key
        x = x.contiguous()
        folded = self._anthropic_family(x) == "pair"  # the kits fold the pair block's residual into the kernel (z += T(z))
        y, served = prov.transition(
            x, self._anthropic_pack, word="fast", residual=folded, n_tokens=int(x.shape[-2]), family=self._anthropic_family(x)
        )
        if served.row != sel.row:
            from foldjet_engine.modules.primitives import BackendUnsupported

            raise BackendUnsupported(
                f"Transition backend 'anthropic': the provider served row {served.row!r}, its selection was {sel.row!r}"
            )
        # pair: x + update folded in the kernel (the kits' block statement); otherwise the update, then the residual (two roundings)
        return y if folded else y + x

    # ------------------------------------------------------------------------------------------------------------- engine kernels
    def _supports_engine(self, x: torch.Tensor) -> str | None:
        if x.dim() < 2 or x.shape[-1] != self.d_hidden:
            return f"x must be [..., {self.d_hidden}]"
        if x.numel() == 0:
            return "empty input"
        for p in (self.ln_in.weight, self.ln_in.bias):
            if p is None:
                return "the kernels take the affine LayerNorm (weight and bias)"
        return None

    def _supports_cuda(self, x: torch.Tensor) -> str | None:
        if a100(x) or sm120(x) or sm86(x):  # A100 / RTX 5090 / RTX A5000, A6000: the sm_80 sources (built for sm_120a on the 5090, for sm_86 on the A5000 / A6000)
            return self._supports_cuda_sm80(x)
        if b200(x):
            return self._supports_cuda_sm100(x)
        from foldjet_engine.kernels.transition.cuda import fused_generic_sm90a, fused_sm90a, fused_wide_sm90a

        why = h100_unsupported(x) or self._supports_engine(x)
        if why is not None:
            return why
        if x.dtype not in (torch.bfloat16, torch.float32):
            return f"dtype {x.dtype}: the sm_90a kernels take bfloat16 (float32 on TF32) activations"
        matrices = (self.expand_a.weight, self.expand_b.weight, self.squeeze.weight)
        if any(p.dtype not in (torch.bfloat16, torch.float32) for p in matrices) or len({p.dtype for p in matrices}) != 1:
            return "the projections must share one dtype, bfloat16 or float32"
        wa, ws = self.expand_a.weight, self.squeeze.weight
        if x.dtype is torch.float32 and not fused_generic_sm90a._tf32_allowed():  # TF32 off: the IEEE fp32 chain (kernels/ieee_f32)
            from foldjet_engine.kernels import ieee_f32

            if ieee_f32.supported_transition(x, wa, self.squeeze.weight, hopper=True):
                return None
            return f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}: no IEEE fp32 build takes it (D a multiple of 4 up to {ieee_f32.MAX_D}, hidden a multiple of 4)"
        if any(k.supported(x, wa, ws) for k in (fused_sm90a, fused_wide_sm90a, fused_generic_sm90a)):
            return None
        return (
            f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}, {x.numel() // self.d_hidden} rows: no sm_90a build takes it (generic: d a "
            "multiple of 64 up to 1024, hidden a multiple of 128)"
        )

    def _forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return x
        if a100(x) or sm120(x) or sm86(x):
            from foldjet_engine.kernels.transition.cuda import transition_sm80

            out = transition_sm80(
                x, self.ln_in.weight, self.ln_in.bias, self.expand_a.weight, self.expand_b.weight, self.squeeze.weight, self.ln_in.eps
            )
            if out is None:
                from foldjet_engine.modules.primitives import BackendUnsupported

                raise BackendUnsupported("Transition backend 'cuda': no sm_80 Transition build takes this call")
            return out
        if b200(x):
            from foldjet_engine.kernels.transition.cuda.route_sm100a import transition_sm100a

            out = transition_sm100a(
                x, self.ln_in.weight, self.ln_in.bias, self.expand_a.weight, self.expand_b.weight, self.squeeze.weight, self.ln_in.eps
            )
            if out is None:
                from foldjet_engine.modules.primitives import BackendUnsupported

                raise BackendUnsupported("Transition backend 'cuda': no sm_100a Transition build takes this call")
            return out
        from foldjet_engine.kernels.transition.cuda import transition_sm90a

        out = transition_sm90a(
            x, self.ln_in.weight, self.ln_in.bias, self.expand_a.weight, self.expand_b.weight, self.squeeze.weight, self.ln_in.eps, self.n
        )
        if out is None:  # no build takes the call (a build failure raises _nvcc.KernelBuildError before this); never another backend
            from foldjet_engine.modules.primitives import BackendUnsupported

            raise BackendUnsupported("Transition backend 'cuda': no sm_90a Transition build takes this call")
        return out

    def _supports_cuda_sm80(self, x: torch.Tensor) -> str | None:
        """A100 and GeForce RTX 5090 (the same sources built for sm_120a; there only the wide chain: the one-kernel builds need more than
        its 99 KB of shared memory a block): ``kernels/transition/cuda.transition_sm80`` (``fused_sm80`` at D 128 / n 4 with whole 256-row
        tiles and enough rows, ``fused_wide_sm80`` at D 64 / 128 / 256 / 384 / 512 / 768 with a hidden width a multiple of 64, any row
        count): bf16 activations, bf16 or fp32-master parameters, forward and backward; fp32 activations where torch allows TF32
        (``fused_wide_sm80.transition_f32_sm80``: fp16 products at TF32's rounding, a TF32 backward) and, with TF32 off, IEEE fp32
        (``kernels/ieee_f32``: the engine's own FFMA GEMMs, forward and backward)."""
        from foldjet_engine.kernels.transition.cuda import fused_fwd_sm80, fused_wide_sm80

        why = self._supports_engine(x)
        if why is not None:
            return why
        if x.dtype not in (torch.bfloat16, torch.float32):
            return f"dtype {x.dtype}: the sm_80 Transition kernels take bfloat16 (float32 on TF32) activations"
        matrices = (self.expand_a.weight, self.expand_b.weight, self.squeeze.weight)
        if any(p.dtype not in (torch.bfloat16, torch.float32) for p in matrices) or len({p.dtype for p in matrices}) != 1:
            return "the projections must share one dtype, bfloat16 or float32"
        wa, ws = self.expand_a.weight, self.squeeze.weight
        if x.dtype is torch.float32 and not fused_wide_sm80.tf32_allowed():
            # fp32 with TF32 off = IEEE products (the 2026-11-06 rule): the engine's own IEEE fp32 CUDA chain (kernels/ieee_f32: FFMA GEMMs
            # with the SwiGLU / residual / SwiGLU-backward epilogues, LayerNorm row kernels), any row count, forward and backward
            from foldjet_engine.kernels import ieee_f32

            if not ieee_f32.supported_transition(x, wa, ws):
                return (
                    f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}: no IEEE fp32 build takes it (D a multiple of 4 up to {ieee_f32.MAX_D}, "
                    "hidden a multiple of 4)"
                )
            return None
        rows, limit = x.numel() // x.shape[-1], fused_fwd_sm80.max_rows(x.device, x.dtype)
        if rows > limit and torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in self.parameters())):
            return (
                f"{rows} rows with a gradient: the sm_80 Transition kernels take at most {limit} rows per call (one launch's work lists / row "
                "grid); inference splits the rows, training does not"
            )
        if x.dtype is torch.float32:
            if not fused_wide_sm80.f32_supported(x, wa, ws):
                return (
                    f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}: no sm_80 fp32 build takes it (D in {fused_wide_sm80.F32_WIDTHS}, hidden a "
                    "multiple of 64)"
                )
            if not fused_wide_sm80.f32_available(x, wa, ws):
                return "the sm_80 Transition extension failed to build"
            return None
        if not fused_wide_sm80.supported(x, wa, ws):
            return (
                f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}: no sm_80 build takes it (D in {fused_wide_sm80.WIDTHS}, hidden a "
                f"multiple of 64; on the A100 also D in {fused_wide_sm80.XWIDTHS})"
            )
        if fused_wide_sm80.route(x, wa, ws) is None:
            return "the sm_80 Transition extension failed to build"
        return None

    def _supports_cuda_sm100(self, x: torch.Tensor) -> str | None:
        """B200 (sm_100a): ``kernels/transition/cuda/route_sm100a.transition_sm100a`` -- ``fused_sm100a`` (D 128, n 4) and
        ``fused_wide_sm100a`` (D 64-512 with n 2 / 4, D 768 with n 2) on whole 128-row tiles (a ragged bf16 call zero-padded to them), else
        ``fused_generic_sm100a`` (D a multiple of 64 up to 1024, hidden a multiple of 128, any row count; fp32 activations on TF32
        tensor cores, so only where torch allows TF32). bf16 / fp32 parameters (fp32 masters cast inside, their gradients fp32)."""
        from foldjet_engine.kernels.transition.cuda import fused_generic_sm100a, route_sm100a

        why = self._supports_engine(x)
        if why is not None:
            return why
        if x.dtype not in (torch.bfloat16, torch.float32):
            return f"dtype {x.dtype}: the sm_100a kernels take bfloat16 (float32 on TF32) activations"
        matrices = (self.expand_a.weight, self.expand_b.weight, self.squeeze.weight)
        if any(p.dtype not in (torch.bfloat16, torch.float32) for p in matrices) or len({p.dtype for p in matrices}) != 1:
            return "the projections must share one dtype, bfloat16 or float32"
        wa, ws = self.expand_a.weight, self.squeeze.weight
        # TF32 off: the IEEE fp32 chain (kernels/ieee_f32 built for sm_100a)
        if x.dtype is torch.float32 and not fused_generic_sm100a._tf32_allowed():
            from foldjet_engine.kernels import ieee_f32

            if ieee_f32.supported_transition(x, wa, ws, hopper=True):
                return None
            return f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}: no IEEE fp32 build takes it (D a multiple of 4 up to {ieee_f32.MAX_D}, hidden a multiple of 4)"
        if not route_sm100a.supported(x, wa, ws):
            return (
                f"d_hidden {self.d_hidden}, hidden {wa.shape[0]}: no sm_100a build takes it (generic: d a multiple of 64 up to 1024, hidden a "
                "multiple of 128)"
            )
        return None

    def _supports_triton(self, x: torch.Tensor) -> str | None:
        why = triton_unsupported(x) or self._supports_engine(x)
        if why is not None:
            return why
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return f"dtype {x.dtype}: the Triton kernels take bfloat16 / float16 / float32 activations"
        return None

    def _forward_triton(self, x: torch.Tensor) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return x
        from foldjet_engine.kernels.transition.triton.residual import transition_residual

        rows = _as_rows3(x)
        # the reference casts every projection to the activation dtype (fp32 masters, bf16 weights under fp32 activations): the casts stay
        # in autograd, so a master's gradient lands on it in fp32
        y = transition_residual(
            rows,
            self.ln_in.weight,
            self.ln_in.bias,
            self.expand_a.weight.to(x.dtype),
            self.expand_b.weight.to(x.dtype),
            self.squeeze.weight.to(x.dtype),
            self.ln_in.eps,
        )
        return y.reshape(x.shape)


class TransitionAF2(BackendModule, MasterWeights):
    """AlphaFold 2 / AlphaFold-Multimer's transition (Jumper et al. 2021 Suppl. Alg. 9 / 15, ``modules.Transition``) -- **not** a
    SwiGLU::

        h = LN(x)                                      # ln_in (input_layer_norm)
        y = x + (relu(W_1 h + b_1) W_2^T + b_2)        # expand (transition1, "relu" init), squeeze (transition2, zero init)

    Read off the release: one expand projection with a bias and a plain ReLU, not the two bias-free projections and the SiLU gate of
    :class:`Transition`; the ``mask`` argument of AlphaFold 2's ``Transition.__call__`` is expanded and then never used, so the module
    takes none either. ``n`` (``num_intermediate_factor``) is 4 in the evoformer and the extra-MSA stack (``d_hidden`` 128 for the pair,
    256 for the MSA) and 2 in the template pair stack (``d_hidden`` 64). The released biases are not small (mean |b_1| ~ 0.18-0.22,
    mean |b_2| ~ 0.15-0.20), so they are real parameters.

    ``Transition(..., model="af2")`` builds this class. The engine's own ``Transition`` kernels cannot serve it (they fuse a SwiGLU over
    bias-free projections and have no ReLU form and no bias slot), so this class has its own:

    ``"cuda"`` (H100): ``kernels/transition/cuda/af2_sm90a.transition_af2_sm90a`` -- ``ln_fwd`` (the generic Transition's LayerNorm row
    kernel) then two wgmma GEMMs with the bias and the ReLU, and the bias and the residual, in their epilogues; the backward reads the
    ReLU mask off the saved ``h`` (``gate_relu``, whose epilogue also sums ``dpre``'s columns as per-CTA partials -- ``db_1`` without a
    pass of its own), takes ``d_xn`` through the second GEMM against ``W_1`` as stored and finishes in ``ln_bwd`` (residual included,
    per-CTA affine partials), with the two matrix gradients by cuBLAS and both bias gradients by fixed-order reductions. bf16
    activations, ``d_hidden`` a multiple of 64 up to 1024 and a hidden width a multiple of 64, any row count; bf16 or fp32-master
    parameters (cast inside, their gradients fp32).

    ``"triton"``: ``kernels/transition/triton/af2.transition_af2_triton`` -- the same five steps as portable Triton kernels (the weight
    gradients cuBLAS), any width, bf16 / fp16 / fp32 (fp32 dots IEEE unless torch allows TF32).

    The reference ``pytorch`` statements are five eager kernels (LayerNorm, GEMM + bias, ReLU, GEMM + bias, residual).

    ``forward(x, residual=False)`` returns the **update** ``transition(x)`` instead of ``x + transition(x)``, on every backend. An
    AlphaFold 2 trunk's pair activations are a residual stream: writing ``x + update`` back in bf16 resolves the update only to
    ``ulp(|x|)``, so over the 48 evoformer blocks a small update is quantised against a large carrier and the design gradient
    ``d(pLDDT)/d(sequence)`` loses its direction (cosine against the JAX reference 0.998 -> 0.837, where JAX against itself at the
    other matmul precision is 0.988). A caller that keeps the stream in fp32 and adds the update there does not pay that; this flag
    is how it gets the update. The update is still rounded once, from the squeeze's own fp32 accumulator with the bias on it.
    ``residual=True`` (the default, and every requirements row) is bit-identical to the same call before the flag existed: it runs
    the same kernels, down to the same template instantiations.

    Parameters as :class:`Transition`.
    """

    # history: docs/version_history/modules.transition.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results

    backends = ("pytorch", "cuda", "triton")
    backend_versions: ClassVar[dict[str, int]] = {
        # 2: db_1 is summed inside the A_GATE epilogue as per-CTA partials (dpre is no longer read a third time) and the db_2 column
        #    sum reads 16 bytes a thread -- the backward's values move by the one rounding the fused sum no longer takes
        # 3: the AF2 module's backward skips every parameter gradient when none is asked (a design run descends the input only)
        "cuda:h100_sm90": 3,
        "triton:h100_sm90": 1,
    }

    #: A numerically dead instance of a checkpoint (set by a model's checkpoint loader): inference returns the residual input.
    dead: bool = False

    def __init__(
        self,
        d_hidden: int = 128,
        n: int = 4,
        master_weights: bool = False,
        *,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.n = n
        self.ln_in = LayerNorm(d_hidden, dtype=torch.bfloat16)
        self.expand = Linear(d_hidden, d_hidden * n, bias=True, init="relu", bias_init="zero", dtype=torch.bfloat16)
        self.squeeze = Linear(d_hidden * n, d_hidden, bias=True, init="zero", dtype=torch.bfloat16)
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    def _forward_pytorch(self, x: torch.Tensor, residual: bool = True) -> torch.Tensor:
        """``y = x + transition(x)``; with ``residual=False`` the update ``transition(x)`` alone (the residual is this module's own
        input ``x``, so the caller adds it)."""
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return x if residual else torch.zeros_like(x)
        # The norm affine is fp32-pinned and the projections may be fp32 masters: every parameter is cast to the activation dtype.
        h = F.layer_norm(x, (self.d_hidden,), self.ln_in.weight.to(x.dtype), self.ln_in.bias.to(x.dtype), self.ln_in.eps)
        h = F.relu(F.linear(h, self.expand.weight.to(x.dtype), self.expand.bias.to(x.dtype)))
        out = F.linear(h, self.squeeze.weight.to(x.dtype), self.squeeze.bias.to(x.dtype))
        return out + x if residual else out

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = stream_shape(stream, samples=samples, length=length, depth=depth, width=self.d_hidden)
        return {"x": random_input(shape, dtype=dtype, device=device, generator=generator)}

    # ------------------------------------------------------------------------------------------------------------- engine kernels
    def _supports_engine(self, x: torch.Tensor, residual: bool = True) -> str | None:
        if x.dim() < 2 or x.shape[-1] != self.d_hidden:
            return f"x must be [..., {self.d_hidden}]"
        if x.numel() == 0:
            return "empty input"
        for p in (self.ln_in.weight, self.ln_in.bias, self.expand.bias, self.squeeze.bias):
            if p is None:
                return "the kernels take the affine LayerNorm and both linear biases"
        return None

    def _supports_cuda(self, x: torch.Tensor, residual: bool = True) -> str | None:
        from foldjet_engine.kernels.transition.cuda import af2_sm90a

        why = h100_unsupported(x) or self._supports_engine(x, residual)
        if why is not None:
            return why
        if x.dtype is not torch.bfloat16:
            return f"dtype {x.dtype}: the sm_90a AF2 transition kernels take bfloat16 activations"
        w1, w2 = self.expand.weight, self.squeeze.weight
        if any(p.dtype not in (torch.bfloat16, torch.float32) for p in (w1, w2)) or w1.dtype != w2.dtype:
            return "the projections must share one dtype, bfloat16 or float32"
        if not af2_sm90a.supported(x, w1, w2):
            return (
                f"d_hidden {self.d_hidden}, hidden {w1.shape[0]}: no sm_90a AF2 build takes it (d a multiple of 64 up to "
                f"{af2_sm90a.MAX_D}, hidden a multiple of 64)"
            )
        if not af2_sm90a.available(x, w1, w2):
            return "the sm_90a AF2 transition extension failed to build"
        return None

    def _forward_cuda(self, x: torch.Tensor, residual: bool = True) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return x if residual else torch.zeros_like(x)
        from foldjet_engine.kernels.transition.cuda.af2_sm90a import transition_af2_sm90a

        return transition_af2_sm90a(
            x,
            self.ln_in.weight,
            self.ln_in.bias,
            self.expand.weight,
            self.expand.bias,
            self.squeeze.weight,
            self.squeeze.bias,
            self.ln_in.eps,
            residual,
        )

    def _supports_triton(self, x: torch.Tensor, residual: bool = True) -> str | None:
        why = triton_unsupported(x) or self._supports_engine(x, residual)
        if why is not None:
            return why
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return f"dtype {x.dtype}: the Triton kernels take bfloat16 / float16 / float32 activations"
        return None

    def _forward_triton(self, x: torch.Tensor, residual: bool = True) -> torch.Tensor:
        if self.dead and not (self.training or torch.is_grad_enabled()):
            return x if residual else torch.zeros_like(x)
        from foldjet_engine.kernels.transition.triton.af2 import transition_af2_triton

        return transition_af2_triton(
            x,
            self.ln_in.weight,
            self.ln_in.bias,
            self.expand.weight,
            self.expand.bias,
            self.squeeze.weight,
            self.squeeze.bias,
            self.ln_in.eps,
            residual,
        )


#: ``Transition(model=name)`` -> the class it builds (``None`` / an unlisted key: :class:`Transition`).
TRANSITION_MODELS: dict[str, type[BackendModule]] = {"af2": TransitionAF2}


class ConditionedTransition(BackendModule):
    """AdaLN + SwiGLU transition + sigmoid conditioning gate. Given the RAW activation ``x`` and conditioning ``cond``::

        h = ada_ln_in(x, cond)                 # AdaLN
        a = h @ Wa^T ; b = h @ Wb^T            # expand_a, expand_b (no bias)
        out = (silu(a) * b) @ Ws^T             # SwiGLU, squeeze (no bias)
        scale = cond @ Wsc^T + b_sc            # to_scale (with bias)
        return x + sigmoid(scale) * out        # output gate, residual

    Parameters
    ----------
    d_hidden : int
        Feature dimension of ``x`` (and of the output).
    d_cond : int
        Feature dimension of the conditioning input ``cond``.
    n : int
        SwiGLU expansion factor (hidden width ``n * d_hidden``).
    dtype : torch.dtype
        Dtype of the projections and of the AdaLN (fp32 by default).
    backend : str
        See :class:`BackendModule`.

    ``backend="triton"`` (engine 2.4's portable path): the AdaLN on its own ``"triton"`` backend, then the tail on
    ``kernels/conditioned_transition/triton`` -- a gradient: ``training.cond_transition_train`` (cuBLAS GEMMs around the Triton SwiGLU /
    gate passes, the residual add in the gate pass; the backward's gate-grad and SwiGLU-grad in Triton); inference:
    ``inference.cond_transition_inference`` (the fully fused b2b kernel, d_hidden <= 128) or ``composed.cond_transition_inference_composed``
    (expand + SwiGLU, then squeeze + gate + residual; wider d). bf16 or fp32 activations (fp32 master weights under bf16 autocast cast
    per call), CUDA. A part of the bias-only token DiT's Triton path, not a requirements module of its own.
    """

    backends = ("pytorch", "triton")

    def __init__(
        self,
        d_hidden: int = 128,
        d_cond: int = 128,
        n: int = 2,
        dtype: torch.dtype = torch.float32,
        *,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.d_cond = d_cond
        self.n = n
        # Checkpoint keys: ada_ln_in.* + the flat tail.
        self.ada_ln_in = AdaptiveLayerNorm(d_hidden=d_hidden, d_cond=d_cond, dtype=dtype)
        self.dtype = dtype
        self.expand_a = Linear(d_hidden, d_hidden * n, bias=False, init="relu", dtype=dtype)
        self.expand_b = Linear(d_hidden, d_hidden * n, bias=False, init="relu", dtype=dtype)
        self.squeeze = Linear(d_hidden * n, d_hidden, bias=False, init="zero", dtype=dtype)
        self.to_scale = Linear(d_cond, d_hidden, bias=True, init="default", dtype=dtype)
        self.set_backend(backend)

    def _forward_pytorch(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """ALWAYS returns the residual output ``x + delta(x, cond)`` (the residual is this module's own input). A caller that composes the
        update some other way (a magnitude-preserving sum, a released checkpoint's own residual) takes :meth:`delta`."""
        return x + self.delta(x, cond)

    def delta(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """The update alone (no residual). ``x`` is the RAW residual-stream activation, ``cond`` the conditioning signal."""
        h = self.ada_ln_in(x, cond)
        out = master_linear(self.squeeze, self._hidden(h))
        scale = master_linear(self.to_scale, cond)
        return torch.sigmoid(scale) * out

    def _hidden(self, h: torch.Tensor) -> torch.Tensor:
        """The SwiGLU hidden ``silu(W_a h) * (W_b h)`` of the normalised ``h`` (``[..., n * d_hidden]``)."""
        a = master_linear(self.expand_a, h)
        b = master_linear(self.expand_b, h)
        return F.silu(a) * b

    # ------------------------------------------------------------------------------------------------------------ "triton"
    def set_backend(self, backend: str = "pytorch"):
        super().set_backend(backend)
        ada = getattr(self, "ada_ln_in", None)  # absent while nn.Module.__init__ runs the first set_backend
        if isinstance(ada, BackendModule):
            ada.set_backend(backend if ada.has_backend(backend) else "pytorch")
        return self

    def _supports_triton(self, x: torch.Tensor, cond: torch.Tensor) -> str | None:
        why = triton_unsupported(x) or _activation_dtype_reason(x, cond)
        if why is not None:
            return why
        if type(self) is not ConditionedTransition:
            return f"{type(self).__name__}: the Triton tail kernels compute the plain SwiGLU (no up-gate projection)"
        if not isinstance(self.ada_ln_in, AdaptiveLayerNorm):
            return f"the AdaLN is a {type(self.ada_ln_in).__name__} (the Triton path runs AdaptiveLayerNorm)"
        if any(m.bias is not None for m in (self.expand_a, self.expand_b, self.squeeze)) or self.to_scale.bias is None:
            return "bias-free expand / squeeze and a to_scale with a bias (the tail kernels' operands)"
        if tuple(x.shape[:-1]) != tuple(cond.shape[:-1]) or x.dim() < 2:
            return f"x [..., d_hidden] and cond [..., d_cond] with the same leading shape, got {tuple(x.shape)} / {tuple(cond.shape)}"
        return self.ada_ln_in._supports_triton(x, cond)

    def _forward_triton(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.conditioned_transition.triton import (
            cond_transition_inference,
            cond_transition_inference_composed,
            cond_transition_train,
        )

        h = self.ada_ln_in(x, cond)  # the AdaLN's "triton" backend (set_backend)
        dt, d = x.dtype, x.shape[-1]
        length = x.shape[-2]  # the kernels' shape key: the token / atom count of the un-flattened activation
        wa, wb, ws, wsc, bsc = (
            t.to(dt) for t in (self.expand_a.weight, self.expand_b.weight, self.squeeze.weight, self.to_scale.weight, self.to_scale.bias)
        )
        h2, c2, res = h.reshape(-1, d), cond.reshape(-1, cond.shape[-1]), x.reshape(-1, d)
        with torch.autocast("cuda", enabled=False):
            if _wants_grad(self, x, cond):
                y = cond_transition_train(h2, c2, wa, wb, ws, wsc, bsc, length, res)
            elif d <= 128:
                y = res + cond_transition_inference(h2.contiguous(), c2.contiguous(), wa, wb, ws, wsc, bsc, length)
            else:
                y = cond_transition_inference_composed(h2.contiguous(), c2.contiguous(), wa, wb, ws, wsc, bsc, length, res.contiguous())
        return y.reshape(x.shape)


class UpGatedConditionedTransition(ConditionedTransition):
    """Boltz-2's conditioned transition: :class:`ConditionedTransition` whose SwiGLU hidden is gated once more by a third projection of the
    normalised input (``up``, no bias)::

        hidden = silu(W_a h) * (W_b h) * (W_u h)
    """

    def __init__(
        self,
        d_hidden: int = 128,
        d_cond: int = 128,
        n: int = 2,
        dtype: torch.dtype = torch.float32,
        *,
        backend: str = "pytorch",
    ) -> None:
        super().__init__(d_hidden, d_cond, n, dtype, backend=backend)
        self.up = Linear(d_hidden, d_hidden * n, bias=False, init="default", dtype=dtype)

    def _hidden(self, h: torch.Tensor) -> torch.Tensor:
        return super()._hidden(h) * master_linear(self.up, h)
