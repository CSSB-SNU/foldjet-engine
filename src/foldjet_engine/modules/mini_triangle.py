"""BoltzGen's ``MiniTriangularUpdate``: a bi-directional triangular update whose output gate reads the update, not the pair.

::

    x = LN_in(pair);  x = W_p x * sigmoid(W_g x) * mask                      # [B, N, N, D]   (D = d_pair)
    a1 | b1 | a2 | b2 = chunks of x along channels                           # D / 4 each
    out1[i, j] = sum_k a1[i, k] b1[j, k]            (outgoing)
    out2[i, j] = sum_k a2[k, i] b2[k, j]            (incoming)
    x = LN_out(out1 | out2)                                                    # D / 2
    update = W_po x * sigmoid(W_go x)                                          # [B, N, N, D]

No residual and no dropout (the caller adds ``dropout * update``). It differs from
:class:`~foldjet_engine.modules.triangle.BidirectionalTriangleMultiplication` in the input projection (one ``D -> D`` projection chunked in
four, not two doubled-width ones), in the output gate (a function of the normalised product, ``D / 2 -> D``) and in carrying no residual.

``"cuda"`` (H100): the input LayerNorm and the product's LayerNorm on the engine's CUDA LayerNorm, both projections and their gates as one
GEMM each (``W_p | W_g`` stacked), the two triangular products as batched bf16 GEMMs over ``B * D / 4`` ``[N, N]`` matrices (fp32 accumulation
and fp32 output), the gates as fused elementwise passes; the backward is autograd's over those ops. bf16 operands, fp32 master parameters.
"""

from typing import ClassVar

import torch
import torch.nn.functional as F

from foldjet_engine.kernels import _capture
from foldjet_engine.modules.norm import LayerNorm
from foldjet_engine.modules.primitives import BackendModule, Linear, MasterWeights, master_autocast, pair_inputs, wide


class MiniTriangularUpdate(BackendModule, MasterWeights):
    """BoltzGen's mini triangular update (see the module docstring). ``forward(pair [B, N, N, D], mask [B, N] bool)`` -> update ``[B, N, N, D]``."""

    # history: docs/version_history/modules.mini_triangle.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 2}

    backends = ("pytorch", "cuda")

    def __init__(self, d_pair: int = 128, *, master_weights: bool = False, backend: str = "pytorch") -> None:
        super().__init__()
        if d_pair % 4:
            raise ValueError(f"d_pair {d_pair} must be a multiple of 4")
        self.d_pair = d_pair
        self.ln_in = LayerNorm(d_pair, eps=1e-5)
        self.to_p = Linear(d_pair, d_pair, bias=False, init="default")
        self.to_g = Linear(d_pair, d_pair, bias=False, init="gating")
        self.ln_out = LayerNorm(d_pair // 2)
        self.to_out = Linear(d_pair // 2, d_pair, bias=False, init="zero")
        self.to_out_gate = Linear(d_pair // 2, d_pair, bias=False, init="gating")
        if master_weights:
            self.set_master_weights()
        self.set_backend(backend)

    @staticmethod
    def _mask2d(mask: torch.Tensor | None, pair: torch.Tensor) -> torch.Tensor | None:
        if mask is None:
            return None
        if mask.dim() == 3:  # a [B, N, N] pair mask
            return mask.to(pair.dtype)
        return (mask[:, :, None] & mask[:, None, :]).to(pair.dtype)

    def _forward_pytorch(self, pair: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """The reference: BoltzGen's statements, the product in at least fp32."""
        with master_autocast(pair, self):
            x = self.ln_in(pair)
            x = self.to_p(x) * self.to_g(x).sigmoid()
            m = self._mask2d(mask, x)
            if m is not None:
                x = x * m.unsqueeze(-1)
            a1, b1, a2, b2 = torch.chunk(x.to(wide(x)), 4, dim=-1)
            out1 = torch.einsum("bikd,bjkd->bijd", a1, b1)
            out2 = torch.einsum("bkid,bkjd->bijd", a2, b2)
            x = torch.cat([out1, out2], dim=-1).to(x.dtype)
            x = self.ln_out(x)
            return self.to_out(x) * self.to_out_gate(x).sigmoid()

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        return pair_inputs(self.d_pair, length=length, samples=samples, dtype=dtype, device=device, generator=generator)

    # ------------------------------------------------------------------------------------------------------------------ cuda
    def _supports_cuda(self, pair: torch.Tensor, mask: torch.Tensor | None = None) -> str | None:
        if not pair.is_cuda:
            return "the cuda backend runs on CUDA tensors"
        if torch.cuda.get_device_capability(pair.device) not in ((9, 0), (8, 6)):
            return "the cuda backend supports H100 (sm_90a) and RTX A5000 / A6000 (sm_86)"
        if pair.dtype not in (torch.bfloat16, torch.float32):
            return f"dtype {pair.dtype}: bf16 or fp32 activations"
        if pair.dim() != 4 or pair.shape[1] != pair.shape[2] or pair.shape[-1] != self.d_pair:
            return f"pair must be [B, N, N, {self.d_pair}], got {tuple(pair.shape)}"
        return None

    def _stacked_weights(self, cdt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_grad_enabled():
            return _capture.param_forms(
                ("mini_triangle_weights", cdt),
                [self.to_p.weight, self.to_g.weight, self.to_out.weight, self.to_out_gate.weight],
                lambda: (
                    torch.cat([self.to_p.weight, self.to_g.weight], 0).to(cdt).contiguous(),
                    torch.cat([self.to_out.weight, self.to_out_gate.weight], 0).to(cdt).contiguous(),
                ),
                capture_reads_eager=True,
            )
        return (
            torch.cat([self.to_p.weight, self.to_g.weight], 0).to(cdt),
            torch.cat([self.to_out.weight, self.to_out_gate.weight], 0).to(cdt),
        )

    def _forward_cuda(self, pair: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, _, D = pair.shape
        q = D // 4
        cdt = torch.bfloat16
        w_in, w_out = self._stacked_weights(cdt)  # [2D, D], [2D, D/2]: projections and gates stacked
        x = self.ln_in(pair)
        y = F.linear(x.to(cdt), w_in)  # [B, N, N, 2D]
        from foldjet_engine.kernels import design_glue

        # the gates and the layout changes around the two matmuls are one launch each (kernels/design_glue, forward and backward); a pair mask
        # of its own ([B, N, N]), an sm120 card or ``FOLDJET_DESIGN_GLUE_OFF=mtu`` take the torch statements
        glue = (
            not design_glue.off("mtu")
            and design_glue.supported(y)
            and D <= 256
            and q <= 64
            and (mask is None or mask.dim() in (2, 3))
        )
        fp32 = pair.dtype == torch.float32
        if glue:
            planes = design_glue.mtu_in(y, None if mask is None else mask.bool())  # [4, B * q, N, N]
            o1 = torch.bmm(planes[0], planes[1].transpose(1, 2))
            o2 = torch.bmm(planes[2].transpose(1, 2), planes[3])
            o = design_glue.mtu_cat(o1, o2, B, fp32=fp32)  # [B, N, N, D/2]
            o = self.ln_out(o)
            z = F.linear(o.to(cdt), w_out)
            return design_glue.gate_mul(z, fp32=fp32)
        x = y[..., :D] * torch.sigmoid(y[..., D:])
        m = self._mask2d(mask, x)
        if m is not None:
            x = x * m.unsqueeze(-1)
        a1, b1, a2, b2 = x.split(q, dim=-1)
        # [B, N, N, q] -> [B * q, N, N] matrices, contracted over k: out1 = A B^T (A[i, k] = a1[i, k]), out2 = A^T B (A[k, i] = a2[k, i])
        def mats(t):
            return t.permute(0, 3, 1, 2).reshape(B * q, N, N)

        o1 = torch.bmm(mats(a1), mats(b1).transpose(1, 2))
        o2 = torch.bmm(mats(a2).transpose(1, 2), mats(b2))
        o = torch.cat([o1.view(B, q, N, N), o2.view(B, q, N, N)], dim=1).permute(0, 2, 3, 1)  # [B, N, N, D/2]
        o = self.ln_out(o.float() if pair.dtype == torch.float32 else o.to(cdt))
        z = F.linear(o.to(cdt), w_out)
        out = z[..., :D] * torch.sigmoid(z[..., D:])
        return out.to(pair.dtype)

    def set_backend(self, backend: str = "pytorch"):
        super().set_backend(backend)
        for norm in (self.ln_in, self.ln_out):
            norm.set_backend("cuda" if backend == "cuda" else "pytorch")
        return self
