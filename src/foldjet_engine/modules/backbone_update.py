"""The frame update of a structure-module layer (Genie 3's ``StructureLayer``): the 6-column Linear of the single stream, the unit quaternion and the composition with the frame, in ONE kernel.

    (q, shift) = s @ W.T + b                                   # [B, N, 6]: three quaternion components and a translation
    u          = quat_to_rot((1, q) / sqrt(|q|^2 + 1))         # the update's rotation
    R'         = R u,    t' = R shift + t                      # the frame composed with the update  (R [B, N, 3, 3], t [B, N, 3], fp32)

:func:`backbone_update` is those statements as one launch (a warp a token). Inference only (no backward). The arithmetic is fp32; the six dot products sum in a different
order from the reference's GEMM.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from foldjet_engine.modules.primitives import BackendModule, random_input


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``[..., 3, 3]`` of quaternions ``(a, b, c, d)`` (the quadratic form: not necessarily unit)."""
    a, b, c, d = q.unbind(-1)
    return torch.stack(
        [
            a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c),
            2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b),
            2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d,
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def _reference(s: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, rots: torch.Tensor, trans: torch.Tensor):
    params = torch.nn.functional.linear(s, w, bias)
    quats, shift = params[..., :3], params[..., 3:]
    denom = torch.sqrt(quats.square().sum(-1) + 1)
    q = torch.cat([torch.ones_like(quats[..., :1]), quats], dim=-1) / denom[..., None]
    update = quat_to_rot(q)
    return torch.matmul(rots, update), torch.einsum("bnij,bnj->bni", rots, shift) + trans


def _reason(s: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, rots: torch.Tensor, trans: torch.Tensor) -> str | None:
    if not s.is_cuda:
        return "CUDA tensors only"
    if torch.cuda.get_device_capability(s.device) not in ((8, 0), (8, 6), (9, 0), (10, 0), (12, 0)):
        return "CUDA kernel requires sm_80 / sm_86 / sm_90 / sm_100 / sm_120"
    if any(t.dtype != torch.float32 for t in (s, w, bias, rots, trans)):
        return "the kernel takes fp32 tensors"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (s, w, bias, rots, trans)):
        return "inference only (no backward)"
    if s.dim() != 3 or s.shape[-1] % 4 or s.shape[-1] > 512:
        return f"s {tuple(s.shape)}: [B, N, Cs] with Cs a multiple of 4, at most 512 expected"
    if w.shape != (6, s.shape[-1]) or bias.shape != (6,):
        return f"w {tuple(w.shape)} / bias {tuple(bias.shape)}: [6, Cs] / [6] expected"
    if rots.shape != (*s.shape[:2], 3, 3) or trans.shape != (*s.shape[:2], 3):
        return f"rots {tuple(rots.shape)} / trans {tuple(trans.shape)}: [B, N, 3, 3] / [B, N, 3] expected"
    return None


class BackboneFrameUpdate(BackendModule):
    """:func:`backbone_update` as a module (no parameters): ``forward(s, w, bias, rots, trans)`` -> ``(rots', trans')``."""

    # history: docs/version_history/modules.backbone_update.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1, "cuda:a5000_sm86": 1, "cuda:a6000_sm86": 1}

    def __init__(self, d_single: int = 384, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.d_single = d_single
        self.set_backend(backend)

    def _forward_pytorch(self, s, w, bias, rots, trans):
        return _reference(s, w, bias, rots, trans)

    def _supports_cuda(self, s, w, bias, rots, trans) -> str | None:
        return _reason(s, w, bias, rots, trans)

    def _forward_cuda(self, s, w, bias, rots, trans):
        from foldjet_engine.kernels.backbone_update import cuda as K

        out_rots, out_trans = K.forward(s.contiguous(), w.contiguous(), bias.contiguous(), rots.contiguous(), trans.contiguous())
        return out_rots, out_trans

    def extra_repr(self) -> str:
        return f"d_single={self.d_single}, {super().extra_repr()}"

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        mk = lambda *shape, scale=1.0: random_input(shape, dtype=torch.float32, device=device, generator=generator) * scale
        d = self.d_single
        q, _ = torch.linalg.qr(mk(samples, length, 3, 3))  # orthonormal frames
        return {"s": mk(samples, length, d), "w": mk(6, d, scale=d**-0.5), "bias": mk(6, scale=0.1), "rots": q.contiguous(), "trans": mk(samples, length, 3, scale=10.0)}


def backbone_update(s, w, bias, rots, trans, backend: str = "pytorch"):
    """``(R quat_to_rot(q), R shift + t)`` for ``(q, shift) = s W^T + b``; ``backend`` ``"pytorch"`` (the reference) or ``"cuda"``."""
    return BackboneFrameUpdate(s.shape[-1], backend=backend)(s, w, bias, rots, trans)


__all__ = ["BackboneFrameUpdate", "backbone_update"]
