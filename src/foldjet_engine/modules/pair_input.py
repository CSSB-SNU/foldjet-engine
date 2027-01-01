"""The pair input of a template-conditioned pair stream, padded for the batched TriMul (Genie 3's denoiser: relative position / template term + the broadcast sum of the single stream's projections).

Per pair ``(i, j)`` of ``[B, N, N]`` with the 0 / 1 pair mask ``m``::

    template = table[bin_ij] + m * (quat_ij @ W4)                # the binned distance's row and the pair quaternion's four columns of the projection
    z_ij     = m * (((zi_i + zj_j) + base_ij) + m * template)    # fp32 [B, N, N, c]
    out      = zero-pad z by ``front`` leading and ``back`` trailing tokens on both token axes  ->  [B, M, M, c], M = N + front + back

The pad is the global tokens in front and the masked tail the engine's batched TriMul needs (``L % 16 == 0``); the reference statements are about a dozen passes over
``[B, N, N, c]`` (the table gather, the quaternion Linear, two mask multiplies, the sum, two adds, the pair mask, the pad), the CUDA kernel is one read of ``base`` (skipped
where ``m == 0``) and one write of ``out``. ``bins`` ([B, N, N] int64) and ``quat`` ([B, N, N, 4]) are computed by the caller (they are small); ``table`` [n_bins, c] and
``w4`` [4, c] are the projection's columns, transposed. Inference path (no backward).
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F

from foldjet_engine.modules.primitives import BackendModule, random_input


def _reference(zi, zj, base, mask, bins, quat, table, w4, front: int, back: int):
    m = mask[..., None]
    template = F.embedding(bins, table) + (quat @ w4) * m
    z = (zi[:, :, None, :] + zj[:, None, :, :]) + base
    z = (z + template * m) * m
    return F.pad(z, (0, 0, front, back, front, back))


def _reason(zi, zj, base, mask, bins, quat, table, w4) -> str | None:
    if not base.is_cuda:
        return "CUDA tensors only"
    if torch.cuda.get_device_capability(base.device) not in ((8, 0), (8, 6), (9, 0), (10, 0), (12, 0)):
        return "CUDA kernel requires sm_80 / sm_86 / sm_90 / sm_100 / sm_120"
    if any(t.dtype != torch.float32 for t in (zi, zj, base, mask, quat, table, w4)) or bins.dtype != torch.int64:
        return "the kernel takes fp32 tensors and int64 bins"
    if base.dim() != 4 or base.shape[1] != base.shape[2] or base.shape[-1] % 8:
        return f"base {tuple(base.shape)}: [B, N, N, c] with c a multiple of 8 expected"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (zi, zj, base, quat, table, w4)):
        return "inference path: no backward"
    return None


class TemplatePairInput(BackendModule):
    """:func:`template_pair_input` as a module (no parameters): ``forward(zi, zj, base, mask, bins, quat, table, w4, front, back)`` -> the padded pair input."""

    # history: docs/version_history/modules.pair_input.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1, "cuda:a5000_sm86": 1, "cuda:a6000_sm86": 1}

    def __init__(self, d: int = 128, *, n_bins: int = 65, n_global: int = 10, backend: str = "pytorch") -> None:
        super().__init__()
        self.d, self.n_bins, self.n_global = d, n_bins, n_global
        self.set_backend(backend)

    def _forward_pytorch(self, zi, zj, base, mask, bins, quat, table, w4, front: int = 0, back: int = 0):
        return _reference(zi, zj, base, mask, bins, quat, table, w4, front, back)

    def _supports_cuda(self, zi, zj, base, mask, bins, quat, table, w4, front: int = 0, back: int = 0) -> str | None:
        return _reason(zi, zj, base, mask, bins, quat, table, w4)

    def _forward_cuda(self, zi, zj, base, mask, bins, quat, table, w4, front: int = 0, back: int = 0):
        from foldjet_engine.kernels.pair_input import cuda as K

        c = lambda t: t.contiguous()
        return K.forward(c(zi), c(zj), c(base), c(mask), c(bins), c(quat), c(table), c(w4), front, back)

    def extra_repr(self) -> str:
        return f"d={self.d}, n_bins={self.n_bins}, n_global={self.n_global}, {super().extra_repr()}"

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        rnd = lambda *shape: random_input(shape, dtype=torch.float32, device=device, generator=generator)
        token = torch.rand(samples, length, device=device, generator=generator) < 0.8
        mask = (token[:, :, None] & token[:, None, :]).float()
        bins = torch.randint(0, self.n_bins, (samples, length, length), device=device, generator=generator)
        quat = rnd(samples, length, length, 4)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        return {
            "zi": rnd(samples, length, self.d), "zj": rnd(samples, length, self.d), "base": rnd(samples, length, length, self.d), "mask": mask, "bins": bins,
            "quat": quat, "table": rnd(self.n_bins, self.d), "w4": rnd(4, self.d), "front": self.n_global, "back": -(self.n_global + length) % 16,
        }  # fmt: skip


def template_pair_input(zi, zj, base, mask, bins, quat, table, w4, front: int, back: int, backend: str = "pytorch"):
    """The padded pair input (see the module docstring); ``backend`` ``"pytorch"`` (the reference) or ``"cuda"``."""
    return TemplatePairInput(base.shape[-1], n_bins=table.shape[0], n_global=front, backend=backend)(zi, zj, base, mask, bins, quat, table, w4, front, back)


__all__ = ["TemplatePairInput", "template_pair_input"]
