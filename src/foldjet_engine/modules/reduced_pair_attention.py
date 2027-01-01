"""The attention of Genie 3's reduced invariant point attention: scalar attention with a pair bias and a pair read-out, in ONE pass over the pair stream.

The latent block's ``ReducedInvariantPointAttention`` (no points) takes, for the single stream's projections ``q`` ``[B, N, H, C]`` and ``kv`` ``[B, N, 2 H C]`` (the k block ``[H, C]`` then the v block) and the pair stream
``z`` ``[B, N, N, Cz]`` (fp32), the statements::

    bias = z @ w.T + b                                                        # [B, H, N, N]   (the pair stream read once)
    a    = softmax_j(q_i k_j / sqrt(2 C) + bias / sqrt(2) + INF * (m_i m_j - 1))
    out  = cat([sum_j a_ij v_j, sum_j a_ij z_ij], -1)                         # [B, N, H * (C + Cz)]   (the pair stream read again)

and the output Linear takes ``out``. :func:`reduced_pair_attention` is those, with the logits kept in shared memory: one read of ``z`` for the bias and one (cached) for the
read-out, no ``[B, H, N, N]`` tensors. Inference only (no backward). The arithmetic is fp32 throughout; the sums differ from the reference's only in the order.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch

from foldjet_engine.modules.primitives import BackendModule, random_input

INF = 1e5  # the release's additive attention mask


def _reference(q: torch.Tensor, kv: torch.Tensor, z: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    b, n, h, c = q.shape
    k, v = (t.reshape(b, n, h, c) for t in torch.split(kv, h * c, dim=-1))  # kv = [k (H, C) | v (H, C)]
    pair_bias = torch.nn.functional.linear(z, w, bias).permute(0, 3, 1, 2)  # [B, H, N, N]
    a = torch.einsum("bihc,bjhc->bhij", q, k) * math.sqrt(1.0 / (2 * c)) + math.sqrt(1.0 / 2) * pair_bias
    m = mask.to(a.dtype)
    a = torch.softmax(a + INF * (m[:, None, :, None] * m[:, None, None, :] - 1), dim=-1)
    o = torch.einsum("bhij,bjhc->bihc", a, v).reshape(b, n, -1)
    o_pair = torch.matmul(a.permute(0, 2, 1, 3), z).reshape(b, n, -1)
    return torch.cat([o, o_pair], dim=-1)


def _rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` as the kernel reads it: a slice of a wider ``[B, N, ...]`` tensor with dense tokens is passed as is (its token stride), anything else contiguous."""
    dense = t.stride(-1) == 1 and (t.dim() == 3 or t.stride(2) == t.shape[3]) and t.stride(1) % 4 == 0 and t.stride(0) == t.stride(1) * t.shape[1]
    return t if dense else t.contiguous()


def _reason(q: torch.Tensor, kv: torch.Tensor, z: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor) -> str | None:
    if not z.is_cuda:
        return "CUDA tensors only"
    if any(t.dtype != torch.float32 for t in (q, kv, z, w, bias, mask)):
        return "the kernel takes fp32 tensors"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, kv, z, w, bias)):
        return "inference only (no backward)"
    if z.dim() != 4 or z.shape[1] != z.shape[2] or z.shape[3] != 128:
        return f"z {tuple(z.shape)}: [B, N, N, 128] expected"
    if q.shape[2:] != (12, 16) or kv.shape[2:] != (384,):
        return f"q {tuple(q.shape)} / kv {tuple(kv.shape)}: 12 heads of 16 channels, kv [B, N, 384] expected"
    max_smem = min(200 * 1024, torch.cuda.get_device_properties(z.device).shared_memory_per_block_optin)
    if (12 * 16 + ((12 * (z.shape[1] | 1) + 3) & ~3) + 6144) * 4 > max_smem:  # the kernel's smem_bytes(1, N)
        return f"N = {z.shape[1]}: the logits of one query row must fit {max_smem // 1024} KiB of shared memory"
    return None


class ReducedPairAttention(BackendModule):
    """:func:`reduced_pair_attention` as a module (no parameters): ``forward(q, kv, z, w, bias, mask)`` -> ``[B, N, H * (C + Cz)]``."""

    # history: docs/version_history/modules.reduced_pair_attention.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1, "cuda:a5000_sm86": 1, "cuda:a6000_sm86": 1}

    def __init__(self, n_head: int = 12, c_hidden: int = 16, c_pair: int = 128, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.n_head, self.c_hidden, self.c_pair = n_head, c_hidden, c_pair
        self.set_backend(backend)

    def _forward_pytorch(self, q, kv, z, w, bias, mask):
        return _reference(q, kv, z, w, bias, mask)

    def _supports_cuda(self, q, kv, z, w, bias, mask) -> str | None:
        return _reason(q, kv, z, w, bias, mask)

    def _forward_cuda(self, q, kv, z, w, bias, mask):
        from foldjet_engine.kernels.reduced_pair_attention import cuda as K

        c = self.c_hidden
        return K.forward(_rows(q), _rows(kv), z.contiguous(), w.contiguous(), bias.contiguous(), mask.contiguous(), math.sqrt(1.0 / (2 * c)), math.sqrt(1.0 / 2), INF)

    def extra_repr(self) -> str:
        return f"n_head={self.n_head}, c_hidden={self.c_hidden}, c_pair={self.c_pair}, {super().extra_repr()}"

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        h, c, cz = self.n_head, self.c_hidden, self.c_pair
        mk = lambda *shape, scale=1.0: random_input(shape, dtype=torch.float32, device=device, generator=generator) * scale
        mask = torch.ones(samples, length, device=device)
        mask[:, -max(1, length // 8) :] = 0.0  # a masked tail, as the batch's padding
        return {"q": mk(samples, length, h, c), "kv": mk(samples, length, 2 * h * c), "z": mk(samples, length, length, cz), "w": mk(h, cz, scale=cz**-0.5), "bias": mk(h, scale=0.1), "mask": mask}


def reduced_pair_attention(q, kv, z, w, bias, mask, backend: str = "pytorch"):
    """The reduced IPA's attention and read-outs ``[B, N, H * (C + Cz)]``; ``backend`` ``"pytorch"`` (the reference) or ``"cuda"``."""
    return ReducedPairAttention(q.shape[2], q.shape[3], z.shape[-1], backend=backend)(q, kv, z, w, bias, mask)


__all__ = ["ReducedPairAttention", "reduced_pair_attention"]
