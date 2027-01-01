"""The pair prologue of an fp32 residual stream, fused with the cast to the kernels' dtype (Genie 3's latent block: ``linear_p(linear_pi(s)_i + linear_pj(s)_j)``).

A pair block that adds the two per-token projections of its single stream to every ``[i, j]`` of a pair stream that is kept in fp32 and then runs its first
operation in bf16 does three passes over the ``[B, N, N, c]`` tensor: the broadcast sum ``left_i + right_j`` (a temporary), the add into the stream and the
cast to bf16. :func:`pair_prologue_cast` is those in ONE pass::

    new  = chain + (left[:, :, None, :] + right[:, None, :, :])    # chain fp32 [B, N, N, c], left / right fp32 [B, N, c]
    cast = bf16(new)                                               # the first operation's input

The sums are in fp32 in the order written (the projections first, then the stream), and ``cast`` is the one rounding of ``new``, so both outputs are
bit-identical to the unfused statements. Backward: ``G = g_new + g_cast`` is the chain's gradient, ``G.sum(2)`` the ``left``'s, ``G.sum(1)`` the ``right``'s.
Returns ``(new, cast)``; ``want_cast=False`` skips the cast and returns ``cast = None``.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from foldjet_engine.modules.primitives import BackendModule, random_input


def _reference(chain: torch.Tensor, left: torch.Tensor, right: torch.Tensor, want_cast: bool):
    new = chain + (left[:, :, None, :] + right[:, None, :, :])
    return new, (new.to(torch.bfloat16) if want_cast else None)


class _PairPrologueFn(torch.autograd.Function):
    """The CUDA kernel with the autograd of the statements it replaces (``impl`` the module of ``forward``)."""

    @staticmethod
    def forward(ctx, chain, left, right, want_cast, impl):
        ctx.want_cast = want_cast
        new, cast = impl.forward(chain.contiguous(), left.contiguous(), right.contiguous(), want_cast)
        return new, (cast if want_cast else None)

    @staticmethod
    def backward(ctx, g_new, g_cast):
        if g_new is None:
            g_new = torch.zeros(g_cast.shape, dtype=torch.float32, device=g_cast.device)
        total = g_new + g_cast.float() if g_cast is not None else g_new
        return total, total.sum(2), total.sum(1), None, None


def _reason(chain: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> str | None:
    if not chain.is_cuda:
        return "CUDA tensors only"
    if torch.cuda.get_device_capability(chain.device) not in ((8, 0), (8, 6), (9, 0), (10, 0), (12, 0)):
        return "CUDA kernel requires sm_80 / sm_86 / sm_90 / sm_100 / sm_120"
    if chain.dtype != torch.float32 or left.dtype != torch.float32 or right.dtype != torch.float32:
        return f"chain {chain.dtype} / left {left.dtype} / right {right.dtype}: the kernel takes fp32 tensors"
    if chain.dim() != 4 or chain.shape[1] != chain.shape[2]:
        return f"chain {tuple(chain.shape)}: [B, N, N, c] expected"
    if left.shape != chain.shape[:2] + chain.shape[3:] or right.shape != left.shape:
        return f"left {tuple(left.shape)} / right {tuple(right.shape)}: [B, N, c] expected for chain {tuple(chain.shape)}"
    if chain.shape[-1] % 8:
        return f"channels {chain.shape[-1]}: a multiple of 8"
    return None


class PairPrologueCast(BackendModule):
    """:func:`pair_prologue_cast` as a module (no parameters): ``forward(chain, left, right, want_cast=True)`` -> ``(new, cast)``."""

    # history: docs/version_history/modules.pair_prologue.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1, "cuda:a5000_sm86": 1, "cuda:a6000_sm86": 1}

    def __init__(self, d: int = 128, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.d = d
        self.set_backend(backend)

    def _forward_pytorch(self, chain, left, right, want_cast: bool = True):
        return _reference(chain, left, right, want_cast)

    def _supports_cuda(self, chain, left, right, want_cast: bool = True) -> str | None:
        return _reason(chain, left, right)

    def _forward_cuda(self, chain, left, right, want_cast: bool = True):
        from foldjet_engine.kernels.pair_prologue import cuda as K

        return _PairPrologueFn.apply(chain, left, right, want_cast, K)

    def extra_repr(self) -> str:
        return f"d={self.d}, {super().extra_repr()}"

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        chain = random_input((samples, length, length, self.d), dtype=torch.float32, device=device, generator=generator)
        left = random_input((samples, length, self.d), dtype=torch.float32, device=device, generator=generator)
        right = random_input((samples, length, self.d), dtype=torch.float32, device=device, generator=generator)
        return {"chain": chain, "left": left, "right": right}


def pair_prologue_cast(chain, left, right, want_cast: bool = True, backend: str = "pytorch"):
    """``(chain + (left_i + right_j), bf16 of it)``; ``backend`` ``"pytorch"`` (the reference) or ``"cuda"``."""
    return PairPrologueCast(chain.shape[-1], backend=backend)(chain, left, right, want_cast)


__all__ = ["PairPrologueCast", "pair_prologue_cast"]
