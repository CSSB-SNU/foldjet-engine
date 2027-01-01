"""The add of an fp32 residual stream, fused with the cast to the kernels' dtype (the AlphaFold 2 design step's ``residual="fp32"`` chain).

A pair block that keeps its residual stream in fp32 and runs its operations in bf16 does, between two operations, three or four passes over
the ``[B, L, L, c]`` tensor: the update's cast to fp32, the pair mask on the transition's update, the add into the stream, and the stream's
cast to bf16 for the next operation. :func:`stream_add_cast` is those in ONE pass::

    new  = chain + keep * update          # chain fp32 (the stream), update bf16 (an update-only module's return), keep an optional row mask
    cast = bf16(new)                      # the next operation's input

The sum is in fp32 and ``cast`` is the one rounding of ``new``; ``update`` is the bf16 value the update-only operation returns (rounded once
from its fp32 accumulator), so the stream sees exactly what ``chain + update.float()`` gives. Backward: ``G = g_new + g_cast`` is the
chain's gradient (fp32), ``bf16(keep * G)`` the update's.

``keep`` is a per-row (every channel of one ``[b, i, j]`` position) boolean ``[..., 1]`` or ``[...]`` mask, ``None`` for no mask. Returns
``(new, cast)``; ``want_cast=False`` skips the cast (the block's last operation) and returns ``cast = None``.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from foldjet_engine.modules.primitives import BackendModule, random_input


def _keep_rows(keep: torch.Tensor | None, chain: torch.Tensor) -> torch.Tensor:
    """``keep`` as uint8 ``[rows]`` (empty when no mask)."""
    if keep is None:
        return chain.new_empty(0, dtype=torch.uint8)
    rows = chain.numel() // chain.shape[-1]
    if keep.numel() != rows:
        raise ValueError(f"keep must have one entry per row ({rows}), got {tuple(keep.shape)}")
    return keep.reshape(-1).to(torch.uint8).contiguous()


def _reference(chain: torch.Tensor, update: torch.Tensor, keep: torch.Tensor | None, want_cast: bool):
    step = update.float()
    if keep is not None:
        step = torch.where(keep.reshape(*chain.shape[:-1], 1).bool(), step, torch.zeros_like(step))
    new = chain + step
    return new, (new.to(update.dtype) if want_cast else None)


class _StreamAddFn(torch.autograd.Function):
    """One class for the CUDA and Triton kernels (``impl`` the module of ``forward`` / ``backward``)."""

    @staticmethod
    def forward(ctx, chain, update, keep, want_cast, impl):
        ctx.impl, ctx.want_cast = impl, want_cast
        rows = _keep_rows(keep, chain)
        ctx.save_for_backward(rows)
        new, cast = impl.forward(chain.contiguous(), update.contiguous(), rows, want_cast)
        return new, (cast if want_cast else None)

    @staticmethod
    def backward(ctx, g_new, g_cast):
        (rows,) = ctx.saved_tensors
        if g_new is None:
            g_new = torch.zeros(g_cast.shape, dtype=torch.float32, device=g_cast.device)
        has = g_cast is not None
        gc = g_cast.contiguous() if has else g_new.new_empty(0, dtype=torch.bfloat16)
        g_chain, g_upd = ctx.impl.backward(g_new.contiguous(), gc, rows)
        return g_chain, g_upd, None, None, None


def _reason(chain: torch.Tensor, update: torch.Tensor, keep) -> str | None:
    if not chain.is_cuda:
        return "CUDA tensors only"
    if chain.dtype != torch.float32 or update.dtype != torch.bfloat16:
        return f"chain {chain.dtype} / update {update.dtype}: the kernels take an fp32 stream and a bf16 update"
    if chain.shape != update.shape:
        return f"chain {tuple(chain.shape)} and update {tuple(update.shape)} differ"
    if chain.shape[-1] % 8:
        return f"channels {chain.shape[-1]}: a multiple of 8"
    return None


class StreamAddCast(BackendModule):
    """:func:`stream_add_cast` as a module (no parameters): ``forward(chain, update, keep=None, want_cast=True)`` -> ``(new, cast)``."""

    # history: docs/version_history/modules.stream.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda", "triton")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1, "cuda:a5000_sm86": 1, "cuda:a6000_sm86": 1}

    def __init__(self, d: int = 128, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.d = d
        self.set_backend(backend)

    def _forward_pytorch(self, chain, update, keep=None, want_cast: bool = True):
        return _reference(chain, update, keep, want_cast)

    def _supports_cuda(self, chain, update, keep=None, want_cast: bool = True) -> str | None:
        return _reason(chain, update, keep)

    def _forward_cuda(self, chain, update, keep=None, want_cast: bool = True):
        from foldjet_engine.kernels.stream_add import cuda as K

        return _StreamAddFn.apply(chain, update, keep, want_cast, K)

    def _supports_triton(self, chain, update, keep=None, want_cast: bool = True) -> str | None:
        return _reason(chain, update, keep)

    def _forward_triton(self, chain, update, keep=None, want_cast: bool = True):
        from foldjet_engine.kernels.stream_add.triton import main as K

        return _StreamAddFn.apply(chain, update, keep, want_cast, K)

    def extra_repr(self) -> str:
        return f"d={self.d}, {super().extra_repr()}"

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        shape = (samples, length, length, self.d)
        chain = random_input(shape, dtype=torch.float32, device=device, generator=generator)
        upd = (0.05 * random_input(shape, dtype=torch.float32, device=device, generator=generator)).to(torch.bfloat16)
        return {"chain": chain, "update": upd}


def stream_add_cast(chain, update, keep=None, want_cast: bool = True, backend: str = "pytorch"):
    """``(chain + keep * update, bf16 of it)``; ``backend`` ``"pytorch"`` (the reference), ``"cuda"`` or ``"triton"``."""
    return StreamAddCast(chain.shape[-1], backend=backend)(chain, update, keep, want_cast)


__all__ = ["StreamAddCast", "stream_add_cast"]
