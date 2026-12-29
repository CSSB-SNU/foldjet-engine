"""Weight gradients added straight into ``parameter.grad`` by the engine's backward passes.

An autograd Function that returns a parameter's gradient makes autograd add it to an existing ``.grad`` with one elementwise kernel
per parameter. A training loop that keeps its ``.grad`` tensors (zeroed in place, CUDA graphs) and runs ``loss.backward()`` can
instead let the engine's backward passes add into those tensors themselves, inside :func:`grads_in_place`: column sums and
row reductions accumulate in their kernels, the other gradients of one Function go in with one multi-tensor add (weight-gradient
GEMMs keep beta = 0: cuBLAS picks slower kernels for an fp32 C with beta = 1), and the Function returns None for
them. Outside the context (the default), or for a parameter without an fp32 ``.grad`` of its own shape, gradients are returned as
usual. Never use the context around ``torch.autograd.grad``: the gradients would land in ``.grad`` instead of being returned.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence

import torch

_ON = [False]
#: grads_in_place(zeroed=True): the .grad tensors were zero at entry; ids of the parameters written since
_ZEROED = [False]
_SEEN: list[set] = [set()]


@contextlib.contextmanager
def grads_in_place(on: bool = True, *, zeroed: bool = False) -> Iterator[None]:
    """Within, the engine backward passes add parameter gradients into existing ``.grad`` tensors (see the module docstring).

    ``zeroed``: every ``.grad`` is zero at entry and each parameter feeds one engine Function (not also upstream autograd); a
    weight-gradient GEMM then writes its parameter's first gradient straight into ``.grad`` (:func:`fresh`), no add at all.
    Never under a CUDA graph that is replayed onto gradients that are not zero (accumulation over several backward passes).
    """
    saved = _ON[0], _ZEROED[0], _SEEN[0]
    _ON[0], _ZEROED[0], _SEEN[0] = on, on and zeroed, set()
    try:
        yield
    finally:
        _ON[0], _ZEROED[0], _SEEN[0] = saved


def target(parameter: object) -> torch.Tensor | None:
    """The ``.grad`` a gradient of ``parameter`` may be added into in place, or None."""
    if not _ON[0] or not isinstance(parameter, torch.Tensor) or not parameter.requires_grad or not parameter.is_leaf:
        return None
    grad = parameter.grad
    if grad is None or grad.dtype != torch.float32 or grad.shape != parameter.shape or not grad.is_contiguous():
        return None
    _SEEN[0].add(id(parameter))
    return grad


def fresh(parameter: object) -> torch.Tensor | None:
    """Under ``grads_in_place(zeroed=True)``, the ``.grad`` that ``parameter``'s first gradient may simply be written into, else None."""
    if not _ZEROED[0] or id(parameter) in _SEEN[0]:
        return None
    return target(parameter)


def accumulate(parameters: Sequence[object], grads: Sequence[torch.Tensor | None]) -> list[torch.Tensor | None]:
    """Add each gradient into its parameter's ``.grad`` where it may be (one multi-tensor add), None in its place; the rest returned."""
    if not _ON[0]:
        return list(grads)
    out, dst, src = [], [], []
    for parameter, grad in zip(parameters, grads, strict=True):
        slot = target(parameter) if grad is not None else None
        if slot is None:
            out.append(grad)
            continue
        dst.append(slot)
        src.append(grad if grad.dtype == torch.float32 else grad.float())
        out.append(None)
    if dst:
        torch._foreach_add_(dst, src)  # noqa: SLF001
    return out


def grad_slots(parameters: Sequence[object], fp32_mask: int = -1) -> tuple[list[torch.Tensor], int, int]:
    """For a kernel that writes or adds its gradients into ``.grad`` itself: (the ``.grad`` tensors it may use, in order; a bitmask of
    the parameters they belong to; a bitmask of those it must add into, not write). Only parameters with a ``fp32_mask`` bit."""
    into, into_mask, add_mask = [], 0, 0
    for i, parameter in enumerate(parameters):
        if not fp32_mask & (1 << i):
            continue
        slot = fresh(parameter)
        add = slot is None
        if add:
            slot = target(parameter)
        if slot is None:
            continue
        into.append(slot)
        into_mask |= 1 << i
        add_mask |= int(add) << i
    return into, into_mask, add_mask
