"""Device facts the kernel launchers ask for.

``on_h100`` and ``no_triton`` are the H100 preconditions the routed entry points ask.

``num_sms(device)``: the streaming-multiprocessor count of a CUDA device (``device`` an index, a ``torch.device``, a string or ``None`` for the current
device). Persistent-grid kernels size their grid by it; the answer is fixed per device, so it is read once, and it is a ``device_constant`` to a
compiled graph (Dynamo cannot trace the device-index lookup inside it).
"""

from __future__ import annotations

import functools

import torch

from foldjet_engine.kernels._compile import device_constant


@functools.lru_cache(maxsize=32)
def _sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


@device_constant
def num_sms(device: torch.device | int | str | None = None) -> int:
    """SM count of ``device`` (``None``: the current device)."""
    # torch internal, on purpose
    return _sms(torch.cuda._get_device_index(device, optional=True))  # pyright: ignore[reportPrivateImportUsage]


#: CUDA device index -> compute capability (fixed per device: read once). ``torch.cuda.get_device_capability`` costs ~0.85 us a call
#: (device-index normalisation, lazy-init checks, the properties object); the per-call backend gates ask it several times a block call --
#: ~70 000 times a FoldJet AF3 forward of 200 steps (~60 ms on the RTX 5090, where a small target's forward is host-bound).
_CAPABILITY: dict[int, tuple[int, int]] = {}


def capability(device: torch.device | int | str | None = None) -> tuple[int, int]:
    """``torch.cuda.get_device_capability(device)``, cached per device index (the same value; ~0.1 us a hit). A ``torch.device`` with an
    explicit CUDA index (what ``tensor.device`` is), an int index or ``None`` (the current device) take the cache; anything else (a string,
    an index-less or non-CUDA device) and every call under ``torch.compile`` tracing go to torch itself, as before."""
    if torch.compiler.is_compiling():
        return torch.cuda.get_device_capability(device)
    kind = type(device)
    if kind is torch.device:
        index = device.index if device.type == "cuda" else None  # pyright: ignore[reportAttributeAccessIssue]  -- a torch.device here
    elif kind is int:
        index = device
    elif device is None:
        index = torch.cuda.current_device()
    else:
        index = None
    if index is None:
        return torch.cuda.get_device_capability(device)
    cap = _CAPABILITY.get(index)  # pyright: ignore[reportArgumentType]  -- an int here
    if cap is None:
        cap = _CAPABILITY[index] = torch.cuda.get_device_capability(index)  # pyright: ignore[reportArgumentType]
    return cap


@device_constant
def card_supported(device: torch.device | int | str | None = None) -> bool:
    """Whether the multi-arch extensions built with ``gencodes("80", "90", "100")`` (``esm_if1_step``, ``esm3_trunk``, ``apnovo_step``) carry a
    kernel image for ``device``: SASS for sm80 (any 8.x), sm90 and sm100, no PTX (a first-call JIT is not shipped), so an sm120 card (RTX 5090)
    is refused and its callers take the reference path."""
    if not torch.cuda.is_available():
        return False
    major, minor = capability(device)
    return major == 8 or (major, minor) in ((9, 0), (10, 0))


def card_reason(device: torch.device | int | str | None = None) -> str | None:
    """The ``_supports_cuda`` reason of a card :func:`card_supported` refuses (one text for every module that launches those extensions), else ``None``."""
    if card_supported(device):
        return None
    return f"no kernel image for compute capability {capability(device)} (built: sm80 / sm90 / sm100)"


def on_h100(*tensors: torch.Tensor) -> bool:
    """Real CUDA tensors on an sm_90 device, outside ``torch.compile`` tracing and fake-tensor mode (the raw extension calls of the H100 CUDA wrappers
    are not traceable): the precondition of every one of them."""
    t = tensors[0]
    if t.device.type != "cuda" or torch.compiler.is_compiling():
        return False
    from torch._subclasses.fake_tensor import FakeTensor

    if any(isinstance(x, FakeTensor) for x in tensors):
        return False
    index = t.device.index if t.device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(index) == (9, 0)


def no_triton(x: torch.Tensor) -> bool:
    """H100 / B200 (and no A/B switch): a routed entry point must not launch a Triton kernel on this tensor
    (the cards that run hand-written CUDA, no portable fallback)."""
    return x.is_cuda and torch.cuda.get_device_capability(x.device.index)[0] in (9, 10)


#: The Ampere consumer / workstation cards (RTX A5000, A6000: compute capability 8.6). ``sm_80`` cubins run on them, but a block may use at most
#: ``shared_memory_per_block_optin`` (99 KiB = 101 376 B) of shared memory, against 163 KiB on the A100.
SM86 = (8, 6)


@functools.lru_cache(maxsize=32)
def _smem_optin(index: int) -> int:
    return torch.cuda.get_device_properties(index).shared_memory_per_block_optin


@device_constant
def smem_optin(device: torch.device | int | str | None = None) -> int:
    """The largest dynamic shared memory one block may request on ``device`` (bytes; ``None``: the current device)."""
    return _smem_optin(torch.cuda._get_device_index(device, optional=True))  # pyright: ignore[reportPrivateImportUsage]


def sm80_path_ok(device: torch.device | int | str | None = None, smem_needed: int = 0) -> bool:
    """Whether the ``sm_80`` CUDA build of a kernel can run on ``device`` with ``smem_needed`` bytes of dynamic shared memory per block:
    the A100 (8.0; its 163 KiB is taken as enough for every sm_80 kernel), or an sm86 card (RTX A5000 / A6000, 8.6) whose opt-in limit
    covers ``smem_needed``. Another card is False (a gate that also serves the RTX 5090 / B200 builds adds its own capabilities).

    Asked at gate time with the kernel's real need, never from inside a launch: a kernel that asks for more than the card allows raises
    ``invalid argument`` at the first launch and takes the whole forward down, where a False here lets the ladder fall to Triton."""
    cap = capability(device)
    if cap == (8, 0):
        return True
    return cap == SM86 and smem_needed <= smem_optin(device)
