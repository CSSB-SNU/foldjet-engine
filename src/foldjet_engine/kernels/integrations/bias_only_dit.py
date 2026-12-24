"""Fused bias-only token DiT inference on B200 (sm_100), wired to ``BiasOnlyDiTBlock``'s parameter contract.

CUDA and cuBLAS only (``kernels/bias_only_dit/cuda``: the runner, the ``pv_gate_inf`` core, the row kernels; the token DiT's
CUDA rows and SwiGLU GEMM). Inference only: the weights are packed once and the pack reused while every weight's
(pointer, version) is unchanged, CUDA-graph replays included; the attention weights P = softmax(pair bias) are made once per
pair and mask (keyed on the tensors' pointer and version) -- they depend on nothing else.

fp32 (single, cond and pair fp32, the block's weights fp32, no CUDA autocast) runs the same schedule in fp32 on TF32 tensor
cores (``kernels/bias_only_dit/cuda/tf32.py``: the ``pv_gate_tf32`` core, the fp32 rows and pair bias, cuBLAS forced to TF32);
the fp32 kernels build on first use and a failed build warns once and keeps the module path. The fp32 step runs as three kernels
per block -- ``bo_front_tf32`` (LN + AdaLN + v|g GEMM), ``pv_gate_tf32``, ``bo_tail_tf32`` (everything after the core) -- behind
conditioning tables hoisted once per conditioning tensor (``runner._tables3``; ``kernels._capture.lookup_inputs`` rules) on B200; H100,
and a layout or build ``tf32.inf3_ready`` refuses, run the 12-launch cuBLAS + rows step (there is no switch). bf16 likewise runs three kernels per block on B200
(``kernels/bias_only_dit/cuda/inf3_bf16.py``: ``bo_front_bf16``, ``pv_gate_inf`` with PDL, ``bo_tail_bf16`` or the pair tail
``bo_tail2_bf16``) behind bf16 tables (``runner._tables3b``); H100, and a failed build (warned once), run the
12-launch bf16 step.

``serves()`` is the whole gate: no autograd, the engine's kernels (the block's ``cuda`` backend, through its kernel view), B200 or
H100, bf16 or fp32, the
token widths (768; the attention as 16 heads x 48, 24 x 32, 12 x 64 or 16 x 64 / cond 384, or 768 on H100 / pair 128, or 256 on H100 /
transition n = 2), B == 1 (B > 1 folds on H100: ``serves_folds``, one B == 1 call per fold), L a multiple of 128 (up to 768; 8192 on H100: ``core_supported``, past 3072 within the device memory: ``long_refusal``), a key mask [1, L] or
none, LayerNorm eps 1e-5. The conditioning may be one per sample or one shared by the samples (sample axis 1 or stride 0).
Anything else is refused: the block's ``cuda`` backend raises ``BackendUnsupported`` (``_supports_cuda``), never another path.

A block given its pair bias precomputed (``bias`` [1, H, L, L] in the step's dtype, from ``pair_bias_all``) runs the same step on
P = softmax(bias) made per call (the softmax rows, the key mask folded in) instead of the per-pair cache: the caller owns the bias.
A sampler is better served by the pair itself (the cache makes P once per pair for every solver step), which is why MiniWorld's
``hoist_pair_bias`` hoists only under autograd.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._key_len import kernel_mask

D, DC, DP = 768, 384, 128
#: the conditioning widths on H100 (the conditioning LayerNorm rows are built for both; the table GEMMs take any width): 384, and 768
DCS_H100 = (384, 768)
#: the pair widths of the pair-bias hoist (``FusedBiasOnlyDiT.hoist``: the LayerNorm rows template, the fp32 one-pass ``pair_bias``
#: template): 128,
#: and 256 on H100
DPS = (128, 256)
LAYOUTS = (
    (16, 48),
    (24, 32),
    (12, 64),
    (16, 64),
)  # (n_head, head width) served (768 or 1024 attention channels)

WEIGHTS = (
    "attention.to_value.weight",
    "attention.to_gate.weight",
    "attention.to_out.weight",
    "attention.ada_ln_in.ln_cond.weight",
    "attention.ada_ln_in.to_scale.weight",
    "attention.ada_ln_in.to_scale.bias",
    "attention.ada_ln_in.to_bias.weight",
    "attention.to_scale.weight",
    "attention.to_scale.bias",
    "attention.ln_pair.weight",
    "attention.to_bias.weight",
    "transition.ada_ln_in.ln_cond.weight",
    "transition.ada_ln_in.to_scale.weight",
    "transition.ada_ln_in.to_scale.bias",
    "transition.ada_ln_in.to_bias.weight",
    "transition.to_scale.weight",
    "transition.to_scale.bias",
    "transition.expand_a.weight",
    "transition.expand_b.weight",
    "transition.squeeze.weight",
)
#: Packed runners keyed by the weights' (pointer, version): see ``_infer``.
_RUNNERS: dict = _capture.weight_cache("bias_only_dit.runners")
#: P cache entries kept per runner (one per pair): a call of B > 1 folds keeps every fold's P while it is up to this many folds
_P_SLOTS = 8


def serves(module, single, cond, pair, mask=None, bias=None) -> bool:

    if torch.is_grad_enabled():
        return False
    if module.implementation != "miniworld":
        return False
    dt = single.dtype
    src = pair if bias is None else bias  # the pair, or the block's hoisted bias [1, H, L, L]
    # a hoisted bias is fp32 whatever the activations (the logits are exact fp32: pair_bias_all)
    if src is None or not (
        single.is_cuda
        and dt in (torch.bfloat16, torch.float32)
        and cond.dtype is dt
        and (src.dtype is dt or (bias is not None and src.dtype is torch.float32))
    ):
        return False
    if dt is torch.float32 and (module.attention.to_value.weight.dtype is not torch.float32 or torch.is_autocast_enabled("cuda")):
        return False  # fp32 = an fp32 block; under autocast the call is refused (the kernels do not apply its casts)
    if single.ndim != 4 or single.shape[1] != 1 or single.shape[-1] != D or single.shape[2] % (64 if torch.cuda.get_device_capability(single.device) == (9, 0) else 128):
        return False
    A, _, L, _ = single.shape
    if (
        cond.ndim != 4
        or tuple(cond.shape[1:3]) != (1, L)
        or cond.shape[3] != module.attention.ada_ln_in.ln_cond.weight.numel()
        or not (cond.shape[3] == DC or (cond.shape[3] in DCS_H100 and torch.cuda.get_device_capability(single.device) in ((9, 0), (10, 0))))
        or cond.shape[0] not in (1, A)
    ):
        return False
    dp = module.attention.ln_pair.weight.shape[0]
    if dp not in DPS or (dp != DP and torch.cuda.get_device_capability(single.device) not in ((9, 0), (10, 0))):
        return False
    if bias is None and tuple(pair.shape) != (1, L, L, dp):
        return False
    if bias is not None and (tuple(bias.shape) != (1, module.attention.n_head, L, L) or bias.device != single.device):
        return False
    if mask is not None and not (mask.ndim == 2 and tuple(mask.shape) == (1, L)):
        return False
    at = module.attention
    da = at.to_value.weight.shape[0]
    if (
        at.n_head,
        da // at.n_head,
    ) not in LAYOUTS or module.transition.expand_a.weight.shape[0] != 2 * D:
        return False
    norms = (
        at.ada_ln_in.ln_in,
        at.ada_ln_in.ln_cond,
        at.ln_pair,
        module.transition.ada_ln_in.ln_in,
        module.transition.ada_ln_in.ln_cond,
    )
    if any(norm.eps != 1e-5 for norm in norms):
        return False
    from foldjet_engine.kernels.bias_only_dit.cuda import core_supported

    idx = single.device.index if single.device.index is not None else torch.cuda.current_device()
    return core_supported(single.dtype, L, da, at.n_head, idx) and long_refusal(module, single, bias) is None


def _folds(single, cond, pair, mask, bias) -> int | None:
    """B of a B > 1 fold call whose per-fold inputs line up (``cond`` [A | 1, B | 1, L, dc], ``pair`` [B | 1, L, L, dp], ``bias``
    [B | 1, H, L, L], ``mask`` [B | 1, L]), else None. Metadata only."""
    if single.ndim != 4 or single.shape[1] <= 1:
        return None
    B = single.shape[1]
    if cond.ndim != 4 or cond.shape[1] not in (1, B):
        return None
    for t in (pair, bias, mask):
        if t is not None and (t.ndim < 2 or t.shape[0] not in (1, B)):
            return None
    return B


def fold(b: int, single, cond, pair, mask, bias):
    """Fold ``b`` of a B > 1 call as a B == 1 call (views; an input of fold axis 1 is shared by every fold)."""

    def pick(t, dim):
        return t if t is None or t.shape[dim] == 1 else t.narrow(dim, b, 1)

    return pick(single, 1), pick(cond, 1), pick(pair, 0), pick(mask, 0), pick(bias, 0)


def serves_folds(module, single, cond, pair, mask=None, bias=None) -> bool:
    """A B > 1 fold call (H100): every fold a call ``serves`` takes, run one fold at a time by ``update`` -- each fold's output is
    its B == 1 call's. The folds have the same shapes, so fold 0 answers for all."""
    if _folds(single, cond, pair, mask, bias) is None or torch.cuda.get_device_capability(single.device) != (9, 0):
        return False
    return serves(module, *fold(0, single, cond, pair, mask, bias))


def long_refusal(module, single, bias=None) -> str | None:
    """Why an inference call past the register softmax's 3072 keys cannot run (None: it can, or L is not past): the call's footprint (P, the fp32
    logits, the step's buffers and the pair) against the device's memory -- a refusal, never an out-of-memory. H100 only."""
    L = single.shape[2]
    if torch.cuda.get_device_capability(single.device) != (9, 0):
        return None
    from foldjet_engine.kernels.bias_only_dit.cuda import long_refusal as long_why

    at = module.attention
    idx = single.device.index if single.device.index is not None else torch.cuda.current_device()
    dp = at.ln_pair.weight.shape[0]
    return long_why(single.dtype, L, single.shape[0], single.shape[-1], at.n_head, dp, idx, bias is not None)


def _check_long_free(single, pair, runner) -> None:
    """A new P past the register softmax's 3072 keys: the hoist and the step against the device's free memory now (``serves`` bounded the total);
    raises ``BackendUnsupported`` with the reason where the free memory is short -- never an out-of-memory in the hoist."""
    if single.shape[2] <= 3072 or torch.cuda.get_device_capability(single.device) != (9, 0):
        return
    from foldjet_engine.kernels.bias_only_dit.cuda import hoist_free_refusal
    from foldjet_engine.modules.primitives import BackendUnsupported

    why = hoist_free_refusal(single.dtype, single.shape[2], single.shape[0], runner.d, runner.h, single.device)
    if why is not None:
        raise BackendUnsupported(f"bias-only token DiT, H100 inference: {why}")


def _fake(single, cond, pair, mask, weights, logits_bf16=False):
    return torch.empty_like(single)


def _runner(single, weights):
    """The block's packed runner, reused while every weight's (pointer, version) is unchanged (see ``_infer``)."""
    from foldjet_engine.kernels.bias_only_dit.cuda.runner import FusedBiasOnlyDiT

    def build():
        block = SimpleNamespace()
        for path, weight in zip(WEIGHTS, weights, strict=True):
            node = block
            names = path.split(".")
            for name in names[:-1]:
                if not hasattr(node, name):
                    setattr(node, name, SimpleNamespace())
                node = getattr(node, name)
            setattr(node, names[-1], weight)
        block.attention.n_head = block.attention.to_bias.weight.shape[0]
        return FusedBiasOnlyDiT([block], dtype=single.dtype, rows=single.shape[0] * single.shape[2])

    # The weights do not change between the calls of a sampling run; packing is tens of small kernels. Reuse the pack
    # while every weight's (pointer, version) is the same -- an in-place update bumps ``_version`` and misses. Scoped
    # to the CUDA-graph capture (``kernels._capture``): a capture packs once, recorded, so a replay packs the weights as
    # they are then.
    wkey = (single.dtype, *((w.data_ptr(), w._version) for w in weights))
    return _capture.lookup(_RUNNERS, wkey, build)


@opaque(fake=_fake, name="bias_only_dit_infer")
def _infer(
    single: torch.Tensor,
    cond: torch.Tensor,
    pair: torch.Tensor,
    mask: torch.Tensor,
    weights: list[torch.Tensor],
    logits_bf16: bool = False,
) -> torch.Tensor:
    with torch.cuda.device(single.device):
        runner = _runner(single, weights)
        # The attention weights depend on the pair and the mask only: the same at every diffusion step of a sample and for
        # every augmented sample. Keyed by the caller's pair / mask tensors (pointer, version, layout).
        pkey = _capture.scoped(
            (
                pair.data_ptr(),
                pair._version,
                tuple(pair.shape),
                pair.stride(),
                mask.data_ptr(),
                mask._version,
                logits_bf16,  # the pair-bias logits mode is part of the P cache key (foldjet_engine.bias_logits)
            )
        )
        # one entry per pair: a call of B > 1 folds runs each fold's pair in turn (``update``), so the cache keeps the last _P_SLOTS
        caches = runner.__dict__.setdefault("_p_cache", [])
        hit = next((c for c in caches if c[0] == pkey), None) if pkey is not None else None
        if hit is not None:
            P = hit[1]
            _capture.hold(hit, pkey[0] is None)  # a capture reads it: the next pair replacing the entry must not free it under the graph
            if pkey[0] is None and not hit[3] and torch.cuda.is_current_stream_capturing():
                # a capture (static_weights) reads the eager P: kernels._capture.refresh_static_inputs remakes it in place
                _capture.note_static_read(
                    (id(runner), "p", P.data_ptr()), P, lambda: runner.hoist(pair.contiguous(), mask, logits_bf16), (pair, mask)
                )
        else:
            _check_long_free(single, pair, runner)
            P = runner.hoist(pair.contiguous(), mask, logits_bf16)
            if pkey is not None:
                capturing = torch.cuda.is_current_stream_capturing()
                # the entry keeps its key tensors alive: a freed address cannot alias another tensor; [3]: made inside a capture (its
                # kernels are recorded: a replay remakes it)
                entry = (pkey, P, (pair, mask), capturing)  # (an attribute of this cache, not of the runner class)
                caches.append(entry)
                del caches[:-_P_SLOTS]
                _capture.hold(entry, False)
        # the core skips the key blocks past the mask's last attended key (P = 0 there; it reads the mask itself: ``kernels._key_len``)
        return runner.step(single, cond, P, kmask=kernel_mask(mask, single.shape[2]))


def _fake_bias(single, cond, bias, mask, weights):
    return torch.empty_like(single)


@opaque(fake=_fake_bias, name="bias_only_dit_infer_bias")
def _infer_bias(
    single: torch.Tensor,
    cond: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor,
    weights: list[torch.Tensor],
) -> torch.Tensor:
    """``_infer`` on a hoisted bias [1, H, L, L]: P = softmax(bias) over the keys (masked keys 0), made per call."""
    with torch.cuda.device(single.device):
        runner = _runner(single, weights)
        H, L = bias.shape[1], bias.shape[2]
        m = mask.reshape(L).to(torch.bool).contiguous()
        P = torch.empty(H, L, L, device=single.device, dtype=single.dtype)
        if single.dtype is torch.float32:
            from foldjet_engine.kernels.bias_only_dit.cuda import tf32

            tf32.rows32().softmax_rows_cuda(bias.reshape(H * L, L), P.view(H * L, L), m)
        else:
            from foldjet_engine.kernels.bias_only_dit import cuda as C

            C.softmax_hoist(bias.reshape(H * L, L), P.view(H * L, L), m)  # fp32 logits; softmax in fp32, P rounded to bf16
        return runner.step(single, cond, P, kmask=kernel_mask(m, L))


_ALL_TRUE: dict = {}


def update(module, single, cond, pair, mask, bias=None, logits_bf16=False):
    B = _folds(single, cond, pair, mask, bias)
    if B is not None:  # B > 1 folds (serves_folds): fold by fold, each its B == 1 call (its own pair's P in the P cache)
        outs = []
        for b in range(B):
            s, c, p, m, bb = fold(b, single, cond, pair, mask, bias)
            outs.append(update(module, s, c.contiguous() if cond.shape[1] > 1 else c, p, m, bb, logits_bf16))
        return torch.cat(outs, dim=1)
    if mask is None:  # one all-true mask per (L, device), so the P cache key stays stable
        k = (single.shape[2], single.device)
        mask = _ALL_TRUE.get(k)
        if mask is None:
            mask = _ALL_TRUE[k] = torch.ones((1, single.shape[2]), device=single.device, dtype=torch.bool)
    weights = [module.get_parameter(name) for name in WEIGHTS]
    if bias is not None:
        return _infer_bias(single.contiguous(), cond, bias.contiguous(), mask, weights)
    return _infer(single.contiguous(), cond, pair, mask, weights, logits_bf16)


__all__ = ["WEIGHTS", "fold", "serves", "serves_folds", "update"]
