"""Automatic dispatch to the packaged, selected bidirectional H100 training path. The hidden width equals the pair width, or is
twice it in one direction at D64 / D128 (``_hidden_twice``: AF3 / Protenix template blocks, pair 64, hidden 128)."""

# history: docs/version_history/kernels.integrations.trimul_h100.md

from __future__ import annotations
from foldjet_engine import _switches as _sw

import contextlib
import functools
import os

import torch

from foldjet_engine.kernels._device import num_sms

#: Widths with a packaged bidirectional CUDA training path (D64, D128 and the wide port).
TRAINING_WIDTHS = (64, 128, 256, 384, 512)
#: The old ``settings.trimul_h100_training_widths`` default (the settings module is gone).
_POLICY_TRAINING_WIDTHS = (64, 128, 256, 384, 512)
#: Widths with a single-direction CUDA training path (D64: port of the bidirectional D64 kernels; D128: B1/B7;
#: D256/384: the wide sources at hidden D).$
SINGLE_TRAINING_WIDTHS = (64, 128, 256, 384, 512)
#: Single-direction widths served only by the B200-style port (Mol-1: pair = hidden = 448 / 320; ``h100_b200style.INFER_WIDTHS``),
#: inference and training (L % 128 == 0 for training); no preserved native path.
_INFER_WIDTHS = (320, 448)

#: Samples ONE LAUNCH takes at each pair width (tokens b-major, one launch per stage; MiniWorld folds templates, structures or
#: augments into the batch of one pair stack). The MiniWorld-facing name is ``max_batch(width)``; ``MAX_BATCH`` keeps its D64 meaning
#: (the same as ``trimul_b200.MAX_BATCH``). A call with more samples, or more than fit in memory, is split into launches (``_plan``):
#: any B is served. The bound is what was validated (B up to 48 against B one-sample calls and the FP32 statement); the kernels' only
#: index bound is the int32 token index B L^2 < 2^31 (``_index_ok``). D64 / D128: the native K1 / K3 (inference) and B1 / B2 / B7
#: (training) paths. D256 / D384 / D512: the B200-style port (planes [c, B L, L], its K3 / backward token-flat).
MAX_BATCH_BY_WIDTH = {64: 48, 128: 48, 256: 48, 384: 48, 512: 48, 320: 48, 448: 48}
MAX_BATCH = MAX_BATCH_BY_WIDTH[64]


def max_batch(width: int) -> int:
    """Largest number of samples one H100 TriMul launch takes at pair width ``width`` (1 where the width has no batched path); a call
    with more samples runs in several launches (``_plan``)."""
    return MAX_BATCH_BY_WIDTH.get(int(width), 1)


#: Chunking. A call with more samples than one launch takes (``max_batch``), or whose working set would not fit, is split into
#: launches of at most ``_plan(...)[0]`` samples run one after another (results concatenated): it never runs out of memory because of
#: its batch and never falls back to the PyTorch statements because of size. The chunk is a deterministic function of the call's
#: shapes, width, direction and mode and of the device's TOTAL memory (never of live free memory), so torch.compile and CUDA-graph
#: capture see the same split every time. Working set per pair token = coefficient x D bytes, the coefficients being the measured
#: peaks of one batched call (inputs, outputs, saved tensors and workspace; H100 80GB) plus 5 %, which must fit
#: CHUNK_MEMORY_FRACTION of the device. Training that does not fit in one launch is chunked in one of two ways: when the whole batch's
#: saved tensors (held after the forward) fit next to one chunk's backward workspace, the chunks run as plain calls; otherwise each
#: chunk is checkpointed (its forward recomputed in its backward, so only the chunk being differentiated holds saved tensors).
CHUNK_MEMORY_FRACTION = 0.85
_WORKING_SET_PER_CHANNEL = {  # (training, bidirectional, D <= 128) -> bytes per pair token per channel, one launch's peak
    (False, True, True): 18.1,
    (False, True, False): 18.1,
    (False, False, True): 12.1,
    (False, False, False): 12.1,
    (True, True, True): 40.3,
    (True, True, False): 62.2,
    (True, False, True): 32.0,
    (True, False, False): 42.2,
}
#: Training: bytes per pair token per channel one launch holds from its forward to its backward (saved tensors and y; measured,
#: x / dy excluded), (bidirectional, D <= 128).
_HELD_PER_CHANNEL = {(True, True): 16.1, (True, False): 20.1, (False, True): 10.0, (False, False): 14.0}
#: The caller's own tensors while a chunked training call runs: x, y, dy, dx (2 bytes per channel each). ``_Chunked`` allocates y
#: and dx once and the chunks write into them, so nothing else scales with the batch.
_CALLER_PER_CHANNEL = 8.0
#: Training cells (D, L, bidirectional) -> largest B for which per-sample launches of the preserved single-sample kernels
#: (``_legacy_native_faster``), writing into the batch's y / dx, measured faster than the port (one launch or its chunks): CUDA
#: graph, B 4 / 16 / 48, H100 80GB (docs/gpus/h100/trimul "Batched samples"). Above it, or at a cell not listed, the port.
PER_SAMPLE_LEGACY_TRAINING = {
    (256, 384, True): 48,
    (256, 384, False): 0,
    (256, 768, True): 4,
    (256, 768, False): 4,
    (384, 384, True): 4,
    (384, 384, False): 4,
    (384, 768, True): 16,
    (384, 768, False): 4,
    (512, 384, True): 16,
    (512, 384, False): 16,
    (512, 768, True): 16,
    (512, 768, False): 16,
}
#: The preserved kernels at B = 1, bytes per pair token per channel (measured, x / dy excluded): held from forward to backward and
#: the forward + backward peak, (D, bidirectional).
_LEGACY_HELD_PER_CHANNEL = {
    (256, True): 24.1,
    (384, True): 40.1,
    (512, True): 40.1,
    (256, False): 24.1,
    (384, False): 24.1,
    (512, False): 24.1,
}
_LEGACY_PEAK_PER_CHANNEL = {
    (256, True): 70.2,
    (384, True): 77.1,
    (512, True): 78.2,
    (256, False): 44.2,
    (384, False): 44.2,
    (512, False): 44.2,
}


@functools.lru_cache(None)
def _total_memory(index: int) -> int:
    return torch.cuda.get_device_properties(index).total_memory


def _hidden_twice(module, pair) -> bool:
    """A single-direction module whose hidden width is twice the pair width, at D64 / D128 (AF3 / Protenix's template TriMul: pair
    64, hidden 128). Per token it has exactly the bidirectional block's shapes -- K1 writes 4 D planes, K3 normalises a 2 D-channel
    contraction output and projects it back to D, the same B1 / B2 / B7 backward -- only the cuBLAS contraction between the kernels
    pairs the planes differently (all 2 D channels in the module's one direction instead of D per direction). So the bidirectional
    D64 / D128 paths serve it with ``direction`` 1 / 2 (``h100_d64_b200gate``, ``h100_training``), and inference is the K1 / K3
    unit at hidden 2 D (the bidirectional one) with the one-direction contraction."""
    return hasattr(module, "outgoing") and pair.shape[-1] in (64, 128) and module.d_hidden == 2 * pair.shape[-1]


def _hidden_ok(module, pair) -> bool:
    """The hidden widths the D64 / D128 native paths take: the pair width, or twice it in one direction (``_hidden_twice``)."""
    return module.d_hidden == pair.shape[-1] or _hidden_twice(module, pair)


def _plan(module, pair, inference):
    """(chunk, checkpoint): the samples one launch takes and whether training chunks are checkpointed. chunk == B: one call."""
    bsz = pair.shape[0]
    if pair.ndim != 4 or not pair.is_cuda or bsz <= 1:
        return max(bsz, 1), False
    n, d = pair.shape[1], pair.shape[-1]
    granule = TRAINING_GRANULE if d >= 256 and inference else 16
    n = -(-n // granule) * granule  # the padded length one launch runs (``_padded_inference``)
    bidirectional = not hasattr(module, "outgoing")
    planes4 = bidirectional or _hidden_twice(module, pair)  # hidden 2 D in one direction: the bidirectional working set
    tokens = d * n * n  # bytes per sample = coefficient x tokens
    peak = _WORKING_SET_PER_CHANNEL[(not inference, planes4, d <= 128)] * 1.05
    budget = CHUNK_MEMORY_FRACTION * _total_memory(pair.device.index if pair.device.index is not None else 0)
    limit = max(1, min(max_batch(d), (2**31 - 1) // (n * n)))
    if (
        not inference
        and d >= 256
        and bsz <= PER_SAMPLE_LEGACY_TRAINING.get((d, pair.shape[1], bidirectional), 0)
        and _legacy_native_faster(module, pair, False)
    ):
        # one sample per launch on the preserved kernels: plain when every sample's saved state fits next to one sample's
        # backward workspace and the caller's x / y / dy / dx, checkpointed otherwise
        held = _LEGACY_HELD_PER_CHANNEL[(d, bidirectional)] * 1.05
        peak_legacy = _LEGACY_PEAK_PER_CHANNEL[(d, bidirectional)] * 1.05
        plain = (bsz * (_CALLER_PER_CHANNEL + held - 2.0) + peak_legacy - held) * tokens <= budget
        return 1, not plain
    if bsz * peak * tokens <= budget:
        return min(bsz, limit), False
    if inference:
        # the input and the output stay resident (4 bytes per channel); chunks write into the output
        free = budget - bsz * 4.0 * tokens
        return max(1, min(limit, int(free // (peak * tokens)))), False
    caller = bsz * _CALLER_PER_CHANNEL * tokens
    saved = (_HELD_PER_CHANNEL[(planes4, d <= 128)] * 1.05 - 2.0) * tokens  # y is the caller's
    work = (peak - _CALLER_PER_CHANNEL) * tokens - saved  # one chunk's backward workspace
    free = budget - caller - bsz * saved
    if free >= work:  # every chunk's saved state fits next to one chunk's backward workspace
        return max(1, min(limit, int(free // work))), False
    free = budget - caller
    return max(1, min(limit, int(free // ((peak - _CALLER_PER_CHANNEL) * tokens)))), True


def _split(bsz, chunk):
    """Balanced chunk sizes (they differ by at most one sample)."""
    count = -(-bsz // chunk)
    return [bsz // count + (i < bsz % count) for i in range(count)]


def _one_chunk(module, pair, inference):
    """The first chunk's shape (a view): what ``serves*`` check when the call is split."""
    chunk, _ = _plan(module, pair, inference)
    return pair if chunk >= pair.shape[0] else pair[:chunk]


#: Training lengths: multiples of TRAINING_GRANULE (the B1 / B2 / B7 tiles of 64 tokens must not straddle a pair row and the
#: B200-style output tiles 128 tokens) from 128 up to MAX_TRAINING_LENGTH, B200's bound (80 x 128). The kernels index planes
#: through TMA coordinates or 64-bit offsets; their only index bound is the int32 token index (``_index_ok``). Memory binds
#: first on an 80 GB card: the training step needs ~4.3 kB per pair at D128 bidirectional (L2560: 28 GB, so up to ~L4300) and
#: ~2.1 kB at D64 (L2560: 13.5 GB per sample).
TRAINING_GRANULE = 128
#: The token counts inference takes natively (the 64-token bucket ladder): the K1 / K3 tiles run 64-token chunks of one pair row and
#: L^2 % 128 == 0. Training takes multiples of ``TRAINING_GRANULE`` (training buckets are 128 tokens; no kernels for odd 64-multiples).
#: ``TRAINING_GRANULE`` is also the pad length of ``_padded_inference`` (B samples at an L the kernels do not take).
LENGTH_GRANULE = 64
#: Inference of one sample at L % 128 == 64: the any-L row form (``rowpad``) instead of the token-flat path (A/B measurement switch)
ROWPAD_ODD64 = _sw.ENV.get("FJ_TM_ROWPAD64", "0") == "1"
#: A/B measurement switch (default off): the any-L row form at L % 128 == 0 as well (D256 / D384 / D512 one-direction inference)
ROWPAD_EVEN128 = _sw.ENV.get("FJ_TM_ROWPAD_EVEN128", "0") == "1"
#: D256 one-direction inference at L192: the port (wave-balanced K1 / K3, ``h100_b200style.ODD64_BALANCE``) instead of the packaged K1 / K3
D256_ODD64_PORT = _sw.ENV.get("FOLDJET_ENGINE_TRIMUL_D256_L192_PORT", "1") != "0"
MAX_TRAINING_LENGTH = 10240
#: Inference takes any L >= MIN_INFERENCE_LENGTH: one sample pads to 16 inside K1 / K3 (planes [c, Np, Np], zero pad rows),
#: B samples (whose K1 / K3 stack the samples without a pad) are padded to a multiple of 16 on the host when L is not one.
MIN_INFERENCE_LENGTH = 16


def _index_ok(pair) -> bool:
    """The int32 token index of K1 / K3 / B1 / B2 (B L^2 < 2^31, with L rounded up to the 16-token pad)."""
    n = -(-pair.shape[1] // 16) * 16
    return pair.shape[0] * n * n < 2**31


#: The native one-direction D128 training kernels (K1 / K3 save / B1 / B7 and the plane contractions) walk token-flat tiles of 64 and no
#: tile reads across a pair row at a multiple of 64 (measured 2026-12-23, L192 / 320: outputs bit-identical to the 256 / 384 padded runs,
#: parameter gradients equal to fp32 accumulation order), so a multiple of 64 runs at its own area instead of the next multiple of 128.
#: False: every length takes the 128 granule.
D128_GRANULE_64 = True
#: The same for the one-direction D64 native path (``h100_uni_d64_b200gate``, hidden = 64).
D64_GRANULE_64 = True


def training_granule(module, pair) -> int:
    """The token-axis granule the training kernels serve for this module and pair: 64 for the one-direction D128 / D64 native paths
    (hidden = width), else ``TRAINING_GRANULE``."""
    width = pair.shape[-1]
    flag = D128_GRANULE_64 if width == 128 else D64_GRANULE_64 if width == 64 else False
    if flag and hasattr(module, "outgoing") and getattr(module, "d_hidden", width) == width:
        return 64
    return TRAINING_GRANULE


def _training_length(n, granule=TRAINING_GRANULE) -> bool:
    # the native kernels' floor is one 128 tile (``h100_single.Plan``: n >= 128), whatever the granule
    return n % granule == 0 and TRAINING_GRANULE <= n <= MAX_TRAINING_LENGTH


def _inference_length(n) -> bool:
    return n % LENGTH_GRANULE == 0 and LENGTH_GRANULE <= n <= MAX_TRAINING_LENGTH


def _batch_ok(pair, inference=False) -> bool:
    """The native D64 / D128 paths: one sample at every width; B samples (B <= ``max_batch``) at D64 and D128, whose K1 / K3 / B1 /
    B2 / B7 take b-major tokens (rows = B L of the slow token axis, a per-sample token mask and row-dropout scale) and whose
    contraction batches over channels x B. D64 training also needs the native D64 preparation (the per-sample pair mask is built
    there). Inference at L % 16 != 0 pads on the host (``update_inference``). D256+ batches only on the B200-style port
    (``_b200style_serves``)."""
    if pair.ndim != 4 or not _index_ok(pair):
        return False
    bsz, width = pair.shape[0], pair.shape[-1]
    if bsz == 1:
        return True
    if width not in (64, 128) or not 1 <= bsz <= max_batch(width):
        return False
    return inference or (pair.shape[1] % 16 == 0 and (width != 64 or _native_training_enabled()))


#: Cells where the preserved native path (the one served before the port) measured faster than the B200-style port on H100
#: (bf16, FP32 masters, B1): training L384 / L768 at D256 / D384 / D512, and bidirectional inference at
#: (D384, L768) and (D512, L384). Every other length keeps the B200-style port, which is 1.2-2.1x faster than the
#: general path wherever the preserved path does not exist.
_LEGACY_TRAINING_WIDTHS = (256, 384, 512)
_LEGACY_BIDIR_INFERENCE_CELLS = ((384, 768), (512, 384))


def _hidden_ne_width(module, pair) -> bool:
    """A one-direction module whose hidden width differs from the pair width at a pair the B200-style port serves
    (``h100_b200style.HIDDEN_NE_WIDTH``); only the port runs it (the preserved native paths are hidden = pair)."""
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style import HIDDEN_NE_WIDTH

    return hasattr(module, "outgoing") and (pair.shape[-1], module.d_hidden) in HIDDEN_NE_WIDTH


def _unscaled_bidir(module, pair) -> bool:
    """A bidirectional module at a (pair, 2 x hidden) of ``h100_b200style.BIDIR_TUNED``: trained without the unit dropout scale."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as K

    return not hasattr(module, "outgoing") and (pair.shape[-1], 2 * module.d_hidden) in K.BIDIR_TUNED


def _legacy_native_faster(module, pair, inference):
    n, d = pair.shape[1], pair.shape[-1]
    if getattr(module, "d_hidden", d) != d:
        return False   # the preserved native paths take hidden = pair only
    if inference:
        if hasattr(module, "outgoing"):
            # single direction D256 / D384: the port at every L (L % 128 != 0 through its any-L form): D384 17 % faster than the packaged
            # K1 / K3 at L1536-2560 (record trimul_h100_bigl_20261030.md); D256 2-5 % faster at L256-2048 once its contraction takes the
            # measured cuBLASLt configurations (record trimul_h100_d256_20261031.md); below L256 D256 keeps the packaged K1 / K3 (the
            # port's extra fold launch: L128 0.89 / 1.01x Anthropic with / without a mask vs 0.83 / 0.92x)
            return d == 256 and n < 256 and (n % 128 == 0 or not D256_ODD64_PORT)
        return (d, n) in _LEGACY_BIDIR_INFERENCE_CELLS
    return n in (384, 768) and d in _LEGACY_TRAINING_WIDTHS


def _b200style_serves(module, pair, inference=False, padded=False, rect=False):
    """The Hopper port of the B200 algorithm, except the cells where the preserved native path measured faster. B samples
    (B <= ``max_batch``) always take the port: the preserved paths run one sample. padded=True: B > 1 inference at an L the port
    does not take (L % 128 != 0), which ``update_inference`` pads to the next multiple of 128 (``_padded_inference``)."""
    if not rect and pair.ndim == 4 and pair.shape[0] == 1 and _legacy_native_faster(module, pair, inference):
        return False   # (rect: the row-padded training form has no preserved-native counterpart; ``rowpad_training_serves`` judges the length)
    if padded and (not inference or pair.ndim != 4 or pair.shape[0] == 1 or pair.shape[1] % LENGTH_GRANULE == 0):
        return False
    length = -(-pair.shape[1] // TRAINING_GRANULE) * TRAINING_GRANULE if padded else pair.shape[1]
    # one-sample, one-direction D256 / D384 inference at L % 128 != 0: the port's any-L form (K1 planes padded to 16, k3.cu ROWPAD),
    # 0.81-0.84x Anthropic's time at L200-1500 where the packaged K1 / K3 ran 0.99-1.01x (record
    # trimul_h100_vs_anthropic_15pct_20261030.md); D256 likewise since its port path runs ahead (record trimul_h100_d256_20261031.md).
    rowpad = (
        inference
        and not padded
        and pair.ndim == 4
        and pair.shape[0] == 1
        and (hasattr(module, "outgoing") or pair.shape[-1] in (256, 384, 512))
        and pair.shape[-1] != 512  # (no any-L K3 at D512: h100_b200style.rowpad_serves)
        and pair.shape[-1] in (256, 384, 512, *_INFER_WIDTHS)
        and 16 <= pair.shape[1] <= MAX_TRAINING_LENGTH
        and (pair.shape[1] % TRAINING_GRANULE != 0 or ROWPAD_EVEN128)
        and (ROWPAD_ODD64 or ROWPAD_EVEN128 or pair.shape[1] % LENGTH_GRANULE != 0)
    )
    if (
        not pair.is_cuda
        or pair.dtype != torch.bfloat16
        or pair.ndim != 4
        or not 1 <= pair.shape[0] <= max_batch(pair.shape[-1])
        or pair.shape[0] * length * length >= 2**31
        or pair.shape[1] != pair.shape[2]
        or pair.shape[-1] not in (256, 384, 512, *_INFER_WIDTHS)
        or (pair.shape[-1] in _INFER_WIDTHS and not hasattr(module, "outgoing"))  # (one direction only)
        or not ((_inference_length(length) if inference else _training_length(length)) or rowpad)
        or not pair.is_contiguous()
        or (module.d_hidden != pair.shape[-1] and not _hidden_ne_width(module, pair))
        or module.ln_pair.eps != 1e-5
        or module.ln_out.eps != 1e-5
        or torch.cuda.get_device_capability(pair.device) != (9, 0)
    ):
        return False
    return all(
        p.dtype == torch.float32 and p.is_contiguous() and p.device == pair.device
        for p in (module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight, module.ln_out.bias)
    )


def _b200style_update(module, pair, mask, dropscale, bidirectional, out=None, unpad=False):
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import (
        training_unit_scale,
    )
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style import trimul

    n, d = pair.shape[2], pair.shape[-1]
    rect = unpad or pair.shape[1] != pair.shape[2]   # row-padded planes (``update_rowpadded``): trimul builds the unit scale over the Lp key tokens
    scale = None if rect else (
        (training_unit_scale(pair) if torch.is_grad_enabled() and not _hidden_ne_width(module, pair) and not _unscaled_bidir(module, pair) else None)
        if dropscale is None
        else dropscale.reshape(pair.shape[0] * n, d).contiguous()
    )
    token = torch.empty(0, device=pair.device, dtype=torch.bool) if mask is None else mask.contiguous()
    leaves = [
        pair,
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
        module.ln_pair.weight,
        module.ln_pair.bias,
        module.ln_out.weight,
        module.ln_out.bias,
    ]
    direction = 0 if bidirectional else 1 if module.outgoing else 2
    # skip_masked_rows: a caller-set module flag (the RFD4 adapter: no biases, LayerNorm biases frozen at zero) -> exact masked-row tile
    # skipping (kernels/trimul_inproj/cuda/h100_b200style_mskip); default off
    skip = bool(getattr(module, "skip_masked_rows", False))
    if out is None:
        return trimul(leaves, token, scale, direction, skip_masked_rows=skip, unpad=unpad)
    return trimul(leaves, token, scale, direction, out=out, skip_masked_rows=skip)


def _native_buckets_enabled(pair=None):
    """D64 / D128 take the native buckets at every length 128..1024 (1.2-2.4x
    over the Triton fallback they otherwise get outside L384 / L768); D256+ keep the qualified cells only (the explicit
    buckets measured 2.6x slower there at L384 / L768)."""
    return pair is not None and pair.shape[-1] in (64, 128)


def _selected_uni_d256(module, pair):
    """Qualified outgoing D256/D384 L384 and D512 L384,768 native defaults."""
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import uni_training

    return hasattr(module, "outgoing") and uni_training(pair, bool(module.outgoing))


def _selected_d64_training(module, pair):
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import d64_training

    return d64_training(pair, getattr(module, "outgoing", False), not hasattr(module, "outgoing"))


def _selected_native_training(module, pair):
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
        bidi_training,
        d128_training,
    )

    return (
        _selected_uni_d256(module, pair)
        or (not hasattr(module, "outgoing") and bidi_training(pair))
        or d128_training(pair, getattr(module, "outgoing", False), not hasattr(module, "outgoing"))
    )


def serves(module, pair: torch.Tensor) -> bool:
    """Check the mathematical and resource contract before touching CUDA builders. B samples: the contract of one launch's chunk
    (``_plan``); any B is served by chunks."""
    return _serves_one(module, _one_chunk(module, pair, False))


def _serves_one(module, pair: torch.Tensor) -> bool:
    # the caller (the module's "cuda" backend) chose this path; the old settings default of the training widths is inlined
    if _b200style_serves(module, pair):
        return pair.shape[-1] in _POLICY_TRAINING_WIDTHS or pair.shape[-1] in _INFER_WIDTHS
    if pair.shape[-1] not in _POLICY_TRAINING_WIDTHS or pair.shape[-1] not in TRAINING_WIDTHS:
        return False
    if not pair.is_cuda or pair.dtype != torch.bfloat16 or not pair.is_contiguous():
        return False
    if (
        pair.ndim != 4
        or not _batch_ok(pair)
        or pair.shape[1] != pair.shape[2]
        or not (
            _training_length(pair.shape[1], training_granule(module, pair))
            if _native_buckets_enabled(pair) or (pair.shape[-1] == 64 and _native_training_enabled())
            else pair.shape[1] in (384, 768)
        )
        or (pair.shape[-1] > 128 and pair.shape[1] > 1024)  # D256+ beyond L1024: the B200-style port only (above)
    ):
        return False
    if not _hidden_ok(module, pair) or module.ln_pair.eps != 1e-5 or module.ln_out.eps != 1e-5:
        return False
    if torch.cuda.get_device_capability(pair.device) != (9, 0):
        return False
    # Cooperative B1/B7 grids were qualified on full 132-SM H100s, not MIG slices.
    if pair.shape[-1] == 128 and num_sms(pair.device) != 132:
        return False
    return all(
        p.dtype == torch.float32
        for p in (
            module.ln_pair.weight,
            module.ln_pair.bias,
            module.ln_out.weight,
            module.ln_out.bias,
        )
    )


def update(
    module,
    pair: torch.Tensor,
    mask: torch.Tensor | None,
    dropscale: torch.Tensor | None,
    *,
    bidirectional: bool = True,
) -> torch.Tensor:
    chunk, checkpoint = _plan(module, pair, False)
    if chunk >= pair.shape[0]:
        return _update_one(module, pair, mask, dropscale, bidirectional=bidirectional)
    return _update_chunked(module, pair, mask, dropscale, chunk, checkpoint, bidirectional)


def _update_chunked(module, pair, mask, dropscale, chunk, checkpoint, bidirectional):
    """B samples in launches of ``chunk`` (``_plan``), one after another (``_Chunked``)."""
    params = list(module.parameters())
    return _Chunked.apply((module, chunk, checkpoint, bidirectional), pair, mask, dropscale, *params)


def _chunk_one(module, x, mask, dropscale, bidirectional):
    """One chunk through the path ``update`` would take for it (no caller hooks: the chunks are differentiated by ``_Chunked``)."""
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
        preserved_d64_context,
    )

    with preserved_d64_context(_selected_d64_training(module, x)):
        return _update(module, x, mask, dropscale, bidirectional=bidirectional)


class _Chunked(torch.autograd.Function):
    """A chunked training call as one autograd node. The batch's y and dx are allocated once; each chunk's launch writes its rows of
    them in place (``_h100_runtime.output_buffers``: the path's own y / dx allocation takes the rows), so nothing is copied or
    concatenated and the batch holds only x, y, dy and dx besides the chunk being run. Plain chunks keep their own autograd graph
    from forward to backward; checkpointed chunks run their forward without saving anything and again, with grad, in the backward.
    Parameter gradients are the chunks' gradients summed in chunk order (deterministic)."""

    @staticmethod
    def forward(ctx, setup, pair, mask, dropscale, *params):
        from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
            output_buffers,
        )

        module, chunk, checkpoint, bidirectional = setup
        ctx.setup, ctx.n_params = setup, len(params)
        sizes = _split(pair.shape[0], chunk)
        ctx.bounds = [(sum(sizes[:i]), sum(sizes[: i + 1])) for i in range(len(sizes))]
        y = torch.empty_like(pair)
        ctx.graphs = []
        for start, stop in ctx.bounds:
            x = pair[start:stop].detach()
            m = None if mask is None else mask[start:stop]
            d = None if dropscale is None else dropscale[start:stop]
            rows = y[start:stop]
            if checkpoint:
                with torch.no_grad(), output_buffers(y=rows):
                    out = _chunk_one(module, x, m, d, bidirectional)
                ctx.graphs.append(None)
            else:
                x.requires_grad_()
                with torch.enable_grad(), output_buffers(y=rows):
                    out = _chunk_one(module, x, m, d, bidirectional)
                ctx.graphs.append((x, out))
            if out.data_ptr() != rows.data_ptr():
                rows.copy_(out)  # a path that allocated its own y (traced, or not wired to the scope)
        ctx.save_for_backward(pair, mask, dropscale)
        return y

    @staticmethod
    def backward(ctx, dy):
        from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
            output_buffers,
        )

        module, _, checkpoint, bidirectional = ctx.setup
        pair, mask, dropscale = ctx.saved_tensors
        params = list(module.parameters())
        dx = torch.empty_like(pair)
        total: list[torch.Tensor | None] = [None] * len(params)
        for i, (start, stop) in enumerate(ctx.bounds):
            if checkpoint:
                x = pair[start:stop].detach().requires_grad_()
                m = None if mask is None else mask[start:stop]
                d = None if dropscale is None else dropscale[start:stop]
                with torch.enable_grad():
                    out = _chunk_one(module, x, m, d, bidirectional)
            else:
                x, out = ctx.graphs[i]
                ctx.graphs[i] = None
            rows = dx[start:stop]
            with output_buffers(dx=rows):
                grads = torch.autograd.grad(out, [x, *params], dy[start:stop].contiguous(), allow_unused=True)
            del out
            if grads[0].data_ptr() != rows.data_ptr():
                rows.copy_(grads[0])
            for k, g in enumerate(grads[1:]):
                if g is not None:
                    t = total[k]
                    total[k] = g if t is None else t.add_(g)
        return (None, dx, None, None, *total)


def _update_one(module, pair, mask, dropscale, *, bidirectional=True):
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
        preserved_d64_context,
    )

    with preserved_d64_context(_selected_d64_training(module, pair)):
        out = _update(module, pair, mask, dropscale, bidirectional=bidirectional)
    if (
        _b200style_serves(module, pair)
        or _native_buckets_enabled(pair)
        or _selected_native_training(module, pair)
        or _selected_d64_training(module, pair)
        or (pair.shape[-1] == 64 and _native_training_enabled())
    ):
        from foldjet_engine.kernels.integrations.token_dit_train import _native_caller_output

        out = _native_caller_output(out, pair, *module.parameters(), force=True)
    return out


def _update(module, pair, mask, dropscale, *, bidirectional=True):
    """Use native FP32 master gradients where qualified; preserve cast-based fallbacks."""
    if _b200style_serves(module, pair):
        return _b200style_update(module, pair, mask, dropscale, bidirectional)
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_training import (
        bidirectional_trimul,
    )

    n, d = pair.shape[1], pair.shape[-1]
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
        preserve_training,
    )

    # hidden 2 D in one direction: the bidirectional D64 / D128 kernels (``_hidden_twice``), whatever the bucket policy
    planes4 = bidirectional or _hidden_twice(module, pair)
    preserve = preserve_training(d) or _selected_native_training(module, pair)
    # Bidirectional D128 (and hidden 2 D in one direction, its kernels) takes the token mask [n]: its front K1 and B7 form m[i] & m[j]
    # themselves. The other paths read a bf16 pair mask in forward and backward, so it is built once here.
    token_path = planes4 and d == 128 and (mask is None or mask.ndim == 2)
    if preserve and not token_path:
        from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import (
            owned_training_mask,
        )

        with torch.no_grad():
            pair_mask = owned_training_mask(pair, mask)
    elif d == 64 and _native_training_enabled():
        # Keep token masks compact until the saved forward boundary constructs
        # its owned FP32 pair mask. No intermediate BF16 square allocation.
        pair_mask = torch.empty(0, device=pair.device, dtype=torch.bool) if mask is None else mask
    elif mask is None:
        rows = pair.shape[0] * n  # batched samples: a token mask [B n] / a pair mask [B n, n]
        pair_mask = (
            torch.ones(rows, device=pair.device, dtype=torch.bool)
            if token_path
            else torch.ones((rows, n), device=pair.device, dtype=torch.bfloat16)
        )
    elif token_path:
        pair_mask = mask.reshape(-1)  # [B n], b-major
        if pair_mask.dtype != torch.bool:
            pair_mask = pair_mask != 0
    else:
        pair_mask = (mask.unsqueeze(-1) & mask.unsqueeze(-2)) if mask.ndim == 2 else mask
        pair_mask = pair_mask.to(torch.bfloat16).contiguous()
    if dropscale is None and (preserve or (d == 64 and _native_training_enabled())):
        from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import (
            training_unit_scale,
        )

        scale = training_unit_scale(pair)
    else:
        scale = pair.new_ones((pair.shape[0] * n, d)) if dropscale is None else dropscale.reshape(pair.shape[0] * n, d).contiguous()
    weights = (
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
    )
    if planes4:
        if d == 64:
            from foldjet_engine.kernels.trimul_inproj.cuda.h100_d64_b200gate import (
                bidirectional_trimul as apply,
            )
        else:
            apply = bidirectional_trimul
        if not bidirectional:  # hidden 2 D in one direction: the contraction pairs all 2 D channels in it
            apply = functools.partial(apply, direction=1 if module.outgoing else 2)
    elif d in (64, 256, 384, 512):
        if d == 64:
            from foldjet_engine.kernels.trimul_inproj.cuda.h100_uni_d64_b200gate import (
                single_trimul,
            )
        else:
            from foldjet_engine.kernels.trimul_inproj.cuda.h100_uni_wide_training import (
                single_trimul,
            )
        apply = functools.partial(single_trimul, module.outgoing)
    else:
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import (
            single_trimul,
        )

        apply = functools.partial(single_trimul, module.outgoing)
    return apply(
        pair,
        *(w if w.dtype in (torch.bfloat16, torch.float32) else w.to(pair.dtype).contiguous() for w in weights),
        module.ln_pair.weight,
        module.ln_pair.bias,
        module.ln_out.weight,
        module.ln_out.bias,
        pair_mask,
        scale,
    )


def _native_training_enabled():
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import (
        cuda_training_aux_enabled,
    )

    return cuda_training_aux_enabled()


def _native_residual_bucket(module, pair):
    """Measured outgoing D384/L512 inference bucket (contract checked by serves)."""
    return (
        pair.ndim == 4 and pair.shape[1] == 512 and pair.shape[-1] == 384 and module.d_hidden == 384 and getattr(module, "outgoing", False)
    )


def serves_inference(module, pair: torch.Tensor, *, bidirectional: bool, dropscale=None) -> bool:
    """The inference contract of one launch's chunk (``_plan``); any B is served by chunks."""
    return _serves_inference_one(module, _one_chunk(module, pair, True), bidirectional=bidirectional, dropscale=dropscale)


def _serves_inference_one(module, pair, *, bidirectional, dropscale=None):
    # the caller (the module's "cuda" backend) chose this path
    if torch.is_grad_enabled() or dropscale is not None:
        return False
    if _b200style_serves(module, pair, inference=True) or _b200style_serves(module, pair, inference=True, padded=True):
        return True
    if not pair.is_cuda or pair.dtype != torch.bfloat16 or not pair.is_contiguous():
        return False
    if pair.ndim != 4 or not _batch_ok(pair, inference=True) or pair.shape[1] != pair.shape[2] or pair.shape[1] <= 0:
        return False
    if module.ln_pair.eps != module.ln_out.eps:
        return False
    if torch.cuda.get_device_capability(pair.device) != (9, 0):
        return False
    if (pair.shape[-1] in (64, 128) or (not bidirectional and _native_residual_bucket(module, pair))) and (
        pair.shape[1] < MIN_INFERENCE_LENGTH
        or not _hidden_ok(module, pair)
        or module.ln_pair.eps != 1e-5
        or any(p.dtype != torch.float32 for p in (module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight, module.ln_out.bias))
    ):
        return False
    if bidirectional and _wide_inference_ok(module, pair):
        return True
    if not bidirectional and _uni_wide_inference_ok(module, pair):
        return True
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_infer_kernel as table

    hidden = module.d_hidden * (2 if bidirectional else 1)
    entry = table.TILE_TABLE.get(("sm_90a", pair.shape[-1], hidden, "b"))
    return bool(entry and entry.get("k1") and entry.get("k3"))


def update_inference(module, pair, mask, *, bidirectional):
    chunk, _ = _plan(module, pair, True)
    if chunk >= pair.shape[0]:
        return _update_inference_one(module, pair, mask, bidirectional=bidirectional)
    # B samples in launches of ``chunk``, one after another, each written into the output as it finishes (no list of chunk outputs)
    out = torch.empty_like(pair)
    start = 0
    for size in _split(pair.shape[0], chunk):
        stop = start + size
        _update_inference_one(
            module, pair[start:stop], None if mask is None else mask[start:stop], bidirectional=bidirectional, out=out[start:stop]
        )
        start = stop
    return out


def _update_inference_one(module, pair, mask, *, bidirectional, out=None):
    """One launch. out (chunked batches): the caller's rows of the output; the port and the packaged K1 / K3 write them in place,
    the other paths are copied in."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_fp8 as _fp8  # EXPERIMENTAL opt-in (POLICY None = off)

    y = _fp8.module_route(module, pair, mask, bidirectional) if _fp8.POLICY is not None else None
    if y is None:
        y = _update_inference_body(module, pair, mask, bidirectional, out)
    if out is not None and y is not out:
        out.copy_(y)
        return out
    return y


#: One-direction D64 / D128 inference from these lengths on takes the port's any-L form (K1 + LN statistics, folded K3 with two
#: residual / output tiles per warpgroup): D128 0.5-1 % faster than the packaged K1 / K3 at L768-1536, 4-7 % at L2048; D64 2-2.5 %
#: at L1000-2048 (record trimul_h100_vs_anthropic_15pct_20261030.md); the packaged path stays faster below.
ROWPAD_FROM = {64: 1000, 128: 768}
#: One sample at L % 128 == 64 takes the any-L form from these lengths on (the packaged K1 / K3 pay a half-empty last tile there).
ROWPAD_ODD64_FROM = {128: 64}
#: One sample at these 128-multiple lengths takes the any-L form below ROWPAD_FROM too: a same-process ladder (D128, one direction, warm graph) measured it
#: 0.94-0.97x the token-flat route at L64 / 256 / 384 / 512 / 640 and 1.06x (slower) at L128; and fp64 rms 2 % lower, max equal or lower.
ROWPAD_B1_LENGTHS = {128: frozenset({64, 256, 384, 512, 640})}
#: B samples (L % 16 == 0) take the any-L form from these lengths on: 0.80-0.99x the token-flat route at L64-704 (B3), same accuracy or better.
ROWPAD_BATCH_FROM = {128: 64}
ROWPAD64_SMALL = True


def _rowpad_small(module, pair, mask, bidirectional):
    return (
        pair.ndim == 4
        and (mask is None or (mask.numel() == pair.shape[0] * pair.shape[1] and mask.dtype == torch.bool))
        and not bidirectional
        and (pair.shape[0] == 1 or pair.shape[1] % 16 == 0)
        and pair.shape[-1] in ROWPAD_FROM
        and module.d_hidden == pair.shape[-1]
        and pair.shape[1] == pair.shape[2]
        and (
            ROWPAD_FROM[pair.shape[-1]] <= pair.shape[1]
            or (ROWPAD64_SMALL and pair.shape[0] > 1 and ROWPAD_BATCH_FROM.get(pair.shape[-1], MAX_TRAINING_LENGTH + 1) <= pair.shape[1])
            or (ROWPAD64_SMALL and pair.shape[0] == 1 and pair.shape[1] in ROWPAD_B1_LENGTHS.get(pair.shape[-1], ()))
            or (
                ROWPAD64_SMALL
                and pair.shape[0] == 1
                and pair.shape[1] % TRAINING_GRANULE == LENGTH_GRANULE
                and pair.shape[1] >= ROWPAD_ODD64_FROM.get(pair.shape[-1], MAX_TRAINING_LENGTH + 1)
            )
        )
        and pair.shape[1] <= MAX_TRAINING_LENGTH
        and pair.dtype == torch.bfloat16
        and pair.is_contiguous()
        and module.ln_pair.eps == 1e-5
        and module.ln_out.eps == 1e-5
        and all(
            p.dtype == torch.float32 and p.is_contiguous()
            for p in (module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight, module.ln_out.bias)
        )
    )


def _update_inference_body(module, pair, mask, bidirectional, out):
    if _rowpad_small(module, pair, mask, bidirectional):
        return (
            _b200style_update(module, pair, mask, None, False, out=out)
            if out is not None
            else _b200style_update(module, pair, mask, None, False)
        )
    if _b200style_serves(module, pair, inference=True):
        if out is None:  # (the one-launch call keeps the five-argument form tests patch)
            return _b200style_update(module, pair, mask, None, bidirectional)
        return _b200style_update(module, pair, mask, None, bidirectional, out=out)
    if _b200style_serves(module, pair, inference=True, padded=True):
        return _padded_inference(module, pair, mask, bidirectional, TRAINING_GRANULE)
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_inference import inference

    bsz, n = pair.shape[0], pair.shape[1]
    if bsz > 1 and n % 16:
        return _padded_inference(module, pair, mask, bidirectional)
    native_residual = not bidirectional and _native_residual_bucket(module, pair)
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as runtime

    native_aux = runtime.cuda_aux_enabled()
    if (
        (native_residual or native_aux)
        and mask is not None
        and (mask.device != pair.device or mask.dtype != torch.bool or tuple(mask.shape) != (bsz, n) or not mask.is_contiguous())
    ):
        raise ValueError("H100 native TriMul inference requires a contiguous boolean [B,L] mask")
    # K1 forms the pair mask m[i] & m[j] from the token mask itself: no [n, n] tensor per call (B samples: [B n], b-major).
    token = None if mask is None else mask.reshape(bsz * n)
    if token is not None and token.dtype != torch.bool:
        token = token != 0
    weights = (
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
    )
    # K1 packs the first four matrices with live stride-aware CUDA operations.
    # Preserve native column-major parameters instead of copying them first.
    # fp32 masters under bf16 activations: the casts are made once per parameter version, not per call (FoldJet: 2712 copy launches
    # per ESMFold2 n = 1 trunk on the d 256 path).
    from foldjet_engine.kernels import _capture

    packed = pair.shape[-1] in (64, 128) or native_residual or native_aux
    form = "pack" if packed else "plain"

    def build():
        if packed:
            from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import cast_weights

            return cast_weights(weights)
        return [w.to(pair.dtype) if i < 4 else w.to(pair.dtype).contiguous() for i, w in enumerate(weights)]

    # cached only when a cast happens: an entry of the parameters themselves would hold them alive past their module
    if all(w.dtype == pair.dtype for w in weights):
        matrices = build()
    else:
        matrices = _capture.param_forms(("trimul_h100_inference_weights", form, pair.dtype), weights, build, capture_reads_eager=True)
    weights = [
        *matrices,
        module.ln_pair.weight.float().contiguous(),
        module.ln_pair.bias.float().contiguous(),
        module.ln_out.weight.float().contiguous(),
        module.ln_out.bias.float().contiguous(),
    ]
    if bidirectional and _wide_inference_ok(module, pair):
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_wide_inference import (
            wide_inference,
        )

        return wide_inference(pair, weights, token)
    if not bidirectional and _uni_wide_inference_ok(module, pair):
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_uni_wide_inference import (
            uni_wide_inference,
        )

        if native_aux:
            from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import pair_mask

            pm = pair_mask(token, n, pair.device)
        else:
            pm = pair.new_ones((n, n)) if mask is None else (mask.unsqueeze(-1) & mask.unsqueeze(-2)).float().contiguous()
        return uni_wide_inference(pair, weights, pm, module.outgoing)
    direction = 0 if bidirectional else 1 if module.outgoing else 2
    if out is not None:
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_inference import (
            inference_into,
        )

        inference_into(pair, weights, token, direction, module.ln_pair.eps, out)
        return out
    return inference(pair, weights, token, direction, module.ln_pair.eps)


def _padded_inference(module, pair, mask, bidirectional, granule=16):
    """B samples at L % 16 != 0. K1 / K3 stack the B samples along the slow token axis without a pad (one sample pads inside
    them), so each sample is padded to the next multiple of 16 here: zero pair entries on masked pad tokens. A pad token's
    left / right rows and columns are zero (K1's pair mask m[i] & m[j]), so every real pair (i, j) contracts the same terms as
    without the pad; the pad rows of the output are dropped. granule=128: B samples at D256+ (the B200-style port's 128-token
    tiles), same argument."""
    bsz, n, d = pair.shape[0], pair.shape[1], pair.shape[-1]
    npad = -(-n // granule) * granule
    x = pair.new_zeros((bsz, npad, npad, d))
    x[:, :n, :n] = pair
    token = torch.zeros((bsz, npad), device=pair.device, dtype=torch.bool)
    if mask is None:
        token[:, :n] = True
    else:
        token[:, :n] = mask.reshape(bsz, n) != 0
    return _update_inference_one(module, x, token, bidirectional=bidirectional)[:, :n, :n].contiguous()


def _wide_inference_ok(module, pair: torch.Tensor) -> bool:
    """Bidirectional D256/384/512 at L384/768: fused wide K1/K3 (hidden = D per direction)."""
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_wide_inference import supports

    return (
        supports(pair.shape[-1], pair.shape[1])
        and module.d_hidden == pair.shape[-1]
        and module.ln_pair.eps == 1e-5
        and module.ln_out.eps == 1e-5
    )


class _PaddedShape:
    """``pair`` as the training contract would see it at the padded length ``lp``: the tensor's dtype / device / layout with a square
    ``lp`` token axis. Shapes only -- nothing allocates, so it is cheap enough for ``_supports_cuda``."""

    __slots__ = ("_t", "ndim", "shape")

    def __init__(self, pair: torch.Tensor, lp: int) -> None:
        self._t = pair
        self.shape = (pair.shape[0], lp, lp, pair.shape[3])
        self.ndim = 4

    def __getattr__(self, name):
        return getattr(self._t, name)

    def __getitem__(self, key):  # ``_one_chunk``'s batch slice, kept a shape view
        return _PaddedShape(self._t[key], self.shape[1])

    def is_contiguous(self) -> bool:
        return True


def training_pad(length: int, granule: int = TRAINING_GRANULE) -> int:
    """The length a training call of ``length`` tokens runs at: the next multiple of ``granule`` (``training_granule``; at least one 128 tile).

    The granule is the kernels' flat-row tiling, not a safety margin: every training kernel walks the pair token-flat (rows
    ``(b, i, j)``) in tiles of 64 rows (the native D64 / D128 B1 / B2 / B7) or 128 (the B200-style port's output and backward tiles),
    a tile may not straddle a pair row, and the native D128 path picks its tiles from per-length buckets built for multiples of 128.
    The D256 port refuses a shorter granule inside the launcher ("L a multiple of 128"; its odd lengths take the key-axis row-padded
    form, ``update_rowpadded``). The one-direction D128 native path takes 64 (``training_granule``): the 2026-12-14 refusal was the
    launcher's own ``n % 128`` check (``h100_single.Plan``), and with that check at 64 every kernel is exact at a multiple of 64
    (2026-12-23: L192 / 320 bit-identical to the 256 / 384 padded runs).
    """
    return max(-(-length // granule) * granule, TRAINING_GRANULE)


def training_pad_serves(module, pair: torch.Tensor, *, bidirectional: bool) -> int | None:
    """The padded length a training call at this pair's L would run at (``None``: L is already a multiple of the granule, or the
    padded shape is not served either)."""
    if pair.ndim != 4 or pair.shape[1] != pair.shape[2]:
        return None
    length = pair.shape[1]
    lp = training_pad(length, training_granule(module, pair))
    if lp == length:
        return None
    view = _PaddedShape(pair, lp)
    ok = serves(module, view) if bidirectional else serves_single(module, view)
    return lp if ok else None


#: Row-padded training (D256, one direction, one sample; ``update_rowpadded``): a length that is not a multiple of the granule pads
#: the KEY axis only, to ``[1, R, Lp, D]`` (R the rows rounded up to even, Lp the next multiple of ``TRAINING_GRANULE``), so it costs
#: R x Lp and not Lp x Lp. False: every such length runs padded on both axes (``update_padded``'s square form).
ROWPAD_TRAINING = True
#: The row-padded form reads and writes the UNPADDED pair (``kernels/trimul_inproj/cuda/h100_b200style_unpad``: masked-tail K1 / K3 and
#: gate / LN_in backward rows; no pad / cut copies, bit-identical outputs). False: the four pad / cut copies around the padded kernels.
ROWPAD_UNPADDED = True
#: An unmasked unpadded row-padded call shares one token mask (and its pair-mask planes) per (L, Lp) instead of building them per call.
FROZEN_FORMS_KEEP = True
#: A masked unpadded row-padded call shares the padded token mask (and the backward's pair-mask plane) of one mask tensor: built once per capture
#: (``kernels._capture.shared_form``, keyed on the mask's storage / version) instead of by every block call. False: one per call.
SHARED_KEEP = FROZEN_FORMS_KEEP and _sw.ENV.get("FJ_TM_SHARED_KEEP", "1") != "0"


def _unpad_rows(length):
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style import unpad_rows

    return unpad_rows(length)


def rowpad_training_serves(module, pair: torch.Tensor, *, bidirectional: bool) -> int | None:
    """The padded key length ``Lp`` of the row-padded training form for this call, else ``None`` (the square padding serves it, or
    nothing does). One sample, one direction, d_pair = d_hidden = 256 bf16, L not a multiple of the granule, the port's contract at Lp."""
    if not ROWPAD_TRAINING or bidirectional or not hasattr(module, "outgoing"):
        return None
    if pair.ndim != 4 or pair.shape[0] != 1 or pair.shape[1] != pair.shape[2] or pair.shape[-1] != 256 or module.d_hidden != 256:
        return None
    length = pair.shape[1]
    lp = training_pad(length)
    rows = _unpad_rows(length)
    if lp == length or rows > 0.9 * lp or length < 16:   # (measured: no gain from R x Lp planes past R = 0.9 Lp, L250 +4 % device time)
        return None
    view = _PaddedShape(pair, lp)
    return lp if _b200style_serves(module, view, rect=True) and _hidden_ok(module, pair) else None


#: Row-padded training of the one-direction D128 native path (``update_rowpadded_d128``): a pair of L rows (L not a multiple of 64: a caller's tight
#: extent) runs as the plane [1, L, Lp, 128] (L rows of Lp key tokens, Lp the next multiple of 64) -- L x Lp tokens through K1 / save-K3 / B1 / B7 and a
#: contraction over the real L x L block -- where the square padding runs Lp x Lp (``update_padded``). False: the square padding.
ROWPAD_D128 = _sw.ENV.get("FJE_TRIMUL_ROWPAD_D128", "0") == "1"   # measurement switch; the shared tight-extent callers set the flag
#: The plane is used from this many rows below the square padding: at L / Lp above it the two extra copies (pad and cut) cost what the rows save.
ROWPAD_D128_MAX_FILL = 0.9
#: The plane's row count is the real rows rounded up to this.
ROWPAD_D128_ROWS = 8
#: The plane runs COPY-FREE (``h100_single.single_trimul_unpad``: K1 / save-K3 / B1 / B7 read and write the UNPADDED pair through maps over the real extents --
#: no pad copy, no cut copy): then the plane also serves a length whose rows reach Lp (``ROWPAD_D128_UNPAD_MAX_FILL``). False: the padded-plane form below (two copies).
ROWPAD_D128_UNPAD = _sw.ENV.get("FJE_TRIMUL_ROWPAD_D128_UNPAD", "1") != "0"
ROWPAD_D128_UNPAD_MAX_FILL = 1.0


@contextlib.contextmanager
def rowpad_d128_scope(on: bool = True):
    """Run the block with the D128 row-padded training form ``on`` (``FJE_TRIMUL_ROWPAD_D128``, scoped; the default stays OFF: judged routes). The flag is read at
    TRACE time (``rowpad_d128_serves``), so a graph captured inside the block keeps the route -- the scope a caller whose pair extent is tight inside the 64 bucket
    (the Boltz-family design connector) opens around its captures."""
    global ROWPAD_D128
    old = ROWPAD_D128
    ROWPAD_D128 = bool(on)
    try:
        with _sw.override(FJE_TRIMUL_ROWPAD_D128="1" if on else "0"):
            yield
    finally:
        ROWPAD_D128 = old
#: True (``FJE_TRIMUL_ROWPAD_AF2=0`` switches it off, set before a graph is captured): AlphaFold 2's biased training call (``af2_update_padded``) of a length that is not a multiple of 64 (a caller's
#: tight extent) runs on the same copy-free row-padded plane (``af2_update_rowpadded``: R x Lp tokens, no pad / cut copies; bit-identical to the square padding) instead of the square padding.
ROWPAD_AF2 = _sw.ENV.get("FJE_TRIMUL_ROWPAD_AF2", "1") != "0"
_D128_FORMS = {}


def _d128_forms(device, length, lp, rows, mask, ds_extra=0):
    """The plane's pair mask [R, Lp] (bf16) and dropout scale [Lp, 128] (ones): shared across calls for an unmasked pair (outside a graph capture)."""
    key = (device, length, lp, rows, ds_extra)
    if mask is None and key in _D128_FORMS:
        return _D128_FORMS[key]

    def build():
        keep = torch.zeros(1, lp, dtype=torch.bool, device=device)
        keep[:, :length] = True if mask is None else mask
        return ((keep[:, :rows, None] & keep[:, None, :]).reshape(rows, lp).to(torch.bfloat16), torch.ones((lp + ds_extra, 128), dtype=torch.bfloat16, device=device))

    if mask is not None and mask.dtype == torch.bool and mask.shape == (1, length):
        # a masked call (the design step hands one mask to its N blocks): the plane mask is built once per capture, not per block call
        from foldjet_engine.kernels._capture import shared_form

        return shared_form(("trimul_d128_forms", length, lp, rows, ds_extra), (mask,), build)
    forms = build()
    if mask is None and not torch.cuda.is_current_stream_capturing():
        _D128_FORMS[key] = forms
    return forms


def rowpad_d128_serves(module, pair: torch.Tensor, *, bidirectional: bool, enabled: bool | None = None) -> int | None:
    """The padded key length of the D128 row-padded form for this call, else ``None`` (the square padding serves it, or nothing does).
    One sample, one direction, d_pair = d_hidden = 128 bf16, L not a multiple of 64, the native contract at Lp."""
    if not (ROWPAD_D128 if enabled is None else enabled) or bidirectional or not hasattr(module, "outgoing") or getattr(module, "d_hidden", 0) != 128:
        return None
    if pair.ndim != 4 or pair.shape[0] != 1 or pair.shape[1] != pair.shape[2] or pair.shape[-1] != 128 or pair.dtype != torch.bfloat16:
        return None
    length = pair.shape[1]
    lp = training_pad(length, training_granule(module, pair))
    if lp == length or length < 16 or -(-length // ROWPAD_D128_ROWS) * ROWPAD_D128_ROWS > (ROWPAD_D128_UNPAD_MAX_FILL if ROWPAD_D128_UNPAD else ROWPAD_D128_MAX_FILL) * lp or training_granule(module, pair) != 64:
        return None
    return lp if serves_single(module, _PaddedShape(pair, lp)) else None


def update_flat_d128(module, pair, mask) -> torch.Tensor:
    """``update`` of the D128 one-direction block at L % 16 == 0 on the pair's OWN L x L tokens (no key padding, no plane): B1 / B7 tile the L^2 token-flat
    plane in 64-token tiles that may straddle a pair row (L^2 / 64 tiles: L240 900 tiles = 6.8 waves of 132 CTAs, where the R x Lp plane of the row-padded form
    runs 960 = 7.3 waves, both 8), K1 / save-K3 take the partial last key tile through their tensor maps, the contractions run square at L.
    Dropout 0 only (the dropout scale is ones, [L + 64, 128]: a straddling tile's B1 reads scale rows past L, all ones)."""
    from foldjet_engine.kernels.integrations.token_dit_train import _native_caller_output
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import single_trimul

    length = pair.shape[1]
    pair_mask, ones = _d128_forms(pair.device, length, length, length, mask, ds_extra=64)
    out = single_trimul(
        module.outgoing,
        pair.contiguous(),
        *(w if w.dtype in (torch.bfloat16, torch.float32) else w.to(pair.dtype).contiguous() for w in (module.to_left.weight, module.to_left_gate.weight, module.to_right.weight, module.to_right_gate.weight, module.to_gate.weight, module.to_out.weight)),
        module.ln_pair.weight,
        module.ln_pair.bias,
        module.ln_out.weight,
        module.ln_out.bias,
        pair_mask,
        ones,
    )
    return _native_caller_output(out, pair, *module.parameters(), force=True)


def update_rowpadded_d128(module, pair, mask, lp: int) -> torch.Tensor:
    """``update`` of the D128 one-direction block on the key-axis-padded plane ``[1, L, Lp, 128]``: the padded key tokens masked out of
    every contraction (the exactness argument of ``update_padded``), the plane cut back to ``[1, L, L, 128]``. Dropout 0 only."""
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import flat_d128_on

    if pair.shape[1] % 16 == 0 and pair.shape[1] >= 128 and flat_d128_on():
        return update_flat_d128(module, pair, mask)
    import torch.nn.functional as F

    from foldjet_engine.kernels.integrations.token_dit_train import _native_caller_output
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import single_trimul

    length = pair.shape[1]
    rows = -(-length // ROWPAD_D128_ROWS) * ROWPAD_D128_ROWS  # whole 8-row groups: the plane contractions need aligned dimensions (an odd R runs cuBLAS's align-1 kernels)
    if ROWPAD_D128_UNPAD:
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import single_trimul_unpad

        pair_mask, ones = _d128_forms(pair.device, length, lp, rows, mask)
        out = single_trimul_unpad(
            module.outgoing,
            pair.contiguous(),
            *(w if w.dtype in (torch.bfloat16, torch.float32) else w.to(pair.dtype).contiguous() for w in (module.to_left.weight, module.to_left_gate.weight, module.to_right.weight, module.to_right_gate.weight, module.to_gate.weight, module.to_out.weight)),
            module.ln_pair.weight,
            module.ln_pair.bias,
            module.ln_out.weight,
            module.ln_out.bias,
            pair_mask,
            ones,
        )
        return _native_caller_output(out, pair, *module.parameters(), force=True)
    x = F.pad(pair, (0, 0, 0, lp - length, 0, rows - length)).contiguous()
    keep = torch.zeros(1, lp, dtype=torch.bool, device=pair.device)
    keep[:, :length] = True if mask is None else mask
    pair_mask = (keep[:, :rows, None] & keep[:, None, :]).reshape(rows, lp).to(torch.bfloat16)
    weights = (
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
    )
    out = single_trimul(
        module.outgoing,
        x,
        *(w if w.dtype in (torch.bfloat16, torch.float32) else w.to(pair.dtype).contiguous() for w in weights),
        module.ln_pair.weight,
        module.ln_pair.bias,
        module.ln_out.weight,
        module.ln_out.bias,
        pair_mask,
        pair.new_ones((lp, 128)),
    )
    out = out[:, :length, :length].contiguous()
    return _native_caller_output(out, pair, *module.parameters(), force=True)


def update_rowpadded(module, pair, mask, lp: int) -> torch.Tensor:
    """``update`` on the key-axis-padded plane ``[1, R, Lp, D]``: the padded key tokens (and the one padded row of an odd length)
    masked out of every contraction, and cut off the result. Exact for the real block for ``update_padded``'s reasons; the work is R x Lp
    tokens and a contraction over the real R x R block, where the square padding does Lp x Lp and Lp^3."""
    import torch.nn.functional as F

    from foldjet_engine.kernels.integrations.token_dit_train import _native_caller_output

    length = pair.shape[1]
    if ROWPAD_UNPADDED:
        if mask is None and FROZEN_FORMS_KEEP:
            from foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style import keep_mask

            keep = keep_mask(pair.device, length, lp)
        elif SHARED_KEEP and mask is not None and mask.dtype == torch.bool and mask.shape == (1, length):
            # a masked call of the frozen route (the design step): the padded token mask of one mask tensor is built once per capture, not per
            # block call (fill + copy kernels); keyed on the mask's pointer / version, so every block handed the same mask shares it
            from foldjet_engine.kernels._capture import shared_form

            def _build_keep():
                k = torch.zeros(1, lp, dtype=torch.bool, device=pair.device)
                k[:, :length] = mask
                return k

            keep = shared_form(("trimul_keep", length, lp), (mask,), _build_keep)
        else:
            keep = torch.zeros(pair.shape[0], lp, dtype=torch.bool, device=pair.device)
            keep[:, :length] = True if mask is None else mask
        out = _b200style_update(module, pair.contiguous(), keep, None, False, unpad=True)
        return _native_caller_output(out, pair, *module.parameters(), force=True)
    rows = _unpad_rows(length)
    x = F.pad(pair, (0, 0, 0, lp - length, 0, rows - length)).contiguous()
    keep = torch.zeros(pair.shape[0], lp, dtype=torch.bool, device=pair.device)
    keep[:, :length] = True if mask is None else mask
    out = _b200style_update(module, x, keep, None, False)
    out = _native_caller_output(out, x, *module.parameters(), force=True)
    return out[:, :length, :length].contiguous()


def update_padded(module, pair, mask, dropscale, lp: int, *, bidirectional: bool) -> torch.Tensor:
    """``update`` at the padded length ``lp``: the pair zero-padded, the padded tokens masked out and the padded rows / columns cut
    off the result.

    Exact for the real block. A padded token's ``a`` / ``b`` are zeroed by the mask, so it adds nothing to a real pair's contraction;
    LN_in / LN_out are per (i, j) over channels, so a real entry's statistics are its own; and the cut puts a zero cotangent on every
    padded entry, so no input or parameter gradient sees one. The dropout scale is the caller's draw on the REAL pair (the reference's
    bits), zero-extended.
    """
    if dropscale is None and rowpad_training_serves(module, pair, bidirectional=bidirectional) == lp:
        return update_rowpadded(module, pair, mask, lp)
    if dropscale is None and rowpad_d128_serves(module, pair, bidirectional=bidirectional) == lp:
        return update_rowpadded_d128(module, pair, mask, lp)
    import torch.nn.functional as F

    length = pair.shape[1]
    x = F.pad(pair, (0, 0, 0, lp - length, 0, lp - length)).contiguous()
    keep = torch.zeros(pair.shape[0], lp, dtype=torch.bool, device=pair.device)
    keep[:, :length] = True if mask is None else mask
    ds = None if dropscale is None else F.pad(dropscale, (0, 0, 0, lp - length))
    return update(module, x, keep, ds, bidirectional=bidirectional)[:, :length, :length].contiguous()


def serves_single(module, pair: torch.Tensor) -> bool:
    """Qualified single-direction native training contract; inference is separate. B samples: one launch's chunk (``_plan``)."""
    one = _one_chunk(module, pair, False)
    return (
        (one.shape[-1] in SINGLE_TRAINING_WIDTHS or one.shape[-1] in _INFER_WIDTHS)
        and (
            one.shape[-1] != 512
            or _native_buckets_enabled(one)
            or _selected_native_training(module, one)
            or _b200style_serves(module, one)
        )
        and _serves_one(module, one)
    )


def _uni_wide_inference_ok(module, pair: torch.Tensor) -> bool:
    """Single-direction D512 at L384/768: LN + K1 + contraction + gate GEMM + folded K3."""
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_uni_wide_inference import (
        serves,
    )

    return serves(module, pair)


# --------------------------------------------------------------------------------------------- AlphaFold 2 (the four bias vectors)
#: The H100 widths whose K1 / K3 carry AlphaFold 2's per-channel constants (the ``_c1`` instantiations of ``tmn_sm90_unit.cuh``):
#: d_pair = d_hidden = 128, AlphaFold-Multimer's own evoformer width, and 64, its TEMPLATE PAIR STACK's.
AF2_WIDTHS = (64, 128)
#: The biased single-direction TRAINING widths.  128: ``h100_single`` (native K1, save-K3, B1, B7).  64: ``h100_uni_d64_b200gate``
#: (the packaged K1, ``save_k3_d64``, B1 / B2 / finish) -- a different kernel family, with its own ``_c1`` members.
AF2_TRAINING_WIDTHS = (64, 128)


def af2_bias(module):
    """The four fp32 bias vectors of an AlphaFold 2 triangle multiplication in the kernels' order:

    ``(gate, projection)`` of the front, ``[2 d_hidden]`` each in plane-channel order (``[0, d_hidden)`` the left plane, the rest the
    right -- the halves the module already holds the way the direction needs them, :meth:`modules.triangle.TriangleMultiplicationAF2.
    load_af2_fused` having swapped them for the incoming direction), then ``(output gate, output projection)``, ``[d_pair]`` each.

    Cached per parameter version (``kernels._capture.param_forms``), as the weight casts are: the two concatenations do not run per call
    and a CUDA graph replays no copy."""
    from foldjet_engine.kernels import _capture

    leaves = (
        module.to_left_gate.bias,
        module.to_right_gate.bias,
        module.to_left.bias,
        module.to_right.bias,
        module.to_gate.bias,
        module.to_out.bias,
    )

    def build():
        one = lambda t: torch.cat((t.detach().to(torch.float32),))  # always its own storage: never an alias of the parameter
        two = lambda a, b: torch.cat((a.detach().to(torch.float32), b.detach().to(torch.float32)))
        return [two(leaves[0], leaves[1]), two(leaves[2], leaves[3]), one(leaves[4]), one(leaves[5])]

    return _capture.param_forms(("trimul_h100_af2_bias",), leaves, build, capture_reads_eager=True)


def af2_serves_inference(module, pair: torch.Tensor) -> bool:
    """The packaged K1 / K3 ``_c1`` contract for a biased single-direction call: AlphaFold-Multimer's own width, one chunk's batch, and
    everything ``_serves_inference_one`` asks of the bias-free call.

    The biased call always takes the PACKAGED K1 / K3, never the two paths ``_update_inference_body`` prefers at long L (the port's
    row-padded form and its folded K3 at ``ROWPAD_FROM``, the B200-style port at D256+): neither carries a per-channel constant. The
    packaged tile table serves every length, so this costs speed at long L, not a route. B samples need L % 8 == 0 (K1 / K3 stack the
    samples along the slow token axis without a pad)."""
    if pair.ndim != 4 or pair.shape[-1] not in AF2_WIDTHS or module.d_hidden != pair.shape[-1]:
        return False
    if not (MIN_INFERENCE_LENGTH <= pair.shape[1] <= MAX_TRAINING_LENGTH):
        return False
    if pair.shape[0] > 1 and pair.shape[1] % 8:
        return False
    return _serves_inference_one(module, _one_chunk(module, pair, True), bidirectional=False)


def af2_update_inference(module, pair, mask, residual=True):
    """``update_inference`` for the biased single direction: the packaged K1 / K3 with the four bias vectors appended to the weight
    list (``h100_inference._run_inference`` reads positions 10..13)."""
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import cast_weights
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_inference import inference, inference_update

    chunk, _ = _plan(module, pair, True)
    if chunk < pair.shape[0]:
        out = torch.empty_like(pair)
        start = 0
        for size in _split(pair.shape[0], chunk):
            stop = start + size
            out[start:stop] = af2_update_inference(module, pair[start:stop], None if mask is None else mask[start:stop], residual)
            start = stop
        return out
    bsz, n = pair.shape[0], pair.shape[1]
    token = None if mask is None else mask.reshape(bsz * n)
    if token is not None and token.dtype != torch.bool:
        token = token != 0
    from foldjet_engine.kernels import _capture

    matrix_leaves = (
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
    )
    # fp32 masters under bf16 activations: the casts are made once per parameter version, not per call (as ``_update_inference_body``)
    if all(w.dtype == pair.dtype for w in matrix_leaves):
        matrices = cast_weights(matrix_leaves)
    else:
        matrices = _capture.param_forms(
            ("trimul_h100_inference_weights", "pack", pair.dtype),
            matrix_leaves,
            lambda: cast_weights(matrix_leaves),
            capture_reads_eager=True,
        )
    weights = [
        *matrices,
        module.ln_pair.weight.float().contiguous(),
        module.ln_pair.bias.float().contiguous(),
        module.ln_out.weight.float().contiguous(),
        module.ln_out.bias.float().contiguous(),
        *af2_bias(module),
    ]
    call = inference if residual else inference_update
    return call(pair, weights, token, 1 if module.outgoing else 2, module.ln_pair.eps)


def af2_serves_training(module, pair: torch.Tensor) -> bool:
    """The biased single-direction training contract: ``serves_single`` of one chunk's batch at an AlphaFold 2 width.

    D128 is ``h100_single``'s ``_c1`` K1 / save-K3 / B1 / B7; D64 (the template pair stack) is ``h100_uni_d64_b200gate``'s ``_c1``
    packaged K1 / save-K3 / B1 / B2 / finish.  The D64 preparation builds its fp32 pair mask from ONE sample's tokens, so the biased
    D64 call takes B = 1 (every AlphaFold 2 caller of that width does; a larger batch keeps the pytorch reference)."""
    if pair.ndim != 4 or pair.shape[-1] not in AF2_TRAINING_WIDTHS or module.d_hidden != pair.shape[-1]:
        return False
    if pair.shape[-1] == 64 and pair.shape[0] != 1:
        return False
    return serves_single(module, pair)


def af2_training_pad_serves(module, pair: torch.Tensor) -> int | None:
    """The padded length a biased training call at this L would run at (None: already a multiple of the granule, or not served)."""
    if pair.ndim != 4 or pair.shape[1] != pair.shape[2] or pair.shape[-1] not in AF2_WIDTHS:
        return None
    lp = training_pad(pair.shape[1], training_granule(module, pair))
    if lp == pair.shape[1]:
        return None
    return lp if af2_serves_training(module, _PaddedShape(pair, lp)) else None


def af2_update(module, pair, mask, dropscale, residual=True):
    """The biased single-direction D128 training update (K1 + contraction + save-K3 forward; B1 + contractions + B7 backward), the four
    bias vectors as autograd leaves of their own."""
    chunk, _ = _plan(module, pair, False)
    if chunk < pair.shape[0]:
        parts = []
        start = 0
        for size in _split(pair.shape[0], chunk):
            stop = start + size
            parts.append(
                af2_update(
                    module,
                    pair[start:stop],
                    None if mask is None else mask[start:stop],
                    None if dropscale is None else dropscale[start:stop],
                    residual,
                )
            )
            start = stop
        return torch.cat(parts)
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import owned_training_mask, training_unit_scale
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import preserve_training

    n, d = pair.shape[1], pair.shape[-1]
    rows = pair.shape[0] * n
    # The single-direction D128 kernels read a bf16 pair mask [B n, n] and a dropout scale [B n, d], as ``_update`` builds them.
    preserve = preserve_training(d) or _selected_native_training(module, pair)
    if d == 64 and _native_training_enabled():
        # D64, exactly as ``_update``: the token mask stays compact and the fused preparation inside the kernel family builds the
        # owned fp32 pair mask, with no intermediate bf16 square.
        pair_mask = torch.empty(0, device=pair.device, dtype=torch.bool) if mask is None else mask
    elif preserve:
        with torch.no_grad():
            pair_mask = owned_training_mask(pair, mask)
    elif mask is None:
        pair_mask = torch.ones((rows, n), device=pair.device, dtype=torch.bfloat16)
    else:
        pm = (mask.unsqueeze(-1) & mask.unsqueeze(-2)) if mask.ndim == 2 else mask
        pair_mask = pm.to(torch.bfloat16).contiguous()
    if dropscale is None and (preserve or (d == 64 and _native_training_enabled())):
        scale = training_unit_scale(pair)
    else:
        scale = pair.new_ones((rows, d)) if dropscale is None else dropscale.reshape(rows, d).contiguous()
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_runtime import preserved_d64_context

    with preserved_d64_context(_selected_d64_training(module, pair)):
        out = _af2_single(module, pair, pair_mask, scale, residual)
    if (
        _native_buckets_enabled(pair)
        or _selected_native_training(module, pair)
        or _selected_d64_training(module, pair)
        or (d == 64 and _native_training_enabled())
    ):
        from foldjet_engine.kernels.integrations.token_dit_train import _native_caller_output

        out = _native_caller_output(out, pair, *module.parameters(), force=True)
    return out


def _af2_single(module, pair, pair_mask, scale, residual=True):
    if pair.shape[-1] == 64:
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_uni_d64_b200gate import single_trimul_af2
    else:
        from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import single_trimul_af2

    return single_trimul_af2(
        module.outgoing,
        pair,
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
        module.ln_pair.weight,
        module.ln_pair.bias,
        module.ln_out.weight,
        module.ln_out.bias,
        module.to_left.bias,
        module.to_left_gate.bias,
        module.to_right.bias,
        module.to_right_gate.bias,
        module.to_gate.bias,
        module.to_out.bias,
        pair_mask,
        scale,
        residual=residual,
    )


def af2_update_rowpadded(module, pair, mask, lp: int, residual=True, dropscale=None) -> torch.Tensor:
    """``af2_update`` on the copy-free row-padded plane (``update_rowpadded_d128`` with AlphaFold 2's six bias parameters): the pair stays [1, L, L, 128],
    K1 / save-K3 / B1 / B7 tile the R x Lp plane (R = L rounded up to 8 rows, Lp the next multiple of 64) through maps over the real extents, the contraction runs
    on the real R x R block; the padded tokens are masked out of every contraction. ``dropscale`` (the row dropout scale [1, 1, L, 128]): zero-extended to the Lp key rows, as the square padding extends it.
    """
    from foldjet_engine.kernels.integrations.token_dit_train import _native_caller_output
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_single import single_trimul_af2_unpad

    length = pair.shape[1]
    rows = -(-length // ROWPAD_D128_ROWS) * ROWPAD_D128_ROWS
    pair_mask, ones = _d128_forms(pair.device, length, lp, rows, mask)
    if dropscale is not None:
        import torch.nn.functional as F

        ones = F.pad(dropscale.reshape(length, 128), (0, 0, 0, lp - length))
    out = single_trimul_af2_unpad(
        module.outgoing,
        pair.contiguous(),
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
        module.ln_pair.weight,
        module.ln_pair.bias,
        module.ln_out.weight,
        module.ln_out.bias,
        module.to_left.bias,
        module.to_left_gate.bias,
        module.to_right.bias,
        module.to_right_gate.bias,
        module.to_gate.bias,
        module.to_out.bias,
        pair_mask,
        ones,
        residual=residual,
    )
    return _native_caller_output(out, pair, *module.parameters(), force=True)


def af2_update_padded(module, pair, mask, dropscale, lp: int, residual=True):
    """``af2_update`` at the padded length ``lp``, the padded tokens masked out and the padded rows / columns cut off -- exactly as
    ``update_padded`` does for the bias-free call, and exact for the real block for the same reasons."""
    if rowpad_d128_serves(module, pair, bidirectional=False, enabled=ROWPAD_AF2) == lp:
        return af2_update_rowpadded(module, pair, mask, lp, residual, dropscale)
    import torch.nn.functional as F

    length = pair.shape[1]
    x = F.pad(pair, (0, 0, 0, lp - length, 0, lp - length)).contiguous()
    keep = torch.zeros(pair.shape[0], lp, dtype=torch.bool, device=pair.device)
    keep[:, :length] = True if mask is None else mask
    ds = None if dropscale is None else F.pad(dropscale, (0, 0, 0, lp - length))
    return af2_update(module, x, keep, ds, residual)[:, :length, :length].contiguous()


def af2_route(module, pair, mask, dropout_p, residual=True):
    """``("infer" | "train", None)`` for ``TriangleMultiplicationAF2``'s cuda backend, else ``(None, reason)``. The biased kernels are
    H100 sm_90a, bf16, d_pair = d_hidden = 128 or 64.

    ``residual=False`` asks for the block's UPDATE instead of ``pair + update``: the same routes, through the ``_c1u`` members
    (K3's ``_u`` for inference, the save-K3's for the training forward, B7's / B2's for ``dx``)."""
    if not pair.is_cuda:
        return None, "the kernels run on CUDA tensors only"
    if torch.cuda.get_device_capability(pair.device) != (9, 0):
        return None, "the AlphaFold 2 TriMul bias kernels are the H100 (sm_90a) K1 / K3 and B1 / B7"
    if pair.dtype != torch.bfloat16:
        return None, f"dtype {pair.dtype}: the H100 TriMul kernels are bf16 only (no fp32 TriMul, by policy)"
    if pair.dim() != 4 or pair.shape[1] != pair.shape[2]:
        return None, f"pair must be [B, L, L, d_pair], got {tuple(pair.shape)}"
    if mask is not None and (mask.dtype != torch.bool or tuple(mask.shape) != tuple(pair.shape[:2])):
        return None, "mask must be a bool [B, L] residue mask"
    if pair.shape[-1] not in AF2_WIDTHS or module.d_hidden != pair.shape[-1]:
        return None, (
            f"d_pair {pair.shape[-1]}, d_hidden {module.d_hidden}: the AlphaFold 2 bias kernels serve d_pair = d_hidden = "
            + " / ".join(str(w) for w in AF2_WIDTHS)
        )
    if any(p.dtype != torch.float32 for p in (module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight, module.ln_out.bias)):
        return None, "the H100 TriMul kernels take an fp32 LayerNorm affine"
    dropout_p = module.p_drop if dropout_p is None else dropout_p
    live_drop = bool(dropout_p) and dropout_p > 0.0 and module.training
    if not torch.is_grad_enabled() and not live_drop and af2_serves_inference(module, pair):
        return "infer", None
    if af2_serves_training(module, pair):
        return "train", None
    if af2_training_pad_serves(module, pair) is not None:
        return "train_padded", None
    return None, (
        f"L {pair.shape[1]}, grad {torch.is_grad_enabled()}, dropout {live_drop}: outside the AlphaFold 2 H100 TriMul contract "
        "(trimul_h100.af2_serves_inference / af2_serves_training)"
    )


def af2_forward(module, pair, mask, dropout_p, residual=True):
    """``TriangleMultiplicationAF2._forward_cuda``: the residual output -- or, with ``residual=False``, the block's UPDATE alone --
    through the route ``af2_route`` chose."""
    route, why = af2_route(module, pair, mask, dropout_p, residual)
    if route is None:
        raise ValueError(why)
    if route == "infer":
        return af2_update_inference(module, pair, mask, residual)
    dropout_p = module.p_drop if dropout_p is None else dropout_p
    scale = dropout_scale(pair, dropout_p) if dropout_p and dropout_p > 0.0 and module.training else None
    if route == "train_padded":
        return af2_update_padded(module, pair, mask, scale, af2_training_pad_serves(module, pair), residual)
    return af2_update(module, pair, mask, scale, residual)


def dropout_scale(pair: torch.Tensor, p: float) -> torch.Tensor:
    """The row dropout scale [B, 1, L, D] of the training path (``modules.functional.dropout_scale(pair, p, 1)``, the reference's draw):
    one launch of the H100 Philox kernel (``kernels/triangle_attention/cuda/h100_triattn.drop_scale``: the same tensor, bit for bit, for
    the same generator state), the torch statements where that kernel does not take the call (not a BF16 square pair)."""
    from foldjet_engine.kernels.triangle_attention.cuda import h100_triattn
    from foldjet_engine.modules.functional import dropout_scale as reference

    if h100_triattn.drop_scale_serves(pair, p):
        return h100_triattn.drop_scale(pair, p, 1)
    return reference(pair, p, 1)


def serves_any_length(module, pair: torch.Tensor, mask: torch.Tensor | None) -> bool:
    """Whether an inference call of a one-direction module is ONE launch chain of the any-L K1 / contraction / K3 (``_rowpad_small``): the
    route whose K3 ``kernels/pair_block`` fuses with the triangle attention that follows."""
    return _rowpad_small(module, pair, mask, False) and _plan(module, pair, True)[0] >= pair.shape[0]


def any_length_leaves(module) -> list[torch.Tensor]:
    """The ten parameters of ``h100_b200style.contraction``'s leaves (after the pair), in its order."""
    mats = (module.to_left, module.to_left_gate, module.to_right, module.to_right_gate, module.to_gate, module.to_out)
    return [*(m.weight for m in mats), module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight, module.ln_out.bias]
# ------------------------------------------------------------------------------------------------------------ fp32 residual stream
# A caller that keeps its pair stream in fp32 (BoltzGen's / Boltz-2's trunk: bf16 matrices, fp32 residual) hands the single-direction
# update the pair as bf16 and adds the UPDATE back in fp32. The packaged K3's update-only member (``_u``, the residual add compiled out)
# rounds the update to its own magnitude instead of to ``ulp(|pair|)``: at a pair of rms 20 and an update of rms 0.1 that is the
# difference between 4e-4 and 4e-2 per block (docs/h100/trimul.md, "fp32 residual stream").
def update_only_refusal(module, pair: torch.Tensor) -> str | None:
    """Why :func:`update_only_inference` does not serve a bf16 ``pair`` (None: it does). Shapes / dtypes / flags only."""
    if not hasattr(module, "outgoing") or getattr(module, "projection_biases", False) or getattr(module, "divide_by_length", False):
        return "the update-only TriMul is the single-direction bias-free module's"
    if not pair.is_cuda or pair.dtype != torch.bfloat16 or not pair.is_contiguous():
        return "the update-only TriMul takes a contiguous bf16 pair on CUDA"
    if torch.cuda.get_device_capability(pair.device) != (9, 0):
        return "the update-only TriMul is the H100 K1 / K3 kernels' (no other architecture)"
    if pair.ndim != 4 or pair.shape[1] != pair.shape[2] or not MIN_INFERENCE_LENGTH <= pair.shape[1] <= MAX_TRAINING_LENGTH:
        return f"pair {tuple(pair.shape)}: a square [B, L, L, D] plane with L in [{MIN_INFERENCE_LENGTH}, {MAX_TRAINING_LENGTH}]"
    if pair.shape[-1] not in (64, 128) or module.d_hidden != pair.shape[-1]:
        return f"d_pair {pair.shape[-1]}, d_hidden {module.d_hidden}: the update-only TriMul is D64 / D128 with hidden = width"
    if pair.shape[0] > 1 and pair.shape[1] % 16:
        return "B > 1 needs L % 16 == 0"
    if not _batch_ok(pair, inference=True):
        return "batch outside the packaged K1 / K3 contract"
    if module.ln_pair.eps != 1e-5 or module.ln_out.eps != 1e-5:
        return "LayerNorm eps 1e-5 only"
    if any(p.dtype != torch.float32 for p in (module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight, module.ln_out.bias)):
        return "fp32 LayerNorm affine only"
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_infer_kernel as table

    entry = table.TILE_TABLE.get(("sm_90a", pair.shape[-1], pair.shape[-1], "b"))
    return None if entry and entry.get("k1") and entry.get("k3") else "no packaged K1 / K3 tile entry at this width"


def update_only_inference(module, pair, mask):
    """The single-direction TriMul update ``sigmoid(W_g x) * W_o LN_out(t)`` alone (bf16, no residual) of a bf16 ``pair``: the packaged
    K1, the contraction and K3's update-only member. ``mask``: bool ``[B, L]`` or None. Raises (never falls back to ``pair + update``)."""
    from foldjet_engine.kernels import _capture
    from foldjet_engine.kernels.trimul_inproj.cuda._h100_pack import cast_weights
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_inference import inference_update

    chunk, _ = _plan(module, pair, True)
    if chunk < pair.shape[0]:
        out = torch.empty_like(pair)
        start = 0
        for size in _split(pair.shape[0], chunk):
            stop = start + size
            out[start:stop] = update_only_inference(module, pair[start:stop], None if mask is None else mask[start:stop])
            start = stop
        return out
    bsz, n = pair.shape[0], pair.shape[1]
    token = None if mask is None else mask.reshape(bsz * n)
    if token is not None and token.dtype != torch.bool:
        token = token != 0
    leaves = (
        module.to_left.weight,
        module.to_left_gate.weight,
        module.to_right.weight,
        module.to_right_gate.weight,
        module.to_gate.weight,
        module.to_out.weight,
    )
    if all(w.dtype == pair.dtype for w in leaves):
        matrices = cast_weights(leaves)
    else:  # fp32 masters under bf16 activations: cast once per parameter version
        matrices = _capture.param_forms(
            ("trimul_h100_inference_weights", "pack", pair.dtype), leaves, lambda: cast_weights(leaves), capture_reads_eager=True
        )
    weights = [
        *matrices,
        module.ln_pair.weight.float().contiguous(),
        module.ln_pair.bias.float().contiguous(),
        module.ln_out.weight.float().contiguous(),
        module.ln_out.bias.float().contiguous(),
    ]
    return inference_update(pair, weights, token, 1 if module.outgoing else 2, module.ln_pair.eps)
