"""Training ops of the AlphaProtein-Novo denoiser (``train.cu``, extension ``apnovo_train_v1``): fused forward + backward ``torch.autograd.Function`` s
for the adaptive LayerNorm modulation (``sigmoid(s) * LN(x) + b``; the conditioning LayerNorm affine folded into the two projections), and a Dense layer whose bias gradient
is a deterministic column-sum kernel. fp32 CUDA tensors only (the callers check :func:`usable`); the GEMMs stay cuBLAS calls (the same ones as
``F.linear`` and its autograd), so only the elementwise / reduction kernels around them change.

Multi-arch SASS (sm80 / sm90 / sm100, no PTX), built by ``kernels/_prebuild`` (family ``apnovo_train``). One stream per process uses the column-sum
counters (training is one stream)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch
from torch import Tensor


@functools.lru_cache(maxsize=1)
def _ext():
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="apnovo_train_v1",
        sources=[str(Path(__file__).with_name("train.cu"))],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("80", "86", "90", "100")],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )


def usable(*tensors: Tensor) -> bool:
    """Whether the fused ops serve these tensors: fp32 CUDA on a card the multi-arch build covers (and not under ``torch.compile`` tracing)."""
    from foldjet_engine.kernels._device import card_supported

    if torch.compiler.is_compiling():
        return False
    t = tensors[0]
    return t.is_cuda and all(x.dtype == torch.float32 and x.is_cuda for x in tensors) and card_supported(t.device)


class _AdaMod(torch.autograd.Function):
    """``y = sigmoid(sb[:, :C]) * LN(x) + sb[:, C:]`` of ``x [R, C]``, ``sb [R, 2C]`` (LayerNorm without affine, eps 1e-5, two-pass variance)."""

    @staticmethod
    def forward(ctx, x: Tensor, sb: Tensor):
        y, st = _ext().ada_fwd(x, sb)
        ctx.save_for_backward(x, sb, st)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, sb, st = ctx.saved_tensors
        return tuple(_ext().ada_bwd(x, sb, st, dy.contiguous()))


def ada_mod(x: Tensor, sb: Tensor) -> Tensor:
    """``sigmoid(sb[..., :C]) * LN(x) + sb[..., C:]``."""
    c = x.shape[-1]
    return _AdaMod.apply(x.reshape(-1, c), sb.reshape(-1, 2 * c)).view(x.shape)


class _Fold(torch.autograd.Function):
    """The weights of ``LN(c) @ Weff + beff == (LN(c) * g + lb) @ [ws | wb] + [bs | 0]`` (the conditioning LayerNorm's affine folded into the scale and
    bias projections of an adaptive LayerNorm): ``Weff [K, 2C]``, ``beff [2C]``."""

    @staticmethod
    def forward(ctx, g: Tensor, lb: Tensor, ws: Tensor, wb: Tensor, bs: Tensor):
        ctx.save_for_backward(g, lb, ws, wb)
        return tuple(_ext().fold_fwd(g, lb, ws, wb, bs))

    @staticmethod
    def backward(ctx, dweff, dbeff):
        join_side()
        g, lb, ws, wb = ctx.saved_tensors
        return tuple(_ext().fold_bwd(g, lb, ws, wb, dweff.contiguous(), dbeff.contiguous()))


def fold_conditioning(g: Tensor, lb: Tensor, ws: Tensor, wb: Tensor, bs: Tensor) -> tuple[Tensor, Tensor]:
    return _Fold.apply(g, lb, ws, wb, bs)


def folded(c: int, k: int) -> bool:
    """Whether the folded modulation serves a conditioning width ``k`` and a channel ``c`` (the kernels' tiling: ``2c`` a multiple of 128)."""
    return c % 64 == 0 and k % 4 == 0 and c <= 1024


class _Side:
    """The side stream of a device and the weight-gradient work in flight on it. The weight and bias gradients of a Dense (GEMM + column sum) run on the side
    stream beside the input-gradient GEMM and the kernels between two Dense layers; ``wait`` makes the main stream wait for them. Called before the next
    Dense backward starts a new group (lag one layer), by the backward functions that read weight gradients (:class:`_BlockPrep`, :class:`_ModBank`,
    :class:`_Fold`), by :func:`optimizer_tail`, and as the end-of-backward callback (so any ``backward()`` returns with its gradients complete)."""

    streams: dict[int, torch.cuda.Stream] = {}  # noqa: RUF012
    event: torch.cuda.Event | None = None
    main: torch.cuda.Stream | None = None
    keep: list[Tensor] = []  # inputs / scratch the side stream still reads  # noqa: RUF012
    queued = False
    seen: set[int] = set()  # weights / biases whose gradient this backward already produced (a parameter used in more than one place)  # noqa: RUF012

    @classmethod
    def stream(cls, device: torch.device) -> torch.cuda.Stream:
        key = device.index if device.index is not None else torch.cuda.current_device()
        if key not in cls.streams:
            cls.streams[key] = torch.cuda.Stream(device=key)
        return cls.streams[key]

    @classmethod
    def wait(cls) -> None:
        if cls.event is not None:
            (cls.main or torch.cuda.current_stream()).wait_event(cls.event)
            cls.event = None
            cls.keep = []

    @classmethod
    def callback(cls) -> None:
        cls.wait()
        cls.queued = False
        cls.seen = set()

    @classmethod
    def arm(cls) -> None:
        """Every backward() ends with its gradients complete (and the used-parameter record cleared)."""
        if not cls.queued:
            cls.queued = True
            torch.autograd.Variable._execution_engine.queue_callback(cls.callback)

    @classmethod
    def first_use(cls, *keys: int | None) -> bool:
        """Whether none of these parameters has produced a gradient in this backward yet (and mark them). A parameter used twice receives two gradients that
        autograd adds on the main stream at once: the second must not be left in flight on the side stream."""
        cls.arm()
        keys = {k for k in keys if k is not None}
        fresh = not (keys & cls.seen)
        cls.seen |= keys
        return fresh


def join_side() -> None:
    """Make the current stream wait for the weight-gradient work of the side stream (:class:`_Side`)."""
    _Side.main = torch.cuda.current_stream()
    _Side.wait()


def _overlap() -> bool:
    """The A/B switch ``overlap`` of ``model._TRAIN_FUSE``."""
    from foldjet_engine.modules.apnovo.model import _TRAIN_FUSE

    return _TRAIN_FUSE["overlap"]


class _Dense(torch.autograd.Function):
    """``x @ w + bias`` with ``w [in, out]``: the cuBLAS calls of ``F.linear(x, w.t(), bias)`` and its backward, a contiguous weight gradient (autograd's
    transposed view is copied into ``.grad``) and the bias gradient by the column-sum kernel."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, bias: Tensor | None):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        ctx.bias_key = bias.data_ptr() if bias is not None else None
        return torch.nn.functional.linear(x, w.t(), bias)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        n = dy.shape[-1]
        dy2 = dy.reshape(-1, n)
        if not dy2.is_contiguous():
            dy2 = dy2.contiguous()
        want_db = ctx.has_bias and ctx.needs_input_grad[2]
        again = ctx.needs_input_grad[1] and not _Side.first_use(w.data_ptr(), ctx.bias_key if want_db else None)
        if again:
            join_side()  # a parameter used again: its first gradient (side stream) must be complete before the second is added to it; this one runs on this stream
        elif _overlap() and ctx.needs_input_grad[0] and ctx.needs_input_grad[1] and (not want_db or n % 4 == 0):
            return _Dense._overlapped(ctx, x, w, dy2, want_db)
        dx = dy2.mm(w.t()).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = x.reshape(-1, x.shape[-1]).t().mm(dy2) if ctx.needs_input_grad[1] else None
        db = None
        if want_db:
            db = _ext().colsum(dy2, 64 if dy2.shape[0] >= 1024 else 32) if n % 4 == 0 else dy2.sum(0)
        return dx, dw, db

    @staticmethod
    def _overlapped(ctx, x: Tensor, w: Tensor, dy2: Tensor, want_db: bool):
        """The weight gradient (and the bias gradient) on the side stream while the main stream computes the input gradient and runs on; the group before
        this one is joined first (:class:`_Side`)."""
        n = dy2.shape[1]
        x2 = x.reshape(-1, x.shape[-1])
        dw = torch.empty(w.shape, device=w.device, dtype=w.dtype)
        db = part = None
        chunk = 64 if dy2.shape[0] >= 1024 else 32
        if want_db:
            db = torch.empty(n, device=w.device, dtype=w.dtype)
            part = torch.empty((max(1, -(-dy2.shape[0] // chunk)), n), device=w.device, dtype=w.dtype)
        cur = torch.cuda.current_stream()
        _Side.main = cur
        _Side.wait()  # the previous group (its inputs are released once this wait is enqueued)
        side = _Side.stream(w.device)
        side.wait_stream(cur)  # dy, x are ready
        with torch.cuda.stream(side):
            torch.mm(x2.t(), dy2, out=dw)
            if want_db:
                _ext().colsum(dy2, chunk, db, part, True)
        _Side.event = torch.cuda.Event()
        _Side.event.record(side)
        _Side.keep = [x2, dy2, part]
        _Side.arm()
        return dy2.mm(w.t()).view(x.shape), dw, db


def dense(x: Tensor, w: Tensor, bias: Tensor | None) -> Tensor:
    return _Dense.apply(x, w, bias)


class _Attention(torch.autograd.Function):
    """Training attention (``attn_fwd`` / ``attn_bwd`` of ``train.cu``): ``softmax(scale * q.k + bias, keys masked) @ v`` in fp32 on the CUDA cores, the
    probabilities recomputed in the backward (only the row log-sum-exp is saved)."""

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None, mask: Tensor, scale: float):
        o, lse = _ext().attn_fwd(q, k, v, bias, mask, scale, _tc())
        ctx.save_for_backward(q, k, v, bias, mask, o, lse)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, dout):
        q, k, v, bias, mask, o, lse = ctx.saved_tensors
        dq, dk, dv, db = _ext().attn_bwd(q, k, v, bias, mask, o, lse, dout.contiguous(), ctx.scale, _tc())
        return dq, dk, dv, (db if bias is not None and ctx.needs_input_grad[3] else None), None, None


def _tc() -> bool:
    """Whether the attention backward runs on the tensor cores (3xTF32); the A/B switch ``attn_tc`` of ``model._TRAIN_FUSE``."""
    from foldjet_engine.modules.apnovo.model import _TRAIN_FUSE

    return _TRAIN_FUSE["attn_tc"]


def _dense(x: Tensor) -> bool:
    """Whether ``x`` covers its storage exactly once (any permutation of the dimensions)."""
    expected = 1
    for size, stride in sorted(zip(x.shape, x.stride(), strict=True), key=lambda p: p[1]):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


def attention_supported(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None) -> bool:
    """Whether the training attention kernel serves these operands: fp32 ``[B, T, H, 32]`` with (Lq, Lk) = (128, 128) and a bias, (32, 32) and a bias, or
    (128, 32) without."""
    if q.shape[-1] != 32 or (bias is not None) != (q.shape[1] == k.shape[1]) or (q.shape[1], k.shape[1]) not in ((128, 128), (32, 32), (128, 32)):
        return False
    for x in (q, k, v):
        if x.stride(-1) != 1 or x.stride(0) % 4 or x.stride(1) % 4 or x.stride(2) % 4 or x.data_ptr() % 16:
            return False
    return bias is None or _dense(bias)


def attention(q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None, mask: Tensor, scale: float) -> Tensor:
    """``[B, Lq, H, 32]`` attention output (see :func:`attention_supported`); ``mask [B, Lk]`` (valid where > 0)."""
    return _Attention.apply(q, k, v, bias, mask.to(torch.float32).contiguous(), scale)


def prebuild(target):
    """The build of the training kernels (kernels/_prebuild.py, family ``apnovo_train``): one multi-arch extension; fixed list (``_prebuild.FIXED_LISTS``)."""
    if target.arch in ("sm80", "sm86", "sm90", "sm100"):
        yield _ext


def optimizer_tail(
    params: list[Tensor], grads: list[Tensor], exp_avg: list[Tensor], exp_avg_sq: list[Tensor], ema: list[Tensor],
    step: Tensor, lr: Tensor, ema_w: Tensor, *, clip: float, betas: tuple[float, float], eps: float, weight_decay: float,
) -> Tensor:
    """Global gradient norm, clipping, the AdamW update and the EMA update (``ema += ema_w * (param - ema)``) in one pass over the parameters; the
    gradients are clipped in registers, not rewritten. ``step`` is the step counter, already incremented, of a representative parameter. Returns the
    norm (0-d). fp32 contiguous CUDA tensors, the bias-corrected AdamW of ``torch.optim.AdamW`` (decoupled decay, no amsgrad)."""
    join_side()  # the weight gradients of the side stream (normally joined already by the end-of-backward callback)
    out = _ext().opt_tail(params, grads, exp_avg, exp_avg_sq, ema, step, lr, ema_w, clip, betas[0], betas[1], eps, weight_decay)
    return out[0]


class _GatedAttention(torch.autograd.Function):
    """``softmax(scale * q.k + bias, keys masked) @ v * sigmoid(gate)`` straight on the projection outputs: ``qsrc`` holds q at column ``oq`` and the gate at
    ``og``, ``ksrc`` (None: ``qsrc`` itself, the self-attention ``[q | k | v | gate]``) holds k at ``ok`` and v at ``ov`` (``gattn_fwd`` / ``gattn_bwd``). The
    backward writes dq, dk, dv and dgate into the columns of one gradient tensor per source, so the split of the projection and the gate's sigmoid / multiply
    kernels (forward and backward) and the cat of the four gradients disappear."""

    @staticmethod
    def forward(ctx, qsrc: Tensor, ksrc: Tensor | None, bias: Tensor | None, mask: Tensor, scale: float, cols: tuple, heads: int):
        same = ksrc is None
        ks = qsrc if same else ksrc
        oq, og, ok, ov = cols
        avg, o, lse = _ext().gattn_fwd(qsrc, ks, oq, og, ok, ov, heads, bias, mask, scale, _tc())
        ctx.save_for_backward(qsrc, ks, bias, mask, o, lse)
        ctx.same, ctx.cols, ctx.heads, ctx.scale = same, cols, heads, scale
        return avg

    @staticmethod
    def backward(ctx, davg):
        qsrc, ks, bias, mask, o, lse = ctx.saved_tensors
        oq, og, ok, ov = ctx.cols
        dq, dk, db = _ext().gattn_bwd(qsrc, ks, ctx.same, oq, og, ok, ov, ctx.heads, bias, mask, o, lse, davg.contiguous(), ctx.scale, _tc())
        return dq, (None if ctx.same else dk), (db if bias is not None and ctx.needs_input_grad[2] else None), None, None, None, None


def gated_attention_supported(qsrc: Tensor, ksrc: Tensor | None, bias: Tensor | None, heads: int) -> bool:
    """Whether :func:`gated_attention` serves these operands: fp32 contiguous ``[B, T, C]`` sources, head dim 32, (Lq, Lk) = (128, 128) with a bias, (32, 32)
    with a bias or (128, 32) without."""
    ks = qsrc if ksrc is None else ksrc
    if (bias is not None) != (qsrc.shape[1] == ks.shape[1]) or (qsrc.shape[1], ks.shape[1]) not in ((128, 128), (32, 32), (128, 32)):
        return False
    return all(x.is_contiguous() and x.shape[-1] % 4 == 0 and x.data_ptr() % 16 == 0 for x in (qsrc, ks)) and (bias is None or _dense(bias))


def gated_attention(qsrc: Tensor, ksrc: Tensor | None, bias: Tensor | None, mask: Tensor, scale: float, cols: tuple[int, int, int, int], heads: int = 8) -> Tensor:
    """``[B, Lq, H, 32]`` gated attention output of the projection outputs (see :class:`_GatedAttention`; ``cols`` = (q, gate, k, v) column offsets)."""
    return _GatedAttention.apply(qsrc, ksrc, bias, mask.to(torch.float32).contiguous(), scale, cols, heads)


class _BlockPrep(torch.autograd.Function):
    """The weight preparation of one denoiser block in a few launches: the concatenations of the projection weights (``[q | k | v | gate]``, ``[q | gate]``,
    ``[k | v]``) and the folded conditioning weights of its adaptive LayerNorms, and (backward) the scatter of their gradients to the parameters' own
    contiguous gradient tensors (which autograd then hands over without a copy). ``plan`` = (cats, folds): ``cats`` entries ``(weight indices, bias indices
    or None)`` (a bias index None is a zero part), ``folds`` entries ``(g, lb, ws, wb, bs)`` indices into ``params``. Outputs per cat: the weight (and the
    bias when given), per fold: ``Weff`` and ``beff``."""

    @staticmethod
    def forward(ctx, plan, *params: Tensor):
        cats, folds = plan
        ext = _ext()
        dev = params[0].device.index
        outs: list[Tensor] = []
        copies: list[list[int]] = []
        for wi, bi in cats:
            rows = params[wi[0]].shape[0]
            widths = [params[i].shape[1] for i in wi]
            w = params[wi[0]].new_empty(rows, sum(widths))
            outs.append(w)
            off = 0
            for i, c in zip(wi, widths, strict=True):
                copies.append([params[i].data_ptr(), w.data_ptr() + 4 * off, rows, c, c, w.shape[1]])
                off += c
            if bi is not None:
                b = params[wi[0]].new_empty(sum(widths))
                outs.append(b)
                off = 0
                for i, c in zip(bi, widths, strict=True):
                    copies.append([0 if i is None else params[i].data_ptr(), b.data_ptr() + 4 * off, 1, c, c, c])
                    off += c
        jobs = []
        for g, lb, ws, wb, bs in folds:
            k, c = params[ws].shape
            weff, beff = params[ws].new_empty(k, 2 * c), params[ws].new_empty(2 * c)
            outs += [weff, beff]
            jobs.append([params[g].data_ptr(), params[lb].data_ptr(), params[ws].data_ptr(), params[wb].data_ptr(), params[bs].data_ptr(), weff.data_ptr(), beff.data_ptr()])
        ext.copy_many(copies, dev)
        if folds:
            k, c = params[folds[0][2]].shape
            ext.fold_many_fwd(jobs, k, c, dev)
        ctx.plan = plan
        ctx.save_for_backward(*params)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads: Tensor):
        join_side()
        cats, folds = ctx.plan
        params = ctx.saved_tensors
        ext = _ext()
        dev = params[0].device.index
        dparams: list[Tensor | None] = [None] * len(params)
        grads = [g.contiguous() for g in grads]
        copies: list[list[int]] = []
        pos = 0
        for wi, bi in cats:
            dw = grads[pos]
            pos += 1
            rows = params[wi[0]].shape[0]
            off = 0
            for i in wi:
                c = params[i].shape[1]
                dparams[i] = torch.empty_like(params[i])
                copies.append([dw.data_ptr() + 4 * off, dparams[i].data_ptr(), rows, c, dw.shape[1], c])
                off += c
            if bi is not None:
                db = grads[pos]
                pos += 1
                off = 0
                for i, wj in zip(bi, wi, strict=True):
                    c = params[wj].shape[1]
                    if i is not None:
                        dparams[i] = torch.empty_like(params[i])
                        copies.append([db.data_ptr() + 4 * off, dparams[i].data_ptr(), 1, c, c, c])
                    off += c
        jobs = []
        for g, lb, ws, wb, bs in folds:
            dweff, dbeff = grads[pos], grads[pos + 1]
            pos += 2
            for i in (g, lb, ws, wb, bs):
                dparams[i] = torch.empty_like(params[i])
            jobs.append([params[g].data_ptr(), params[lb].data_ptr(), params[ws].data_ptr(), params[wb].data_ptr(), dweff.data_ptr(), dbeff.data_ptr(),
                         dparams[g].data_ptr(), dparams[lb].data_ptr(), dparams[ws].data_ptr(), dparams[wb].data_ptr(), dparams[bs].data_ptr()])
        if copies:
            ext.copy_many(copies, dev)
        if folds:
            k, c = params[folds[0][2]].shape
            ext.fold_many_bwd(jobs, k, c, dev)
        return (None, *dparams)


def block_prep(plan: tuple, params: list[Tensor]) -> tuple[Tensor, ...]:
    """Run :class:`_BlockPrep` (see there for the plan)."""
    return _BlockPrep.apply(plan, *params)


class ModBank:
    """The shared state of one bank of folded modulations (:func:`mod_bank`): ``n`` adaptive-LayerNorm modulations ``[R, 2C]`` of one conditioning, produced by
    one batched GEMM. ``beff [n, 2C]`` (the folded biases, added inside the LayerNorm kernels), ``dbuf [n, R, 2C]`` (the modulation gradients: every adaptive
    LayerNorm backward writes its own slice, so the bank's backward needs no gather)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.beff: Tensor | None = None
        self.dbuf: Tensor | None = None
        self.used: set[int] = set()  # slots handed out by ada_mod_bank (a slot used twice cannot share one gradient buffer)

    def dsb(self, i: int, like: Tensor) -> Tensor:
        if self.dbuf is None:
            self.dbuf = torch.empty((self.n, *like.shape), device=like.device, dtype=like.dtype)
        return self.dbuf[i]


class _BankedAdaMod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, sb: Tensor, bank: ModBank, idx: int, stash: ResStash | None = None):
        beff = bank.beff[idx]  # type: ignore[index]
        y, st = _ext().ada_fwd(x, sb, beff)
        ctx.save_for_backward(x, sb, st)
        ctx.bank, ctx.idx, ctx.stash = bank, idx, stash
        return y

    @staticmethod
    def backward(ctx, dy):
        x, sb, st = ctx.saved_tensors
        bank, idx = ctx.bank, ctx.idx
        res = None
        if ctx.stash is not None:
            res, ctx.stash.g = ctx.stash.g, None
            if res is None:
                raise RuntimeError("residual gradient missing: the add of this adaptive LayerNorm input did not run its backward first")
        dx, dsb = _ext().ada_bwd(x, sb, st, dy.contiguous(), bank.beff[idx], bank.dsb(idx, sb), res)
        return dx, dsb, None, None, None


class _TakeStash(torch.autograd.Function):
    """Identity whose backward adds the residual gradient of a stash (for an adaptive LayerNorm that cannot add it inside its kernel)."""

    @staticmethod
    def forward(ctx, x: Tensor, stash: ResStash):
        ctx.stash = stash
        return x.view_as(x)

    @staticmethod
    def backward(ctx, dx):
        res, ctx.stash.g = ctx.stash.g, None
        if res is None:
            raise RuntimeError("residual gradient missing: the add of this adaptive LayerNorm input did not run its backward first")
        return dx + res.view_as(dx), None


def ada_mod_bank(x: Tensor, sb: Tensor, bank: ModBank, idx: int, stash: ResStash | None = None) -> Tensor:
    """:func:`ada_mod` of the ``idx``-th modulation of a bank (``sb`` without its folded bias, which the kernels add; the gradient lands in the bank's buffer)."""
    c = x.shape[-1]
    if idx in bank.used:  # the same modulation read again (a shared layer): its gradients add up through autograd, not through the slot's buffer
        xin = x if stash is None else _TakeStash.apply(x, stash)
        return _AdaMod.apply(xin.reshape(-1, c), sb.reshape(-1, 2 * c) + bank.beff[idx]).view(x.shape)
    bank.used.add(idx)
    return _BankedAdaMod.apply(x.reshape(-1, c), sb, bank, idx, stash).view(x.shape)


class _ModBank(torch.autograd.Function):
    """``sb_i = cond @ Weff_i`` (the bias ``beff_i`` is added by the LayerNorm kernels) for all ``n`` folded modulations of ``params`` (five tensors each: the
    conditioning LayerNorm's scale and bias, the scale / bias Dense weights, the scale bias): one batched GEMM with the shared conditioning (stride-0 batch)
    instead of ``n`` small ones, and in the backward one batched GEMM for every weight gradient and one for the conditioning gradient. The ``n`` outputs are
    the slices of one buffer; the gradients arrive as the slices of ``bank.dbuf`` (written by the LayerNorm backward kernels) and are used in place."""

    @staticmethod
    def forward(ctx, cond: Tensor, bank: ModBank, *params: Tensor):
        ext = _ext()
        n = bank.n
        k, c = params[2].shape
        dev = cond.device.index
        weff = cond.new_empty(n, k, 2 * c)
        beff = cond.new_empty(n, 2 * c)
        jobs = [[*(params[5 * i + j].data_ptr() for j in range(5)), weff[i].data_ptr(), beff[i].data_ptr()] for i in range(n)]
        for s in range(0, n, 32):
            ext.fold_many_fwd(jobs[s : s + 32], k, c, dev)
        sb = torch.bmm(cond.unsqueeze(0).expand(n, -1, -1), weff)
        bank.beff = beff
        ctx.save_for_backward(cond, weff, *params)
        ctx.bank = bank
        return tuple(sb.unbind(0))

    @staticmethod
    def backward(ctx, *grads: Tensor | None):
        join_side()
        cond, weff, *params = ctx.saved_tensors
        bank = ctx.bank
        n = bank.n
        k, c = params[2].shape
        dev = cond.device.index
        if bank.dbuf is None:
            bank.dbuf = cond.new_zeros(n, cond.shape[0], 2 * c)
        dall = bank.dbuf
        for i, g in enumerate(grads):  # normally the slices of dbuf already; anything else is copied in
            if g is None:
                dall[i].zero_()
            elif g.data_ptr() != dall[i].data_ptr():
                dall[i].copy_(g)
        dcond = torch.bmm(dall, weff.transpose(1, 2)).sum(0)
        dweff = torch.bmm(cond.t().unsqueeze(0).expand(n, -1, -1), dall)
        dbeff = dall.sum(1)
        dparams = [torch.empty_like(p) for p in params]
        jobs = [
            [*(params[5 * i + j].data_ptr() for j in range(4)), dweff[i].data_ptr(), dbeff[i].data_ptr(), *(dparams[5 * i + j].data_ptr() for j in range(5))]
            for i in range(n)
        ]
        ext = _ext()
        for s in range(0, n, 32):
            ext.fold_many_bwd(jobs[s : s + 32], k, c, dev)
        bank.dbuf = None
        return (dcond, None, *dparams)


def mod_bank(cond: Tensor, params: list[Tensor]) -> tuple[ModBank, tuple[Tensor, ...]]:
    """The folded modulations of ``len(params) // 5`` adaptive LayerNorms of the conditioning ``cond [R, K]`` (:class:`_ModBank`)."""
    bank = ModBank(len(params) // 5)
    return bank, _ModBank.apply(cond, bank, *params)


class _LayerNorm(torch.autograd.Function):
    """``F.layer_norm(x, (C,), scale, bias, 1e-5)`` of ``x [R, C]`` for a narrow ``C`` (``ln_fwd`` / ``ln_bwd``): several rows per warp, the gradient of the
    affine by per-block partials and a fixed-order column sum."""

    @staticmethod
    def forward(ctx, x: Tensor, scale: Tensor, bias: Tensor):
        y, st = _ext().ln_fwd(x, scale, bias)
        ctx.save_for_backward(x, scale, st)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, scale, st = ctx.saved_tensors
        dx, dgb = _ext().ln_bwd(x, scale, st, dy.contiguous())
        c = x.shape[1]
        return dx, dgb[:c], dgb[c:]


def layer_norm_supported(x: Tensor, scale: Tensor | None, bias: Tensor | None) -> bool:
    """Whether :func:`layer_norm` serves ``x`` (fp32, contiguous, 16-byte aligned, ``C`` a multiple of 4 up to 256) with this affine."""
    c = x.shape[-1]
    return (
        scale is not None
        and bias is not None
        and c % 4 == 0
        and c <= 256
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and scale.is_contiguous()
        and bias.is_contiguous()
        and scale.data_ptr() % 16 == 0
        and bias.data_ptr() % 16 == 0
    )


def layer_norm(x: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
    return _LayerNorm.apply(x.reshape(-1, x.shape[-1]), scale, bias).view(x.shape)


class _SwiGLU(torch.autograd.Function):
    """``silu(t[:, :n]) * t[:, n:]`` of ``t [R, 2n]``: one forward and one backward kernel (the gradient is written as the full ``[R, 2n]``)."""

    @staticmethod
    def forward(ctx, t: Tensor):
        ctx.save_for_backward(t)
        return _ext().swiglu_fwd(t)

    @staticmethod
    def backward(ctx, dy):
        (t,) = ctx.saved_tensors
        return _ext().swiglu_bwd(t, dy.contiguous())


def swiglu(t: Tensor) -> Tensor:
    """``silu(a) * b`` of the two halves of the last dimension (``2n`` a multiple of 8)."""
    return _SwiGLU.apply(t.reshape(-1, t.shape[-1])).view(*t.shape[:-1], t.shape[-1] // 2)


class ResStash:
    """Hand-over of a residual gradient: :func:`add_stash`'s backward leaves the gradient of its sum here, and the adaptive LayerNorm (``ada_mod_bank``) that reads the
    same summand adds it into its input gradient inside its kernel, so autograd's own accumulation kernel (read, read, write) disappears."""

    g: Tensor | None = None


class _AddStash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, act: Tensor, branch: Tensor, stash: ResStash):
        ctx.stash = stash
        return act + branch

    @staticmethod
    def backward(ctx, g):
        ctx.stash.g = g.reshape(-1, g.shape[-1]).contiguous()
        return None, g, None


def add_stash(act: Tensor, branch: Tensor, stash: ResStash) -> Tensor:
    """``act + branch`` whose backward gives the gradient to ``branch`` and hands it for ``act`` to ``stash`` (the adaptive LayerNorm of ``act`` adds it)."""
    return _AddStash.apply(act, branch, stash)
