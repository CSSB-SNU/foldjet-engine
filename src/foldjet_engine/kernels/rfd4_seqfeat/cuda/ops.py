"""RFD4-Proteina per-token feature rows and conditioning Transitions on H100 (``seqfeat.cu``): see the file header."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import torch

from foldjet_engine.kernels._grad_into import accumulate, fresh, target

_dir = Path(__file__).parent

#: segment kinds of ``seqfeat.cu``
DENSE, EMB, TIME, ONE = 0, 1, 2, 3


class Segments(NamedTuple):
    """The feature columns computed on the GPU: per segment its source (None for ONE), kind, first column, width, aux, div, f, g."""

    sources: list[torch.Tensor | None]
    kinds: list[int]
    columns: list[int]
    widths: list[int]
    aux: list[int]
    divs: list[int]
    fs: list[float]
    gs: list[float]


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name=f"rfd4_seqfeat_{arch}", sources=[str(_dir / "seqfeat.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_HALF_OPERATORS__",
                                                          "-U__CUDA_NO_HALF_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def supported(device: torch.device) -> str | None:
    """None when the kernels serve ``device``, else the reason."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in ((9, 0), (8, 6)):
        return "H100 (sm_90) or Ampere (sm_86) only"
    return None


def padded(k: int) -> int:
    return (k + 7) // 8 * 8


def _wgrad(param: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """a^T b (fp32) written into param.grad when it may be (_grad_into.fresh), else returned for accumulate()."""
    g = fresh(param)
    if g is None:
        return torch.mm(a.t(), b, out_dtype=torch.float32)
    torch.mm(a.t(), b, out_dtype=torch.float32, out=g)
    return None


def _emb_slot(table: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    """Where the gradient of an embedding table goes: (tensor, accumulate flag, returned?)."""
    g = fresh(table)
    if g is not None:
        return g, 0, False
    g = target(table)
    if g is not None:
        return g, 1, False
    return torch.empty_like(table, dtype=torch.float32), 0, True


class _Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, base, mask, idx, segs: Segments, kp: int, emb: tuple, *tables):  # noqa: ANN001, ANN205
        # emb: per table its (segment index, padding_idx); tables: the EMB segments' tables, in that order
        (wb,) = ext().cast_pad([weight.contiguous()], [kp])
        sources = list(segs.sources)
        for (s, _), table in zip(emb, tables, strict=True):
            sources[s] = table.contiguous()
        x = ext().assemble(base, mask, sources, segs.kinds, segs.columns, segs.widths, segs.aux, segs.divs, segs.fs, segs.gs, idx, kp)
        y = torch.mm(x, wb.t())
        ctx.save_for_backward(x, wb, idx if idx is not None else x.new_empty(0))
        ctx.meta = (segs, emb, weight.shape[1])
        ctx.params = (weight, *tables)
        return y

    @staticmethod
    def backward(ctx, dy):  # noqa: ANN001, ANN205
        x, wb, idx = ctx.saved_tensors
        segs, emb, k = ctx.meta
        weight, *tables = ctx.params
        ctx.params = None
        dy = dy.to(torch.bfloat16).contiguous()
        dw = _wgrad(weight, dy, x[:, :k]) if ctx.needs_input_grad[0] else None
        (dw,) = accumulate([weight], [dw]) if dw is not None else (None,)
        dtables = [None] * len(tables)
        need = [i for i, t in enumerate(tables) if ctx.needs_input_grad[7 + i]]
        if need:
            dx = torch.mm(dy, wb)  # [rows, Kp] bf16: the feature gradients (only the embedding columns are read)
            grads, cols, aux, pads, accs = [], [], [], [], []
            for i in need:
                s, pad = emb[i]
                g, acc, returned = _emb_slot(tables[i])
                grads.append(g); cols.append(segs.columns[s]); aux.append(segs.aux[s]); pads.append(pad); accs.append(acc)
                if returned:
                    dtables[i] = g
            ext().emb_grad(dx, idx, grads, cols, aux, pads, accs)
        return (dw, None, None, None, None, None, None, *dtables)


def feature_rows(weight: torch.Tensor, base: torch.Tensor | None, mask: torch.Tensor, idx: torch.Tensor | None, segs: Segments,
                 emb: tuple, tables: list[torch.Tensor]) -> torch.Tensor:
    """``mask * cat(features) @ weight^T`` [rows, H] bf16 for ``mask`` [rows] (bool), ``base`` [rows, Kp] bf16 (the host columns),
    ``idx`` [rows, nE] int32 (embedding rows, -1: zeros), the GPU segments ``segs`` and the embedding ``tables`` (``emb``: per table
    its segment and padding_idx, -1 for none)."""
    kp = padded(weight.shape[1]) if base is None else base.shape[-1]
    return _Rows.apply(weight, base, mask, idx, segs, kp, emb, *tables)


class _Transition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, w1, w2):  # noqa: ANN001, ANN205
        w1b, w2b = ext().cast_pad([w1.contiguous(), w2.contiguous()], [w1.shape[1], w2.shape[1]])
        u = torch.mm(x, w1b.t())
        h = ext().swiglu_fwd(u, mask)
        y = torch.mm(h, w2b.t())
        ctx.save_for_backward(x, u, h, w1b, w2b, mask)
        ctx.params = (w1, w2)
        return y

    @staticmethod
    def backward(ctx, dy):  # noqa: ANN001, ANN205
        x, u, h, w1b, w2b, mask = ctx.saved_tensors
        w1, w2 = ctx.params
        ctx.params = None
        dy = dy.to(torch.bfloat16).contiguous()
        dw2 = _wgrad(w2, dy, h)
        du = ext().swiglu_bwd(torch.mm(dy, w2b), u, mask)
        dw1 = _wgrad(w1, du, x)
        dx = torch.mm(du, w1b) if ctx.needs_input_grad[0] else None
        dw1, dw2 = accumulate([w1, w2], [dw1, dw2])
        return dx, None, dw1, dw2


def transition(x: torch.Tensor, mask: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Upstream's ``Transition`` (no LayerNorm): ``mask * (swiglu(x W1^T) W2^T)`` for x [rows, D] bf16, mask [rows] bool."""
    return _Transition.apply(x, mask, w1, w2)


def _slot(param: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    """Where a gradient of ``param`` goes: (tensor, add?, returned?)."""
    g = fresh(param)
    if g is not None:
        return g, 0, False
    g = target(param)
    if g is not None:
        return g, 1, False
    return torch.empty_like(param, dtype=torch.float32), 0, True


class _LnLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, mask, lw, lb, W, eps):  # noqa: ANN001, ANN205
        e = ext()
        d = s.shape[-1]
        s2 = s.reshape(-1, d).contiguous()
        m1 = mask.reshape(-1).contiguous()
        x, mean, rstd = e.ln_fwd(s2, m1, lw.contiguous(), lb.contiguous(), eps)
        (wb,) = e.cast_pad([W.contiguous()], [W.shape[1]])
        y = torch.mm(x, wb.t())
        ctx.save_for_backward(s2, m1, x, mean, rstd, wb)
        ctx.params, ctx.shape = (lw, lb, W), s.shape
        return y.view(*s.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):  # noqa: ANN001, ANN205
        s2, m1, x, mean, rstd, wb = ctx.saved_tensors
        lw, lb, W = ctx.params
        ctx.params = None
        dy2 = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
        dW = _wgrad(W, dy2, x) if ctx.needs_input_grad[4] else None
        (dW,) = accumulate([W], [dW]) if dW is not None else (None,)
        dx = torch.mm(dy2, wb, out_dtype=torch.float32)
        (gw, aw, rw), (gb, ab, rb) = _slot(lw), _slot(lb)
        ds = ext().ln_bwd(dx, s2, m1, lw.float().contiguous(), mean, rstd, gw, gb, aw | (ab << 1))
        return ds.view(ctx.shape), None, gw if rw else None, gb if rb else None, dW, None


def ln_linear(s: torch.Tensor, mask: torch.Tensor, lw: torch.Tensor, lb: torch.Tensor, W: torch.Tensor, eps: float) -> torch.Tensor:
    """``LayerNorm(s * mask) @ W^T`` (bf16) for s [..., D] bf16, mask [...] bool, the LayerNorm weight / bias and a bias-free Linear's
    weight (all fp32): one row kernel and one GEMM forward; backward two GEMMs, one row kernel and the column sums, the parameter
    gradients straight into ``.grad`` where they may be (_grad_into)."""
    return _LnLinear.apply(s, mask, lw, lb, W, float(eps))


def ln_linear_eval(s: torch.Tensor, mask: torch.Tensor, lw: torch.Tensor, lb: torch.Tensor, W: torch.Tensor, eps: float) -> torch.Tensor:
    """``ln_linear`` without autograd (inference, a graph capture): the same row kernel and GEMM, the bf16 padded weight a cached form
    (``param_forms``: a replay re-runs no cast) and nothing saved for a backward."""
    from foldjet_engine.kernels._capture import param_forms

    e = ext()
    d = s.shape[-1]
    x, _mean, _rstd = e.ln_fwd(s.reshape(-1, d).contiguous(), mask.reshape(-1).contiguous(), lw.contiguous(), lb.contiguous(), float(eps))
    (wb,) = param_forms("rfd4_ln_linear_w", (W,), lambda: tuple(e.cast_pad([W.contiguous()], [W.shape[1]])), capture_reads_eager=True)
    y = torch.mm(x, wb.t())
    return y.view(*s.shape[:-1], y.shape[-1])


def align_chirality(chir: torch.Tensor, xt: torch.Tensor, valid: torch.Tensor, frames: torch.Tensor, owners: torch.Tensor, rotate: bool,
                    translate: bool) -> torch.Tensor:
    """Upstream ``align_chirality`` in one kernel, no host round trip (``seqfeat.cu``): chir [B, N, 3 S] fp32, xt (noisy CA) [B, N, 3]
    fp32, valid [B, N] bool, frames [B, N, S, 2 + K] int64 (K <= 6), owners [B, N, S] int64."""
    return ext().align_chirality(chir, xt, valid, frames, owners, bool(rotate), bool(translate))
