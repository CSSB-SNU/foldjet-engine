"""RFD4-Proteina output heads and training losses on H100 (``heads.cu``): see the file header."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._grad_into import accumulate, fresh, target

_dir = Path(__file__).parent


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name=f"rfd4_heads_{arch}", sources=[str(_dir / "heads.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_HALF_OPERATORS__",
                                                          "-U__CUDA_NO_HALF_CONVERSIONS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def supported(device: torch.device) -> str | None:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in ((9, 0), (8, 6)):
        return "H100 (sm_90) or Ampere (sm_86) only"
    return None


def _slot(param: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    """Where a gradient of ``param`` goes: (tensor, add?, returned?)."""
    g = fresh(param)
    if g is not None:
        return g, 0, False
    g = target(param)
    if g is not None:
        return g, 1, False
    return torch.empty_like(param, dtype=torch.float32), 0, True


class _Heads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, eps: float, n_grad: int, *params):  # noqa: ANN001, ANN205
        # params: rms weights w_k, then Linear weights W_k (k < nh); the heads after the first n_grad ones pass no gradient to s
        nh = len(params) // 2
        ws, Ws = list(params[:nh]), list(params[nh:])
        widths = [w.shape[0] for w in Ws]
        op = (sum(widths) + 7) // 8 * 8
        r, xh = ext().rms_rows(s, eps)
        wp = ext().fold([w.contiguous() for w in Ws], [w.contiguous() for w in ws], op)
        y = torch.mm(xh, wp.t())
        ctx.save_for_backward(s, r, xh, wp)
        ctx.meta = (widths, op, n_grad)
        ctx.params = params
        outs, c = [], 0
        for w in widths:
            outs.append(y[:, c : c + w])
            c += w
        return tuple(outs)

    @staticmethod
    def backward(ctx, *dys):  # noqa: ANN001, ANN205
        s, r, xh, wp = ctx.saved_tensors
        widths, op, n_grad = ctx.meta
        params = ctx.params
        ctx.params = None
        nh = len(widths)
        ws, Ws = list(params[:nh]), list(params[nh:])
        dy = ext().pack_dy([None if d is None else d.to(torch.bfloat16) for d in dys], widths, s.shape[0], op, s)
        dwp = torch.mm(dy.t(), xh, out_dtype=torch.float32)  # [Op, D]
        dW, dw, accW, accw, retW, retw = [], [], [], [], [], []
        for k in range(nh):
            g, a, ret = _slot(Ws[k]); dW.append(g); accW.append(a); retW.append(ret)
            g, a, ret = _slot(ws[k]); dw.append(g); accw.append(a); retw.append(ret)
        ext().unfold(dwp, [w.contiguous() for w in Ws], [w.contiguous() for w in ws], dW, dw, accW, accw)
        ds = None
        if ctx.needs_input_grad[0]:
            g_cols = sum(widths[:n_grad])
            dxh = torch.mm(dy[:, :g_cols], wp[:g_cols])
            ds = ext().rms_bwd(dxh, s, r)
        grads_w = [dw[k] if retw[k] else None for k in range(nh)]
        grads_W = [dW[k] if retW[k] else None for k in range(nh)]
        return (ds, None, None, *grads_w, *grads_W)


def heads(s: torch.Tensor, eps: float, rms_weights: list[torch.Tensor], weights: list[torch.Tensor], n_grad: int) -> tuple:
    """Per head k: ``rmsnorm(s, rms_weights[k]) @ weights[k]^T`` (bf16 [R, O_k] column views of one GEMM output); the heads past
    the first ``n_grad`` pass no gradient to s (a detached input), only to their weights."""
    return _Heads.apply(s, eps, n_grad, *rms_weights, *weights)


class _Losses(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vca, vll, logit, ins, spec: dict):  # noqa: ANN001, ANN205
        b, n = spec["pad"].shape
        rows = b * n
        dev = vca.device
        f32 = {"dtype": torch.float32, "device": dev}
        outs = [torch.empty(b, **f32) for _ in range(6)]
        g_ca, g_sv = torch.empty(rows, 3, **f32), torch.empty(rows, 3, **f32)
        g_ll = torch.empty(rows, vll.shape[-1], **f32)
        lse, fseq = torch.empty(rows, **f32), torch.zeros(rows, **f32)
        T = [vca.reshape(rows, 3), vll.reshape(rows, -1), None if logit is None else logit.reshape(rows, -1),
             *spec["dense"], *outs, g_ca, g_sv, g_ll, lse, fseq]
        ext().token_losses(T, spec["f"], spec["iv"])
        ins_out = None
        if ins is not None:
            ins_out = ext().insertion(ins.contiguous(), spec["src"], spec["pad"])
        ctx.save_for_backward(*(t for t in T if t is not None))
        ctx.layout = [t is not None for t in T]
        ctx.spec = spec
        ctx.shapes = (vca.shape, vll.shape, None if logit is None else logit.shape)
        ctx.ins = None
        if ins is not None:
            ctx.ins = (ins.contiguous(), ins_out[3], ins_out[4])
        l_ca, l_ll, l_seq, l_seq_ce, l_seq_acc, l_sv = outs
        if ins_out is not None:
            ins_loss, ins_ce, ins_acc = ins_out[0], ins_out[1], ins_out[2]
        else:
            ins_loss, ins_ce, ins_acc = (outs[0].new_zeros(b) for _ in range(3))
        ctx.mark_non_differentiable(l_seq_ce, l_seq_acc, ins_ce, ins_acc)
        return l_ca, l_ll, l_seq, ins_loss, l_sv, l_seq_ce, l_seq_acc, ins_ce, ins_acc

    @staticmethod
    def backward(ctx, g_ca, g_ll, g_seq, g_ins, g_sv, *_):  # noqa: ANN001, ANN205
        saved = iter(ctx.saved_tensors)
        T = [next(saved) if present else None for present in ctx.layout]
        spec = ctx.spec
        vca_shape, vll_shape, log_shape = ctx.shapes
        rows = T[0].shape[0]
        dca = torch.empty(rows, 3, dtype=torch.bfloat16, device=T[0].device)
        dll = torch.empty(rows, T[1].shape[1], dtype=torch.bfloat16, device=T[0].device)
        dlog = None if T[2] is None or g_seq is None else torch.empty(rows, T[2].shape[1], dtype=torch.bfloat16, device=T[0].device)
        f = (lambda g: None if g is None else g.float().contiguous())
        ext().token_bwd(T, spec["f"], spec["iv"], f(g_ca), f(g_ll), f(g_seq), f(g_sv), dca, dll, dlog)
        dins = None
        if ctx.ins is not None and g_ins is not None:
            ins, lse, fac = ctx.ins
            dins = ext().insertion_bwd(ins, spec["src"], spec["pad"], lse, fac, g_ins.float().contiguous())
        ctx.ins = None
        return (dca.view(vca_shape), dll.view(vll_shape), None if dlog is None else dlog.view(log_shape), dins, None)


def losses(vca: torch.Tensor, vll: torch.Tensor, logit: torch.Tensor | None, ins: torch.Tensor | None, spec: dict) -> tuple:
    """(bb_ca, local_latents, sequence_prediction, insertion_prediction, signed_volume, sequence ce / accuracy, insertion ce /
    accuracy) per example; ``spec``: the batch tensors and constants (see ``modules/rfd4_heads``)."""
    return _Losses.apply(vca, vll, logit, ins, spec)


__all__ = ["accumulate", "heads", "losses", "supported"]
