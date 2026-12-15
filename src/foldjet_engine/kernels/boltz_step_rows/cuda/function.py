"""The CUDA backend of the four Boltz-2 step row modules (``modules/boltz_step_rows.py``): the launches of the ``boltz_step_rows_sm90a``
extension (``rows.cu``) as opaque ops, so a captured step launches them instead of breaking the graph. Eval only (no autograd)."""

from __future__ import annotations

import torch

from foldjet_engine.kernels._compile import opaque


def _ext():
    from foldjet_engine.kernels.boltz_step_rows.cuda import ext

    return ext()


def _enc_in_fake(r, q0, wr, fp32=False):
    return torch.empty(r.shape[0], r.shape[1], 128, dtype=torch.float32 if fp32 else torch.bfloat16, device=r.device)


@opaque(fake=_enc_in_fake, name="boltz_step_rows_enc_in_sm90")
def _enc_in_op(r: torch.Tensor, q0: torch.Tensor, wr: torch.Tensor, fp32: bool = False) -> torch.Tensor:
    """``q[a, i] = q0[i] + r[a, i] W_r^T`` (bf16 out, or fp32: the atom stream of the fp32-stream step)."""
    out = torch.empty(r.shape[0], r.shape[1], 128, dtype=torch.float32 if fp32 else torch.bfloat16, device=r.device)
    _ext().enc_in(r, q0, wr, out)
    return out


def enc_in_cuda(r, q0, wr, fp32=False):
    return _enc_in_op(r.contiguous(), q0.contiguous(), wr.contiguous(), bool(fp32))


def _seg_mean_fake(h, order, off, wtok, s):
    return torch.empty(h.shape[0], s.shape[0], 768, dtype=torch.bfloat16, device=h.device)


@opaque(fake=_seg_mean_fake, name="boltz_step_rows_seg_mean_sm90")
def _seg_mean_op(h: torch.Tensor, order: torch.Tensor, off: torch.Tensor, wtok: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``x[a, t] = mean_{i in token t} relu(h[a, i]) + s[t]`` (bf16 out, fp32 sums)."""
    out = torch.empty(h.shape[0], s.shape[0], 768, dtype=torch.bfloat16, device=h.device)
    _ext().seg_mean(h, order, off, wtok, s, out)
    return out


def seg_mean_cuda(h, order, off, wtok, s):
    return _seg_mean_op(h.contiguous(), order, off, wtok, s.contiguous())


def _gather_add_fake(y, tok, skip):
    return torch.empty_like(skip)


@opaque(fake=_gather_add_fake, name="boltz_step_rows_gather_add_sm90")
def _gather_add_op(y: torch.Tensor, tok: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """``q[a, i] = y[a, tok[i]] + skip[a, i]`` (no token: ``skip`` alone), in ``skip``'s dtype (bf16, or the fp32 stream)."""
    out = torch.empty_like(skip)
    _ext().gather_add(y, tok, skip, out)
    return out


def gather_add_cuda(y, tok, skip):
    return _gather_add_op(y.contiguous(), tok, skip.contiguous())


def _pos_head_fake(x, wg, bw, eps):
    return torch.empty(x.shape[0], x.shape[1], 3, dtype=torch.float32, device=x.device)


@opaque(fake=_pos_head_fake, name="boltz_step_rows_pos_head_sm90")
def _pos_head_op(x: torch.Tensor, wg: torch.Tensor, bw: torch.Tensor, eps: float) -> torch.Tensor:
    """``p[a, i] = LN(x[a, i]) W_p^T`` with the LayerNorm weight / bias folded into ``wg`` / ``bw`` (fp32 out)."""
    out = torch.empty(x.shape[0], x.shape[1], 3, dtype=torch.float32, device=x.device)
    _ext().pos_head(x, wg, bw, out, float(eps))
    return out


def pos_head_cuda(x, wg, bw, eps):
    return _pos_head_op(x.contiguous(), wg, bw, float(eps))
