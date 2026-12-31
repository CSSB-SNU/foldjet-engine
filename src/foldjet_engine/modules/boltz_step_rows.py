"""The atom <-> token transfers of a Boltz-2 / BoltzGen diffusion step as four row ops, without parameters (eval only, no autograd).

A denoiser step runs the atom encoder (3 blocks), the token transformer (24 blocks) and the atom decoder (3 blocks); between the stacks the
release does a handful of small torch ops that read and write whole [A, atoms, d] tensors in fp32 (``index_add_`` for the token mean, a
``[:, tok]`` gather, a fp32 LayerNorm + 3-wide head). Each op here is one launch with bf16 activations and fp32 sums:

* :class:`AtomEncoderIn`   ``q[a, i] = q0[i] + r[a, i] W_r^T``                          (``r_to_q_trans``: Linear(3, 128), no bias)
* :class:`AtomTokenPool`   ``x[a, t] = mean_{i in t} relu(h[a, i]) + s[t]``             (``atom_to_token_trans``'s ReLU, the token mean, ``s_to_a``)
* :class:`AtomGatherAdd`   ``q[a, i] = y[a, tok[i]] + skip[a, i]``                      (``a_to_q_trans`` broadcast to the atoms, + the encoder's q)
* :class:`AtomPositionHead` ``p[a, i] = LN(x[a, i]) W_p^T``                             (``atom_feat_to_atom_pos_update``: LayerNorm(128), Linear(128, 3))

The matrices are arguments (the caller's own parameters, upstream's tensors): the ops own no weights. ``_forward_pytorch`` is the source of
truth (fp32 maths on the same bf16 inputs, rounded to bf16 where the kernel stores bf16). H100 only (``"cuda"``: kernels/boltz_step_rows).
"""

from __future__ import annotations

from typing import ClassVar, NamedTuple

import torch
import torch.nn.functional as F

from foldjet_engine.kernels._device import capability as _devcap
from foldjet_engine.modules.primitives import BackendModule, random_input

ATOMS_PER_TOKEN = 14  # make_inputs: Boltz's residue has 14 padded atom slots
D_ATOM, D_TOKEN = 128, 768
EPS = 1e-5


class Segments(NamedTuple):
    """A token's atoms as a CSR over the atoms: ``order`` (the atom indices sorted by token), ``off`` ``[L + 1]``, ``wtok`` ``[L]`` the mean's
    weights ``1 / (count + 1e-6)`` (Boltz's ``atom_to_token`` mean), ``tok`` ``[M]`` the token of each atom (-1: none). int32 / fp32."""

    order: torch.Tensor
    off: torch.Tensor
    wtok: torch.Tensor
    tok: torch.Tensor


def token_segments(tok: torch.Tensor, n_tokens: int) -> Segments:
    """:class:`Segments` of the per-atom token index ``tok`` ``[M]`` (atoms of no token: any negative value). Made once per fold, outside the step."""
    tok = tok.long()
    valid = tok >= 0
    safe = torch.where(valid, tok, torch.full_like(tok, n_tokens))
    # bincount reads its maximum back to the host: a scatter-add does the same count without a synchronisation
    cnt = torch.zeros(n_tokens + 1, dtype=torch.long, device=tok.device).scatter_add_(0, safe, torch.ones_like(safe))[:n_tokens]
    # the atoms of no token sort last and stay in ``order``: ``off`` bounds every token's range, nothing reads past it (a slice to the
    # valid count would be a host read, and make the whole batch of work queued before it wait: ``valid.sum()`` synchronises)
    order = torch.argsort(safe, stable=True).to(torch.int32)
    off = torch.zeros(n_tokens + 1, dtype=torch.int32, device=tok.device)
    off[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    wtok = (1.0 / (cnt.float() + 1e-6)).contiguous()
    return Segments(order, off, wtok, torch.where(valid, tok, torch.full_like(tok, -1)).to(torch.int32))


def _h100(device: torch.device) -> str | None:
    if device.type != "cuda":
        return "the kernels run on CUDA tensors only"
    if _devcap(device) not in ((9, 0), (8, 6)):
        return f"the CUDA kernels are built for H100 (sm_90a) and RTX A5000 / A6000 (sm_86), got sm_{_devcap(device)[0]}{_devcap(device)[1]}"
    return None


def _check(name: str, t: torch.Tensor, dtype: torch.dtype, ndim: int, last: int | None = None) -> str | None:
    if t.dtype != dtype:
        return f"{name} must be {dtype}, got {t.dtype}"
    if t.dim() != ndim or (last is not None and t.shape[-1] != last):
        return f"{name} must be {ndim}-d" + (f" with {last} columns" if last else "") + f", got {tuple(t.shape)}"
    return None


def _first(*reasons: str | None) -> str | None:
    return next((r for r in reasons if r is not None), None)


def _segments_scene(length: int, device) -> tuple[Segments, int]:
    n_tok = max(length // ATOMS_PER_TOKEN, 1)
    tok = (torch.arange(length, device=device) // ATOMS_PER_TOKEN).clamp(max=n_tok - 1)
    tok[-(length // 8) :] = -1  # the last eighth: padding atoms of no token
    return token_segments(tok, n_tok), n_tok


class AtomEncoderIn(BackendModule):
    """``forward(r, q0, wr)``: ``r`` ``[A, M, 3]`` fp32 noisy coordinates, ``q0`` ``[M, 128]`` fp32, ``wr`` ``[128, 3]`` fp32 -> ``[A, M, 128]`` bf16
    (``stream="fp32"``: fp32, the atom stream of a step whose residual stays fp32 beside bf16 operands)."""

    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 2}  # the fp32 stream out

    def __init__(self, *, stream: str = "bf16", backend: str = "pytorch") -> None:
        super().__init__()
        if stream not in ("bf16", "fp32"):
            raise ValueError(f"stream must be 'bf16' or 'fp32', got {stream!r}")
        self.stream = torch.float32 if stream == "fp32" else torch.bfloat16
        self.set_backend(backend)

    def _forward_pytorch(self, r, q0, wr):
        return (q0[None] + r.float() @ wr.float().T).to(self.stream)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        return {
            "r": random_input((samples, length, 3), dtype=torch.float32, device=device, generator=generator, scale=10.0),
            "q0": random_input((length, D_ATOM), dtype=torch.float32, device=device, generator=generator),
            "wr": random_input((D_ATOM, 3), dtype=torch.float32, device=device, generator=generator, scale=0.5),
        }

    def _supports_cuda(self, r, q0, wr) -> str | None:
        return _first(
            _check("r", r, torch.float32, 3, 3),
            _check("q0", q0, torch.float32, 2, D_ATOM),
            _check("wr", wr, torch.float32, 2, 3),
            None if tuple(wr.shape) == (D_ATOM, 3) and q0.shape[0] == r.shape[1] else "wr must be [128, 3] and q0 [M, 128] with M the atoms of r",
            _h100(r.device),
        )

    def _forward_cuda(self, r, q0, wr):
        from foldjet_engine.kernels.boltz_step_rows.cuda.function import enc_in_cuda

        return enc_in_cuda(r, q0, wr, self.stream is torch.float32)


class AtomTokenPool(BackendModule):
    """``forward(h, segments, s)``: ``h`` ``[A, M, 768]`` bf16 (the atoms' projection to the token width), ``segments`` :class:`Segments`, ``s``
    ``[L, 768]`` fp32 -> ``[A, L, 768]`` bf16: the ReLU, the sum over the token's atoms in fp32, times ``wtok``, plus ``s``."""

    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1}

    def __init__(self, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.set_backend(backend)

    def _forward_pytorch(self, h, segments, s):
        n_tok = s.shape[0]
        tok = segments.tok.long()
        valid = tok >= 0
        acc = torch.zeros(h.shape[0], n_tok, h.shape[-1], dtype=torch.float32, device=h.device)
        acc.index_add_(1, tok[valid], F.relu(h[:, valid].float()))
        return (acc * segments.wtok[None, :, None] + s[None].float()).to(torch.bfloat16)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        segments, n_tok = _segments_scene(length, device)
        return {
            "h": random_input((samples, length, D_TOKEN), dtype=torch.bfloat16, device=device, generator=generator),
            "segments": segments,
            "s": random_input((n_tok, D_TOKEN), dtype=torch.float32, device=device, generator=generator),
        }

    def _supports_cuda(self, h, segments, s) -> str | None:
        return _first(
            _check("h", h, torch.bfloat16, 3, D_TOKEN),
            _check("s", s, torch.float32, 2, D_TOKEN),
            None if segments.off.shape[0] == s.shape[0] + 1 and segments.tok.shape[0] == h.shape[1] else "segments do not match h / s",
            _h100(h.device),
        )

    def _forward_cuda(self, h, segments, s):
        from foldjet_engine.kernels.boltz_step_rows.cuda.function import seg_mean_cuda

        return seg_mean_cuda(h, segments.order, segments.off, segments.wtok, s)


class AtomGatherAdd(BackendModule):
    """``forward(y, segments, skip)``: ``y`` ``[A, L, 128]`` bf16 (per token), ``skip`` ``[A, M, 128]`` bf16 or fp32 (the stream) -> ``skip + y[:, tok]``
    ``[A, M, 128]`` in ``skip``'s dtype (atoms of no token: ``skip``)."""

    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 2}  # an fp32 skip / out

    def __init__(self, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.set_backend(backend)

    def _forward_pytorch(self, y, segments, skip):
        tok = segments.tok.long()
        g = y[:, tok.clamp(min=0)].float() * (tok >= 0)[None, :, None]
        return (skip.float() + g).to(skip.dtype)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        segments, n_tok = _segments_scene(length, device)
        return {
            "y": random_input((samples, n_tok, D_ATOM), dtype=torch.bfloat16, device=device, generator=generator),
            "segments": segments,
            "skip": random_input((samples, length, D_ATOM), dtype=torch.bfloat16, device=device, generator=generator),
        }

    def _supports_cuda(self, y, segments, skip) -> str | None:
        return _first(
            _check("y", y, torch.bfloat16, 3, D_ATOM),
            _check("skip", skip, skip.dtype if skip.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16, 3, D_ATOM),
            None if segments.tok.shape[0] == skip.shape[1] and y.shape[0] == skip.shape[0] else "segments / sample count do not match",
            _h100(y.device),
        )

    def _forward_cuda(self, y, segments, skip):
        from foldjet_engine.kernels.boltz_step_rows.cuda.function import gather_add_cuda

        return gather_add_cuda(y, segments.tok, skip)


def fold_position_head(weight: torch.Tensor, bias: torch.Tensor, wp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(W_p diag(weight) [3, 128], W_p bias [3])``, fp32: the head's matrix with the LayerNorm's affine folded in, which is what
    :class:`AtomPositionHead` reads (made once per weight version by the caller, outside the step)."""
    wp32 = wp.detach().float()
    return (wp32 * weight.detach().float()[None]).contiguous(), (wp32 @ bias.detach().float()).contiguous()


class AtomPositionHead(BackendModule):
    """``forward(x, wg, bias)``: ``x`` ``[A, M, 128]`` bf16 or fp32 (the stream), ``wg`` ``[3, 128]`` / ``bias`` ``[3]`` fp32 from :func:`fold_position_head` -> ``p[a, i] =
    rstd(x) (x - mean(x)) . wg + bias`` = the LayerNorm(128) and ``Linear(128, 3)`` of the release, ``[A, M, 3]`` fp32."""

    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 2}  # an fp32 x

    def __init__(self, *, eps: float = EPS, backend: str = "pytorch") -> None:
        super().__init__()
        self.eps = float(eps)
        self.set_backend(backend)

    def _forward_pytorch(self, x, wg, bias):
        return F.linear(F.layer_norm(x.float(), (D_ATOM,), None, None, self.eps), wg.float(), bias.float())

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        weight = 1 + 0.1 * random_input((D_ATOM,), dtype=torch.float32, device=device, generator=generator)
        offset = 0.1 * random_input((D_ATOM,), dtype=torch.float32, device=device, generator=generator)
        wp = random_input((3, D_ATOM), dtype=torch.float32, device=device, generator=generator, scale=D_ATOM**-0.5)
        wg, bw = fold_position_head(weight, offset, wp)
        return {
            "x": random_input((samples, length, D_ATOM), dtype=torch.bfloat16, device=device, generator=generator),
            "wg": wg,
            "bias": bw,
        }

    def _supports_cuda(self, x, wg, bias) -> str | None:
        return _first(
            _check("x", x, x.dtype if x.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16, 3, D_ATOM),
            _check("wg", wg, torch.float32, 2, D_ATOM),
            _check("bias", bias, torch.float32, 1, 3),
            None if wg.shape[0] == 3 else "wg must be [3, 128]",
            _h100(x.device),
        )

    def _forward_cuda(self, x, wg, bias):
        from foldjet_engine.kernels.boltz_step_rows.cuda.function import pos_head_cuda

        return pos_head_cuda(x, wg.contiguous(), bias.contiguous(), self.eps)


__all__ = ["AtomEncoderIn", "AtomGatherAdd", "AtomPositionHead", "AtomTokenPool", "Segments", "fold_position_head", "token_segments"]
