"""H100 (sm_90a) attention core of AlphaFold 2's gated MSA attentions: forward and backward.

The op an MSA attention needs is ``softmax_k(q . k / sqrt(D) + bias[h, q, k] + keymask[row, k]) v`` over A INDEPENDENT ROWS that share
one head-major bias plane, with the key mask AlphaFold 2 uses (an additive ``1e9 (mask - 1)``, per MSA row). That is exactly what the
engine's own sm_90a pair-bias kernels take (``kernels/augmented_attention/cuda``, written for the token DiT's A augmented samples sharing
one pair bias):

    ``attn_fwd``   O = softmax(q k^T + bias [+ key mask]) v and the row log-sum-exp; bias [H, L, L] shared by the A samples
    ``attn_dq``    dQ (its epilogue's scale is the build's ``RSQDV`` = 1 / sqrt(the REAL head width))
    ``attn_dkv``   dK, dV and, with ``DB_PER_SAMPLE=1``, each row's own dbias plane (the caller sums them in order: repeatable)

so the whole family is served without a kernel of its own. What this module adds is the MSA wiring: the row axis is the MSA depth (row
attention) or the residue count (column attention), the bias plane is the pair bias (or zero), the key mask is AlphaFold 2's additive one
in the core's log2 units, and a head narrower than the core's widths is zero-padded into the next one (the ``GEOMETRY`` trick of
``augmented_attention/cuda/apb``: the padded columns contribute nothing to q . k, and ``RSQDV`` keeps dQ's scale the real head's).

Units: the core's score accumulator holds log2-unit logits, so the caller hands q pre-multiplied by ``log2(e) / sqrt(D)``, the bias times
``log2(e)`` and the additive key mask times ``log2(e)``; dQ comes back with respect to the unscaled q and dbias in natural units.

Range (``refusal``): H100, bf16 activations, heads of 1..64 channels (padded to 16 / 32 / 48 / 64; the backward's dQ needs the padded
width to be 32 / 48 / 64 or the real width to equal it), at most 16 heads of a row at most 1024 channels wide, and a query / key count a
multiple of 128 -- the caller pads below that (``kernels/msa_attention/cuda/h100.pad_to``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from foldjet_engine.kernels._device import capability as _devcap

#: Head widths the sm_90a core is built for (``attn_fwd.cu``'s ``static_assert(DH == 16 || 32 || 48 || 64)``).
CORE_HEAD_DIMS = (16, 32, 48, 64)
#: Query tile of the three kernels at ``NWG=2``: the query / key count must be a multiple of it.
QUERY_TILE = 128
#: Natural -> log2 units (the core's score accumulator).
LOG2E = 1.4426950408889634
#: AlphaFold 2's additive key mask (``modules.py``: ``1e9 * (msa_mask - 1.)``), at a magnitude fp32 can carry. A kernel subtracts the
#: row max in fp32, and 1e9 has an fp32 ulp of 64, so AlphaFold 2's own constant destroys every digit of a logit it is added to. At 1e4
#: nothing changes for a row with at least one real key -- a masked key's weight is ``exp2(-1.44e4 - max)``, exactly 0 -- and a row with
#: NO real key keeps the softmax of its raw logits (which is what AlphaFold 2's -1e9 means in exact arithmetic, and what its own fp32 run
#: loses). Such a row is a padding row whose output the model discards.
MASK_BIAS = 1.0e4
#: fp32 bytes of per-row dbias planes one backward chunk may hold ([rows, H, L, L]); past it the rows run in chunks, summed in order.
DBIAS_CHUNK_BYTES = 256 << 20
#: The widest row (``n_head * padded head``) the extensions are built for here.
MAX_ROW_WIDTH = 1024


def padded_head(d_head: int) -> int | None:
    """The core head width that holds a ``d_head``-wide head (zero-padded), or ``None`` if there is none."""
    return next((c for c in CORE_HEAD_DIMS if d_head <= c), None)


def pad_to(length: int) -> int:
    """``length`` rounded up to the core's query tile."""
    return -(-length // QUERY_TILE) * QUERY_TILE


def refusal(x: torch.Tensor, *, rows: int, length: int, n_head: int, d_head: int, train: bool) -> str | None:
    """Why the core does not serve the call (shape / dtype / card only), or ``None``.

    ``rows`` the independent attention rows (MSA depth for the row attention, residues for the column attention), ``length`` the query =
    key count AFTER padding to :data:`QUERY_TILE`.
    """
    if not x.is_cuda:
        return "the kernels run on CUDA tensors only"
    if _devcap(x.device) != (9, 0):
        return "the cuda backend of the AlphaFold 2 MSA attentions is the H100 (sm_90a) core"
    if x.dtype != torch.bfloat16:
        return f"dtype {x.dtype}: the H100 MSA-attention core is bf16 only (no fp32 kernel)"
    pad = padded_head(d_head)
    if pad is None:
        return f"head width {d_head}: the sm_90a core takes heads of at most 64 channels (padded to {CORE_HEAD_DIMS})"
    # A head narrower than the core's widths is zero-padded into the next one; the backward stays right because the dQ pass is built
    # with the REAL head's 1 / sqrt(d) (``RSQDV``) and the padded columns of k / v are zero, so dK / dV of them are zero too.
    _ = train
    if n_head * pad > MAX_ROW_WIDTH:
        return f"{n_head} heads x {pad}: the core row is at most {MAX_ROW_WIDTH} channels"
    if length % QUERY_TILE:
        return f"length {length}: the core takes a query / key count that is a multiple of {QUERY_TILE}"
    if rows < 1:
        return "no attention rows"
    return None


def _ext(name: str, defs: tuple[str, ...]):
    from foldjet_engine.kernels.augmented_attention import cuda as sm90

    return sm90._ext(name, defs)


def _defs(n_head: int, d_pad: int, d_real: int, *, dq: bool = False, extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Build defines of one of the three kernels for this head layout (``NWG=2``: a 128-query tile in all three)."""
    base = (f"DHP={d_pad}", f"ROW_WIDTH={n_head * d_pad}", "NWG=2")
    if dq:
        base += (f"RSQDV={d_real**-0.5!r}f",)
    return base + extra


def key_bias(mask: torch.Tensor | None, rows: int, length: int, device) -> torch.Tensor | None:
    """AlphaFold 2's additive key mask as the core's ``kmask``: fp32 ``[rows, length]`` in LOG2 units, or ``None`` for no mask."""
    if mask is None:
        return None
    out = torch.zeros(rows, length, device=device, dtype=torch.float32)
    out.masked_fill_(~mask, -MASK_BIAS * LOG2E)
    return out


class _MSAAttentionCore(torch.autograd.Function):
    """``o = softmax_k(q . k / sqrt(d_real) + bias + kmask) v`` for A rows sharing one bias plane.

    ``q`` / ``k`` / ``v`` ``[A, L, n_head, d_real]`` bf16, ``bias`` ``[n_head, L, L]`` bf16 in NATURAL units (``None``: no bias),
    ``kmask`` fp32 ``[A, L]`` in LOG2 units (``None``: no key mask) -> ``o`` ``[A, L, n_head, d_real]`` bf16.
    """

    @staticmethod
    def forward(ctx, q, k, v, bias, kmask, n_head, d_real, d_pad):  # noqa: PLR0913
        A, L = q.shape[0], q.shape[1]
        W = n_head * d_pad
        bf = torch.bfloat16

        def rows(t, scale=None):
            t = t if d_pad == d_real else F.pad(t, (0, d_pad - d_real))
            t = t.reshape(A * L, W)
            if scale is not None:
                t = (t.float() * scale).to(bf)
            return t.contiguous().to(bf)

        qs = rows(q, LOG2E * d_real**-0.5)
        kb, vb = rows(k), rows(v)
        bias_l = (
            torch.zeros(n_head, L, L, device=q.device, dtype=bf) if bias is None else (bias.float() * LOG2E).to(bf).contiguous()
        )
        o = torch.empty(A * L, W, device=q.device, dtype=torch.float32)
        lse = torch.empty(A, n_head, L, device=q.device, dtype=torch.float32)
        _ext("attn_fwd", _defs(n_head, d_pad, d_real)).attn_fwd(qs, kb, vb, bias_l, kmask, o, lse)
        ctx.save_for_backward(qs, kb, vb, bias_l, o, lse, kmask if kmask is not None else q.new_empty(0))
        ctx.dims = (A, L, n_head, d_real, d_pad, bias is not None)
        return o.view(A, L, n_head, d_pad)[..., :d_real].to(bf)

    @staticmethod
    def backward(ctx, do):  # noqa: PLR0912, PLR0915
        qs, kb, vb, bias_l, o, lse, km = ctx.saved_tensors
        A, L, H, d_real, d_pad, has_bias = ctx.dims
        W = H * d_pad
        kmask = km if km.numel() else None
        dob = do if d_pad == d_real else F.pad(do, (0, d_pad - d_real))
        dob = dob.reshape(A * L, W).contiguous().to(torch.bfloat16)
        delta = (dob.float() * o).view(A, L, H, d_pad).sum(-1).transpose(1, 2).contiguous()  # [A, H, L] fp32

        dq = torch.empty(A * L, W, device=qs.device, dtype=torch.float32)
        dk, dv = torch.empty_like(dq), torch.empty_like(dq)
        dq_defs = _defs(H, d_pad, d_real, dq=True)
        _ext("attn_dq", dq_defs).attn_dq(qs, kb, vb, dob, bias_l, kmask, lse, delta, dq)

        dbias = None
        if has_bias and ctx.needs_input_grad[3]:
            # each row writes its own dbias^T plane; the rows run in chunks whose partial sums are added in order (repeatable)
            per_row = H * L * L * 4
            chunk = max(1, min(A, DBIAS_CHUNK_BYTES // max(per_row, 1)))
            defs = _defs(H, d_pad, d_real, extra=("DB_PER_SAMPLE=1",))
            acc = torch.zeros(H, L, L, device=qs.device, dtype=torch.float32)
            for a0 in range(0, A, chunk):
                a1 = min(a0 + chunk, A)
                buf = torch.empty(a1 - a0, H, L, L, device=qs.device, dtype=torch.float32)
                _ext("attn_dkv", defs).attn_dkv(
                    qs[a0 * L : a1 * L],
                    kb[a0 * L : a1 * L],
                    vb[a0 * L : a1 * L],
                    dob[a0 * L : a1 * L],
                    bias_l,
                    None if kmask is None else kmask[a0:a1].contiguous(),
                    lse[a0:a1].contiguous(),
                    delta[a0:a1].contiguous(),
                    dk[a0 * L : a1 * L],
                    dv[a0 * L : a1 * L],
                    buf,
                )
                acc += buf.sum(0)
            dbias = acc.transpose(1, 2).contiguous()  # the kernel writes [H, key, query]
        else:
            placeholder = torch.zeros(H, L, L, device=qs.device, dtype=torch.float32)
            _ext("attn_dkv", _defs(H, d_pad, d_real, extra=("DBIAS=0",))).attn_dkv(
                qs, kb, vb, dob, bias_l, kmask, lse, delta, dk, dv, placeholder
            )

        def back(t):
            return t.view(A, L, H, d_pad)[..., :d_real].to(torch.bfloat16)

        return back(dq), back(dk), back(dv), dbias, None, None, None, None


def attention(q, k, v, bias, kmask, n_head: int, d_head: int) -> torch.Tensor:
    """The core on ``[A, L, n_head, d_head]`` bf16 operands (see :class:`_MSAAttentionCore`)."""
    pad = padded_head(d_head)
    if pad is None:
        raise ValueError(f"head width {d_head}: outside the sm_90a core")
    return _MSAAttentionCore.apply(q, k, v, bias, kmask, n_head, d_head, pad)
