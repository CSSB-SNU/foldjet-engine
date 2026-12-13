"""RFD4-Proteina's SDPA pair bias (``PairBiasAttention``) on one CUDA pass over the pair (``attn_bias_tc.cu``, tensor cores)::

    bias[b, h, i, j] = m_i m_j ? (W @ rms_norm(z, w, eps))[b, i, j, h] : (m_i ? -1e4 : 0)

the upstream ``to_bias(pair_norm(z))`` + ``masked_fill(~pair_mask, -1e4)`` + ``masked_fill(row without a valid key, 0)``, as the [B, H, N, N]
``attn_mask`` SDPA takes, bf16 (inference, as upstream under bf16 autocast) or fp32 (training: the logits are not rounded). z [B, N, N, C] bf16 (C 256 / 384), m [B, N] bool, w [C] (RMSNorm weight), W [H, C] (H 12 / 16). The
backward reads the bias gradient (cast to bf16) and returns dz (bf16) and the per-CTA Gz = g^T (z rstd) partials (summed in order: bitwise repeatable), from which dW = Gz diag(w) and dw = colsum(W * Gz).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._grad_into import accumulate, fresh, target
from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

_dir = Path(__file__).parent


@functools.lru_cache(maxsize=None)
def _ext():
    ensure_cuda_home()
    return load_extension(
        name="rfd4_attn_bias_tc",
        sources=[str(_dir / "attn_bias_tc.cu")],
        extra_cuda_cflags=[*host_flags(), "-std=c++17", "-O3", *gencodes("90a"), "--expt-relaxed-constexpr",
                           "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT162_OPERATORS__"],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def supported(z: torch.Tensor, heads: int) -> bool:
    return (z.is_cuda and z.dtype == torch.bfloat16 and z.dim() == 4 and z.shape[-1] in (256, 384) and heads in (12, 16)
            and z.shape[1] == z.shape[2] and z.shape[1] % 128 == 0)


def _hp(ht: int) -> int:
    return 16 if ht <= 16 else 32


def _fwd_fake(z, m, wp, hg, g, eps, fp32):
    return z.new_empty((g, z.shape[0], hg, z.shape[1], z.shape[1]), dtype=torch.float32 if fp32 else z.dtype)


@opaque(fake=_fwd_fake, name="rfd4_attn_bias_tc_fwd")
def _fwd(z: torch.Tensor, m: torch.Tensor, wp: torch.Tensor, hg: int, g: int, eps: float, fp32: bool) -> torch.Tensor:
    out = z.new_empty((g, z.shape[0], hg, z.shape[1], z.shape[1]), dtype=torch.float32 if fp32 else z.dtype)
    _ext().fwd(z, m, wp, out, int(hg), int(g), float(eps))
    return out


def _bwd_fake(z, m, wt, dT, dpass, hg, g, eps):
    return torch.empty_like(z), z.new_empty((_hp(hg * g), z.shape[-1]), dtype=torch.float32)


@opaque(fake=_bwd_fake, name="rfd4_attn_bias_tc_bwd")
def _bwd(z: torch.Tensor, m: torch.Tensor, wt: torch.Tensor, dT: torch.Tensor, dpass: torch.Tensor, hg: int, g: int,
         eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    args = (z, m, wt, dT, dpass, int(hg), int(g), float(eps))
    if BWD6 and z.shape[-1] == 384 and _hp(hg * g) == 32:   # the two-block (shared) call: channel-owned dz
        dz, gzp = _ext().bwd6(*args, 3 if (BWD6_DOT and hg == 12) else 2)
    else:
        dz, gzp = (_ext().bwd4 if BWD4 else _ext().bwd3 if BWD3 else _ext().bwd)(*args)
    return dz, _ext().pb_gzsum(gzp)


def _bwd2_fake(z, m, wt, dT, dpass, hg, g, eps):
    return torch.empty_like(z), z.new_empty((_hp(hg * g), z.shape[-1]), dtype=torch.float32)


@opaque(fake=_bwd2_fake, name="rfd4_attn_bias_tc_bwd2")
def _bwd2(z: torch.Tensor, m: torch.Tensor, wt: torch.Tensor, dT: torch.Tensor, dpass: torch.Tensor, hg: int, g: int,
          eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    dz, gs = _ext().bwd2(z, m, wt, dT, dpass, int(hg), int(g), float(eps))
    gz = torch.mm(gs, z.view(-1, z.shape[-1]), out_dtype=torch.float32)        # [HT, C] = sum over tokens of G rstd z
    hp = _hp(hg * g)
    return dz, (torch.cat((gz, gz.new_zeros((hp - gz.shape[0], gz.shape[1])))) if gz.shape[0] < hp else gz)


BWD2 = False   # the warp-form backward (bwd2_tc + cuBLAS Gz): 358 + 80 us vs bwd_tc 442 us at G 2 -- no gain, off (2026-11-11)
#: the backward on 16 warps per CTA (bwd3_tc: bwd_tc's arithmetic, roles split over two warp halves; dz / Gz bitwise as bwd_tc)
BWD3 = False   # 0.91x at G 2 + dpass (spills at 128 registers), kept for reference
#: the latency-trimmed backward (bwd4_tc: bwd_tc + the token mask in shared memory + the W'^T fragments one step ahead; bitwise as bwd_tc)
BWD4 = True
#: C 384 with 32 padded heads (G 2 x 12 / 16 heads): bwd6_tc (bwd4 + dz owned by channel slices: W'^T fragments in registers for the
#: whole kernel, dpass added in the fragment layout through a 3-deep row-tile ring = variant 2; bitwise as bwd_tc).
#: G 2 + dpass: 437 -> 356 us (job 46252); slower than bwd4 at G 1 / C 256.
BWD6 = True
#: bwd6 variant 3 (12 heads): also the dot channel-owned (312 us) -- the dot's fp32 order changes: dz differs from bwd_tc in ~4e-7 of
#: its elements by 1 bf16 ulp. On since 2026-12-13 (accuracy, not bit identity, is the standard): B4 N256 dz against fp64 rms 1.527e-3,
#: max 1.758e-2 for both variants; 339 -> 294 us (dpass), 264 -> 231 us (none). (Tried: the dzh of a row part kept in registers from the
#: partial dots to dz, one dzh MMA pass instead of two: bitwise variant 3 but 298 / 379 us with quarters / halves -- the kernel is not
#: MMA-bound; ~/rfd4-testdata/tm/bwd6_var7.patch)
BWD6_DOT = True


def _folded(ws, Ws):
    """W' = [W_1 diag(w_1); W_2 diag(w_2)] fp32 [HT, C], zero padded to [HP, C]."""
    wp = torch.cat([W.float() * w.float()[None] for w, W in zip(ws, Ws)])
    hp = _hp(wp.shape[0])
    return torch.cat((wp, wp.new_zeros((hp - wp.shape[0], wp.shape[1])))) if wp.shape[0] < hp else wp


#: training: the holder of the bias gradients of the pass just run (picked up by the wrapper right after apply, which hands each returned
#: bias tensor its (holder, k) as ``_foldjet_dslot``): a TokBlock reading that bias writes its gradient (bf16, = its dS tile) straight into
#: holder.buffer()[k] (made at the first such write: no memory held between forward and backward), sets holder.written[k] and returns
#: None for it
_LAST: list = [None]


class _Holder:
    def __init__(self, shape, device):
        self.shape, self.device, self.dT, self.written = shape, device, None, [False] * shape[0]

    def buffer(self) -> torch.Tensor:
        if self.dT is None:
            self.dT = torch.empty(self.shape, device=self.device, dtype=torch.bfloat16)
        return self.dT


def dbias_slot(bias: torch.Tensor):
    """(holder, k) of a bias made by :class:`_SharedBias` in a training pass, else None."""
    return getattr(bias, "_foldjet_dslot", None)


def _hand_out(outs, g: int, train: bool):
    holder, _LAST[0] = _LAST[0], None
    if train and holder is not None:
        for k in range(g):
            outs[k]._foldjet_dslot = (holder, k)
    return outs


def _slot(param: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    """Where a gradient of ``param`` goes: (tensor, add?, returned?)."""
    g = fresh(param)
    if g is not None:
        return g, 0, False
    g = target(param)
    if g is not None:
        return g, 1, False
    return torch.empty_like(param, dtype=torch.float32), 0, True


def _kernel_params(params) -> bool:
    return all(p.is_cuda and p.dtype == torch.float32 and p.is_contiguous() for p in params)


class _SharedBias(torch.autograd.Function):
    """(z, m, eps, fp32, train, w_1, W_1[, w_2, W_2]) -> (bias_1[, bias_2], z): the masked SDPA biases of 1 or 2 attention blocks that read the
    same z, and z itself, whose gradient (from z's other consumers) the backward kernel adds into dz."""

    @staticmethod
    def forward(ctx, z, m, eps, fp32, train, *params):
        ws, Ws = params[0::2], params[1::2]
        g, hg = len(ws), Ws[0].shape[0]
        zc = z.contiguous()
        mb = m.bool().contiguous()
        fast = _kernel_params(params)
        if fast:
            wp, wpb, wpt = _ext().pb_fold(list(ws), list(Ws), _hp(g * hg))
        else:
            wp = _folded(ws, Ws)
            wpb, wpt = wp.to(torch.bfloat16).contiguous(), None
        out = _fwd(zc, mb, wpb, hg, g, eps, fp32)
        biases = out.unbind(0)
        ctx.slots = None
        ctx.set_materialize_grads(False)   # a TokBlock that wrote its bias gradient into the holder returns None: no zero tensor to add
        if train:
            ctx.slots = _LAST[0] = _Holder(tuple(out.shape), out.device)
        ctx.save_for_backward(zc, mb, wp, wpt if wpt is not None else wp.new_empty(0), *params)
        ctx.eps, ctx.g, ctx.hg, ctx.bias_dtype, ctx.fast = eps, g, hg, out.dtype, fast
        ctx.params = params
        return (*biases, z.view_as(z))

    @staticmethod
    def backward(ctx, *grads):
        zc, mb, wp, wpt, *params = ctx.saved_tensors
        g, hg = ctx.g, ctx.hg
        if ctx.slots is not None:   # the bf16 gradient buffer: filled by the TokBlocks, else from the returned gradients
            dT = ctx.slots.buffer()
            for k, written in enumerate(ctx.slots.written):
                gr = grads[k]
                if written:
                    if gr is not None:
                        dT[k].add_(gr)
                elif gr is not None:
                    dT[k].copy_(gr)
                else:
                    dT[k].zero_()
            ctx.slots = None
        else:
            dT = torch.stack([gr if gr is not None else zc.new_zeros((zc.shape[0], hg, zc.shape[1], zc.shape[1]), dtype=ctx.bias_dtype)
                              for gr in grads[:g]]).to(torch.bfloat16).contiguous()
        dpass = grads[g]
        dpass = dpass.to(torch.bfloat16).contiguous() if dpass is not None else zc.new_empty((0,))
        wt = wpt if ctx.fast else wp.t().to(torch.bfloat16).contiguous()
        dz, gz = (_bwd2 if BWD2 else _bwd)(zc, mb, wt, dT, dpass, hg, g, ctx.eps)
        if ctx.fast:   # dw, dW into the parameters' .grad (or new tensors) by one kernel
            outs, add, ret = [], 0, []
            for i, p in enumerate(params):
                t, a, returned = _slot(p)
                outs.append(t)
                add |= a << i
                ret.append(t if returned else None)
            _ext().pb_unfold(gz, list(params[0::2]), list(params[1::2]), outs, add)
            ctx.params = None
            return (dz, None, None, None, None, *ret)
        grads = []
        for k in range(g):
            w, W = params[2 * k], params[2 * k + 1]
            gk = gz[k * hg:(k + 1) * hg]
            grads += [(W.float() * gk).sum(0), gk * w.float()[None]]
        # added into the parameters' .grad in one multi-tensor launch where they take it (_grad_into)
        grads = accumulate(ctx.params, grads)
        ctx.params = None
        return (dz, None, None, None, None, *(None if gr is None else gr.to(p.dtype) for gr, p in zip(grads, params)))


def _train(z, params) -> bool:
    return torch.is_grad_enabled() and (z.requires_grad or any(p.requires_grad for p in params))


def shared_bias(z: torch.Tensor, m: torch.Tensor, eps: float, norms_and_projs, fp32: bool) -> tuple:
    """``norms_and_projs``: [(w, W), ...] of 1 or 2 attention blocks reading this z (w: the pair RMSNorm weight [C], W: to_bias [H, C]).
    Returns (bias per block [B, H, N, N] ..., z) -- use the returned z downstream so its gradient joins dz in one kernel. ``fp32``: the bias
    (the pair-bias logits) in fp32, unrounded -- every training pass, with or without autograd; False: bf16, as upstream's inference."""
    flat = [t for wW in norms_and_projs for t in wW]
    train = _train(z, flat)
    return _hand_out(_SharedBias.apply(z, m, eps, bool(fp32), train, *flat), len(norms_and_projs), train)


def attn_bias(z: torch.Tensor, m: torch.Tensor, w: torch.Tensor, W: torch.Tensor, eps: float, fp32: bool) -> torch.Tensor:
    """One block's [B, H, N, N] masked SDPA bias (module docstring; ``fp32`` as in :func:`shared_bias`); N % 128 == 0 (``supported``)."""
    train = _train(z, (w, W))
    return _hand_out(_SharedBias.apply(z, m, eps, bool(fp32), train, w, W), 1, train)[0]
