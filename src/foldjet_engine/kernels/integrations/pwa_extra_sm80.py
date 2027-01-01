"""A100 (sm_80) MSAPairWeightedAveraging at 8 heads x 8 outside ``pwa_sm80``'s own builds: OpenDDE-v2 (d_msa 128, d_pair 512) and Mol-1
(d_msa 192, d_pair 448), inference and training. The structure of ``pwa_sm80`` (fused kernels around the cuBLAS key contractions)::

    forward   pair_fwd  (LayerNorm(d_pair) -> proj_z -> key mask -> softmax, one CTA a pair row)    -> w [8, L, L] bf16
              ln_v      (LN(m) . Wv, head-major v [8 ns, L, S 8 / ns])
              o = w v   (cuBLAS, the MSA rows in ns chunks: pwa_sm80's broadcast product)
              gate_out  (LN(m) . Wg recomputed, sigmoid, o * g into the out projection, dropout, residual)
    backward  glue      (do, the gate's pre-activation gradient, dWo, dWg)
              dv = w^T do, dw = do v^T (cuBLAS; dw fp32 per chunk, summed by pair_bwd)
              dgv_bwd   (dy = dgp Wg + dv Wv, LayerNorm backward, residual gradient, dWv, dgamma, dbeta)
              pair_bwd  (softmax backward -> proj_z backward -> pair LayerNorm backward: dz, dWb, dgamma_z)

Every kernel is one of ops.cu's templates: the MSA side at d_msa 128 from ``pwa_sm80``'s own extension (its (128, 8) builds); the pair
side at d_pair 448 / 512 and the MSA side at 192 launched by ``sm80/x8_ops.cu``. Contract (``refusal``): capability 8.0 (the RTX 5090 is not served by this path), bf16 msa [1, S, L, d_msa]
and pair [1, L, L, d_pair], L a multiple of 16, an optional bool key mask [1, L]; training up to L 1024, inference up to 8192.
"""

from __future__ import annotations

import torch

from foldjet_engine.kernels import _msa_card as _card
from foldjet_engine.kernels._compile import device_constant
from foldjet_engine.kernels._nvcc import build_failed
from foldjet_engine.kernels._streams import record_stream as _record_stream

HEADS, D_HIDDEN, HC = 8, 8, 64
TRAIN_MAX_LEN = 1024  # pair_bwd keeps a row of logits per head in shared memory (sm80.MAX_LEN)
INFER_MAX_LEN = 8192  # pair_fwd stages the logits in its output rows past the shared-memory row (sm80.MAX_LEN_INFER)
WIDTHS = ((128, 512), (192, 448))  # (d_msa, d_pair)


@device_constant
def _loads() -> bool:
    try:
        _x8()
        if _card.small_smem():
            from foldjet_engine.kernels.pair_weighted_averaging.cuda import gemm_sm120

            gemm_sm120.ext()
    except Exception as exc:
        build_failed("sm_80 MSAPairWeightedAveraging extra widths", exc)
        return False
    return True


def supported(d_msa: int, d_pair: int, n_head: int, d_hidden: int) -> bool:
    return n_head == HEADS and d_hidden == D_HIDDEN and (d_msa, d_pair) in WIDTHS


def refusal(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    if torch.cuda.get_device_capability(msa.device) not in ((8, 0), (8, 6)):
        return "the 8 x 8 extra widths (128 / 512, 192 / 448) are served on the A100 (8.0) and RTX A5000 / A6000 (8.6) only"
    training = torch.is_grad_enabled() or (module.training and module.drop_msa.p_drop > 0)
    if module.ln_msa.weight is None or module.ln_pair.weight is None or module.to_bias.weight.shape != (HEADS, pair.shape[-1]):
        return "the kernels take the affine msa / pair LayerNorms and a bias-free [n_head, d_pair] logit projection"
    if msa.shape[0] != 1 or msa.shape[1] < 1:
        return f"batch {msa.shape[0]}: one sample (batch 1) with at least one MSA row"
    length = msa.shape[2]
    longest = _sm().max_len(pair.shape[-1], training) if _card.small_smem() else (TRAIN_MAX_LEN if training else INFER_MAX_LEN)
    if length % 16 or length > longest or tuple(pair.shape) != (1, length, length, pair.shape[-1]):
        return (
            f"L {length}: the kernels take L a multiple of 16 up to {longest} in {'training' if training else 'inference'} and a [1, L, L, d_pair] "
            "pair"
        )
    if mask is not None and (tuple(mask.shape) != (1, length) or mask.dtype != torch.bool):
        return "mask must be a bool [1, L] key mask"
    if 8 * msa.shape[1] * length >= 2**31:
        return f"S {msa.shape[1]} x L {length}: the head-major row index (8 S L) must fit 32 bits"
    if not _loads():
        return "the sm_80 MSAPairWeightedAveraging extra-widths extension failed to build"
    return None


# ------------------------------------------------------------------------------------------------------------- kernels
def _sm():
    from foldjet_engine.kernels.pair_weighted_averaging.cuda import sm80

    return sm80


def _msa_ext(d_msa: int):
    """The extension with the MSA-side kernels of the width: pwa_sm80's own at 128, x8_ops at 192."""
    if d_msa == 128:
        return _sm().ext()
    return _x8()


def _x8():
    from foldjet_engine.kernels.pair_weighted_averaging.cuda import extra_sm80

    return extra_sm80.x8()


def _none(like: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return like.new_empty((0,), dtype=dtype)


def _ln_v(m, lnw, lnb, wv, eps, ns):
    depth, length, _ = m.shape
    v = m.new_empty((HEADS * ns, length, depth // ns * D_HIDDEN))
    _msa_ext(m.shape[2]).ln_v(m, lnw, lnb, wv, v, _none(m, torch.float32), eps)
    return v


def _gate_out(m, o, lnw, lnb, wg, wo, keep, eps, dscale):
    out = torch.empty_like(m)
    _msa_ext(m.shape[2]).gate_out(m, o, lnw, lnb, wg, wo, _none(m, torch.bfloat16) if keep is None else keep, out, eps, dscale)
    return out


def _glue(m, dres, o, lnw, lnb, wg, wo, keep, eps, dscale):
    """pwa_sm80's glue at 8 x 8 (one channel group of 64): -> do, dgp [8 ns, L, S 8 / ns], dWo [D, 64], dWg [64, D] (fp32)."""
    depth, length, d = m.shape
    e = _msa_ext(d)
    nbx = e.bwd_grids(depth, length, d, D_HIDDEN)[0] if d == 128 else e.bwd_grids(depth, length)[0]
    do, dgp = torch.empty_like(o), torch.empty_like(o)
    part = m.new_empty((nbx, 1, 2 * d * HC), dtype=torch.float32)
    e.glue(m, dres, o, lnw, lnb, wg, wo, _none(m, torch.bfloat16) if keep is None else keep, do, dgp, part, eps, dscale)
    total = _sm().reduce_rows(part.view(nbx, -1), torch.float32)
    return do, dgp, total[: d * HC].view(d, HC), total[d * HC :].view(HC, d)


def _dgv(m, dres, dgp, dv, lnw, lnb, wg, wv, eps):
    depth, length, d = m.shape
    e = _msa_ext(d)
    nb = e.bwd_grids(depth, length, d, D_HIDDEN)[1] if d == 128 else e.bwd_grids(depth, length)[1]
    dm = torch.empty_like(m)
    part = m.new_empty((nb, HC * d + 2 * d), dtype=torch.float32)
    e.dgv_bwd(m, dres, dgp, dv, lnw, lnb, wg, wv, dm, part, eps)
    total = _sm().reduce_rows(part, torch.float32)
    return dm, total[: HC * d].view(HC, d), total[HC * d : HC * d + d], total[HC * d + d :]


def _expand(w: torch.Tensor, ns: int) -> torch.Tensor:
    return w if ns == 1 else w.unsqueeze(1).expand(HEADS, ns, *w.shape[1:]).reshape(HEADS * ns, *w.shape[1:])


def _contract(w: torch.Tensor, v: torch.Tensor, ns: int) -> torch.Tensor:
    """o = w v on the chunked head-major layout ([8 ns, L, S 8 / ns]): pwa_sm80's broadcast product (w shared by the chunks of a head)."""
    if _card.small_smem():
        from foldjet_engine.kernels.pair_weighted_averaging.cuda import gemm_sm120

        o = gemm_sm120.contract(w, v)
        return o if o is not None else torch.bmm(_expand(w, ns), v)
    return _sm().broadcast_bmm(w, v) if ns > 1 else torch.bmm(w, v)


def _weights(leaves):
    from foldjet_engine.kernels import _capture

    lnm_w, lnm_b, wv, wg, lnz_w, _, wb, wo = leaves
    bf, f32 = torch.bfloat16, torch.float32
    params = (lnm_w, lnm_b, wv, wg, lnz_w, wb, wo)
    return _capture.param_forms(
        "pwa_extra_sm80",
        params,
        lambda: (
            lnm_w.detach().to(f32).contiguous(),
            lnm_b.detach().to(f32).contiguous(),
            wv.detach().to(bf).contiguous(),
            wg.detach().to(bf).contiguous(),
            lnz_w.detach().to(f32).contiguous(),
            torch.zeros(lnz_w.shape, dtype=f32, device=lnz_w.device),
            wb.detach().to(bf).contiguous(),
            wo.detach().to(bf).contiguous(),
        ),
    )


def _key(mask: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """The pair kernels' key mask: uint8 [L] (empty: every key valid)."""
    return _none(like, torch.uint8) if mask is None else mask[0].contiguous().view(torch.uint8)



def _forward(msa, pair, mask, leaves, eps_m, eps_z, keep, dscale, save):
    from foldjet_engine.kernels.integrations import pwa_wide_sm80

    lnm_w, lnm_b, wv, wg, lnz_w, lnz_b, wb, wo = _weights(leaves)
    m, z = msa[0], pair[0]
    _, length, _ = m.shape
    ns = _sm().pick_split(m.shape[0])
    main, side = torch.cuda.current_stream(), pwa_wide_sm80._side_stream(msa.device)
    side.wait_stream(main)
    with torch.cuda.stream(side):  # the pair side beside ln_v
        w = z.new_empty((HEADS, length, length))
        _x8().pair_fwd(z, _key(mask, z), lnz_w, lnz_b, wb, w, eps_z)
    _record_stream(w, main)
    v = _ln_v(m, lnm_w, lnm_b, wv, eps_m, ns)
    main.wait_stream(side)
    o = _contract(w, v, ns)
    out = _gate_out(m, o, lnm_w, lnm_b, wg, wo, keep, eps_m, dscale)
    return out.unsqueeze(0), ((w, v, o, ns) if save else None)


def update_inference(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    from foldjet_engine.kernels.integrations import pwa_sm80

    with torch.cuda.device(msa.device), torch.autocast("cuda", enabled=False):
        return _forward(
            msa.contiguous(), pair.contiguous(), mask, pwa_sm80._leaves(module), float(module.ln_msa.eps), float(module.ln_pair.eps), None, 1.0, False
        )[0]


# ------------------------------------------------------------------------------------------------------------- training
def _pair_bwd(z, w, dw, mask, lnw, lnb, wb, eps):
    """sm80.pair_bwd at d_pair 448 / 512: -> dz bf16, dWb [8, DZ], dgamma, dbeta [DZ] (fp32)."""
    length, _, dz_ = z.shape
    dz = torch.empty_like(z)
    pm = z.new_empty((length, HEADS * dz_), dtype=torch.float32)
    ps = z.new_empty((length, HEADS), dtype=torch.float32)
    _x8().pair_bwd(z, w, dw, _key(mask, z), lnw, lnb, wb, dz, pm, ps, eps)
    big_m = _sm().reduce_rows(pm, torch.float32).view(HEADS, dz_)
    s = _sm().reduce_rows(ps, torch.float32)
    wbf = wb.float()
    return dz, lnw[None, :] * big_m + lnb[None, :] * s[:, None], (wbf * big_m).sum(0), (wbf * s[:, None]).sum(0)


def _backward(dy, msa, pair, mask, leaves, eps_m, eps_z, keep, dscale, saved):
    lnm_w, lnm_b, wv, wg, lnz_w, lnz_b, wb, wo = _weights(leaves)
    w, v, o, ns = saved
    m, z = msa[0], pair[0]
    dres = dy[0].contiguous()
    do, dgp, dwo, dwg = _glue(m, dres, o, lnm_w, lnm_b, wg, wo, keep, eps_m, dscale)
    del o
    dv = torch.bmm(_expand(w, ns).transpose(1, 2), do)  # [8 ns, L(j), S 8 / ns]
    dw = torch.bmm(do, v.transpose(1, 2), out_dtype=torch.float32)  # [8 ns, L, L]: the chunks' partial products (summed by pair_bwd)
    del do, v
    dm, dwv, dgm, dbm = _dgv(m, dres, dgp, dv, lnm_w, lnm_b, wg, wv, eps_m)
    del dgp, dv
    dz, dwb, dgz, dbz = _pair_bwd(z, w, dw, mask, lnz_w, lnz_b, wb, eps_z)
    grads = (dgm, dbm, dwv, dwg, dgz, dbz, dwb, dwo)
    return dm.unsqueeze(0), dz.unsqueeze(0), [t.to(p.dtype) for t, p in zip(grads, leaves, strict=True)]


class _Training(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eps_m, eps_z, p_drop, msa, pair, mask, *leaves):
        keep, dscale = None, 1.0
        if p_drop > 0:  # Dropout(broadcast_dim=1): one keep decision per (token, channel), shared by the MSA rows (pwa_sm80's draw)
            keep = (torch.rand(msa.shape[2], msa.shape[3], device=msa.device) > p_drop).to(torch.bfloat16)
            dscale = 1.0 / (1.0 - p_drop)
        with torch.autocast("cuda", enabled=False):
            out, saved = _forward(msa, pair, mask, list(leaves), eps_m, eps_z, keep, dscale, True)
        ctx.args, ctx.saved = (eps_m, eps_z, keep, dscale), saved
        ctx.save_for_backward(msa, pair, mask, *leaves)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        msa, pair, mask, *leaves = ctx.saved_tensors
        eps_m, eps_z, keep, dscale = ctx.args
        with torch.autocast("cuda", enabled=False):
            dm, dz, grads = _backward(dy.contiguous(), msa, pair, mask, leaves, eps_m, eps_z, keep, dscale, ctx.saved)
        ctx.saved = None
        return (None, None, None, dm, dz, None, *grads)


def update_train(leaves, msa, pair, mask, eps_m, eps_z, p_drop) -> torch.Tensor:
    return _Training.apply(eps_m, eps_z, p_drop, msa.contiguous(), pair.contiguous(), mask, *leaves)
