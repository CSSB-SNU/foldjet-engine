"""RFD4-Proteina AE blocks, forward and backward on H100: ``aet.cu`` LayerNorm row kernels + tok.cu's attention / SwiGLU + cuBLAS.

The training sibling of :mod:`.ops` (eval only). The block is upstream's ``MultiheadAttnAndTransition`` with norm type ``layer_norm`` and no
pair bias (token 768, 12 x 64, cond 128, sequential, both residuals, q / k LayerNorm), the one of the AE's encoder and decoder::

    x0 = m x;  a = m (LN(x0) sigmoid(pg1 + bg1) + b1);  h = LN(a) wn + bn                                R1
    P  = h [Wq; Wk; Wv; Wg]^T + [bq; bk; bv; bg]                                                          cuBLAS
    qn = LN(q) wq + bq,  kn = LN(k) wk + bk                                                               R2
    og = sigmoid(g) softmax(qn kn^T / 8 + mask bias) v                                                    attention (tok.cu)
    y1 = og Wo^T + bo                                                                                     cuBLAS
    x1 = m (y1 sigmoid(ps1) + m x0);  t = m (LN(x1) sigmoid(pg2 + bg2) + b2)                              R3
    U  = t Win^T;  hs = silu(U_z) U_u;  y2 = hs Wout^T;  out = m (y2 sigmoid(ps2) + x1)                  cuBLAS + SwiGLU + R4 (tok.cu)

:class:`AEBlock` is one autograd Function per block (analytic backward: fp32 row math, bf16 storage, fp32 weight gradients, fixed-order
sums only: bitwise repeatable); :class:`AECond` computes every block's cond-only factors from one cond, as :class:`rfd4_token.cuda.ops.CondMods`
does for RMSNorm. The mask bias is upstream's mask-only one: -1e4 on the masked keys of a valid query, none on a masked query's row.
The weights' bf16 copies are cached per parameter set and refreshed when a parameter's version counter moves, never under graph capture.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

from foldjet_engine.kernels.rfd4_token.cuda import ops as tok

_dir = Path(__file__).parent


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6" if arch == "sm86" else "9.0")
    return load_extension(name=f"rfd4_aet_{arch}", sources=[str(_dir / "aet.cu")], verbose=False,
                extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "--expt-relaxed-constexpr",
                                                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-lineinfo"]),
                extra_cflags=["-std=c++17", "-O3"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def supported(x: torch.Tensor, cond: torch.Tensor, heads: int, dim_head: int) -> str | None:
    """None when :class:`AEBlock` serves the call, else the reason."""
    if not (x.is_cuda and torch.cuda.get_device_capability(x.device) in ((9, 0), (8, 6))):
        return "H100 (sm_90) or Ampere (sm_86) only"
    if x.dim() != 3 or x.shape[-1] != 768:
        return "token width 768 only (row kernels)"
    if cond.dim() != 3 or cond.shape[-1] != 128 or cond.shape[:2] != x.shape[:2]:
        return "cond [B, N, 128] only"
    if heads * dim_head != 768 or dim_head != 64:
        return "head width 64"
    if x.shape[1] % 64 or x.shape[1] > 512 or (x.shape[0] * x.shape[1]) % 4:
        return "N a multiple of 64, <= 512"
    return None


def mask_bias(mask: torch.Tensor, heads: int) -> torch.Tensor:
    """Upstream's mask-only attention bias, [B, H, N, N] bf16: -1e4 on the masked keys of a valid query, 0 elsewhere."""
    valid = mask.bool()
    pair = valid[:, :, None] & valid[:, None, :]
    bias = torch.where(pair | ~valid[:, :, None], 0.0, -1e4)
    return bias[:, None].expand(-1, heads, -1, -1).to(torch.bfloat16).contiguous()


def _byte_mask(mask: torch.Tensor) -> torch.Tensor:
    m8 = mask.reshape(-1).contiguous()
    return m8.view(torch.uint8) if m8.dtype == torch.bool else m8.to(torch.uint8)


def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().float().contiguous()


class AEBlock(torch.autograd.Function):
    """One block; see the module docstring. ``ya`` / ``yb`` / ``ys``: the cond-only pre-activations of :class:`AECond` ([B, N, 2D] bf16)."""

    @staticmethod
    def forward(ctx, x, bias, ya, yb, ys, bga, bgb, mask, wn, bn, wq, bq, wk, bk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout, eps, train):
        E, Et = ext(), tok.ext()
        B, N, D = x.shape
        M, H = B * N, bias.shape[1]
        dev = x.device
        x2 = x.reshape(M, D).contiguous()
        ya2, yb2, ys2 = (t.reshape(M, 2 * D) for t in (ya, yb, ys))
        assert ya2.stride(1) == 1 and yb2.stride(1) == 1 and ys2.stride(1) == 1
        m8 = _byte_mask(mask)
        nq, ng, F2 = Wqkv.shape[0], Wg.shape[0], Win.shape[0]
        flat, csd = tok.bf16_flat([Wqkv, Wg, bqkv, bg, bo, Wo, Win, Wout], split=5)
        Wcat, bcat, bo16, Wo16, Win16, Wout16 = tok._split(flat, [(nq + ng, D), (nq + ng,), (D,), (D, D), (F2, D), (D, F2 // 2)])
        f32 = dict(device=dev, dtype=torch.float32)
        bga, bgb = _f32(bga), _f32(bgb)
        wn, bn, wq, bq, wk, bk = (_f32(t) for t in (wn, bn, wq, bq, wk, bk))
        h = torch.empty(M, D, device=dev, dtype=torch.bfloat16)
        st1, stq = torch.empty(M, 4, **f32), torch.empty(M, 4, **f32)
        st3 = torch.empty(M, 2, **f32)
        E.r1_fwd(x2, m8, ya2, bga, wn, bn, h, st1, eps)
        P = torch.addmm(bcat, h, Wcat.t())                            # [M, 4D] q | k | v | g
        QK = torch.empty(M, 2 * D, device=dev, dtype=torch.bfloat16)
        E.qk_fwd(P, wq, bq, wk, bk, QK, stq, eps)
        OG = torch.empty(M, D, device=dev, dtype=torch.bfloat16)
        O = torch.empty_like(OG) if train else OG
        lse = torch.empty(B, H, N, **f32) if train else st3
        Et.attn_fwd(QK, P, bias, O, OG, lse, train, tok.FWD_KS if (N // 64) % 2 == 0 else 1)
        if csd is not None:
            csd.join()                       # Wo / Win / Wout cast on the side stream meanwhile
        y1 = torch.addmm(bo16, OG, Wo16.t())
        x1 = torch.empty_like(h, dtype=torch.bfloat16 if train else torch.float32)
        t = torch.empty_like(h)
        E.r3_fwd(y1, x2, m8, yb2, bgb, ys2, x1, t, st3, eps)
        U = torch.mm(t, Win16.t())                                    # [M, 2F]
        hs = torch.empty(M, F2 // 2, device=dev, dtype=torch.bfloat16)
        Et.swiglu_fwd(U, hs)
        y2 = torch.mm(hs, Wout16.t())
        out = torch.empty_like(h)
        Et.r4_fwd(y2, x1, ys2, m8, out)
        if train:
            ctx.save_for_backward(x2, bias, ya2, yb2, ys2, bga, bgb, m8, wn, wq, wk, Wcat, Wo16, Win16, Wout16, h, P, QK, O, OG, lse, y1, x1, t, U, hs, y2,
                                  st1, stq, st3)
            ctx.meta = (B, N, D, H, ya.shape, yb.shape, ys.shape, nq, [tok._key(v) for v in (ya, yb, ys)])
        return out.view(B, N, D)

    @staticmethod
    def backward(ctx, dout):
        E, Et = ext(), tok.ext()
        (x2, bias, ya2, yb2, ys2, bga, bgb, m8, wn, wq, wk, Wcat, Wo16, Win16, Wout16, h, P, QK, O, OG, lse, y1, x1, t, U, hs, y2,
         st1, stq, st3) = ctx.saved_tensors
        B, N, D, H, ashape, bshape, sshape, nq, keys = ctx.meta
        M, dev = B * N, x2.device
        bfl = dict(device=dev, dtype=torch.bfloat16)
        f32 = dict(device=dev, dtype=torch.float32)
        do2 = dout.reshape(M, D).to(torch.bfloat16).contiguous()
        sd = tok._Side(dev)
        # the cond gradients go straight into AECond's buffers when the inputs came from it
        gs = [tok._SLOTS.get(k) for k in keys]
        gs = [g if g is not None else torch.empty(s, **bfl) for g, s in zip(gs, (ashape, bshape, sshape))]
        dya, dyb, dys = gs
        dya2, dyb2, dys2 = (g.reshape(M, 2 * D) for g in gs)
        assert all(a.data_ptr() == b.data_ptr() for a, b in zip((dya2, dyb2, dys2), gs))
        dy2 = torch.empty(M, D, **bfl)
        Et.r4_bwd(do2, y2, ys2, m8, dy2, dys2)
        dWout = sd.run(tok._wg, dy2, hs)
        dhs = torch.mm(dy2, Wout16)
        dU = torch.empty_like(U)
        Et.swiglu_bwd(dhs, U, dU)
        dWin = sd.run(tok._wg, dU, t)
        dt = torch.mm(dU, Win16)
        dy1 = torch.empty(M, D, **bfl)
        dx0p = torch.empty(M, D, **f32)
        bpart = torch.empty(M // 4, D, **f32)
        E.r3_bwd(dt, do2, x1, st3, yb2, bgb, ys2, y1, m8, dy1, dyb2, dys2, dx0p, bpart)
        dWo = sd.run(tok._wg, dy1, OG)
        dog = torch.mm(dy1, Wo16)
        dO = torch.empty(M, D, **bfl)
        Dd = torch.empty(B, H, N, **f32)
        dP = torch.empty(M, 4 * D, **bfl)
        Et.attn_prep(dog, O, P, dO, dP, Dd, N, H)
        NT = N // 64
        QS = tok.BWD_QS if NT % 2 == 0 else 1
        dbias = torch.empty_like(bias)                       # the mask bias is a constant: written, not used
        dqp = torch.empty(NT, M, D, **f32)
        dkf, dvf = torch.empty(QS, M, D, **f32), torch.empty(QS, M, D, **f32)
        Et.attn_bwd(QK, P, dO, bias, lse, Dd, dbias, dqp, dkf, dvf)
        qkpart = torch.empty(M // 4, 4 * D, **f32)
        E.qk_bwd(dqp, dkf, dvf, P, wq, wk, stq, dP, qkpart)
        dWcat = sd.run(tok._wg, dP, h)
        dh = torch.mm(dP, Wcat)
        dx = torch.empty(M, D, **bfl)
        npart = torch.empty(M // 4, D, **f32)
        E.r1_bwd(dh, x2, m8, ya2, bga, wn, st1, dx0p, dx, dya2, npart)
        dbcat, dbo, dqkw, dqkb, dwn, dbn = (torch.empty(n, **f32) for n in (4 * D, D, 2 * D, 2 * D, D, D))
        Et.colsum_multi([dP, bpart, qkpart[:, :2 * D], qkpart[:, 2 * D:], npart, dh], [dbcat, dbo, dqkw, dqkb, dwn, dbn], tok._tickets(dev))
        sd.join()
        return (dx.view(B, N, D), None, dya, dyb, dys, None, None, None, dwn, dbn, dqkw[:D], dqkb[:D], dqkw[D:], dqkb[D:],
                dWcat[:nq], dbcat[:nq], dWcat[nq:], dbcat[nq:], dWo, dbo, dWin, dWout, None, None)


def ae_block(x, bias, ya, yb, ys, bga, bgb, mask, wn, bn, wq, bq, wk, bk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout, eps=1e-5):
    """See :class:`AEBlock`; x / ya / yb / ys bf16 (cast here if not), bias from :func:`mask_bias`, mask [B, N] bool."""
    bf = torch.bfloat16
    train = torch.is_grad_enabled() and any(t.requires_grad for t in (x, ya, yb, ys, wn, Wqkv, Wo, Win, Wout))
    return AEBlock.apply(x.to(bf), bias, ya.to(bf), yb.to(bf), ys.to(bf), bga, bgb, mask, wn, bn, wq, bq, wk, bk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout,
                         float(eps), train)


# ------------------------------------------------------------------------------------------------ cond side of all blocks
class AECond(torch.autograd.Function):
    """forward(cond [B, N, 128], eps, L, train, *params), params per AdaLN k = 2 l + (0 attention, 1 transition) of block l:
    (norm_cond.weight, norm_cond.bias, to_gamma.weight, to_gamma.bias, to_beta.weight, scale.weight, scale.bias) -> per block (ya, yb, ys)
    [B, N, 2D] bf16: y{a,b} = LN(cond) wc + bc, then [to_gamma; to_beta]^T + [b_gamma; 0] (one batched GEMM over the 2 L AdaLNs),
    ys = cond [Ws_1; Ws_2]^T + bs."""

    @staticmethod
    def forward(ctx, cond, eps, L, train, *params):
        E = ext()
        B, N, C = cond.shape
        M, K = B * N, 2 * L
        dev = cond.device
        P7 = [params[7 * k: 7 * k + 7] for k in range(K)]
        D = P7[0][2].shape[0]
        segs = []
        for p in P7:
            segs += [p[2], p[4]]                 # [to_gamma; to_beta] per AdaLN
        for p in P7:
            segs.append(p[5])                    # output scales, (l, k) order
        for p in P7:
            segs.append(p[6])
        flat = tok.bf16_flat(segs)
        Wab, Ws, bs = tok._split(flat, [(K, 2 * D, C), (K * D, C), (K * D,)])
        wc = torch.stack([p[0].detach().float() for p in P7])                 # [K, C]
        bc = torch.stack([p[1].detach().float() for p in P7])
        c16 = cond.reshape(M, C).to(torch.bfloat16).contiguous()
        chs = torch.empty(K, M, C, device=dev, dtype=torch.bfloat16)
        cst = torch.empty(M, 2, device=dev, dtype=torch.float32)
        E.cond_fwd(c16, wc, bc, chs, cst, eps)
        Yab = torch.bmm(chs, Wab.transpose(1, 2))                               # [K, M, 2D]; b_gamma is added by AEBlock
        Ys = torch.addmm(bs, c16, Ws.t())                                      # [M, K D] = [M, L, 2D]
        Ys3 = Ys.view(M, L, 2 * D)
        outs = []
        for l in range(L):
            outs += [Yab[2 * l].view(B, N, 2 * D), Yab[2 * l + 1].view(B, N, 2 * D), Ys3[:, l].view(B, N, 2 * D)]
        if train:
            gab = torch.empty_like(Yab)
            gsb = torch.empty_like(Ys)
            gs3 = gsb.view(M, L, 2 * D)
            slots = []
            for l in range(L):
                for o, g in ((outs[3 * l], gab[2 * l].view(B, N, 2 * D)), (outs[3 * l + 1], gab[2 * l + 1].view(B, N, 2 * D)),
                             (outs[3 * l + 2], gs3[:, l].view(B, N, 2 * D))):
                    k_ = tok._key(o)
                    tok._SLOTS[k_] = g
                    slots.append((k_, g))
            ctx.slots = slots
            ctx.gbuf = (gab, gsb)
            ctx.save_for_backward(c16, chs, cst, wc, Wab, Ws)
            ctx.meta = (B, N, C, D, L, cond.dtype)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        E, Et = ext(), tok.ext()
        c16, chs, cst, wc, Wab, Ws = ctx.saved_tensors
        B, N, C, D, L, cdt = ctx.meta
        M, K = B * N, 2 * L
        gab, gsb = ctx.gbuf
        for k_, _ in ctx.slots:
            tok._SLOTS.pop(k_, None)
        # every gradient should be the slot itself (written in place by AEBlock); anything else is copied in (None: zeros)
        for (k_, slot), g in zip(ctx.slots, grads):
            if g is None:
                slot.zero_()
            elif g.data_ptr() != slot.data_ptr():
                slot.copy_(g)
        ctx.slots = ctx.gbuf = None
        sd = tok._Side(gab.device)
        dWab = sd.run(lambda a, b: torch.bmm(a.transpose(1, 2), b, torch.float32), gab, chs)   # [K, 2D, C]
        dchs = torch.bmm(gab, Wab, torch.float32)                             # [K, M, C]
        gs2 = gsb.view(M, K * D)
        dWs = sd.run(tok._wg, gs2, c16)                                       # [K D, C]
        dcs = torch.mm(gs2, Ws, out_dtype=torch.float32)                      # [M, C]
        dbab = torch.empty(K, D, device=gab.device, dtype=torch.float32)
        dbs = torch.empty(K * D, device=gab.device, dtype=torch.float32)
        Et.colsum_multi([gab[k, :, :D] for k in range(K)] + [gs2], list(dbab.unbind(0)) + [dbs], tok._tickets(gab.device))
        dcond = torch.empty(M, C, device=gab.device, dtype=torch.float32)
        dwc = torch.empty(K, C, device=gab.device, dtype=torch.float32)
        dbc = torch.empty(K, C, device=gab.device, dtype=torch.float32)
        E.cond_bwd(dchs, c16, cst, wc, dcs, dcond, dwc, dbc)
        sd.join()
        out = [dcond.view(B, N, C).to(cdt), None, None, None]
        dWs3 = dWs.view(K, D, C)
        dbs2 = dbs.view(K, D)
        for k in range(K):
            out += [dwc[k], dbc[k], dWab[k, :D], dbab[k], dWab[k, D:], dWs3[k], dbs2[k]]
        return tuple(out)


def ae_cond(blocks: list[dict], cond: torch.Tensor, eps: float):
    """``blocks``: per block the parameter dict of ``rfd4_ae._block_params``. Returns per block (ya, yb, ys)."""
    flat = [b[k] for b in blocks for pre in ("a", "t") for k in (f"{pre}_nc_w", f"{pre}_nc_b", f"{pre}_g_w", f"{pre}_g_b", f"{pre}_b_w", f"{pre}_s_w", f"{pre}_s_b")]
    L = len(blocks)
    train = torch.is_grad_enabled() and (cond.requires_grad or any(p.requires_grad for p in flat))
    outs = AECond.apply(cond, float(eps), L, train, *flat)
    return [tuple(outs[3 * l: 3 * l + 3]) for l in range(L)]


def ae_trunk(blocks: list[dict], x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor, eps: float = 1e-5, heads: int = 12) -> torch.Tensor:
    """All the blocks of an AE encoder / decoder, differentiable: x [B, N, 768], cond [B, N, 128], mask [B, N] bool -> bf16 [B, N, 768]."""
    bias = mask_bias(mask, heads)
    mods = ae_cond(blocks, cond, eps)
    x = x.to(torch.bfloat16)
    for b, (ya, yb, ys) in zip(blocks, mods, strict=True):
        x = ae_block(x, bias, ya, yb, ys, b["a_g_b"], b["t_g_b"], mask, b["nn_w"], b["nn_b"], b["q_w"], b["q_b"], b["k_w"], b["k_b"], b["qkv_w"], b["qkv_b"],
                     b["g_w"], b["g_b"], b["o_w"], b["o_b"], b["in_w"], b["out_w"], eps)
    return x
