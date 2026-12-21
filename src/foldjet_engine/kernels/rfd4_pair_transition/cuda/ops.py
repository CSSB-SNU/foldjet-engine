"""RFD4-Proteina's PairTransition on H100 (sm_90a), forward and backward::

    xn  = LN(z)                                (gamma, beta, eps 1e-5)
    r   = m * relu(xn W1^T + b1)               W1 [HID, D]; r is stored 0 on masked rows (the backward relies on it)
    out = m * (z + r W2^T + b2)                W2 [D, HID], m the pair mask (0 / 1) of the row

(upstream ``PairReprUpdate``: ``z = mask(z + PairTransition(z, mask))`` with ``PairTransition = linear_2(relu(linear_1(LN z))) * mask``;
the same value for a 0 / 1 mask.)  Kernels (``pt90.cu`` and its headers), D 384 / HID 768 (other widths: the generic pt90 GEMM):

    inference   lnf (lnf90.cuh): the LayerNorm FOLDED into the first GEMM -- rs (z . W') - rs mean u + v with W' = bf16(W1 o gamma),
                u = rowsum W', v = W1 beta + b1 (lnf_prep) -- the GEMM reads the raw z tile, no LN pass, no xn;
                then res_mask_swp (swp90.cuh: bias + row mask + residual epilogue, software-pipelined under the next tile's MMAs).
    training    ln_fwd (generic sm_90a Transition) -> relu_bias (pt90 GEMM, row mask) -> res_mask_swp; saves xn, rstd, c1, r.
    backward    drelu_swp: dpre = (dy W2) * (r > 0) with db1 = column sums from its fp32 epilogue (dy needs no mask: r is 0 on
                masked rows); dW2 = dy^T r, dW1 = dpre^T xn as fp32-output cuBLAS; dxn = dpre W1 cuBLAS; ln_bwd_mask: the LayerNorm
                backward + m dy, with dgamma / dbeta / db2 = sum m dy as deterministic per-CTA partials.
training v3 (TRAIN_V3, D 384 / HID 768; agents/pt2/NOTES.md): lnf_prep (W', u, v, W'^T, bf16 W2, W2^T) -> lnf with the statistics
                saved (rstd, c1; no xn) -> res_mask_swp;  backward drelu_swp with the row scale rstd (dps = rstd dpre) -> dW2 = dy^T r,
                Gx = dps^T x (cuBLAS fp32) -> lnb (lnb90.cuh: dps W' GEMM with the LayerNorm backward + m dy in its epilogue, db2
                partials) -> fin (G = Gx - rowmean Gx = dpre^T xhat, dW1 = G o gamma + db1 beta^T, dgamma = sum_h W1 o G, dbeta = db1 W1).
    skipping    (SKIP) live_blocks: device-side lists of the 128-row blocks with any unmasked row; lnf / res_mask_swp / drelu_swp /
                lnb run the live blocks only and write 0 to the skipped rows of r, out, dps, dz themselves (FOLD_DEAD: their idle producer
                warps, concurrent with the GEMM; else zero_dead launches) (exact: all 0 there).
bf16 activations; the parameters may be fp32 masters (cast to bf16 for the GEMMs, gradients returned in the parameter dtype).
Measurements and the rejected variants (lnr90.cuh: LN in place in the resident tile; relu_swp; lnf for training): agents/pt/NOTES.md.
"""

from __future__ import annotations

import contextlib
import functools
from pathlib import Path

import torch

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._grad_into import grad_slots
from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

_dir = Path(__file__).parent
_generic = _dir.parent.parent / "transition" / "cuda" / "generic_sm90a"
#: output columns per GEMM tile (128 / 192 / 256; the output width a multiple of it), per launch
TILES = {"relu": 128, "res": 128, "drelu": 128}


@functools.lru_cache(maxsize=1)
def _ext():
    ensure_cuda_home()
    return load_extension(
        name="rfd4_pair_transition_sm90a",
        sources=[str(_dir / "pt90.cu")],
        extra_cuda_cflags=[*host_flags(), "-std=c++17", "-O3", *gencodes("90a"), f"-I{_generic.parent / 'anthropic_v5'}", f"-I{_generic}",
                           "--expt-relaxed-constexpr", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                           "-U__CUDA_NO_BFLOAT162_OPERATORS__"],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def _ln():
    from foldjet_engine.kernels.transition.cuda.fused_generic_sm90a import _ext as generic

    return generic()


def supported(z: torch.Tensor, w1: torch.Tensor) -> str | None:
    """None when the kernels take this call, else why not."""
    if not z.is_cuda or torch.cuda.get_device_capability(z.device) != (9, 0):
        return "the H100 (sm_90a) kernels"
    if z.dtype != torch.bfloat16:
        return f"activation dtype {z.dtype} (bf16 only)"
    d, hid = z.shape[-1], w1.shape[0]
    if d % 128 or hid % 128 or d > 1024:
        return f"D {d} / HID {hid}: multiples of 128, D <= 1024"
    return None


# ------------------------------------------------------------------------------------------------------------ the launches (opaque)
#: LayerNorm inside the first GEMM (``lnr90.cuh``, D 384, HID a multiple of 256), per mode: {save (training): bool, no save: bool};
#: otherwise ln_fwd + relu_bias (measured per mode, see NOTES.md)
LNR = {True: False, False: False}
#: lnr90 kernel variant (lnr90.cuh VAR bits)
LNR_VAR = 0
#: the software-pipelined-epilogue GEMMs (swp90.cuh) for res_mask / drelu where built (D 384, HID 768)
SWP = True
#: CTAs per SM of the masked LayerNorm backward
LNB_CTAS = 2


def _use_lnr(d: int, hid: int, save: bool) -> bool:
    return LNR[bool(save)] and d == 384 and hid % 256 == 0


def _use_swp(d: int, hid: int) -> bool:
    return SWP and d == 384 and hid == 768


def _fwd_fake(z2, gamma, beta, w1, b1, w2, b2, m, eps, save):
    M, D = z2.shape
    f32 = torch.float32
    xn = torch.empty_like(z2) if (save or not _use_lnr(D, w1.shape[0], save)) else z2.new_empty((1, D))
    return (torch.empty_like(z2), xn, z2.new_empty((M if save else 1,), dtype=f32),
            z2.new_empty((M if save else 1,), dtype=f32), z2.new_empty((M, w1.shape[0])))


@opaque(fake=_fwd_fake, name="rfd4_pair_transition_fwd")
def _fwd(z2: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
         b2: torch.Tensor, m: torch.Tensor, eps: float, save: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(out, xn, rstd, c1, r) of z2 [M, D]; r = m * relu(...) (masked rows 0, which the backward relies on)."""
    D, HID = z2.shape[1], w1.shape[0]
    if _use_lnr(D, HID, save):
        r, xn, rstd, c1 = _ext().lnr(z2, gamma, beta, w1, b1, m, float(eps), bool(save), LNR_VAR)
    else:
        xn, rstd, c1 = _ln().ln_fwd(z2, gamma, beta, float(eps), bool(save))
        r = _ext().relu_bias(xn, w1, b1, m, TILES["relu"])
    out = _ext().res_mask_swp(r, w2, b2, z2, m, _NOLIVE(z2), _NOLIVE(z2)) if _use_swp(D, HID) else _ext().res_mask(r, w2, b2, z2, m, TILES["res"])
    return out, xn, rstd, c1, r


#: inference: the LayerNorm folded into the first GEMM (``lnf90.cuh``, D 384, HID 768) -- no LayerNorm pass, no xn
LNF = True
#: lnf90 kernel variant (bit 3: each CTA walks the N tiles from its own start)
LNF_VAR = 8


def _NOLIVE(t: torch.Tensor) -> torch.Tensor:
    return t.new_empty((0,), dtype=torch.int32)


#: ``shared_live`` on: one block list per scope (False: one per call, as before)
SHARE_LIVE = True
_SHARED_LIVE: list = []


@contextlib.contextmanager
def shared_live(m: torch.Tensor):
    """Within the block ``_live`` of a mask at this address and shape is made once: a trunk pass (no autograd) runs all its PairTransitions
    over one pair mask (7 launches of ``live_blocks`` of an RFD4 pass, one needed). The caller guarantees the mask is not written to
    inside the block. A graph captured inside the block makes the lists in the graph, once per replay."""
    if not (SKIP and SHARE_LIVE) or torch.is_grad_enabled():
        yield
        return
    _SHARED_LIVE.append([(m.data_ptr(), m.numel(), m.dtype), None])
    try:
        yield
    finally:
        _SHARED_LIVE.pop()


def _live(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(live, dead) block lists of the row mask (device-side, no host sync), or empty ones when SKIP is off."""
    if SKIP:
        shared = _SHARED_LIVE[-1] if _SHARED_LIVE else None
        key = (m.data_ptr(), m.numel(), m.dtype)
        if shared is not None and shared[0] == key and shared[1] is not None:
            return shared[1]
        lists = tuple(_ext().live_blocks(m))
        if shared is not None and shared[0] == key:
            shared[1] = lists
        return lists
    return _NOLIVE(m), _NOLIVE(m)


def _fold(dead: torch.Tensor) -> torch.Tensor:
    """The dead list handed to a kernel that zeroes those rows itself (FOLD_DEAD), else an empty one (zero_dead launches)."""
    return dead if (SKIP and FOLD_DEAD) else _NOLIVE(dead)


def _use_lnf(d: int, hid: int) -> bool:
    return LNF and d == 384 and hid == 768


def _fwd_eval_fake(z2, gamma, beta, w1, b1, w2, b2, m, eps):
    return torch.empty_like(z2)


@opaque(fake=_fwd_eval_fake, name="rfd4_pair_transition_fwd_eval")
def _fwd_eval(z2: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
              b2: torch.Tensor, m: torch.Tensor, eps: float) -> torch.Tensor:
    """out of z2 [M, D] without saving anything: lnf (w1 in its stored dtype: gamma is folded into it in fp32) + res_mask_swp."""
    from foldjet_engine.kernels._capture import param_forms

    # W' and (u, v) are forms of the parameters: made once, a captured replay re-runs lnf_prep no more
    wp, uv = param_forms("rfd4_pt_lnf_prep", (w1, gamma, beta, b1), lambda: tuple(_ext().lnf_prep(w1, gamma, beta, b1, False, w1.new_empty((0,)))[:2]),
                         capture_reads_eager=True)
    live, dead = _live(m)
    r = _ext().lnf(z2, wp, uv, m, float(eps), False, gamma, beta, LNF_VAR, live, _NOLIVE(z2))[0]
    out = _ext().res_mask_swp(r, w2, b2, z2, m, live, _fold(dead))
    if SKIP and not FOLD_DEAD:
        _ext().zero_dead(dead, out, _NOLIVE(z2))                  # the skipped (fully masked) blocks: out = 0
    return out


def _drelu_fake(dy, w2t, r):
    return torch.empty_like(r), r.new_empty((r.shape[1],), dtype=torch.float32)


@opaque(fake=_drelu_fake, name="rfd4_pair_transition_drelu")
def _drelu(dy: torch.Tensor, w2t: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(dpre, db1): dpre = (dy W2) * (r > 0) in one GEMM (the ReLU backward in its epilogue; r is 0 on masked rows, so dy needs no
    mask), db1 = column sums of dpre from the GEMM's fp32 epilogue (per-CTA partials, summed here in a fixed order)."""
    if _use_swp(dy.shape[1], r.shape[1]):
        dpre, part = _ext().drelu_swp(dy, w2t, r, dy.new_empty((0,), dtype=torch.float32), _NOLIVE(dy), _NOLIVE(dy))
        bn = 128
    else:
        dpre, part = _ext().drelu(dy, w2t, r, TILES["drelu"])
        bn = TILES["drelu"]
    return dpre, part.view(-1, r.shape[1] // bn, bn).sum(0).reshape(-1)


def _ln_bwd_fake(dxn, x, dy, m, rstd, c1, gamma):
    D = x.shape[1]
    return torch.empty_like(x), x.new_empty((3, D), dtype=torch.float32)


@opaque(fake=_ln_bwd_fake, name="rfd4_pair_transition_ln_bwd")
def _ln_bwd(dxn: torch.Tensor, x: torch.Tensor, dy: torch.Tensor, m: torch.Tensor, rstd: torch.Tensor, c1: torch.Tensor,
            gamma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(dx, [dgamma; dbeta; db2]): the LayerNorm backward with m dy added to dx (the residual branch), db2 = sum m dy."""
    dx, part = _ext().ln_bwd_mask(dxn, x, dy, m, rstd, c1, gamma, LNB_CTAS)
    return dx, part.sum(1)


class _PairTransition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, m, gamma, beta, w1, b1, w2, b2, eps):
        shape = z.shape
        z2 = z.reshape(-1, shape[-1])
        m1 = m.reshape(-1).to(torch.float32).contiguous()
        w1b, w2b = w1.to(torch.bfloat16).contiguous(), w2.to(torch.bfloat16).contiguous()
        out, xn, rstd, c1, r = _fwd(z2, gamma.float().contiguous(), beta.float().contiguous(), w1b, b1.float().contiguous(), w2b,
                                    b2.float().contiguous(), m1, eps, True)
        ctx.save_for_backward(z2, m1, xn, rstd, c1, r, gamma, w1b, w2b)
        ctx.shape, ctx.dtypes = shape, (gamma.dtype, beta.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype)
        return out.view(shape)

    @staticmethod
    def backward(ctx, dy):
        z2, m1, xn, rstd, c1, r, gamma, w1b, w2b = ctx.saved_tensors
        dy2 = dy.reshape(-1, z2.shape[1]).to(torch.bfloat16).contiguous()
        dpre, db1 = _drelu(dy2, w2b.t().contiguous(), r)               # [M, HID] = (dy W2) * (r > 0), one GEMM; db1 from its epilogue
        dw2 = torch.mm(dy2.t(), r, out_dtype=torch.float32)            # [D, HID] = dT^T r (r is 0 on masked rows: dT = m dy not needed)
        dw1 = torch.mm(dpre.t(), xn, out_dtype=torch.float32)          # [HID, D]
        dxn = torch.mm(dpre, w1b)                                      # [M, D]
        dz, cols = _ln_bwd(dxn, z2, dy2, m1, rstd, c1, gamma.float().contiguous())
        dgamma, dbeta, db2 = cols[0], cols[1], cols[2]
        tg, tb, t1, tb1, t2, tb2 = ctx.dtypes
        return (dz.view(ctx.shape), None, dgamma.to(tg), dbeta.to(tb), dw1.to(t1), db1.to(tb1), dw2.to(t2), db2.to(tb2), None)


# ------------------------------------------------------------------------------------------------ training v3 (agents/pt2/NOTES.md)
#: training with the LayerNorm folded into GEMM1 (lnf, statistics only: no xn) and its backward fused into the dxn GEMM (lnb):
#:   forward   lnf_prep (W' = bf16(W1 o gamma), u, v, W'^T) -> lnf (r, rstd, c1) -> res_mask_swp
#:   backward  drelu_swp with the row scale rstd: dps = rstd dpre, db1 = column sums of dpre;  dW2 = dy^T r;  Gx = dps^T x (cuBLAS fp32);
#:             lnb: dz = LN backward of q = dps W' + m dy (+ db2 partials);  G = Gx - rowmean(Gx) = dpre^T xhat (sum_k xhat = 0);
#:             dW1 = G o gamma + db1 beta^T, dgamma = sum_h W1 o G, dbeta = db1 W1   (xn = xhat gamma + beta, dxn = dpre W1)
TRAIN_V3 = True
#: skip the fully masked 128-row blocks (exact: out, r, dps, dz are 0 there; zero_dead writes those rows)
SKIP = True
#: the zeroing of the skipped blocks done inside lnf / res_mask_swp / drelu_swp / lnb by their idle producer warps (no zero_dead launches)
FOLD_DEAD = True
LNB_VAR = 0


def _use_v3(d: int, hid: int) -> bool:
    return TRAIN_V3 and d == 384 and hid == 768


def _fwd3_fake(z2, gamma, beta, w1, b1, w2, b2, m, eps):
    M, D = z2.shape
    f32 = torch.float32
    return (torch.empty_like(z2), z2.new_empty((M, w1.shape[0])), z2.new_empty((M,), dtype=f32), z2.new_empty((M,), dtype=f32),
            z2.new_empty((D, w1.shape[0])), z2.new_empty((w1.shape[0], D)), z2.new_empty(((M + 127) // 128 + 1,), dtype=torch.int32),
            z2.new_empty(((M + 127) // 128 + 1,), dtype=torch.int32))


@opaque(fake=_fwd3_fake, name="rfd4_pair_transition_fwd3")
def _fwd3(z2: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
          b2: torch.Tensor, m: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(out, r, rstd, c1, W'^T, W2^T): the training forward with the LayerNorm folded into GEMM1 (w1, w2 in their stored dtype:
    one prep launch makes W', u, v, W'^T and the bf16 W2, W2^T)."""
    wp, uv, wpt, w2b, w2t = _ext().lnf_prep(w1, gamma, beta, b1, True, w2)
    live, dead = _live(m)
    r, _, rstd, c1 = _ext().lnf(z2, wp, uv, m, float(eps), True, gamma, beta, LNF_VAR | 128, live, _fold(dead))
    out = _ext().res_mask_swp(r, w2b, b2, z2, m, live, _fold(dead))
    if SKIP and not FOLD_DEAD:
        _ext().zero_dead(dead, r, out)                            # skipped blocks: r = 0 (read by dW2 and the drelu gate), out = 0
    return out, r, rstd, c1, wpt, w2t, live, dead


#: the parameter (gamma, beta, w1, b1, w2, b2: bits of into_mask / add_mask) of each gradient of _bwd3 after dz
_BWD3_PARAM = (4, 2, 3, 0, 1, 5)


def _bwd3_fake(dy, w2t, r, rstd, z2, wpt, m, c1, gamma, beta, w1, live, dead, into, into_mask, add_mask):
    D, HID = z2.shape[1], r.shape[1]
    f32 = torch.float32
    shapes = ((D, HID), (HID, D), (HID,), (D,), (D,), (D,))
    return (torch.empty_like(z2), *(z2.new_empty(0, dtype=f32) if into_mask & (1 << p) else z2.new_empty(s, dtype=f32)
                                    for p, s in zip(_BWD3_PARAM, shapes, strict=True)))


@opaque(fake=_bwd3_fake, name="rfd4_pair_transition_bwd3", mutates_args=("into",))
def _bwd3(dy: torch.Tensor, w2t: torch.Tensor, r: torch.Tensor, rstd: torch.Tensor, z2: torch.Tensor, wpt: torch.Tensor, m: torch.Tensor,
          c1: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w1: torch.Tensor, live: torch.Tensor, dead: torch.Tensor,
          into: list[torch.Tensor], into_mask: int, add_mask: int
          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dz, dW2, dW1, db1, dgamma, dbeta, db2), all fp32 but dz; the gradient of a parameter with an into_mask bit (_BWD3_PARAM) is
    written into its tensor of ``into`` (in parameter order; added where add_mask has the bit) and an empty placeholder returned."""
    slots = dict(zip([p for p in range(6) if into_mask & (1 << p)], into, strict=True))
    dps, p1 = _ext().drelu_swp(dy, w2t, r, rstd, live, _fold(dead))                # dps = rstd dpre, p1: db1 partials
    if 4 in slots and not add_mask & (1 << 4):
        torch.mm(dy.t(), r, out_dtype=torch.float32, out=slots[4])
        dw2 = dy.new_empty(0, dtype=torch.float32)
    elif 4 in slots:
        slots[4].add_(torch.mm(dy.t(), r, out_dtype=torch.float32))
        dw2 = dy.new_empty(0, dtype=torch.float32)
    else:
        dw2 = torch.mm(dy.t(), r, out_dtype=torch.float32)
    if SKIP and not FOLD_DEAD:
        _ext().zero_dead(dead, dps, _NOLIVE(dps))                 # skipped blocks: dps = 0 (read by the Gx GEMM)
    gx = torch.mm(dps.t(), z2, out_dtype=torch.float32)
    dz, p2 = _ext().lnb(dps, wpt, z2, dy, m, rstd, c1, LNB_VAR, live, _fold(dead))
    if SKIP and not FOLD_DEAD:
        _ext().zero_dead(dead, dz, _NOLIVE(dz))
    order = _BWD3_PARAM[1:]   # fin outputs: dW1, db1, dgamma, dbeta, db2
    none = gx.new_empty(0)
    outs = [slots.get(p, none) for p in order]
    add = sum(1 << i for i, p in enumerate(order) if p in slots and add_mask & (1 << p))
    dw1, db1, dgamma, dbeta, db2 = _ext().fin(gx, p1, p2, gamma, beta, w1, outs, add)
    return dz, dw2, dw1, db1, dgamma, dbeta, db2


class _PairTransition3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, m, gamma, beta, w1, b1, w2, b2, eps):
        shape = z.shape
        z2 = z.reshape(-1, shape[-1])
        m1 = m.reshape(-1).to(torch.float32).contiguous()
        wdt = torch.bfloat16 if (w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16) else torch.float32
        w1c, w2c = w1.to(wdt).contiguous(), w2.to(wdt).contiguous()
        gf, bf = gamma.float().contiguous(), beta.float().contiguous()
        out, r, rstd, c1, wpt, w2t, live, dead = _fwd3(z2, gf, bf, w1c, b1.float().contiguous(), w2c, b2.float().contiguous(), m1, eps)
        ctx.save_for_backward(z2, m1, rstd, c1, r, wpt, w2t, w1c, gf, bf, live, dead)
        ctx.shape, ctx.dtypes = shape, (gamma.dtype, beta.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype)
        ctx.params = (gamma, beta, w1, b1, w2, b2)
        return out.view(shape)

    @staticmethod
    def backward(ctx, dy):
        z2, m1, rstd, c1, r, wpt, w2t, w1c, gf, bf, live, dead = ctx.saved_tensors
        dy2 = dy.reshape(-1, z2.shape[1]).to(torch.bfloat16).contiguous()
        fp32 = sum(1 << i for i, t in enumerate(ctx.dtypes) if t == torch.float32)
        into, into_mask, add_mask = grad_slots(ctx.params, fp32)
        dz, dw2, dw1, db1, dgamma, dbeta, db2 = _bwd3(dy2, w2t, r, rstd, z2, wpt, m1, c1, gf, bf, w1c, live, dead, into, into_mask, add_mask)
        # written / added into the parameters' .grad by the kernels where they take it (_grad_into)
        grads = [dgamma, dbeta, dw1, db1, dw2, db2]
        ctx.params = None
        grads = [None if into_mask & (1 << i) else g.to(t) for i, (g, t) in enumerate(zip(grads, ctx.dtypes))]
        return (dz.view(ctx.shape), None, *grads, None)


def pair_transition(z, m, gamma, beta, w1, b1, w2, b2, eps=1e-5):
    """``m * (z + linear_2(relu(linear_1(LN z))))`` on the H100 kernels; z [..., D] bf16, m [...] (0 / 1, z's leading shape)."""
    if not torch.is_grad_enabled():
        shape = z.shape
        z2 = z.reshape(-1, shape[-1]).contiguous()
        m1 = m.reshape(-1).to(torch.float32).contiguous()
        g, bt, bb1, bb2 = gamma.float().contiguous(), beta.float().contiguous(), b1.float().contiguous(), b2.float().contiguous()
        # the bf16 W2 is a cached form of the parameter: a captured replay re-runs no cast
        from foldjet_engine.kernels._capture import param_forms

        w2b = param_forms("rfd4_pt_w2_bf16", (w2,), lambda: w2.to(torch.bfloat16).contiguous(), capture_reads_eager=True)
        if _use_lnf(z2.shape[1], w1.shape[0]) and w1.dtype in (torch.float32, torch.bfloat16):
            out = _fwd_eval(z2, g, bt, w1.contiguous(), bb1, w2b, bb2, m1, eps)
        else:
            out, *_ = _fwd(z2, g, bt, w1.to(torch.bfloat16).contiguous(), bb1, w2b, bb2, m1, eps, False)
        return out.view(shape)
    if _use_v3(z.shape[-1], w1.shape[0]):
        return _PairTransition3.apply(z.contiguous(), m, gamma, beta, w1, b1, w2, b2, eps)
    return _PairTransition.apply(z.contiguous(), m, gamma, beta, w1, b1, w2, b2, eps)
