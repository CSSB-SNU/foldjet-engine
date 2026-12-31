"""Selected H100 bidirectional training kernels, callable from installed modules.

D128 forward saves x_n, left/right, tri, output LN statistics, and packed weights;
its backward uses the selected CUDA B1/B7 bodies and four cuBLAS contractions.
D256/384/512 use ``h100_wide_training`` (its own saved set). Every call owns its
saved tensors; there is no global activation or weight cache.
"""

import os
import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as _H100_BMM
from foldjet_engine.kernels.trimul_inproj.cuda._h100_bmm_lt_bidir import LT_BIDIR
from torch.autograd.function import once_differentiable
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda import h100_wide_training as WIDE

BIDIR_K1_V2 = os.environ.get("FJE_BIDIR_K1_V2", "1") != "0"
BIDIR_B1_V2 = os.environ.get("FJE_BIDIR_B1_V2", "1") != "0"
BIDIR_B7_V2 = os.environ.get("FJE_BIDIR_B7_V2", "1") != "0"
BIDIR_B1B7_V4 = os.environ.get("FJE_BIDIR_B1B7_V4", "1") != "0"

_BIDIR_FP8_CACHE: dict = {}
_ZT_FP8_STATES: dict = {}


def _get_zt_fp8_state(key, device):
    st = _ZT_FP8_STATES.get(key)
    if st is None:
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8

        if len(_ZT_FP8_STATES) >= 64:
            _ZT_FP8_STATES.pop(next(iter(_ZT_FP8_STATES)))
        st = F8.BidirFP8State.create(device, headroom=1.25, fast_accum=True)
        _ZT_FP8_STATES[key] = st
    return st


def _use_zt_fp8(n: int, x: torch.Tensor, mask: torch.Tensor, direction: int = 0) -> bool:
    """Zero-Transpose tc8_bidir_sm90 FP8 beats BF16 at both L=384 (-36 us) and L=768 (-163 us) with upd_rms <= 3.7%."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as _S

    return bool(_S.TRIMUL_FP8 and direction == 0 and x.shape[-1] == 128 and x.shape[0] == 1 and mask.ndim == 1 and n in (384, 768))


def _cache_bidir_fp8(ab: torch.Tensor, entry) -> None:
    if len(_BIDIR_FP8_CACHE) >= 32:
        _BIDIR_FP8_CACHE.pop(next(iter(_BIDIR_FP8_CACHE)))
    _BIDIR_FP8_CACHE[(ab.data_ptr(), tuple(ab.shape))] = entry


def _backward_transposes(leaves):
    """W^T of (W_l, W_lg, W_r, W_rg, W_g) for B1/B7. Row-major front weights are read in place by B7 (no copies; None);
    the column-major storage makes these transposes views."""
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_b7 import front_row_major

    from ._h100_pack import dense_native

    copy = dense_native if T.preserve_d128_training() else lambda w: w.contiguous()
    front = [None] * 4 if front_row_major(leaves) else [copy(w.t()) for w in leaves[1:5]]
    return front + [copy(leaves[5].t())]


def _data(leaves, mask, ds, *, packed=None, for_backward=False):
    x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    n = x.shape[1]
    # Batched samples (x [B, n, n, 128], B > 1): tokens b-major, rows = B n of the slow token axis; a token mask [B n], a pair mask
    # [B n, n] and the dropout scale [B n, 128] carry one block per sample (B = 1: the single-sample shapes).
    rows = x.shape[0] * n
    # The same packed weights feed K1 and B7. Save this small, per-forward
    # tensor in autograd instead of rebuilding it during backward. It is never
    # cached across optimizer steps or shared between outstanding forwards.
    w1 = packed
    if w1 is None:
        w1 = x.new_empty((1024, 128))
        T.pack_into(w1, wl, wlg, wr, wrg)
    if T.preserve_d128_training() and mask.ndim != 1 and not for_backward:
        from ._h100_pack import dense_native

        mask = dense_native(mask.reshape(rows, n), torch.float32)
    return dict(
        n=n,
        x=x,
        leaves=leaves,
        # A token mask [n] goes to K1 and B7 as is (they form m[i] & m[j]); a pair mask keeps the old contract.
        mask=mask if mask.ndim == 1 else mask.reshape(rows, n) if for_backward else mask.reshape(rows, n).float(),
        ds=ds.reshape(rows, 128),
        wt=_backward_transposes(leaves) if for_backward else [],
        wp=wp,
        gi=gi,
        bi=bi,
        go=go,
        bo=bo,
        w1=w1,
    )


def _fold(t, n):
    """[c, B n, n] -> [c B, n, n] (a view): the samples join the channel planes in cuBLAS's batch dim (B = 1: the same shape)."""
    return t.view(-1, n, n)


def _contract(ab, n, direction=0, site_ptr: int = 0):
    """Planes [512, B n, n] -> tri [256, B n, n]: outgoing (left right^T) on the first 128 channels, incoming (left^T right) on the
    rest, every sample in the same two cuBLAS calls. direction 1 / 2 (a single-direction module with hidden 256 = 2 D: per token
    the bidirectional shapes, see ``bidirectional_trimul``): planes [left | right] (256 each), all 256 channels outgoing / incoming
    in one call."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as _S

    tri = ab.new_empty((256, ab.shape[1], n))
    f = lambda t: _fold(t, n)
    if _S.TRIMUL_FP8 and n >= 1280 and n % 64 == 0:
        from foldjet_engine.kernels.trimul_inproj.cuda import _h100_fp8 as _FP8

        site = (site_ptr, direction, n, ab.shape[1])
        if direction in (1, 2):
            l8, l8t, sl = _FP8.quant_dual_e4m3_delayed(f(ab[:256]), (*site, "l"))
            r8, r8t, sr = _FP8.quant_dual_e4m3_delayed(f(ab[256:]), (*site, "r"))
            _cache_bidir_fp8(ab, (site, (l8, l8t, sl, r8, r8t, sr)))
            if direction == 1:
                _FP8.contract_e4m3_scaled(l8, r8, f(tri), sl, sr)
            else:
                _FP8.contract_e4m3_scaled(l8t, r8t, f(tri), sl, sr)
        else:
            lo8, lo8t, slo = _FP8.quant_dual_e4m3_delayed(f(ab[:128]), (*site, "lo"))
            ro8, ro8t, sro = _FP8.quant_dual_e4m3_delayed(f(ab[256:384]), (*site, "ro"))
            li8, li8t, sli = _FP8.quant_dual_e4m3_delayed(f(ab[128:256]), (*site, "li"))
            ri8, ri8t, sri = _FP8.quant_dual_e4m3_delayed(f(ab[384:]), (*site, "ri"))
            _cache_bidir_fp8(ab, (site, (lo8, lo8t, slo, ro8, ro8t, sro, li8, li8t, sli, ri8, ri8t, sri)))
            _FP8.contract_e4m3_scaled(lo8, ro8, f(tri[:128]), slo, sro)
            _FP8.contract_e4m3_scaled(li8t, ri8t, f(tri[128:]), sli, sri)
        return tri
    if direction == 1:
        _H100_BMM.contract(f(ab[:256]), f(ab[256:]).transpose(-1, -2), f(tri), table=LT_BIDIR)
    elif direction == 2:
        _H100_BMM.contract(f(ab[:256]).transpose(-1, -2), f(ab[256:]), f(tri), table=LT_BIDIR)
    else:
        _H100_BMM.contract(f(ab[:128]), f(ab[256:384]).transpose(-1, -2), f(tri[:128]), table=LT_BIDIR)
        _H100_BMM.contract(f(ab[128:256]).transpose(-1, -2), f(ab[384:]), f(tri[128:]), table=LT_BIDIR)
    return tri


def _contract_grads(ab, dt, n, direction=0, site_ptr: int = 0):
    """dl / dr (the gradients of the left / right planes) from dt, pairing the planes as ``_contract``."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as _S

    dl = torch.empty_like(dt)
    dr = torch.empty_like(dt)
    f = lambda t: _fold(t, n)  # batched samples: every sample in the same cuBLAS calls
    if _S.TRIMUL_FP8 and n >= 1280 and n % 64 == 0:
        from foldjet_engine.kernels.trimul_inproj.cuda import _h100_fp8 as _FP8

        cached = _BIDIR_FP8_CACHE.get((ab.data_ptr(), tuple(ab.shape)))
        site = (site_ptr, direction, n, ab.shape[1])
        if direction in (1, 2):
            if cached is not None and cached[0] == site:
                l8, l8t, sl, r8, r8t, sr = cached[1]
            else:
                l8, l8t, sl = _FP8.quant_dual_e4m3_delayed(f(ab[:256]), (*site, "l"))
                r8, r8t, sr = _FP8.quant_dual_e4m3_delayed(f(ab[256:]), (*site, "r"))
            dt8, dt8t, sdt = _FP8.quant_dual_e4m3_delayed(f(dt), (*site, "dt"))
            if direction == 1:
                _FP8.contract_e4m3_scaled(dt8, r8t, f(dl), sdt, sr)
                _FP8.contract_e4m3_scaled(dt8t, l8t, f(dr), sdt, sl)
            else:
                _FP8.contract_e4m3_scaled(r8, dt8, f(dl), sr, sdt)
                _FP8.contract_e4m3_scaled(l8, dt8t, f(dr), sl, sdt)
            for tag in ("l", "r", "dt"):
                st = _FP8.get_delayed_scale_state((*site, tag))
                if st is not None:
                    _FP8.update_delayed_scale(st)
        else:
            if cached is not None and cached[0] == site:
                lo8, lo8t, slo, ro8, ro8t, sro, li8, li8t, sli, ri8, ri8t, sri = cached[1]
            else:
                lo8, lo8t, slo = _FP8.quant_dual_e4m3_delayed(f(ab[:128]), (*site, "lo"))
                ro8, ro8t, sro = _FP8.quant_dual_e4m3_delayed(f(ab[256:384]), (*site, "ro"))
                li8, li8t, sli = _FP8.quant_dual_e4m3_delayed(f(ab[128:256]), (*site, "li"))
                ri8, ri8t, sri = _FP8.quant_dual_e4m3_delayed(f(ab[384:]), (*site, "ri"))
            dto8, dto8t, sdto = _FP8.quant_dual_e4m3_delayed(f(dt[:128]), (*site, "dto"))
            dti8, dti8t, sdti = _FP8.quant_dual_e4m3_delayed(f(dt[128:]), (*site, "dti"))
            _FP8.contract_e4m3_scaled(dto8, ro8t, f(dl[:128]), sdto, sro)
            _FP8.contract_e4m3_scaled(dto8t, lo8t, f(dr[:128]), sdto, slo)
            _FP8.contract_e4m3_scaled(ri8, dti8, f(dl[128:]), sri, sdti)
            _FP8.contract_e4m3_scaled(li8, dti8t, f(dr[128:]), sli, sdti)
            for tag in ("lo", "ro", "li", "ri", "dto", "dti"):
                st = _FP8.get_delayed_scale_state((*site, tag))
                if st is not None:
                    _FP8.update_delayed_scale(st)
        return dl, dr
    if direction == 1:
        _H100_BMM.contract(f(dt), f(ab[256:]), f(dl), table=LT_BIDIR)
        _H100_BMM.contract(f(dt).transpose(-1, -2), f(ab[:256]), f(dr), table=LT_BIDIR)
    elif direction == 2:
        _H100_BMM.contract(f(ab[256:]), f(dt).transpose(-1, -2), f(dl), table=LT_BIDIR)
        _H100_BMM.contract(f(ab[:256]), f(dt), f(dr), table=LT_BIDIR)
    else:
        _H100_BMM.contract(f(dt[:128]), f(ab[256:384]), f(dl[:128]), table=LT_BIDIR)
        _H100_BMM.contract(f(dt[:128]).transpose(-1, -2), f(ab[:128]), f(dr[:128]), table=LT_BIDIR)
        _H100_BMM.contract(f(ab[384:]), f(dt[128:]).transpose(-1, -2), f(dl[128:]), table=LT_BIDIR)
        _H100_BMM.contract(f(ab[128:256]), f(dt[128:]), f(dr[128:]), table=LT_BIDIR)
    return dl, dr


def _can_k1_v2(d) -> bool:
    n = d["n"]
    wq = d["leaves"][1:5]
    return (
        BIDIR_K1_V2
        and n >= 256
        and n % 64 == 0
        and d["x"].dtype == torch.bfloat16
        and all(w.shape == (256, 128) and w.dtype == torch.bfloat16 and w.is_contiguous() for w in wq)
    )


def _front(d, *, save_xn: bool = False):
    """D128 front: input LayerNorm + gated projections -> planes [512, n, n] (uses self-paced wave-balanced
    ``k1self_bidir`` when supported, else falls back to tuned inference K1)."""
    if d["x"].shape[-1] != 128:
        raise NotImplementedError("h100_training._front: D128 only")
    if _can_k1_v2(d):
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_front_v2 as K1V2

        return K1V2.front_bidir(
            d["x"],
            d["mask"],
            d["gi"],
            d["bi"],
            wq=d["leaves"][1:5],
            save_xn=save_xn,
        )
    if save_xn:
        raise RuntimeError("_front(save_xn=True) requires k1self_bidir")
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_infer_kernel as K
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_inference as INF

    n = d["n"]
    x = d["x"]
    bsz = x.shape[0]
    rows = bsz * n
    # batched samples: one K1 over the B samples stacked along the slow token axis (planes [512, B n, n]), as at D64
    ab = x.new_empty((512, rows, n))
    cfg = (2, 64, 4, 2) if n == 128 else K.TILE_TABLE[("sm_90a", 128, 256, "b")]["k1"]
    w = {
        "w1": d["w1"],
        "ln_in_w": d["gi"],
        "ln_in_b": d["bi"],
        "ln_out_w": d["go"],
        "ln_out_b": d["bo"],
        "wo": d["wp"],
        "wg": d["leaves"][5],
    }
    mask = d["mask"]
    INF._kernels().k1(
        x[0] if bsz == 1 else x.view(rows, n, 128),
        mask if mask.ndim == 1 else mask.reshape(rows, n).float(),
        w,
        ab,
        N=n,
        Np=n,
        cz=128,
        ch=256,
        cfg=cfg,
        lnm=2,
        eps=1e-5,
        cache={},
        token_mask=mask.ndim == 1,
        rows=None if bsz == 1 else rows,
    )
    return ab


def _use_direct_fp8(n: int, x: torch.Tensor, mask: torch.Tensor) -> bool:
    """Direct FP8 K1 (TMN_K1_F8) beats BF16 and separate-pass quant_dual at L >= 1024 (at L=384/768 BF16 is faster)."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as _S

    return bool(_S.TRIMUL_FP8 and x.shape[-1] == 128 and x.shape[0] == 1 and mask.ndim == 1 and n >= 1024 and n % 64 == 0)


def _front_fp8(d, site):
    """D128 direct-FP8 front: emits e4m3 planes [512, n, n] directly from TMN_K1_F8 (half the write BW, zero BF16 ab)."""
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_fp8 as _FP8
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_direct as DIRECT

    n = d["n"]
    x = d["x"]
    leaves = d["leaves"]
    weights = [w.contiguous() for w in leaves[1:5]]
    mask = d["mask"].to(torch.bool).contiguous()
    xs = x.new_empty((n * n, 2), dtype=torch.float32)
    abq = torch.empty((512, n, n), dtype=torch.float8_e4m3fn, device=x.device)

    k1_key = (*site, "k1")
    state = _FP8.get_k1_fp8_state(k1_key)
    if state is None:
        state = _FP8.init_k1_fp8_state(k1_key, x.device, channels=512)
        scale, qinv, amax = state
        # Probe once with qinv=1 to calibrate pow2 scale with 2x headroom, then emit calibrated e4m3 planes.
        DIRECT.front(x, weights, mask, d["gi"], d["bi"], abq, xs, qinv=qinv, transposed=False, wcache=None, amax=amax)
        _FP8.update_k1_fp8_scale(state)
        DIRECT.front(x, weights, mask, d["gi"], d["bi"], abq, xs, qinv=qinv, transposed=False, wcache=None, amax=amax)
        return abq, scale
    scale, qinv, amax = state
    DIRECT.front(x, weights, mask, d["gi"], d["bi"], abq, xs, qinv=qinv, transposed=False, wcache=None, amax=amax)
    return abq, scale


def _contract_fp8(abq, n, direction, scale):
    """Contract direct-FP8 e4m3 planes [512, n, n] -> tri [256, n, n] BF16."""
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_fp8 as _FP8

    tri = torch.empty((256, abq.shape[1], n), dtype=torch.bfloat16, device=abq.device)
    if direction == 1:
        _FP8.contract_e4m3_scaled(abq[:256], abq[256:], tri, scale, scale)
    elif direction == 2:
        _FP8.contract_e4m3_scaled(_FP8.transpose_e4m3(abq[:256]), _FP8.transpose_e4m3(abq[256:]), tri, scale, scale)
    else:
        _FP8.contract_e4m3_scaled(abq[:128], abq[256:384], tri[:128], scale, scale)
        li8t = _FP8.transpose_e4m3(abq[128:256])
        ri8t = _FP8.transpose_e4m3(abq[384:])
        _FP8.contract_e4m3_scaled(li8t, ri8t, tri[128:], scale, scale)
    return tri


def _contract_grads_fp8(abq, dt, n, direction, site_ptr: int):
    """Backward contractions from saved direct-FP8 e4m3 planes abq [512, n, n] and BF16 dt [256, n, n]."""
    from foldjet_engine.kernels.trimul_inproj.cuda import _h100_fp8 as _FP8

    dl = torch.empty_like(dt)
    dr = torch.empty_like(dt)
    site = (site_ptr, direction, n, abq.shape[1])
    k1_state = _FP8.get_k1_fp8_state((*site, "k1"))
    if k1_state is None:
        raise RuntimeError("Direct FP8 backward missing calibrated K1 scale state")
    scale = k1_state[0]
    if direction in (1, 2):
        dt8, dt8t, sdt = _FP8.quant_dual_e4m3_delayed(dt, (*site, "dt"))
        if direction == 1:
            _FP8.contract_e4m3_scaled(dt8, _FP8.transpose_e4m3(abq[256:]), dl, sdt, scale)
            _FP8.contract_e4m3_scaled(dt8t, _FP8.transpose_e4m3(abq[:256]), dr, sdt, scale)
        else:
            _FP8.contract_e4m3_scaled(abq[256:], dt8, dl, scale, sdt)
            _FP8.contract_e4m3_scaled(abq[:256], dt8t, dr, scale, sdt)
        st = _FP8.get_delayed_scale_state((*site, "dt"))
        if st is not None:
            _FP8.update_delayed_scale(st)
    else:
        dto8, dto8t, sdto = _FP8.quant_dual_e4m3_delayed(dt[:128], (*site, "dto"))
        dti8, dti8t, sdti = _FP8.quant_dual_e4m3_delayed(dt[128:], (*site, "dti"))
        ro8t = _FP8.transpose_e4m3(abq[256:384])
        lo8t = _FP8.transpose_e4m3(abq[:128])
        _FP8.contract_e4m3_scaled(dto8, ro8t, dl[:128], sdto, scale)
        _FP8.contract_e4m3_scaled(dto8t, lo8t, dr[:128], sdto, scale)
        _FP8.contract_e4m3_scaled(abq[384:], dti8, dl[128:], scale, sdti)
        _FP8.contract_e4m3_scaled(abq[128:256], dti8t, dr[128:], scale, sdti)
        for tag in ("dto", "dti"):
            st = _FP8.get_delayed_scale_state((*site, tag))
            if st is not None:
                _FP8.update_delayed_scale(st)
    _FP8.update_k1_fp8_scale(k1_state)
    return dl, dr


def _forward_fake(leaves, mask, ds, direction=0):
    """Return output, activations, FP32 LN statistics and per-forward weight pack."""
    x = leaves[0]
    n = x.shape[1]
    d = x.shape[-1]
    if WIDE.supports(d, n):
        return [torch.empty_like(x), *WIDE.saved_like(x, selected=T.bidi_training(x))]
    rows = x.shape[0] * n  # batched samples: planes [c, B n, n], statistics [2 B n n]
    ab_dtype = torch.float8_e4m3fn if (_use_direct_fp8(n, x, mask) or _use_zt_fp8(n, x, mask, direction)) else x.dtype
    return [
        torch.empty_like(x),
        x.new_empty((4 * d, rows, n), dtype=ab_dtype),
        x.new_empty((2 * d, rows, n)),
        torch.empty_like(x),
        x.new_empty((2 * rows * n,), dtype=torch.float32),
        x.new_empty((8 * d, d)),
        x.new_empty((0,), dtype=torch.float32),
    ]


# Op names carry the saved-tensor contract: the wide port replaced the old wide saves,
# so previously compiled artifacts must not bind to these operators.
@opaque(fake=_forward_fake, name="trimul_h100_train_fwd_wide_port")
def forward(leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, direction: int = 0) -> list[torch.Tensor]:
    """Run training forward with independently owned saved activations (direction: ``_contract``)."""
    x = leaves[0]
    n = x.shape[1]
    D = x.shape[-1]
    with T.native_context(x.device), T.preserved_d128_context(T.d128_training(x, bidirectional=True)), T.preserved_bidi_context(x):
        if WIDE.supports(D, n):
            return WIDE.forward(leaves, mask, ds)
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_output as O

        d = _data(leaves, mask, ds)
        if _use_zt_fp8(n, x, mask, direction):
            from foldjet_engine.kernels.trimul_inproj.cuda import h100_tc8_bidir as TC8

            st = _get_zt_fp8_state((d["wp"].data_ptr(), n, x.device.index), x.device)
            y, ab, tri, xn, ro, w1 = TC8._zt_bidir_fp8_fwd(leaves, mask, ds, st)
            return [y, ab, tri, xn, ro, w1, x.new_empty((0,), dtype=torch.float32)]
        if _use_direct_fp8(n, x, mask):
            site = (d["wp"].data_ptr(), direction, n, n)
            ab, scale = _front_fp8(d, site)
            tri = _contract_fp8(ab, n, direction, scale)
            y, s = O.output(d, tri, ln=3, stats=2, method=-1)
            xn = s["xn"].reshape_as(x)
        elif _can_k1_v2(d):
            ab, xn = _front(d, save_xn=True)
            tri = _contract(ab, n, direction, site_ptr=d["wp"].data_ptr())
            y, s = O.output(d, tri, ln=2, stats=2, method=-1)
            xn = xn.reshape_as(x)
        else:
            # Same K1 body/schedule as the selected training reference.
            ab = _front(d)
            tri = _contract(ab, n, direction, site_ptr=d["wp"].data_ptr())
            y, s = O.output(d, tri, ln=3, stats=2, method=-1)
            xn = s["xn"].reshape_as(x)
        return [y, ab, tri, xn, s["ro"], d["w1"], x.new_empty((0,), dtype=torch.float32)]


def _forward_nograd_fake(leaves, mask, ds, direction=0):
    """y like x."""
    return torch.empty_like(leaves[0])


@opaque(fake=_forward_nograd_fake, name="trimul_h100_dropout_nograd_wide_port")
def forward_nograd(leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, direction: int = 0) -> torch.Tensor:
    """Preserve training dropout/residual without backward-only D128 saves."""
    x = leaves[0]
    n, width = x.shape[1], x.shape[-1]
    with T.native_context(x.device), T.preserved_d128_context(T.d128_training(x, bidirectional=True)), T.preserved_bidi_context(x):
        if WIDE.supports(width, n):
            return WIDE.forward(leaves, mask, ds)[0]
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_output as O

        skip_pack = (
            BIDIR_K1_V2
            and n >= 256
            and n % 64 == 0
            and x.dtype == torch.bfloat16
            and all(w.shape == (256, 128) and w.dtype == torch.bfloat16 and w.is_contiguous() for w in leaves[1:5])
        )
        d = _data(leaves, mask, ds, packed=x.new_empty((0, 0)) if skip_pack else None)
        if _use_direct_fp8(n, x, mask):
            from foldjet_engine.kernels.trimul_inproj.cuda import _h100_fp8 as _FP8

            site = (d["wp"].data_ptr(), direction, n, n)
            ab, scale = _front_fp8(d, site)
            tri = _contract_fp8(ab, n, direction, scale)
            k1_state = _FP8.get_k1_fp8_state((*site, "k1"))
            if k1_state is not None:
                _FP8.update_k1_fp8_scale(k1_state)
        else:
            ab = _front(d)
            tri = _contract(ab, n, direction, site_ptr=d["wp"].data_ptr())
        return O.output(d, tri, ln=0, stats=0, method=-1)[0]


def _backward_fake(leaves, mask, ds, saved, dy, fp32_dw=False, native=False, direction=0):
    """Match each differentiable input gradient shape and dtype."""
    grads = [torch.empty_like(t, dtype=torch.float32 if fp32_dw and 1 <= i <= 6 else t.dtype) for i, t in enumerate(leaves)]
    if leaves[0].shape[-1] == 128:
        # Return the common four-weight allocation once: custom ops prohibit
        # aliasing between outputs, even for disjoint views. Unbind outside the
        # custom op so autograd sees the views without any copies.
        front = leaves[0].new_empty((4, 128, 256), dtype=torch.float32 if fp32_dw else leaves[0].dtype)
        return [grads[0], front, *grads[5:]]
    return grads


@opaque(fake=_backward_fake, name="trimul_h100_train_bwd_wide_port")
def backward(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    fp32_dw: bool = False,
    native: bool = False,
    direction: int = 0,
) -> list[torch.Tensor]:
    """Run CUDA B1/B7 and contraction gradients using saved values."""
    x = leaves[0]
    n = x.shape[1]
    D = x.shape[-1]
    if WIDE.supports(D, n):
        with T.native_context(x.device), T.preserved_bidi_context(x):
            return WIDE.backward(leaves, mask, ds, saved, dy, fp32_dw)
    ab, tri, xn, stats, packed, _ = saved
    dy = dy.contiguous()
    with T.native_context(x.device), T.preserved_d128_context(native and D == 128):
        from foldjet_engine.kernels.trimul_inproj.cuda import (
            h100_b1 as B1,
            h100_b1_v2 as B1V2,
            h100_b7 as B7,
            h100_b7_v2 as B7V2,
        )

        d = _data(leaves, mask, ds, packed=packed, for_backward=True)
        d["master_weights"] = fp32_dw
        if (
            BIDIR_B1B7_V4
            and ab.dtype != torch.float8_e4m3fn
            and n >= 384
            and n % 64 == 0
            and x.shape[0] == 1
            and all(w.shape == (256, 128) and w.dtype == torch.bfloat16 and w.is_contiguous() for w in leaves[1:5])
        ):
            from foldjet_engine.kernels.trimul_inproj.cuda import h100_b1_b7_v4 as V4

            b1 = V4.B1DxnGatePlan(dict(d, x=xn), dy, tri, stats, defines={"MASTER_FP32": int(fp32_dw)})
            dxn_buf, dwg, dt, dgo, dbo, dwp = b1()
            dl, dr = _contract_grads(ab, dt, n, direction, site_ptr=d["wp"].data_ptr())
            b7 = V4.B7V4Plan(d, dy, dl, dr, dxn_buf, xn=xn)
            dx, _dwl, _dwlg, _dwr, _dwrg, dgi, dbi = b7()
            from ._h100_pack import dense_native

            return [
                dx.reshape_as(x),
                b7.dw,
                dense_native(dwg.t()) if T.preserve_d128_training() else dwg.t().contiguous(),
                dwp,
                dgi,
                dbi,
                dgo,
                dbo,
            ]
        if ab.dtype == torch.float8_e4m3fn and direction == 0 and x.shape[0] == 1 and mask.ndim == 1 and n in (384, 768):
            from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as F8
            from foldjet_engine.kernels.trimul_inproj.cuda import h100_tc8_bidir as TC8

            st = _get_zt_fp8_state((d["wp"].data_ptr(), n, x.device.index), x.device)
            b1 = F8.B1FP8Plan(dict(d, x=xn), dy, tri, stats, st.inv_scale[4:6], st.amax[4:6], master=fp32_dw)
            dg, dwg, dt8, dgo, dbo, dwp = b1()
            dl = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
            dr = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
            s_lo, s_li, s_ro, s_ri = st.scale[0, 0:1], st.scale[1, 0:1], st.scale[2, 0:1], st.scale[3, 0:1]
            s_dto, s_dti = st.scale[4, 0:1], st.scale[5, 0:1]
            fa = st.fast_accum
            TC8.contract_tc8_bidir(ab[384:], dt8[128:], dl[128:], s_ri, s_dti, "nt", fast_accum=fa)
            TC8.contract_tc8_bidir(ab[128:256], dt8[128:], dr[128:], s_li, s_dti, "nn", fast_accum=fa)
            TC8.contract_tc8_bidir(dt8[:128], ab[256:384], dl[:128], s_dto, s_ro, "nn", fast_accum=fa)
            TC8.contract_tc8_bidir(dt8[:128], ab[:128], dr[:128], s_dto, s_lo, "tn", fast_accum=fa)
            b7 = B7V2.Plan(d, dy, dl, dr, dg, xn=xn)
            dx, dwl, dwlg, dwr, dwrg, dgi, dbi = b7()
            F8.update_scales_inplace(st.amax, st.scale, st.inv_scale, st.sat, headroom=st.headroom, length=n)
            from ._h100_pack import dense_native

            return [
                dx.reshape_as(x),
                b7.dw,
                dense_native(dwg.t()) if T.preserve_d128_training() else dwg.t().contiguous(),
                dwp,
                dgi,
                dbi,
                dgo,
                dbo,
            ]
        if BIDIR_B1_V2 and n >= 128 and n % 64 == 0:
            b1 = B1V2.Plan(dict(d, x=xn), dy, tri, stats, defines={"MASTER_FP32": int(fp32_dw)})
        else:
            configs = T.read_config("b1/configs.json")
            cfg = configs[str(n) if str(n) in configs else "384" if n <= 384 else "768"]
            cfg = dict(cfg)
            cfg["defines"] = dict(cfg.get("defines") or {}, MASTER_FP32=int(fp32_dw))
            b1 = B1.Plan(dict(d, x=xn), dy, tri, stats, **cfg)
        dg, dwg, dt, dgo, dbo, dwp = b1()
        if ab.dtype == torch.float8_e4m3fn:
            dl, dr = _contract_grads_fp8(ab, dt, n, direction, site_ptr=d["wp"].data_ptr())
        else:
            dl, dr = _contract_grads(ab, dt, n, direction, site_ptr=d["wp"].data_ptr())
        if BIDIR_B7_V2 and n >= 128 and n % 64 == 0:
            b7 = B7V2.Plan(d, dy, dl, dr, dg, xn=xn)
        else:
            b7 = B7.Plan(d, dy, dl, dr, dg, xn=xn)
        dx, dwl, dwlg, dwr, dwrg, dgi, dbi = b7()
        from ._h100_pack import dense_native

        return [
            dx.reshape_as(x),
            b7.dw,
            # Output gate stays row-major for K3. Match its parameter layout
            # here rather than moving the copy into AccumulateGrad/optimizer.
            dense_native(dwg.t()) if T.preserve_d128_training() else dwg.t().contiguous(),
            dwp,
            dgi,
            dbi,
            dgo,
            dbo,
        ]


class _Training(torch.autograd.Function):
    @staticmethod
    def forward(ctx, direction, *args):
        leaves = list(args[:11])
        mask, ds = args[11:]
        ctx.direction = direction
        weights = leaves[1:7]
        ctx.master = any(w.dtype == torch.float32 for w in weights)
        ctx.native = (
            T.preserve_training(leaves[0].shape[-1]) or T.d128_training(leaves[0], bidirectional=True) or T.bidi_training(leaves[0])
        )
        if ctx.native:
            from ._h100_pack import cast_training_weights

            leaves = [leaves[0], *cast_training_weights(weights), *leaves[7:]]
        elif ctx.master:
            copies = [torch.empty_like(w, dtype=leaves[0].dtype) for w in weights]
            torch._foreach_copy_(copies, weights)
            leaves = [leaves[0], *copies, *leaves[7:]]
        y, *saved = forward(leaves, mask, ds, direction)
        ctx.saved_count = len(saved)
        ctx.save_for_backward(*args, *saved, *leaves[1:7])
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        end = 13 + ctx.saved_count
        leaves = [vals[0], *vals[end:], *vals[7:11]]
        grads = backward(leaves, vals[11], vals[12], list(vals[13:end]), dy, ctx.master, ctx.native, ctx.direction)
        if vals[0].shape[-1] == 128:
            grads = [grads[0], *(w.t() for w in grads[1].unbind()), *grads[2:]]
        if ctx.native:
            from ._h100_pack import native_training_grads

            grads = native_training_grads(grads, list(vals[:11]))
        else:
            grads = [g.to(t.dtype) for g, t in zip(grads, vals[:11], strict=True)]
        return (None, *grads, None, None)


def bidirectional_trimul(*args, direction=0):
    """(x [B, n, n, D], wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo, mask, dropscale [B n, D]) -> y. direction 1 / 2: a single-direction
    D128 module with hidden 256 (2 D): the same kernels, the contraction pairs the planes per ``_contract``."""
    if not torch.is_grad_enabled():
        leaves = list(args[:11])
        if T.preserve_training(leaves[0].shape[-1]) or T.d128_training(leaves[0], bidirectional=True) or T.bidi_training(leaves[0]):
            from ._h100_pack import cast_training_weights

            leaves = [leaves[0], *cast_training_weights(leaves[1:7]), *leaves[7:]]
        elif any(w.dtype != leaves[0].dtype for w in leaves[1:7]):
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]]
            torch._foreach_copy_(weights, leaves[1:7])
            leaves = [leaves[0], *weights, *leaves[7:]]
        return forward_nograd(leaves, *args[11:], direction)
    return _Training.apply(direction, *args)
