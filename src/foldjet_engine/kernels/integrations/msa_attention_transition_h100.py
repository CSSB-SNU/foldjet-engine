"""H100: ``transition(attention(msa, pair, mask))`` of an MSA block with the boundary between the two modules fused, inference, bf16
(``kernels/pair_weighted_averaging/cuda/out_transition.py``). The averaging's own kernels run up to its contraction ``o = w . v``; its gated output
projection, the residual and the whole transition are the one kernel. :func:`refusal` says why a call is not served."""

from __future__ import annotations

import torch

from foldjet_engine.kernels import _capture
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.integrations import pwa_wide as _wide

#: A/B switch of tests and benchmarks (False: every call refuses, the caller runs the two modules)
ENABLED = True


def refusal(attention, transition, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> str | None:
    """Why the fused kernel does not take the call (None: it does)."""
    if not ENABLED:
        return "switched off"
    if not msa.is_cuda or torch.cuda.get_device_capability(msa.device) != (9, 0):
        return "H100 only"
    if attention.backend != "cuda" or transition.backend != "cuda":
        return "both modules must be on the cuda backend"
    if attention.dead or transition.dead:
        return "a dead module"
    if attention.training and attention.drop_msa.p_drop > 0.0:
        return "live dropout"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (msa, pair, *attention.parameters(), *transition.parameters())):
        return "autograd is recording"
    if msa.dim() != 4 or msa.shape[0] != 1 or msa.dtype != torch.bfloat16 or pair.dtype != torch.bfloat16:
        return "one bf16 sample"
    if (msa.shape[3], attention.to_value.weight.shape[0], transition.d_hidden, transition.n) != (64, 64, 64, 4):
        return "d_msa 64, 8 heads x 8, transition n 4"
    if attention.n_head != 8 or transition.ln_in.weight is None or transition.ln_in.bias is None:
        return "8 heads and an affine LayerNorm"
    from foldjet_engine.kernels.integrations import pwa_fp8

    if pwa_fp8.serves_wide(64, 8, msa.shape[1], msa.shape[2]):
        return "the opt-in FP8 route is armed"
    return attention._supports_cuda(msa, pair, mask)


def _fake(args, tr, eps_m, eps_z, eps_t):
    return torch.empty_like(args[0][0])


@opaque(fake=_fake, name="msa_attention_transition_h100")
def _op(args: list[torch.Tensor], tr: list[torch.Tensor], eps_m: float, eps_z: float, eps_t: float) -> torch.Tensor:
    from foldjet_engine.kernels.pair_weighted_averaging.cuda.out_transition import ext

    m = args[0][0]
    o, (lnw, lnb, wg16, wo16) = _wide.contraction(args, eps_m, eps_z)

    def forms():
        bf = torch.bfloat16
        gw, gb, wa, wb, ws = (t.detach() for t in tr)
        return (
            gw.float().contiguous(),
            gb.float().contiguous(),
            wa.to(bf).contiguous(),
            wb.to(bf).contiguous(),
            ws.to(bf).t().contiguous(),
        )

    gw, gb, wa, wb, wst = _capture.param_forms("msa_attention_transition", tr, forms, capture_reads_eager=True)
    return ext().pwa_out_transition(o, m, wg16, wo16, lnw, lnb, eps_m, wa, wb, wst, gw, gb, eps_t)


def forward(attention, transition, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """``transition(attention(msa, pair, mask))``. Call :func:`refusal` first."""
    args, n = _wide.inference_args(attention, msa, pair, mask)
    tr = [transition.ln_in.weight, transition.ln_in.bias, transition.expand_a.weight, transition.expand_b.weight, transition.squeeze.weight]
    eps = [float(getattr(m, "eps", 1e-5)) for m in (attention.ln_msa, attention.ln_pair, transition.ln_in)]
    out = _op(args, tr, *eps)[None]
    return out[:, :, :n] if out.shape[2] != n else out


# -------------------------------------------------------------------------------------- MSABlock training boundary fusion (H100)
#: A/B switch for the fused MSABlock training path (False: run OPM -> PWA -> Transition separately).
BLOCK_ENABLED = True
#: A/B switch for multi-stream overlap inside MSABlock forward/backward.
SIDE_STREAM = True

_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SIDE_STREAMS.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[idx] = s
    return s


def _pair_transition_fusable(pair_transition, n_pad: int) -> bool:
    if pair_transition is None:
        return False
    if pair_transition.backend != "cuda" or pair_transition.dead:
        return False
    if pair_transition.d_hidden != 128 or pair_transition.n not in (2, 4):
        return False
    if pair_transition.ln_in.weight is None or pair_transition.ln_in.bias is None:
        return False
    return (n_pad * n_pad) % 128 == 0


def msa_block_refusal(
    opm,
    attention,
    transition,
    msa: torch.Tensor,
    pair: torch.Tensor,
    msa_mask: torch.Tensor | None = None,
    pair_mask: torch.Tensor | None = None,
    *,
    pair_transition=None,
) -> str | None:
    """Why the fused H100 MSABlock training path does not serve this call (None: it does)."""
    if not BLOCK_ENABLED:
        return "switched off"
    if not torch.is_grad_enabled():
        return "inference (use msa_attention_transition)"
    if not (msa.is_cuda and pair.is_cuda and torch.cuda.get_device_capability(msa.device) == (9, 0)):
        return "H100 CUDA only"
    if opm.backend != "cuda" or attention.backend != "cuda":
        return "opm and attention must be on the cuda backend"
    if opm.dead or attention.dead:
        return "a dead module"
    if msa.dim() != 4 or pair.dim() != 4 or msa.shape[0] != 1 or pair.shape[0] != 1:
        return "batch 1 [1, S, L, 64] / [1, L, L, 128]"
    if msa.dtype != torch.bfloat16 or pair.dtype != torch.bfloat16:
        return "bf16 activations only"
    _, s, n, d_msa = msa.shape
    d_pair = pair.shape[3]
    if (d_msa, d_pair) != (64, 128) or pair.shape[1] != n or pair.shape[2] != n:
        return "d_msa=64, d_pair=128, matching L"
    if opm.groups != 1 or opm.to_left.weight.shape[0] != 32 or opm.to_left.bias is not None or opm.mask_interchain:
        return "standard groups=1, d_hidden=32, bias-free OPM without interchain mask"
    if attention.n_head != 8 or attention.to_value.weight.shape[0] not in (64, 256):
        return "PWA 8 heads x 8 or 8 heads x 32"
    if msa_mask is not None and (msa_mask.dtype != torch.bool or tuple(msa_mask.shape) != (1, s, n)):
        return "msa_mask must be bool [1, S, L]"
    if pair_mask is not None and (pair_mask.dtype != torch.bool or tuple(pair_mask.shape) != (1, n)):
        return "pair_mask must be bool [1, L]"
    from foldjet_engine.kernels.integrations import opm_fp8_train, opm_train, pwa_fp8_train

    if opm_fp8_train.MODE is not None or pwa_fp8_train.serves(msa):
        return "opt-in FP8 training route is armed"
    if not (opm_train.FUSED_TRAIN and opm_train.FUSED_BWD_ZERO_DO):
        return "requires fused zero-dO OPM training"
    s_pad = ((s + 63) // 64) * 64
    c = attention.to_value.weight.shape[0] // 8
    l_mult = 128 if c == 32 else 64
    n_pad = ((n + l_mult - 1) // l_mult) * l_mult
    if s == 0 or n == 0 or s_pad > 128 or n_pad > 1024:
        return f"padded (S={s_pad}, L={n_pad}) outside fused zero-dO / pair_bwd limits (S<=128, L<=1024)"
    _ = transition, pair_transition
    return None


class _OpmPwaTrainFn(torch.autograd.Function):
    """Fused H100 training autograd for ``z1 = opm(m, msa_mask, residual=z); m1 = pwa(m, z1, pair_mask)``.

    Eliminates three cross-module boundaries in backward:
      1. ``dz_tot = dz_out + dz_pwa`` autograd add + ``opm_prescale_dz_dbo`` + ``dbo`` chunked reduce are fused into
         ``pair_bwd3_opm`` (one pass over ``z1`` + ``dz_out``, writing ``dz_tot`` and prescaled ``dzp`` directly).
      2. ``dm_tot = dm_pwa + dm_opm`` autograd add is fused into ``opm_prologue_bwd(..., dm_add=dm_pwa)``.
      3. For ``c=32``, ``pair3.cu pair_bwd3_opm`` consumes ``dw`` directly in bf16 (no fp32 cast), and both ``c=8`` and
         ``c=32`` reuse the forward's cast weight forms in backward (zero redundant cast launches).
    """

    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def forward(
        ctx,
        msa: torch.Tensor,
        pair: torch.Tensor,
        msa_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        opm_lnw: torch.Tensor,
        opm_lnb: torch.Tensor,
        opm_wa: torch.Tensor,
        opm_wb: torch.Tensor,
        opm_wo: torch.Tensor,
        opm_bo: torch.Tensor,
        pwa_lnmw: torch.Tensor,
        pwa_lnmb: torch.Tensor,
        pwa_wv: torch.Tensor,
        pwa_wg: torch.Tensor,
        pwa_lnzw: torch.Tensor,
        pwa_wb: torch.Tensor,
        pwa_wo: torch.Tensor,
        pt_lnw: torch.Tensor | None,
        pt_lnb: torch.Tensor | None,
        pt_wa: torch.Tensor | None,
        pt_wb: torch.Tensor | None,
        pt_ws: torch.Tensor | None,
        opm_eps: float,
        opm_after: bool,
        opm_dmin: float,
        opm_doff: float,
        pwa_eps_m: float,
        pwa_eps_z: float,
        pwa_p_drop: float,
        pt_eps: float,
        c_head: int,
    ):
        from foldjet_engine.kernels import _cast_cuda
        from foldjet_engine.kernels.integrations import opm_train, pwa_lt, pwa_train

        bf = torch.bfloat16
        m = msa[0].contiguous()
        z = pair[0].contiguous()
        mk = msa_mask[0].contiguous()
        s, n, d_msa = m.shape
        has_pt = pt_lnw is not None

        # 1. OPM forward (zero-O fused opm16FusedK with pair residual)
        opm_ext = opm_train._ext(msa.device, native=True, cm=64, cz=128, fused=True)
        opm_gam, opm_bet, _wa16, _wb16, opm_wo16, opm_ob, opm_wot, opm_bwp = packed = opm_ext.opm_native_pack(
            [t.detach().contiguous() for t in (opm_lnw, opm_lnb, opm_wa, opm_wb, opm_wo, opm_bo)], False
        )
        dkw = {} if (opm_dmin, opm_doff) == (1.0, 0.0) else {"dmin": float(opm_dmin), "doff": float(opm_doff)}
        if s % 128:
            a2, bt, opm_stats, mask16, norm = opm_ext.opm_native_prologue(m, mk, packed, float(opm_eps), True, True, **dkw)
        else:
            a2, bt, opm_stats, mask16, norm = opm_ext.opm_native_prologue_tma(m, mk, packed, float(opm_eps), True, True, **dkw)
        z1 = opm_ext.opm_fused_infer(a2, bt, norm, opm_wo16, opm_ob, z[None], int(opm_after), route=5, **dkw)
        z1_0 = z1[0]

        # 2. Cast PWA weights ONCE for both forward and backward
        wv16, wg16, wo16, wb16 = _cast_cuda.cast(
            [pwa_wv.detach(), pwa_wg.detach(), pwa_wo.detach(), pwa_wb.detach()],
            [bf, bf, bf, bf],
            force=True,
        )
        if has_pt:
            lnm_w32, lnm_b32, lnz_w32, pt_gf, pt_bf = _cast_cuda.cast(
                [pwa_lnmw.detach(), pwa_lnmb.detach(), pwa_lnzw.detach(), pt_lnw.detach(), pt_lnb.detach()],
                [torch.float32, torch.float32, torch.float32, torch.float32, torch.float32],
                force=True,
            )
            from foldjet_engine.kernels.transition.cuda import fused_sm90a as pt_sm90

            pt_wa16, pt_wb16, pt_ws16, pt_wst16 = pt_sm90._cuda_prepare(pt_wa.detach(), pt_wb.detach(), pt_ws.detach())
            pt_wa16, pt_wb16, pt_ws16 = pt_wa16.contiguous(), pt_wb16.contiguous(), pt_ws16.contiguous()
        else:
            lnm_w32, lnm_b32, lnz_w32 = _cast_cuda.cast(
                [pwa_lnmw.detach(), pwa_lnmb.detach(), pwa_lnzw.detach()],
                [torch.float32, torch.float32, torch.float32],
                force=True,
            )
            pt_gf = pt_bf = pt_wa16 = pt_wb16 = pt_ws16 = pt_wst16 = None

        # 3. PWA forward (overlap ln_vg on side stream with pair_fwd3 on main stream!)
        dmask = None
        dscale = 1.0
        use_ss = SIDE_STREAM
        empty = m.new_empty((0,))
        if has_pt:
            z2_flat, pt_xn, pt_rstd, pt_c1 = pt_sm90._fwd_launch(
                z1_0.view(n * n, 128), pt_gf, pt_bf, pt_wa16, pt_wb16, pt_wst16, float(pt_eps), True
            )
            z_out = z2_flat.view(1, n, n, 128)
        else:
            pt_xn = pt_rstd = pt_c1 = empty
            z_out = z1
        pt_saved = (
            pt_xn, pt_rstd, pt_c1,
            pt_gf if has_pt else empty,
            pt_wa16 if has_pt else empty,
            pt_wb16 if has_pt else empty,
            pt_ws16 if has_pt else empty,
        )
        if c_head == 8:
            kv = _wide._value(64, 8)
            kp = _wide._pair(128)
            km16 = pair_mask[0].to(bf).contiguous()
            if use_ss:
                cur = torch.cuda.current_stream(m.device)
                ss = _side_stream(m.device)
                ev_in = torch.cuda.Event()
                ev_vg = torch.cuda.Event()
                ev_in.record(cur)
                w16 = kp.pair_fwd3(z1_0, km16, lnz_w32, _wide._zeros32(lnz_w32), pwa_eps_z, wb16)
                with torch.cuda.stream(ss):
                    ss.wait_event(ev_in)
                    v, y, pwa_stats = kv.ln_vg_w(m, lnm_w32, lnm_b32, wv16, pwa_eps_m, True)
                    ev_vg.record(ss)
                cur.wait_event(ev_vg)
                v.record_stream(cur)
                y.record_stream(cur)
                pwa_stats.record_stream(cur)
            else:
                w16 = kp.pair_fwd3(z1_0, km16, lnz_w32, _wide._zeros32(lnz_w32), pwa_eps_z, wb16)
                v, y, pwa_stats = kv.ln_vg_w(m, lnm_w32, lnm_b32, wv16, pwa_eps_m, True)
            o = torch.bmm(w16, v)
            if pwa_p_drop > 0.0:
                dmask = (torch.rand(n, d_msa, device=m.device, dtype=bf) > pwa_p_drop).to(bf)
                dscale = 1.0 / (1.0 - pwa_p_drop)
            m1_0 = kv.gate_out_w(o, y, m, wg16, wo16, dmask, dscale)
            ctx.save_for_backward(
                m, z1_0, mask16, norm, a2, bt, opm_stats, opm_gam, opm_bet, opm_wot, opm_bwp,
                opm_lnw, opm_lnb, opm_wa, opm_wb, opm_wo, opm_bo,
                w16, v, y, pwa_stats, o, dmask if dmask is not None else empty, empty,
                wv16, wg16, wo16, wb16, lnm_w32, lnm_b32, lnz_w32,
                pwa_lnmw, pwa_lnmb, pwa_wv, pwa_wg, pwa_lnzw, pwa_wb, pwa_wo,
                *pt_saved,
            )
        else:
            k = pwa_train._k(native=True)
            key_b = pair_mask[0].contiguous()
            if use_ss:
                cur = torch.cuda.current_stream(m.device)
                ss = _side_stream(m.device)
                ev_in = torch.cuda.Event()
                ev_vg = torch.cuda.Event()
                ev_in.record(cur)
                pm = k["pair3"].mask(m, key_b, n)
                w16 = k["pair3"].pair_fwd3(z1_0, pm, lnz_w32, pwa_eps_z, wb16)
                with torch.cuda.stream(ss):
                    ss.wait_event(ev_in)
                    v, y = k["lnvg"].ln_vg(m, lnm_w32, lnm_b32, wv16, pwa_eps_m, 2, 3, 1)
                    ev_vg.record(ss)
                cur.wait_event(ev_vg)
                v.record_stream(cur)
                y.record_stream(cur)
            else:
                pm = k["pair3"].mask(m, key_b, n)
                w16 = k["pair3"].pair_fwd3(z1_0, pm, lnz_w32, pwa_eps_z, wb16)
                v, y = k["lnvg"].ln_vg(m, lnm_w32, lnm_b32, wv16, pwa_eps_m, 2, 3, 1)
            if pwa_p_drop > 0.0:
                from foldjet_engine.kernels.triangle_attention.cuda.h100_triattn import extension

                dmask = extension("pack").drop_keep(m, n, 64, float(pwa_p_drop))
                dscale = 1.0 / (1.0 - pwa_p_drop)
            if k.get("gateout") is not None and k["glue3"] is not None and pwa_train._split_contraction(n):
                o = pwa_lt.bmm(w16, v)
                m1_0 = k["gateout"].pwa_gateout(o, y, wg16, wo16, m, 1, 4, dmask, dscale)
            else:
                m1_0, o = k["forward"](w16, v, y, wg16, wo16, m, dmask, dscale)
            ctx.save_for_backward(
                m, z1_0, mask16, norm, a2, bt, opm_stats, opm_gam, opm_bet, opm_wot, opm_bwp,
                opm_lnw, opm_lnb, opm_wa, opm_wb, opm_wo, opm_bo,
                w16, v, y, empty, o, dmask if dmask is not None else empty, key_b,
                wv16, wg16, wo16, wb16, lnm_w32, lnm_b32, lnz_w32,
                pwa_lnmw, pwa_lnmb, pwa_wv, pwa_wg, pwa_lnzw, pwa_wb, pwa_wo,
                *pt_saved,
            )

        pt_dtypes = (pt_lnw.dtype, pt_lnb.dtype, pt_wa.dtype, pt_wb.dtype, pt_ws.dtype) if has_pt else None
        ctx.meta = (opm_eps, opm_after, pwa_eps_m, pwa_eps_z, pwa_p_drop, dscale, c_head, has_pt, pt_dtypes)
        return m1_0[None], z_out

    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def backward(ctx, dm1, dz_out):
        from foldjet_engine.kernels import _cast_cuda
        from foldjet_engine.kernels.integrations import opm_train, pwa_train

        (
            m, z1_0, mask16, norm, a2, bt, opm_stats, opm_gam, opm_bet, opm_wot, opm_bwp,
            opm_lnw, opm_lnb, opm_wa, opm_wb, opm_wo, opm_bo,
            w16, v, y, pwa_stats, o, dmask_t, key_b,
            wv16, wg16, wo16, wb16, lnm_w32, _lnm_b32, lnz_w32,
            pwa_lnmw, pwa_lnmb, pwa_wv, pwa_wg, pwa_lnzw, pwa_wb, pwa_wo,
            pt_xn, pt_rstd, pt_c1, pt_gf, pt_wa16, pt_wb16, pt_ws16,
        ) = ctx.saved_tensors
        opm_eps, opm_after, pwa_eps_m, pwa_eps_z, _pwa_p_drop, dscale, c_head, has_pt, pt_dtypes = ctx.meta
        s, n, d_msa = m.shape
        bf = torch.bfloat16
        dmask = dmask_t if dmask_t.numel() else None
        dres = dm1[0].contiguous() if dm1 is not None else torch.zeros_like(m)
        dz_in = dz_out[0].contiguous() if dz_out is not None else torch.zeros_like(z1_0)
        write_dzo = bool(ctx.needs_input_grad[1])

        # 0. Optional fused Pair Transition backward (overlapped with PWA MSA-side backward on side stream!)
        use_ss = SIDE_STREAM
        cur = torch.cuda.current_stream(m.device)
        ss = _side_stream(m.device) if use_ss else None
        ev_msa_done = None
        pt_grads: list[torch.Tensor | None] = [None, None, None, None, None]

        if has_pt:
            from foldjet_engine.kernels.transition.cuda import fused_sm90a as pt_sm90

            pt_needs_w = any(ctx.needs_input_grad[17:22])
            if use_ss and ss is not None:
                # Launch ALL of PWA MSA-side backward on side stream concurrently with Pair Transition backward on main stream!
                ev_bwd_in = torch.cuda.Event()
                ev_dw_done = torch.cuda.Event()
                ev_msa_done = torch.cuda.Event()
                ev_bwd_in.record(cur)
                if pt_sm90.FROZEN_BWD and not pt_needs_w:
                    (dz1_flat,) = pt_sm90._bwd_frozen_launch(
                        dz_in.view(n * n, 128), z1_0.view(n * n, 128), pt_xn, pt_rstd, pt_c1, pt_gf, pt_wa16, pt_wb16, pt_ws16
                    )
                else:
                    gdt, bdt, adt, bwdt, sdt = pt_dtypes
                    dz1_flat, pt_dgam, pt_dbeta, pt_dwa, pt_dwb, pt_dws = pt_sm90._bwd_launch(
                        dz_in.view(n * n, 128), z1_0.view(n * n, 128), pt_xn, pt_rstd, pt_c1, pt_gf,
                        pt_wa16, pt_wb16, pt_ws16, adt == torch.float32,
                    )
                    pt_grads = [pt_dgam.to(gdt), pt_dbeta.to(bdt), pt_dwa.to(adt), pt_dwb.to(bwdt), pt_dws.to(sdt)]
                dz_in = dz1_flat.view(n, n, 128)
                with torch.cuda.stream(ss):
                    ss.wait_event(ev_bwd_in)
                    if c_head == 8:
                        hc = 64
                        kv, kp = _wide._value(64, 8), _wide._pair(128)
                        dout = dres if dmask is None else _wide._aux().drop_bwd_w(dres, dmask, dscale)
                        dgv = torch.empty((s, n, 2 * hc), device=m.device, dtype=bf)
                        wot16, wgvt16 = _wide._aux().pack_bwd_w(wg16, wv16, wo16)
                        do, go = kv.gate_bwd_w(o, y, dout, wg16, wot16, dgv)
                        dw = torch.bmm(do, v.transpose(1, 2))
                        ev_dw_done.record(ss)
                        dv = torch.bmm(w16.transpose(1, 2), do)
                        dwo = torch.mm(dout.view(s * n, d_msa).t(), go.view(s * n, hc))
                        dm_pwa, dlw, dlb = kv.dm_bwd_w(dv, dgv, m, pwa_stats, dres, wgvt16, lnm_w32)
                        dwgv = torch.mm(dgv.view(s * n, 2 * hc).t(), y.view(s * n, d_msa))
                        ev_msa_done.record(ss)
                    else:
                        hc = 256
                        k = pwa_train._k(native=True)
                        wot16 = k["pair3"].transpose(wo16)
                        dgv = torch.empty((s, n, 2 * hc), device=m.device, dtype=bf)
                        d_o, _, dwo = k["glue3"].pwa_glue3(
                            o, y, dres, wg16, wot16, dgv, pwa_train.GLUE3_NST, 1, dmask, dscale,
                            bool(k.get("gateout") is not None and pwa_train._split_contraction(n)), pwa_train.GLUE3_MASK_PF,
                        )
                        dw16 = torch.bmm(d_o, v.transpose(1, 2))
                        ev_dw_done.record(ss)
                        dv_hm = torch.bmm(w16.transpose(1, 2), d_o)
                        wgvt16 = k["pair3"].wgv(wg16, wv16)
                        dm_pwa, dwgv, dlw, dlb = k["dgv"].dgv_bwd(
                            dgv.view(s * n, 2 * hc), y.view(s * n, 64), m.view(s * n, 64), dres.view(s * n, 64),
                            wgvt16, lnm_w32, pwa_eps_m, 1, 8, True, dv_hm,
                        )
                        dm_pwa = dm_pwa.view(s, n, 64)
                        ev_msa_done.record(ss)
                dres.record_stream(ss)
                cur.wait_event(ev_dw_done)
                if c_head == 8:
                    dw.record_stream(cur)
                    dz_tot, dzp, opm_dbo, dwb, dzw, _ = kp.pair_bwd3_opm(
                        z1_0, w16, dw, lnz_w32, _wide._zeros32(lnz_w32), pwa_eps_z, wb16, dz_in, norm, int(opm_after), write_dzo
                    )
                    dwv, dwg = dwgv[hc:], dwgv[:hc]
                else:
                    dw16.record_stream(cur)
                    dz_tot, dzp, opm_dbo, dwb, dzw = k["pair3"].pair_bwd3_opm(
                        z1_0, w16, dw16, lnz_w32, pwa_eps_z, wb16, dz_in, norm, key_b, int(opm_after), write_dzo
                    )
                    dwg, dwv = dwgv[:hc], dwgv[hc:]
            else:
                if pt_sm90.FROZEN_BWD and not pt_needs_w:
                    (dz1_flat,) = pt_sm90._bwd_frozen_launch(
                        dz_in.view(n * n, 128), z1_0.view(n * n, 128), pt_xn, pt_rstd, pt_c1, pt_gf, pt_wa16, pt_wb16, pt_ws16
                    )
                else:
                    gdt, bdt, adt, bwdt, sdt = pt_dtypes
                    dz1_flat, pt_dgam, pt_dbeta, pt_dwa, pt_dwb, pt_dws = pt_sm90._bwd_launch(
                        dz_in.view(n * n, 128), z1_0.view(n * n, 128), pt_xn, pt_rstd, pt_c1, pt_gf,
                        pt_wa16, pt_wb16, pt_ws16, adt == torch.float32,
                    )
                    pt_grads = [pt_dgam.to(gdt), pt_dbeta.to(bdt), pt_dwa.to(adt), pt_dwb.to(bwdt), pt_dws.to(sdt)]
                dz_in = dz1_flat.view(n, n, 128)

        # 1. PWA MSA-side backward + FUSED pair_bwd3_opm (when not already launched overlapped with Pair Transition)
        if not (has_pt and use_ss and ss is not None):
            if c_head == 8:
                hc = 64
                kv, kp = _wide._value(64, 8), _wide._pair(128)
                dout = dres if dmask is None else _wide._aux().drop_bwd_w(dres, dmask, dscale)
                dgv = torch.empty((s, n, 2 * hc), device=m.device, dtype=bf)
                wot16, wgvt16 = _wide._aux().pack_bwd_w(wg16, wv16, wo16)
                do, go = kv.gate_bwd_w(o, y, dout, wg16, wot16, dgv)
                dv = torch.bmm(w16.transpose(1, 2), do)
                if use_ss and ss is not None:
                    ev_dv = torch.cuda.Event()
                    ev_msa_done = torch.cuda.Event()
                    ev_dv.record(cur)
                    with torch.cuda.stream(ss):
                        ss.wait_event(ev_dv)
                        dwo = torch.mm(dout.view(s * n, d_msa).t(), go.view(s * n, hc))
                        dm_pwa, dlw, dlb = kv.dm_bwd_w(dv, dgv, m, pwa_stats, dres, wgvt16, lnm_w32)
                        dwgv = torch.mm(dgv.view(s * n, 2 * hc).t(), y.view(s * n, d_msa))
                        ev_msa_done.record(ss)
                    for t_in in (dv, dgv, dout, go, wgvt16):
                        t_in.record_stream(ss)
                    dw = torch.bmm(do, v.transpose(1, 2))
                    dz_tot, dzp, opm_dbo, dwb, dzw, _ = kp.pair_bwd3_opm(
                        z1_0, w16, dw, lnz_w32, _wide._zeros32(lnz_w32), pwa_eps_z, wb16, dz_in, norm, int(opm_after), write_dzo
                    )
                else:
                    dwo = torch.mm(dout.view(s * n, d_msa).t(), go.view(s * n, hc))
                    dw = torch.bmm(do, v.transpose(1, 2))
                    dm_pwa, dlw, dlb = kv.dm_bwd_w(dv, dgv, m, pwa_stats, dres, wgvt16, lnm_w32)
                    dwgv = torch.mm(dgv.view(s * n, 2 * hc).t(), y.view(s * n, d_msa))
                    dz_tot, dzp, opm_dbo, dwb, dzw, _ = kp.pair_bwd3_opm(
                        z1_0, w16, dw, lnz_w32, _wide._zeros32(lnz_w32), pwa_eps_z, wb16, dz_in, norm, int(opm_after), write_dzo
                    )
                dwv, dwg = dwgv[hc:], dwgv[:hc]
            else:
                hc = 256
                k = pwa_train._k(native=True)
                wot16 = k["pair3"].transpose(wo16)
                dgv = torch.empty((s, n, 2 * hc), device=m.device, dtype=bf)
                d_o, _, dwo = k["glue3"].pwa_glue3(
                    o, y, dres, wg16, wot16, dgv, pwa_train.GLUE3_NST, 1, dmask, dscale,
                    bool(k.get("gateout") is not None and pwa_train._split_contraction(n)), pwa_train.GLUE3_MASK_PF,
                )
                dv_hm = torch.bmm(w16.transpose(1, 2), d_o)
                if use_ss and ss is not None:
                    ev_dv = torch.cuda.Event()
                    ev_msa_done = torch.cuda.Event()
                    ev_dv.record(cur)
                    with torch.cuda.stream(ss):
                        ss.wait_event(ev_dv)
                        wgvt16 = k["pair3"].wgv(wg16, wv16)
                        dm_pwa, dwgv, dlw, dlb = k["dgv"].dgv_bwd(
                            dgv.view(s * n, 2 * hc), y.view(s * n, 64), m.view(s * n, 64), dres.view(s * n, 64),
                            wgvt16, lnm_w32, pwa_eps_m, 1, 8, True, dv_hm,
                        )
                        dm_pwa = dm_pwa.view(s, n, 64)
                        ev_msa_done.record(ss)
                    for t_in in (dv_hm, dgv, dres):
                        t_in.record_stream(ss)
                    dw16 = torch.bmm(d_o, v.transpose(1, 2))
                    dz_tot, dzp, opm_dbo, dwb, dzw = k["pair3"].pair_bwd3_opm(
                        z1_0, w16, dw16, lnz_w32, pwa_eps_z, wb16, dz_in, norm, key_b, int(opm_after), write_dzo
                    )
                else:
                    dw16 = torch.bmm(d_o, v.transpose(1, 2))
                    wgvt16 = k["pair3"].wgv(wg16, wv16)
                    dm_pwa, dwgv, dlw, dlb = k["dgv"].dgv_bwd(
                        dgv.view(s * n, 2 * hc), y.view(s * n, 64), m.view(s * n, 64), dres.view(s * n, 64),
                        wgvt16, lnm_w32, pwa_eps_m, 1, 8, True, dv_hm,
                    )
                    dm_pwa = dm_pwa.view(s, n, 64)
                    dz_tot, dzp, opm_dbo, dwb, dzw = k["pair3"].pair_bwd3_opm(
                        z1_0, w16, dw16, lnz_w32, pwa_eps_z, wb16, dz_in, norm, key_b, int(opm_after), write_dzo
                    )
                dwg, dwv = dwgv[:hc], dwgv[hc:]

        # 2. OPM backward directly from prescaled dzp + fused dm_add = dm_pwa!
        # Overlap opm_bwd_dwo_prescaled on side stream with opm_bwd_dside_prescaled -> opm_prologue_bwd on main stream!
        opm_ext = opm_train._ext(m.device, native=True, cm=64, cz=128, fused=True)
        raw = [w.detach().contiguous() for w in (opm_wa, opm_wb)]
        if use_ss and ss is not None:
            ev_dzp = torch.cuda.Event()
            ev_dwo_done = torch.cuda.Event()
            ev_dzp.record(cur)
            dA, dB = opm_ext.opm_bwd_dside_prescaled(dzp, opm_wot, a2, bt, n, s)
            with torch.cuda.stream(ss):
                ss.wait_event(ev_dzp)
                opm_dwo = opm_ext.opm_bwd_dwo_prescaled(dzp, a2, bt, n, s)
                ev_dwo_done.record(ss)
            dzp.record_stream(ss)
            if ev_msa_done is not None:
                cur.wait_event(ev_msa_done)
                for t_ss in (dm_pwa, dlw, dlb, dwgv, dwo):
                    t_ss.record_stream(cur)
            dm_tot, opm_dwa, opm_dwb, opm_dgam, opm_dbet = opm_ext.opm_prologue_bwd(
                dA, dB, m, opm_stats, mask16, opm_gam, opm_bet, float(opm_eps), opm_bwp, n, s, True, raw, dm_pwa
            )
            cur.wait_event(ev_dwo_done)
            opm_dwo.record_stream(cur)
        else:
            dA, dB, opm_dwo = opm_ext.opm_bwd_fused_zero_do_prescaled(dzp, opm_wot, a2, bt, n, s)
            if ev_msa_done is not None:
                cur.wait_event(ev_msa_done)
                for t_ss in (dm_pwa, dlw, dlb, dwgv, dwo):
                    t_ss.record_stream(cur)
            dm_tot, opm_dwa, opm_dwb, opm_dgam, opm_dbet = opm_ext.opm_prologue_bwd(
                dA, dB, m, opm_stats, mask16, opm_gam, opm_bet, float(opm_eps), opm_bwp, n, s, True, raw, dm_pwa
            )

        # 3. Batched cast for parameter gradients (skipping fresh tensors already in target dtype; _cast_cuda takes <= 12)
        p_srcs = [opm_dgam, opm_dbet, opm_dwa, opm_dwb, opm_dwo, opm_dbo, dlw, dlb, dwv, dwg, dzw, dwb, dwo]
        p_refs = [opm_lnw, opm_lnb, opm_wa, opm_wb, opm_wo, opm_bo, pwa_lnmw, pwa_lnmb, pwa_wv, pwa_wg, pwa_lnzw, pwa_wb, pwa_wo]
        p_grads = list(p_srcs)
        need = [i for i, (src, ref) in enumerate(zip(p_srcs, p_refs, strict=True)) if src.dtype != ref.dtype or i in (8, 9)]
        for k0 in range(0, len(need), 12):
            chunk = need[k0 : k0 + 12]
            casted = _cast_cuda.cast(
                [p_srcs[i] for i in chunk],
                [torch.float32 if p_refs[i].dtype == torch.float32 else torch.bfloat16 for i in chunk],
                force=True,
            )
            for i, t in zip(chunk, casted, strict=True):
                p_grads[i] = t
        return (
            dm_tot.view(1, s, n, 64),
            dz_tot[None] if write_dzo else None,
            None,
            None,
            *p_grads,
            *pt_grads,
            None, None, None, None, None, None, None, None, None,
        )


def msa_block_forward(
    opm,
    attention,
    transition,
    msa: torch.Tensor,
    pair: torch.Tensor,
    msa_mask: torch.Tensor | None = None,
    pair_mask: torch.Tensor | None = None,
    *,
    pair_transition=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused H100 MSABlock training forward: ``z1 = opm(m, msa_mask, residual=z); m1 = pwa(m, z1, pair_mask); m2 = tr(m1)``
    (and ``z2 = pair_transition(z1)`` when ``pair_transition`` is provided). Call :func:`msa_block_refusal` first."""
    import torch.nn.functional as F

    from foldjet_engine.kernels.integrations import opm_train

    _, s0, n0, _ = msa.shape
    c = attention.to_value.weight.shape[0] // 8
    l_mult = 128 if c == 32 else 64
    ps = -s0 % 64
    pn = -n0 % l_mult

    m_in, z_in = msa, pair
    mm = torch.ones((1, s0, n0), dtype=torch.bool, device=msa.device) if msa_mask is None else msa_mask
    pm = torch.ones((1, n0), dtype=torch.bool, device=msa.device) if pair_mask is None else pair_mask

    if ps or pn:
        m_in = F.pad(m_in, (0, 0, 0, pn, 0, ps))
        mm = F.pad(mm, (0, pn, 0, ps))
    if pn:
        z_in = F.pad(z_in, (0, 0, 0, pn, 0, pn))
        pm = F.pad(pm, (0, pn))

    opm_eps = float(getattr(opm.ln_msa, "eps", 1e-5))
    opm_after = not getattr(opm, "normalize_before_proj", True)
    opm_dmin, opm_doff = opm_train.divisor_params(opm, s0)
    pwa_eps_m = float(getattr(attention.ln_msa, "eps", 1e-5))
    pwa_eps_z = float(getattr(attention.ln_pair, "eps", 1e-5))
    pwa_p_drop = float(attention.drop_msa.p_drop) if attention.training else 0.0

    fuse_pt = _pair_transition_fusable(pair_transition, n0 + pn)
    if fuse_pt:
        pt_args = (
            pair_transition.ln_in.weight,
            pair_transition.ln_in.bias,
            pair_transition.expand_a.weight,
            pair_transition.expand_b.weight,
            pair_transition.squeeze.weight,
        )
        pt_eps = float(getattr(pair_transition.ln_in, "eps", 1e-5))
    else:
        pt_args = (None, None, None, None, None)
        pt_eps = 0.0

    m1, z1 = _OpmPwaTrainFn.apply(
        m_in, z_in, mm, pm,
        opm.ln_msa.weight, opm.ln_msa.bias, opm.to_left.weight, opm.to_right.weight, opm.to_out.weight, opm.to_out.bias,
        attention.ln_msa.weight, attention.ln_msa.bias, attention.to_value.weight, attention.to_gate.weight,
        attention.ln_pair.weight, attention.to_bias.weight, attention.to_out.weight,
        *pt_args,
        opm_eps, opm_after, opm_dmin, opm_doff, pwa_eps_m, pwa_eps_z, pwa_p_drop, pt_eps, c,
    )
    if ps or pn:
        m1 = m1[:, :s0, :n0]
    if pn:
        z1 = z1[:, :n0, :n0]
    m2 = transition(m1)
    if pair_transition is not None and not fuse_pt:
        z1 = pair_transition(z1)
    return m2, z1
