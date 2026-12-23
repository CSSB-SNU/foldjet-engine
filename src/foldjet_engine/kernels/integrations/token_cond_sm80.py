"""The token DiT block's conditioning projections on the sm_80 path (A100; the RTX 5090 runs the sm_120a build of the same sources): inference, bf16 activations.

A sampler step calls every token block with the SAME conditioning rows for all of its A samples (``cond`` is the per-token single conditioning, expanded over the samples: stride 0), and each block
projects it six times: the attention AdaLN's scale and bias (on LN(cond) w_a), the attention output gate, the transition AdaLN's scale and bias (on LN(cond) w_t) and the transition gate (on cond).
Run as separate cuBLAS Linears over the A x L staged rows (and, for the attention AdaLN, as PyTorch ops under bf16 autocast, with the fp32 master weights cast at every call) these are about 70 us of
a block's ~180 us on the 5I28 n = 1 ESMFold2 step; the projections are tiny GEMMs (M = 128 distinct rows) that need no more than two launches:

    hat   = LN(cond)                                            one pass over the P distinct rows (``cond_ln`` with unit weights)
    [S_a | B_a | S_t | B_t] = hat [w_a Ws_a; w_a Wb_a; w_t Ws_t; w_t Wb_t]^T         one GEMM, the LayerNorm weights folded into the (cached, bf16) weight pack
    [g_a | g_t] = cond [Wg_a; Wg_t]^T + [bg_a; bg_t]                                    one batched GEMM (the bias is in the accumulator's rounding, as the Linear's)

and the rows kernels read the tables with their period (row r of the A x L rows takes table row r % P: the epilogue ``y = sigmoid(S + sb) LN(x) + B``, and the gate kernel
``out = res + sigmoid(g) z``). ``augattn_sm80._fwd`` takes the attention gate as ``g2_table``; the transition's tail is the existing swiglu / GEMM / gate kernels.

Numerics: the LayerNorm weight is multiplied into the projection weight before the bf16 rounding (instead of into the activation before it): the same bf16 rounding noise, a different rounding
(inference only; ``FOLDJET_ENGINE_TOKEN_COND_PACK=0`` turns the path off for an A / B).
"""

from __future__ import annotations
from foldjet_engine import _switches as _sw

import os
import weakref

import torch

import foldjet_engine._envcompat  # noqa: F401  (old MINIWORLD_* environment names)
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._device import capability as _devcap
from foldjet_engine.kernels.conditioned_transition.cuda import gemm_epi_sm80 as _ge
from foldjet_engine.kernels.integrations import adaln_sm80 as _ad
from foldjet_engine.kernels.integrations import augattn_sm80 as _aa
from foldjet_engine.kernels.integrations import conditioned_transition_sm80 as _ct

BF = torch.bfloat16


def serves(block, single: torch.Tensor, cond: torch.Tensor, grad: bool) -> bool:
    """Whether this call of ``TokenDiTProtenix._forward_a100`` takes the pack: inference, bf16 activations, one fold, L a multiple of 128 (no row padding: the tables' period is L), both AdaLNs
    the sigmoid form of one LayerNorm epsilon."""
    if grad or _sw.ENV.get("FOLDJET_ENGINE_TOKEN_COND_PACK", "1") == "0":
        return False
    # measured and tested on the A100 only; the RTX 5090 keeps its unpacked path (cuda:5090_sm120 unchanged)
    if _devcap(single.device) != (8, 0):
        return False
    if single.dtype is not BF or cond.dtype is not BF or single.ndim != 4 or single.shape[1] != 1 or cond.ndim != 4:
        return False
    d = single.shape[-1]
    if single.shape[2] % 128 or _aa._pad(single.shape[2]) != single.shape[2] or d not in _ad.WIDTHS or not _ad.cond_width_ok(single, cond, grad):
        return False
    ada_a, ada_t = block.attention.ada_ln_in, block.transition.ada_ln_in
    if _ad.is_identity(ada_a) or _ad.is_identity(ada_t) or float(ada_a.ln_cond.eps) != float(ada_t.ln_cond.eps):
        return False
    return _ad._period(single, cond, False) is not None


def _front_fake(x, cs, a_lnw, a_ws, a_sb, a_wb, a_gw, a_gb, t_lnw, t_ws, t_sb, t_wb, t_gw, t_gb, eps_x, eps_c):
    p, d = cs.shape[0], x.shape[-1]
    return [x.new_empty(x.shape), x.new_empty((p, 4 * d)), x.new_empty((2, p, d))]


@opaque(fake=_front_fake, name="token_cond_front_sm80")
def _front(
    x: torch.Tensor,
    cs: torch.Tensor,
    a_lnw: torch.Tensor,
    a_ws: torch.Tensor,
    a_sb: torch.Tensor,
    a_wb: torch.Tensor,
    a_gw: torch.Tensor,
    a_gb: torch.Tensor,
    t_lnw: torch.Tensor,
    t_ws: torch.Tensor,
    t_sb: torch.Tensor,
    t_wb: torch.Tensor,
    t_gw: torch.Tensor,
    t_gb: torch.Tensor,
    eps_x: float,
    eps_c: float,
) -> list[torch.Tensor]:
    """x [M, d] (the block's input rows), cs [P, dc] (the distinct conditioning rows, P | M) -> [attention AdaLN output [M, d], the table [P, 4 d] = S_a | B_a | S_t | B_t, the gate logits [2, P, d]]."""
    ka = _ct._adaln()
    d = x.shape[-1]
    params = (a_lnw, a_ws, a_sb, a_wb, a_gw, a_gb, t_lnw, t_ws, t_sb, t_wb, t_gw, t_gb)

    def build():
        wa = torch.cat([a_ws.float() * a_lnw.float()[None], a_wb.float() * a_lnw.float()[None], t_ws.float() * t_lnw.float()[None], t_wb.float() * t_lnw.float()[None]]).to(BF)
        wg = torch.stack([a_gw, t_gw]).to(BF).contiguous()
        bg = torch.stack([a_gb, t_gb]).to(BF)[:, None, :].contiguous()
        return wa, wg, bg, a_sb.to(BF).contiguous(), torch.ones_like(a_lnw, dtype=torch.float32)

    with torch.cuda.device(x.device):
        wa, wg, bg, sb_a, ones = _ad.cached("token_cond_front", params, build)
        hat, _ = ka.cond_ln(cs, ones, BF, eps_c)
        table = torch.mm(hat, wa.t())
        gate = torch.baddbmm(bg, cs.unsqueeze(0).expand(2, -1, -1), wg.transpose(1, 2))
        xa, _ = ka.epilogue(x, table[:, : 2 * d], sb_a, eps_x)
    return [xa, table, gate]


def _tail_fake(x, table, gate_t, t_sb, wa, wb, ws, eps_x):
    return torch.empty_like(x)


@opaque(fake=_tail_fake, name="token_cond_tail_sm80")
def _tail(
    x: torch.Tensor,
    table: torch.Tensor,
    gate_t: torch.Tensor,
    t_sb: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    ws: torch.Tensor,
    eps_x: float,
) -> torch.Tensor:
    """The transition on the table: x [M, d] -> x + sigmoid(gate_t) (swiglu(AdaLN(x) [Wa; Wb]^T) Ws^T)."""
    ka, kt = _ct._adaln(), _ct._tail()
    d = x.shape[-1]
    with torch.cuda.device(x.device):
        wa, wb, ws, sb = _ad.cast_params((wa, wb, ws, t_sb), BF, True)
        wab = _ad.cached("token_cond_wab", (wa, wb), lambda: torch.cat([wa, wb]))
        xb, _ = ka.epilogue(x, table[:, 2 * d :], sb, eps_x)
        # bf16 A100: the expand with the SwiGLU, the squeeze with the gated residual, each one GEMM (``gemm_epi_sm80``)
        h = _ge.swiglu_expand(xb, wab, lambda a, w: kt.swiglu_fwd(torch.mm(a, w.t())))
        return _ge.gated_residual(h, ws, x, gate_t, lambda: kt.gate_res_fwd(x, torch.mm(h, ws.t()), gate_t))


# ---- the step's blocks as one stack --------------------------------------------------------------------------------------------------------------------------------------------------------------
# A sampler step runs every token block on the SAME conditioning tensor (the stack expands the per-token single conditioning once and hands that one object to each block), so the per-block
# tables are slices of two GEMMs over the stack's packed weights: hat = LN(cond) once, [tables of every block] = hat W_a^T, [gate logits of every block] = cond W_g^T + b_g (cuBLASLt's bias epilogue,
# no broadcast copy of the bias).  The stack is learned from the calls: the blocks that ran in order on one conditioning object (same ``_version``) are recorded, and when the first of them is
# called on a new object, the tables of all of them are made at once; a block called out of that order takes the per-block path.  Inside a capture the Python below runs once, the two GEMMs are
# recorded in front of the first block.  Eager / capture only (not under torch.compile: weak references and ids).

_REC = {"cond": None, "ver": -1, "order": [], "stack": None, "tables": None}
_STACKS: dict[int, tuple] = {}  # id(first block) -> the blocks (weak references) in call order


def _close() -> None:
    order = _REC["order"]
    blocks = [r() for r in order]
    if len(blocks) >= 2 and all(b is not None for b in blocks) and len({id(b) for b in blocks}) == len(blocks):  # distinct blocks only
        if len(_STACKS) >= 64:
            _STACKS.clear()
        _STACKS[id(blocks[0])] = tuple(order)


def _params(b) -> tuple:
    att, tr = b.attention, b.transition
    ada_a, ada_t = att.ada_ln_in, tr.ada_ln_in
    return (ada_a.ln_cond.weight, ada_a.to_scale.weight, ada_a.to_bias.weight, ada_t.ln_cond.weight, ada_t.to_scale.weight, ada_t.to_bias.weight,
            att.to_scale.weight, att.to_scale.bias, tr.to_scale.weight, tr.to_scale.bias)  # fmt: skip


def _stack_tables(blocks: list, cs: torch.Tensor, eps_c: float) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(tables [P, n 4 d], gate logits [P, n 2 d]) of the ``blocks`` (block i: columns i 4 d .. and i 2 d ..), or None when they are not one family of widths / epsilons."""
    d = blocks[0].attention.ada_ln_in.to_scale.weight.shape[0]
    for b in blocks:
        ada_a, ada_t = b.attention.ada_ln_in, b.transition.ada_ln_in
        if ada_a.to_scale.weight.shape != (d, cs.shape[1]) or float(ada_a.ln_cond.eps) != eps_c or float(ada_t.ln_cond.eps) != eps_c:
            return None
    params = tuple(t for b in blocks for t in _params(b))

    def build():
        wa, wg, bg = [], [], []
        for i in range(len(blocks)):
            a_lnw, a_ws, a_wb, t_lnw, t_ws, t_wb, a_gw, a_gb, t_gw, t_gb = (t.float() for t in params[10 * i : 10 * i + 10])
            wa += [a_ws * a_lnw[None], a_wb * a_lnw[None], t_ws * t_lnw[None], t_wb * t_lnw[None]]
            wg += [a_gw, t_gw]
            bg += [a_gb, t_gb]
        return (
            torch.cat(wa).to(BF),
            torch.cat(wg).to(BF),
            torch.cat(bg).to(BF),
            torch.ones(cs.shape[1], device=cs.device, dtype=torch.float32),
        )

    with torch.cuda.device(cs.device):
        wa, wg, bg, ones = _ad.cached("token_cond_stack", params, build)
        hat, _ = _ct._adaln().cond_ln(cs, ones, BF, eps_c)
        return torch.mm(hat, wa.t()), torch.addmm(bg, cs, wg.t())


def _from_stack(block, cond: torch.Tensor, cs: torch.Tensor, eps_c: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """(table [P, 4 d], attention gate [P, d], transition gate [P, d]) of ``block`` from its stack's tables, or None (the per-block path)."""
    if torch.compiler.is_compiling() or _sw.ENV.get("FOLDJET_ENGINE_TOKEN_COND_STACK", "1") == "0":
        return None
    rec = _REC
    if rec["cond"] is None or rec["cond"]() is not cond or rec["ver"] != cond._version:
        _close()
        rec.update(cond=weakref.ref(cond), ver=cond._version, order=[], stack=None, tables=None)
        st = _STACKS.get(id(block))
        if st is not None and st[0]() is block:
            blocks = [r() for r in st]
            if all(b is not None for b in blocks):
                rec["stack"], rec["tables"] = st, _stack_tables(blocks, cs, eps_c)
    i = len(rec["order"])
    rec["order"].append(weakref.ref(block))
    st, tb = rec["stack"], rec["tables"]
    if st is None or tb is None or i >= len(st) or st[i]() is not block:
        rec["tables"] = None
        return None
    d = block.attention.ada_ln_in.to_scale.weight.shape[0]
    table, gate = tb
    if i == len(st) - 1:
        rec["tables"] = None  # the last block holds the only references from here: freed after it
    return table[:, 4 * d * i : 4 * d * (i + 1)], gate[:, 2 * d * i : 2 * d * i + d], gate[:, 2 * d * i + d : 2 * d * (i + 1)]


def forward(block, single: torch.Tensor, cond: torch.Tensor, pair: torch.Tensor, mask, extra=None) -> torch.Tensor:
    """``TokenDiTProtenix._forward_a100`` for a call ``serves`` accepted (the attention and transition ranges are the caller's)."""
    att, tr = block.attention, block.transition
    ada_a, ada_t = att.ada_ln_in, tr.ada_ln_in
    a, _, length, d = single.shape
    m = a * length
    p = _ad._period(single, cond, False)
    cs = (cond if p == m else cond[0]).reshape(-1, cond.shape[-1]).contiguous()
    res = single.contiguous()
    stacked = _from_stack(block, cond, cs, float(ada_a.ln_cond.eps))
    if stacked is not None:
        table, gate_a, gate_t = stacked
        with torch.cuda.device(res.device):
            (sb_a,) = _ad.cast_params((ada_a.to_scale.bias,), BF, True)
            xa, _ = _ct._adaln().epilogue(res.view(m, d), table[:, : 2 * d], sb_a, float(ada_a.ln_in.eps))
    else:
        xa, table, gate = _front(
            res.view(m, d),
            cs,
            ada_a.ln_cond.weight,
            ada_a.to_scale.weight,
            ada_a.to_scale.bias,
            ada_a.to_bias.weight,
            att.to_scale.weight,
            att.to_scale.bias,
            ada_t.ln_cond.weight,
            ada_t.to_scale.weight,
            ada_t.to_scale.bias,
            ada_t.to_bias.weight,
            tr.to_scale.weight,
            tr.to_scale.bias,
            float(ada_a.ln_in.eps),
            float(ada_a.ln_cond.eps),
        )
        gate_a, gate_t = gate[0], gate[1]
    mid = _aa._fused_update(att, xa.view(a, 1, length, d), cond, pair, mask, res, extra, gate_a)
    out = _tail(
        mid.reshape(m, d),
        table,
        gate_t,
        ada_t.to_scale.bias,
        tr.expand_a.weight,
        tr.expand_b.weight,
        tr.squeeze.weight,
        float(ada_t.ln_in.eps),
    )
    return out.view(a, 1, length, d)
