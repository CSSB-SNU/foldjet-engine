"""MSAPairWeightedAveraging on sm_90a for the shapes the MiniWorld kernels (`pwa_train.py`) do not cover: d_msa 64 / 128,
d_pair 128 / 256 / 384, 8 heads x 8 / 16 value channels (Protenix-v2, ESMFold2, OpenDDE), the BIG build (256 / 512 / 8 x 32) and
(128 / 512 / 8 x 8) (OpenDDE-v2) and (192 / 448 / 8 x 8) (Mol-1) (``EXTRA``), any MSA depth, any length up to
1024 in training, 2048 in inference (a length that is not a multiple of 16 is padded with masked tokens), inference and training, bf16.

The structure is the B200 one (`csrc/sm100/pwa_sm100.cu`), written for wgmma instead of tcgen05:

Forward   pair_fwd3 (csrc/pair_wide.cu: LayerNorm(d_pair) -> proj_z -> key mask -> softmax over j, mma.sync, d_pair a compile-time
                     width)  -> w [H, N, N]
          ln_vg_w   (csrc/pwa_wide.cu: y = LN(m), the LN statistics, v = y Wv^T head-major [H, N, S*C])
          cuBLAS    o = w . v
          gate_out_w (gate = y Wg^T, o * sigmoid(gate) straight from registers into the out projection, dropout, residual)
Backward  gate_bwd_w (do' = dout Wo, the gate recomputed from y: do (head-major), go, dgp)
          cuBLAS    dv = w^T . do, dw = do . v^T, and the weight gradients dWo = dout^T go, dWg | dWv = [dgp | dv]^T y
          dm_bwd_w  (dy = [dgp | dv] [Wg; Wv], LayerNorm backward + the residual gradient -> dm, dgamma, dbeta)
          pair_bwd3 (softmax backward -> proj_z backward -> LayerNorm backward -> dz, dWb, dgamma_z, dbeta_z)

Every kernel is built per (d_msa, d_hidden) / d_pair. The MiniWorld shape (64 / 128 / 8 x 32) stays on `pwa_train.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F

import foldjet_engine._envcompat  # noqa: F401  (old MINIWORLD_* environment names)
from foldjet_engine import _switches as _sw
from foldjet_engine.kernels import _cast_cuda
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.integrations import pwa_lt as _lt

H = 8
DMSA = (64, 128)
DPAIR = (128, 256, 384)
DHID = (8, 16)
# (d_msa, d_pair, d_hidden) served by the BIG build of `pwa_wide.cu` (8 heads x 32 = 256 hidden channels, IntelliFold2): the gate /
# out pass of `gate_out_w` split at the gated product into `gate_w` and `out_w` (each with one 128 KiB weight resident), the gate
# backward with the forward's sigmoid gate saved (`gate_bwd_big_w`), and dy = [dgp | dv] [Wg; Wv] on cuBLAS ahead of the
# LayerNorm backward (`ln_bwd_w`); the pair side is `pair_wide.cu` at d_pair 512
BIG = ((256, 512, 32),)
# (d_msa, d_pair, d_hidden) outside the DMSA x DPAIR x DHID grid, 8 heads, inference and training: OpenDDE-v2 (d_msa 128 on the d_pair 512 pair kernels) and Mol-1 (d_msa 192 -- the LayerNorm at 24 channels a lane,
# csrc/pwa_wide.cu LCOL -- on the d_pair 448 pair kernels)
EXTRA = ((128, 512, 8), (192, 448, 8))
NMAX = 1024  # training: the pair backward stages a row of w / dw logits [H][N] fp32 on its tile ring (pair_wide.cu pair_bwd3)
# inference: past 2048 (where the bf16 row of logits [H][N] stops fitting next to the tiles) pair_fwd3 stages the logits in the output rows
# (pair_wide.cu GLOB); the bound is the H100's 80 GB (pair [N, N, d_pair] + w [8, N, N])
NMAX_INFER = 8192
NMAX_INFER_SMEM = 2048  # the longest inference N whose row of logits stays in shared memory (the unchanged path; pair_wide.cu NMAX_FWD)
_I32 = 2**31 - 1


def long_refusal(n: int, s: int, d_msa: int, d_hidden: int, device: torch.device | None = None) -> str | None:
    """Why an inference call past ``NMAX_INFER_SMEM`` tokens cannot run (None: it can): the 32-bit element offsets of the MSA-side kernels, and the
    workspace (w [8, N, N] bf16, v / o [8, N, S * C], y / out [S, N, D]) against the free device memory -- a clean refusal instead of an out-of-memory.
    The free-memory check is skipped while a CUDA graph is captured or torch.compile traces (the activations are allocated by then)."""
    if n <= NMAX_INFER_SMEM:
        return None
    hc = H * d_hidden
    if s * n * max(d_msa, hc) > _I32:
        return f"S * N * max(d_msa, d_hidden * {H}) = {s * n * max(d_msa, hc)} exceeds the kernels' 32-bit element offsets (S={s}, N={n})"
    work = 2 * H * n * n + 2 * s * n * (2 * hc + 3 * d_msa) + (256 << 20)
    if device is not None and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing():
        free = (
            torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        )  # the caching allocator's unused blocks are free too
        if work > free:
            return f"the long-N workspace needs {work / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free (N={n}, S={s})"
    return None


_EXT: dict[str, Any] = {}


def supported(d_msa: int, d_pair: int, n_head: int, d_hidden: int) -> bool:
    return n_head == H and (
        (d_msa in DMSA and d_pair in DPAIR and d_hidden in DHID) or (d_msa, d_pair, d_hidden) in BIG or (d_msa, d_pair, d_hidden) in EXTRA
    )


def is_big(d_msa: int, d_hidden: int) -> bool:
    """The value / gate widths that the BIG build serves (H * d_hidden > 128 or d_msa * H * d_hidden > 16384)."""
    return H * d_hidden > 128 or d_msa * H * d_hidden > 16384


def describe() -> str:
    return (
        f"d_msa in {DMSA}, d_pair in {DPAIR}, {H} heads x d_hidden in {DHID}, or (d_msa, d_pair, d_hidden) in {BIG} with {H} heads, "
        f"or in {EXTRA} with {H} heads"
    )


def _load(name: str, src: str, flags: list[str]):
    if name in _EXT:
        return _EXT[name]
    from foldjet_engine.kernels._nvcc import load_extension as load

    csrc = Path(__file__).with_name("csrc")
    _EXT[name] = load(
        name=name,
        sources=[str(csrc / src)],
        extra_include_paths=[str(csrc)],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--use_fast_math",
            *flags,
        ],
        extra_cflags=["-O3"],
    )
    return _EXT[name]


# d_pair -> (warps per CTA, CTAs per SM) of the pair kernels; 448: the fastest of 2 x 1, 2 x 2, 4 x 1, 6 x 1 (8 x 1 exceeds the shared memory) at
# every N of 256 .. 2048 (H100, pair_fwd3 under a CUDA graph: 41 / 133 / 461 / 1008 / 1754 us at N 256 / 512 / 1024 / 1536 / 2048)
PAIR_CFG: dict[int, tuple[int, int]] = {128: (8, 2), 256: (4, 3), 384: (6, 1), 448: (4, 1), 512: (4, 1)}  # 512: two 16 KiB tiles per warp


# inference at N 448: d_pair -> (warps per CTA, CTAs per SM) where PAIR_CFG's slots leave the 448 rows just over one wave (d_pair 256: 396 slots at 4 x 3, 528 at 2 x 4;
# H100 58.5 -> 43.2 us, bit-identical)
PAIR_CFG_INFER_448: dict[int, tuple[int, int]] = {256: (2, 4)}


def _pair(d_pair: int, infer_n: int | None = None):
    nwarp, minb = PAIR_CFG_INFER_448.get(d_pair, PAIR_CFG[d_pair]) if infer_n == 448 else PAIR_CFG[d_pair]
    return _load(
        f"miniworld_pwa_pair_wide_{d_pair}_{nwarp}_{minb}",
        "pair_wide.cu",
        [f"-DPW_DZ={d_pair}", f"-DPW_NWARP={nwarp}", f"-DPW_MINB={minb}"],
    )


#: 3.0.1: the backward's dropout-mask application and the BIG build's dv permute-copy run in `csrc/pwa_wide_aux.cu` (one build,
#: shape-independent);
#: False = the 3.0.0 PyTorch elementwise / strided copy (bit-identical results; the A/B switch of the speed measurements)
FUSED_BWD_AUX = True


def _aux():
    return _load("miniworld_pwa_wide_aux", "pwa_wide_aux.cu", [])


#: experiments: warpgroups a CTA of ln_vg_kernel (None: the build's default, csrc/pwa_wide.cu PW_LWG)
LN_VG_LWG: int | None = int(_sw.ENV["MWE_PWA_LWG"]) if _sw.ENV.get("MWE_PWA_LWG") else None


def _value(d_msa: int, d_hidden: int):
    extra = [] if LN_VG_LWG is None else [f"-DPW_LWG={LN_VG_LWG}"]
    return _load(
        f"miniworld_pwa_wide_{d_msa}_{d_hidden}" + ("" if LN_VG_LWG is None else f"_lwg{LN_VG_LWG}"),
        "pwa_wide.cu",
        [f"-DPW_D={d_msa}", f"-DPW_C={d_hidden}", *extra],
    )


#: BIG build (d_msa 256 x 8 x 32) inference: ln_vg_w keeps y and gate_w reads it (True), or gate_w normalises m again (False)
BIG_INFER_Y = True


_ZERO32: dict = {}


def _zeros32(like: torch.Tensor) -> torch.Tensor:
    """fp32 zeros shaped like ``like`` (the pair LayerNorm's absent beta): made once per (device, shape), not by a fill kernel a call (a graph
    replay pays ~1.5 us per node). Never evicted (a captured graph reads it); a first call inside a capture makes a fresh one."""
    key = (like.device, tuple(like.shape))
    t = _ZERO32.get(key)
    if t is None:
        t = torch.zeros(like.shape, dtype=torch.float32, device=like.device)
        if not torch.cuda.is_current_stream_capturing() and len(_ZERO32) < 64:
            _ZERO32[key] = t
    return t


def _forward_math(args: list[torch.Tensor], eps_m: float, eps_z: float, p_drop: float, save: bool):
    msa, pair, pm, lnm_w, lnm_b, wv, wg, lnz_w, wb, wo = args
    bf = torch.bfloat16
    m = msa[0]
    z = pair[0]
    d_msa, d_pair, hc = m.shape[2], z.shape[2], wv.shape[0]
    kv, kp = _value(d_msa, hc // H), _pair(d_pair, None if save else m.shape[1])
    # the module has no pair-LayerNorm beta (a per-head constant on the logits, invisible to the softmax): the kernels take zeros
    w16 = kp.pair_fwd3(
        z,
        pm,
        lnz_w.detach().float().contiguous(),
        _zeros32(lnz_w),
        eps_z,
        wb.detach(),
    )
    lnw, lnb = lnm_w.detach().float().contiguous(), lnm_b.detach().float().contiguous()
    big = is_big(d_msa, hc // H)
    if not save:
        from foldjet_engine.kernels.integrations import pwa_fp8 as _f8

        # EXPERIMENTAL opt-in (off by default): e4m3 w / v in the key contraction
        if _f8.serves_wide(d_msa, hc // H, m.shape[0], m.shape[1]):
            wv16, wg16, wo16 = (t.detach().to(bf).contiguous() for t in (wv, wg, wo))
            return _f8.forward_wide(m, wv, lnw, lnb, wv16, wg16, wo16, eps_m, w16, kv)
    if save:
        wv16, wg16, wo16 = _cast_cuda.cast([wv.detach(), wg.detach(), wo.detach()], [bf, bf, bf], force=True)
    # inference: the bf16 weight forms are made while the weights are unchanged (a capture reads the entry its eager warm-up made: no cast
    # kernels in the graph)
    else:
        from foldjet_engine.kernels import _capture

        wv16, wg16, wo16 = _capture.param_forms(
            "pwa_wide_w16", [wv, wg, wo], lambda: tuple(t.detach().to(bf).contiguous() for t in (wv, wg, wo)), capture_reads_eager=True
        )
    v, y, stats = kv.ln_vg_w(
        m, lnw, lnb, wv16, eps_m, save or (big and BIG_INFER_Y)
    )  # inference keeps no y: gate_out_w normalises m again (the BIG build: BIG_INFER_Y)
    o = torch.bmm(w16, v) if save else _lt.bmm(w16, v)  # [H, N, N] x [H, N, S*C]: the contraction on cuBLAS (inference: the measured configuration where listed)
    dmask, dscale = None, 1.0
    if p_drop > 0:  # the module's drop_msa: one keep-mask per (token, channel) shared over the MSA rows
        dmask = (torch.rand(m.shape[1], d_msa, device=m.device, dtype=bf) > p_drop).to(bf)
        dscale = 1.0 / (1.0 - p_drop)
    if is_big(d_msa, hc // H):  # gate_out_w split at the gated product; training keeps the sigmoid gate g for the backward
        if not save:
            a, _ = kv.gate_w(o, y, wg16, False) if BIG_INFER_Y else kv.gate_w(o, m, wg16, False, lnw, lnb, eps_m)
            return kv.out_w(a, m, wo16, dmask, dscale)
        a, g = kv.gate_w(o, y, wg16, True)
        return kv.out_w(a, m, wo16, dmask, dscale), w16, v, y, stats, o, dmask, g
    if not save:
        return kv.gate_out_w(o, m, m, wg16, wo16, dmask, dscale, lnw, lnb, eps_m)
    out = kv.gate_out_w(o, y, m, wg16, wo16, dmask, dscale)
    return out, w16, v, y, stats, o, dmask, None


def contraction(args: list[torch.Tensor], eps_m: float, eps_z: float):
    """Inference up to the contraction: ``(o [H, N, S*C], (gamma, beta, Wg, Wo))``, for a caller that owns the gate / out pass (d_msa 64, 8 x 8:
    ``msa_attention_transition_h100``). The kernels and weight forms of ``_forward_math(save=False)``."""
    from foldjet_engine.kernels import _capture

    msa, pair, pm, lnm_w, lnm_b, wv, wg, lnz_w, wb, wo = args
    m, z, bf = msa[0], pair[0], torch.bfloat16
    w16 = _pair(z.shape[2], m.shape[1]).pair_fwd3(z, pm, lnz_w.detach().float().contiguous(), _zeros32(lnz_w), eps_z, wb.detach())
    lnw, lnb = lnm_w.detach().float().contiguous(), lnm_b.detach().float().contiguous()
    wv16, wg16, wo16 = _capture.param_forms(
        "pwa_wide_w16", [wv, wg, wo], lambda: tuple(t.detach().to(bf).contiguous() for t in (wv, wg, wo)), capture_reads_eager=True
    )
    v = _value(m.shape[2], wv.shape[0] // H).ln_vg_w(m, lnw, lnb, wv16, eps_m, False)[0]
    return _lt.bmm(w16, v), (lnw, lnb, wg16, wo16)


def _forward_fake(args, eps_m, eps_z, p_drop):
    m = args[0]
    _, s, n, d = m.shape
    hc = args[5].shape[0]
    dev, bf = m.device, torch.bfloat16
    return [
        torch.empty((s, n, d), device=dev, dtype=bf),
        torch.empty((H, n, n), device=dev, dtype=bf),
        torch.empty((H, n, s * (hc // H)), device=dev, dtype=bf),
        torch.empty((s, n, d), device=dev, dtype=bf),
        torch.empty((s, n, 2), device=dev, dtype=torch.float32),
        torch.empty((H, n, s * (hc // H)), device=dev, dtype=bf),
        torch.empty((n, d) if p_drop else (0,), device=dev, dtype=bf),
        torch.empty((s, n, hc) if is_big(d, hc // H) else (0,), device=dev, dtype=bf),
    ]


@opaque(fake=_forward_fake, name="pwa_h100w_fwd")
def _forward_op(args: list[torch.Tensor], eps_m: float, eps_z: float, p_drop: float) -> list[torch.Tensor]:
    out, w16, v, y, stats, o, dmask, g = _forward_math(args, eps_m, eps_z, p_drop, True)
    return [
        out,
        w16,
        v,
        y,
        stats,
        o,
        dmask if dmask is not None else args[0].new_empty((0,)),
        g if g is not None else args[0].new_empty((0,)),  # the BIG build's sigmoid gate [S, N, HC]
    ]


def _infer_fake(args, eps_m, eps_z):
    return torch.empty_like(args[0][0])


@opaque(fake=_infer_fake, name="pwa_h100w_infer")
def _inference_op(args: list[torch.Tensor], eps_m: float, eps_z: float) -> torch.Tensor:
    return cast(torch.Tensor, _forward_math(args, eps_m, eps_z, 0.0, False))  # save=False: the output alone


def _backward_fake(args, kept, dres, eps_m, eps_z, p_drop):
    return [
        torch.empty_like(args[0][0]),
        torch.empty_like(args[1][0]),
        *[torch.empty_like(args[i]) for i in (3, 4, 5, 6, 7, 8, 9)],
    ]


@opaque(fake=_backward_fake, name="pwa_h100w_bwd")
def _backward_op(
    args: list[torch.Tensor],
    kept: list[torch.Tensor],
    dres: torch.Tensor,
    eps_m: float,
    eps_z: float,
    p_drop: float,
) -> list[torch.Tensor]:
    msa, pair, _pm, lnm_w, lnm_b, wv, wg, lnz_w, wb, wo = args
    w16, v, y, stats, o, dmask, g = kept
    bf = torch.bfloat16
    m, z = msa[0], pair[0]
    s, n, d_msa = m.shape
    d_pair, hc = z.shape[2], wv.shape[0]
    kv, kp = _value(d_msa, hc // H), _pair(d_pair)
    wg16, wv16, wo16 = _cast_cuda.cast([wg.detach(), wv.detach(), wo.detach()], [bf, bf, bf], force=True)
    dres = dres.contiguous()
    # the residual's gradient is dres itself; the update's is dres * mask / (1 - p) (what autograd of x * mask / (1-p) gives)
    if not p_drop:
        dout = dres
    elif FUSED_BWD_AUX:
        dout = _aux().drop_bwd_w(
            dres, dmask, 1.0 / (1.0 - p_drop)
        )  # one pass: bf16(bf16(dres * keep) * scale), the two PyTorch ops' arithmetic
    else:
        dout = (dres * dmask[None] * (1.0 / (1.0 - p_drop))).contiguous()
    dgv = torch.empty((s, n, 2 * hc), device=m.device, dtype=bf)  # [dgp | dv], natural layout
    big = is_big(d_msa, hc // H)
    if big:  # the gate is the forward's g (no Wg on chip)
        do, go = kv.gate_bwd_big_w(o, g, dout, wo16.t().contiguous(), dgv)
    else:
        if FUSED_BWD_AUX:
            wot16, wgvt16 = _aux().pack_bwd_w(wg16, wv16, wo16)
        else:
            wot16, wgvt16 = wo16.t().contiguous(), torch.cat([wg16, wv16], 0).t().contiguous()
        do, go = kv.gate_bwd_w(o, y, dout, wg16, wot16, dgv)
    dwo = torch.mm(dout.view(s * n, d_msa).t(), go.view(s * n, hc))  # [D, HC]
    dv = torch.bmm(w16.transpose(1, 2), do)  # head-major [H, N, S*C]
    dw = torch.bmm(do, v.transpose(1, 2))  # [H, N, N]; PyTorch's dw is bf16 too
    if big:
        # dv into the natural [dgp | dv] buffer, dy = [dgp | dv] [Wg; Wv] on cuBLAS in fp32 (a 256 KiB weight: no room on chip next to
        # the tiles), then the LayerNorm backward + the residual gradient
        c = hc // H
        if FUSED_BWD_AUX:
            _aux().perm_dv_w(dv, dgv, hc)
        else:
            dgv[..., hc:].view(s, n, H, c).copy_(dv.view(H, n, s, c).permute(2, 1, 0, 3))
        dy = torch.mm(dgv.view(s * n, 2 * hc), torch.cat([wg16, wv16], 0), out_dtype=torch.float32)
        dm, dlw, dlb = kv.ln_bwd_w(dy, m, stats, dres, lnm_w.detach().float().contiguous())
    else:
        dm, dlw, dlb = kv.dm_bwd_w(
            dv,
            dgv,
            m,
            stats,
            dres,
            wgvt16,
            lnm_w.detach().float().contiguous(),
        )
    dwgv = torch.mm(dgv.view(s * n, 2 * hc).t(), y.view(s * n, d_msa))  # [2 HC, D]: dWg over dWv
    dz, dwb, dzw, _ = kp.pair_bwd3(
        z,
        w16,
        dw,
        lnz_w.detach().float().contiguous(),
        _zeros32(lnz_w),
        eps_z,
        wb.detach(),
    )
    # Batch all parameter gradient casts/copies in one launch (dlw/dlb/dzw/dwb are already fresh non-aliasing fp32 tensors;
    # dwgv[hc:] and dwgv[:hc] are slices so force=True gives them non-aliasing output buffers).
    p_srcs = [dlw, dlb, dwgv[hc:], dwgv[:hc], dzw, dwb, dwo]
    p_refs = [lnm_w, lnm_b, wv, wg, lnz_w, wb, wo]
    need_idx = [i for i, (s_, r_) in enumerate(zip(p_srcs, p_refs, strict=True)) if s_.dtype != r_.dtype or i in (2, 3)]
    out_p = list(p_srcs)
    if need_idx:
        casted = _cast_cuda.cast([p_srcs[i] for i in need_idx], [p_refs[i].dtype for i in need_idx], force=True)
        for i, t in zip(need_idx, casted, strict=True):
            out_p[i] = t
    return [dm, dz, *out_p]


class PwaWideFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        tensors = list(args[:10])
        ctx.eps_m, ctx.eps_z, ctx.p_drop = args[10:]
        out, *kept = _forward_op(tensors, ctx.eps_m, ctx.eps_z, ctx.p_drop)
        ctx.save_for_backward(*tensors, *kept)
        return out[None]

    @staticmethod
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        g = _backward_op(list(vals[:10]), list(vals[10:]), dy[0], ctx.eps_m, ctx.eps_z, ctx.p_drop)
        return (g[0][None], g[1][None], None, *g[2:], None, None, None)


def _prepare(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None):
    """Pad the length to a multiple of 16 (masked tokens); -> (msa, pair, key mask [N] bf16, original N)."""
    n = msa.shape[2]
    pn = -n % 16
    if pn:
        msa = F.pad(msa, (0, 0, 0, pn))
        pair = F.pad(pair, (0, 0, 0, pn, 0, pn))
    if mask is None:
        km = torch.ones(n + pn, dtype=torch.bfloat16, device=msa.device)
        if pn:
            km[n:] = 0
    else:
        km = mask[0].to(torch.bfloat16)
        if pn:
            km = F.pad(km, (0, pn))
    return msa.contiguous(), pair.contiguous(), km.contiguous(), n


def pair_weighted_averaging(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """msa + MSAPairWeightedAveraging(msa, pair, mask) with grad: the residual and the row dropout are inside the kernel."""
    eps_m = float(getattr(module.ln_msa, "eps", 1e-5))
    eps_z = float(getattr(module.ln_pair, "eps", 1e-5))
    p_drop = float(module.drop_msa.p_drop) if module.training else 0.0
    m, z, km, n = _prepare(module, msa, pair, mask)
    out = PwaWideFn.apply(
        m,
        z,
        km,
        module.ln_msa.weight,
        module.ln_msa.bias,
        module.to_value.weight,
        module.to_gate.weight,
        module.ln_pair.weight,
        module.to_bias.weight,
        module.to_out.weight,
        eps_m,
        eps_z,
        p_drop,
    )
    return out[:, :, :n] if out.shape[2] != n else out


def inference_args(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> tuple[list[torch.Tensor], int]:
    """(the argument list of ``_inference_op``, the unpadded length)"""
    m, z, km, n = _prepare(module, msa, pair, mask)
    ln_m, ln_z = module.ln_msa, module.ln_pair
    weights = [
        ln_m.weight,
        ln_m.bias,
        module.to_value.weight,
        module.to_gate.weight,
        ln_z.weight,
        module.to_bias.weight,
        module.to_out.weight,
    ]
    return [m, z, km, *weights], n


def pair_weighted_averaging_inference(module, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    eps_m = float(getattr(module.ln_msa, "eps", 1e-5))
    eps_z = float(getattr(module.ln_pair, "eps", 1e-5))
    args, n = inference_args(module, msa, pair, mask)
    out = _inference_op(args, eps_m, eps_z)[None]
    return out[:, :, :n] if out.shape[2] != n else out
