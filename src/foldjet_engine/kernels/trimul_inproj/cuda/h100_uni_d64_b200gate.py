"""B200-style D64 training gate-gradient placement on H100.

B1 stores BF16 dGout. B7 accumulates dGout @ Wg with the input projection
gradient in FP32. Constant accumulator indices avoid local array traffic.
The original normalization-statistics saves and forward path are retained.
The D64 training path the integration selects (``kernels.integrations.trimul_h100``).
"""

from __future__ import annotations

import torch
from foldjet_engine.kernels._device import num_sms
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as _H100_BMM
from torch.autograd.function import once_differentiable

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda import h100_d64_b200gate as D64

R = T.SOURCES / "d64_train"
WIDTH = 64
HIDDEN = 64
K3_TILE = (2, 64, 4, 1)


def supports(width, length) -> bool:
    return width == WIDTH and ((length % 128 == 0 and length >= 128) if T.cuda_training_aux_enabled() else length in (384, 768))


def _k3_smem(tile):
    bi, bj, slots, _ = tile
    bmt = bi * bj
    nkcz = WIDTH // 64
    nbar = 2 * nkcz + 2 + 2 * slots
    return (
        bmt // 64 * HIDDEN * 128
        + nkcz * bmt * 128
        + slots * max(WIDTH, HIDDEN) * 64
        + 8 * 16 * 64 * 2
        + (2 * WIDTH + 2 * HIDDEN) * 4
        + (nbar * 8 + 127) // 128 * 128
    )


@T.device_cache
def _k3(tile, bias=False, residual=True):
    """``bias`` (AlphaFold 2): the ``save_k3_c1`` member, which adds ``K3Params.bias_og`` / ``bias_o`` to the fp32 accumulators before
    the gate -- a separate kernel of the same cubin, so the bias-free save-K3 keeps its instruction stream."""
    bi, bj, slots, acc = tile
    defines = dict(
        MW_CZ=WIDTH,
        MW_HIDDEN=HIDDEN,
        MW_SAVE_PG=0,
        MW_PG_METHOD=-1,
        XHAT_FP32=-1,
        MW_SAVE_IN=0,
        MW_SAVE_OUT=0,
        MW_STORE_METHOD=0,
        MW_SAVE_STATS_IN=1,
        MW_SAVE_STATS_OUT=1,
        MW_BI=bi,
        MW_BJ=bj,
        MW_SLOT=slots,
        MW_ACC=acc,
        TMN_K3_REGS_24_240=1,
        MW_SERIAL=1,
        MW_FUSED=1,
    )
    cubin = T.compile(R / "save_k3_d64.cu", D64._flags(T._upstream() / "csrc", defines.items()))
    k = T.load_unit(str(cubin), "d64_save_k3").kernel(("save_k3_c1u" if not residual else "save_k3_c1") if bias else "save_k3")
    smem = _k3_smem(tile)
    k.set_max_dynamic_smem(smem)
    return k, smem


B1W_SMEM, B2W_SMEM = 171008, 170560  # == b1::SMEM, b2::SMEM in uni_bwd_wg.cu (every variant)
#: the AlphaFold 2 (_c1) B2 stages its ones operand and its [256] front constants PAST b2::SMEM (== b2::SMEM_BIAS); B1 needs no byte more
B2W_SMEM_BIAS = (B2W_SMEM + 1023) // 1024 * 1024 + 2048
B1W_SLOT, B2W_SLOT = 4096 + 128 + 4096, 16384 + 128
#: + db_o / db_og (B1) and the [256] packed-row front bias gradient (B2): appended, so no existing offset moves
B1W_SLOT_BIAS, B2W_SLOT_BIAS = B1W_SLOT + 128, B2W_SLOT + 256
FINW_OUT = B2W_SLOT + B1W_SLOT
FINW_OUT_BIAS = B2W_SLOT_BIAS + B1W_SLOT_BIAS


@T.device_cache
def _bwd_wg(master=False, affine_split=False, gatepipe=True, bias=False, nores=False):
    defines = [("MASTER_FP32", int(master))]
    if affine_split:
        defines.append(("UNI_AFFINE_SPLIT", 1))
    # Outgoing L256 has no reproducible complete-workload improvement.
    # Full-module gains are qualified for the nonsplit affine reduction.
    # Preserve the separately forced split configuration and the L256 fallback.
    # one source (h100_sources/d64_train/uni_bwd_wg.cu): b7gate, gatepipe, or gatepipe with the register-resident affine sums
    defines += [("GATEPIPE", int(gatepipe)), ("AFFINE_REG", int(gatepipe and not affine_split))]
    cubin = T.compile(R / "uni_bwd_wg.cu", D64._flags(R, defines))
    unit = T.load_unit(str(cubin), "uni64_bwd_wg")
    # ``bias`` (AlphaFold 2): the _c1 members of the same cubin -- B1 folds the two output constants into the pb / gb it already
    # stages and writes their column sums past its slot, B2 carries the front's four and reduces theirs with one m64n8k16 per block.
    # ``nores`` (residual=False) touches B2 alone: it is the kernel that holds the input-LN backward's identity term.  B1 and the
    # finish compute the same numbers either way.
    c1 = "_c1" if bias else ""
    c1b2 = ("_c1u" if nores else "_c1") if bias else ""
    b2name = ("uni64_b2w_affinereg" if not affine_split else "uni64_b2w_gatepipe") if gatepipe else "uni64_b2w_b7gate"
    b1 = unit.kernel("uni64_b1w_b7gate" + c1)
    b2 = unit.kernel(b2name + c1b2)
    fin = unit.kernel("uni64_finw_b7gate" + c1)
    b1.set_max_dynamic_smem(B1W_SMEM)
    b2.set_max_dynamic_smem(B2W_SMEM_BIAS if bias else B2W_SMEM)
    return b1, b2, fin


# --------------------------------------------------------------------------- forward
# Batched samples (x [B, n, n, 64]): as ``h100_d64_b200gate`` -- rows = B n of the slow token axis in K1 / K3, planes [c, B n, n] folded
# into
# cuBLAS's batch dim, pair mask [B n, n], dropout scale [B n, 64].
def _front(x, w1, maskf, gi, bi, ab, bias=None):
    """``bias`` (AlphaFold 2): ``(gate, projection)`` fp32 [2 HIDDEN] constants per plane channel; the packaged K1's ``_c1``
    instantiation of this tile adds them to the accumulators before ``sigmoid(g) p m`` (the same kernel family the biased D128
    inference takes, here at AlphaFold 2's template-pair-stack width)."""
    kk, K = D64._k1()
    bsz, n = x.shape[0], x.shape[1]
    cfg = K.lookup("sm_90a", WIDTH, HIDDEN, "b", N=n)["k1"]
    kk.k1(
        x[0] if bsz == 1 else x.view(bsz * n, n, WIDTH),
        maskf,
        {"w1": w1, "ln_in_w": gi, "ln_in_b": bi},
        ab,
        N=n,
        Np=n,
        cz=WIDTH,
        ch=HIDDEN,
        cfg=cfg,
        lnm=2,
        eps=1e-5,
        cache=_k1_cache(),
        rows=bsz * n,
        bias=bias,
    )


@T.device_cache
def _k1_cache():
    return {}


def _bmm(a, b, *, out):
    if T.d64_uni_owned_bmm_enabled(a.shape[-1]):
        from ._h100_pack import owned_bmm

        return owned_bmm(a, b, out=out)
    return _H100_BMM.bmm(a, b, out=out)


fold = D64.fold


def _triangle(ab, tri, outgoing):
    left, right = fold(ab[:HIDDEN]), fold(ab[HIDDEN:])
    if outgoing:
        _bmm(left, right.transpose(-1, -2), out=fold(tri))
    else:
        _bmm(left.transpose(-1, -2), right, out=fold(tri))


def _output(x, tri, wg, wp, gi, bi, go, bo, ds, y, stats, bias=None, residual=True):
    """``bias`` (AlphaFold 2): ``(gating linear, output projection)`` fp32 [WIDTH] constants (``K3Params.bias_og`` / ``bias_o``, which
    sit in the parameter block's alignment padding, so a bias-free call packs two null pointers)."""
    L = T._launch_module()
    bsz, n = x.shape[0], x.shape[1]
    rows = bsz * n
    m = rows * n
    bi_, bj, _, _ = K3_TILE
    k, smem = _k3(K3_TILE, bias is not None, residual)
    tj = (n + bj - 1) // bj
    tiles = ((rows + bi_ - 1) // bi_) * tj
    ymap = D64._map(y, [64, 16, 1], [WIDTH, n, rows], [WIDTH * 2, n * WIDTH * 2])
    base = L.Struct.fixed(
        "h100_uni64_affinereg_v3:k3base",
        [
            D64._map(x, [64, bj, bi_], [WIDTH, n, rows], [WIDTH * 2, n * WIDTH * 2]),
            D64._map(tri, [64, 1, 64], [n, rows, HIDDEN], [n * 2, m * 2]),
            D64._map(wg, [64, 32], [WIDTH, WIDTH], [WIDTH * 2]),
            D64._map(wp, [64, 32], [HIDDEN, WIDTH], [HIDDEN * 2]),
            ymap,
            gi,
            bi,
            go,
            bo,
            x,
            y,
            None,
            n,
            n,
            tj,
            tiles,
            1,
            0,
            1e-5,
            0,
            # K3Params.bias_og / bias_o (AlphaFold 2): in the block's alignment padding, null on the bias-free call
            None if bias is None else bias[0],
            None if bias is None else bias[1],
        ],
    )
    params = L.Struct.fixed(
        "h100_uni64_affinereg_v3:k3",
        [base, ds, ymap, ymap, None, None, stats[0], stats[1], stats[2], stats[3], ymap, ymap, None, None, 0 if bsz == 1 else rows],
    )
    k.launch((min(tiles, num_sms()), 1, 1), (384, 1, 1), [params], smem)


def _prepare(leaves, mask):
    x, wl, wlg, wr, wrg = leaves[:5]
    n = x.shape[1]
    w1 = x.new_empty((4 * HIDDEN, WIDTH))
    T.pack_into(w1, wl, wlg, wr, wrg)
    return w1, mask.reshape(n, n).to(torch.float32, copy=True)


def _run_forward(leaves, mask, ds, outgoing, save, bias=None, residual=True):
    prepared = len(leaves) == 12
    x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves[:11]
    bsz, n = x.shape[0], x.shape[1]
    w1, maskf = (leaves[11], mask) if prepared else _prepare(leaves, mask)
    ab = x.new_empty((2 * HIDDEN, bsz * n, n))
    tri = x.new_empty((HIDDEN, bsz * n, n))
    stats = torch.empty((4, bsz * n * n), device=x.device, dtype=torch.float32)
    y = T.take_output(x)
    _front(x, w1, maskf, gi, bi, ab, None if bias is None else (bias[0], bias[1]))
    _triangle(ab, tri, outgoing)
    _output(
        x,
        tri,
        wg,
        wp,
        gi,
        bi,
        go,
        bo,
        ds.reshape(bsz * n, WIDTH),
        y,
        stats,
        None if bias is None else (bias[2], bias[3]),
        residual,
    )
    if not save:
        return y
    return [y, ab, tri, stats] if prepared else [y, ab, tri, stats, w1, maskf]


def _forward_fake(leaves, mask, ds, outgoing):
    """Output plus saved ab, tri, LN statistics [mean_in, rstd_in, mean_out, rstd_out], weight pack, FP32 mask."""
    x = leaves[0]
    bsz, n = x.shape[0], x.shape[1]
    r = bsz * n
    if len(leaves) == 12:
        return [
            torch.empty_like(x),
            x.new_empty((2 * HIDDEN, r, n)),
            x.new_empty((HIDDEN, r, n)),
            x.new_empty((4, r * n), dtype=torch.float32),
        ]
    return [
        torch.empty_like(x),
        x.new_empty((2 * HIDDEN, r, n)),
        x.new_empty((HIDDEN, r, n)),
        x.new_empty((4, r * n), dtype=torch.float32),
        x.new_empty((4 * HIDDEN, WIDTH)),
        x.new_empty((r, n), dtype=torch.float32),
    ]


@opaque(fake=_forward_fake, name="trimul_h100_affinereg_uni64_train_fwd")
def forward(leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool) -> list[torch.Tensor]:
    """Training forward; returns ``[y, ab, tri, stats, w1, maskf]`` (all freshly allocated)."""
    with T.preserved_d64_context(T.d64_training(leaves[0], outgoing=outgoing)), T.native_context(leaves[0].device):
        return _run_forward(leaves, mask, ds, outgoing, True)


def _forward_nograd_fake(leaves, mask, ds, outgoing):
    """Output only."""
    return torch.empty_like(leaves[0])


@opaque(fake=_forward_nograd_fake, name="trimul_h100_affinereg_uni64_dropout_nograd")
def forward_nograd(leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool) -> torch.Tensor:
    """Training-mode (dropout) forward without autograd: no saved activations are returned."""
    with T.preserved_d64_context(T.d64_training(leaves[0], outgoing=outgoing)), T.native_context(leaves[0].device):
        return _run_forward(leaves, mask, ds, outgoing, False)


# --------------------------------------------------------------------------- backward
def _run_backward(leaves, mask, ds, saved, dy, outgoing, master=False, bias=None, residual=True):
    """``bias`` (AlphaFold 2) = ``af2_bias_forms(...)``: the _c1 B1 / B2 / finish members run and six more gradients come back --
    the four front ones (B2's packed-row column sums) and the two output ones (B1's)."""
    x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    ab, tri, stats, w1, maskf = saved
    L = T._launch_module()
    bsz, n = x.shape[0], x.shape[1]
    m = bsz * n * n  # tokens b-major: B1 / B2 run over every sample's rows, the weight partials sum them
    h = WIDTH
    dy = dy.contiguous()
    c1 = bias is not None
    b1, b2, fin = _bwd_wg(
        master, T.d64_uni_affine_enabled(x, outgoing), gatepipe=not (outgoing and n == 256), bias=c1, nores=not residual
    )
    sms = num_sms()
    ntiles = m // 64
    g1 = min(sms, (ntiles + 1) // 2)
    g2 = min(sms, ntiles)
    planes = lambda t: D64._map2(t, [64, 64], [m, HIDDEN], [m * 2])
    rows = lambda t: D64._map2(t, [64, 64], [h, m], [h * 2])
    dt = torch.empty_like(tri)
    dgate = torch.empty_like(x)
    p1 = torch.empty((g1, B1W_SLOT_BIAS if c1 else B1W_SLOT), device=x.device, dtype=torch.float32)
    params = L.Struct.fixed(
        "h100_uni64_affinereg_v3:b1w",
        [
            planes(tri),
            rows(x),
            rows(dy),
            D64._map2(ds.reshape(bsz * n, h).contiguous(), [64, 64], [h, bsz * n], [h * 2]),
            D64._map2(stats, [64, 4], [m, 4], [m * 4], "none"),
            planes(dt),
            rows(dgate),
            wp,
            wg,
            go,
            bo,
            gi,
            bi,
            p1,
            ntiles,
            n,
            None,
            # B1Params.bias_o / bias_og (AlphaFold 2): null on the bias-free call
            None if bias is None else bias[3],
            None if bias is None else bias[2],
        ],
    )
    b1.launch((g1, 1, 1), (256, 1, 1), [params], B1W_SMEM)
    left, right, dtf = fold(ab[:HIDDEN]), fold(ab[HIDDEN:]), fold(dt)
    dl = torch.empty_like(tri)
    dr = torch.empty_like(tri)
    if outgoing:  # tri = l r^T
        _bmm(dtf, right, out=fold(dl))
        _bmm(dtf.transpose(-1, -2), left, out=fold(dr))
    else:  # tri = l^T r
        _bmm(right, dtf.transpose(-1, -2), out=fold(dl))
        _bmm(left, dtf, out=fold(dr))
    dx = T.take_input_grad(x)
    p2 = torch.empty((g2, B2W_SLOT_BIAS if c1 else B2W_SLOT), device=x.device, dtype=torch.float32)
    params = L.Struct.fixed(
        "h100_uni64_affinereg_v3:b2w",
        [
            planes(dl),
            planes(dr),
            rows(x),
            rows(dgate),
            rows(dy),
            D64._map2(stats, [64, 2], [m, 4], [m * 4], "none"),
            D64._map2(maskf.reshape(m), [64, 1], [m, 1], [m * 4], "none"),
            rows(dx),
            w1,
            wg,
            gi,
            bi,
            p2,
            ntiles,
            None,
            # B2Params.biasf (AlphaFold 2): the four front constants, packed W1 row order; null on the bias-free call
            None if bias is None else bias[4],
        ],
    )
    b2.launch((g2, 1, 1), (256, 1, 1), [params], B2W_SMEM_BIAS if c1 else B2W_SMEM)
    grads = [torch.empty_like(w, dtype=torch.float32 if master else w.dtype) for w in (wl, wlg, wr, wrg, wg, wp)]
    f32 = dict(device=x.device, dtype=torch.float32)
    dgi, dbi = torch.empty(h, **f32), torch.empty(h, **f32)
    dgo, dbo = torch.empty(HIDDEN, **f32), torch.empty(HIDDEN, **f32)
    if not c1:
        fin.launch(((FINW_OUT + 255) // 256, 1, 1), (256, 1, 1), [p1, g1, p2, g2, *grads, dgi, dbi, dgo, dbo])
        return [dx, *grads, dgi, dbi, dgo, dbo]
    dbiasf = torch.empty(4 * HIDDEN, **f32)
    dbias_o, dbias_og = torch.empty(WIDTH, **f32), torch.empty(WIDTH, **f32)
    fin.launch(
        ((FINW_OUT_BIAS + 255) // 256, 1, 1),
        (256, 1, 1),
        [p1, g1, p2, g2, *grads, dgi, dbi, dgo, dbo, dbiasf, dbias_o, dbias_og],
    )
    from .h100_single import af2_unpack_front_bias

    return [dx, *grads, dgi, dbi, dgo, dbo, *af2_unpack_front_bias(dbiasf), dbias_og, dbias_o]


def _backward_fake(leaves, mask, ds, saved, dy, outgoing, master=False):
    """One gradient per differentiable leaf, same shape and dtype."""
    return [torch.empty_like(t, dtype=torch.float32 if master and 1 <= i <= 6 else t.dtype) for i, t in enumerate(leaves)]


@opaque(fake=_backward_fake, name="trimul_h100_affinereg_uni64_train_bwd")
def backward(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    master: bool = False,
) -> list[torch.Tensor]:
    """Return the eleven leaf gradients (dx, dW*, dLN affine) in ``leaves`` order."""
    # Autograd invokes this boundary after the caller's forward scope has ended.
    with T.preserved_d64_context(T.d64_training(leaves[0], outgoing=outgoing)), T.native_context(leaves[0].device):
        return _run_backward(leaves, mask, ds, saved, dy, outgoing, master)


class _Training(torch.autograd.Function):
    @staticmethod
    def forward(ctx, outgoing, *args):
        leaves = list(args[:11])
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        if T.cuda_training_fused_prepare_enabled():
            from ._h100_pack import fused_training_prepare

            packed, maskf, gate, output = fused_training_prepare(leaves, args[11])
            weights = [*leaves[1:5], gate, output]
            prepared = [leaves[0], *weights, *leaves[7:], packed]
            y, ab, tri, stats = forward(prepared, maskf, args[12], outgoing)
            saved = [ab, tri, stats, packed, maskf]
            ctx.outgoing = outgoing
            ctx.saved_count = len(saved)
            ctx.save_for_backward(*args, *saved, *weights)
            return y
        if T.cuda_training_aux_enabled():
            from ._h100_pack import cast_weights

            weights = cast_weights(leaves[1:7])
        else:
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]] if ctx.master else leaves[1:7]
        if ctx.master and not T.cuda_training_aux_enabled():
            torch._foreach_copy_(weights, leaves[1:7])
        leaves = [leaves[0], *weights, *leaves[7:]]
        mask, ds = args[11:]
        y, *saved = forward(leaves, mask, ds, outgoing)
        ctx.outgoing = outgoing
        ctx.saved_count = len(saved)
        ctx.save_for_backward(*args, *saved, *weights)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        leaves = [vals[0], *vals[-6:], *vals[7:11]]
        saved = list(vals[13 : 13 + ctx.saved_count])
        grads = backward(leaves, vals[11], vals[12], saved, dy, ctx.outgoing, ctx.master)
        grads = [g.to(t.dtype) for g, t in zip(grads, vals[:11], strict=True)]
        return (None, *grads, None, None)


def single_trimul(outgoing, *args):
    """(x [B, n, n, 64], wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo, mask, dropscale [B n, D]) -> y; mask: a token mask [B, n] / pair
    mask [B, n, n] or empty (the native preparation builds the FP32 pair mask [B n, n]). B > 1: samples b-major (see ``_front``)."""
    if not torch.is_grad_enabled():
        leaves = list(args[:11])
        if T.cuda_training_fused_prepare_enabled():
            from ._h100_pack import fused_training_prepare

            packed, maskf, gate, output = fused_training_prepare(leaves, args[11])
            prepared = [leaves[0], *leaves[1:5], gate, output, *leaves[7:], packed]
            return forward_nograd(prepared, maskf, args[12], outgoing)
        if T.cuda_training_aux_enabled():
            from ._h100_pack import cast_weights

            leaves = [leaves[0], *cast_weights(leaves[1:7]), *leaves[7:]]
        elif any(w.dtype != leaves[0].dtype for w in leaves[1:7]):
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]]
            torch._foreach_copy_(weights, leaves[1:7])
            leaves = [leaves[0], *weights, *leaves[7:]]
        return forward_nograd(leaves, *args[11:], outgoing)
    return _Training.apply(outgoing, *args)


# ------------------------------------------------------------------------------------------- AlphaFold 2 (the six bias parameters)
# AlphaFold 2's TEMPLATE PAIR STACK runs its triangle multiplication at d_pair = d_hidden = 64, one direction, so the biased members of
# THIS family -- the packaged K1 _c1, save_k3_c1, and B1 / B2 / finish _c1 -- are what serves it under grad.  Leaves: the eleven of
# ``single_trimul`` then (b_left, b_left_gate, b_right, b_right_gate, b_gate, b_out), and a packed W1 last when prepared.
def _af2_parts(leaves):
    """``(engine leaves [+ packed W1], the five kernel bias forms)`` from the 17 / 18 AlphaFold 2 leaves."""
    from .h100_single import af2_bias_forms

    core = list(leaves[:11]) + list(leaves[17:18])
    return core, af2_bias_forms(tuple(leaves[11:17]))


def _forward_af2_fake(leaves, mask, ds, outgoing, residual=True):
    return _forward_fake(list(leaves[:11]) + list(leaves[17:18]), mask, ds, outgoing)


@opaque(fake=_forward_af2_fake, name="trimul_h100_affinereg_uni64_af2_train_fwd")
def forward_af2(
    leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool, residual: bool = True
) -> list[torch.Tensor]:
    """``forward`` with AlphaFold 2's six bias parameters at leaves 11..16: the biased K1 and save-K3."""
    core, bias = _af2_parts(leaves)
    with T.preserved_d64_context(T.d64_training(leaves[0], outgoing=outgoing)), T.native_context(leaves[0].device):
        return _run_forward(core, mask, ds, outgoing, True, bias=bias, residual=residual)


def _forward_af2_nograd_fake(leaves, mask, ds, outgoing, residual=True):
    return torch.empty_like(leaves[0])


@opaque(fake=_forward_af2_nograd_fake, name="trimul_h100_affinereg_uni64_af2_dropout_nograd")
def forward_af2_nograd(
    leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool, residual: bool = True
) -> torch.Tensor:
    """Training-mode (dropout) biased forward without autograd: no saved activations."""
    core, bias = _af2_parts(leaves)
    with T.preserved_d64_context(T.d64_training(leaves[0], outgoing=outgoing)), T.native_context(leaves[0].device):
        return _run_forward(core, mask, ds, outgoing, False, bias=bias, residual=residual)


def _backward_af2_fake(leaves, mask, ds, saved, dy, outgoing, master=False, residual=True):
    """One gradient per differentiable leaf: the eleven, then the six bias gradients (always fp32 from the kernels)."""
    return [
        *[torch.empty_like(t, dtype=torch.float32 if master and 1 <= i <= 6 else t.dtype) for i, t in enumerate(leaves[:11])],
        *[torch.empty(t.shape, device=t.device, dtype=torch.float32) for t in leaves[11:17]],
    ]


@opaque(fake=_backward_af2_fake, name="trimul_h100_affinereg_uni64_af2_train_bwd")
def backward_af2(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    master: bool = False,
    residual: bool = True,
) -> list[torch.Tensor]:
    """Backward of ``forward_af2``: the eleven leaf gradients, then the four front bias gradients (B2's packed-row column sums,
    unpacked) and the two output ones (B1's).

    ``residual=False``: the forward returned the UPDATE, so ``dx`` is the update's own gradient -- B2's ``_c1u`` member drops the
    input-LN backward's identity term, which belongs to the caller's own add."""
    core, bias = _af2_parts(leaves)
    with T.preserved_d64_context(T.d64_training(leaves[0], outgoing=outgoing)), T.native_context(leaves[0].device):
        return _run_backward(core[:11], mask, ds, saved, dy, outgoing, master, bias=bias, residual=residual)


class _TrainingAF2(torch.autograd.Function):
    """``_Training`` with the six bias parameters as leaves of their own: 17 leaves, then the pair mask and the dropout scale.

    ``residual`` (the second argument, a bool, not a tensor): False returns the block's UPDATE, and the backward then gives the
    update's own ``dx`` -- the identity term belongs to the caller's own add."""

    @staticmethod
    def forward(ctx, outgoing, residual, *args):
        leaves = list(args[:17])
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        # the same preparation the bias-free call takes (``_Training.forward``), the six bias leaves carried through unchanged
        if T.cuda_training_fused_prepare_enabled():
            from ._h100_pack import fused_training_prepare

            packed, maskf, gate, output = fused_training_prepare(leaves[:11], args[17])
            weights = [*leaves[1:5], gate, output]
            prepared = [leaves[0], *weights, *leaves[7:17], packed]
            y, ab, tri, stats = forward_af2(prepared, maskf, args[18], outgoing, residual)
            saved = [ab, tri, stats, packed, maskf]   # the prepared forward returns no pack / mask: they came from the caller
            ctx.outgoing = outgoing
            ctx.residual = residual
            ctx.saved_count = len(saved)
            ctx.save_for_backward(*args, *saved, *weights)
            return y
        if T.cuda_training_aux_enabled():
            from ._h100_pack import cast_weights

            weights = cast_weights(leaves[1:7])
        else:
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]] if ctx.master else list(leaves[1:7])
            if ctx.master:
                torch._foreach_copy_(weights, leaves[1:7])
        prepared = [leaves[0], *weights, *leaves[7:17]]
        y, *saved = forward_af2(prepared, args[17], args[18], outgoing, residual)
        ctx.outgoing = outgoing
        ctx.residual = residual
        ctx.saved_count = len(saved)
        ctx.save_for_backward(*args, *saved, *weights)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        v = ctx.saved_tensors
        leaves = [v[0], *v[-6:], *v[7:17]]
        saved = list(v[19 : 19 + ctx.saved_count])
        grads = backward_af2(leaves, v[17], v[18], saved, dy, ctx.outgoing, ctx.master, ctx.residual)
        grads = [g.to(t.dtype) for g, t in zip(grads, v[:17], strict=True)]
        return (None, None, *grads, None, None)


def single_trimul_af2(outgoing, *args, residual=True):
    """``single_trimul`` for ``TriangleMultiplicationAF2`` at d_pair = d_hidden = 64: ``(pair, W_l, W_lg, W_r, W_rg, W_g, W_o,
    gamma_in, beta_in, gamma_out, beta_out, b_l, b_lg, b_r, b_rg, b_g, b_o, pair_mask, dropout_scale)``.

    ``residual=False`` returns the block's UPDATE: ``save_k3_c1u`` writes it with no residual read and no residual add, and B2's
    ``_c1u`` member gives the matching ``dx``."""
    if not torch.is_grad_enabled():
        leaves = list(args[:17])
        if T.cuda_training_fused_prepare_enabled():
            from ._h100_pack import fused_training_prepare

            packed, maskf, gate, output = fused_training_prepare(leaves[:11], args[17])
            prepared = [leaves[0], *leaves[1:5], gate, output, *leaves[7:17], packed]
            return forward_af2_nograd(prepared, maskf, args[18], outgoing, residual)
        if T.cuda_training_aux_enabled():
            from ._h100_pack import cast_weights

            leaves = [leaves[0], *cast_weights(leaves[1:7]), *leaves[7:]]
        elif any(w.dtype != leaves[0].dtype for w in leaves[1:7]):
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]]
            torch._foreach_copy_(weights, leaves[1:7])
            leaves = [leaves[0], *weights, *leaves[7:]]
        return forward_af2_nograd(leaves, *args[17:], outgoing, residual)
    return _TrainingAF2.apply(outgoing, residual, *args)
