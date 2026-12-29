"""Packaged H100 TriMul runtime and selected CUDA sources."""

import functools
import json
from dataclasses import dataclass, field
from types import SimpleNamespace

#: The module classes whose backends launch the family's kernels (requirements_kernel.csv ``modules``); a Transition row of the
#: family (``trimul_input_ln_residual_bwd`` serves Transition too) names no TriMul build.
_TRIMUL_CLASSES = ("TriangleMultiplication", "BidirectionalTriangleMultiplication", "PairformerBlock")

#: ``(width, contraction channels)`` the row-padded K1 / K3 (any L, inference) is built for: ``rowpad_serves`` -- D64 / D128 with the
#: channels of one direction or of both, D256 / D384 one direction.
_ROWPAD = {64: (64, 128), 128: (128, 256), 256: (256,), 384: (384,)}


def _call(fn, *args, **kwargs):
    """A planned call of ``fn``; device-cached loaders (``_h100_runtime.device_cache``) are called undecorated, since the
    cache key asks torch for the current CUDA device."""
    return functools.partial(getattr(fn, "__wrapped__", fn), *args, **kwargs)


def _bucket(n):
    """The 384 / 768 length bucket the selection tables key (``str(n) if str(n) in table else "384" if n <= 384 else "768"``)."""
    return 384 if n <= 384 else 768


@dataclass
class _Mode:
    """What a cell must serve in one mode: the lengths and the master-weight switches (``dtype == master``: MASTER_FP32=1; a
    ``bfloat16`` row: 0; ``float32`` rows build nothing -- no TriMul build exists for them)."""

    lengths: set = field(default_factory=set)
    masters: set = field(default_factory=set)


@dataclass
class _Cell:
    """One TriMul shape: pair width ``d`` and contraction channels ``ch`` of one direction (``bidir``: both directions, ``2 x
    d_hidden``; single direction: ``d_hidden``; d_hidden defaults to d_pair), with what the requirements ask of it per mode."""

    bidir: bool
    d: int
    ch: int
    modes: dict = field(default_factory=dict)
    kernels: set = field(default_factory=set)


def _cells(rows):
    """The (width, channels) cells of the TriMul classes in ``rows`` (``_prebuild.family_rows``), with per-mode lengths / master
    switches and the names of the family's kernels that need them."""
    from foldjet_engine.kernels._prebuild import _kv

    cells = {}
    for r in rows:
        if r["module"] not in _TRIMUL_CLASSES:
            continue
        dims = _kv(r["dims"])
        d = int(dims["d_pair"])
        bidir = r["module"] == "BidirectionalTriangleMultiplication"
        hidden = int(dims.get("d_hidden_tri_multi") or dims.get("d_hidden") or d)
        cell = cells.setdefault((bidir, d, 2 * hidden if bidir else hidden), _Cell(bidir, d, 2 * hidden if bidir else hidden))
        cell.kernels |= r["kernels"]
        if r["dtype"] == "float32":
            continue
        mode = cell.modes.setdefault(r["mode"], _Mode())
        mode.lengths |= set(r["lengths"])
        mode.masters.add(r["dtype"] == "master")
    return [c for c in cells.values() if c.modes]


def prebuild(target, rows):
    """Every native build of the TriMul family on ``target`` (kernels/_prebuild.py): calls of the family's own loaders over the
    variants its launchers can ask for. From ``rows`` (the requirements): the (width, channels) cells and whether each is served
    by one direction or both, its modes (eval: the inference builds; train: the training builds), its lengths (the
    length-specialized builds) and its parameter dtype (``master`` / ``bfloat16``: the ``MASTER_FP32`` switch). Family knowledge:
    the selection / config JSONs under ``h100_sources/``, the K1 / K3 tile table, the hard-wired per-width tiles, and the
    build-time switches no requirement names (token vs pair mask, weight layout, batched samples, preserved-native partial sums)."""
    cells = _cells(rows)
    if not cells:
        return
    if target.arch == "sm100":
        from foldjet_engine.kernels import _graph_rng_sm100

        from . import b200_fp8, b200_infer, b200_train

        yield b200_infer._ext
        yield b200_infer._tf_ext  # D64 L128 one-launch inference update
        yield b200_train._k1wt  # training front from the fp32 masters
        yield b200_train._tft_ext  # D64 L128 one-launch training forward
        yield b200_fp8._ext8  # opt-in e4m3-plane chain (docs/b200/fp8.md): k1w8 front + ctr8 contraction
        yield _graph_rng_sm100.ext  # the graph RNG writer the training draw registers with (shared with TriangleAttention)
        return
    if target.arch in ("sm120", "sm86"):  # the sm_80 wide sources built for sm_120a (5090) / sm_86 (A5000, A6000)
        yield from _sm120(cells)
        return
    if target.arch == "sm80":
        yield from _sm80(cells)
        return
    if target.arch != "sm90":
        return
    yield from _h100(cells)
    yield from _rfd4_h100()


def _rfd4_h100():
    """The masked-row-skipping inference builds of RFD4's engine TriMul (``modules/rfd4.py``: ``pair_dim`` 384, ``tri_hidden`` 256,
    ``skip_masked_rows``; no requirements row names the model, so the list is fixed): the skip plan, the unified-ring K1 with the skip
    patch and the software-pipelined K3 with ``K3OV_SKIP``, each the call ``h100_b200style._run_forward`` makes for that shape."""
    from . import h100_b200style_k1_uring as U, h100_b200style_mskip as M, h100_b200style_static as S

    d, h = 384, 256
    mc, uring, cfg, off = U.CONFIG[(d, h)]
    yield _call(M._unit)
    yield _call(U._kernel, d, h, cfg, mc, uring, ("-DTMN_K1_FOLD64=1", f"-DTMN_K1_START_OFFSET={off}", "-DTMN_K1_SKIP=1"), 1, 2)
    yield _call(S.pipelined_kernel, d, h, S.PIPELINED[(d, h)], False, ("-DK3OV_SKIP=1", "-DK3OV_FOLD=1"))
    # the tail-packed row-padded inference form (RFD4: h100_b200style.TAIL, default on; FJE_TRIMUL_TAILPACK[_K1]=0 opts out): K1 and K3, plain and wave-balanced
    from . import h100_b200style as BS, h100_b200style_direct

    k1cfg = BS._config(d, n=272, direct=True, h=h)
    for tail in (True, False):   # (the plain row-padded K1 / K3 of the same shape: every length without a packable tail, and the opt-out)
        for bal in (False, True):
            yield _call(h100_b200style_direct._kernel, d, h, k1cfg, bal=bal, tail=tail)
            if tail or not bal:   # (the balanced row-padded K3 exists for the tail-packed schedule only)
                yield _call(S.output_kernel, d, h, BS._inference_output_config(d), True, BS.K3_XBUF.get(d, 1), BS.K3_EXTRA.get(d, ()), bal=bal, tail=tail)


def _h100(cells):
    from . import (
        _h100_infer_kernel as K,
        _h100_pack as P,
        _h100_runtime as T,
        h100_b1,
        h100_b7,
        h100_b200style as BS,
        h100_b200style_aux,
        h100_b200style_d384_tmasave,
        h100_b200style_direct,
        h100_b200style_fp8,
        h100_b200style_reorder,
        h100_b200style_scalar_tmasave,
        h100_b200style_self,
        h100_b200style_ss,
        h100_b200style_ss_regtune,
        h100_b200style_ss_saved,
        h100_b200style_ss_t64,
        h100_b200style_static,
        h100_b200style_tmasave,
        h100_b200style_unpad,
        h100_b200style_unpad_mlp,
        h100_b200style_unpad_dxnln,
        h100_d64_b200gate,
        h100_inference,
        h100_native,
        h100_output,
        h100_single_b7,
        h100_single_forward,
        h100_single_output,
        h100_uni_d64_b200gate,
        h100_uni_wide_inference as UWI,
        h100_uni_wide_training as UWT,
        h100_wide_inference as WI,
        h100_wide_training as WT,
    )

    def served(mode, bidir=None, d=None):
        """``(cell, its _Mode)`` of the cells that serve ``mode`` (of the given direction count / width)."""
        return [(c, c.modes[mode]) for c in cells if mode in c.modes and bidir in (None, c.bidir) and d in (None, c.d)]

    infer, train = served("eval"), served("train")

    # glue shared by every path
    yield _call(P._owned_blas_ext)
    yield _call(P._aux_unit)
    yield _call(h100_b200style_aux._unit)

    # packaged K1 / K3 units: one per (c_z, channels) of a cell the tile table has (the training fronts of D64 hidden 128 / D128
    # bidirectional also use them), + the D384 native-residual build of the inference
    pairs = {(c.d, c.ch) for c in cells}
    for cz, ch in sorted(pairs):
        if ("sm_90a", cz, ch, "b") in K.TILE_TABLE:
            yield _call(h100_inference._Kernels.unit, SimpleNamespace(_units={}, native_residual=False), cz, ch)
    if any(c.d == 384 and c.ch == 384 for c, _ in infer):
        yield _call(h100_inference._Kernels.unit, SimpleNamespace(_units={}, native_residual=True), 384, 384)

    # D128 bidirectional training (h100_training): output K3 with / without saves, B1 per length, B7 per length and mode
    for _, m in served("train", bidir=True, d=128):
        yield _call(h100_output.kernel, "k3", 3, 2, False, -1)
        yield _call(h100_output.kernel, "k3", 0, 0, False, -1)
        b1 = T.read_config("b1/configs.json")
        for n in sorted(m.lengths):
            cfg = b1[str(n) if str(n) in b1 else "384" if n <= 384 else "768"]
            for master in sorted(m.masters):
                for batched in (False, True):
                    defines = dict(cfg.get("defines") or {}, MASTER_FP32=int(master), **({"B1_BATCHED": 1} if batched else {}))
                    yield _call(h100_b1.build, cfg["count"], n, cfg["part"], tuple(sorted(defines.items())))
            for mode in range(512):  # Plan's mode 52 with the token-mask (128), row-major (64), master (256) bits
                if mode & ~(128 | 64 | 256) == 52 and bool(mode & 256) in m.masters:
                    yield _call(h100_b7.kernel_plan, n, 10, mode)

    # D128 single direction training: the forward (h100_single_forward: one weight-preparation launch, K1 in its two tiles, K3), then B1 / B7
    # of each selected length bucket (h100_single)
    for _, m in served("train", bidir=False, d=128):
        yield _call(h100_single_forward._prep_kernel)
        yield _call(h100_single_forward.front_kernel, h100_single_forward.K1_TILE)
        yield _call(h100_single_forward.front_kernel, h100_single_forward.K1_TILE_ONE_WAVE)
        yield _call(h100_single_forward.output_kernel)
        sel = json.loads((T.SOURCES / "single_output/selection.json").read_text())
        for n in sorted(m.lengths):
            cfg = sel[str(n) if str(n) in sel else str(_bucket(n))]
            yield _call(h100_native.kernel, "k1", 128, tuple(cfg["k1"]), True, True, 128)
            # AlphaFold 2 (TriangleMultiplicationAF2): the biased K1 is its own cubin (the template argument is in the generated
            # source). The biased save-K3, B1 / reduce and B7 are extra kernels of the cubins above, so those builds already carry
            # them, and the biased packaged K1 / K3 are extra instantiations of the (128, 128) inference unit.
            yield _call(h100_native.kernel, "k1", 128, tuple(cfg["k1"]), True, True, 128, True)
            yield _call(h100_single_output.k3_build, tuple(cfg["k3"]))
            for master in sorted(m.masters):
                b7 = cfg["b7"]  # planned through the per-process cached build, undecorated like every device-cached loader
                yield _call(h100_single_b7._build, master, False, 2, 0, b7["rings"], b7["consumers"], b7.get("mode", 52), b7["clusters"])
                # the copy-free row-padded plane (unpadded pair: ``h100_single_b7`` / ``h100_single_output`` ``unpad`` members): new artifacts, the plain ones stay
                yield _call(
                    h100_single_b7._build, master, False, 2, 0, b7["rings"], b7["consumers"], b7.get("mode", 52), b7["clusters"], False, 0, False, False, True
                )
        for master in sorted(m.masters):
            yield _call(h100_single_output.build, False, master)
            yield _call(h100_single_output.build, False, master, (), True)
        # the frozen-weights backward (no parameter requires grad: design runs): B1 and B7 without the weight-side results, one cubin each
        yield _call(h100_single_output.build_nowg)
        yield _call(h100_single_output.build_nowg, True)
        for n in sorted(m.lengths):
            b7 = sel[str(n) if str(n) in sel else str(_bucket(n))]["b7"]
            yield _call(
                h100_single_b7._build, False, False, 2, 0, b7["rings"], b7["consumers"], b7.get("mode", 52), b7["clusters"], False, 0, False, True
            )
            yield _call(
                h100_single_b7._build, False, False, 2, 0, b7["rings"], b7["consumers"], b7.get("mode", 52), b7["clusters"], False, 0, False, True, True
            )

    # D64 training: d_hidden 64 bidirectional (channels 128), single direction d_hidden 64 (channels 64), and single direction d_hidden
    # 128 (Protenix template module, channels 128: ``_hidden_twice``, served by the bidirectional D64 kernels)
    for c, m in train:
        if c.d != 64 or c.ch not in (64, 128):
            continue
        bidirectional_kernels = c.bidir or c.ch == 128
        mod = h100_d64_b200gate if bidirectional_kernels else h100_uni_d64_b200gate
        yield _call(mod._k3, mod.K3_TILE)
        for master in sorted(m.masters):
            for gatepipe in (False, True):  # gatepipe = L >= 256 (bidirectional); not (outgoing and L == 256) (single direction)
                if bidirectional_kernels:
                    yield _call(h100_d64_b200gate._bwd_wg, False, master, gatepipe)
                else:
                    yield _call(h100_uni_d64_b200gate._bwd_wg, master, False, gatepipe)

    # B200-style port (D256 / D384 / D512, one direction or both): the forward front serves both modes, the saving front / backward
    # the training, the inference outputs / the saving outputs follow their modes
    for c in cells:
        d, h = c.d, c.ch
        if d not in BS.WIDTHS:
            continue
        ev, tr = "eval" in c.modes, "train" in c.modes
        if d in (256, 384):
            yield _call(BS._front_kernel, d, h, False, BS._config(d))
            if tr:
                yield _call(BS._front_kernel, d, h, True, BS._config(d, True))
            yield _call(h100_b200style_direct._kernel, d, h, BS._config(d, direct=True))
        else:
            if ev:
                yield _call(h100_b200style_ss_regtune._kernel, d, h, False, h100_b200style_ss_regtune._config(d, False))
                if h == d:  # the plane-halved inference of a long L (h100_b200style._run_forward: front + contraction per half of the channels)
                    yield _call(h100_b200style_ss_regtune._kernel, d, h // 2, False, h100_b200style_ss_regtune._config(d, False))
                # the wave-balanced forward fronts (h100_b200style_balance.patch_ss): new artifacts, the plain ones above stay
                yield _call(h100_b200style_ss_regtune._kernel, d, h, False, h100_b200style_ss_regtune._config(d, False), False, True)
                if h == d:
                    yield _call(h100_b200style_ss_regtune._kernel, d, h // 2, False, h100_b200style_ss_regtune._config(d, False), False, True)
            if tr:
                for backward in (False, True):
                    yield _call(h100_b200style_ss_saved._kernel, d, h, backward, h100_b200style_ss_saved._config(d, backward))
                    yield _call(h100_b200style_ss_t64._kernel, d, h, backward, h100_b200style_ss_t64._config(d, backward))
                yield _call(h100_b200style_ss._kernel, d, h, True, h100_b200style_ss._config(d, True))
        cfg = BS._output_config(d)
        if ev:
            yield _call(h100_b200style_static.output_kernel, d, h, BS._inference_output_config(d))
            yield _call(BS._output_kernel_standard, d, h, cfg)
            if d == 512:
                yield _call(h100_b200style_reorder.output_kernel, d, h, cfg)
        if tr:
            save = {512: h100_b200style_tmasave, 384: h100_b200style_d384_tmasave, 256: h100_b200style_scalar_tmasave}[d]
            yield _call(save.output_kernel, d, h, cfg)
            if d == 256 and h == d:   # the unpadded row-padded training form (trimul_h100.ROWPAD_UNPADDED): K3 save on 3-D maps, gate / LN_in rows
                yield _call(h100_b200style_unpad.k3_save_kernel, d, h, cfg)
                yield _call(h100_b200style_unpad._unit)
                yield _call(h100_b200style_unpad._unit_skip)
                yield _call(h100_b200style_unpad_mlp._unit, h100_b200style_unpad_mlp.CONFIG)   # FJ_TM_MEMBWD
                yield _call(h100_b200style_unpad_dxnln._kernel, h100_b200style_unpad_dxnln.NSTAGE, h100_b200style_unpad_dxnln.PF, h100_b200style_unpad_dxnln.EPI)   # FJ_TM_DXNLN
                for bal in (False, True):   # the key-clipped dplane-pipelined backward K1, plain and wave-balanced (FJ_TM_K1WB_BAL)
                    yield _call(BS._front_kernel, d, h, True, BS._config(d, True), False, False, bal, True)
                yield _call(BS._front_kernel, d, h, True, BS._config(d, True), False, False, True, True, True)   # + packed remainder tiles (FJ_TM_K1WB_REM)

    # inference planes past BS.SPLIT_PLANES_BYTES (OpenDDE's refiner, D384 at 2976 / 3968 structural tokens): K1 at half the hidden width
    for c, m in infer:
        if c.d in (256, 384) and not c.bidir and any(BS._split_planes(c.ch, n, -(-n // 16) * 16, 1, False) for n in m.lengths):
            yield _call(h100_b200style_direct._kernel, c.d, c.ch // 2, BS._config(c.d, direct=True))

    # row-padded K1 / K3 (inference, any L): per length of the cell
    for c, m in infer:
        if c.ch in _ROWPAD.get(c.d, ()):
            for n in sorted(m.lengths):
                yield _call(h100_b200style_direct._kernel, c.d, c.ch, BS._config(c.d, n=n, direct=True))
            yield _call(
                h100_b200style_static.output_kernel,
                c.d,
                c.ch,
                BS._inference_output_config(c.d),
                True,
                BS.K3_XBUF.get(c.d, 1),
                BS.K3_EXTRA.get(c.d, ()),
            )
            if c.d == c.ch == 128 and not c.bidir:  # the self-paced K1 / K3 of the one-direction form (h100_b200style.SELF_K1, SELF_K3)
                yield _call(h100_b200style_self.k1_kernel)
                if any(n in BS.INCOMING_TRANSPOSED_SELF.get(c.d, ()) for n in range(64, max(m.lengths, default=0) + 1, 64)):
                    yield _call(h100_b200style_self.k1_kernel, ("-DK1S_TRANSPOSED=1",))
                yield _call(h100_b200style_self.k3_kernel, h100_b200style_self.K3_NWG, h100_b200style_self.K3_NTRI)

    # inference-only widths (BS.INFER_WIDTHS, Mol-1 pair = hidden 448 / 320, one direction): the direct K1, its hidden halves where a length's
    # planes pass SPLIT_PLANES_BYTES, the static token-flat K3 (L % 128 == 0, and B > 1 padded to 128) and the any-L row-padded K3
    for c, m in infer:
        if c.d not in BS.INFER_WIDTHS or c.bidir or c.ch != c.d:
            continue
        d = c.d
        yield _call(h100_b200style_direct._kernel, d, d, BS._config(d, direct=True))
        if any(BS._split_planes(d, n, -(-n // 16) * 16, 1, False) for n in m.lengths):
            yield _call(h100_b200style_direct._kernel, d, d // 2, BS._config(d, direct=True, h=d // 2))
        yield _call(h100_b200style_static.output_kernel, d, d, BS._inference_output_config(d))
        if any(n % 128 for n in m.lengths):  # (the port's token-flat tiles: L % 128 == 0)
            yield _call(h100_b200style_static.output_kernel, d, d, BS._inference_output_config(d), True, BS.K3_XBUF.get(d, 1), BS.K3_EXTRA.get(d, ()))
    # wave-balanced K1 / K3 (h100_b200style_balance): the balanced build of every direct K1 (inference and the training forward) and of the
    # static token-flat K3 at the widths whose tiles are 128-token and whose K3 has more than one column block (D320 / D384 / D448; hidden =
    # pair, or both directions = 2 pair); a call whose last wave is nearly full runs the plain kernel of the same cell
    for c, m in infer + train:
        if c.d not in (320, 384, *BS.INFER_WIDTHS) or c.ch not in (c.d, 2 * c.d):
            continue
        yield _call(h100_b200style_direct._kernel, c.d, c.ch, BS._config(c.d, direct=True, h=c.ch), bal=True)
        if "eval" in c.modes:
            yield _call(h100_b200style_static.output_kernel, c.d, c.ch, BS._inference_output_config(c.d), bal=True)
            if c.ch == c.d and any(BS._split_planes(c.d, n, -(-n // 16) * 16, 1, False) for n in m.lengths):
                yield _call(h100_b200style_direct._kernel, c.d, c.d // 2, BS._config(c.d, direct=True, h=c.d // 2), bal=True)
    # one direction at the odd 64-multiples (row-padded form, D128): the wave-balanced direct K1 (it ran as a JIT build) and its transposed-read
    # builds (incoming at L832: planes in the outgoing NT form, LN statistics stored at the swapped token); D256 L192: the balanced ring K1
    for c, m in infer:
        if c.d == 128 and c.ch == 128 and not c.bidir and any(n % 128 == 64 for n in m.lengths):
            for kw in ({"bal": True}, {"st": True}, {"st": True, "bal": True}):
                yield _call(h100_b200style_direct._kernel, 128, 128, BS._config(128, direct=True, h=128), **kw)
        if c.d == 256 and c.ch == 256 and not c.bidir and any(n in BS.ODD64_BAL_N[256] for n in m.lengths):
            yield _call(h100_b200style_direct._kernel, 256, 256, BS._config(256, direct=True), bal=True)
        if c.d == 256 and c.ch in (256, 512) and any(n in BS.DYN_K1_N[256] for n in m.lengths):   # the ring K1 with dynamic tiles (patch_ring_dyn)
            yield _call(h100_b200style_direct._kernel, 256, c.ch, BS._config(256, direct=True, h=c.ch), dyn=True)

    # wave-balanced training kernels (h100_b200style_balance): the TMA-saving K3 of the training forward (D320 / D384 / D448: k3d384_tmasave.cu,
    # D512: k3tmasave.cu; the column blocks of a tail tile cut over CTAs), the backward front k1wb (D320 / D448) and the D512 fronts of the training
    # forward and backward (k1sssave.cu); a call whose last wave is nearly full runs the plain kernel of the same cell
    for c, m in train:
        if c.d not in BS.BALANCE_SAVE_WIDTHS or c.ch not in (c.d, 2 * c.d):
            continue
        if c.d == 512:
            yield _call(h100_b200style_tmasave.output_kernel, c.d, c.ch, BS._output_config(c.d), True)
            for backward in (False, True):
                yield _call(h100_b200style_ss_saved._kernel, c.d, c.ch, backward, h100_b200style_ss_saved._config(c.d, backward), True)
        else:
            yield _call(h100_b200style_d384_tmasave.output_kernel, c.d, c.ch, BS._output_config(c.d), True)
        if c.d in BS.BAL_BWD_WIDTHS and not c.bidir and c.ch == c.d:
            yield _call(BS._front_kernel, c.d, c.d, True, BS._config(c.d, True), False, False, True)
    # the same balanced builds for every other direct K1 / static K3 the port runs at inference (D64 / D128 row-padded, D256 / D384 / D512 K3 at
    # the lengths the rows list AND at every other multiple of 64 up to the longest row: whether a call balances depends on its tile count, which
    # the bucketed lengths of a pipeline all take): the call's own decision (``front`` / ``_run_forward``) replayed for each length
    from . import h100_b200style_balance as _BAL

    sms = 132  # the H100 the plan is for (_nvcc / _prebuild.TARGETS["sm90"].sms)
    for c, m in infer:
        if not m.lengths:
            continue
        top = max(m.lengths)
        for n in range(64, top + 1, 64):
            np_ = -(-n // 16) * 16
            # (the D320 / D448 split-plane balanced builds do not fit their weight blocks: a call never selects them)
            if not c.bidir and c.d in (64, 128, 256, 320, 384, 448):
                try:
                    cfg = BS._config(c.d, n=n, direct=True, h=c.ch)
                except KeyError:
                    cfg = None
                if cfg is not None and not (len(cfg) > 5 and cfg[5] == 6):  # schedule 6 (the ring) does not balance
                    hh = c.ch // 2 if BS._split_planes(c.ch, n, np_, 1, False) else c.ch
                    a, b, mb = cfg[0], cfg[1], cfg[4]
                    tiles = (-(-n // a)) * (-(-np_ // b))
                    if not (hh != c.ch and c.d in (320, 448)) and h100_b200style_direct.BALANCE and _BAL.plan(tiles, mb * sms, 2 * hh // h100_b200style_direct._block(cfg))[0]:
                        yield _call(h100_b200style_direct._kernel, c.d, hh, cfg, bal=True)
            if BS.BALANCE_K3 and c.d in (256, 320, 384, 448, 512) and (c.d, c.ch) not in h100_b200style_static.PIPELINED:
                icfg = BS._inference_output_config(c.d)
                if (n * n) % 128 == 0 and _BAL.plan(n * n // 128, sms, -(-c.d // icfg[0]))[0]:
                    yield _call(h100_b200style_static.output_kernel, c.d, c.ch, icfg, bal=True)
    # ... and their training: the forward's direct K1 (as inference), the TMA-saving K3 (k3d384_tmasave.cu, last column block narrower), the backward K1
    # (k1wb) and the odd-width gate / LN_in / apply unit
    for c, m in train:
        if c.d not in BS.INFER_WIDTHS or c.bidir or c.ch != c.d:
            continue
        d = c.d
        yield _call(h100_b200style_direct._kernel, d, d, BS._config(d, direct=True))
        yield _call(h100_b200style_d384_tmasave.output_kernel, d, d, BS._output_config(d))
        yield _call(BS._front_kernel, d, d, True, BS._config(d, True))
        yield _call(h100_b200style_aux._unit, h100_b200style_aux.ODD_WIDTHS)

    # the opt-in FP8-plane route (docs/fp8.md, h100_b200style_fp8; hidden = pair at a width of ``WIDTHS``, one direction or both, bf16): per
    # width the FP8-plane K1 of one direction (TMN_K1_F8; the ``F8_CFG`` tile: D128, D64 / D384 n64 blocks; else the direct K1's tile of the
    # length), the bf16 K1 of the calibration pre-pass (``dynamic_scales``: the direct K1 of the length, one direction) and the K3 with the
    # folded channel scale (K3_CSCALE; the any-L row form, at D256 / D384 also the token-flat form: L % 128 == 0), bidirectional one K3 over
    # the
    # 2 d channels (per-channel scale form). The cuBLASLt e4m3 contraction is a library call (nothing to build).
    fp8_k1 = h100_b200style_direct
    fp8 = [
        (c, m)
        for c, m in infer
        if c.d in h100_b200style_fp8.WIDTHS and c.ch == (2 if c.bidir else 1) * c.d and not (c.d == 512 and c.bidir)
    ]
    for d in sorted({c.d for c, _ in fp8}):
        lengths = sorted({n for c, m in fp8 if c.d == d for n in m.lengths})
        direct = list(dict.fromkeys(BS._config(d, n=n, direct=True) for n in lengths))
        if d == 512:  # the packed shared-resident front with the e4m3 plane store (k1ssregtune.cu F8PLANES)
            yield _call(h100_b200style_ss_regtune._kernel, d, d, False, h100_b200style_ss_regtune._config(d, False), True)
        else:
            for cfg in [fp8_k1.F8_CFG[d]] if d in fp8_k1.F8_CFG else direct:
                yield _call(fp8_k1._kernel, d, d, cfg, f8=True)
        for cfg in direct:
            yield _call(fp8_k1._kernel, d, d, cfg)
        for bidir in sorted({c.bidir for c, _ in fp8 if c.d == d}):
            for flat in (False, True) if d in (256, 384) else (True,) if d == 512 else (False,):
                yield _call(
                    h100_b200style_static.output_kernel,
                    d,
                    2 * d if bidir else d,
                    BS._inference_output_config(d),
                    not flat,
                    BS.K3_XBUF.get(d, 1),
                    h100_b200style_fp8.k3_flags(d, flat, bidir),
                )

    # wide inference: bidirectional (wide_forward/selection.json, with / without a mask) and single direction D512
    wide = json.loads((T.SOURCES / "wide_forward/selection.json").read_text())
    for key, s in wide.items():
        D, bucket = map(int, key.split("-"))
        if any(c.bidir and c.d == D and any(_bucket(n) == bucket for n in m.lengths) for c, m in infer):
            gfold = s.get("gfold", False)
            for has_mask in (True, False):
                yield _call(WI._compile, "k1", D, tuple(s["k1"]), s["normalize"], gfold and s["normalize"], has_mask)
            yield _call(WI._compile, "k3", D, (*s["k3s"], gfold))
    uni = json.loads((T.SOURCES / "uni_wide/selection.json").read_text())
    for key, s in uni.items():
        D, bucket = map(int, key.split("-"))
        if any(not c.bidir and c.d == D and any(_bucket(n) == bucket for n in m.lengths) for c, m in infer):
            yield _call(UWI._compile, "k1", D, D, tuple(s["k1"]), s["normalize"])
            yield _call(UWI._compile, "k3", D, D, tuple(s["k3"]))

    # wide training: bidirectional (h100_wide_training) and single direction / native buckets (h100_uni_wide_training)
    units = []
    for c, m in train:
        for n in sorted(m.lengths):
            if c.bidir and WT.supports(c.d, n):
                units += WT.prebuild_units(c.d, n, sorted(m.masters))
            units += UWT.prebuild_units(c.d, n, c.bidir)
    for source, include, defines, pool in dict.fromkeys(units):
        yield _call(WT._unit, source, include, defines, pool)


def _sm80(cells):
    """The A100 builds (``kernels/integrations/trimul_sm80``; bf16 activations only, ``_cells`` already drops float32 rows): the fused D128 set
    (``sm80``: D128 with 128 hidden channels per direction), the wide set (``sm80_wide``: every other width, and D512 inference) and the D512
    training rows (``sm80_wide512``)."""
    from . import sm80, sm80_wide, sm80_wide512

    calls = {}
    for c in cells:
        if c.d == 128 and c.ch == (256 if c.bidir else 128):
            calls[sm80._ext] = None
            continue
        calls[sm80_wide._ext] = None
        if c.d == 512 and "train" in c.modes:
            calls[sm80_wide512._ext] = None
        if c.d in sm80_wide.ODD_WIDTHS and c.ch == c.d and not c.bidir:
            calls[sm80_wide._ext_odd] = None   # the row kernels at 320 / 448 (wide_stats_odd.cu: LN statistics, gate / LN_in / apply backward)
    if any("eval" in c.modes for c in cells):  # the bounded contraction of the inference paths (_bounded.CELLS)
        from . import _bounded

        calls[_bounded._ext_sm80] = None
    yield from calls


def _sm120(cells):
    """The RTX 5090 builds: the sm_80 wide sources built for sm_120a (``sm80_wide``: every width, D128 included -- the fused D128 set is
    A100-only, its tiles need 164 KB of shared memory -- and ``sm80_wide512`` for the D512 training rows)."""
    from . import contract_sm80, sm80_wide, sm80_wide512

    calls = {sm80_wide._ext120: None, contract_sm80._ext120: None}  # + the own plane GEMM (the contraction, forward and backward)
    for c in cells:
        if c.d == 512 and "train" in c.modes:
            calls[sm80_wide512._ext120] = None
    yield from calls
