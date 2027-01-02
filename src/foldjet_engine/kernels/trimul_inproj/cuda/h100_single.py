"""Single-direction H100 autograd: K1 / K3 of ``h100_single_forward`` (the plain block) or native K1 / K3, fused B1 and streamed B7.

Save x_n, left/right, tri and packed weights. Projections/gates and output LN
are recomputed on chip by backward. All activations belong to one forward.
"""
from foldjet_engine import _switches as _sw

import json
import os
from functools import lru_cache

import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_bmm as _H100_BMM
from foldjet_engine.kernels.trimul_inproj.cuda import h100_single_forward as FWD
from foldjet_engine.kernels.trimul_inproj.cuda._h100_bmm_lt_uni import LT_UNI
from torch.autograd.function import once_differentiable
from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda.h100_native import Front
from foldjet_engine.kernels.trimul_inproj.cuda.h100_single_output import (
    Output,
    Plan as Back,
)
from foldjet_engine.kernels.trimul_inproj.cuda.h100_single_b7 import Plan as FrontBack


#: False (``FJE_TRIMUL_FROZEN_BWD=0``, or set before a graph is captured: the A/B switch): a call in which no parameter requires grad runs the full
#: backward (weight, LayerNorm-affine and bias gradients made and dropped) like any other
FROZEN_BWD = _sw.ENV.get("FJE_TRIMUL_FROZEN_BWD", "1") != "0"
#: AlphaFold 2 (the biased members): opt-in (``FJE_TRIMUL_FROZEN_AF2=1``), off by default -- the BindCraft2 captured step gains 1.017x from it
#: (below the 1.05x a change must give; docs/version_history/kernels.trimul_inproj.cuda.h100_single.md)
FROZEN_AF2 = _sw.ENV.get("FJE_TRIMUL_FROZEN_AF2", "0") == "1"
#: The flat tight-extent form (``trimul_h100.update_flat_d128``): a square pair of L % 16 == 0 rows (L not a multiple of 64) runs on its own L x L tokens --
#: B1 / B7 tile the token-flat plane in 64-token tiles that may straddle a pair row (L^2 / 64 tiles), K1 / K3 take the partial last key tile through their
#: tensor maps -- instead of the row-padded R x Lp plane. ``FJE_TRIMUL_FLAT_D128=0`` switches the route off (set before a graph is captured).
#: Opt-in FP8 (e4m3) TriMul contraction for forward + backward on H100 (FJE_TRIMUL_FP8=1; 0 = exact BF16 default).
TRIMUL_FP8 = os.environ.get("FJE_TRIMUL_FP8", "0") == "1"
_TRIMUL_FP8_CACHE: dict = {}


def _cache_fp8_planes(ab: torch.Tensor, entry) -> None:
    if len(_TRIMUL_FP8_CACHE) >= 32:
        _TRIMUL_FP8_CACHE.pop(next(iter(_TRIMUL_FP8_CACHE)))
    _TRIMUL_FP8_CACHE[(ab.data_ptr(), tuple(ab.shape))] = entry


def flat_d128_on() -> bool:
    return _sw.ENV.get("FJE_TRIMUL_FLAT_D128", "1") != "0"



@lru_cache(None)
def selection(n):
    cfg = json.loads((T.SOURCES / "single_output/selection.json").read_text())
    return cfg[str(n) if str(n) in cfg else "384" if n <= 384 else "768"]


def af2_bias_forms(bias):
    """The three forms AlphaFold 2's six bias parameters take in the kernels, from ``(b_left, b_left_gate, b_right, b_right_gate,
    b_gate, b_out)``:

    * K1 ``(gate, projection)``, ``[2 D]`` fp32 per plane channel -- ``[0, D)`` the left plane, ``[D, 2 D)`` the right, which is how
      both the packed and the in-place weight streams order the blocks;
    * K3 / B1 ``(gating linear, output projection)``, ``[D]`` fp32 per output channel;
    * B7 ``[4 D]`` fp32 in the PACKED W1 row order (``_h100_pack._pack_blocks``: a 64-row block is 32 gate rows then the 32
      projection rows of the same channels), because B7's sources read the packed matrix row-wise.

    Cached per parameter version, as the weight casts are: no concatenation or pack runs per call."""
    from foldjet_engine.kernels import _capture
    from ._h100_pack import _pack_blocks

    def build():
        b_l, b_lg, b_r, b_rg, b_g, b_o = (t.detach().to(torch.float32).contiguous() for t in bias)
        packed = torch.empty((4 * b_l.numel(), 1), device=b_l.device, dtype=torch.float32)
        _pack_blocks(packed, b_l.view(-1, 1), b_lg.view(-1, 1), b_r.view(-1, 1), b_rg.view(-1, 1))
        # torch.cat always owns its storage: never hand the cache an alias of a live parameter
        return [torch.cat((b_lg, b_rg)), torch.cat((b_l, b_r)), torch.cat((b_g,)), torch.cat((b_o,)), packed.view(-1)]

    return _capture.param_forms(("trimul_h100_single_af2_bias",), tuple(bias), build)


def af2_unpack_front_bias(dbiasf):
    """The four front bias gradients from B7's packed ``[4 D]`` reduction, the inverse of ``_pack_blocks``'s row order:
    ``(d b_left, d b_left_gate, d b_right, d b_right_gate)``."""
    d = dbiasf.numel() // 4
    v = dbiasf.view(2 * (d // 32), 2, 32)
    half = d // 32
    return (
        v[:half, 1].reshape(d),
        v[:half, 0].reshape(d),
        v[half:, 1].reshape(d),
        v[half:, 0].reshape(d),
    )


class Plan:
    def __init__(
        self,
        x,
        wl,
        wlg,
        wr,
        wrg,
        wg,
        wp,
        gi,
        bi,
        go,
        bo,
        mask,
        ds,
        dy,
        saved=None,
        prepared=None,
        outgoing=True,
        master=False,
        bias=None,
        residual=True,
        frozen=False,
        plane=None,
        nofill=False,
    ):
        """``plane`` (R, Lp), the COPY-FREE row-padded form (``trimul_h100.update_rowpadded_d128``): x, dy and every pair-shaped result (y, dx) are the UNPADDED
        [1, L, L, 128] tensors; K1 / save-K3 / B1 / B7 read and write them through maps over the real extents (padded tokens and rows zero-filled on
        load, dropped on store: ``_unpad`` kernel members) and the planes, xn, pair mask and token tiling are the row-padded [R, Lp] ones.
        ``frozen``: no parameter requires grad (a design run descends the input only): the backward runs the *_nowg members of B1 and B7
        (no weight, LayerNorm-affine or bias gradient is made) and gives dx alone.
        ``bias`` (AlphaFold 2): the six raw bias parameters ``(b_left, b_left_gate, b_right, b_right_gate, b_gate, b_out)``; the
        biased K1, save-K3, B1 and B7 members then run, and the backward also returns the six bias gradients."""
        self.x = x
        self.n = x.shape[2]
        self.outgoing = outgoing
        self.master = master
        self.residual = residual
        self.frozen = frozen
        self.dy = dy
        self.bias = None if bias is None else af2_bias_forms(bias)
        # prepared (forward): ``FWD.prepare``'s [packed W1, folded W_out, folded W_gate, fold vectors] -- the merged preparation, the
        # x_n-by-TMA K1 and the folded K3 of ``h100_single_forward``, which serve the plain block alone (no AlphaFold 2 bias, no
        # update-only output, no row-padded / tight-extent plane); every other form keeps the native Front / Output pair.
        n = self.n
        # Batched samples (x [B, n, n, 128], B > 1): tokens b-major, rows = B n of the slow token axis; the pair mask [B n, n], the
        # dropout scale [B n, 128] and the planes [c, B n, n] carry one block per sample, the contractions batch over c x B.
        # Row-padded plane (x [1, R, Lp, 128], R < Lp: `trimul_h100.update_rowpadded_d128`): R pair rows of Lp key tokens, planes [c, R, Lp], pair
        # mask [R, Lp], dropout scale [Lp, 128]; the contractions run on the real R x R block (`_h100_bmm_rect`), the key strip stays zero.
        self.plane = plane
        self.nofill = nofill
        if plane is not None:
            self.rows = rows = plane[0]
            self.n = n = plane[1]
            self.rect = True
            bad = x.shape != (1, x.shape[1], x.shape[1], 128) or x.shape[1] > rows or rows > n
        else:
            self.rect = x.shape[1] != n
            self.rows = rows = x.shape[0] * x.shape[1]
            bad = x.shape[1:] != (x.shape[1], n, 128) or (self.rect and (x.shape[0] != 1 or x.shape[1] > n or self.bias is not None))
        if bad or n % (16 if plane is None and flat_d128_on() else 64) or n < 128 or x.dtype != torch.bfloat16:
            raise ValueError("single H100 training requires BF16 D128 and a supported multiple of 64 (at least 128; 16 on the flat tight-extent form)")
        self.config = selection(n)
        self.weights = (wl, wlg, wr, wrg)
        self.mask = mask.reshape(rows, n).bfloat16().contiguous()
        self.ds = ds.reshape(-1, 128)  # [B n, 128]: the kernels read row s n + j (the key column j): a row-padded plane has Lp rows
        fused = saved is None and prepared is not None and self.bias is None and plane is None and residual and not self.rect
        self.prepared = prepared if fused else None
        self.w1 = saved[3] if saved else (prepared[0] if fused else x.new_empty((512, 128)))
        self.tri = saved[1] if saved else x.new_empty((128, rows, n))
        self.gi, self.bi, self.go, self.bo = gi, bi, go, bo
        self.wg, self.wp = wg, wp
        self.front = None
        if fused:
            self.folded = prepared[1:]
            self.ab = x.new_empty((256, rows, n))
            self.xn = torch.empty_like(x)
        elif saved is None:
            self.front = Front(
                x[0] if x.shape[0] == 1 else x.view(rows, n, 128),
                self.w1,
                self._front_mask(),
                gi,
                bi,
                tuple(self.config["k1"]),
                hidden=128,
                bias=None if self.bias is None else (self.bias[0], self.bias[1]),
                plane=plane,
            )
            self.ab = self.front.ab
            self.xn = self.front.xn
            self.output = Output(
                x,
                self.tri,
                wp,
                wg,
                gi,
                bi,
                go,
                bo,
                self.ds,
                cfg=tuple(self.config["k3"]),
                bias=None if self.bias is None else (self.bias[2], self.bias[3]),
                residual=residual,
                plane=plane,
            )
        else:
            self.ab = saved[0]
            self.xn = saved[2]
        self.back = None
        self.front_back = None

    def _fold(self, t):
        """[c, B n, n] -> [c B, n, n] (a view): the samples join the channel planes in cuBLAS's batch dim."""
        return t.view(-1, self.n, self.n)

    def _rect_contract(self):
        """tri = a b^T (outgoing) / a^T b (incoming) on the real R x R block of the [c, R, Lp] planes, the key strip zero."""
        from . import _h100_bmm_rect as rect

        r = self.rows
        a, b = rect._block(self.ab[:128], r), rect._block(self.ab[128:], r)
        if not self.nofill:
            self.tri[:, :, r:].zero_()
        if self.outgoing:
            rect._gemm(a, b.transpose(1, 2), rect._block(self.tri, r))
        else:
            rect._gemm(a.transpose(1, 2), b, rect._block(self.tri, r))

    def _rect_contract_bwd(self, dt, dl, dr):
        """The plane gradients (key strip zero) of ``_rect_contract`` (``_h100_bmm_rect.contract_bwd``)."""
        from . import _h100_bmm_rect as rect

        r = self.rows
        if not self.frozen:  # a frozen (design) backward: the strip is read and dropped per element, never reduced
            dl[:, :, r:].zero_()
            dr[:, :, r:].zero_()
        a, b, dtb = rect._block(self.ab[:128], r), rect._block(self.ab[128:], r), rect._block(dt, r)
        if self.outgoing:
            rect._gemm(dtb, b, rect._block(dl, r))
            rect._gemm(dtb.transpose(1, 2), a, rect._block(dr, r))
        else:
            rect._gemm(b, dtb.transpose(1, 2), rect._block(dl, r))
            rect._gemm(a, dtb, rect._block(dr, r))

    def _front_mask(self):
        if T.preserve_d128_training():
            from ._h100_pack import dense_native

            return dense_native(self.mask, torch.float32)
        return self.mask.float()

    def forward(self):
        if self.prepared is not None:   # the merged-preparation forward (``h100_single_forward``): x_n by TMA in K1, the folded K3
            rows, n = self.rows, self.n
            xs = self.x.new_empty((rows * n, 2), dtype=torch.float32)  # LN_in (mean, rstd): K3's folded gate reads it
            FWD.front(self.x.view(rows, n, 128), self.w1, self.mask, self.gi, self.bi, self.ab, self.xn, xs)
            f = self._fold
            left, right = f(self.ab[:128]), f(self.ab[128:])
            if TRIMUL_FP8 and self.n >= 512 and self.n % 64 == 0:
                from . import _h100_fp8 as _FP8

                site = (self.wp.data_ptr(), self.outgoing, self.n, left.shape[0])
                l8, l8t, sl = _FP8.quant_dual_e4m3_delayed(left, (*site, "l"))
                r8, r8t, sr = _FP8.quant_dual_e4m3_delayed(right, (*site, "r"))
                _cache_fp8_planes(self.ab, (l8, l8t, r8, r8t, sl, sr))
                if self.outgoing:
                    _FP8.contract_e4m3_scaled(l8, r8, f(self.tri), sl, sr)
                else:
                    _FP8.contract_e4m3_scaled(l8t, r8t, f(self.tri), sl, sr)
            elif self.outgoing:
                _H100_BMM.contract(left, right.transpose(-1, -2), f(self.tri), table=LT_UNI)
            else:
                _H100_BMM.contract(left.transpose(-1, -2), right, f(self.tri), table=LT_UNI)
            return FWD.output(self.x, self.tri, xs, *self.folded, self.ds)
        T.pack_into(self.w1, *self.weights)
        self.front()
        if self.rect:
            self._rect_contract()
            return self.output()
        f = self._fold
        left, right = f(self.ab[:128]), f(self.ab[128:])
        if TRIMUL_FP8 and self.n >= 512 and self.n % 64 == 0:
            from . import _h100_fp8 as _FP8

            site = (self.wp.data_ptr(), self.outgoing, self.n, left.shape[0])
            l8, l8t, sl = _FP8.quant_dual_e4m3_delayed(left, (*site, "l"))
            r8, r8t, sr = _FP8.quant_dual_e4m3_delayed(right, (*site, "r"))
            _cache_fp8_planes(self.ab, (l8, l8t, r8, r8t, sl, sr))
            if self.outgoing:
                _FP8.contract_e4m3_scaled(l8, r8, f(self.tri), sl, sr)
            else:
                _FP8.contract_e4m3_scaled(l8t, r8t, f(self.tri), sl, sr)
        elif self.outgoing:
            _H100_BMM.bmm(left, right.transpose(-1, -2), out=f(self.tri))
        else:
            _H100_BMM.bmm(left.transpose(-1, -2), right, out=f(self.tri))
        return self.output()

    def backward(self, dy=None):
        if dy is not None:
            self.dy = dy.contiguous()
        self.back = Back(
            self.x,
            self.xn,
            self.tri,
            self.wp,
            self.wg,
            self.go,
            self.bo,
            self.ds,
            self.dy,
            **self.config["b1"],
            master=self.master,
            bias=None if self.bias is None else (self.bias[2], self.bias[3]),
            frozen=self.frozen,
            plane=self.plane,
        )
        if self.bias is None:
            dg, dwg, dt, dgo, dbo, dwp = self.back.backward()
            dbias_og = dbias_o = None
        else:
            dg, dwg, dt, dgo, dbo, dwp, dbias_og, dbias_o = self.back.backward()
        dl = torch.empty_like(dt)
        dr = torch.empty_like(dt)
        f = self._fold  # batched samples: every sample in the same two cuBLAS calls
        if self.rect:
            self._rect_contract_bwd(dt, dl, dr)
        elif TRIMUL_FP8 and self.n >= 512 and self.n % 64 == 0:
            from . import _h100_fp8 as _FP8

            cached = _TRIMUL_FP8_CACHE.get((self.ab.data_ptr(), tuple(self.ab.shape)))
            site = (self.wp.data_ptr(), self.outgoing, self.n, f(dt).shape[0])
            if cached is None:
                left, right = f(self.ab[:128]), f(self.ab[128:])
                l8, l8t, sl = _FP8.quant_dual_e4m3_delayed(left, (*site, "l"))
                r8, r8t, sr = _FP8.quant_dual_e4m3_delayed(right, (*site, "r"))
            else:
                l8, l8t, r8, r8t, sl, sr = cached
            dt8, dt8t, sdt = _FP8.quant_dual_e4m3_delayed(f(dt), (*site, "dt"))
            if self.outgoing:
                _FP8.contract_e4m3_scaled(dt8, r8t, f(dl), sdt, sr)
                _FP8.contract_e4m3_scaled(dt8t, l8t, f(dr), sdt, sl)
            else:
                _FP8.contract_e4m3_scaled(r8, dt8, f(dl), sr, sdt)
                _FP8.contract_e4m3_scaled(l8, dt8t, f(dr), sl, sdt)
        elif self.outgoing:
            left, right = f(self.ab[:128]), f(self.ab[128:])
            _H100_BMM.contract(f(dt), right, out=f(dl), table=LT_UNI)
            _H100_BMM.contract(f(dt).transpose(-1, -2), left, out=f(dr), table=LT_UNI)
        else:
            left, right = f(self.ab[:128]), f(self.ab[128:])
            _H100_BMM.contract(right, f(dt).transpose(-1, -2), out=f(dl), table=LT_UNI)
            _H100_BMM.contract(left, f(dt), out=f(dr), table=LT_UNI)
        from ._h100_pack import dense_native_many

        d = dict(
            n=self.n,
            master_weights=self.master,
            x=self.x,
            mask=self.mask,
            ds=self.ds,
            w1=self.w1,
            wt=(
                dense_native_many(
                    [w.t() for w in (*self.weights, self.wg)], [w.dtype for w in (*self.weights, self.wg)]
                )  # one launch for the five transposes
                if T.preserve_d128_training()
                else [w.t().contiguous() for w in (*self.weights, self.wg)]
            ),
            gi=self.gi,
            bi=self.bi,
        )
        self.front_back = FrontBack(
            d,
            self.dy,
            dl,
            dr,
            dg,
            xn=self.xn,
            **self.config["b7"],
            bias=None if self.bias is None else self.bias[4],
            nores=not self.residual,   # residual=False: the caller owns the residual, so dx drops the identity term
            frozen=self.frozen,
            plane=self.plane,
        )
        res = self.front_back()
        if self.frozen:  # dx alone
            self.outputs = (res[0].reshape_as(self.x),)
            return self.outputs
        if self.bias is None:
            dx, *_, dgi, dbi = res
        else:
            dx, _w0, _w1, _w2, _w3, dgi, dbi, dbiasf = res
        self.outputs = (
            dx.reshape_as(self.x),
            self.front_back.dw,
            dwg,
            dwp,
            dgi,
            dbi,
            dgo,
            dbo,
        )
        if self.bias is not None:
            # the four front bias gradients (B7's packed reduction unpacked) then the two output ones (B1's column sums)
            self.outputs = (*self.outputs, *af2_unpack_front_bias(dbiasf), dbias_og, dbias_o)
        return self.outputs


def _forward_fake(leaves, mask, ds, prepared, outgoing):
    """y like x; saved planes [2D, L, L], contraction [D, L, L], x_n like x, packed W1 [4D, D]."""
    x = leaves[0]
    n, d = x.shape[2], x.shape[-1]
    rows = x.shape[0] * x.shape[1]  # batched samples: planes [c, B n, n]; a row-padded plane [1, R, Lp]: [c, R, Lp]
    return [
        torch.empty_like(x),
        x.new_empty((2 * d, rows, n)),
        x.new_empty((d, rows, n)),
        torch.empty_like(x),
        x.new_empty((4 * d, d)),
    ]


@opaque(fake=_forward_fake, name="trimul_h100_single_stream_train_fwd")
def forward(
    leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, prepared: list[torch.Tensor], outgoing: bool
) -> list[torch.Tensor]:
    """One-direction D128 training forward on one stream: [y, planes, contraction, x_n, packed W1]; ``prepared``: ``FWD.prepare``'s
    tensors (empty: the native Front / Output route)."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(T.d128_training(x, outgoing)):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(*leaves, mask, ds, x, outgoing=outgoing, prepared=list(prepared) or None)
        y = plan.forward()
        # the merged-preparation route's w1 IS ``prepared[0]``, an argument of this op: a returned tensor may not alias one, so the
        # backward is saved a copy (512 x 128 bf16, one memcpy beside the K1 / K3 launches)
        w1 = plan.w1.clone() if plan.prepared is not None else plan.w1
        return [y, plan.ab, plan.tri, plan.xn.reshape_as(x), w1]


def _backward_fake(leaves, mask, ds, saved, dy, outgoing, master=False, native=False):
    """dx like x, the packed front-weight gradient [4, 128, 128], then one gradient like each remaining leaf."""
    return [
        torch.empty_like(leaves[0]),
        leaves[0].new_empty((4, 128, 128), dtype=torch.float32 if master else leaves[0].dtype),
        *[torch.empty_like(v, dtype=torch.float32 if master and i < 2 else v.dtype) for i, v in enumerate(leaves[5:])],
    ]


@opaque(fake=_backward_fake, name="trimul_h100_single_stream_train_bwd")
def backward(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    master: bool = False,
    native: bool = False,
) -> list[torch.Tensor]:
    """Backward of ``forward`` from its saved tensors: dx, the packed front-weight gradient, then the other leaves' gradients."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(*leaves, mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, master=master)
        return list(plan.backward())


def _backward_frozen_fake(leaves, mask, ds, saved, dy, outgoing, native=False, residual=True):
    return [torch.empty_like(leaves[0])]


@opaque(fake=_backward_frozen_fake, name="trimul_h100_single_stream_train_bwd_frozen")
def backward_frozen(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    native: bool = False,
    residual: bool = True,
) -> list[torch.Tensor]:
    """Backward of ``forward`` / ``forward_af2`` when no parameter requires grad (a design run descends the input only): dx alone, from the
    *_nowg members of B1 and B7 (no weight-side result is made). 11 leaves: the plain block; 17: AlphaFold 2 (its six bias leaves follow)."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(
            *leaves[:11], mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, bias=leaves[11:17] or None, residual=residual, frozen=True
        )
        return [plan.backward()[0]]


class _Training(torch.autograd.Function):
    @staticmethod
    def forward(ctx, outgoing, *args):
        leaves = list(args[:11])
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        ctx.native = T.d128_training(leaves[0], outgoing)
        weights, prepared = FWD.prepare(leaves[1:7], *leaves[7:])  # the bf16 casts, the K1 pack and the K3 fold in one launch
        leaves = [leaves[0], *weights, *leaves[7:]]
        y, *saved = forward(leaves, args[11], args[12], prepared, outgoing)
        ctx.outgoing = outgoing
        ctx.saved_count = len(saved)
        ctx.save_for_backward(*args, *saved, *weights)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        v = ctx.saved_tensors
        leaves = [v[0], *v[-6:], *v[7:11]]
        if FROZEN_BWD and not any(ctx.needs_input_grad[2:12]):  # a design run: only the pair descends
            (dx,) = backward_frozen(leaves, v[11], v[12], list(v[13 : 13 + ctx.saved_count]), dy, ctx.outgoing, ctx.native)
            return (None, dx, *([None] * 10), None, None)
        grads = backward(leaves, v[11], v[12], list(v[13 : 13 + ctx.saved_count]), dy, ctx.outgoing, ctx.master, ctx.native)
        grads = [grads[0], *(w.t() for w in grads[1].unbind()), *grads[2:]]
        if ctx.native:
            from ._h100_pack import native_training_grads

            grads = native_training_grads(grads, list(v[:11]))
        else:
            grads = [g.to(t.dtype) for g, t in zip(grads, v[:11], strict=True)]
        return (None, *grads, None, None)


def single_trimul(outgoing, *args):
    return _Training.apply(outgoing, *args)


# ------------------------------------------------------------------------------- copy-free row-padded plane (unpadded pair, ``plane`` = mask.shape)
# ``single_trimul_unpad``: x [1, L, L, 128] is the REAL pair; the pair mask [R, Lp] (token-flat, bf16) names the plane the kernels tile
# (R rows rounded up to 8, Lp the next multiple of 64). y, dx and the incoming cotangent are unpadded too: no pad copy, no cut copy.
def _forward_unpad_fake(leaves, mask, ds, outgoing, nofill=False):
    x = leaves[0]
    rows, n = mask.shape
    return [
        torch.empty_like(x),
        x.new_empty((256, rows, n)),
        x.new_empty((128, rows, n)),
        x.new_empty((1, rows, n, 128)),
        x.new_empty((512, 128)),
    ]


@opaque(fake=_forward_unpad_fake, name="trimul_h100_single_stream_train_fwd_unpad")
def forward_unpad(
    leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool, nofill: bool = False
) -> list[torch.Tensor]:
    """``forward`` on the unpadded pair through the row-padded plane the pair mask [R, Lp] names: [y (unpadded), planes, contraction, x_n [1, R, Lp, 128], packed W1].

    ``nofill``: a design run (only the pair descends): the contraction's key strip past the real R x R block is left unwritten (no zero fill kernel);
    only the strip elements, which every kernel reads and drops per element (no reduction crosses them without a weight gradient), see it."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(T.d128_training(x, outgoing)):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(*leaves, mask, ds, x, outgoing=outgoing, plane=tuple(mask.shape), nofill=nofill)
        y = plan.forward()
        return [y, plan.ab, plan.tri, plan.xn.reshape(1, *plan.xn.shape), plan.w1]


@opaque(fake=_backward_fake, name="trimul_h100_single_stream_train_bwd_unpad")
def backward_unpad(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    master: bool = False,
    native: bool = False,
) -> list[torch.Tensor]:
    """``backward`` of ``forward_unpad`` (dy and dx unpadded)."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        saved = [saved[0], saved[1], saved[2][0], saved[3]]
        plan = Plan(*leaves, mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, master=master, plane=tuple(mask.shape))
        return list(plan.backward())


@opaque(fake=_backward_frozen_fake, name="trimul_h100_single_stream_train_bwd_frozen_unpad")
def backward_frozen_unpad(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    native: bool = False,
) -> list[torch.Tensor]:
    """``backward_frozen`` of ``forward_unpad``: dx alone, unpadded."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        saved = [saved[0], saved[1], saved[2][0], saved[3]]
        plan = Plan(*leaves[:11], mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, frozen=True, plane=tuple(mask.shape))
        return [plan.backward()[0]]


class _TrainingUnpad(torch.autograd.Function):
    """``_Training`` on the unpadded pair (``forward_unpad`` / ``backward_unpad``)."""

    @staticmethod
    def forward(ctx, outgoing, *args):
        leaves = list(args[:11])
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        ctx.native = T.d128_training(leaves[0], outgoing)
        if ctx.native:
            from ._h100_pack import cast_training_weights

            weights = cast_training_weights(leaves[1:7])
        else:
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]] if ctx.master else leaves[1:7]
        if ctx.master and not ctx.native:
            torch._foreach_copy_(weights, leaves[1:7])
        leaves = [leaves[0], *weights, *leaves[7:]]
        y, *saved = forward_unpad(leaves, args[11], args[12], outgoing, FROZEN_BWD and not any(ctx.needs_input_grad[2:12]))
        ctx.outgoing = outgoing
        ctx.saved_count = len(saved)
        ctx.save_for_backward(*args, *saved, *weights)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        v = ctx.saved_tensors
        leaves = [v[0], *v[-6:], *v[7:11]]
        if FROZEN_BWD and not any(ctx.needs_input_grad[2:12]):  # a design run: only the pair descends
            (dx,) = backward_frozen_unpad(leaves, v[11], v[12], list(v[13 : 13 + ctx.saved_count]), dy, ctx.outgoing, ctx.native)
            return (None, dx, *([None] * 10), None, None)
        grads = backward_unpad(leaves, v[11], v[12], list(v[13 : 13 + ctx.saved_count]), dy, ctx.outgoing, ctx.master, ctx.native)
        grads = [grads[0], *(w.t() for w in grads[1].unbind()), *grads[2:]]
        if ctx.native:
            from ._h100_pack import native_training_grads

            grads = native_training_grads(grads, list(v[:11]))
        else:
            grads = [g.to(t.dtype) for g, t in zip(grads, v[:11], strict=True)]
        return (None, *grads, None, None)


def single_trimul_unpad(outgoing, *args):
    """``single_trimul`` on the UNPADDED pair [1, L, L, 128] with the row-padded plane's pair mask [R, Lp] and dropout scale [Lp, 128]."""
    return _TrainingUnpad.apply(outgoing, *args)


# ------------------------------------------------------------------------------------------- AlphaFold 2 (the six bias parameters)
def _forward_af2_fake(leaves, mask, ds, outgoing, residual=True):
    return _forward_fake(leaves[:11], mask, ds, outgoing)


@opaque(fake=_forward_af2_fake, name="trimul_h100_single_af2_train_fwd")
def forward_af2(
    leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool, residual: bool = True
) -> list[torch.Tensor]:
    """``forward`` with AlphaFold 2's six bias parameters appended to ``leaves`` (positions 11..16): the biased K1 and save-K3."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(T.d128_training(x, outgoing)):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(*leaves[:11], mask, ds, x, outgoing=outgoing, bias=leaves[11:17], residual=residual)
        y = plan.forward()
        return [y, plan.ab, plan.tri, plan.xn.reshape_as(x), plan.w1]


def _backward_af2_fake(leaves, mask, ds, saved, dy, outgoing, master=False, native=False, residual=True):
    """dx, the packed front-weight gradient [4, 128, 128], then one gradient like each remaining leaf (weights, LN affine, biases)."""
    return [
        torch.empty_like(leaves[0]),
        leaves[0].new_empty((4, 128, 128), dtype=torch.float32 if master else leaves[0].dtype),
        *[torch.empty_like(v, dtype=torch.float32 if master and i < 2 else v.dtype) for i, v in enumerate(leaves[5:11])],
        *[torch.empty(v.shape, device=v.device, dtype=torch.float32) for v in leaves[11:17]],
    ]


@opaque(fake=_backward_af2_fake, name="trimul_h100_single_af2_train_bwd")
def backward_af2(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    master: bool = False,
    native: bool = False,
    residual: bool = True,
) -> list[torch.Tensor]:
    """Backward of ``forward_af2``: dx, the packed front-weight gradient, the other leaves' gradients, then the six bias gradients
    (the four front ones from B7's packed column sums, the two output ones from B1's).

    ``residual=False``: the forward returned the UPDATE, so ``dx`` is the update's own gradient -- B7's ``_c1u`` member drops the
    identity term, which belongs to the caller's own add."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(
            *leaves[:11], mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, master=master, bias=leaves[11:17],
            residual=residual,
        )
        return list(plan.backward())


class _TrainingAF2(torch.autograd.Function):
    """``_Training`` with the six bias parameters as leaves of their own: 17 leaves, then the pair mask and the dropout scale.

    ``residual`` (the last argument, a bool, not a tensor): False returns the block's UPDATE, and the backward then gives the
    update's own ``dx`` -- the identity term belongs to the caller's own add."""

    @staticmethod
    def forward(ctx, outgoing, residual, *args):
        leaves = list(args[:17])
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        ctx.native = T.d128_training(leaves[0], outgoing)
        if ctx.native:
            from ._h100_pack import cast_training_weights

            weights = cast_training_weights(leaves[1:7])
        else:
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]] if ctx.master else leaves[1:7]
        if ctx.master and not ctx.native:
            torch._foreach_copy_(weights, leaves[1:7])
        leaves = [leaves[0], *weights, *leaves[7:17]]
        y, *saved = forward_af2(leaves, args[17], args[18], outgoing, residual)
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
        if FROZEN_BWD and FROZEN_AF2 and not any(ctx.needs_input_grad[3:19]):  # a design run: only the pair descends
            (dx,) = backward_frozen(
                leaves, v[17], v[18], list(v[19 : 19 + ctx.saved_count]), dy, ctx.outgoing, ctx.native, ctx.residual
            )
            return (None, None, dx, *([None] * 16), None, None)
        grads = backward_af2(
            leaves, v[17], v[18], list(v[19 : 19 + ctx.saved_count]), dy, ctx.outgoing, ctx.master, ctx.native, ctx.residual
        )
        grads = [grads[0], *(w.t() for w in grads[1].unbind()), *grads[2:]]
        front, bias = grads[:11], grads[11:]
        if ctx.native:
            from ._h100_pack import native_training_grads

            front = native_training_grads(front, list(v[:11]))
        else:
            front = [g.to(t.dtype) for g, t in zip(front, v[:11], strict=True)]
        bias = [g.to(t.dtype) for g, t in zip(bias, v[11:17], strict=True)]
        return (None, None, *front, *bias, None, None)


def single_trimul_af2(outgoing, *args, residual=True):
    """``single_trimul`` for ``TriangleMultiplicationAF2``: ``(pair, W_l, W_lg, W_r, W_rg, W_g, W_o, gamma_in, beta_in, gamma_out,
    beta_out, b_l, b_lg, b_r, b_rg, b_g, b_o, pair_mask, dropout_scale)``.

    ``residual=False`` returns the block's UPDATE instead of ``pair + update``: the save-K3's ``_c1u`` member writes it with no
    residual read and no residual add, so it is rounded once to its own magnitude, and B7's ``_c1u`` member gives the matching
    ``dx``."""
    return _TrainingAF2.apply(outgoing, residual, *args)


# ------------------------------------------------------------- AlphaFold 2 on the copy-free row-padded plane (unpadded pair, the six bias parameters)
# ``single_trimul_af2_unpad``: ``single_trimul_af2`` on the REAL pair [1, L, L, 128] with the plane's pair mask [R, Lp] and dropout scale [Lp, 128]
# (``trimul_h100.af2_update_rowpadded``): K1 / save-K3 / B1 / B7 (biased members, ``_unpad`` instantiations) tile the R x Lp plane, y / dx / dy are unpadded.
@opaque(fake=_forward_unpad_fake, name="trimul_h100_single_af2_train_fwd_unpad")
def forward_af2_unpad(
    leaves: list[torch.Tensor], mask: torch.Tensor, ds: torch.Tensor, outgoing: bool, residual: bool = True
) -> list[torch.Tensor]:
    """``forward_af2`` on the unpadded pair through the row-padded plane the pair mask [R, Lp] names."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(T.d128_training(x, outgoing)):
        T._launch_module()._make_context_current(x.device.index)
        plan = Plan(*leaves[:11], mask, ds, x, outgoing=outgoing, bias=leaves[11:17], residual=residual, plane=tuple(mask.shape))
        y = plan.forward()
        return [y, plan.ab, plan.tri, plan.xn.reshape(1, *plan.xn.shape), plan.w1]


@opaque(fake=_backward_af2_fake, name="trimul_h100_single_af2_train_bwd_unpad")
def backward_af2_unpad(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    master: bool = False,
    native: bool = False,
    residual: bool = True,
) -> list[torch.Tensor]:
    """``backward_af2`` of ``forward_af2_unpad`` (dy and dx unpadded)."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        saved = [saved[0], saved[1], saved[2][0], saved[3]]
        plan = Plan(
            *leaves[:11], mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, master=master, bias=leaves[11:17], residual=residual,
            plane=tuple(mask.shape),
        )
        return list(plan.backward())


@opaque(fake=_backward_frozen_fake, name="trimul_h100_single_af2_train_bwd_frozen_unpad")
def backward_frozen_af2_unpad(
    leaves: list[torch.Tensor],
    mask: torch.Tensor,
    ds: torch.Tensor,
    saved: list[torch.Tensor],
    dy: torch.Tensor,
    outgoing: bool,
    native: bool = False,
    residual: bool = True,
) -> list[torch.Tensor]:
    """``backward_frozen`` of ``forward_af2_unpad``: dx alone, unpadded."""
    x = leaves[0]
    with torch.cuda.device(x.device), T.preserved_d128_context(native):
        T._launch_module()._make_context_current(x.device.index)
        saved = [saved[0], saved[1], saved[2][0], saved[3]]
        plan = Plan(
            *leaves[:11], mask, ds, dy.contiguous(), saved=saved, outgoing=outgoing, bias=leaves[11:17], residual=residual, frozen=True,
            plane=tuple(mask.shape),
        )
        return [plan.backward()[0]]


class _TrainingAF2Unpad(torch.autograd.Function):
    """``_TrainingAF2`` on the unpadded pair (``forward_af2_unpad`` / ``backward_af2_unpad``)."""

    @staticmethod
    def forward(ctx, outgoing, residual, *args):
        leaves = list(args[:17])
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        ctx.native = T.d128_training(leaves[0], outgoing)
        if ctx.native:
            from ._h100_pack import cast_training_weights

            weights = cast_training_weights(leaves[1:7])
        else:
            weights = [torch.empty_like(w, dtype=leaves[0].dtype) for w in leaves[1:7]] if ctx.master else leaves[1:7]
        if ctx.master and not ctx.native:
            torch._foreach_copy_(weights, leaves[1:7])
        leaves = [leaves[0], *weights, *leaves[7:17]]
        y, *saved = forward_af2_unpad(leaves, args[17], args[18], outgoing, residual)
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
        if FROZEN_BWD and FROZEN_AF2 and not any(ctx.needs_input_grad[3:19]):  # a design run: only the pair descends
            (dx,) = backward_frozen_af2_unpad(
                leaves, v[17], v[18], list(v[19 : 19 + ctx.saved_count]), dy, ctx.outgoing, ctx.native, ctx.residual
            )
            return (None, None, dx, *([None] * 16), None, None)
        grads = backward_af2_unpad(
            leaves, v[17], v[18], list(v[19 : 19 + ctx.saved_count]), dy, ctx.outgoing, ctx.master, ctx.native, ctx.residual
        )
        grads = [grads[0], *(w.t() for w in grads[1].unbind()), *grads[2:]]
        front, bias = grads[:11], grads[11:]
        if ctx.native:
            from ._h100_pack import native_training_grads

            front = native_training_grads(front, list(v[:11]))
        else:
            front = [g.to(t.dtype) for g, t in zip(front, v[:11], strict=True)]
        bias = [g.to(t.dtype) for g, t in zip(bias, v[11:17], strict=True)]
        return (None, None, *front, *bias, None, None)


def single_trimul_af2_unpad(outgoing, *args, residual=True):
    """``single_trimul_af2`` on the UNPADDED pair [1, L, L, 128] with the row-padded plane's pair mask [R, Lp] and dropout scale [Lp, 128]."""
    return _TrainingAF2Unpad.apply(outgoing, residual, *args)
