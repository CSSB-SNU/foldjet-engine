# SPDX-License-Identifier: Apache-2.0
"""Zero-Overhead Fused-Epilogue FP8 Bidirectional TriMul (D=128, L=384/768, sm_90a).

Architecture:
  1. ``k1self_bidir_fp8.cu``: Exact 1x64 self-paced K1 emitting e4m3 ``ab8 [512, L, L]`` directly
     via 64B-swizzled [64, 1, 64] TMA stores (302 MB write = HALF of BF16 K1's 604 MB!) + exact FP32 amax tracking.
  2. ``b1_split_bidir_fp8.cu``: Exact 1x64 0-spill B1 emitting e4m3 ``dt8 [256, L, L]`` directly
     via 64B-swizzled [64, 128] async evict_first TMA stores (151 MB write = HALF of BF16 B1's 302 MB!),
     eliminating all standalone BF16->FP8 quant_dual passes.
  3. ``transpose_e4m3_tma_kernel``: 64x64 64B-swizzled TMA batched transpose (~3.1 TB/s HBM3 SOL),
     transposing 256 channels (two 128-ch slabs) per single launch (1 launch Fwd, 2 launches Bwd).
  4. Tuned cuBLASLt FP8 contractions ((384, 128) -> idx 0, (768, 128) -> idx 6 for fast_accum=True)
     with exact FP32 delayed scales (16-byte aligned, updated in-place by 1 single 6-thread kernel).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from foldjet_engine.kernels import _pdl
from foldjet_engine.kernels._device import num_sms
from . import _h100_fp8 as _FP8
from . import _h100_runtime as T
from . import h100_b1_v2 as B1V2
from . import h100_b200style as K
from . import h100_b7_v2 as B7V2
from . import h100_bidir_front_v2 as K1V2
from . import h100_output as O
from . import h100_training as HT
from . import h100_uni_wide_inference as I

PDL = _pdl.enabled()
D = 128
H = 256
C_AB = 512

FP8_ALGO_INDEX = {
    (384, 128, True): 0,
    (768, 128, True): 6,
    (384, 128, False): 0,
    (768, 128, False): 0,
}

_K1_FLAGS = (
    "-std=c++17",
    "-O3",
    "-arch=sm_90a",
    "--cubin",
    "-lineinfo",
    "-Xptxas=-v",
    "-DMW_MINB=1",
    "-DMW_K1_STREAM=1",
    "-DTMN_MASK_TEMPLATE=1",
    "-DTMN_SIGMOID_TANH=1",
    "-DTMN_K1_BULK_STORE=1",
)

SMEM_B1_FP8 = 219392


# ======================================================================================
# 1. Direct-FP8 K1 (k1self_bidir_fp8.cu) + TMA 64x64 Transpose
# ======================================================================================
@T.device_cache
def k1_bidir_fp8_kernel(save_xn=True, save_stats=False, nwg=4, nst=3, bw128=True, bal=True, nring=4, mt=0, extra=()):
    flags = [
        *_K1_FLAGS,
        f"-I{K._headers()}",
        f"-DK1SB_SAVE_XN={int(save_xn)}",
        f"-DK1SB_SAVE_STATS={int(save_stats)}",
        f"-DK1SB_NWG={int(nwg)}",
        f"-DK1SB_NST={int(nst)}",
        f"-DK1SB_BW128={int(bw128)}",
        f"-DK1SB_BAL={int(bal)}",
        f"-DK1SB_NRING={int(nring)}",
        f"-DK1SB_MT={int(mt)}",
        *extra,
    ]
    out = T.compile(K.R / "k1self_bidir_fp8.cu", flags)
    unit = T.load_unit(str(out), "b200style_k1self_bidir_fp8")
    k1 = unit.kernel("mw_b200style_k1_self_bidir_fp8")
    tr = unit.kernel("transpose_e4m3_tma_kernel")
    blk_bytes = 32768 if bw128 else 16384
    wg_bytes = 24576 if nst == 3 else nst * 16384
    nbar_x = 1 if nst == 3 else nst
    smem = nwg * wg_bytes + nring * blk_bytes + 2 * D * 4 + (nwg * nbar_x + 2 * nring) * 8
    assert smem <= 232448, f"SMEM {smem} > 232448"
    k1.set_max_dynamic_smem(smem)
    return k1, tr, smem, out


def front_bidir_fp8(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    gi: torch.Tensor,
    bi: torch.Tensor,
    *,
    wq: tuple[torch.Tensor, ...],
    inv_scale: torch.Tensor,
    amax: torch.Tensor | None = None,
    ab8: torch.Tensor | None = None,
    xn: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
    save_xn: bool = True,
    save_stats: bool = False,
    eps: float = 1e-5,
    bal: bool = True,
    pdl: bool = True,
):
    """Run direct-FP8 K1: emits ab8 [512, L, L] (e4m3, 64B-swizzled TMA) + optional xn."""
    if x.ndim == 4:
        bsz, n, n2, d = x.shape
        if bsz != 1 or n != n2 or d != D or n % 64 != 0:
            raise ValueError(f"Expected x [1, L, L, 128] with L%64==0, got {tuple(x.shape)}")
        rows = n
        x_3d = x.view(rows, n, D)
    elif x.ndim == 3:
        rows, n, d = x.shape
        if rows != n or d != D or n % 64 != 0:
            raise ValueError(f"Expected x [L, L, 128] with L%64==0, got {tuple(x.shape)}")
        x_3d = x
    else:
        raise ValueError(f"Expected 3D or 4D x, got {x.ndim}D")

    if ab8 is None:
        ab8 = torch.empty((C_AB, rows, n), dtype=torch.float8_e4m3fn, device=x.device)
    if save_xn and xn is None:
        xn = torch.empty((rows, n, D), dtype=x.dtype, device=x.device)
    if save_stats and stats is None:
        stats = torch.empty((rows * n, 2), dtype=torch.float32, device=x.device)

    token_mask = False
    mt = 0
    if mask is not None:
        if mask.ndim == 1:
            token_mask = True
            if mask.dtype not in (torch.bool, torch.uint8):
                mask = mask.to(torch.uint8)
        else:
            mask = mask.reshape(rows, n)
            if mask.dtype == torch.float32:
                mt = 0
            elif mask.dtype == torch.bfloat16:
                mt = 1
            elif mask.dtype in (torch.bool, torch.uint8):
                mt = 2
            else:
                mask = mask.float()
                mt = 0
        mask = mask.contiguous()

    nwg = 4
    tj = n // 64
    tiles = rows * tj
    kernel, _, smem, _ = k1_bidir_fp8_kernel(save_xn=save_xn, save_stats=save_stats, bal=bal, mt=mt)

    Lmod = T._launch_module()
    null = Lmod.TensorMap(b"\0" * 128)
    tm_z = I._map(x_3d, [64, 64, 1], [D, n, rows], [D * 2, n * D * 2])
    tm_x = I._map(xn, [64, 64, 1], [D, n, rows], [D * 2, n * D * 2]) if save_xn else null
    tm_wq = [I._map(w, [64, 64], [D, H], [D * 2]) for w in wq]
    ab8_u8 = ab8.view(torch.uint8)
    tm_ab8 = Lmod.tensor_map(ab8_u8, [64, 1, 64], dims=[n, rows, C_AB], strides_bytes=[n, rows * n], swizzle="64B", l2="128B")

    fields = [
        tm_z,
        null,
        tm_ab8,
        mask,
        gi,
        bi,
        ab8_u8,
        stats if save_stats else None,
        xn if save_xn else None,
        n,
        n,
        tj,
        tiles,
        1,
        n,
        1,
        float(eps),
        n * D,
        D,
        1,
        int(token_mask),
        0,
        0,
        None,
        None,
        *tm_wq,
        tm_x,
        inv_scale,
        amax,
    ]
    param = Lmod.Struct(fields)
    sms = num_sms(x.device.index)
    cta_rounds = -(-tiles // nwg)
    grid_x = sms if bal and cta_rounds < sms else min(cta_rounds, sms)
    if bal and cta_rounds < sms:
        split = 4 if 4 * cta_rounds <= sms else (2 if 2 * cta_rounds <= sms else 1)
        grid_x = split * cta_rounds
    with T.native_context(x.device):
        kernel.launch((grid_x, 1, 1), (128 * nwg, 1, 1), [param], smem, pdl=pdl and PDL)

    if save_xn and save_stats:
        return ab8, xn, stats
    if save_xn:
        return ab8, xn
    if save_stats:
        return ab8, stats
    return ab8


def transpose_e4m3_tma(src: torch.Tensor, src_c0: int = 0, src_c1: int = 128, n_out: int = 256) -> torch.Tensor:
    """TMA 64x64 64B-swizzled batched e4m3 transpose of 2 slabs [src_c0..+128) and [src_c1..+128) in 1 launch."""
    c_src, n, n2 = src.shape
    assert n == n2 and n % 64 == 0
    dst = torch.empty((n_out, n, n), dtype=torch.float8_e4m3fn, device=src.device)
    _, tr, _, _ = k1_bidir_fp8_kernel()
    Lmod = T._launch_module()
    tm_src = Lmod.tensor_map(src.view(torch.uint8), [64, 64, 1], dims=[n, n, c_src], strides_bytes=[n, n * n], swizzle="64B", l2="128B")
    tm_dst = Lmod.tensor_map(dst.view(torch.uint8), [64, 64, 1], dims=[n, n, n_out], strides_bytes=[n, n * n], swizzle="64B", l2="128B")
    param = Lmod.Struct([tm_src, tm_dst, int(src_c0), int(src_c1)])
    with T.native_context(src.device):
        tr.launch((n // 64, n // 64, n_out), (128, 1, 1), [param], 0, pdl=False)
    return dst


# ======================================================================================
# 2. Direct-FP8 B1 (b1_split_bidir_fp8.cu) + Scale Updater
# ======================================================================================
@T.device_cache
def b1_bidir_fp8_build(count=132, length=384, master=False, defines=()):
    inc = T._upstream() / "csrc"
    src = T.SOURCES / "b1" / "b1_split_bidir_fp8.cu"
    defs = dict(
        B1B_UCOUNT=int(count),
        B1B_L=int(length),
        MASTER_FP32=int(master),
        B1B_AFFINE_UNROLL=4 if int(length) <= 384 else 8,
        B1B_GATE_DEMOTE_X=1 if int(length) <= 384 else 0,
        **dict(defines),
    )
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        "-Xptxas=-v",
        "-I" + str(inc),
        "-I" + str(T.ANTHROPIC_V5),
        "-I" + str(T.SOURCES / "common"),
        "-I" + str(T.SOURCES / "common_b7"),
        "-I" + str(T.SOURCES / "b1"),
    ] + [f"-D{k}={v}" for k, v in defs.items()]
    out = T.compile(src, flags)
    u = T.load_unit(str(out), "b1_split_bidir_fp8")
    k = u.kernel("b1_split_bidir_fp8")
    k.set_max_dynamic_smem(SMEM_B1_FP8)
    red = u.kernel("b1_reduce_bidir_fp8")
    upd = u.kernel("update_bidir_fp8_scales")
    return k, red, upd, SMEM_B1_FP8, out


class B1FP8Plan:
    """Launcher for direct-FP8 B1 (emits 64B-swizzled e4m3 dt8 [256, L, L] via async TMA)."""

    def __init__(self, d, dy, xhat, rstd, inv_scale_dt, amax_dt=None, count=132, master=False):
        n = d["n"]
        x = d["x"]
        if n % 64 or n < 64 or x.dtype != torch.bfloat16 or x.numel() != n * n * 128:
            raise ValueError("b1_split_bidir_fp8 requires single-sample BF16 D128 and L%64==0")
        self.count = count
        self.d = d
        self.k, self.reduce, self.upd, self.smem, self.cubin_path = b1_bidir_fp8_build(
            count=count, length=n, master=master
        )
        m = n * n
        dw_dtype = torch.float32 if master else x.dtype
        self.dg = torch.empty((m, 128), device=x.device, dtype=x.dtype)
        self.dwg = torch.empty((128, 128), device=x.device, dtype=dw_dtype)
        self.dt8 = torch.empty((256, n, n), device=x.device, dtype=torch.float8_e4m3fn)
        self.dgo = torch.empty(256, device=x.device, dtype=torch.float32)
        self.dbo = torch.empty(256, device=x.device, dtype=torch.float32)
        self.dwp = torch.empty((128, 256), device=x.device, dtype=dw_dtype)
        self.partw = torch.empty((count, 49152), device=x.device, dtype=torch.float32)
        self.partln = torch.empty((count, 512), device=x.device, dtype=torch.float32)
        self.counts = B1V2._persistent_counts(x.device)
        self.bind(dy, xhat, rstd, inv_scale_dt, amax_dt)

    def bind(self, dy, xhat, rstd, inv_scale_dt, amax_dt):
        d = self.d
        n = d["n"]
        m = n * n
        Lmod = T._launch_module()
        self.wpt = d["wp"].t().contiguous()
        self.wgt = d["wt"][4]
        tm = lambda t, box, dims, strides: Lmod.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="128B")
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        tm_dt8 = Lmod.tensor_map(self.dt8.view(torch.uint8), [64, 128], dims=[m, 256], strides_bytes=[m], swizzle="64B", l2="128B")

        self.p = Lmod.Struct(
            [
                row(dy),
                row(d["x"]),
                tm(xhat, [64, 256], [m, 256], [m * 2]),
                Lmod.tensor_map(rstd, [64, 1], dims=[m, 2], strides_bytes=[m * 4], swizzle="none", l2="128B"),
                tm(self.wpt, [64, 64], [128, 256], [256]),
                tm(self.wgt, [64, 64], [128, 128], [256]),
                tm_dt8,
                row(self.dg),
                d["ds"],
                d["go"],
                d["bo"],
                rstd,
                self.dwg,
                self.dwp,
                self.dgo,
                self.dbo,
                self.partw,
                self.partln,
                self.counts,
                inv_scale_dt,
                amax_dt,
                m,
                n,
                m // 64,
            ]
        )
        self._keepalive = (dy, self.wpt, self.wgt, xhat, rstd, inv_scale_dt, amax_dt)

    def __call__(self):
        with T.native_context(self.dg.device):
            self.k.launch((self.count, 1, 1), (256, 1, 1), [self.p], self.smem, pdl=PDL)
        return self.dg, self.dwg, self.dt8, self.dgo, self.dbo, self.dwp


def update_scales_inplace(
    amax: torch.Tensor,
    scale: torch.Tensor,
    inv_scale: torch.Tensor,
    sat: torch.Tensor | None = None,
    headroom: float = 1.25,
    length: int = 384,
) -> None:
    _, _, upd, _, _ = b1_bidir_fp8_build(count=132, length=length, master=False)
    Lmod = T._launch_module()
    p = Lmod.Struct([amax, scale, inv_scale, sat, float(headroom), int(amax.numel())])
    with T.native_context(amax.device):
        upd.launch((1, 1, 1), (32, 1, 1), [p], 0, pdl=False)


# ======================================================================================
# 3. Tuned cuBLASLt FP8 Contraction Wrapper
# ======================================================================================
def contract_e4m3_tuned(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    scale_left: torch.Tensor,
    scale_right: torch.Tensor,
    *,
    fast_accum: bool = True,
) -> torch.Tensor:
    n = left.shape[-1]
    batch = left.shape[0]
    algo_idx = FP8_ALGO_INDEX.get((n, batch, fast_accum), 0)
    old_req = _FP8.REQUESTED
    old_idx = _FP8.ALGO_INDEX.get((n, batch))
    _FP8.REQUESTED = max(old_req, algo_idx + 1)
    _FP8.ALGO_INDEX[(n, batch)] = algo_idx
    try:
        return _FP8.contract_e4m3_scaled(left, right, out, scale_left, scale_right, fast_accum=fast_accum)
    finally:
        _FP8.REQUESTED = old_req
        if old_idx is None:
            _FP8.ALGO_INDEX.pop((n, batch), None)
        else:
            _FP8.ALGO_INDEX[(n, batch)] = old_idx


# ======================================================================================
# 4. End-to-End Fused-Epilogue FP8 Bidirectional TriMul State & Autograd Function
# ======================================================================================
@dataclass
class BidirFP8State:
    scale: torch.Tensor      # [6, 4] fp32 (16B aligned per scale for cuBLASLt)
    inv_scale: torch.Tensor  # [6] fp32
    amax: torch.Tensor       # [6] fp32
    sat: torch.Tensor        # [1] int32
    headroom: float = 1.25
    fast_accum: bool = True

    @classmethod
    def create(cls, device, headroom: float = 1.25, fast_accum: bool = True) -> "BidirFP8State":
        return cls(
            scale=torch.ones((6, 4), dtype=torch.float32, device=device),
            inv_scale=torch.ones(6, dtype=torch.float32, device=device),
            amax=torch.zeros(6, dtype=torch.float32, device=device),
            sat=torch.zeros(1, dtype=torch.int32, device=device),
            headroom=headroom,
            fast_accum=fast_accum,
        )


def _fused_bidir_fp8_fwd(leaves, mask, ds, state: BidirFP8State):
    x = leaves[0]
    n = x.shape[1]
    d = HT._data(leaves, mask, ds)
    ab8, xn = front_bidir_fp8(
        x,
        d["mask"],
        d["gi"],
        d["bi"],
        wq=leaves[1:5],
        inv_scale=state.inv_scale[:4],
        amax=state.amax[:4],
        save_xn=True,
    )
    tri = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
    s_lo, s_li, s_ro, s_ri = state.scale[0, 0:1], state.scale[1, 0:1], state.scale[2, 0:1], state.scale[3, 0:1]
    contract_e4m3_tuned(ab8[:128], ab8[256:384], tri[:128], s_lo, s_ro, fast_accum=state.fast_accum)
    in_t = transpose_e4m3_tma(ab8, 128, 384, 256)
    contract_e4m3_tuned(in_t[:128], in_t[128:], tri[128:], s_li, s_ri, fast_accum=state.fast_accum)
    y, s = O.output(d, tri, ln=2, stats=2, method=-1)
    return y, ab8, tri, xn.reshape_as(x), s["ro"], d["w1"]


def _fused_bidir_fp8_bwd(leaves, mask, ds, saved, dy, state: BidirFP8State, fp32_dw: bool = False):
    x = leaves[0]
    n = x.shape[1]
    ab8, tri, xn, stats, packed = saved
    dy = dy.contiguous()
    d = HT._data(leaves, mask, ds, packed=packed, for_backward=True)
    d["master_weights"] = fp32_dw
    b1 = B1FP8Plan(dict(d, x=xn), dy, tri, stats, state.inv_scale[4:6], state.amax[4:6], master=fp32_dw)
    dg, dwg, dt8, dgo, dbo, dwp = b1()

    dl = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
    dr = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
    s_lo, s_li, s_ro, s_ri = state.scale[0, 0:1], state.scale[1, 0:1], state.scale[2, 0:1], state.scale[3, 0:1]
    s_dto, s_dti = state.scale[4, 0:1], state.scale[5, 0:1]
    fa = state.fast_accum

    contract_e4m3_tuned(ab8[384:], dt8[128:], dl[128:], s_ri, s_dti, fast_accum=fa)
    dt8t = transpose_e4m3_tma(dt8, 0, 128, 256)
    contract_e4m3_tuned(ab8[128:256], dt8t[128:], dr[128:], s_li, s_dti, fast_accum=fa)
    out_t = transpose_e4m3_tma(ab8, 0, 256, 256)
    contract_e4m3_tuned(dt8[:128], out_t[128:], dl[:128], s_dto, s_ro, fast_accum=fa)
    contract_e4m3_tuned(dt8t[:128], out_t[:128], dr[:128], s_dto, s_lo, fast_accum=fa)

    b7 = B7V2.Plan(d, dy, dl, dr, dg, xn=xn)
    dx, dwl, dwlg, dwr, dwrg, dgi, dbi = b7()

    update_scales_inplace(state.amax, state.scale, state.inv_scale, state.sat, headroom=state.headroom, length=n)
    return [
        dx.reshape_as(x),
        *(w.t() for w in b7.dw.unbind()),
        dwg.t().contiguous(),
        dwp,
        dgi,
        dbi,
        dgo,
        dbo,
    ]


class _FusedBidirFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, *args):
        leaves = list(args[:11])
        mask, ds = args[11:]
        ctx.state = state
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        if ctx.master:
            copies = [w.to(leaves[0].dtype) for w in leaves[1:7]]
            leaves_bf = [leaves[0], *copies, *leaves[7:]]
        else:
            leaves_bf = leaves
        y, ab8, tri, xn, ro, w1 = _fused_bidir_fp8_fwd(leaves_bf, mask, ds, state)
        ctx.save_for_backward(*args, ab8, tri, xn, ro, w1, *leaves_bf[1:7])
        return y

    @staticmethod
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        leaves = [vals[0], *vals[18:24], *vals[7:11]]
        saved = vals[13:18]
        grads = _fused_bidir_fp8_bwd(leaves, vals[11], vals[12], saved, dy, ctx.state, fp32_dw=ctx.master)
        grads = [g.to(t.dtype) for g, t in zip(grads, vals[:11], strict=True)]
        return (None, *grads, None, None)


def call_fused_bidir_fp8(mod, pair: torch.Tensor, mask: torch.Tensor, ds: torch.Tensor, state: BidirFP8State) -> torch.Tensor:
    leaves = (
        pair,
        mod.to_left.weight,
        mod.to_left_gate.weight,
        mod.to_right.weight,
        mod.to_right_gate.weight,
        mod.to_gate.weight,
        mod.to_out.weight,
        mod.ln_pair.weight,
        mod.ln_pair.bias,
        mod.ln_out.weight,
        mod.ln_out.bias,
    )
    return _FusedBidirFP8Fn.apply(state, *leaves, mask, ds)


# ======================================================================================
# 5. CLI Verification, Sanitizer, FP64 Accuracy & Interleaved A/B CUDA-Graph Benchmark
# ======================================================================================
def _make_module_and_inputs(L: int, seed: int, device="cuda"):
    from foldjet_engine.modules.triangle import BidirectionalTriangleMultiplication

    torch.manual_seed(seed)
    mod = BidirectionalTriangleMultiplication(d_pair=128, d_hidden=128, p_drop=0.0, backend="cuda").to(device)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "ln_" in name:
                if name.endswith("weight"):
                    p.copy_(1.0 + 0.1 * torch.randn_like(p))
                else:
                    p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (1.0 / (p.shape[-1] ** 0.5)))
    mod = mod.to(torch.bfloat16)
    for m in (mod.ln_pair, mod.ln_out):
        m.weight.data = m.weight.data.float()
        m.bias.data = m.bias.data.float()
    pair = torch.randn(1, L, L, 128, dtype=torch.bfloat16, device=device)
    mask = torch.ones(1, L, dtype=torch.bool, device=device)
    mask[0, -max(1, L // 8) :] = False
    dy = torch.randn_like(pair)
    ds = torch.ones(1, L, 128, dtype=torch.bfloat16, device=device)
    return mod, pair, mask, dy, ds


def cmd_ptxas():
    print("=== ptxas -v audit ===")
    _, _, _, k1_cubin = k1_bidir_fp8_kernel(save_xn=True, save_stats=False, bal=True, mt=0)
    k1_log = k1_cubin.with_suffix(".ptxas.log").read_text()
    print("--- k1self_bidir_fp8.cu ---")
    for line in k1_log.splitlines():
        if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack")):
            print(" ", line.strip())
    for L in (384, 768):
        _, _, _, _, b1_cubin = b1_bidir_fp8_build(count=132, length=L, master=False)
        b1_log = b1_cubin.with_suffix(".ptxas.log").read_text()
        print(f"--- b1_split_bidir_fp8.cu (L={L}) ---")
        for line in b1_log.splitlines():
            if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack")):
                print(" ", line.strip())


def cmd_unit(L: int = 384):
    """Run K1 FP8, TMA transpose, B1 FP8, and scale update for compute-sanitizer and bit-exact verification."""
    mod, pair, mask, dy, ds = _make_module_and_inputs(L, seed=0)
    state = BidirFP8State.create(pair.device, headroom=1.25, fast_accum=True)

    wq = (mod.to_left.weight, mod.to_left_gate.weight, mod.to_right.weight, mod.to_right_gate.weight)
    ab_ref, xn_ref = K1V2.front_bidir(pair, mask[0], mod.ln_pair.weight, mod.ln_pair.bias, wq=wq, save_xn=True)
    for i, sl in enumerate((slice(0, 128), slice(128, 256), slice(256, 384), slice(384, 512))):
        am = ab_ref[sl].abs().amax().float().clamp_min(1e-12)
        s = (am * 1.25 / 448.0).clamp_min(1e-9)
        state.scale[i, 0] = s
        state.inv_scale[i] = 1.0 / s
    ab8, xn = front_bidir_fp8(
        pair, mask[0], mod.ln_pair.weight, mod.ln_pair.bias, wq=wq, inv_scale=state.inv_scale[:4], amax=state.amax[:4], save_xn=True
    )
    in_t = transpose_e4m3_tma(ab8, 128, 384, 256)
    torch.cuda.synchronize()
    assert torch.equal(in_t[:128], ab8[128:256].transpose(1, 2)), "TMA transpose li mismatch!"
    assert torch.equal(in_t[128:], ab8[384:].transpose(1, 2)), "TMA transpose ri mismatch!"
    xn_err = (xn.float() - xn_ref.float()).abs().max().item()
    assert xn_err == 0.0, f"xn mismatch: {xn_err}"
    print(f"[UNIT L={L}] K1 FP8 + TMA Transpose PASS: xn_err=0.0, in_t == ab8.T exact")

    leaves = (
        pair, mod.to_left.weight, mod.to_left_gate.weight, mod.to_right.weight, mod.to_right_gate.weight,
        mod.to_gate.weight, mod.to_out.weight, mod.ln_pair.weight, mod.ln_pair.bias, mod.ln_out.weight, mod.ln_out.bias,
    )
    d = HT._data(leaves, mask[0], ds[0], for_backward=True)
    tri = torch.randn(256, L, L, dtype=torch.bfloat16, device=pair.device)
    _, s_out = O.output(d, tri, ln=2, stats=2, method=-1)
    ro = s_out["ro"]
    b1_ref = B1V2.Plan(dict(d, x=xn.reshape_as(pair)), dy, tri, ro)
    dg_ref, dwg_ref, dt_ref, dgo_ref, dbo_ref, dwp_ref = b1_ref()
    for i, sl in enumerate((slice(0, 128), slice(128, 256))):
        am = dt_ref[sl].abs().amax().float().clamp_min(1e-12)
        s = (am * 1.25 / 448.0).clamp_min(1e-9)
        state.scale[4 + i, 0] = s
        state.inv_scale[4 + i] = 1.0 / s
    b1_fp8 = B1FP8Plan(dict(d, x=xn.reshape_as(pair)), dy, tri, ro, state.inv_scale[4:6], state.amax[4:6])
    dg, dwg, dt8, dgo, dbo, dwp = b1_fp8()
    dt8t = transpose_e4m3_tma(dt8, 0, 128, 256)
    update_scales_inplace(state.amax, state.scale, state.inv_scale, state.sat, headroom=1.25, length=L)
    torch.cuda.synchronize()
    assert torch.equal(dt8t, dt8.transpose(1, 2)), "TMA transpose dt8 mismatch!"
    assert torch.equal(dg, dg_ref), "dg mismatch!"
    assert torch.equal(dwg, dwg_ref), "dwg mismatch!"
    assert torch.equal(dwp, dwp_ref), "dwp mismatch!"
    assert torch.equal(dgo, dgo_ref), "dgo mismatch!"
    assert torch.equal(dbo, dbo_ref), "dbo mismatch!"
    print(f"[UNIT L={L}] B1 FP8 + TMA Transpose PASS: dg/dwg/dwp/dgo/dbo BIT-IDENTICAL to BF16 B1, dt8t == dt8.T exact, sat={state.sat.item()}")


def _fp64_oracle(mod_bf16, pair_bf16, mask, dy_bf16):
    from foldjet_engine.modules.triangle import BidirectionalTriangleMultiplication

    mod64 = BidirectionalTriangleMultiplication(d_pair=128, d_hidden=128, p_drop=0.0, backend="pytorch").to(pair_bf16.device)
    with torch.no_grad():
        for (n64, p64), (n16, p16) in zip(mod64.named_parameters(), mod_bf16.named_parameters(), strict=True):
            assert n64 == n16
            p64.data = p16.data.double().clone()
    mod64.train()
    x64 = pair_bf16.double().detach().requires_grad_(True)
    y64 = mod64(x64, mask=mask, dropout_p=0.0)
    y64.backward(dy_bf16.double())
    grads64 = {n: p.grad.detach() for n, p in mod64.named_parameters()}
    return y64.detach(), x64.grad.detach(), grads64


def cmd_accuracy():
    print("=== FP64 Oracle Accuracy (Strict Contract: upd_rms<=4.0%, dz_rms<=3.5%, max_grad<=4.5%, sat=0) ===")
    for L in (384, 768):
        for seed in (0, 7):
            mod, pair, mask, dy, ds = _make_module_and_inputs(L, seed=seed)
            y64, dx64, grads64 = _fp64_oracle(mod, pair, mask, dy)
            upd64 = y64 - pair.double()

            mod.zero_grad(set_to_none=True)
            xb = pair.detach().clone().requires_grad_(True)
            yb = mod(xb, mask=mask, dropout_p=0.0)
            yb.backward(dy)
            torch.cuda.synchronize()
            b_upd = ((yb.double() - y64).pow(2).mean().sqrt() / upd64.pow(2).mean().sqrt()).item() * 100.0
            b_dz = ((xb.grad.double() - dx64).pow(2).mean().sqrt() / dx64.pow(2).mean().sqrt()).item() * 100.0
            b_g = {n: ((p.grad.double() - grads64[n]).pow(2).mean().sqrt() / grads64[n].pow(2).mean().sqrt().clamp_min(1e-12)).item() * 100.0 for n, p in mod.named_parameters()}
            b_mgn = max(b_g, key=b_g.get)
            print(f"L={L} BF16 BASELINE seed={seed}: upd_rms={b_upd:.2f}% dz_rms={b_dz:.2f}% max_grad={b_g[b_mgn]:.2f}% ({b_mgn})")

            for fast_accum in (True, False):
                for headroom in (1.25, 1.5):
                    state = BidirFP8State.create(pair.device, headroom=headroom, fast_accum=fast_accum)
                    mod.zero_grad(set_to_none=True)
                    x_w = pair.detach().clone().requires_grad_(True)
                    y_w = call_fused_bidir_fp8(mod, x_w, mask[0], ds[0], state)
                    y_w.backward(dy)
                    state.sat.zero_()

                    mod.zero_grad(set_to_none=True)
                    x_t = pair.detach().clone().requires_grad_(True)
                    y_t = call_fused_bidir_fp8(mod, x_t, mask[0], ds[0], state)
                    y_t.backward(dy)
                    torch.cuda.synchronize()

                    upd_rms = ((y_t.double() - y64).pow(2).mean().sqrt() / upd64.pow(2).mean().sqrt()).item() * 100.0
                    dz_rms = ((x_t.grad.double() - dx64).pow(2).mean().sqrt() / dx64.pow(2).mean().sqrt()).item() * 100.0
                    g_errs = {n: ((p.grad.double() - grads64[n]).pow(2).mean().sqrt() / grads64[n].pow(2).mean().sqrt().clamp_min(1e-12)).item() * 100.0 for n, p in mod.named_parameters()}
                    max_g_name = max(g_errs, key=g_errs.get)
                    max_g = g_errs[max_g_name]
                    sat = int(state.sat.item())
                    ok = upd_rms <= 4.0 and dz_rms <= 3.5 and max_g <= 4.5 and sat == 0
                    status = "PASS" if ok else "FAIL"
                    print(
                        f"L={L} fa={int(fast_accum)} hr={headroom:4.2f} seed={seed}: "
                        f"upd_rms={upd_rms:.2f}% dz_rms={dz_rms:.2f}% max_grad={max_g:.2f}% ({max_g_name}) sat={sat} [{status}]"
                    )


def cmd_bench(fast_accum: bool = True, headroom: float = 1.25):
    print(f"=== Interleaved A/B CUDA-Graph Cold-L2 Benchmark (fast_accum={fast_accum}, headroom={headroom}) ===")
    if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
        torch.autograd.graph.set_override_stale_capture_stream(True)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    def time_graph(g, reps=25):
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2], ts[len(ts) // 4], ts[(3 * len(ts)) // 4]

    def time_op(fn, reps=20):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2]

    for L in (384, 768):
        mod, pair, mask, dy, ds = _make_module_and_inputs(L, seed=0)
        state = BidirFP8State.create(pair.device, headroom=headroom, fast_accum=fast_accum)

        # Component micro-timings (cold-L2)
        wq = (mod.to_left.weight, mod.to_left_gate.weight, mod.to_right.weight, mod.to_right_gate.weight)
        t_k1_bf = time_op(lambda: K1V2.front_bidir(pair, mask[0], mod.ln_pair.weight, mod.ln_pair.bias, wq=wq, save_xn=True))
        t_k1_fp = time_op(lambda: front_bidir_fp8(pair, mask[0], mod.ln_pair.weight, mod.ln_pair.bias, wq=wq, inv_scale=state.inv_scale[:4], amax=state.amax[:4], save_xn=True))
        ab8_tmp = torch.empty((512, L, L), dtype=torch.float8_e4m3fn, device=pair.device)
        t_tr_256 = time_op(lambda: transpose_e4m3_tma(ab8_tmp, 128, 384, 256))

        # Warmup both arms eagerly
        for _ in range(3):
            mod.zero_grad(set_to_none=True)
            x0 = pair.detach().clone().requires_grad_(True)
            y0 = mod(x0, mask=mask, dropout_p=0.0)
            y0.backward(dy)

            mod.zero_grad(set_to_none=True)
            x1 = pair.detach().clone().requires_grad_(True)
            y1 = call_fused_bidir_fp8(mod, x1, mask[0], ds[0], state)
            y1.backward(dy)
        torch.cuda.synchronize()

        x_bf = pair.detach().clone().requires_grad_(True)
        g_bf_fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bf_fwd):
            y_bf = mod(x_bf, mask=mask, dropout_p=0.0)

        g_bf_tot = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bf_tot):
            x_bf2 = pair.detach().clone().requires_grad_(True)
            y_bf2 = mod(x_bf2, mask=mask, dropout_p=0.0)
            y_bf2.backward(dy)

        x_fp = pair.detach().clone().requires_grad_(True)
        g_fp_fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fp_fwd):
            y_fp = call_fused_bidir_fp8(mod, x_fp, mask[0], ds[0], state)

        g_fp_tot = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fp_tot):
            x_fp2 = pair.detach().clone().requires_grad_(True)
            y_fp2 = call_fused_bidir_fp8(mod, x_fp2, mask[0], ds[0], state)
            y_fp2.backward(dy)

        bf_fwd_r, fp_fwd_r, bf_tot_r, fp_tot_r = [], [], [], []
        for r in range(6):
            if r % 2 == 0:
                bf_fwd_r.append(time_graph(g_bf_fwd)[0])
                fp_fwd_r.append(time_graph(g_fp_fwd)[0])
                bf_tot_r.append(time_graph(g_bf_tot)[0])
                fp_tot_r.append(time_graph(g_fp_tot)[0])
            else:
                fp_fwd_r.append(time_graph(g_fp_fwd)[0])
                bf_fwd_r.append(time_graph(g_bf_fwd)[0])
                fp_tot_r.append(time_graph(g_fp_tot)[0])
                bf_tot_r.append(time_graph(g_bf_tot)[0])

        med = lambda a: sorted(a)[len(a) // 2]
        bf_f, fp_f = med(bf_fwd_r), med(fp_fwd_r)
        bf_t, fp_t = med(bf_tot_r), med(fp_tot_r)
        bf_b, fp_b = bf_t - bf_f, fp_t - fp_f
        print(f"L={L}: [K1 BF16={t_k1_bf:.1f}us -> FP8={t_k1_fp:.1f}us ({t_k1_fp-t_k1_bf:+.1f}us) | TMA-Tr256={t_tr_256:.1f}us]")
        print(f"  BF16     : Fwd={bf_f:7.1f} us | Bwd={bf_b:7.1f} us | Total={bf_t:7.1f} us")
        print(f"  Fused-FP8: Fwd={fp_f:7.1f} us | Bwd={fp_b:7.1f} us | Total={fp_t:7.1f} us")
        print(
            f"  Speedup  : Fwd={bf_f/fp_f:.3f}x ({fp_f-bf_f:+.1f} us) | "
            f"Bwd={bf_b/fp_b:.3f}x ({fp_b-bf_b:+.1f} us) | "
            f"Total={bf_t/fp_t:.3f}x ({fp_t-bf_t:+.1f} us)"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptxas", action="store_true")
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--unit-l", type=int, default=384)
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--fast-accum", type=int, default=1)
    ap.add_argument("--headroom", type=float, default=1.25)
    args = ap.parse_args()
    if args.ptxas:
        cmd_ptxas()
    if args.unit:
        cmd_unit(args.unit_l)
    if args.accuracy:
        cmd_accuracy()
    if args.bench:
        cmd_bench(fast_accum=bool(args.fast_accum), headroom=args.headroom)
