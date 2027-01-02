"""Next-generation H100 (sm_90a) fused b1_dxngate + Ringless b7_v4 backward pair (D=128, pure BF16).

Eliminates:
  - 151 MB dg HBM write + 302 MB Phase B reads in b1 (single-phase register-resident dwg + dxn_gate)
  - 151 MB dg HBM read + W_g GEMM + 151 MB cudaMemset(dxn_buf) in b7
  - 2.7 GB global ring + xring L2 thrashing in b7_bidir_v2
  - pack_into w1 weight copy (b7_v4_main reads row-major W_l/W_lg/W_r/W_rg directly)

Standalone CLI:
  python h100_b1_b7_v4.py --mode ptxas
  python h100_b1_b7_v4.py --mode sanitize --L 384
  python h100_b1_b7_v4.py --mode verify
  python h100_b1_b7_v4.py --mode bench --L 384 768
  python h100_b1_b7_v4.py --mode ncu --L 768
"""

import argparse
import ctypes
import math
import re
import statistics
import sys

import torch
import torch.nn.functional as F

from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T

_B1_COUNTS_CACHE: dict[tuple[int, int], torch.Tensor] = {}

SMEM_B1_DXNGATE = 219264
SMEM_B7_V4_MAIN = 229888
B7_V4_REPS = 33
B7_V4_LN_CTAS = 528


def _persistent_b1_counts(device) -> torch.Tensor:
    dev = device.index if device.index is not None else torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev, stream)
    buf = _B1_COUNTS_CACHE.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(2, device=device, dtype=torch.int32)
        buf = torch.zeros(2, device=device, dtype=torch.int32)
        _B1_COUNTS_CACHE[key] = buf
    return buf


@T.device_cache
def build_b1_dxngate(count=132, length=384, batched=False, master=False, dtri_store_c=128, defines=()):
    inc = T._upstream() / "csrc"
    R = T.SOURCES / "b1"
    src = R / "b1_dxngate_bidir.cu"
    defs = dict(
        B1B_UCOUNT=int(count),
        B1B_L=int(length),
        B1B_BATCHED=int(batched),
        MASTER_FP32=int(master),
        B1B_DTRI_STORE_C=int(dtri_store_c),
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
        "-I" + str(R),
    ] + [f"-D{k}={v}" for k, v in defs.items()]
    out = T.compile(src, flags)
    log = out.with_suffix(".ptxas.log").read_text()
    if "C7507" in log:
        raise RuntimeError("Rejected: requested register redistribution was ignored by ptxas")
    u = T.load_unit(str(out), "b1_dxngate_bidir")
    k = u.kernel("b1_dxngate_bidir")
    k.set_max_dynamic_smem(SMEM_B1_DXNGATE)
    red = u.kernel("b1_dxngate_reduce_bidir")
    return k, red, SMEM_B1_DXNGATE, out


@T.device_cache
def build_b7_v4(length=768, token_mask=False, master=False, reps=B7_V4_REPS, ln_ctas=B7_V4_LN_CTAS, defines=()):
    inc = T._upstream() / "csrc"
    R = T.SOURCES / "b7_bidir_v4"
    src = R / "ringless_v4.cu"
    defs = dict(
        B7V4_REPS=int(reps),
        B7V4_STAGES=3,
        B7V4_PROD_REGS=32,
        B7V4_CONS_REGS=232,
        B7V4_TOKEN_MASK=int(token_mask),
        B7V4_N=int(length),
        B7V4_LN_CTAS=int(ln_ctas),
        MASTER_FP32=int(master),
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
    ] + [f"-D{k}={v}" for k, v in defs.items()]
    out = T.compile(src, flags)
    log = out.with_suffix(".ptxas.log").read_text()
    if "C7507" in log:
        raise RuntimeError("Rejected: requested register redistribution was ignored by ptxas")
    u = T.load_unit(str(out), "ringless_v4")
    k_main = u.kernel("b7_v4_main")
    k_main.set_max_dynamic_smem(SMEM_B7_V4_MAIN)
    k_ln = u.kernel("b7_v4_ln_only")
    k_red = u.kernel("b7_v4_reduce")
    return k_main, k_ln, k_red, SMEM_B7_V4_MAIN, out


class B1DxnGatePlan(T.CooperativePlan):
    """Single-phase B1 backward that writes dxn_gate = dg @ W_g directly into dxn_buf."""

    def __init__(self, d, dy, xhat, rstd, dxn_buf=None, count=132, part=2, defines=None):
        if (
            d["n"] % 64
            or d["n"] < 64
            or d["x"].dtype != torch.bfloat16
            or d["x"].numel() % (d["n"] ** 2 * 128)
        ):
            raise ValueError("b1_dxngate_bidir requires BF16 D128 and L a multiple of 64")
        defs = dict(defines or {})
        master = bool(defs.pop("MASTER_FP32", d.get("master_weights", False)))
        dtri_store_c = int(defs.pop("B1B_DTRI_STORE_C", 128))
        allowed_defs = {k: v for k, v in defs.items() if k.startswith("B1B_")}
        self.count = count
        self.part = part
        self.d = d
        self.threads = 256
        self.dtri_store_c = dtri_store_c
        batched = d["x"].numel() > d["n"] ** 2 * 128
        self.k, self.reduce, self.smem, self.cubin_path = build_b1_dxngate(
            count=count,
            length=d["n"],
            batched=batched,
            master=master,
            dtri_store_c=dtri_store_c,
            defines=tuple(sorted(allowed_defs.items())),
        )
        x = d["x"]
        m = x.numel() // 128
        bf = lambda shape: torch.empty(shape, device=x.device, dtype=x.dtype)
        dw_dtype = torch.float32 if master else x.dtype
        self.dxn_buf = dxn_buf if dxn_buf is not None else bf((m, 128))
        self.dg_scratch = bf((m, 128))
        self.outputs = (
            self.dxn_buf,
            torch.empty((128, 128), device=x.device, dtype=dw_dtype),
            bf((256, m // d["n"], d["n"])),
            torch.empty(256, device=x.device, dtype=torch.float32),
            torch.empty(256, device=x.device, dtype=torch.float32),
            torch.empty((128, 256), device=x.device, dtype=dw_dtype),
        )
        self.partw = torch.empty((count, 49152), device=x.device, dtype=torch.float32)
        self.partln = torch.empty((count, 512), device=x.device, dtype=torch.float32)
        self.counts = _persistent_b1_counts(x.device)
        self.bind(dy, xhat, rstd)

    def bind(self, dy, xhat, rstd):
        self.xhat, self.rstd = xhat, rstd
        d = self.d
        n = d["n"]
        m = d["x"].numel() // 128
        L = T._launch_module()
        self.wpt = d["wp"].t().contiguous()
        self.wgt = d["wt"][4]
        tm = lambda t, box, dims, strides: L.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="128B")
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        dxn_buf, dwg, dt, dgo, dbo, dwp = self.outputs
        maps = [
            row(dy),
            row(d["x"]),
            tm(xhat, [64, 256], [m, 256], [m * 2]),
            L.tensor_map(rstd, [64, 1], dims=[m, 2], strides_bytes=[m * 4], swizzle="none", l2="128B"),
            tm(self.wpt, [64, 64], [128, 256], [256]),
            tm(self.wgt, [64, 64], [128, 128], [256]),
            tm(dt, [64, self.dtri_store_c], [m, 256], [m * 2]),
            row(self.dg_scratch),
            row(dxn_buf),
        ]
        self.p = L.Struct.fixed(
            "h100_b1_dxngate:2",
            [
                *maps,
                d["ds"],
                d["go"],
                d["bo"],
                rstd,
                dwg,
                dwp,
                dgo,
                dbo,
                self.partw,
                self.partln,
                self.counts,
                m,
                n,
                m // 64,
            ],
        )
        self.inputs = (dy, self.wpt, self.wgt, xhat, rstd)


class B7V4Plan:
    """Ringless B7 v4 backward: b7_v4_main (132 CTAs, 2-CTA clusters, TMA reduce.add.bf16) -> b7_v4_ln_only -> PDL b7_v4_reduce."""

    def __init__(self, d, dy, dl, dr, dxn_buf, xn, reps=B7_V4_REPS, ln_ctas=B7_V4_LN_CTAS, pdl=True):
        self.d = d
        self.xn = xn
        self.dxn_buf = dxn_buf
        self.reps = int(reps)
        self.ln_ctas = int(ln_ctas)
        self.pdl = bool(pdl)
        self.token_mask = d["mask"].ndim == 1
        self.master = bool(d.get("master_weights", False))
        self.k_main, self.k_ln, self.k_red, self.smem, self.cubin_path = build_b7_v4(
            length=d["n"],
            token_mask=self.token_mask,
            master=self.master,
            reps=self.reps,
            ln_ctas=self.ln_ctas,
        )
        x = d["x"]
        m = x.numel() // 128
        self.dx = torch.empty((m, 128), device=x.device, dtype=x.dtype)
        dw_dtype = torch.float32 if self.master else x.dtype
        self.dw = torch.empty((4, 128, 256), device=x.device, dtype=dw_dtype)
        self.dgam = torch.empty(128, device=x.device, dtype=torch.float32)
        self.dbeta = torch.empty(128, device=x.device, dtype=torch.float32)
        self.partw = torch.empty((self.reps, 131072), device=x.device, dtype=torch.float32)
        self.partln = torch.empty((self.ln_ctas, 256), device=x.device, dtype=torch.float32)
        self.mask = d["mask"] if self.token_mask else d["mask"].bfloat16().reshape(-1)
        self.outputs = (self.dx, *self.dw.unbind(), self.dgam, self.dbeta)
        self.bind(dl, dr, dxn_buf, dy, xn)

    def bind(self, dl, dr, dxn_buf, dy, xn=None):
        if xn is not None:
            self.xn = xn
        self.dxn_buf = dxn_buf
        d = self.d
        m = d["x"].numel() // 128
        L = T._launch_module()
        tm = lambda t, box, dims, strides: L.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="256B")
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        lv = d["leaves"]
        # Ensure row-major contiguous [256, 128] weights (zero-copy when already contiguous)
        self.ws = [w.contiguous() for w in lv[1:5]]
        self.main_p = L.Struct.fixed(
            "h100_b7_v4_main:1",
            [
                row(self.xn),
                tm(dl, [64, 64], [m, 256], [m * 2]),
                tm(dr, [64, 64], [m, 256], [m * 2]),
                *(tm(w, [64, 64], [128, 256], [256]) for w in self.ws),
                row(self.dxn_buf),
                self.mask,
                self.partw,
                m,
                m // 64,
            ],
        )
        self.ln_p = L.Struct.fixed(
            "h100_b7_v4_ln:1",
            [
                self.dxn_buf,
                d["x"],
                dy,
                d["gi"],
                self.dx,
                self.partln,
                m,
            ],
        )
        self.red_p = L.Struct.fixed(
            "h100_b7_v4_red:1",
            [
                self.partw,
                self.partln,
                self.dw,
                self.dgam,
                self.dbeta,
                self.ln_ctas,
            ],
        )
        self.inputs = (dl, dr, dxn_buf, dy, self.xn, *self.ws)

    def launch_main(self):
        self.k_main.launch((self.reps * 4, 1, 1), (384, 1, 1), [self.main_p], smem=self.smem)

    def launch_ln_and_reduce(self):
        self.k_ln.launch((self.ln_ctas, 1, 1), (256, 1, 1), [self.ln_p], smem=0)
        self.k_red.launch((516, 1, 1), (64, 1, 1), [self.red_p], smem=0, pdl=self.pdl)

    def __call__(self):
        self.launch_main()
        self.launch_ln_and_reduce()
        return self.outputs


# ============================================================================
# Synthetic problem builder + FP64 reference oracle
# ============================================================================
def _make_problem(L: int, seed: int, token_mask: bool, master: bool, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    D = 128
    C = 256
    x = torch.randn((1, L, L, D), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    wl = torch.randn((C, D), device=device, dtype=torch.bfloat16, generator=g) * (1.0 / math.sqrt(D))
    wlg = torch.randn((C, D), device=device, dtype=torch.bfloat16, generator=g) * (1.0 / math.sqrt(D))
    wr = torch.randn((C, D), device=device, dtype=torch.bfloat16, generator=g) * (1.0 / math.sqrt(D))
    wrg = torch.randn((C, D), device=device, dtype=torch.bfloat16, generator=g) * (1.0 / math.sqrt(D))
    wg = torch.randn((D, D), device=device, dtype=torch.bfloat16, generator=g) * (1.0 / math.sqrt(D))
    wp = torch.randn((D, C), device=device, dtype=torch.bfloat16, generator=g) * (1.0 / math.sqrt(C))
    gi = torch.ones(D, device=device, dtype=torch.float32) + 0.1 * torch.randn(D, device=device, dtype=torch.float32, generator=g)
    bi = 0.1 * torch.randn(D, device=device, dtype=torch.float32, generator=g)
    go = torch.ones(C, device=device, dtype=torch.float32) + 0.1 * torch.randn(C, device=device, dtype=torch.float32, generator=g)
    bo = 0.1 * torch.randn(C, device=device, dtype=torch.float32, generator=g)

    if token_mask:
        mask = (torch.rand((L,), device=device, generator=g) > 0.1).to(torch.uint8)
    else:
        mask = (torch.rand((L, L), device=device, generator=g) > 0.1).to(torch.bfloat16)

    # Row-wise dropout scale [L, 128] bf16 (matches TriMul training dropout)
    keep = (torch.rand((L, D), device=device, generator=g) > 0.15).to(torch.bfloat16)
    ds = (keep * (1.0 / 0.85)).to(torch.bfloat16)

    dy = torch.randn((1, L, L, D), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    tri = torch.randn((C, L, L), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    dl = torch.randn((C, L, L), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    dr = torch.randn((C, L, L), device=device, dtype=torch.bfloat16, generator=g) * 0.5

    # Compute xn and tri LN stats (mu, rstd) cleanly in FP32
    x_f = x.view(-1, D).float()
    xn = F.layer_norm(x_f, (D,), gi, bi, eps=1e-5).to(torch.bfloat16).view_as(x)

    tri_m = tri.float().permute(1, 2, 0).reshape(-1, C)  # [M, 256]
    mu_o = tri_m.mean(dim=-1)
    var_o = ((tri_m - mu_o.unsqueeze(-1)) ** 2).mean(dim=-1)
    rstd_o = torch.rsqrt(var_o + 1e-5)
    # stats layout expected by B1: [2, M] -> row 0 = rstd, row 1 = mu
    stats = torch.cat([rstd_o, mu_o], dim=0).contiguous()

    leaves = [x, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo]
    w1 = x.new_empty((1024, D))
    T.pack_into(w1, wl, wlg, wr, wrg)
    wt = [None, None, None, None, wg.t().contiguous()]
    d = dict(
        n=L,
        x=x,
        leaves=leaves,
        mask=mask,
        ds=ds,
        wt=wt,
        wp=wp,
        gi=gi,
        bi=bi,
        go=go,
        bo=bo,
        w1=w1,
        master_weights=master,
    )
    return d, dy, tri, stats, xn, dl, dr


def _fp64_oracle(d, dy, tri, xn, dl, dr):
    """Exact FP64 autograd reference for B1 + B7 combined (treating tri, dl, dr as given)."""
    L = d["n"]
    M = L * L
    x_raw, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = d["leaves"]
    x64 = x_raw.view(M, 128).double().detach().requires_grad_(True)
    wl64 = wl.double().detach().requires_grad_(True)
    wlg64 = wlg.double().detach().requires_grad_(True)
    wr64 = wr.double().detach().requires_grad_(True)
    wrg64 = wrg.double().detach().requires_grad_(True)
    wg64 = wg.double().detach().requires_grad_(True)
    wp64 = wp.double().detach().requires_grad_(True)
    gi64 = gi.double().detach().requires_grad_(True)
    bi64 = bi.double().detach().requires_grad_(True)
    go64 = go.double().detach().requires_grad_(True)
    bo64 = bo.double().detach().requires_grad_(True)
    tri64 = tri.double().permute(1, 2, 0).reshape(M, 256).detach().requires_grad_(True)

    # Input LN
    xn64 = F.layer_norm(x64, (128,), gi64, bi64, eps=1e-5)

    # Pair mask [M, 1]
    if d["mask"].ndim == 1:
        tk = d["mask"].bool()
        pm = (tk[:, None] & tk[None, :]).reshape(M, 1).double()
    else:
        pm = d["mask"].double().reshape(M, 1)

    # Front projections (left & right)
    left64 = (xn64 @ wl64.t()) * torch.sigmoid(xn64 @ wlg64.t()) * pm
    right64 = (xn64 @ wr64.t()) * torch.sigmoid(xn64 @ wrg64.t()) * pm

    # Output LN + proj + gate + dropout + residual
    norm64 = F.layer_norm(tri64, (256,), go64, bo64, eps=1e-5)
    proj64 = norm64 @ wp64.t()
    gate64 = torch.sigmoid(xn64 @ wg64.t())
    ds64 = d["ds"].double().unsqueeze(0).expand(L, L, 128).reshape(M, 128)
    y64 = x64 + proj64 * gate64 * ds64

    dy64 = dy.view(M, 128).double()
    dl64 = dl.double().permute(1, 2, 0).reshape(M, 256)
    dr64 = dr.double().permute(1, 2, 0).reshape(M, 256)

    loss = (y64 * dy64).sum() + (left64 * dl64).sum() + (right64 * dr64).sum()
    grads = torch.autograd.grad(
        loss,
        [x64, wl64, wlg64, wr64, wrg64, wg64, wp64, gi64, bi64, go64, bo64, tri64],
    )
    dx, dwl, dwlg, dwr, dwrg, dwg, dwp, dgi, dbi, dgo, dbo, dtri = grads
    # Match kernel output layouts:
    # dwg: [128, 128] = dwg^T, dwp: [128, 256], dw*: [128, 256] = dw^T, dtri: [256, L, L]
    return dict(
        dx=dx,
        dwl=dwl.t(),
        dwlg=dwlg.t(),
        dwr=dwr.t(),
        dwrg=dwrg.t(),
        dwg=dwg.t(),
        dwp=dwp,
        dgi=dgi,
        dbi=dbi,
        dgo=dgo,
        dbo=dbo,
        dtri=dtri.reshape(L, L, 256).permute(2, 0, 1),
    )


def _rel_l2(a: torch.Tensor, ref: torch.Tensor) -> float:
    af = a.double()
    rf = ref.double()
    denom = rf.norm().item()
    if denom == 0.0:
        return (af - rf).abs().max().item()
    return (af - rf).norm().item() / denom


def _print_ptxas_stats():
    for name, path in [
        ("b1_dxngate_bidir (L=384)", build_b1_dxngate(length=384)[3]),
        ("b1_dxngate_bidir (L=768)", build_b1_dxngate(length=768)[3]),
        ("ringless_v4 (L=384)", build_b7_v4(length=384)[4]),
        ("ringless_v4 (L=768)", build_b7_v4(length=768)[4]),
    ]:
        log = path.with_suffix(".ptxas.log").read_text()
        print(f"=== ptxas -v: {name} ===")
        for line in log.splitlines():
            if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack frame")):
                print(" ", line.strip())


def _run_verify():
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b1_v2 as B1V2
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b7_v2 as B7V2

    cases = [
        (384, 0, True, False),
        (384, 7, False, True),
        (768, 0, True, False),
        (768, 7, False, True),
    ]
    print(f"{'Case':<26} {'Path':<10} {'dx':>8} {'dtri':>8} {'dwl':>8} {'dwlg':>8} {'dwr':>8} {'dwrg':>8} {'dwg':>8} {'dwp':>8} {'dgi':>8} {'dbi':>8} {'dgo':>8} {'dbo':>8}")
    print("-" * 140)
    all_ok = True
    for L, seed, tok, master in cases:
        d, dy, tri, stats, xn, dl, dr = _make_problem(L, seed, tok, master)
        ref = _fp64_oracle(d, dy, tri, xn, dl, dr)

        # Baseline (b1_v2 + b7_v2)
        b1_v2 = B1V2.Plan(dict(d, x=xn), dy, tri, stats, defines={"MASTER_FP32": int(master)})
        dg_v2, dwg_v2, dt_v2, dgo_v2, dbo_v2, dwp_v2 = b1_v2()
        b7_v2 = B7V2.Plan(d, dy, dl, dr, dg_v2, xn=xn)
        dx_v2, dwl_v2, dwlg_v2, dwr_v2, dwrg_v2, dgi_v2, dbi_v2 = b7_v2()
        torch.cuda.synchronize()
        res_v2 = dict(dx=dx_v2, dtri=dt_v2, dwl=dwl_v2, dwlg=dwlg_v2, dwr=dwr_v2, dwrg=dwrg_v2, dwg=dwg_v2, dwp=dwp_v2, dgi=dgi_v2, dbi=dbi_v2, dgo=dgo_v2, dbo=dbo_v2)

        # New (b1_dxngate + b7_v4)
        b1_v4 = B1DxnGatePlan(dict(d, x=xn), dy, tri, stats, defines={"MASTER_FP32": int(master)})
        dxn_buf, dwg_v4, dt_v4, dgo_v4, dbo_v4, dwp_v4 = b1_v4()
        b7_v4 = B7V4Plan(d, dy, dl, dr, dxn_buf, xn=xn)
        dx_v4, dwl_v4, dwlg_v4, dwr_v4, dwrg_v4, dgi_v4, dbi_v4 = b7_v4()
        torch.cuda.synchronize()
        res_v4 = dict(dx=dx_v4, dtri=dt_v4, dwl=dwl_v4, dwlg=dwlg_v4, dwr=dwr_v4, dwrg=dwrg_v4, dwg=dwg_v4, dwp=dwp_v4, dgi=dgi_v4, dbi=dbi_v4, dgo=dgo_v4, dbo=dbo_v4)

        keys = ["dx", "dtri", "dwl", "dwlg", "dwr", "dwrg", "dwg", "dwp", "dgi", "dbi", "dgo", "dbo"]
        tag = f"L={L} s={seed} {'tok' if tok else 'pair'} {'fp32' if master else 'bf16'}"
        errs_v2 = {k: _rel_l2(res_v2[k], ref[k]) for k in keys}
        errs_v4 = {k: _rel_l2(res_v4[k], ref[k]) for k in keys}
        print(f"{tag:<26} {'v2':<10} " + " ".join(f"{errs_v2[k]:8.5f}" for k in keys))
        print(f"{'':<26} {'v4':<10} " + " ".join(f"{errs_v4[k]:8.5f}" for k in keys))
        for k in keys:
            if not math.isfinite(errs_v4[k]) or errs_v4[k] > max(errs_v2[k] * 2.0, 0.02):
                print(f"  [FAIL] {tag} {k}: v4={errs_v4[k]:.6f} vs v2={errs_v2[k]:.6f}")
                all_ok = False
    if not all_ok:
        sys.exit(1)
    print("ALL FP64 ORACLE CHECKS PASSED!")


def _run_sanitize(L: int):
    d, dy, tri, stats, xn, dl, dr = _make_problem(L, seed=0, token_mask=True, master=False)
    b1 = B1DxnGatePlan(dict(d, x=xn), dy, tri, stats)
    dxn_buf, *_ = b1()
    b7 = B7V4Plan(d, dy, dl, dr, dxn_buf, xn=xn)
    b7()
    torch.cuda.synchronize()
    print(f"Sanitize run complete at L={L}")


def _capture_graph(fn):
    # Warmup on capture stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _bench_interleaved(L: int, warmup: int = 10, iters: int = 40):
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b1_v2 as B1V2
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b7_v2 as B7V2

    d, dy, tri, stats, xn, dl, dr = _make_problem(L, seed=0, token_mask=True, master=False)

    b1_v2 = B1V2.Plan(dict(d, x=xn), dy, tri, stats)
    dg_v2 = b1_v2.outputs[0]
    b7_v2 = B7V2.Plan(d, dy, dl, dr, dg_v2, xn=xn)

    b1_v4 = B1DxnGatePlan(dict(d, x=xn), dy, tri, stats)
    dxn_buf = b1_v4.outputs[0]
    b7_v4 = B7V4Plan(d, dy, dl, dr, dxn_buf, xn=xn)

    # Capture CUDA graphs for each component and combined pair
    g_b1_v2 = _capture_graph(lambda: b1_v2())
    g_b7_v2 = _capture_graph(lambda: b7_v2())
    g_pair_v2 = _capture_graph(lambda: (b1_v2(), b7_v2()))

    g_b1_v4 = _capture_graph(lambda: b1_v4())
    g_b7_v4_main = _capture_graph(lambda: b7_v4.launch_main())
    g_b7_v4_tail = _capture_graph(lambda: b7_v4.launch_ln_and_reduce())
    g_b7_v4 = _capture_graph(lambda: b7_v4())
    g_pair_v4 = _capture_graph(lambda: (b1_v4(), b7_v4()))

    # 256 MB L2 flush buffer (Cold-L2)
    l2_flush = torch.empty(64 * 1024 * 1024, device="cuda", dtype=torch.int32)

    def _measure_pair(name_a, ga, name_b, gb):
        ta, tb = [], []
        for i in range(warmup + iters):
            for idx, (g, lst) in enumerate(((ga, ta), (gb, tb))):
                l2_flush.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                g.replay()
                e1.record()
                e1.synchronize()
                if i >= warmup:
                    lst.append(e0.elapsed_time(e1) * 1000.0)
        return ta, tb

    def _fmt(vals):
        med = statistics.median(vals)
        q1, q3 = statistics.quantiles(vals, n=4)[0], statistics.quantiles(vals, n=4)[2]
        return f"{med:7.1f} us [IQR {q1:6.1f}-{q3:6.1f}, min {min(vals):6.1f}, max {max(vals):6.1f}]"

    print(f"\n=== Interleaved A/B Cold-L2 CUDA-Graph Benchmark (L={L}, warmup={warmup}, iters={iters}) ===")
    t_b1_v2, t_b1_v4 = _measure_pair("b1_v2", g_b1_v2, "b1_dxngate", g_b1_v4)
    t_b7_v2, t_b7_v4 = _measure_pair("b7_v2", g_b7_v2, "b7_v4", g_b7_v4)
    t_pair_v2, t_pair_v4 = _measure_pair("pair_v2", g_pair_v2, "pair_v4", g_pair_v4)
    t_main, t_tail = _measure_pair("b7_v4_main", g_b7_v4_main, "b7_v4_ln+red", g_b7_v4_tail)

    print(f"  b1_v2          : {_fmt(t_b1_v2)}")
    print(f"  b1_dxngate     : {_fmt(t_b1_v4)}  (delta: {statistics.median(t_b1_v4) - statistics.median(t_b1_v2):+6.1f} us)")
    print(f"  b7_v2          : {_fmt(t_b7_v2)}")
    print(f"  b7_v4 (total)  : {_fmt(t_b7_v4)}  (delta: {statistics.median(t_b7_v4) - statistics.median(t_b7_v2):+6.1f} us)")
    print(f"    b7_v4_main   : {_fmt(t_main)}")
    print(f"    b7_v4_ln+red : {_fmt(t_tail)}")
    print(f"  PAIR v2 (b1+b7): {_fmt(t_pair_v2)}")
    print(f"  PAIR v4 (b1+b7): {_fmt(t_pair_v4)}  (delta: {statistics.median(t_pair_v4) - statistics.median(t_pair_v2):+6.1f} us)")


def _run_ncu(L: int):
    d, dy, tri, stats, xn, dl, dr = _make_problem(L, seed=0, token_mask=True, master=False)
    b1 = B1DxnGatePlan(dict(d, x=xn), dy, tri, stats)
    dxn_buf = b1.outputs[0]
    b7 = B7V4Plan(d, dy, dl, dr, dxn_buf, xn=xn)
    # 1 warmup + 1 profiled launch
    b1()
    b7()
    torch.cuda.synchronize()
    b1()
    b7()
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ptxas", "sanitize", "verify", "bench", "ncu"], default="verify")
    ap.add_argument("--L", type=int, nargs="+", default=[384, 768])
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()
    if args.mode == "ptxas":
        _print_ptxas_stats()
    elif args.mode == "sanitize":
        _run_sanitize(args.L[0])
    elif args.mode == "verify":
        _run_verify()
    elif args.mode == "bench":
        for L in args.L:
            _bench_interleaved(L, iters=args.iters)
    elif args.mode == "ncu":
        _run_ncu(args.L[0])


if __name__ == "__main__":
    main()
