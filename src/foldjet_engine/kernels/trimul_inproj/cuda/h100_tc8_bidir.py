# SPDX-License-Identifier: Apache-2.0
"""Zero-Transpose Hopper (sm_90a) FP8 Contraction (tc8_bidir_sm90) for Bidirectional TriMul.

Eliminates ALL standalone transpose_e4m3_tma_kernel launches (100 us at L=384, 330 us at L=768)
by performing 0-bank-conflict diagonal 64x64 64B-swizzled SMEM transposes on-the-fly inside
warp-specialized m64n192k32 FP8 WGMMA kernels with SMEM-resident B planes/strips.
"""

from __future__ import annotations

import argparse

import torch

from foldjet_engine.kernels._device import num_sms
from . import _h100_bmm as _BMM
from . import _h100_bmm_lt_bidir as _BMM_BIDIR
from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_b7_v2 as B7V2
from . import h100_bidir_fp8_fused as F8
from . import h100_output as O
from . import h100_training as HT

SMEM_L384_K128 = 2 * 3 * 192 * 128 + 4 * 64 * 128 + 2 * (3 * 64 * 64 * 2) + 1024                 # 230,400 B
SMEM_L384_TN   = 2 * 3 * 192 * 128 + 2 * 64 * 128 + 2 * 2 * 4096 + 2 * (3 * 64 * 64 * 2) + 1024  # 230,400 B
SMEM_L768_NT   = 6 * 192 * 128 + 3 * 192 * 128 + 1024                                             # 222,208 B
SMEM_L768_NN   = 6 * 128 * 128 + 5 * 128 * 128 + 3 * 128 * 128 + 1024                             # 230,400 B
SMEM_L768_TN   = 6 * 192 * 128 + 2 * 128 * 128 + 3 * 128 * 128 + 1024                             # 230,400 B

_TC8_FLAGS = (
    "-std=c++17",
    "-O3",
    "-arch=sm_90a",
    "--cubin",
    "-lineinfo",
    "-Xptxas=-v",
)


@T.device_cache
def tc8_bidir_kernels():
    out = T.compile(K.R / "tc8_bidir_sm90.cu", list(_TC8_FLAGS))
    unit = T.load_unit(str(out), "b200style_tc8_bidir_sm90")
    ks = {
        (384, "nt"): unit.kernel("tc8_l384_nt"),
        (384, "nn"): unit.kernel("tc8_l384_nn"),
        (384, "tn"): unit.kernel("tc8_l384_tn"),
        (768, "nt"): unit.kernel("tc8_l768_nt"),
        (768, "nn"): unit.kernel("tc8_l768_nn"),
        (768, "tn"): unit.kernel("tc8_l768_tn"),
    }
    for (L, layout), k in ks.items():
        if L == 384:
            k.set_max_dynamic_smem(SMEM_L384_TN if layout == "tn" else SMEM_L384_K128)
        else:
            k.set_max_dynamic_smem(SMEM_L768_TN if layout == "tn" else (SMEM_L768_NN if layout == "nn" else SMEM_L768_NT))
    return ks, out


def contract_tc8_bidir(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    layout: str,
    *,
    use_cublas_nt_768: bool = True,
    fast_accum: bool = True,
) -> torch.Tensor:
    """Zero-transpose Hopper FP8 contraction on [C, L, L] e4m3 -> [C, L, L] bf16.

    layout:
      - 'nt': C = A @ B^T
      - 'nn': C = A @ B
      - 'tn': C = A^T @ B
    """
    c, l1, l2 = a.shape
    if l1 != l2 or l1 not in (384, 768):
        raise ValueError(f"tc8_bidir_sm90 supports L in (384, 768), got {tuple(a.shape)}")
    L = l1
    if layout == "nt" and L == 768 and use_cublas_nt_768:
        return F8.contract_e4m3_tuned(a, b, out, scale_a, scale_b, fast_accum=fast_accum)

    ks, _ = tc8_bidir_kernels()
    k = ks[(L, layout)]
    Lmod = T._launch_module()
    if L == 384:
        if layout == "nt":
            tm_a = Lmod.tensor_map(a.view(torch.uint8), [128, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            tm_b = Lmod.tensor_map(b.view(torch.uint8), [128, 192, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            smem = SMEM_L384_K128
        elif layout == "nn":
            tm_a = Lmod.tensor_map(a.view(torch.uint8), [128, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            tm_b = Lmod.tensor_map(b.view(torch.uint8), [128, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            smem = SMEM_L384_K128
        else:
            tm_a = Lmod.tensor_map(a.view(torch.uint8), [64, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="64B", l2="128B")
            tm_b = Lmod.tensor_map(b.view(torch.uint8), [128, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            smem = SMEM_L384_TN
        tm_c = Lmod.tensor_map(out, [64, 64, 1], dims=[L, L, c], strides_bytes=[L * 2, L * L * 2], swizzle="128B", l2="128B")
        items = c
        grid_x = c
        threads = 384
    else:
        if layout == "nt":
            tm_a = Lmod.tensor_map(a.view(torch.uint8), [128, 192, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            tm_b = Lmod.tensor_map(b.view(torch.uint8), [128, 192, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            smem = SMEM_L768_NT
            items = 4 * c
            threads = 512
        elif layout == "nn":
            tm_a = Lmod.tensor_map(a.view(torch.uint8), [128, 128, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            tm_b = Lmod.tensor_map(b.view(torch.uint8), [128, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            smem = SMEM_L768_NN
            items = 6 * c
            threads = 384
        else:
            tm_a = Lmod.tensor_map(a.view(torch.uint8), [128, 64, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="128B", l2="128B")
            tm_b = Lmod.tensor_map(b.view(torch.uint8), [64, 128, 1], dims=[L, L, c], strides_bytes=[L, L * L], swizzle="64B", l2="128B")
            smem = SMEM_L768_TN
            items = 4 * c
            threads = 384
        tm_c = Lmod.tensor_map(out, [64, 64, 1], dims=[L, L, c], strides_bytes=[L * 2, L * L * 2], swizzle="128B", l2="128B")
        sms = num_sms(a.device.index)
        grid_x = min(items, sms)

    param = Lmod.Struct([tm_a, tm_b, tm_c, out, scale_a, scale_b, int(items)])
    with T.native_context(a.device):
        k.launch((grid_x, 1, 1), (threads, 1, 1), [param], smem, pdl=False)
    return out


# ======================================================================================
# End-to-End Zero-Transpose FP8 Bidirectional TriMul Forward & Backward
# ======================================================================================
def _zt_bidir_fp8_fwd(leaves, mask, ds, state: F8.BidirFP8State, use_cublas_nt_768: bool = True):
    x = leaves[0]
    n = x.shape[1]
    d = HT._data(leaves, mask, ds)
    ab8, xn = F8.front_bidir_fp8(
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
    # Outgoing: lo @ ro^T (NT)
    contract_tc8_bidir(ab8[:128], ab8[256:384], tri[:128], s_lo, s_ro, "nt", use_cublas_nt_768=use_cublas_nt_768, fast_accum=state.fast_accum)
    # Incoming: li^T @ ri (TN) -- ZERO transpose!
    contract_tc8_bidir(ab8[128:256], ab8[384:], tri[128:], s_li, s_ri, "tn", use_cublas_nt_768=use_cublas_nt_768, fast_accum=state.fast_accum)
    y, s = O.output(d, tri, ln=2, stats=2, method=-1)
    return y, ab8, tri, xn.reshape_as(x), s["ro"], d["w1"]


def _zt_bidir_fp8_bwd(leaves, mask, ds, saved, dy, state: F8.BidirFP8State, fp32_dw: bool = False, use_cublas_nt_768: bool = True):
    x = leaves[0]
    n = x.shape[1]
    ab8, tri, xn, stats, packed = saved
    dy = dy.contiguous()
    d = HT._data(leaves, mask, ds, packed=packed, for_backward=True)
    d["master_weights"] = fp32_dw
    b1 = F8.B1FP8Plan(dict(d, x=xn), dy, tri, stats, state.inv_scale[4:6], state.amax[4:6], master=fp32_dw)
    dg, dwg, dt8, dgo, dbo, dwp = b1()

    dl = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
    dr = torch.empty((256, n, n), dtype=torch.bfloat16, device=x.device)
    s_lo, s_li, s_ro, s_ri = state.scale[0, 0:1], state.scale[1, 0:1], state.scale[2, 0:1], state.scale[3, 0:1]
    s_dto, s_dti = state.scale[4, 0:1], state.scale[5, 0:1]
    fa = state.fast_accum

    # ZERO transpose kernels!
    # dl[128:] = ri @ dti^T (NT)
    contract_tc8_bidir(ab8[384:], dt8[128:], dl[128:], s_ri, s_dti, "nt", use_cublas_nt_768=use_cublas_nt_768, fast_accum=fa)
    # dr[128:] = li @ dti (NN)
    contract_tc8_bidir(ab8[128:256], dt8[128:], dr[128:], s_li, s_dti, "nn", use_cublas_nt_768=use_cublas_nt_768, fast_accum=fa)
    # dl[:128] = dto @ ro (NN)
    contract_tc8_bidir(dt8[:128], ab8[256:384], dl[:128], s_dto, s_ro, "nn", use_cublas_nt_768=use_cublas_nt_768, fast_accum=fa)
    # dr[:128] = dto^T @ lo (TN)
    contract_tc8_bidir(dt8[:128], ab8[:128], dr[:128], s_dto, s_lo, "tn", use_cublas_nt_768=use_cublas_nt_768, fast_accum=fa)

    b7 = B7V2.Plan(d, dy, dl, dr, dg, xn=xn)
    dx, dwl, dwlg, dwr, dwrg, dgi, dbi = b7()

    F8.update_scales_inplace(state.amax, state.scale, state.inv_scale, state.sat, headroom=state.headroom, length=n)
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


class _ZeroTransposeBidirFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, use_cublas_nt_768, *args):
        leaves = list(args[:11])
        mask, ds = args[11:]
        ctx.state = state
        ctx.use_cublas_nt_768 = use_cublas_nt_768
        ctx.master = any(w.dtype == torch.float32 for w in leaves[1:7])
        if ctx.master:
            copies = [w.to(leaves[0].dtype) for w in leaves[1:7]]
            leaves_bf = [leaves[0], *copies, *leaves[7:]]
        else:
            leaves_bf = leaves
        y, ab8, tri, xn, ro, w1 = _zt_bidir_fp8_fwd(leaves_bf, mask, ds, state, use_cublas_nt_768=use_cublas_nt_768)
        ctx.save_for_backward(*args, ab8, tri, xn, ro, w1, *leaves_bf[1:7])
        return y

    @staticmethod
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        leaves = [vals[0], *vals[18:24], *vals[7:11]]
        saved = vals[13:18]
        grads = _zt_bidir_fp8_bwd(
            leaves, vals[11], vals[12], saved, dy, ctx.state, fp32_dw=ctx.master, use_cublas_nt_768=ctx.use_cublas_nt_768
        )
        grads = [g.to(t.dtype) for g, t in zip(grads, vals[:11], strict=True)]
        return (None, None, *grads, None, None)


def call_zt_bidir_fp8(
    mod,
    pair: torch.Tensor,
    mask: torch.Tensor,
    ds: torch.Tensor,
    state: F8.BidirFP8State,
    *,
    use_cublas_nt_768: bool = True,
) -> torch.Tensor:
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
    return _ZeroTransposeBidirFP8Fn.apply(state, use_cublas_nt_768, *leaves, mask, ds)


# ======================================================================================
# Verification Gates: ptxas, unit/sanitizer, FP64 oracle, interleaved A/B benchmark
# ======================================================================================
def cmd_ptxas():
    print("=== ptxas -v audit (tc8_bidir_sm90.cu) ===")
    _, cubin = tc8_bidir_kernels()
    log = cubin.with_suffix(".ptxas.log").read_text()
    for line in log.splitlines():
        if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack")):
            print(" ", line.strip())


def cmd_unit(L: int | None = None):
    Ls = [L] if L is not None else [384, 768]
    for n in Ls:
        for seed in (0, 7):
            torch.manual_seed(seed)
            a_f = torch.randn((128, n, n), device="cuda", dtype=torch.float32) * 0.5
            b_f = torch.randn((128, n, n), device="cuda", dtype=torch.float32) * 0.5
            a8 = a_f.to(torch.float8_e4m3fn)
            b8 = b_f.to(torch.float8_e4m3fn)
            sa = torch.tensor([0.37], device="cuda", dtype=torch.float32)
            sb = torch.tensor([0.61], device="cuda", dtype=torch.float32)
            alpha = (sa * sb).item()
            a64 = a8.to(torch.float64)
            b64 = b8.to(torch.float64)
            for layout in ("nt", "nn", "tn"):
                out = torch.empty((128, n, n), device="cuda", dtype=torch.bfloat16)
                contract_tc8_bidir(a8, b8, out, sa, sb, layout, use_cublas_nt_768=False)
                torch.cuda.synchronize()
                if layout == "nt":
                    ref = torch.bmm(a64, b64.transpose(1, 2)) * alpha
                elif layout == "nn":
                    ref = torch.bmm(a64, b64) * alpha
                else:
                    ref = torch.bmm(a64.transpose(1, 2), b64) * alpha
                diff = out.to(torch.float64) - ref
                rel_rms = (diff.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item() * 100.0
                max_abs = diff.abs().max().item()
                assert rel_rms < 0.5, f"L={n} layout={layout} seed={seed} rel_rms={rel_rms:.4f}% too high!"
                print(f"[UNIT L={n} {layout.upper()} seed={seed}] rel_rms={rel_rms:.4f}% max_abs={max_abs:.4f} PASS")


def cmd_accuracy():
    print("=== FP64 Oracle Accuracy (Zero-Transpose FP8: upd_rms<=4.0%, dz_rms<=3.5%, max_grad<=4.5%, sat=0) ===")
    for L in (384, 768):
        for seed in (0, 7):
            mod, pair, mask, dy, ds = F8._make_module_and_inputs(L, seed=seed)
            y64, dx64, grads64 = F8._fp64_oracle(mod, pair, mask, dy)
            upd64 = y64 - pair.double()

            state = F8.BidirFP8State.create(pair.device, headroom=1.25, fast_accum=True)
            mod.zero_grad(set_to_none=True)
            x_w = pair.detach().clone().requires_grad_(True)
            y_w = call_zt_bidir_fp8(mod, x_w, mask[0], ds[0], state)
            y_w.backward(dy)
            state.sat.zero_()

            mod.zero_grad(set_to_none=True)
            x_t = pair.detach().clone().requires_grad_(True)
            y_t = call_zt_bidir_fp8(mod, x_t, mask[0], ds[0], state)
            y_t.backward(dy)
            torch.cuda.synchronize()

            upd_rms = ((y_t.double() - y64).pow(2).mean().sqrt() / upd64.pow(2).mean().sqrt()).item() * 100.0
            dz_rms = ((x_t.grad.double() - dx64).pow(2).mean().sqrt() / dx64.pow(2).mean().sqrt()).item() * 100.0
            g_errs = {
                n: ((p.grad.double() - grads64[n]).pow(2).mean().sqrt() / grads64[n].pow(2).mean().sqrt().clamp_min(1e-12)).item() * 100.0
                for n, p in mod.named_parameters()
            }
            max_g_name = max(g_errs, key=g_errs.get)
            max_g = g_errs[max_g_name]
            sat = int(state.sat.item())
            ok = upd_rms <= 4.0 and dz_rms <= 3.5 and max_g <= 4.5 and sat == 0
            status = "PASS" if ok else "FAIL"
            print(
                f"L={L} seed={seed}: upd_rms={upd_rms:.2f}% dz_rms={dz_rms:.2f}% "
                f"max_grad={max_g:.2f}% ({max_g_name}) sat={sat} [{status}]"
            )
            assert ok, f"FP64 oracle gate FAILED at L={L} seed={seed}"


def cmd_bench():
    print("=== Interleaved A/B CUDA-Graph Cold-L2 Benchmark (Zero-Transpose tc8_bidir_sm90) ===")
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

    for L in (384, 768):
        print(f"\n--- L = {L} ---")
        # 1) Isolated per-op and 6x contraction comparison
        ab8 = torch.randn((512, L, L), device="cuda", dtype=torch.float32).to(torch.float8_e4m3fn)
        dt8 = torch.randn((256, L, L), device="cuda", dtype=torch.float32).to(torch.float8_e4m3fn)
        ab16 = ab8.to(torch.bfloat16)
        dt16 = dt8.to(torch.bfloat16)
        out_c = torch.empty((128, L, L), device="cuda", dtype=torch.bfloat16)
        tri = torch.empty((256, L, L), device="cuda", dtype=torch.bfloat16)
        dl = torch.empty((256, L, L), device="cuda", dtype=torch.bfloat16)
        dr = torch.empty((256, L, L), device="cuda", dtype=torch.bfloat16)
        scale = torch.ones((6, 4), device="cuda", dtype=torch.float32)
        s0, s1, s2, s3, s4, s5 = [scale[i, 0:1] for i in range(6)]

        # Warmup all isolated ops
        for layout in ("nt", "nn", "tn"):
            contract_tc8_bidir(ab8[:128], ab8[256:384], out_c, s0, s2, layout, use_cublas_nt_768=False)
        F8.contract_e4m3_tuned(ab8[:128], ab8[256:384], out_c, s0, s2, fast_accum=True)
        _BMM.contract(ab16[:128], ab16[256:384].transpose(1, 2), tri[:128], table=_BMM_BIDIR.LT_BIDIR)
        _BMM.contract(ab16[128:256].transpose(1, 2), ab16[384:], tri[128:], table=_BMM_BIDIR.LT_BIDIR)
        torch.cuda.synchronize()

        def cap(fn):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            return g

        g_cublas_nt = cap(lambda: F8.contract_e4m3_tuned(ab8[:128], ab8[256:384], out_c, s0, s2, fast_accum=True))
        g_tc8_nt = cap(lambda: contract_tc8_bidir(ab8[:128], ab8[256:384], out_c, s0, s2, "nt", use_cublas_nt_768=False))
        g_tc8_nn = cap(lambda: contract_tc8_bidir(ab8[128:256], dt8[128:], out_c, s1, s5, "nn", use_cublas_nt_768=False))
        g_tc8_tn = cap(lambda: contract_tc8_bidir(ab8[128:256], ab8[384:], out_c, s1, s3, "tn", use_cublas_nt_768=False))

        t_lt_nt = time_graph(g_cublas_nt)[0]
        t_tc_nt = time_graph(g_tc8_nt)[0]
        t_tc_nn = time_graph(g_tc8_nn)[0]
        t_tc_tn = time_graph(g_tc8_tn)[0]
        print(
            f"  Single-op: cuBLASLt NT={t_lt_nt:6.1f} us | tc8 NT={t_tc_nt:6.1f} us | "
            f"tc8 NN={t_tc_nn:6.1f} us | tc8 TN={t_tc_tn:6.1f} us"
        )
        use_lt_nt_768 = (L == 768) and (t_lt_nt < t_tc_nt)

        def run_6x_bf16():
            _BMM.contract(ab16[:128], ab16[256:384].transpose(1, 2), tri[:128], table=_BMM_BIDIR.LT_BIDIR)
            _BMM.contract(ab16[128:256].transpose(1, 2), ab16[384:], tri[128:], table=_BMM_BIDIR.LT_BIDIR)
            _BMM.contract(ab16[384:], dt16[128:].transpose(1, 2), dl[128:], table=_BMM_BIDIR.LT_BIDIR)
            _BMM.contract(ab16[128:256], dt16[128:], dr[128:], table=_BMM_BIDIR.LT_BIDIR)
            _BMM.contract(dt16[:128], ab16[256:384], dl[:128], table=_BMM_BIDIR.LT_BIDIR)
            _BMM.contract(dt16[:128].transpose(1, 2), ab16[:128], dr[:128], table=_BMM_BIDIR.LT_BIDIR)

        def run_6x_lt_tr():
            F8.contract_e4m3_tuned(ab8[:128], ab8[256:384], tri[:128], s0, s2, fast_accum=True)
            in_t = F8.transpose_e4m3_tma(ab8, 128, 384, 256)
            F8.contract_e4m3_tuned(in_t[:128], in_t[128:], tri[128:], s1, s3, fast_accum=True)
            F8.contract_e4m3_tuned(ab8[384:], dt8[128:], dl[128:], s3, s5, fast_accum=True)
            dt8t = F8.transpose_e4m3_tma(dt8, 0, 128, 256)
            F8.contract_e4m3_tuned(ab8[128:256], dt8t[128:], dr[128:], s1, s5, fast_accum=True)
            out_t = F8.transpose_e4m3_tma(ab8, 0, 256, 256)
            F8.contract_e4m3_tuned(dt8[:128], out_t[128:], dl[:128], s4, s2, fast_accum=True)
            F8.contract_e4m3_tuned(dt8t[:128], out_t[:128], dr[:128], s4, s0, fast_accum=True)

        def run_6x_zt():
            contract_tc8_bidir(ab8[:128], ab8[256:384], tri[:128], s0, s2, "nt", use_cublas_nt_768=use_lt_nt_768)
            contract_tc8_bidir(ab8[128:256], ab8[384:], tri[128:], s1, s3, "tn", use_cublas_nt_768=use_lt_nt_768)
            contract_tc8_bidir(ab8[384:], dt8[128:], dl[128:], s3, s5, "nt", use_cublas_nt_768=use_lt_nt_768)
            contract_tc8_bidir(ab8[128:256], dt8[128:], dr[128:], s1, s5, "nn", use_cublas_nt_768=use_lt_nt_768)
            contract_tc8_bidir(dt8[:128], ab8[256:384], dl[:128], s4, s2, "nn", use_cublas_nt_768=use_lt_nt_768)
            contract_tc8_bidir(dt8[:128], ab8[:128], dr[:128], s4, s0, "tn", use_cublas_nt_768=use_lt_nt_768)

        g_6_bf = cap(run_6x_bf16)
        g_6_lt = cap(run_6x_lt_tr)
        g_6_zt = cap(run_6x_zt)
        r_6_bf, r_6_lt, r_6_zt = [], [], []
        for r in range(6):
            order = [(r_6_bf, g_6_bf), (r_6_lt, g_6_lt), (r_6_zt, g_6_zt)]
            if r % 2 == 1:
                order = list(reversed(order))
            for arr, g in order:
                arr.append(time_graph(g)[0])
        med = lambda a: sorted(a)[len(a) // 2]
        m_6_bf, m_6_lt, m_6_zt = med(r_6_bf), med(r_6_lt), med(r_6_zt)
        print(
            f"  6x Contractions: BF16={m_6_bf:6.1f} us | cuBLASLt+Tr={m_6_lt:6.1f} us | "
            f"ZeroTr-tc8={m_6_zt:6.1f} us ({m_6_zt - m_6_bf:+.1f} us vs BF16, {m_6_zt - m_6_lt:+.1f} us vs LT+Tr)"
        )

        # 2) Full end-to-end BidirectionalTriangleMultiplication Fwd / Bwd / Total
        mod, pair, mask, dy, ds = F8._make_module_and_inputs(L, seed=0)
        state = F8.BidirFP8State.create(pair.device, headroom=1.25, fast_accum=True)
        for _ in range(3):
            mod.zero_grad(set_to_none=True)
            x0 = pair.detach().clone().requires_grad_(True)
            y0 = mod(x0, mask=mask, dropout_p=0.0)
            y0.backward(dy)

            mod.zero_grad(set_to_none=True)
            x1 = pair.detach().clone().requires_grad_(True)
            y1 = call_zt_bidir_fp8(mod, x1, mask[0], ds[0], state, use_cublas_nt_768=use_lt_nt_768)
            y1.backward(dy)
        torch.cuda.synchronize()

        x_bf = pair.detach().clone().requires_grad_(True)
        g_bf_fwd = cap(lambda: mod(x_bf, mask=mask, dropout_p=0.0))

        def bf_tot():
            x = pair.detach().clone().requires_grad_(True)
            y = mod(x, mask=mask, dropout_p=0.0)
            y.backward(dy)

        g_bf_tot = cap(bf_tot)

        x_zt = pair.detach().clone().requires_grad_(True)
        g_zt_fwd = cap(lambda: call_zt_bidir_fp8(mod, x_zt, mask[0], ds[0], state, use_cublas_nt_768=use_lt_nt_768))

        def zt_tot():
            x = pair.detach().clone().requires_grad_(True)
            y = call_zt_bidir_fp8(mod, x, mask[0], ds[0], state, use_cublas_nt_768=use_lt_nt_768)
            y.backward(dy)

        g_zt_tot = cap(zt_tot)

        bf_f_r, zt_f_r, bf_t_r, zt_t_r = [], [], [], []
        for r in range(6):
            if r % 2 == 0:
                bf_f_r.append(time_graph(g_bf_fwd)[0])
                zt_f_r.append(time_graph(g_zt_fwd)[0])
                bf_t_r.append(time_graph(g_bf_tot)[0])
                zt_t_r.append(time_graph(g_zt_tot)[0])
            else:
                zt_f_r.append(time_graph(g_zt_fwd)[0])
                bf_f_r.append(time_graph(g_bf_fwd)[0])
                zt_t_r.append(time_graph(g_zt_tot)[0])
                bf_t_r.append(time_graph(g_bf_tot)[0])
        bf_f, zt_f = med(bf_f_r), med(zt_f_r)
        bf_t, zt_t = med(bf_t_r), med(zt_t_r)
        bf_b, zt_b = bf_t - bf_f, zt_t - zt_f
        print(f"  Full TriMul BF16      : Fwd={bf_f:7.1f} us | Bwd={bf_b:7.1f} us | Total={bf_t:7.1f} us")
        print(f"  Full TriMul ZeroTr-FP8: Fwd={zt_f:7.1f} us | Bwd={zt_b:7.1f} us | Total={zt_t:7.1f} us")
        print(
            f"  Speedup               : Fwd={bf_f/zt_f:.3f}x ({zt_f-bf_f:+.1f} us) | "
            f"Bwd={bf_b/zt_b:.3f}x ({zt_b-bf_b:+.1f} us) | "
            f"Total={bf_t/zt_t:.3f}x ({zt_t-bf_t:+.1f} us)"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptxas", action="store_true")
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--unit-l", type=int, default=None)
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    if args.ptxas:
        cmd_ptxas()
    if args.unit:
        cmd_unit(args.unit_l)
    if args.accuracy:
        cmd_accuracy()
    if args.bench:
        cmd_bench()
