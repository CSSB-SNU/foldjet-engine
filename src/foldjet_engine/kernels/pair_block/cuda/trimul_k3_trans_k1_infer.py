"""Inference-first 3-way Inter-Block Fusion (TriMul Out K3_i + Transition_i + TriMul In K1_{i+1}) for H100 (sm_90a, D=128, BF16).

Provides:
  - Design C (`trimul_k3_trans_infer`): 2-way `K3_i + Transition_i` inference kernel.
  - Design A (`trimul_k3_trans_k1_infer`, variant=1): 3-way 128-token `K3_i + Transition_i + K1_{i+1}`.
  - Design B (`trimul_k3_trans_k1_infer`, variant=2): 3-way 256-token SMEM-batched K1 `K3_i + Transition_i + K1_{i+1}`.
  - CLI verification (FP64 oracle + unfused parity), compute-sanitizer driver, NCU target, and interleaved A/B
    CUDA-Graph Cold-L2 benchmark at L=384 and L=768.
"""

from __future__ import annotations

import argparse
import functools
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

_DIR = Path(__file__).parent
_TA_SRC = Path(__file__).resolve().parents[2] / "triangle_attention" / "cuda" / "h100_sources"


@functools.lru_cache(maxsize=1)
def ext(verbose: bool = False):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="pair_block_trimul_k3_trans_k1_infer_sm90_v1",
        sources=[str(_DIR / "trimul_k3_trans_k1_infer_sm90.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            "--use_fast_math",
            "-DNDEBUG",
            f"-I{_TA_SRC}",
            "-Xptxas=-v",
        ],
        extra_cflags=["-std=c++17"],
        verbose=verbose,
    )


def trimul_k3_trans_infer(
    x: torch.Tensor,
    tri: torch.Tensor,
    wg: torch.Tensor,
    wo: torch.Tensor,
    gi: torch.Tensor,
    bi: torch.Tensor,
    go: torch.Tensor,
    bo: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wst: torch.Tensor,
    tgw: torch.Tensor,
    tgb: torch.Tensor,
    eps_tm: float = 1e-5,
    eps_tr: float = 1e-5,
) -> torch.Tensor:
    return ext().trimul_k3_trans_infer(
        x, tri, wg, wo, gi, bi, go, bo, wa, wb, wst, tgw, tgb, float(eps_tm), float(eps_tr)
    )


def trimul_k3_trans_k1_infer(
    x: torch.Tensor,
    tri: torch.Tensor,
    wg: torch.Tensor,
    wo: torch.Tensor,
    gi: torch.Tensor,
    bi: torch.Tensor,
    go: torch.Tensor,
    bo: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wst: torch.Tensor,
    tgw: torch.Tensor,
    tgb: torch.Tensor,
    wl2: torch.Tensor,
    wlg2: torch.Tensor,
    wr2: torch.Tensor,
    wrg2: torch.Tensor,
    gi2: torch.Tensor,
    bi2: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps_tm: float = 1e-5,
    eps_tr: float = 1e-5,
    eps_tm2: float = 1e-5,
    variant: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, ab = ext().trimul_k3_trans_k1_infer(
        x, tri, wg, wo, gi, bi, go, bo, wa, wb, wst, tgw, tgb,
        wl2, wlg2, wr2, wrg2, gi2, bi2, mask,
        float(eps_tm), float(eps_tr), float(eps_tm2), int(variant),
    )
    return out, ab


# ------------------------------------------------------------------------------------------------- Test & Benchmark Helpers
def _make_inputs(B: int, L: int, seed: int, mask_kind: str = "none"):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    D, H_tm, H_tr = 128, 256, 512
    rows = B * L

    def rand_bf16(shape, scale=0.25):
        return (torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen) * scale).to(torch.bfloat16).contiguous()

    def rand_ln(dim):
        g = (1.0 + 0.1 * torch.randn((dim,), device="cuda", dtype=torch.float32, generator=gen)).contiguous()
        b = (0.05 * torch.randn((dim,), device="cuda", dtype=torch.float32, generator=gen)).contiguous()
        return g, b

    x = rand_bf16((B, L, L, D), scale=0.5)
    tri = rand_bf16((H_tm, rows, L), scale=0.5)
    wg = rand_bf16((D, D), scale=0.1)
    wo = rand_bf16((D, H_tm), scale=0.1)
    gi, bi = rand_ln(D)
    go, bo = rand_ln(H_tm)

    wa = rand_bf16((H_tr, D), scale=0.1)
    wb = rand_bf16((H_tr, D), scale=0.1)
    ws = rand_bf16((D, H_tr), scale=0.1)
    wst = ws.t().contiguous()
    tgw, tgb = rand_ln(D)

    wl2 = rand_bf16((H_tm, D), scale=0.1)
    wlg2 = rand_bf16((H_tm, D), scale=0.1)
    wr2 = rand_bf16((H_tm, D), scale=0.1)
    wrg2 = rand_bf16((H_tm, D), scale=0.1)
    gi2, bi2 = rand_ln(D)

    mask = None
    if mask_kind == "token":
        mask = (torch.rand((rows,), device="cuda", generator=gen) > 0.25).contiguous()
    elif mask_kind == "pair_fp32":
        mask = (torch.rand((rows, L), device="cuda", generator=gen) > 0.25).to(torch.float32).contiguous()
    elif mask_kind == "pair_bf16":
        mask = (torch.rand((rows, L), device="cuda", generator=gen) > 0.25).to(torch.bfloat16).contiguous()
    elif mask_kind == "pair_bool":
        mask = (torch.rand((rows, L), device="cuda", generator=gen) > 0.25).contiguous()

    return dict(
        x=x, tri=tri, wg=wg, wo=wo, gi=gi, bi=bi, go=go, bo=bo,
        wa=wa, wb=wb, ws=ws, wst=wst, tgw=tgw, tgb=tgb,
        wl2=wl2, wlg2=wlg2, wr2=wr2, wrg2=wrg2, gi2=gi2, bi2=bi2,
        mask=mask, eps_tm=1e-5, eps_tr=1e-5, eps_tm2=1e-5,
    )


def _fp64_oracle(inp: dict):
    x = inp["x"].double()
    B, L, _, D = x.shape
    rows = B * L
    tri = inp["tri"].double().permute(1, 2, 0).reshape(B, L, L, 256)

    def ln64(t, g, b, eps):
        mu = t.mean(dim=-1, keepdim=True)
        var = ((t - mu) ** 2).mean(dim=-1, keepdim=True)
        return (t - mu) * torch.rsqrt(var + eps) * g.double() + b.double()

    tri_n = ln64(tri, inp["go"], inp["bo"], inp["eps_tm"])
    x_n = ln64(x, inp["gi"], inp["bi"], inp["eps_tm"])
    p = tri_n @ inp["wo"].double().t()
    g = torch.sigmoid(x_n @ inp["wg"].double().t())
    y = x + p * g

    y_n = ln64(y, inp["tgw"], inp["tgb"], inp["eps_tr"])
    a = y_n @ inp["wa"].double().t()
    b = y_n @ inp["wb"].double().t()
    h = F.silu(a) * b
    out = y + h @ inp["ws"].double().t()

    xn2 = ln64(out, inp["gi2"], inp["bi2"], inp["eps_tm2"])
    lp = xn2 @ inp["wl2"].double().t()
    lg = torch.sigmoid(xn2 @ inp["wlg2"].double().t())
    rp = xn2 @ inp["wr2"].double().t()
    rg = torch.sigmoid(xn2 @ inp["wrg2"].double().t())

    m = inp["mask"]
    if m is not None:
        if m.ndim == 1:
            mb = m.reshape(B, L).double()
            pm = mb[:, :, None] * mb[:, None, :]
        else:
            pm = m.reshape(B, L, L).double()
        pm = pm.unsqueeze(-1)
        left = lp * lg * pm
        right = rp * rg * pm
    else:
        left = lp * lg
        right = rp * rg

    ab = torch.cat([left, right], dim=-1).reshape(rows, L, 512).permute(2, 0, 1).contiguous()
    return out, ab


def _unfused_live_baseline_setup(inp: dict):
    from foldjet_engine.kernels.transition.cuda.fused_sm90a import transition_fused_sm90a
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as _port
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_bidir_front_v2 import front_bidir

    x = inp["x"]
    B, L, _, D = x.shape
    xf = x.float()
    mu = xf.mean(dim=-1)
    rstd = torch.rsqrt(((xf - mu.unsqueeze(-1)) ** 2).mean(dim=-1) + inp["eps_tm"])
    xs = torch.stack([mu, rstd], dim=-1).reshape(B * L * L, 2).contiguous()
    folds = _port._folded(inp["wo"], inp["go"], inp["bo"], inp["wg"], inp["gi"], inp["bi"])
    vec = x.new_empty((4, D), dtype=torch.float32)
    wq = (inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"])
    # Warmup / pre-allocate outputs inside eager call
    def run():
        y = _port.rowpad_k3(
            x, inp["tri"], xs, vec, inp["wo"], inp["wg"],
            inp["go"], inp["bo"], inp["gi"], inp["bi"], 256, folds=folds,
        )
        out = transition_fused_sm90a(y, inp["tgw"], inp["tgb"], inp["wa"], inp["wb"], inp["ws"], inp["eps_tr"])
        ab = front_bidir(out, inp["mask"], inp["gi2"], inp["bi2"], wq=wq, eps=inp["eps_tm2"])
        return out, ab

    return run


def _err_stats(got: torch.Tensor, ref: torch.Tensor):
    diff = (got.double() - ref.double()).abs()
    max_abs = diff.max().item()
    rms = diff.pow(2).mean().sqrt().item()
    ref_rms = ref.double().pow(2).mean().sqrt().item()
    rel_rms = rms / max(ref_rms, 1e-12)
    return max_abs, rel_rms


@torch.no_grad()
def cmd_verify():
    ext(verbose=False)
    cases = [
        (1, 384, 101, "none"),
        (1, 384, 102, "token"),
        (1, 768, 201, "none"),
        (1, 768, 202, "token"),
        (2, 128, 301, "none"),
        (2, 128, 302, "token"),
        (2, 128, 303, "pair_fp32"),
        (2, 128, 304, "pair_bf16"),
        (2, 128, 305, "pair_bool"),
    ]
    print(f"{'Case':<22} | {'Variant':<8} | {'out_max':>9} {'out_rRMS':>9} | {'ab_max':>9} {'ab_rRMS':>9} | {'vs_unfused_out':>14} {'vs_unfused_ab':>13}")
    print("-" * 110)
    for B, L, seed, mkind in cases:
        inp = _make_inputs(B, L, seed, mkind)
        ref_out, ref_ab = _fp64_oracle(inp)
        unfused_run = _unfused_live_baseline_setup(inp)
        # Note: rowpad_k3 supports none/token; for pair mask, k3 doesn't use mask, only k1 does!
        u_out, u_ab = unfused_run()

        # Design C (2-way)
        out_c = trimul_k3_trans_infer(
            inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
            inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
            inp["tgw"], inp["tgb"], inp["eps_tm"], inp["eps_tr"],
        )
        # Design A (3-way v1, 128-tok)
        out_a, ab_a = trimul_k3_trans_k1_infer(
            inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
            inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
            inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
            inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=1,
        )
        # Design B (3-way v2, 256-tok)
        out_b, ab_b = trimul_k3_trans_k1_infer(
            inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
            inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
            inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
            inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=2,
        )

        # Bitwise parity between Design A and B; check Design C (2-way) directly against FP64 oracle!
        assert torch.equal(out_a, out_b), f"Design A vs B out mismatch on B={B} L={L} {mkind}"
        ab_ab_diff = (ab_a.float() - ab_b.float()).abs().max().item()
        assert ab_ab_diff == 0.0, f"Design A vs B ab mismatch: {ab_ab_diff}"

        tag = f"B{B}_L{L}_{mkind}"
        om_c, orms_c = _err_stats(out_c, ref_out)
        uo_c, _ = _err_stats(out_c, u_out)
        print(f"{tag:<22} | {'2way':<8} | {om_c:9.4e} {orms_c:9.4e} | {'-':>9} {'-':>9} | {uo_c:14.4e} {'-':>13}")
        assert orms_c < 1.5e-2, f"2way out rel_rms too high: {orms_c}"
        for name, o, ab in [("unfused", u_out, u_ab), ("3way_v1", out_a, ab_a), ("3way_v2", out_b, ab_b)]:
            om, orms = _err_stats(o, ref_out)
            am, arms = _err_stats(ab, ref_ab)
            uo, _ = _err_stats(o, u_out)
            ua, _ = _err_stats(ab, u_ab)
            print(f"{tag:<22} | {name:<8} | {om:9.4e} {orms:9.4e} | {am:9.4e} {arms:9.4e} | {uo:14.4e} {ua:13.4e}")
            assert orms < 1.5e-2, f"out rel_rms too high: {orms}"
            assert arms < 1.5e-2, f"ab rel_rms too high: {arms}"
    print("ALL VERIFY GATES PASSED (2way + 3way_v1 + 3way_v2 FP64 oracle; Design A == Design B bitwise!)")


@torch.no_grad()
def cmd_sanitize():
    ext(verbose=False)
    for B, L, mkind in [(1, 128, "none"), (2, 128, "token"), (1, 128, "pair_fp32")]:
        inp = _make_inputs(B, L, 42, mkind)
        _ = trimul_k3_trans_infer(
            inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
            inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
            inp["tgw"], inp["tgb"], inp["eps_tm"], inp["eps_tr"],
        )
        _ = trimul_k3_trans_k1_infer(
            inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
            inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
            inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
            inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=1,
        )
        _ = trimul_k3_trans_k1_infer(
            inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
            inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
            inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
            inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=2,
        )
    torch.cuda.synchronize()
    print("SANITIZE RUN COMPLETED")


@torch.no_grad()
def cmd_bench(lengths: list[int], iters: int = 40, warmup: int = 10):
    import subprocess
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_bidir_front_v2 import front_bidir

    ext(verbose=False)
    try:
        clk = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.mem", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"GPU / Clocks: {clk}")
    except Exception:
        pass
    # 256 MB L2 flush buffer (cold-L2)
    l2_flush = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int32)

    for L in lengths:
        inp = _make_inputs(1, L, 777, "none")
        wq = (inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"])
        unfused_fn = _unfused_live_baseline_setup(inp)

        def run_2way():
            out = trimul_k3_trans_infer(
                inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
                inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
                inp["tgw"], inp["tgb"], inp["eps_tm"], inp["eps_tr"],
            )
            ab = front_bidir(out, inp["mask"], inp["gi2"], inp["bi2"], wq=wq, eps=inp["eps_tm2"])
            return out, ab

        def run_3way_v1():
            return trimul_k3_trans_k1_infer(
                inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
                inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
                inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
                inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=1,
            )

        def run_3way_v2():
            return trimul_k3_trans_k1_infer(
                inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
                inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
                inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
                inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=2,
            )

        variants = [
            ("unfused_3k", unfused_fn),
            ("2way_k3tr+k1", run_2way),
            ("3way_v1_128", run_3way_v1),
            ("3way_v2_256", run_3way_v2),
        ]

        # Warmup eager & capture CUDA graphs
        graphs = {}
        for name, fn in variants:
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[name] = g
        torch.cuda.synchronize()

        # Interleaved Cold-L2 A/B/C/D
        times = {name: [] for name, _ in variants}
        for i in range(warmup + iters):
            for name, _ in variants:
                l2_flush.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                graphs[name].replay()
                e1.record()
                torch.cuda.synchronize()
                if i >= warmup:
                    times[name].append(e0.elapsed_time(e1) * 1000.0)  # us

        base_med = statistics.median(times["unfused_3k"])
        print(f"\n=== Cold-L2 Interleaved CUDA-Graph Benchmark: B=1, L={L}, D=128 (BF16 Inference) ===")
        print(f"{'Variant':<16} | {'Median (us)':>11} | {'IQR (us)':>10} | {'Min-Max (us)':>17} | {'Speedup':>8} | {'Delta (us)':>10}")
        print("-" * 86)
        for name, _ in variants:
            ts = sorted(times[name])
            med = statistics.median(ts)
            q1 = ts[len(ts) // 4]
            q3 = ts[(3 * len(ts)) // 4]
            iqr = q3 - q1
            sp = base_med / med
            delta = med - base_med
            print(f"{name:<16} | {med:11.2f} | {iqr:10.2f} | {ts[0]:7.2f} - {ts[-1]:7.2f} | {sp:7.3f}x | {delta:+10.2f}")


@torch.no_grad()
def cmd_ncu_target(variant: str, L: int):
    from foldjet_engine.kernels.trimul_inproj.cuda.h100_bidir_front_v2 import front_bidir

    ext(verbose=False)
    inp = _make_inputs(1, L, 777, "none")
    wq = (inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"])
    l2_flush = torch.empty((64 * 1024 * 1024,), device="cuda", dtype=torch.int32)

    if variant == "unfused":
        fn = _unfused_live_baseline_setup(inp)
    elif variant == "2way":
        def fn():
            out = trimul_k3_trans_infer(
                inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
                inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
                inp["tgw"], inp["tgb"], inp["eps_tm"], inp["eps_tr"],
            )
            front_bidir(out, inp["mask"], inp["gi2"], inp["bi2"], wq=wq, eps=inp["eps_tm2"])
    elif variant == "3way_v1":
        def fn():
            trimul_k3_trans_k1_infer(
                inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
                inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
                inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
                inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=1,
            )
    elif variant == "3way_v2":
        def fn():
            trimul_k3_trans_k1_infer(
                inp["x"], inp["tri"], inp["wg"], inp["wo"], inp["gi"], inp["bi"],
                inp["go"], inp["bo"], inp["wa"], inp["wb"], inp["wst"],
                inp["tgw"], inp["tgb"], inp["wl2"], inp["wlg2"], inp["wr2"], inp["wrg2"],
                inp["gi2"], inp["bi2"], inp["mask"], inp["eps_tm"], inp["eps_tr"], inp["eps_tm2"], variant=2,
            )
    else:
        raise ValueError(variant)

    # Warmup once before profiler start
    fn()
    l2_flush.zero_()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "verify", "sanitize", "bench", "ncu"])
    p.add_argument("--L", type=int, default=768)
    p.add_argument("--variant", type=str, default="3way_v2")
    p.add_argument("--iters", type=int, default=40)
    args = p.parse_args()
    if args.cmd == "build":
        ext(verbose=True)
    elif args.cmd == "verify":
        cmd_verify()
    elif args.cmd == "sanitize":
        cmd_sanitize()
    elif args.cmd == "bench":
        cmd_bench([384, 768], iters=args.iters)
    elif args.cmd == "ncu":
        cmd_ncu_target(args.variant, args.L)


if __name__ == "__main__":
    main()
