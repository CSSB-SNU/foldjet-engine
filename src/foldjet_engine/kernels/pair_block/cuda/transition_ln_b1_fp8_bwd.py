"""Cross-Module Backward Fusion launcher & verification harness: Transition LN_bwd + Direct-FP8 TriMul B1 (sm_90a).

Fuses `ln_bwd_only_k<true>` (Transition LayerNorm backward + residual) directly into
`b1_split_bidir_fp8` (Direct-FP8 Bidirectional TriMul B1 backward), eliminating the 151 MB HBM
round-trip of `dy_tm`, the `ln_bwd_only_k` kernel launch, and the separate `dgamma_tr`/`dbeta_tr`
reduction, while also fixing `b1_split_bidir_fp8`'s Pass 2 barrier & SMEM bank-conflict overhead.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
from foldjet_engine.kernels.pair_block.cuda.transition_ln_b1_bwd import _build_ln_bwd_baseline, _make_inputs
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda import h100_bidir_fp8_fused as B1FP8

_DIR = Path(__file__).resolve().parent
_COUNTS_CACHE: dict[tuple[int, int], torch.Tensor] = {}

SMEM_FUSED = 228096
PART_W = 49152
PART_LN = 768
PART_ALL = PART_W + PART_LN


def _persistent_counts(device) -> torch.Tensor:
    dev = device.index if device.index is not None else torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev, stream)
    buf = _COUNTS_CACHE.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(2, device=device, dtype=torch.int32)
        buf = torch.zeros(2, device=device, dtype=torch.int32)
        _COUNTS_CACHE[key] = buf
    return buf


@T.device_cache
def build(
    count=132,
    length=384,
    batched=False,
    master=False,
    emit_dxngate=False,
    defines=(),
):
    inc = T._upstream() / "csrc"
    src = _DIR / "transition_ln_b1_fp8_bwd_sm90.cu"
    defs = dict(
        B1B_UCOUNT=int(count),
        B1B_L=int(length),
        B1B_BATCHED=int(batched),
        MASTER_FP32=int(master),
        B1B_AFFINE_UNROLL=4 if int(length) <= 384 else 8,
        B1B_GATE_DEMOTE_X=1 if int(length) <= 384 else 0,
        B1B_EMIT_DXNGATE=int(emit_dxngate),
    )
    defs.update(dict(defines))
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
    ] + ["-D%s=%s" % kv for kv in defs.items()]
    out = T.compile(src, flags)
    log = out.with_suffix(".ptxas.log").read_text()
    if "C7507" in log:
        raise RuntimeError("Rejected: requested register redistribution was ignored by ptxas")
    u = T.load_unit(str(out), "transition_ln_b1_fp8_bwd_sm90")
    k = u.kernel("transition_ln_b1_fp8_bwd_sm90")
    k.set_max_dynamic_smem(SMEM_FUSED)
    red = u.kernel("transition_ln_b1_fp8_reduce")
    return k, red, SMEM_FUSED, out


class Plan(T.CooperativePlan):
    """Fused Transition LN_bwd + Direct-FP8 TriMul B1 backward plan.

    Outputs tuple (9 tensors):
        emit_dxngate=False: (dy_tm, dgamma_tr, dbeta_tr, dg, dwg, dt8, dgo, dbo, dwp)
        emit_dxngate=True:  (dy_tm, dgamma_tr, dbeta_tr, dxn_buf_b7, dwg, dt8, dgo, dbo, dwp)
    """

    def __init__(
        self,
        d,
        dxn_buf,
        y,
        dy_in,
        rstd_tr,
        c1_tr,
        gamma_tr,
        xhat,
        rstd,
        inv_scale_dt,
        amax_dt=None,
        count=132,
        part=2,
        defines=None,
        emit_dxngate=False,
        dxn_buf_b7=None,
    ):
        if (
            d["n"] % 64
            or d["n"] < 64
            or d["x"].dtype != torch.bfloat16
            or d["x"].numel() % (d["n"] ** 2 * 128)
        ):
            raise ValueError("transition_ln_b1_fp8_bwd_sm90 requires BF16 D128 and L a multiple of 64")
        if not 1 <= count <= 132:
            raise ValueError("transition_ln_b1_fp8_bwd_sm90 requires 1..132 CTAs")
        defs = dict(defines or {})
        master = bool(defs.pop("MASTER_FP32", d.get("master_weights", False)))
        emit_dxngate = bool(defs.pop("B1B_EMIT_DXNGATE", emit_dxngate))
        allowed_defs = {k: v for k, v in defs.items() if k.startswith(("B1B_", "TRB1_"))}
        self.count = count
        self.part = part
        self.d = d
        self.threads = 256
        self.emit_dxngate = emit_dxngate
        batched = d["x"].numel() > d["n"] ** 2 * 128
        self.k, self.reduce, self.smem, self.cubin_path = build(
            count=count,
            length=d["n"],
            batched=batched,
            master=master,
            emit_dxngate=emit_dxngate,
            defines=tuple(sorted(allowed_defs.items())),
        )
        x = d["x"]
        m = x.numel() // 128
        bf = lambda shape: torch.empty(shape, device=x.device, dtype=x.dtype)
        dw_dtype = torch.float32 if master else x.dtype
        if emit_dxngate:
            self.dg_scratch = bf((m, 128))
            slot3 = dxn_buf_b7 if dxn_buf_b7 is not None else bf((m, 128))
        else:
            self.dg_scratch = None
            slot3 = bf((m, 128))
        self.outputs = (
            bf((m, 128)),                                                              # dy_tm
            torch.empty(128, device=x.device, dtype=torch.float32),                    # dgamma_tr
            torch.empty(128, device=x.device, dtype=torch.float32),                    # dbeta_tr
            slot3,                                                                     # dg or dxn_buf_b7
            torch.empty((128, 128), device=x.device, dtype=dw_dtype),                  # dwg
            torch.empty((256, m // d["n"], d["n"]), device=x.device, dtype=torch.float8_e4m3fn),  # dt8
            torch.empty(256, device=x.device, dtype=torch.float32),                    # dgo
            torch.empty(256, device=x.device, dtype=torch.float32),                    # dbo
            torch.empty((128, 256), device=x.device, dtype=dw_dtype),                  # dwp
        )
        self.partw = torch.empty((count, PART_W), device=x.device, dtype=torch.float32)
        self.partln = torch.empty((count, PART_LN), device=x.device, dtype=torch.float32)
        self.counts = _persistent_counts(x.device)
        self.bind(dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, xhat, rstd, inv_scale_dt, amax_dt)

    def bind(self, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, xhat, rstd, inv_scale_dt, amax_dt=None):
        self.xhat, self.rstd = xhat, rstd
        d = self.d
        n = d["n"]
        m = d["x"].numel() // 128
        L = T._launch_module()

        self.wpt = d["wp"].t().contiguous()
        self.wgt = d["wt"][4]
        tm = lambda t, box, dims, strides: L.tensor_map(
            t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="128B"
        )
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        dy_tm, dgamma_tr, dbeta_tr, slot3, dwg, dt8, dgo, dbo, dwp = self.outputs
        dg_tensor = self.dg_scratch if self.emit_dxngate else slot3
        tm_dt8 = L.tensor_map(
            dt8.view(torch.uint8), [64, 128], dims=[m, 256], strides_bytes=[m], swizzle="64B", l2="128B"
        )
        maps = [
            row(d["x"]),
            tm(xhat, [64, 256], [m, 256], [m * 2]),
            L.tensor_map(rstd, [64, 1], dims=[m, 2], strides_bytes=[m * 4], swizzle="none", l2="128B"),
            tm(self.wpt, [64, 64], [128, 256], [256]),
            tm(self.wgt, [64, 64], [128, 128], [256]),
            tm_dt8,
            row(dg_tensor),
            row(dy_tm),
        ]
        if self.emit_dxngate:
            maps.append(row(slot3))
        struct_key = "transition_ln_b1_fp8_bwd_sm90_dxng:1" if self.emit_dxngate else "transition_ln_b1_fp8_bwd_sm90:1"
        self.p = L.Struct.fixed(
            struct_key,
            [
                *maps,
                d["ds"],
                d["go"],
                d["bo"],
                rstd,
                dxn_buf,
                y,
                dy_in,
                rstd_tr,
                c1_tr,
                gamma_tr,
                dwg,
                dwp,
                dgo,
                dbo,
                dgamma_tr,
                dbeta_tr,
                self.partw,
                self.partln,
                self.counts,
                inv_scale_dt,
                amax_dt,
                m,
                n,
                m // 64,
            ],
        )
        self.inputs = (
            dxn_buf,
            y,
            dy_in,
            rstd_tr,
            c1_tr,
            gamma_tr,
            self.wpt,
            self.wgt,
            xhat,
            rstd,
            inv_scale_dt,
            amax_dt,
        )


def run(
    d,
    dxn_buf,
    y,
    dy_in,
    rstd_tr,
    c1_tr,
    gamma_tr,
    xhat,
    rstd,
    inv_scale_dt,
    amax_dt=None,
    count=132,
    part=2,
    defines=None,
    emit_dxngate=False,
    dxn_buf_b7=None,
):
    return Plan(
        d,
        dxn_buf,
        y,
        dy_in,
        rstd_tr,
        c1_tr,
        gamma_tr,
        xhat,
        rstd,
        inv_scale_dt,
        amax_dt=amax_dt,
        count=count,
        part=part,
        defines=defines,
        emit_dxngate=emit_dxngate,
        dxn_buf_b7=dxn_buf_b7,
    )()


def _run_baseline(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats, inv_scale_dt, amax_dt):
    ln_k, red_k = _build_ln_bwd_baseline()
    M = y.shape[0]
    sms = torch.cuda.get_device_properties(y.device).multi_processor_count
    ln_grid = sms * 8
    dy_tm = torch.empty_like(y)
    dgbw = torch.empty((ln_grid, 256), device=y.device, dtype=torch.float32)
    dgamma_tr = torch.empty(128, device=y.device, dtype=torch.float32)
    dbeta_tr = torch.empty(128, device=y.device, dtype=torch.float32)

    ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm, dgbw, M])
    red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_tr, dbeta_tr])

    b1 = B1FP8.B1FP8Plan(d, dy_tm, tri, stats, inv_scale_dt, amax_dt=amax_dt, master=d.get("master_weights", False))
    dg, dwg, dt8, dgo, dbo, dwp = b1()
    return dy_tm, dgamma_tr, dbeta_tr, dg, dwg, dt8, dgo, dbo, dwp


def cmd_ptxas():
    print("=== ptxas -v audit: transition_ln_b1_fp8_bwd_sm90.cu ===")
    for L in (384, 768):
        for master in (False, True):
            _, _, smem, cubin = build(count=132, length=L, batched=False, master=master)
            log = cubin.with_suffix(".ptxas.log").read_text()
            print(f"--- transition_ln_b1_fp8_bwd_sm90 L={L} master={master} smem={smem} ---")
            for line in log.splitlines():
                if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack", "gmem")):
                    print(" ", line.strip())
    print("\n=== ptxas -v audit (reference): b1_split_bidir_fp8.cu ===")
    for L in (384, 768):
        _, _, _, smem, cubin = B1FP8.b1_bidir_fp8_build(count=132, length=L, master=False)
        log = cubin.with_suffix(".ptxas.log").read_text()
        print(f"--- b1_split_bidir_fp8 L={L} smem={smem} ---")
        for line in log.splitlines():
            if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack", "gmem")):
                print(" ", line.strip())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    denom = bf.norm().item()
    return (af - bf).norm().item() / max(denom, 1e-12)


def cmd_accuracy(cases=((1, 384), (1, 768))):
    names = ("dy_tm", "dgamma_tr", "dbeta_tr", "dg", "dwg", "dt8", "dgo", "dbo", "dwp")
    bit_exact_names = {"dy_tm", "dg", "dwg", "dt8", "dgo", "dbo", "dwp"}
    for B, L in cases:
        for master in (False, True):
            d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(B, L, seed=42, master=master)
            inv_scale = torch.tensor([112.0, 96.0], device="cuda", dtype=torch.float32)
            amax_fused = torch.zeros(2, device="cuda", dtype=torch.float32)
            amax_base = torch.zeros(2, device="cuda", dtype=torch.float32)

            fused = run(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats, inv_scale, amax_dt=amax_fused)
            base = _run_baseline(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats, inv_scale, amax_dt=amax_base)
            torch.cuda.synchronize()

            print(f"\n[ACCURACY B={B} L={L} fp32_dw={master}]")
            print(f"  {'tensor':10s} | {'bit-exact':10s} | {'max_abs_diff':14s} | {'rel_l2':14s}")
            for name, fo, bo in zip(names, fused, base):
                if name == "dt8":
                    exact = torch.equal(fo.view(torch.uint8), bo.view(torch.uint8))
                    max_diff = (fo.float() - bo.float()).abs().max().item()
                    rel = _rel_l2(fo.float(), bo.float())
                else:
                    exact = torch.equal(fo, bo)
                    max_diff = (fo.double() - bo.double()).abs().max().item()
                    rel = _rel_l2(fo, bo)
                print(f"  {name:10s} | {str(exact):10s} | {max_diff:14.3e} | {rel:14.3e}")
                if name in bit_exact_names:
                    assert exact, f"Bit-exact mismatch on {name} (L={L}, fp32_dw={master}): max_diff={max_diff}"
                else:
                    assert rel <= 4e-7, f"Parity failure on {name} (L={L}, fp32_dw={master}): rel_l2={rel}"

            amax_exact = torch.equal(amax_fused, amax_base)
            amax_diff = (amax_fused - amax_base).abs().max().item()
            print(f"  {'amax':10s} | {str(amax_exact):10s} | {amax_diff:14.3e} | {_rel_l2(amax_fused, amax_base):14.3e}")
            assert amax_exact, f"Bit-exact mismatch on amax: {amax_fused} vs {amax_base}"
    print("\nALL BIT-EXACT & ACCURACY PARITY GATES PASSED!")


def cmd_unit():
    """Minimal deterministic unit test for compute-sanitizer (memcheck/synccheck/initcheck/racecheck)."""
    for B, L in ((1, 384),):
        for master in (False, True):
            d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(B, L, seed=7, master=master)
            inv_scale = torch.tensor([112.0, 96.0], device="cuda", dtype=torch.float32)
            amax = torch.zeros(2, device="cuda", dtype=torch.float32)
            out = run(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats, inv_scale, amax_dt=amax)
            torch.cuda.synchronize()
            for t in out:
                assert torch.isfinite(t.float()).all(), "Non-finite output!"
            assert torch.isfinite(amax).all() and (amax > 0).all(), f"Invalid amax: {amax}"
    print("UNIT SANITIZER RUN PASSED!")


def cmd_bench(lengths=(384, 768), warmup=10, iters=40, include_ln_reduce=False):
    """Same-node interleaved A/B CUDA-Graph Cold-L2 benchmark."""
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)

    def flush_l2():
        l2_flush.zero_()

    for L in lengths:
        d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(1, L, seed=0, master=False)
        inv_scale = torch.tensor([112.0, 96.0], device="cuda", dtype=torch.float32)
        amax_base = torch.zeros(2, device="cuda", dtype=torch.float32)
        amax_fused = torch.zeros(2, device="cuda", dtype=torch.float32)

        M = y.shape[0]
        sms = torch.cuda.get_device_properties(y.device).multi_processor_count
        ln_grid = sms * 8
        ln_k, red_k = _build_ln_bwd_baseline()

        dy_tm_base = torch.empty_like(y)
        dgbw = torch.empty((ln_grid, 256), device=y.device, dtype=torch.float32)
        dgamma_base = torch.empty(128, device=y.device, dtype=torch.float32)
        dbeta_base = torch.empty(128, device=y.device, dtype=torch.float32)

        b1_plan = B1FP8.B1FP8Plan(d, dy_tm_base, tri, stats, inv_scale, amax_dt=amax_base, master=False)
        fused_plan = Plan(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats, inv_scale, amax_dt=amax_fused)

        for _ in range(3):
            ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm_base, dgbw, M])
            if include_ln_reduce:
                red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_base, dbeta_base])
            b1_plan()
            fused_plan()
        torch.cuda.synchronize()

        g_ln = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ln):
            ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm_base, dgbw, M])
            if include_ln_reduce:
                red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_base, dbeta_base])

        g_b1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_b1):
            b1_plan()

        g_base = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_base):
            ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm_base, dgbw, M])
            if include_ln_reduce:
                red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_base, dbeta_base])
            b1_plan()

        g_fused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fused):
            fused_plan()

        torch.cuda.synchronize()

        def time_one(graph):
            flush_l2()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            e.synchronize()
            return s.elapsed_time(e) * 1000.0  # us

        for _ in range(warmup):
            time_one(g_base)
            time_one(g_fused)

        t_base, t_fused, t_ln, t_b1 = [], [], [], []
        for _ in range(iters):
            t_base.append(time_one(g_base))
            t_fused.append(time_one(g_fused))
            t_ln.append(time_one(g_ln))
            t_b1.append(time_one(g_b1))

        def stats_str(xs):
            xs_s = sorted(xs)
            med = statistics.median(xs_s)
            q1 = xs_s[len(xs_s) // 4]
            q3 = xs_s[(3 * len(xs_s)) // 4]
            return f"{med:7.2f} us [IQR {q1:6.2f}-{q3:6.2f}, min {xs_s[0]:6.2f}]"

        med_base = statistics.median(t_base)
        med_fused = statistics.median(t_fused)
        delta = med_fused - med_base
        speedup = med_base / med_fused
        print(f"\n=== Cold-L2 Interleaved A/B CUDA-Graph Benchmark (FP8, L={L}, M={M}) ===")
        print(f"  ln_bwd_only_k<true>       : {stats_str(t_ln)}")
        print(f"  b1_split_bidir_fp8        : {stats_str(t_b1)}")
        print(f"  Baseline (ln + b1_fp8)    : {stats_str(t_base)}")
        print(f"  Fused (tr_ln_b1_fp8)      : {stats_str(t_fused)}")
        print(f"  Delta                     : {delta:+.2f} us ({speedup:.3f}x)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("ptxas", "unit", "accuracy", "bench", "all"), default="all")
    args = p.parse_args()
    if args.mode in ("ptxas", "all"):
        cmd_ptxas()
    if args.mode == "unit":
        cmd_unit()
    if args.mode in ("accuracy", "all"):
        cmd_accuracy()
    if args.mode in ("bench", "all"):
        cmd_bench()


if __name__ == "__main__":
    main()
