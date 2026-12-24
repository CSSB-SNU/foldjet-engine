# ruff: noqa: T201
"""Module-level harness of the ef2inv trunk TriMul: frozen weights, pair [1, R, R, 256] bf16 requiring grad, row-padded unpadded form
(``trimul_h100.update_rowpadded``), forward + input-gradient backward. MODE=time (CUDA-graph ms, alternating arms via env), prof (torch
profiler kernel table, eager), ncu (cudaProfilerStart/Stop around one iteration), acc (rms / max vs fp64)."""
import os
import statistics
import time

import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication

L = int(os.environ.get("L", "208"))
MODE = os.environ.get("MODE", "time")
OUTGOING = os.environ.get("OUTGOING", "1") == "1"


def _tgt(k):
    """The module an ARMS flag lives on: trimul_h100, h100_b200style or the fused dxn kernel module."""
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_unpad_dxnln as DXL

    return next(m for m in (trimul_h100, HB, DXL) if hasattr(m, k))


def _val(v):
    return bool(int(v)) if v in ("0", "1") else int(v)


def build():
    torch.manual_seed(0)
    m = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=OUTGOING, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    for p in m.parameters():
        p.requires_grad_(False)
    pair = (torch.randn(1, L, L, 256, device="cuda", dtype=torch.bfloat16) * 0.5)
    cot = torch.randn_like(pair) * 0.1
    keep = torch.ones(1, L, dtype=torch.bool, device="cuda")
    lp = trimul_h100.training_pad(L)
    assert trimul_h100.rowpad_training_serves(m, pair, bidirectional=False) == lp, "not served by the row-padded route"
    return m, pair, cot, keep, lp


def step(m, pair, cot, keep, lp):
    x = pair.detach().clone().requires_grad_(True)
    y = trimul_h100.update_rowpadded(m, x, keep, lp)
    y.backward(cot)
    return y.detach(), x.grad


def main():
    m, pair, cot, keep, lp = build()
    print(f"L={L} lp={lp} rows={L + L % 2}", flush=True)
    if MODE in ("prof", "ncu", "acc", "bit"):   # flags of the first ARM (name:flag=1,...) apply to the single-arm modes
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB

        for fl in filter(None, (os.environ.get("ARMS", ":").split(";")[0].partition(":")[2]).replace("+", ",").split(",")):
            k, v = fl.split("=")
            setattr(_tgt(k), k, _val(v))
    for _ in range(3):
        step(m, pair, cot, keep, lp)
    torch.cuda.synchronize()
    if MODE == "ncu":
        torch.cuda.cudart().cudaProfilerStart()
        step(m, pair, cot, keep, lp)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    if MODE == "prof":
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                step(m, pair, cot, keep, lp)
            torch.cuda.synchronize()
        fam = {}
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                f = fam.setdefault(e.name[:100], [0, 0.0])
                f[0] += 1
                f[1] += e.device_time_total
        tot = sum(v[1] for v in fam.values())
        print(f"kernel total per iteration {tot / 10:.1f} us")
        for k, v in sorted(fam.items(), key=lambda kv: -kv[1][1])[:30]:
            print(f"PROFK {v[1] / 10:8.1f} us/iter  n/iter={v[0] / 10:5.1f}  {k}")
        return
    if MODE == "acc":
        y, dx = step(m, pair, cot, keep, lp)
        ref = TriangleMultiplication(256, d_hidden=256, outgoing=OUTGOING, p_drop=0.0, backend="pytorch").cuda().double()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                p.copy_(m.get_parameter(n).double())
        for p in ref.parameters():
            p.requires_grad_(False)
        x64 = pair.double().requires_grad_(True)
        y64 = ref(x64, keep)
        y64.backward(cot.double())
        for nm, a, r in (("y", y, y64.detach()), ("dx", dx, x64.grad)):
            d = a.double() - r
            print(f"ACC {nm} rms {float(d.pow(2).mean().sqrt()):.4e} max {float(d.abs().max()):.4e} scale {float(r.pow(2).mean().sqrt()):.4e}")
        return
    if MODE == "bit":   # REF=save|cmp: y / dx of the current arm against the saved ones (bit-identical check)
        y, dx = step(m, pair, cot, keep, lp)
        path = os.path.expanduser(f"~/kw-f1tm/ref_L{L}_{int(OUTGOING)}.pt")
        if os.environ.get("REF") == "save":
            torch.save((y.cpu(), dx.cpu()), path)
        else:
            ry, rdx = torch.load(path)
            print(f"BIT L={L} y_equal {torch.equal(ry, y.cpu())} dx_equal {torch.equal(rdx, dx.cpu())}")
        return
    if MODE == "eq":   # ARMS: y / dx of every arm against the first arm (bit equality + max abs diff)
        from foldjet_engine.kernels.integrations import trimul_h100 as TH
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB

        outs = {}
        for arm in [a for a in os.environ.get("ARMS", "default:").split(";") if a]:
            name, _, flags = arm.partition(":")
            for fl in filter(None, flags.replace("+", ",").split(",")):
                k, v = fl.split("=")
                setattr(_tgt(k), k, _val(v))
            outs[name] = step(m, pair, cot, keep, lp)
        ref = next(iter(outs.values()))
        for n, (y, dx) in outs.items():
            print(f"EQ L={L} arm={n} y_equal {torch.equal(y, ref[0])} dx_equal {torch.equal(dx, ref[1])} dx_maxdiff {float((dx.float() - ref[1].float()).abs().max()):.3e}")
        return
    # time: CUDA graphs of K iterations, one per ARM (env ARMS="name:flag=0,flag=1;name2:..."; flags set on h100_b200style / trimul_h100
    # at capture time), replayed alternately in this process
    from foldjet_engine.capture import static_weights
    from foldjet_engine.kernels.integrations import trimul_h100 as TH
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB

    arms = [a for a in os.environ.get("ARMS", "default:").split(";") if a]
    K = 20
    graphs = {}
    for arm in arms:
        name, _, flags = arm.partition(":")
        for fl in filter(None, flags.replace("+", ",").split(",")):
            k, v = fl.split("=")
            tgt = _tgt(k)
            setattr(tgt, k, _val(v))
        for _ in range(3):
            step(m, pair, cot, keep, lp)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with static_weights(), torch.cuda.graph(g):
            for _ in range(K):
                step(m, pair, cot, keep, lp)
        graphs[name] = g
    ts = {n: [] for n in graphs}
    for _ in range(int(os.environ.get("REPS", "12"))):
        for n, g in graphs.items():
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            ts[n].append(e0.elapsed_time(e1) / K * 1e3)
    for n, v in ts.items():
        v = v[2:]
        print(f"TIME L={L} arm={n} {statistics.median(v):.1f} us/iter (fwd+bwd) min {min(v):.1f} max {max(v):.1f}")


main()
