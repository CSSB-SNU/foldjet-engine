"""Pair-write TriMul backward A/B: PW_DTL off (cuBLAS dt + lnout_rows) vs on (fused dtl), skip off / on, release mask and var mask.

Per case: y, dz, dpp and every trained grad: torch.equal off vs on (+ rel diff); on run-to-run bitwise; per-kernel CUDA times of the
train step; CUDA-graph train step times. argv: case names. Env: QUICK=1 skips timing.
"""
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402

import torch  # noqa: E402
from foldjet_engine.modules import TriangleMultiplication  # noqa: E402
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_pairwrite as PW  # noqa: E402

print("[env]", _isolate.check(), torch.cuda.get_device_name(), flush=True)
dev = torch.device("cuda")
D, H = 384, 256
QUICK = os.environ.get("QUICK") == "1"
if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
    torch.autograd.graph.set_override_stale_capture_stream(True)


def make_module(seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    m = TriangleMultiplication(D, d_hidden=H, outgoing=True, p_drop=0.0).to(dev).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2
                    else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
        m.ln_pair.bias.zero_(); m.ln_out.bias.zero_()
    m.ln_pair.bias.requires_grad_(False); m.ln_out.bias.requires_grad_(False)
    m.set_master_weights()
    m.set_backend("cuda")
    return m


CASES = {"rel": [240] * 4, "var": [256, 200, 129, 77]}


def run_case(name, skip):
    lens = CASES[name]
    B, N = len(lens), 256
    m = make_module()
    m.skip_masked_rows = skip
    mask = (torch.arange(N, device=dev)[None, :] < torch.tensor(lens, device=dev)[:, None]).contiguous()
    pmask = (mask[:, :, None] & mask[:, None, :])[..., None]
    g = torch.Generator(device=dev).manual_seed(1)
    x = (torch.randn(B, N, N, D, generator=g, device=dev) * pmask).bfloat16()
    gy = torch.randn(B, N, N, D, generator=g, device=dev).bfloat16()
    pp = torch.randn(B, N, 2 * D, generator=g, device=dev).bfloat16()
    params = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    names = ["y", "dz"] + [n for n, _ in params] + ["dpp"]
    tag = f"{name} skip{int(skip)}"

    def step():
        xx = x.detach().requires_grad_(True)
        ppx = pp.detach().requires_grad_(True)
        for _, p in params:
            p.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = PW.trimul_pair_write(m, xx, ppx, mask)
        y.backward(gy)
        return [y.detach(), xx.grad] + [p.grad for _, p in params] + [ppx.grad]

    res = {}
    for on in (False, True):
        PW.PW_DTL = on
        res[on] = [t.clone() for t in step()]
    again = [t.clone() for t in step()]
    allequal = True
    for nm, a, b in zip(names, res[True], res[False]):
        eq = torch.equal(a, b)
        allequal &= eq
        r = ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()
        print(f"[acc {tag}] {nm:24s} equal {eq} rel {r:.2e}", flush=True)
    det = all(torch.equal(a, b) for a, b in zip(again, res[True]))
    print(f"[acc {tag}] all-equal {allequal}; dtl run-to-run bitwise {det}", flush=True)
    if QUICK:
        return

    def prof(fn):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        k = defaultdict(float)
        for _ in range(5):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr:
                fn(); torch.cuda.synchronize()
            for ev in pr.events():
                if ev.device_type == torch.autograd.DeviceType.CUDA:
                    k[ev.name[:70]] += ev.device_time / 5
        return k

    for on in (False, True):
        PW.PW_DTL = on
        kt = prof(step)
        for kn, v in sorted(kt.items(), key=lambda kv: -kv[1])[:16]:
            print(f"[kern {tag} dtl{int(on)}] {v:8.1f} us  {kn}", flush=True)
        print(f"[kern {tag} dtl{int(on)}] total {sum(kt.values()):.0f} us", flush=True)

    def gtime(fn):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            fn()
        ts = []
        for _ in range(30):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gr.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
        del gr
        return sorted(ts)[15] * 1e3

    t = {False: [], True: []}
    for rep in range(2):
        for on in (False, True):
            PW.PW_DTL = on
            t[on].append(gtime(step))
    print(f"[graph {tag} train] dtl off {t[False][0]:.0f}/{t[False][1]:.0f}  on {t[True][0]:.0f}/{t[True][1]:.0f} us"
          f"  speedup {min(t[False]) / min(t[True]):.3f}x", flush=True)
    PW.PW_DTL = True


for c in (sys.argv[1:] or ["rel", "var"]):
    for skip in (False, True):
        try:
            run_case(c, skip)
        except Exception:
            import traceback
            traceback.print_exc()
        torch.cuda.empty_cache()
print("[done]", flush=True)
