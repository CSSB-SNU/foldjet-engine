"""Masked-row skipping A/B (pair 384 / hidden 256 TriMul, H100): skip off vs on on the same module and inputs.

Per case: y and every gradient (dx + each trained parameter) off vs on: torch.equal (signed zeros compare equal), max |diff| / max |off|,
bf16 bit flips; on vs on run-to-run bitwise; per-kernel CUDA times (profiler, fwd train / bwd / eval); CUDA-graph eval and train step
times, alternating off / on. argv: case names (default all). Env: QUICK=1 skips timing.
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

print("[env]", _isolate.check(), torch.cuda.get_device_name(), flush=True)
if os.environ.get("GF") == "0":   # without the fused gate backward (another arithmetic, used only under skip): skip alone is exact
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as _K
    _K.GATE_FUSED = False
dev = torch.device("cuda")
D, H = 384, 256
QUICK = os.environ.get("QUICK") == "1"
if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
    torch.autograd.graph.set_override_stale_capture_stream(True)


def make_module(outgoing, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    m = TriangleMultiplication(D, d_hidden=H, outgoing=outgoing, p_drop=0.0).to(dev).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2
                    else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
        m.ln_pair.bias.zero_(); m.ln_out.bias.zero_()
    m.ln_pair.bias.requires_grad_(False); m.ln_out.bias.requires_grad_(False)
    m.set_master_weights()
    m.set_backend("cuda")
    return m


CASES = {   # name: (outgoing, lengths per sample, N, garbage in masked rows, pair write)
    "out_rel": (True, [240] * 4, 256, False, False),
    "in_rel": (False, [240] * 4, 256, False, False),
    "out_var": (True, [256, 200, 129, 77], 256, True, False),
    "in_var": (False, [256, 200, 129, 77], 256, True, False),
    "pw_rel": (True, [240] * 4, 256, False, True),
    "pw_var": (True, [256, 200, 129, 77], 256, False, True),
}


def run_case(name):
    outgoing, lens, N, garbage, pw = CASES[name]
    B = len(lens)
    m = make_module(outgoing)
    mask = (torch.arange(N, device=dev)[None, :] < torch.tensor(lens, device=dev)[:, None]).contiguous()
    pmask = (mask[:, :, None] & mask[:, None, :])[..., None]
    g = torch.Generator(device=dev).manual_seed(1)
    x = torch.randn(B, N, N, D, generator=g, device=dev)
    if not garbage:
        x = x * pmask
    x = x.bfloat16()
    gy = torch.randn(B, N, N, D, generator=g, device=dev).bfloat16()
    pp = torch.randn(B, N, 2 * D, generator=g, device=dev).bfloat16() if pw else None
    params = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    names = ["y", "dx"] + [n for n, _ in params] + (["dpp"] if pw else [])
    if pw:
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_pairwrite as PW

    def fwd(xx, ppx=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if pw:
                return PW.trimul_pair_write(m, xx, ppx, mask)
            return m(xx, mask)

    def step():
        xx = x.detach().requires_grad_(True)
        ppx = pp.detach().requires_grad_(True) if pw else None
        for _, p in params:
            p.grad = None
        y = fwd(xx, ppx)
        y.backward(gy)
        return [y.detach(), xx.grad] + [p.grad for _, p in params] + ([ppx.grad] if pw else [])

    def evalf():
        with torch.no_grad():
            return fwd(x, pp)

    def setskip(on):
        m.skip_masked_rows = on

    res = {}
    for on in (False, True):
        setskip(on)
        res[on] = ([t.clone() for t in step()], evalf().clone())
    setskip(True)
    again = ([t.clone() for t in step()], evalf().clone())
    worst = 0.0
    allequal = True
    for nm, a, b in zip(names + ["y_eval"], res[True][0] + [res[True][1]], res[False][0] + [res[False][1]]):
        eq = torch.equal(a, b)
        allequal &= eq
        r = ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()
        worst = max(worst, r) if not eq else worst
        extra = ""
        if a.dtype == torch.bfloat16 and not eq:
            ia, ib = a.view(torch.int16), b.view(torch.int16)
            extra = f" bit-diff {(ia != ib).float().mean().item():.2e}"
        if not eq or nm in ("y", "dx", "y_eval"):
            print(f"[acc {name}] {nm:24s} equal {eq} rel {r:.2e}{extra}", flush=True)
    det = all(torch.equal(a, b) for a, b in zip(again[0] + [again[1]], res[True][0] + [res[True][1]]))
    print(f"[acc {name}] all-equal {allequal} worst-rel {worst:.2e}; skip run-to-run bitwise {det}", flush=True)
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
        setskip(on)
        ke, kt = prof(evalf), prof(step)
        tag = "on " if on else "off"
        for lab, kk in (("eval", ke), ("train", kt)):
            for kn, v in sorted(kk.items(), key=lambda kv: -kv[1])[:14]:
                print(f"[kern {name} {tag} {lab}] {v:8.1f} us  {kn}", flush=True)
            print(f"[kern {name} {tag} {lab}] total {sum(kk.values()):.0f} us", flush=True)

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

    for lab, fn in (("eval", evalf), ("train", step)):
        t = {False: [], True: []}
        for rep in range(2):
            for on in (False, True):
                setskip(on)
                t[on].append(gtime(fn))
        print(f"[graph {name} {lab}] off {t[False][0]:.0f}/{t[False][1]:.0f}  on {t[True][0]:.0f}/{t[True][1]:.0f} us"
              f"  speedup {min(t[False]) / min(t[True]):.3f}x", flush=True)


for c in (sys.argv[1:] or list(CASES)):
    try:
        run_case(c)
    except Exception:
        import traceback
        traceback.print_exc()
    torch.cuda.empty_cache()
print("[done]", flush=True)
