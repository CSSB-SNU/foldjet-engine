"""P / G regeneration A/B (h100_b200style.REGEN_PG): keep P / G (off, the previous path) vs regenerate them in the backward (on).

Paths: the plain engine TriMul (outgoing, incoming) and the pair-write outgoing TriMul (h100_b200style_pairwrite); masks: release (<240)
and variable lengths; skip_masked_rows off / on. Per case: y, dx (dz, dpp) and every trained gradient torch.equal off vs on; the P / G the
gate backward reads equal (unmasked pair rows when skipping: masked rows are never written / read); on run-to-run bitwise; saved bytes of
the autograd node and the step's peak memory; with TIME=1 the CUDA-graph train fwd+bwd time off / on. argv: case names (default all).
"""
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402

import torch  # noqa: E402
from foldjet_engine.modules import TriangleMultiplication  # noqa: E402
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as K  # noqa: E402
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_bwd_rows as RW  # noqa: E402
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_pairwrite as PW  # noqa: E402

print("[env]", _isolate.check(), torch.cuda.get_device_name(), flush=True)
dev = torch.device("cuda")
D, H = 384, 256
TIME = os.environ.get("TIME") == "1"
B = int(os.environ.get("B", "4"))
if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
    torch.autograd.graph.set_override_stale_capture_stream(True)

# the gate backward's P / G operands, captured
CAP = {"on": False, "pg": []}
_gate = RW.gate_bwd


def _gate_cap(aux, dy, pv, gv, *a, **k):
    if CAP["on"]:
        CAP["pg"].append((pv.clone(), gv.clone()))
    return _gate(aux, dy, pv, gv, *a, **k)


RW.gate_bwd = _gate_cap
NREGEN = [0]
_regen = K.regen_pg


def _regen_count(*a, **k):
    NREGEN[0] += 1
    return _regen(*a, **k)


K.regen_pg = _regen_count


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


MASKS = {"rel": lambda: [240] * B, "var": lambda: ([256, 200, 129, 77] * B)[:B]}


def run_case(path, mname, skip, N=256):
    lens = MASKS[mname]()
    m = make_module(path != "incoming")
    m.skip_masked_rows = skip
    mask = (torch.arange(N, device=dev)[None, :] < torch.tensor(lens, device=dev)[:, None]).contiguous()
    pmask = (mask[:, :, None] & mask[:, None, :])[..., None]
    g = torch.Generator(device=dev).manual_seed(1)
    x = (torch.randn(B, N, N, D, generator=g, device=dev) * pmask).bfloat16()
    gy = torch.randn(B, N, N, D, generator=g, device=dev).bfloat16()
    pp = torch.randn(B, N, 2 * D, generator=g, device=dev).bfloat16()
    params = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    pw = path == "pairwrite"
    names = ["y", "dx"] + [n for n, _ in params] + (["dpp"] if pw else [])
    tag = f"{path} {mname} skip{int(skip)} B{B}"
    saved = {}

    def pack(t):
        saved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    def step(measure=False):
        xx = x.detach().requires_grad_(True)
        ppx = pp.detach().requires_grad_(True)
        for _, p in params:
            p.grad = None
        if measure:
            saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack if measure else (lambda t: t), lambda t: t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = PW.trimul_pair_write(m, xx, ppx, mask) if pw else m(xx, mask)
        if measure:
            torch.cuda.synchronize()
            fwd_peak = torch.cuda.max_memory_allocated()
        y.backward(gy)
        out = [y.detach(), xx.grad] + [p.grad for _, p in params] + ([ppx.grad] if pw else [])
        return (out, fwd_peak) if measure else out

    res, pg, mem = {}, {}, {}
    for on in (False, True):
        K.REGEN_PG = on
        NREGEN[0] = 0
        CAP["on"], CAP["pg"] = True, []
        res[on] = [t.clone() for t in step()]
        CAP["on"] = False
        pg[on] = CAP["pg"]
        nreg = NREGEN[0]
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        _, fwd_peak = step(measure=True)
        torch.cuda.synchronize()
        mem[on] = (sum(saved.values()) / 2**20, (fwd_peak - base) / 2**20, (torch.cuda.max_memory_allocated() - base) / 2**20, nreg)
    again = [t.clone() for t in step()]
    allequal = True
    for nm, a, b in zip(names, res[True], res[False]):
        eq = torch.equal(a, b)
        allequal &= eq
        if not eq:
            r = ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()
            print(f"[acc {tag}] {nm:24s} DIFFERS rel {r:.2e}", flush=True)
    # P / G: unmasked pair rows (skip on: masked pair rows are neither written by K3 nor read by the gate backward)
    rows = mask.reshape(-1).repeat_interleave(N) if skip else torch.ones(B * N * N, dtype=torch.bool, device=dev)
    pgeq = len(pg[True]) == len(pg[False]) == 1 and all(torch.equal(a[rows], b[rows]) for a, b in zip(pg[True][0], pg[False][0]))
    det = all(torch.equal(a, b) for a, b in zip(again, res[True]))
    print(f"[acc {tag}] outputs+grads all-equal {allequal} ({len(names)} tensors); P/G equal {pgeq}; regen calls off/on "
          f"{mem[False][3]}/{mem[True][3]}; on run-to-run bitwise {det}", flush=True)
    print(f"[mem {tag}] saved MiB off {mem[False][0]:.0f} on {mem[True][0]:.0f}; fwd peak MiB off {mem[False][1]:.0f} on {mem[True][1]:.0f};"
          f" step peak MiB off {mem[False][2]:.0f} on {mem[True][2]:.0f}", flush=True)
    if not TIME:
        return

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
    for rep in range(3):
        for on in (False, True):
            K.REGEN_PG = on
            t[on].append(gtime(step))
    print(f"[time {tag} train fwd+bwd graph] off {' / '.join(f'{v:.0f}' for v in t[False])}  on {' / '.join(f'{v:.0f}' for v in t[True])} us"
          f"  on/off (min) {min(t[True]) / min(t[False]):.3f}  (+{min(t[True]) - min(t[False]):.0f} us)", flush=True)


cases = sys.argv[1:] or [f"{p}:{mk}" for p in ("outgoing", "incoming", "pairwrite") for mk in ("rel", "var")]
for c in cases:
    p, mk = c.split(":")
    for skip in (False, True):
        try:
            run_case(p, mk, skip)
        except Exception:
            import traceback
            traceback.print_exc()
        torch.cuda.empty_cache()
K.REGEN_PG = True
print("[done]", flush=True)
