"""RFD4-Proteina TriMul (upstream openfold-style TriangleMultiplication{Outgoing,Incoming}, c_z = c_hidden = 256, no biases) against the
engine's TriangleMultiplication(d_pair=256, d_hidden=256, p_drop=0) on the same weights and inputs.

Per case (direction, dtype, mode, B, L): a float64 gold of the UPSTREAM module (same rounded weights / inputs), then every run at the case
dtype: upstream torch (the reference), engine pytorch / cuda / triton / cueq. Measured tensors: the residual output pair + update (what
PairReprUpdate adds), in train also d(pair) and every weight gradient (upstream names). Error = max|x - gold| / max|gold|; light by the
engine's rule with the upstream reference: tol = max(err_upstream, fixed[dtype]). Then CUDA-graph timing (L2 flushed) of the step.

One JSON line per (case, run) appended to --out and flushed; cases already in --out are skipped (resumable); no new case after --deadline s.
"""

import argparse
import importlib
import json
import math
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  (the engine from the worktree only)

import torch  # noqa: E402

UPSTREAM_SRC = Path(__file__).resolve().parents[1] / "upstream" / "src"

# upstream name -> engine name (layer_norm_*.bias do not exist upstream: tri_mult_bias false)
NAME_MAP = {
    "linear_a_p.weight": "to_left.weight",
    "linear_a_g.weight": "to_left_gate.weight",
    "linear_b_p.weight": "to_right.weight",
    "linear_b_g.weight": "to_right_gate.weight",
    "linear_g.weight": "to_gate.weight",
    "linear_z.weight": "to_out.weight",
    "layer_norm_in.weight": "ln_pair.weight",
    "layer_norm_out.weight": "ln_out.weight",
}
CZ, CH = 384, 256   # the release flow model: pair_repr_dim 384, tri_mult_c 256
FIXED = {"float32": 1e-5, "master": 8e-3}


def load_upstream():
    """The upstream TriMul file without running rfproteina/__init__.py (it imports atomworks and the data pipeline)."""
    pkg = types.ModuleType("rfproteina")
    pkg.__path__ = [str(UPSTREAM_SRC / "rfproteina")]
    sys.modules["rfproteina"] = pkg
    return importlib.import_module("rfproteina.nn.modules.openfold_modules.triangular_multiplicative_update")


def randomize(module, gen):
    """The engine measurer's redraw: matrices N(0, 1/fan_in), 1-D weights 1 + 0.1 N (no zero-initialised gate hides the math)."""
    with torch.no_grad():
        for p in module.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen, device=p.device) / math.sqrt(p.shape[-1]))
            else:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen, device=p.device))


def rel_err(x, gold):
    x, gold = x.double(), gold.double()
    if not torch.isfinite(x).all():
        return float("inf")
    den = gold.abs().max().item()
    num = (x - gold).abs().max().item()
    return num / den if den > 0 else num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="256,320,384,512")
    ap.add_argument("--batches", default="1,4")
    ap.add_argument("--deadline", type=float, default=540.0)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True   # the engine's rule: TF32 on for every backend
    torch.backends.cudnn.allow_tf32 = True

    import foldjet_engine
    from foldjet_engine.modules import TriangleMultiplication
    from foldjet_engine.modules.primitives import BackendUnsupported

    torch._dynamo.config.cache_size_limit = 512
    torch._dynamo.config.recompile_limit = 512
    up_mod = load_upstream()
    print(f"[env] engine {_isolate.check()} torch {torch.__version__} gpu {torch.cuda.get_device_name()} "
          f"upstream cueq: {up_mod._CUEQ_UNAVAILABLE or 'available'}", flush=True)

    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add(r["case"])
    fh = out_path.open("a")
    dev = torch.device("cuda")
    flush_buf = torch.empty(256 << 20, dtype=torch.uint8, device=dev)

    def timed(step):
        """Median ms of a CUDA-graph replay of ``step`` (eager on capture failure), L2 flushed before every call."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        how = "graph"
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            run = g.replay
        except Exception as e:   # noqa: BLE001
            how = f"eager ({type(e).__name__}: {str(e)[:120]})"
            torch.cuda.synchronize()
            run = step
        ts = []
        for _ in range(args.iters):
            flush_buf.zero_()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); run(); b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        ts.sort()
        return ts[len(ts) // 2], how

    for direction in ("outgoing", "incoming"):
        up_cls = up_mod.TriangleMultiplicationOutgoing if direction == "outgoing" else up_mod.TriangleMultiplicationIncoming
        for dtype in ("master",):   # the engine H100 TriMul is bf16 only
            for mode in ("eval", "train"):
                for B in map(int, args.batches.split(",")):
                    for L in map(int, args.lengths.split(",")):
                        key = f"{direction}|{dtype}|{mode}|B{B}|L{L}"
                        if key in done:
                            continue
                        if time.time() - start > args.deadline:
                            print(f"[deadline] stop before {key}", flush=True)
                            fh.close()
                            return
                        run_case(key, up_cls, TriangleMultiplication, BackendUnsupported, direction, dtype, mode, B, L, dev,
                                 timed, fh)
    fh.close()
    print("[all done]", flush=True)


def run_case(key, up_cls, Engine, BackendUnsupported, direction, dtype, mode, B, L, dev, timed, fh):
    t0 = time.time()
    import zlib
    gen = torch.Generator(device=dev).manual_seed(zlib.crc32(key.encode()))
    up = up_cls(CZ, CH, bias=False, backend="torch").to(dev).float()
    randomize(up, gen)
    act = torch.bfloat16 if dtype == "master" else torch.float32
    pair = torch.randn((B, L, L, CZ), generator=gen, device=dev).to(act)
    keep = torch.arange(L, device=dev) < L - L // 8
    mask1 = keep.expand(B, L).contiguous()
    gup = torch.randn((B, L, L, CZ), generator=gen, device=dev).to(act) if mode == "train" else None
    train = mode == "train"

    def up_run(module, x, autocast):
        x = x.detach().requires_grad_(train)
        m2 = (mask1[:, :, None] & mask1[:, None, :]).to(x.dtype)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else torch.autocast("cuda", enabled=False)
        with torch.set_grad_enabled(train), ctx:
            y = x + module(x, m2)
        return y, x

    def grads_of(module, x, y, names):
        for p in module.parameters():
            p.grad = None
        y.backward(gup.to(y.dtype))
        params = dict(getattr(module, "_orig_mod", module).named_parameters())   # a compiled module: its original's names
        return {"d_pair": x.grad, **{u: params[e].grad for u, e in names.items()}}

    # gold: upstream in float64 on the same (rounded) weights and inputs
    gold_m = up_cls(CZ, CH, bias=False, backend="torch").to(dev)
    gold_m.load_state_dict(up.state_dict())
    gold_m.double().train(train)
    yg, xg = up_run(gold_m, pair.double(), False)
    gold = {"out": yg.detach()}
    if train:
        gold.update({k: v.detach() for k, v in grads_of(gold_m, xg, yg, {u: u for u in NAME_MAP}).items()})
    del gold_m, yg, xg

    runs = {}
    # upstream torch at the case dtype (the reference: bf16-mixed = fp32 weights under bf16 autocast)
    up.train(train)
    runs["upstream"] = (up, lambda m, x: up_run(m, x, dtype == "master"), {u: u for u in NAME_MAP})
    if dtype == "master" and train:   # cuEquivariance 0.12 inference TriMul segfaults at 384 / 256 under compile: training only
        # the release configuration: tri_mult_backend cuequivariance under torch.compile (the trunk's blocks are compiled; upstream's
        # cuEquivariance TriMul runs only in training or under a compile, else its torch formula)
        rel = up_cls(CZ, CH, bias=False, backend="cuequivariance").to(dev).float()
        rel.load_state_dict(up.state_dict())
        rel.train(train)
        runs["upstream:release"] = (torch.compile(rel, dynamic=False), lambda m, x: up_run(m, x, True), {u: u for u in NAME_MAP})
    eng_base = Engine(CZ, d_hidden=CH, outgoing=(direction == "outgoing"), p_drop=0.0).to(dev).float()
    sd = {e: up.state_dict()[u] for u, e in NAME_MAP.items()}
    sd["ln_pair.bias"] = torch.zeros(CZ, device=dev)
    sd["ln_out.bias"] = torch.zeros(CH, device=dev)
    eng_base.load_state_dict(sd)
    eng_base.ln_pair.bias.requires_grad_(False)   # upstream has no LN bias: frozen at zero
    eng_base.ln_out.bias.requires_grad_(False)
    if dtype == "master":
        eng_base.set_master_weights()

    def eng_run(module, x):
        x = x.detach().requires_grad_(train)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "master" else torch.autocast("cuda", enabled=False)
        with torch.set_grad_enabled(train), ctx:
            y = module(x, mask1)
        return y, x

    import copy
    for be in ("pytorch", "cuda", "triton", *(("cueq",) if train else ())):   # cuEquivariance 0.12 inference segfaults at 384 / 256 from L384
        m = copy.deepcopy(eng_base).set_backend(be).train(train)
        runs[f"engine:{be}"] = (m, eng_run, NAME_MAP)

    results = {}
    for name, (m, fn, names) in runs.items():
        print(f"[{key}] start {name}", flush=True)
        rec = {"case": key, "run": name, "direction": direction, "dtype": dtype, "mode": mode, "B": B, "L": L}
        try:
            y, x = fn(m, pair)
            errs = {"out": rel_err(y.detach(), gold["out"])}
            if train:
                for k, v in grads_of(m, x, y, names).items():
                    errs[k] = float("nan") if v is None else rel_err(v, gold[k])
            rec["errs"] = errs
            del y, x

            def step(m=m, fn=fn, names=names):
                y, x = fn(m, pair)
                if train:
                    for p in m.parameters():
                        p.grad = None
                    y.backward(gup.to(y.dtype))
            rec["median_ms"], rec["timed_as"] = timed(step)
            rec["status"] = "ok"
        except BackendUnsupported as e:
            rec["status"], rec["reason"] = "unsupported", str(e)[:300]
        except torch.OutOfMemoryError:
            rec["status"] = "oom"
        except Exception as e:   # noqa: BLE001
            rec["status"], rec["reason"] = "error", f"{type(e).__name__}: {str(e)[:300]}"
        results[name] = rec
        torch.cuda.empty_cache()

    ref = results["upstream"].get("errs", {})
    up_ms = results["upstream"].get("median_ms")
    for name, rec in results.items():
        if rec["status"] == "ok":
            worst, light = None, "GREEN"
            for t, e in rec["errs"].items():
                tol = max(ref.get(t, 0.0), FIXED[dtype])
                r = e / tol if tol > 0 else float("inf")
                if worst is None or not (r <= worst[1]):
                    worst = (t, r)
            r = worst[1]
            light = "GREEN" if r <= 1 else "YELLOW" if r <= 5 else "RED"
            rec["light"], rec["worst"], rec["worst_ratio"] = light, worst[0], r
            if up_ms:
                rec["speedup_vs_upstream"] = up_ms / rec["median_ms"]
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        brief = (f"{rec.get('light', '')} worst {rec.get('worst')} x{rec.get('worst_ratio', 0):.2f} "
                 f"{rec.get('median_ms', 0):.3f} ms ({rec.get('timed_as', '')[:5]}) x{rec.get('speedup_vs_upstream', 0):.2f}"
                 if rec["status"] == "ok" else rec.get("reason", ""))
        print(f"[{key}] {name:15s} {rec['status']:11s} {brief}", flush=True)
    print(f"[{key}] case {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
