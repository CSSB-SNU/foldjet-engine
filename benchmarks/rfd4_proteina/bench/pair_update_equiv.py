"""One upstream RFD4-Proteina PairReprUpdate (release widths: token 768, pair 256, tri_mult_c 256, no TriMul bias, hadamard write,
checkpointing none) against the same block after ``rfd4_engine.use_engine_trimul`` (the two TriMuls on the engine, cuda / triton).

Checks: state-dict keys and values identical before / after the swap (an upstream checkpoint loads into the swapped block and back);
bf16-mixed eval and train against a float64 gold of the upstream block (error = max|x - gold| / max|gold| of the output, d(x), d(pair) and
every weight gradient); CUDA-graph timing of the step (L2 flushed). One JSON line per (case, run), flushed; resumable.
"""

import argparse
import copy
import json
import math
import sys
import time
import types
import zlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _isolate  # noqa: E402  (the engine from the worktree only)

pkg = types.ModuleType("rfproteina")
pkg.__path__ = [str(HERE.parent / "upstream" / "src" / "rfproteina")]
sys.modules["rfproteina"] = pkg

from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402

import rfd4_engine  # noqa: E402


def randomize(module, gen):
    with torch.no_grad():
        for p in module.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen, device=p.device) / math.sqrt(p.shape[-1]))
            else:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen, device=p.device))


def rel_err(x, gold):
    if x is None:
        return float("nan")
    x, gold = x.double(), gold.double()
    if not torch.isfinite(x).all():
        return float("inf")
    den = gold.abs().max().item()
    return (x - gold).abs().max().item() / den if den > 0 else (x - gold).abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=520.0)
    args = ap.parse_args()
    t_start = time.time()
    print(f"[env] engine {_isolate.check()}", flush=True)
    torch._dynamo.config.cache_size_limit = 512
    torch._dynamo.config.recompile_limit = 512
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    flush_buf = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    out = Path(args.out)
    done = {json.loads(l)["case"] for l in out.read_text().splitlines()} if out.exists() else set()
    fh = out.open("a")

    def build(gen):
        m = PairReprUpdate(token_dim=768, pair_dim=256, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False,
                           pair_write="hadamard", checkpoint_tri_mult=False, tri_mult_backend="torch").to(dev).float()
        randomize(m, gen)
        return m

    # ---- state-dict round trip (CPU-cheap, once)
    if "statedict" not in done:
        gen = torch.Generator(device=dev).manual_seed(1)
        up = build(gen)
        sd_up = up.state_dict()
        sw = copy.deepcopy(up)
        n = rfd4_engine.use_engine_trimul(sw, backend="cuda")
        sd_sw = sw.state_dict()
        same_keys = sorted(sd_up) == sorted(sd_sw)
        same_vals = same_keys and all(torch.equal(sd_up[k].float(), sd_sw[k].float()) for k in sd_up)
        # load the upstream checkpoint into a swapped block built from DIFFERENT weights, then compare
        other = build(torch.Generator(device=dev).manual_seed(2))
        rfd4_engine.use_engine_trimul(other, backend="cuda")
        missing, unexpected = other.load_state_dict(sd_up, strict=True)
        reload_ok = all(torch.equal(other.state_dict()[k].float(), sd_up[k].float()) for k in sd_up)
        rec = {"case": "statedict", "swapped": n, "same_keys": same_keys, "same_values": same_vals, "load_ok": reload_ok,
               "missing": list(missing), "unexpected": list(unexpected)}
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(f"[statedict] swapped {n} keys-equal {same_keys} values-equal {same_vals} upstream-ckpt-load {reload_ok}", flush=True)

    def timed(step):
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
            with torch.cuda.graph(g, stream=s):   # the warm-up stream: the fresh module's AccumulateGrad nodes are bound to it
                step()
            run = g.replay
        except Exception as e:   # noqa: BLE001
            how, run = f"eager ({type(e).__name__})", step
            torch.cuda.synchronize()
        ts = []
        for _ in range(30):
            flush_buf.zero_()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); run(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        return sorted(ts)[15], how

    for mode in ("eval", "train"):
        for B, L in ((1, 256), (1, 384), (4, 256), (4, 384), (1, 512)):
            key = f"{mode}|B{B}|L{L}"
            if key in done:
                continue
            if time.time() - t_start > args.deadline:
                print(f"[deadline] stop before {key}", flush=True); fh.close(); return
            train = mode == "train"
            gen = torch.Generator(device=dev).manual_seed(zlib.crc32(key.encode()))
            up = build(gen).train(train)
            x = torch.randn((B, L, 768), generator=gen, device=dev).to(torch.bfloat16)
            z = torch.randn((B, L, L, 256), generator=gen, device=dev).to(torch.bfloat16)
            mask = (torch.arange(L, device=dev) < L - L // 8).expand(B, L).float().contiguous()
            gz = torch.randn((B, L, L, 256), generator=gen, device=dev).to(torch.bfloat16) if train else None

            def call(m, xx, zz, autocast):
                xx, zz = xx.detach().requires_grad_(train), zz.detach().requires_grad_(train)
                ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else torch.autocast("cuda", enabled=False)
                with torch.set_grad_enabled(train), ctx:
                    y = m(xx, zz, mask.to(zz.dtype) if not autocast else mask)
                return y, xx, zz

            def measure(m, y, xx, zz):
                errs_in = {"out": y.detach()}
                if train:
                    for p in m.parameters():
                        p.grad = None
                    y.backward(gz.to(y.dtype))
                    errs_in["d_x"], errs_in["d_pair"] = xx.grad, zz.grad
                    for k, p in getattr(m, "_orig_mod", m).state_dict(keep_vars=True).items():
                        if isinstance(p, torch.nn.Parameter) and p.requires_grad:
                            errs_in[k] = p.grad
                return errs_in

            gold_m = copy.deepcopy(up).double()
            yg, xg, zg = call(gold_m, x.double(), z.double(), False)
            gold = {k: v.detach() for k, v in measure(gold_m, yg, xg, zg).items() if v is not None}
            del gold_m, yg, xg, zg

            runs = {"upstream": up}
            # the release configuration: TriMul on cuEquivariance, the block under torch.compile
            rel = copy.deepcopy(up)
            for t in (rel.tri_mult_out, rel.tri_mult_in):
                t.set_backend("cuequivariance")
            runs["upstream:release"] = torch.compile(rel, dynamic=False)
            for be in ("pytorch", "cuda", "triton"):
                sw = copy.deepcopy(up)
                rfd4_engine.use_engine_trimul(sw, backend=be)
                runs[f"engine-trimul:{be}"] = sw.train(train)
            # the release's way of running the block (torch.compile) with the engine TriMul inside
            swc = copy.deepcopy(up)
            rfd4_engine.use_engine_trimul(swc, backend="cuda")
            runs["engine-trimul:cuda+compile"] = torch.compile(swc.train(train), dynamic=False)
            res = {}
            for name, m in runs.items():
                rec = {"case": key, "run": name, "mode": mode, "B": B, "L": L}
                try:
                    y, xx, zz = call(m, x, z, True)
                    got = measure(m, y, xx, zz)
                    rec["errs"] = {k: rel_err(got.get(k), g) for k, g in gold.items()}

                    # fresh leaves for the capture (a compiled module: compile a copy of its original)
                    tm = torch.compile(copy.deepcopy(m._orig_mod), dynamic=False) if hasattr(m, "_orig_mod") else copy.deepcopy(m)

                    def step(m=tm):
                        y, _, _ = call(m, x, z, True)
                        if train:
                            for p in m.parameters():
                                p.grad = None
                            y.backward(gz)
                    rec["median_ms"], rec["timed_as"] = timed(step)
                    rec["status"] = "ok"
                except Exception as e:   # noqa: BLE001
                    rec["status"], rec["reason"] = "error", f"{type(e).__name__}: {str(e)[:300]}"
                res[name] = rec
                torch.cuda.empty_cache()
            ref = res["upstream"].get("errs", {})
            for name, rec in res.items():
                if rec["status"] == "ok":
                    ratios = {k: e / max(ref.get(k, 0.0), 8e-3) for k, e in rec["errs"].items()}
                    worst = max(ratios, key=lambda k: ratios[k] if ratios[k] == ratios[k] else float("inf"))
                    r = ratios[worst]
                    rec["light"] = "GREEN" if r <= 1 else "YELLOW" if r <= 5 else "RED"
                    rec["worst"], rec["worst_ratio"] = worst, r
                    rec["speedup_vs_upstream"] = res["upstream"]["median_ms"] / rec["median_ms"]
                    msg = (f"{rec['light']} worst {worst} x{r:.2f} out-err {rec['errs']['out']:.2e} "
                           f"{rec['median_ms']:.3f} ms ({rec['timed_as'][:5]}) x{rec['speedup_vs_upstream']:.2f}")
                else:
                    msg = rec["reason"]
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                print(f"[{key}] {name:20s} {rec['status']:6s} {msg}", flush=True)
    fh.close()
    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
