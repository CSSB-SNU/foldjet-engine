"""TriMul row-pad route vs the default route, same process (H100).

usage: python ladder.py MODE OUT.jsonl D L1,L2,... [--B 1] [--out both|0|1] [--rounds 5]
MODE speed: per (direction, L): default route vs row-pad route interleaved ABAB (min of per-round medians, warm CUDA graph, unpadded
            masks as the judge's speed measure), plus the pytorch backend.
MODE acc:   per (direction, L): both routes vs the fp64 pytorch gold, padded masks (L // 8 masked rows) and unpadded;
            rms_rel = ||x - g|| / ||g||, max_rel = max|x - g| / max|g|, and the bf16 pytorch backend for scale.
Resumable (cells already in OUT.jsonl are skipped).  D 64 / 128 switch ``ROWPAD_FROM``; D 256 / 384 / 512 switch ``ROWPAD_EVEN128`` + ``ROWPAD_ODD64``.
"""

import copy
import json
import os
import sys
import time

import torch

from foldjet_engine.kernels.integrations import trimul_h100 as TH
from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed as S
from foldjet_engine.modules.primitives import unpadded_masks

_FROM0 = dict(TH.ROWPAD_FROM)


_NEW = (dict(TH.ROWPAD_B1_LENGTHS), dict(TH.ROWPAD_BATCH_FROM), dict(TH.ROWPAD_ODD64_FROM))


def set_old(old):
    """old: the route table before this branch (row-pad from ROWPAD_FROM, odd 64 from L192 for one sample only)."""
    TH.ROWPAD_B1_LENGTHS.clear(); TH.ROWPAD_BATCH_FROM.clear()
    TH.ROWPAD_ODD64_FROM.clear()
    if old:
        TH.ROWPAD_ODD64_FROM.update({128: 192})
    else:
        TH.ROWPAD_B1_LENGTHS.update(_NEW[0]); TH.ROWPAD_BATCH_FROM.update(_NEW[1]); TH.ROWPAD_ODD64_FROM.update(_NEW[2])


def set_route(d, rowpad):
    if os.environ.get("FINAL"):
        set_old(rowpad)
        return
    if d in _FROM0:
        TH.ROWPAD_FROM[d] = 64 if rowpad else _FROM0[d]
    else:
        TH.ROWPAD_EVEN128 = bool(rowpad)
        TH.ROWPAD_ODD64 = bool(rowpad)
        from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB

        HB.ROWPAD_EVEN128 = bool(rowpad)
        HB.ROWPAD_ODD64 = bool(rowpad)


def make_case(d, outgoing, L, B):
    return C.Case(row=0, module="TriangleMultiplication", model="", stream="token_pair", kwargs={"d_pair": d, "outgoing": outgoing},
                  length=L, depth=None, samples=B, dtype="master", mode="eval", seed=0)


def errs(x, g):
    x, g = x.double(), g.double()
    return {"rms_rel": float(((x - g) ** 2).sum().sqrt() / (g**2).sum().sqrt()), "max_rel": float((x - g).abs().max() / g.abs().max())}


def first(out):
    return out if isinstance(out, torch.Tensor) else out[0]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode, outp, d, lens = args[0], args[1], int(args[2]), [int(x) for x in args[3].split(",")]
    flag = lambda k, v: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else v  # noqa: E731
    B, rounds, outs = int(flag("--B", 1)), int(flag("--rounds", 5)), flag("--out", "both")
    dirs = [True, False] if outs == "both" else [bool(int(outs))]
    done = set()
    if os.path.exists(outp):
        for line in open(outp):
            r = json.loads(line)
            done.add((r["mode"], r["d"], r["outgoing"], r["L"], r["B"]))
    dev = torch.device("cuda")
    timer = S._Timer(dev, True)
    for L in lens:
        for outgoing in dirs:
            if (mode, d, outgoing, L, B) in done:
                continue
            rec = {"mode": mode, "d": d, "outgoing": outgoing, "L": L, "B": B}
            t0 = time.time()
            try:
                case = make_case(d, outgoing, L, B)
                set_route(d, False)
                base = C.build(case, device=dev)
                if mode == "speed":
                    with unpadded_masks():
                        inputs = C.inputs(case, base, device=dev)
                    steps, times = {}, {"default": [], "rowpad": [], "pytorch": []}
                    for v, backend in (("default", "cuda"), ("rowpad", "cuda"), ("pytorch", "pytorch")):
                        set_route(d, v == "rowpad")
                        steps[v] = S.make_step(copy.deepcopy(base), {k: (x.clone() if isinstance(x, torch.Tensor) else x) for k, x in inputs.items()},
                                               backend=backend, train=False, autocast=C.autocast(case), seed=0, compile_mode=None,
                                               keep_expanded=False)
                    for r in range(rounds):
                        for v in ("default", "rowpad", "pytorch"):
                            if v == "pytorch" and r >= 2:
                                continue
                            set_route(d, v == "rowpad")
                            times[v].append(S.measure(steps[v], timer, timing="graph", warmup=3, iterations=30)["median_ms"] * 1e3)
                    for v, ts in times.items():
                        rec[f"{v}_us"] = min(ts)
                        rec[f"{v}_spread"] = (max(ts) - min(ts)) / min(ts)
                    rec["ratio"] = rec["rowpad_us"] / rec["default_us"]
                else:
                    res = {}
                    for padded in (True, False):
                        if padded:
                            inputs = C.inputs(case, base, device=dev)
                        else:
                            with unpadded_masks():
                                inputs = C.inputs(case, base, device=dev)
                        gold_in = {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in inputs.items()}
                        with torch.no_grad():
                            gold = first(C.clone(base).double()(**gold_in))
                            ref = None
                            with torch.autocast("cuda", dtype=C.autocast(case)) if C.autocast(case) is not None else torch.autocast("cuda", enabled=False):
                                ref = first(C.clone(base).set_backend("pytorch")(**inputs))
                            cell = {"pytorch_bf16": errs(ref, gold)}
                            outs_ = {}
                            for v in os.environ.get("ROUTES", "default,rowpad").split(","):
                                set_route(d, v == "rowpad")
                                with torch.autocast("cuda", dtype=C.autocast(case)) if C.autocast(case) is not None else torch.autocast("cuda", enabled=False):
                                    o = first(C.clone(base).set_backend("cuda")(**inputs))
                                torch.cuda.synchronize()
                                outs_[v] = o
                                cell[v] = errs(o, gold)
                            if len(outs_) == 2:
                                cell["rowpad_vs_default"] = errs(outs_["rowpad"], outs_["default"])
                        res["padded" if padded else "full"] = cell
                        del gold, gold_in, ref, outs_
                    rec["acc"] = res
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            finally:
                set_route(d, False)
                base = inputs = steps = None
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            rec["wall_s"] = round(time.time() - t0, 1)
            with open(outp, "a") as sink:
                sink.write(json.dumps(rec, default=str) + "\n")
            print(json.dumps(rec, default=str)[:400], flush=True)


if __name__ == "__main__":
    main()
