"""The upstream ``rfd4-generate`` CLI with the released weights, its trunk step optionally on ``RFD4Trunk``.

    FJ_MODE=upstream|engine|compare [FJ_BACKEND=cuda] [FJ_TRIMUL=cuda] python pipeline.py <rfd4-generate overrides>

``compare`` continues with upstream's outputs and, on every FJ_EVERY-th trunk call of the real run, prints the error of upstream under the
pipeline's autocast and of the module, both against upstream in fp32. Needs the upstream ``src`` on PYTHONPATH. Padded token counts must be
ones the kernels take (``compile_lengths=[256,384,512]``); torch.compile itself is left off in every mode.
"""

from __future__ import annotations

import atexit
import os
import sys
import time

import torch

from foldjet_engine.modules import RFD4Trunk, load_rfd4_trunk_state_dict

MODE = os.environ["FJ_MODE"]
BACKEND = os.environ.get("FJ_BACKEND", "cuda")
TRIMUL = os.environ.get("FJ_TRIMUL") or None
EVERY = int(os.environ.get("FJ_EVERY", "37"))
LIMIT = int(os.environ.get("FJ_LIMIT", "12"))
DUMP = os.environ.get("FJ_DUMP")  # compare mode: also save the compared calls' inputs here

calls = {"n": 0, "seconds": 0.0, "compared": []}


def engine_for(llt, device):
    module = getattr(llt, "_foldjet_trunk", None)
    if module is None:
        with torch.inference_mode(False):  # normal tensors, as a model built before the sampling loop has
            module = RFD4Trunk(backend=BACKEND, trimul_backend=TRIMUL)
            load_rfd4_trunk_state_dict(module, llt.state_dict())
            module = module.to(device).eval()
        llt.__dict__["_foldjet_trunk"] = module  # outside the module tree: the pipeline's state dict stays upstream's
        print(f"[foldjet] released trunk loaded strictly: {len(module.state_dict())} tensors; backend {BACKEND}, trimul {TRIMUL or BACKEND}")
    return module


def masked_error(a, b, mask):
    keep = mask if a.dim() == 3 else mask[:, :, None] & mask[:, None, :]
    a, b = a.double()[keep], b.double()[keep]
    return float((a - b).norm() / b.norm()), float((a - b).abs().max() / b.abs().max())


def patch() -> None:
    from rfproteina.nn.local_latents_transformer import LocalLatentsTransformer as LLT

    upstream_step = LLT._trunk_step
    LLT.reserve_shape_cache = lambda self, lengths: None  # pad to the buckets, run eager

    def step(self, s, z, c, seq_mask):
        calls["n"] += 1
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = engine_for(self, s.device)(s, z, c, seq_mask.bool()) if MODE == "engine" else upstream_step(self, s, z, c, seq_mask)
        torch.cuda.synchronize()
        calls["seconds"] += time.perf_counter() - start
        if MODE == "compare" and (calls["n"] - 1) % EVERY == 0 and len(calls["compared"]) < LIMIT:
            mask = seq_mask.bool()
            ours = engine_for(self, s.device)(s, z, c, mask)
            with torch.autocast("cuda", enabled=False):
                gold = upstream_step(self, s.float(), z.float(), c.float(), seq_mask)
            row = {}
            for name, g, u, o in zip(("s", "z"), gold, out, ours, strict=True):
                row[name] = (masked_error(u, g, mask), masked_error(o, g, mask))
            calls["compared"].append(row)
            if DUMP:
                calls.setdefault("inputs", []).append(tuple(t.detach().cpu() for t in (s, z, c, mask)))
                torch.save(calls["inputs"], DUMP)
            if len(calls["compared"]) == 1:
                print(f"[foldjet] trunk inputs s {s.dtype} z {z.dtype} c {c.dtype} {tuple(z.shape)}; upstream returns {out[0].dtype} {out[1].dtype}")
        return out

    LLT._trunk_step = step


def report() -> None:
    print(f"[foldjet] mode {MODE}: {calls['n']} trunk calls, {calls['seconds']:.1f} s in them (eager)")
    rows = calls["compared"]
    for name in ("s", "z") if rows else ():
        ratios = [o[0] / u[0] for u, o in (r[name] for r in rows)]
        peak = [o[1] / u[1] for u, o in (r[name] for r in rows)]
        base = [r[name][0][0] for r in rows]
        print(f"[foldjet] {name}: {len(rows)} calls; upstream bf16 rms error vs fp32 {min(base):.1e}..{max(base):.1e}; "
              f"module / upstream rms {min(ratios):.2f}..{max(ratios):.2f}, max {min(peak):.2f}..{max(peak):.2f}")


if __name__ == "__main__":
    patch()
    atexit.register(report)
    from script_utils.entrypoints import generate

    sys.argv = ["rfd4-generate", *sys.argv[1:]]
    generate()
