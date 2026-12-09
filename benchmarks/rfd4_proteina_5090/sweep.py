"""Launch tables for RFD4-Proteina's private Triton kernels (no registry module reaches them, so ``kernels/_pretune`` cannot drive them):
the kernels are called at the model's shapes with ``_launch_config.PRETUNE`` set, every candidate of the family's ``candidates.json`` is
timed at every launch (``do_bench``, L2 flushed, median) and the four fastest are written to ``configs/<gpu>.json``.

    python sweep.py --family rfd4_pair_transition [--eval-only]

``--eval-only`` leaves the training entries as they are.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch

from foldjet_engine.kernels import _launch_config as LC
from foldjet_engine.kernels._pretune import _dump_table, candidates_of, install_shape_recorder, table_key

# one inference length per row bucket of the shape key (other lengths use the bucket below)
LENGTHS_EVAL, LENGTHS_TRAIN = (128, 256, 384, 512, 768), (256, 384, 512)


class Sweep:
    def __init__(self):
        self.results = {}

    def configured(self, k, gpu, key, named, kwargs, every, launch, time_one):
        tk = table_key(key)
        assert tk is not None, (k.op, key)
        ident = (gpu, k.op, tk)
        if ident not in self.results:
            ranked = []
            for c in candidates_of(k):
                cfg = LC._cfg(c)
                try:
                    launch(cfg)
                    ranked.append({**c, "ms": round(time_one(cfg), 6)})
                except Exception as e:  # a candidate that does not compile / fit
                    print(f"    {k.op} {tk} {c}: {type(e).__name__}", flush=True)
            self.results[ident] = sorted(ranked, key=lambda c: c["ms"])[:4]
            best = self.results[ident][0]
            print(f"{k.op} {tk}: {best['ms']:.3f} ms {best['kwargs']} w{best.get('num_warps')} s{best.get('num_stages')} "
                  f"(first candidate {next(c['ms'] for c in ranked if c['kwargs'] == candidates_of(k)[0]['kwargs']):.3f})", flush=True)  # fmt: skip
        return LC._cfg(self.results[ident][0])


def drive_pair_transition(dev):
    from foldjet_engine.kernels.rfd4_pair_transition.triton.main import pair_transition

    d, hid = 384, 768
    g = torch.Generator(device=dev).manual_seed(0)
    params = [torch.randn(*s, device=dev, generator=g) / s[-1] ** 0.5 for s in ((d,), (d,), (hid, d), (hid,), (d, hid), (d,))]
    gamma, beta = 1 + params[0], params[1]
    for n in LENGTHS_EVAL:
        z = torch.randn(1, n, n, d, device=dev, generator=g).bfloat16()
        m = torch.ones(1, n, n, device=dev)
        with torch.no_grad():
            pair_transition(z, m, gamma, beta, *params[2:])
        if n in TRAIN:
            ps = [p.clone().requires_grad_() for p in (gamma, beta, *params[2:])]
            x = z.clone().requires_grad_()
            pair_transition(x, m, *ps).backward(torch.ones_like(x))


def drive_pair_bias(dev):
    from foldjet_engine.kernels.rfd4_pair_bias.triton.main import pair_bias

    c, heads = 384, 12
    g = torch.Generator(device=dev).manual_seed(0)
    w = 1 + 0.1 * torch.randn(c, device=dev, generator=g)
    W = torch.randn(heads, c, device=dev, generator=g) / c**0.5
    for n in LENGTHS_EVAL:
        z = torch.randn(1, n, n, c, device=dev, generator=g).bfloat16()
        with torch.no_grad():
            pair_bias(z, w, W, 1e-5, False)
        if n in TRAIN:
            x = z.clone().requires_grad_()
            out = pair_bias(x, w.requires_grad_(), W.requires_grad_(), 1e-5, True)
            out.backward(torch.ones_like(out))


TRAIN: tuple[int, ...] = LENGTHS_TRAIN


DRIVERS = {"rfd4_pair_transition": drive_pair_transition, "rfd4_pair_bias": drive_pair_bias}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(DRIVERS))
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    if a.eval_only:
        global TRAIN
        TRAIN = ()
    dev = torch.device("cuda")
    importlib.import_module(f"foldjet_engine.kernels.{a.family}.triton.main")  # before the recorder wraps the key functions

    install_shape_recorder()
    sweep = Sweep()
    LC.PRETUNE[0] = sweep
    DRIVERS[a.family](dev)
    LC.PRETUNE[0] = None
    gpu = LC.gpu_key()
    path = Path(LC.__file__).parent / a.family / "configs" / f"{gpu}.json"
    data = json.loads(path.read_text()) if path.is_file() else {"ops": {}}
    data.update(gpu=f"{torch.cuda.get_device_name()} ({gpu})", version=1,
                source="benchmarks/rfd4_proteina_5090/sweep.py: every candidate of candidates.json timed (do_bench, median), top 4")  # fmt: skip
    for (_, op, tk), ranked in sweep.results.items():
        data["ops"].setdefault(op, {})[tk] = ranked
    path.write_text(_dump_table(data))
    print("wrote", path)


if __name__ == "__main__":
    main()
