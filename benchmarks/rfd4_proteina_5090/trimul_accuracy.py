"""RFD4-Proteina's TriMul (pair 384, hidden 256) against an fp64 gold, over several seeds, bf16-mixed with fp32 masters.

Arms: ``release`` = the upstream module as released (compiled; cuEquivariance fused op in training and compiled inference),
``triton`` / ``cuda`` = the engine module under the same weights. Gold = the upstream torch formula in float64.
Per tensor (output; in training also the input gradient and every weight gradient): relative RMS error and max error / gold RMS.
The report is each engine arm's error over the release arm's, per tensor: median and worst over seeds and both directions.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics

import torch

import common

torch._dynamo.config.cache_size_limit = 64


def err(x, gold):
    d = x.double() - gold
    rms = gold.pow(2).mean().sqrt().clamp_min(1e-300)
    return (d.pow(2).mean().sqrt() / rms).item(), (d.abs().max() / rms).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lengths", type=int, nargs="+", default=[256])
    ap.add_argument("--arms", nargs="+", default=["triton"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda")
    from rfproteina.nn.modules.openfold_modules.triangular_multiplicative_update import (
        TriangleMultiplicationIncoming,
        TriangleMultiplicationOutgoing,
    )

    rows = []
    for direction, cls in (("outgoing", TriangleMultiplicationOutgoing), ("incoming", TriangleMultiplicationIncoming)):
        release = cls(common.DP, common.DHID, bias=False, backend="cuequivariance").to(dev)
        compiled = torch.compile(release, dynamic=False)
        engines = {arm: common.EngineTriMul(release, arm) for arm in a.arms}
        gold_mod = cls(common.DP, common.DHID, bias=False, backend="torch").to(dev).double()
        for n in a.lengths:
            for seed in range(a.seeds):
                g = torch.Generator(device=dev).manual_seed(1000 * n + seed)
                common.randomise(release, g)
                gold_mod.load_state_dict({k: v.double() for k, v in release.state_dict().items()})
                for eng in engines.values():
                    eng.load_state_dict(release.state_dict())
                mask = (torch.arange(n, device=dev) < n - n // 16)[None]
                pm = mask[:, :, None] & mask[:, None, :]
                z = (torch.randn(1, n, n, common.DP, device=dev, generator=g) * pm[..., None]).bfloat16()
                dy = (torch.randn(1, n, n, common.DP, device=dev, generator=g) * pm[..., None]).bfloat16()
                for mode in ("eval", "train"):
                    res = {}
                    for arm in ("gold", "release", *a.arms):
                        mod = gold_mod if arm == "gold" else (release if arm == "release" else engines[arm])
                        for p in mod.parameters():
                            p.grad = None
                        zi = (z.double() if arm == "gold" else z).clone().requires_grad_(mode == "train")
                        with torch.set_grad_enabled(mode == "train"), torch.autocast("cuda", dtype=torch.bfloat16, enabled=arm != "gold"):
                            if arm == "gold":
                                y = (zi + gold_mod(zi, pm.double())) * pm[..., None]
                            elif arm == "release":
                                y = (zi + compiled(zi, pm)) * pm[..., None]
                            else:
                                y = mod.residual(zi, mask) * pm[..., None]
                        out = {"y": y.detach()}
                        if mode == "train":
                            y.backward(dy.to(y.dtype))
                            out["dz"] = zi.grad
                            names = common.NAME_MAP if arm not in ("gold", "release") else {u: u for u in common.NAME_MAP}
                            params = dict((mod.engine if arm not in ("gold", "release") else mod).named_parameters())
                            for u, e in names.items():
                                out["d_" + u.replace(".weight", "")] = params[e].grad.detach().clone()
                        res[arm] = out
                    for key in res["gold"]:
                        gold = res["gold"][key]
                        base = err(res["release"][key], gold)
                        for arm in a.arms:
                            e = err(res[arm][key], gold)
                            rows.append(dict(direction=direction, n=n, seed=seed, mode=mode, tensor=key, arm=arm,
                                             rms=e[0], max=e[1], rms_release=base[0], max_release=base[1]))  # fmt: skip
                    del res
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["mode"], r["tensor"])].append(r)
    print("arm     mode  tensor             rms err (median)   rms / release med  max   | max / release med  max")
    for (arm, mode, tensor), g in sorted(groups.items()):
        rr = [r["rms"] / max(r["rms_release"], 1e-30) for r in g]
        mr = [r["max"] / max(r["max_release"], 1e-30) for r in g]
        print(f"{arm:7s} {mode:5s} {tensor:18s} {statistics.median(r['rms'] for r in g):.3e}          "
              f"{statistics.median(rr):6.3f}  {max(rr):6.3f}     |        {statistics.median(mr):6.3f}  {max(mr):6.3f}")  # fmt: skip
    if a.out:
        with open(a.out, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
