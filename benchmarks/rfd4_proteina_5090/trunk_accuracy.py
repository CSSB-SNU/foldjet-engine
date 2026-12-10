"""The whole trunk (14 attention blocks, 7 pair updates) against an fp64 gold, over several seeds, bf16-mixed.

Arms: ``release`` (upstream, per-block torch.compile), ``triton`` / ``cuda`` (the same with the engine TriMul on that backend; compiled;
``+pt``: the engine PairTransition too),
``eager`` (upstream without torch.compile: a control for how far the ratios move between two builds of the same formula).
Loss = <s, g_s> with a random g_s (upstream: the final z feeds nothing). Compared per tensor: the outputs s and z, the gradients of the
trunk inputs, and every parameter gradient. Per seed: the engine / release ratio of the relative RMS error, over all tensors (median,
worst) and over the pair-update parameters alone.
"""

from __future__ import annotations

import argparse
import copy
import statistics

import torch

import common
from common import D, DC, DP, L_TRUNK


def rms_err(x, gold):
    d = x.to(torch.float64) - gold
    return (d.pow(2).mean().sqrt() / gold.pow(2).mean().sqrt().clamp_min(1e-300)).item()


def run(attn, pairs, s0, z0, cond, mask, gs, dtype, compiled, eval_mode=False):
    for m in (*attn, *pairs):
        m.train(not eval_mode)
    A = [torch.compile(m, dynamic=False) for m in attn] if compiled else attn
    P = [torch.compile(m, dynamic=False) for m in pairs] if compiled else pairs
    s_in = s0.to(dtype, copy=True).requires_grad_()  # a copy: .to() of the same dtype is the tensor itself and keeps .grad
    z_in = z0.to(dtype, copy=True).requires_grad_()
    with torch.set_grad_enabled(not eval_mode), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        s, z = common.trunk(s_in, z_in, cond.to(dtype), mask, A, P)
    if eval_mode:
        return {"s": s.cpu(), "z": z.cpu()}
    (s.to(torch.float64) * gs).sum().backward()
    out = {"s": s.detach(), "z": z.detach(), "ds_in": s_in.grad, "dz_in": z_in.grad}
    for i, m in enumerate(attn):
        out.update({f"attn{i}.{k}": p.grad for k, p in m.named_parameters() if p.grad is not None})
    for i, m in enumerate(pairs):
        for k, p in m.named_parameters():
            if p.grad is None:
                continue
            for u, e in common.NAME_MAP.items():  # the engine's names back to the upstream ones
                k = k.replace(f".engine.{e}", f".{u}")
            out[f"pair{i}.{k}"] = p.grad
    return {k: v.cpu() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--length", type=int, default=192)
    ap.add_argument("--arms", nargs="+", default=["triton", "cuda"])
    ap.add_argument("--eval", action="store_true", help="inference: eval mode, no autograd; the outputs s and z only")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.recompile_limit = 1024
    dev = torch.device("cuda")
    n = a.length
    n_pair = L_TRUNK // 2  # one after every even block; the loss reads s only, so the last one takes no gradient
    summary = {arm: [] for arm in a.arms}
    for seed in range(a.seeds):
        g = torch.Generator(device=dev).manual_seed(100 + seed)
        attn = [common.randomise(common.attention_block(dev), g) for _ in range(L_TRUNK)]
        pairs = [common.randomise(common.pair_update(dev), g) for _ in range(n_pair)]
        mask = (torch.arange(n, device=dev) < n - n // 16)[None]
        pm = mask[:, :, None] & mask[:, None, :]
        s0 = (torch.randn(1, n, D, device=dev, generator=g) * mask[..., None]).bfloat16()
        z0 = (torch.randn(1, n, n, DP, device=dev, generator=g) * pm[..., None]).bfloat16()
        cond = torch.randn(1, n, DC, device=dev, generator=g).bfloat16()
        gs = (torch.randn(1, n, D, device=dev, generator=g) * mask[..., None]).double()

        gold_attn = [copy.deepcopy(m).double() for m in attn]
        gold_pairs = [copy.deepcopy(m).double() for m in pairs]
        for m in gold_pairs:
            m.tri_mult_out.set_backend("torch")
            m.tri_mult_in.set_backend("torch")
        for m in (x for top in gold_attn for x in top.modules()):
            if isinstance(m, common.upnorm.CompiledRMSNorm):
                m.__class__ = torch.nn.RMSNorm  # the same formula; Inductor cannot compile it in fp64
        gold = run(gold_attn, gold_pairs, s0, z0, cond, mask, gs, torch.float64, compiled=False, eval_mode=a.eval)
        del gold_attn, gold_pairs
        torch.cuda.empty_cache()

        errs = {}
        for arm in ("release", *a.arms):
            A, P = copy.deepcopy(attn), copy.deepcopy(pairs)
            if arm != "eager":
                common.apply_arm(arm, A, P)
            res = run(A, P, s0, z0, cond, mask, gs, torch.bfloat16, compiled=arm != "eager", eval_mode=a.eval)
            errs[arm] = {k: rms_err(res[k], gold[k]) for k in gold}
            assert res.keys() == gold.keys()
            del A, P, res
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        for arm in a.arms:
            ratios = {k: errs[arm][k] / max(errs["release"][k], 1e-30) for k in gold}
            worst = max(ratios, key=ratios.get)
            pair = [v for k, v in ratios.items() if k.startswith("pair")] or [ratios["z"]]
            row = dict(median=statistics.median(ratios.values()), worst=ratios[worst], pair_median=statistics.median(pair),
                       pair_worst=max(pair), s=ratios["s"], z=ratios["z"])  # fmt: skip
            summary[arm].append(row)
            print(f"seed {seed} {arm:7s} {len(ratios)} tensors, error / release: " + " ".join(f"{k} {v:.3f}" for k, v in row.items())
                  + f" | worst {worst}: {errs[arm][worst]:.2e} vs {errs['release'][worst]:.2e} | s err {errs[arm]['s']:.2e}", flush=True)  # fmt: skip
    for arm, rows in summary.items():
        print(f"MEAN over {a.seeds} seeds {arm:7s} " + " ".join(f"{k} {statistics.mean(r[k] for r in rows):.3f}" for k in rows[0]))


if __name__ == "__main__":
    main()
