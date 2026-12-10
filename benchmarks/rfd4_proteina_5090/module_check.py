"""``foldjet_engine.modules.RFD4Trunk`` against the upstream trunk (``RFD4_UPSTREAM``), random weights.

    python module_check.py parity [--length 64] [--layers 4]        fp32: forward and gradients, eval and train, same state dict
    python module_check.py accuracy --arms triton,triton+cuda       error against an fp64 run, next to upstream's under bf16 autocast
    python module_check.py speed --arms triton+cuda [--train]       CUDA graph, ms per trunk pass

An arm is a module backend, ``triton+cuda`` the Triton backend with the CUDA triangle multiplications.
"""

from __future__ import annotations

import argparse
import statistics
import time

import common  # the upstream modules, stubbed imports
import torch
from torch import nn

from foldjet_engine.modules import RFD4Trunk, RFD4TrunkConfig, load_rfd4_trunk_state_dict


class Upstream(nn.Module):
    """The upstream blocks under ``LocalLatentsTransformer``'s attribute names, and its ``_apply_trunk`` loop."""

    def __init__(self, layers: int, device) -> None:
        super().__init__()
        self.transformer_layers = nn.ModuleList([common.attention_block(device) for _ in range(layers)])
        self.pair_update_layers = nn.ModuleList(
            [common.pair_update(device, backend="torch") if i % 2 == 0 else None for i in range(layers - 1)]
        )

    def forward(self, s, z, cond, mask):
        for i, block in enumerate(self.transformer_layers):
            s = block(s, z, cond, mask)
            if i < len(self.pair_update_layers) and self.pair_update_layers[i] is not None:
                z = self.pair_update_layers[i](s, z, mask)
        return s, z


def build(args, device):
    torch.manual_seed(args.seed)
    upstream = Upstream(args.layers, device)
    common.randomise(upstream, torch.Generator(device).manual_seed(args.seed))
    return upstream


def engine(upstream, args, arm: str, device):
    backend, _, trimul = arm.partition("+")
    model = RFD4Trunk(RFD4TrunkConfig(layers=args.layers), backend=backend, trimul_backend=trimul or None).to(device)
    load_rfd4_trunk_state_dict(model, {"nn." + k: v for k, v in upstream.state_dict().items()})
    return model


def inputs(args, device, dtype):
    g = torch.Generator(device).manual_seed(args.seed + 1)
    n, b = args.length, args.batch

    def normal(*shape):
        return torch.randn(shape, generator=g, device=device).to(dtype)

    mask = torch.ones(b, n, dtype=torch.bool, device=device)
    mask[:, n - n // 16 :] = False
    return normal(b, n, common.D), normal(b, n, n, common.DP), normal(b, n, common.DC), mask


def run(model, args, device, *, dtype, train: bool, amp: bool):
    """Outputs and, in training, every parameter gradient (keyed by the upstream name) of a fixed random projection of ``s``."""
    model.train(train)
    model.zero_grad(set_to_none=True)
    s, z, cond, mask = inputs(args, device, torch.float32)
    if dtype == torch.float64:
        s, z, cond = s.double(), z.double(), cond.double()
    elif amp:
        s, z = s.to(torch.bfloat16), z.to(torch.bfloat16)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        s_out, z_out = model(s, z, cond, mask)
    out = {"s": s_out.detach().double() * mask[..., None]}
    pair = mask[:, :, None] & mask[:, None, :]
    out["z"] = z_out.detach().double() * pair[..., None]
    if train:
        g = torch.Generator(device).manual_seed(args.seed + 2)
        direction = torch.randn(s_out.shape, generator=g, device=device).to(s_out.dtype) * mask[..., None]
        (s_out * direction).sum().backward()
        names = {id(p): n for n, p in model.named_parameters()}
        keys = {id(v): k for k, v in model.state_dict(keep_vars=True).items()}
        grads = {keys[i]: p.grad.detach().double() for p in model.parameters() if (i := id(p)) in names and p.grad is not None}
        return out, grads
    return out, {}


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def parity(args, device) -> None:
    upstream = build(args, device)
    model = engine(upstream, args, "pytorch", device)
    for train in (False, True):
        ou, gu = run(upstream, args, device, dtype=torch.float32, train=train, amp=False)
        om, gm = run(model, args, device, dtype=torch.float32, train=train, amp=False)
        print(f"{'train' if train else 'eval '}  s {relative(om['s'], ou['s']):.2e}  z {relative(om['z'], ou['z']):.2e}")
        if train:
            # the engine's triangle LayerNorm biases are frozen: they are not in either state dict
            print(f"       gradients: upstream {len(gu)}, module {len(gm)}, missing {sorted(set(gu) ^ set(gm))[:4]}")
            worst = sorted(((relative(gm[k], gu[k]), k) for k in gu if k in gm), reverse=True)[:3]
            print("       worst gradient differences:", [(f"{v:.1e}", k) for v, k in worst])


def accuracy(args, device) -> None:
    upstream = build(args, device)
    gold_model = engine(upstream, args, "pytorch", device).double()
    for train in (False, True):
        gold, gold_grads = run(gold_model, args, device, dtype=torch.float64, train=train, amp=False)
        results = {"upstream": run(upstream, args, device, dtype=torch.float32, train=train, amp=True)}
        for arm in args.arms.split(","):
            results[arm] = run(engine(upstream, args, arm, device), args, device, dtype=torch.float32, train=train, amp=True)
        base_out, base_grads = results["upstream"]
        print("train (gradients)" if train else "eval")
        for name, (out, grads) in results.items():
            line = "  ".join(f"{k} {relative(out[k], gold[k]):.2e} ({relative(out[k], gold[k]) / relative(base_out[k], gold[k]):.2f})" for k in gold)
            if train:
                ratios = sorted(
                    relative(grads[k], gold_grads[k]) / max(relative(base_grads[k], gold_grads[k]), 1e-30) for k in gold_grads
                )
                line = f"gradient rms error / upstream's: median {statistics.median(ratios):.2f}  worst {ratios[-1]:.2f}  ({len(ratios)} tensors, {len(grads)} present)"
            print(f"  {name:12s} {line}")


def real(args, device) -> None:
    """Released weights (``--weights model.safetensors``) on trunk inputs of the real pipeline (``--inputs``, pipeline.py FJ_DUMP)."""
    from safetensors.torch import load_file

    released = {k[3:]: v for k, v in load_file(args.weights).items() if k.startswith(("nn.transformer_layers.", "nn.pair_update_layers."))}
    upstream = build(args, device)
    upstream.load_state_dict(released, strict=True)
    upstream.eval()
    calls = torch.load(args.inputs, weights_only=True)
    models = {arm: engine(upstream, args, arm, device).eval() for arm in args.arms.split(",")}
    if args.compile:  # the engine arms per block, as FoldJet's generate command compiles them
        for model in models.values():
            for module in (*model.transformer_layers, *model.pair_update_layers):
                if module is not None:
                    module.compile(dynamic=False)
    rows = {arm: [] for arm in models}
    for s, z, c, mask in (tuple(t.to(device) for t in call) for call in calls):
        pair = mask[:, :, None] & mask[:, None, :]
        with torch.no_grad():
            gold = upstream(s.float(), z.float(), c.float(), mask)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base = upstream(s, z, c, mask)
                outs = {arm: model(s, z, c, mask) for arm, model in models.items()}
        keep = (mask, pair)
        for arm, out in outs.items():
            rows[arm].append([relative(o.double()[k], g.double()[k]) / relative(b.double()[k], g.double()[k]) for o, g, b, k in zip(out, gold, base, keep, strict=True)])
    for arm, v in rows.items():
        for i, name in enumerate(("s", "z")):
            r = [row[i] for row in v]
            print(f"{arm:12s} {name}: {len(r)} real calls, rms error / upstream bf16: {min(r):.2f}..{max(r):.2f}")


def speed(args, device) -> None:
    upstream = build(args, device)
    for arm in args.arms.split(","):
        if arm in ("upstream", "release"):
            model = upstream
            for pair in upstream.pair_update_layers:
                if pair is not None and arm == "release":  # the release recipe: cuEquivariance triangle multiplications
                    pair.tri_mult_out.set_backend("cuequivariance")
                    pair.tri_mult_in.set_backend("cuequivariance")
        else:
            model = engine(upstream, args, arm, device)
        if args.compile:  # per block, as upstream compiles its trunk
            for module in (*model.transformer_layers, *model.pair_update_layers):
                if module is not None:
                    module.compile(dynamic=False)
        model.train(args.train)
        s, z, cond, mask = inputs(args, device, torch.float32)
        s, z = s.to(torch.bfloat16), z.to(torch.bfloat16)
        if args.train:
            s.requires_grad_(True)
            z.requires_grad_(True)

        def step():
            with torch.set_grad_enabled(args.train), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                s_out, _ = model(s, z, cond, mask)  # noqa: B023 - called within this iteration only
            if args.train:
                s_out.float().sum().backward()
            return s_out

        for _ in range(3):
            model.zero_grad(set_to_none=True)
            eager = step().detach().clone()
        eager_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        from foldjet_engine.capture import clear_weight_caches

        clear_weight_caches()
        model.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = step().detach()
        times = []
        for i in range(12):
            if args.train:
                model.zero_grad(set_to_none=False)
            torch.cuda.synchronize()
            start = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize()
            if i >= 2:
                times.append(1e3 * (time.perf_counter() - start))
        grad_gap = ""
        if args.train:
            now = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
            worst = max(relative(now[n].double(), g.double()) for n, g in eager_grads.items())
            grad_gap = f"   gradients ({len(now)}/{len(eager_grads)}) {worst:.1e}"
        print(f"{arm:12s} {'train' if args.train else 'eval'} B{args.batch} N{args.length}: {statistics.median(times):.2f} ms"
              f"   replay vs eager {relative(replayed.double(), eager.double()):.1e}{grad_gap}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parity", "accuracy", "speed", "real"])
    ap.add_argument("--weights")
    ap.add_argument("--inputs")
    ap.add_argument("--arms", default="triton,triton+cuda")
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--layers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch._dynamo.config.recompile_limit = 1024
    {"parity": parity, "accuracy": accuracy, "speed": speed, "real": real}[args.mode](args, torch.device(args.device))
