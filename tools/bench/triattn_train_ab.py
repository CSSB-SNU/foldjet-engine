"""Same-process alternating A/B of the H100 TriangleAttention training step (forward + backward of one module, CUDA graph).

    python tools/bench/triattn_train_ab.py --flavour af2 --lengths 256,384 --variant "off|up.AF2_FUSED_128=False" --variant "on|up.AF2_FUSED_128=True"

A variant is ``name|statement``: the statement runs (exec, names ``up`` = h100_up64) before the variant's eager warm-up and graph capture.
Flavours: boltz (TriangleAttention, no biases, with residual), af2 (TriangleAttentionAF2: gate / out biases, update-only).
--frozen: no parameter wants a gradient (a design run descends the input only).  Prints median / min / max us per variant over rounds,
and with --acc the rms / max error of y, dx and every parameter gradient against a float64 reference.
"""

import argparse
import statistics

import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up
from foldjet_engine.modules.triangle import TriangleAttention, TriangleAttentionAF2


def build(flavour, starting, backend):
    cls = TriangleAttentionAF2 if flavour == "af2" else TriangleAttention
    torch.manual_seed(0)
    m = cls(128, 4, starting=starting, master_weights=True, backend=backend, p_drop=0.0).cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
        if flavour == "af2":
            m.to_gate.bias.normal_(1.0, 0.5)
            m.to_out.bias.normal_(0.0, 0.3)
    return m


def inputs(L, B, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 5 :] = False
    return x, dy, mask


def make_step(m, x, dy, mask, frozen, flavour):
    xi = x.detach().clone().requires_grad_(True)
    if frozen:
        for p in m.parameters():
            p.requires_grad_(False)
    kw = {"residual": False} if flavour == "af2" else {}

    def step():
        with torch.autocast("cuda", torch.bfloat16):
            y = m(xi, mask=mask, **kw)
        y.backward(dy)
        return y

    return step, xi


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item(), (a - b).abs().max().item() / b.abs().max().item()


def acc(flavour, starting, L, B, frozen, stmt):
    x, dy, mask = inputs(L, B)
    exec(stmt, {"up": up})
    c = build(flavour, starting, "cuda")
    r = build(flavour, starting, "pytorch").double()
    outs = []
    for m, dt in ((c, torch.bfloat16), (r, torch.float64)):
        xi = x.detach().clone().to(dt).requires_grad_(True)
        kw = {"residual": False} if flavour == "af2" else {}
        with torch.autocast("cuda", torch.bfloat16, enabled=dt == torch.bfloat16):
            y = m(xi, mask=mask, **kw)
        y.backward(dy.to(y.dtype))
        outs.append((y.detach(), [xi.grad, *(p.grad for p in m.parameters())], [n for n, _ in m.named_parameters()]))
    (yc, gc, names), (yr, gr, _) = outs
    res = {"y": rel(yc, yr), "dx": rel(gc[0], gr[0])}
    for n, a, b in zip(names, gc[1:], gr[1:], strict=True):
        if a is not None and b is not None:
            res[n] = rel(a, b)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--flavour", default="boltz")
    p.add_argument("--lengths", default="256")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--variant", action="append", required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--starting", default="both")
    p.add_argument("--acc", action="store_true")
    a = p.parse_args()
    for L in map(int, a.lengths.split(",")):
        for starting in ([True, False] if a.starting == "both" else [a.starting == "1"]):
            x, dy, mask = inputs(L, a.batch)
            gs = []
            for v in a.variant:
                name, _, stmt = v.partition("|")
                exec(stmt, {"up": up})
                m = build(a.flavour, starting, "cuda")
                step, xi = make_step(m, x, dy, mask, a.frozen, a.flavour)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(4):
                        step()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=side):
                    y = step()
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                gs.append((name, g, m, step, xi))
            flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
            ts = [[] for _ in gs]
            for _ in range(a.rounds):
                for i, (_, g, *_r) in enumerate(gs):
                    flush.zero_()
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    e0.record()
                    for _ in range(a.reps):
                        g.replay()
                    e1.record()
                    e1.synchronize()
                    ts[i].append(e0.elapsed_time(e1) * 1000 / a.reps)
            row = []
            for (name, *_), t in zip(gs, ts, strict=True):
                t = t[2:]  # drop cold + 2nd
                row.append(f"{name}: med {statistics.median(t):.1f} min {min(t):.1f} max {max(t):.1f}")
            print(f"{a.flavour} L={L} B={a.batch} starting={starting} frozen={a.frozen} | " + " | ".join(row), flush=True)
            if a.acc:
                for v in a.variant:
                    name, _, stmt = v.partition("|")
                    res = acc(a.flavour, starting, L, a.batch, a.frozen, stmt)
                    print(f"   acc[{name}] " + " ".join(f"{k}={e[0]:.2e}/{e[1]:.1e}" for k, e in res.items()), flush=True)


if __name__ == "__main__":
    main()
