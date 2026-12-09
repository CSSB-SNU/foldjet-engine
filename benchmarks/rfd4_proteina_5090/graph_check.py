"""CUDA-graph validity of the engine arms inside a training loop: the no-grad pass and the grad pass, each captured once, must give
what an eager call gives after the weights have moved (a fused AdamW step, which does not bump ``_version``: ``weights_changed``).

Compared per step: the no-grad outputs and every parameter gradient, replay vs eager (max |difference| / max |eager|)."""

from __future__ import annotations

import argparse

import torch

from e2e import Trunk, graphed


def diff(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="triton | cuda, plus engine pieces: cuda+pt")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--keep-warmup-forms", action="store_true", help="negative control: capture without dropping the folded weights")
    a = ap.parse_args()
    from foldjet_engine.capture import weights_changed

    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.recompile_limit = 1024
    tr = Trunk(a.arm, a.batch, a.length, torch.device("cuda"))
    out = {}

    def no_grad():
        out["s"], out["z"] = tr.no_grad_pass()

    for p in tr.params:
        p.grad = None
    replay_ng = graphed(no_grad, weights_move=not a.keep_warmup_forms)
    ng_buffers = (out["s"], out["z"])
    replay_gp = graphed(tr.grad_pass)
    grads = [p.grad for p in tr.params]  # the tensors the graph writes (None: a parameter the loss does not reach)
    opt = torch.optim.AdamW([p for p, g in zip(tr.params, grads) if g is not None], lr=1e-2, fused=True)
    worst = 0.0
    for step in range(a.steps):
        replay_ng()
        got_ng = [t.clone() for t in ng_buffers]
        replay_gp()
        got_g = [None if g is None else g.clone() for g in grads]
        no_grad()
        d_ng = max(diff(x, y) for x, y in zip(got_ng, (out["s"], out["z"])))
        tr.grad_pass()  # eager: fresh .grad tensors; the graph keeps writing its own
        eager_g = [p.grad for p in tr.params]
        d_g = max(diff(x, y) for x, y in zip(got_g, eager_g) if x is not None)
        worst = max(worst, d_ng, d_g)
        print(f"{a.arm} step {step}: no-grad replay vs eager {d_ng:.2e}, grads replay vs eager {d_g:.2e}", flush=True)
        for p, g in zip(tr.params, grads):
            p.grad = g
        before = got_ng[0]
        opt.step()
        weights_changed(opt)
    replay_ng()
    print(f"{a.arm}: output moved by the optimizer steps {diff(ng_buffers[0], before):.2e}; worst replay vs eager {worst:.2e}")


if __name__ == "__main__":
    main()
