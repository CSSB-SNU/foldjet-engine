"""Where a trunk pass goes: one pair update (and its parts) and one attention block, each compiled and replayed from a CUDA graph, plus a
per-kernel profile (``--profile``). B ``--batch`` N ``--length``, bf16-mixed. One arm per process (release | triton | cuda)."""

from __future__ import annotations

import argparse
import collections
import json

import torch

import common
from common import D, DC, DP
from e2e import ac, graphed, timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="release | triton | cuda, plus engine pieces: cuda+pt")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--only", nargs="+", default=["trimul_out", "trimul_in", "pair_transition", "pair_update", "attention"])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 1024
    dev = torch.device("cuda")
    b, n = a.batch, a.length
    g = torch.Generator(device=dev).manual_seed(0)
    pu = common.randomise(common.pair_update(dev), g)
    att = common.randomise(common.attention_block(dev), g)
    common.apply_arm(a.arm, [att], [pu])
    mask = (torch.arange(n, device=dev) < n - n // 16).expand(b, n).contiguous()
    pm = mask[:, :, None] & mask[:, None, :]
    s = (torch.randn(b, n, D, device=dev, generator=g) * mask[..., None]).bfloat16()
    z = (torch.randn(b, n, n, DP, device=dev, generator=g) * pm[..., None]).bfloat16()
    cond = torch.randn(b, n, DC, device=dev, generator=g).bfloat16()
    dz = torch.randn_like(z)
    ds = torch.randn_like(s)

    def transition():
        if "pt" in a.arm.split("+"):
            from foldjet_engine.kernels.rfd4_pair_transition.triton.main import pair_transition

            t = pu.transition_out
            return torch.compile(lambda x: pair_transition(x, pm, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias,
                                                           t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps), dynamic=False)  # fmt: skip
        return torch.compile(lambda x: x + pu.transition_out(x, pm), dynamic=False)

    def trimul(m):
        if a.arm == "release":
            return torch.compile(lambda x: x + m(x, pm), dynamic=False), (z,)
        return torch.compile(lambda x: m.residual(x, mask), dynamic=False), (z,)

    cases = {
        "trimul_out": (*trimul(pu.tri_mult_out), dz, pu.tri_mult_out),
        "trimul_in": (*trimul(pu.tri_mult_in), dz, pu.tri_mult_in),
        "pair_transition": (transition(), (z,), dz, pu.transition_out),
        "pair_update": (torch.compile(pu, dynamic=False), (s, z, mask), dz, pu),
        "attention": (torch.compile(att, dynamic=False), (s, z, cond, mask), ds, att),
    }
    for name in a.only:
        fn, args, grad, mod = cases[name]
        leaves = [x.clone().requires_grad_(x.is_floating_point()) for x in args]

        def ev():
            with torch.no_grad(), ac():
                fn(*args)

        def tr():
            for p in mod.parameters():
                p.grad = None
            for x in leaves:
                x.grad = None
            with ac():
                y = fn(*leaves)
            y.backward(grad.to(y.dtype))

        for mode, f in (("eval", ev), ("train", tr)):
            mod.train(mode == "train")
            replay = graphed(f)
            print(json.dumps(dict(arm=a.arm, part=name, mode=mode, batch=b, length=n, ms=round(timed(replay), 3))), flush=True)
            if a.profile:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    replay()
                    torch.cuda.synchronize()
                ms, count = collections.defaultdict(float), collections.Counter()
                for e in prof.events():
                    if e.device_type == torch.autograd.DeviceType.CUDA:
                        ms[e.name[:100]] += e.device_time / 1e3
                        count[e.name[:100]] += 1
                for k, v in sorted(ms.items(), key=lambda kv: -kv[1])[:22]:
                    print(f"    {v:7.3f} ms x{count[k]:3d}  {k}", flush=True)


if __name__ == "__main__":
    main()
