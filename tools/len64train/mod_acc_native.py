"""module-level accuracy of the train step (output, input grad, parameter grads) under the old route and the all-native route, each vs the pytorch backend run
on the same weights / inputs, rms error relative to the reference's rms.  usage: python mod_acc_native.py d_pair L..."""
import os, sys, torch
from foldjet_engine.modules.triangle import TriangleAttention

dp = int(sys.argv[1])
dev = torch.device("cuda")
NAT = {"FJE_T64_ALL": "1", "FJE_T64_FWD": "native", "FJE_T64_KV": "native"}


def run(m, x, mask, backend):
    for p in [x, *m.parameters()]:
        p.grad = None
    with torch.autocast("cuda", torch.bfloat16):
        y = m(x, mask=mask)
    y.backward(torch.ones_like(y) * 0.01)
    return [y.detach().float(), x.grad.float(), *[p.grad.float() for p in m.parameters() if p.grad is not None]]


for L in map(int, sys.argv[2:]):
    torch.manual_seed(0)
    mk = lambda be: TriangleAttention(dp, 4, master_weights=True, backend=be, p_drop=0.0).to(dev).train()
    ref_m, old_m = mk("pytorch"), mk("cuda")
    old_m.load_state_dict(ref_m.state_dict())
    x = torch.randn(1, L, L, dp, device=dev).bfloat16().requires_grad_()
    mask = torch.ones(1, L, dtype=torch.bool, device=dev)
    mask[:, L - L // 8:] = False
    ref = run(ref_m, x, mask, "pytorch")
    out = {}
    for name, env in (("old", {}), ("native", NAT)):
        for k in NAT:
            os.environ.pop(k, None)
        os.environ.update(env)
        out[name] = run(old_m, x, mask, "cuda")
    rel = lambda a, b: ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12)).item()
    worst = {n: max(rel(a, r) for a, r in zip(out[n], ref, strict=True)) for n in out}
    per = {n: [f"{rel(a, r):.1e}" for a, r in zip(out[n], ref, strict=True)][:4] for n in out}
    print(f"L={L} worst rel rms vs pytorch: old {worst['old']:.2e} native {worst['native']:.2e}; (y, dx, first params) old {per['old']} native {per['native']}", flush=True)
